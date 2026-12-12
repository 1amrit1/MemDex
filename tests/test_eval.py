import pytest

from memdex.eval import EvalError, Expectation, Question, load_questions, matches, run_eval, save_result, load_last
from memdex.search import Hit


def _hit(rel, heading, score=0.5):
    return Hit(score, rel, "x/" + rel, heading, 1, 2, "rules", "P", "t", "", False, "0:" + rel)


def test_matches_path_and_heading():
    h = _hit("PROJECTS/MemDex_RAG.md", "MemDex_RAG.md > 3. Design > 3.7 Stack")
    assert matches(h, Expectation("PROJECTS/MemDex_RAG.md"))
    assert matches(h, Expectation("memdex_rag.md"))  # suffix + case-insensitive
    assert matches(h, Expectation("MemDex_RAG.md", heading="3.7"))
    assert not matches(h, Expectation("MemDex_RAG.md", heading="4.1"))
    assert not matches(h, Expectation("RAG.md"))  # must be a whole path component


def test_run_eval_recall_and_mrr():
    qs = [
        Question("a", (Expectation("a.md"),)),
        Question("b", (Expectation("b.md", "h2"),), collection="rules"),
        Question("c", (Expectation("missing.md"),)),
    ]
    answers = {
        "a": [_hit("a.md", "a.md > h1")],
        "b": [_hit("x.md", "x"), _hit("b.md", "b.md > h2")],
        "c": [_hit("y.md", "y")],
    }
    seen = []

    def fn(q, k, collection, project):
        seen.append((q, k, collection, project))
        return answers[q]

    r = run_eval(qs, fn, k=5)
    assert r.n == 3 and r.hits == 2 and r.recall == round(2 / 3, 4) and r.mrr == round((1 + 0.5) / 3, 4)
    assert r.rows[1]["rank"] == 2 and r.rows[2]["hit"] is False
    assert seen[1] == ("b", 5, "rules", None)


def test_load_questions_and_save(tmp_cfg, tmp_path):
    _, load = tmp_cfg
    cfg = load()
    f = tmp_path / "q.yaml"
    f.write_text("k: 3\nquestions:\n  - q: one\n    expect: [a.md]\n  - q: two\n    collection: rules\n    expect:\n      - {rel_path: b.md, heading: H}\n", encoding="utf-8")
    k, qs = load_questions(f)
    assert k == 3 and qs[1].collection == "rules" and qs[1].expect == (Expectation("b.md", "H"),)
    for bad in ("questions: []\n", "questions:\n  - q: x\n", "questions:\n  - expect: [a.md]\n"):
        f.write_text(bad, encoding="utf-8")
        with pytest.raises(EvalError):
            load_questions(f)
    with pytest.raises(EvalError):
        load_questions(tmp_path / "nope.yaml")

    r = run_eval(qs, lambda q, k, c, p: [], k)
    assert load_last(cfg) is None
    save_result(cfg, r)
    assert load_last(cfg)["n"] == 2 and load_last(cfg)["recall_at_k"] == 0.0


# ---- P1-04: the paired exact / HNSW run, its agreement count and the baseline verdict -----------------------
from memdex import store as _store  # noqa: E402
from memdex.eval import agreement, compare_to_baseline, run_paired_eval  # noqa: E402


def _hits(*pairs):
    return [Hit(score, rel, "x/" + rel, "h", 1, 2, "rules", "P", "t", "", False, "id:" + rel) for rel, score in pairs]


def _paired_fixture():
    qs = [Question(f"q{i}", (Expectation(f"e{i}.md"),)) for i in range(1, 5)]
    exact = {
        "q1": _hits(("e1.md", .9), ("a.md", .8)),
        "q2": _hits(("e2.md", .9), ("b.md", .8)),
        "q3": _hits(("e3.md", .9), ("c.md", .8)),
        "q4": _hits(("e4.md", .9), ("d.md", .8)),
    }
    approx = {
        "q1": _hits(("e1.md", .9), ("a.md", .8)),
        "q2": _hits(("e2.md", .9), ("z.md", .7)),  # same rank, a different id set
        "q3": _hits(("c.md", .8), ("y.md", .7)),  # expected hit missing
        "q4": _hits(("e4.md", .9), ("d.md", .8)),
    }
    return qs, exact, approx


def test_paired_agreement_flags_every_question_that_differs():
    qs, exact, approx = _paired_fixture()
    approx["q4"] = _hits(("e4.md", .9), ("d.md", .8))  # identical to exact here
    ex = run_eval(qs, lambda q, k, c, p: exact[q], 2)
    ap = run_eval(qs, lambda q, k, c, p: approx[q], 2)
    ag = agreement(ex, ap)
    assert ag["questions_differ"] == [2, 3] and ag["order_only"] == 0
    assert ag["slots"] == 8 and ag["slots_agree"] == 8 - 1 - 1  # q2 found 1/2, q3 found 1/2 (c.md only)
    d2, d3 = ag["detail"]
    assert (d2["n"], d2["rank_exact"], d2["rank_hnsw"], d2["found"], d2["of"]) == (2, 1, 1, 1, 2)
    assert d2["missing"] == [{"id": "id:b.md", "score": 0.8}] and d2["extra"] == [{"id": "id:z.md", "score": 0.7}]
    assert (d3["rank_exact"], d3["rank_hnsw"], d3["found"]) == (1, None, 1)


def test_paired_agreement_counts_order_only_without_flagging():
    qs = [Question("q", (Expectation("e.md"),))]
    a = _hits(("x.md", .9), ("e.md", .9))  # the expected hit sits in the same slot in both
    ex = run_eval(qs, lambda *_: a, 3)
    ap = run_eval(qs, lambda *_: [a[1], a[0]], 3)
    ag = agreement(ex, ap)
    assert ag["questions_differ"] == [1]  # rank 2 vs 1 differs, so this one IS flagged
    ex2 = run_eval(qs, lambda *_: _hits(("e.md", .9), ("x.md", .8), ("y.md", .7)), 3)
    ap2 = run_eval(qs, lambda *_: _hits(("e.md", .9), ("y.md", .7), ("x.md", .8)), 3)
    ag2 = agreement(ex2, ap2)
    assert ag2["questions_differ"] == [] and ag2["order_only"] == 1


def test_run_eval_rows_carry_ids_and_scores_and_no_paired_keys():
    r = run_eval([Question("a", (Expectation("a.md"),))], lambda *_: _hits(("a.md", .5), ("b.md", .4)), 5)
    assert r.rows[0]["ids"] == ["id:a.md", "id:b.md"] and r.rows[0]["scores"] == [0.5, 0.4]
    d = r.as_dict()
    assert "schema" not in d and "hnsw" not in d and d["hits"] == 1


def test_paired_result_dict(tmp_path, fake_embedder):
    coll = _store.reset_collection(_store.open_client(tmp_path / ".index"))
    meta = {"collection": "rules", "superseded": False, "heading_path": "a.md > h", "path": "x/a.md"}
    texts = ["alpha beta gamma", "delta epsilon zeta", "eta theta iota"]
    coll.add(ids=["a", "b", "c"], documents=texts, embeddings=fake_embedder.embed(texts), metadatas=[{**meta, "rel_path": f"{x}.md"} for x in "abc"])
    qs = [Question("alpha beta gamma", (Expectation("a.md"),)), Question("delta epsilon zeta", (Expectation("zzz.md"),))]
    logged = []
    res = run_paired_eval(qs, 2, fake_embedder, coll, source="s", on_search=lambda *a: logged.append(a[0]))
    d = res.as_dict()
    assert d["schema"] == 2 and d["judged_on"] == "exact" and d["hits"] == 1 and d["hnsw"]["hits"] == 1
    assert d["agreement"]["questions_differ"] == [] and d["agreement"]["slots"] == 4
    assert d["hnsw"]["wanted_ef_search"] == _store.SEARCH_CONFIG["ef_search"] and d["exact_cost"]["vectors"] == 3
    assert logged == ["alpha beta gamma", "delta epsilon zeta"]  # only the HNSW pass logs


def test_compare_to_baseline():
    def res(hits, k=5, qs=("a", "b", "c"), ranks=None, **extra):
        ranks = ranks or [1 if i < hits else None for i in range(len(qs))]
        return {"k": k, "n": len(qs), "hits": hits, "mrr": 0.5, "rows": [{"q": q, "rank": r} for q, r in zip(qs, ranks)], **extra}

    base = res(2, judged_on="exact")
    now = res(2)
    v = compare_to_baseline(now, base, "b.json")
    assert v["verdict"] == "HELD" and v["exact"] is True and v["changes"] == []
    v = compare_to_baseline(res(1, ranks=[1, None, None]), base, "b.json")
    assert v["verdict"] == "BELOW" and v["changes"] == [{"n": 2, "q": "b", "rank_before": 1, "rank_now": None}]
    assert compare_to_baseline(res(3), base, "b.json")["verdict"] == "ABOVE"
    assert compare_to_baseline(res(2, qs=("a", "b", "x")), base, "b.json")["verdict"] == "NOT COMPARABLE"
    assert compare_to_baseline(res(2, k=3), base, "b.json")["verdict"] == "NOT COMPARABLE"
    assert compare_to_baseline(now, res(2, judged_on="exact"), "b.json")["exact"] is True
    assert compare_to_baseline(now, res(2, source="exact-raw"), "b.json")["exact"] is True
    assert compare_to_baseline(now, res(2, source="questions.yaml"), "b.json")["exact"] is False


def test_search_scored_baseline_is_not_comparable_but_lists_rank_changes():
    rows = lambda ranks: [{"q": q, "rank": r} for q, r in zip("abc", ranks)]
    base = {"k": 5, "hits": 2, "mrr": 0.5, "rows": rows([1, 2, None])}  # no judged_on: written before exact scoring
    now = {"k": 5, "hits": 3, "mrr": 0.6, "rows": rows([1, 1, 3])}
    v = compare_to_baseline(now, base, "old.json")
    assert v["verdict"] == "NOT COMPARABLE" and v["reason"] == "search-scored baseline"
    assert [c["n"] for c in v["changes"]] == [2, 3]


def test_validate_baseline_names_the_file_and_what_is_missing():
    from memdex.eval import EvalError, validate_baseline

    good = {"k": 5, "hits": 1, "mrr": 0.5, "rows": [{"q": "a", "rank": 1}]}
    assert validate_baseline(good, "g.json") is good
    for bad, word in (([], "object"), ({**good, "mrr": None}, "mrr"), ({**good, "rows": None}, "rows"),
                      ({**good, "rows": [{"rank": 1}]}, "rows"), ({k: v for k, v in good.items() if k != "k"}, "k")):
        with pytest.raises(EvalError) as ei:
            validate_baseline(bad, "bad.json")
        assert "bad.json" in str(ei.value) and word in str(ei.value) and "last_result" in str(ei.value)


def test_agreement_treats_a_swap_at_the_kth_score_as_order_only():
    qs = [Question("q", (Expectation("e.md"),))]
    ex = run_eval(qs, lambda *_: _hits(("e.md", .9), ("a.md", .8), ("b.md", .5)), 3)
    ap = run_eval(qs, lambda *_: _hits(("e.md", .9), ("a.md", .8), ("c.md", .5 - 1e-8)), 3)  # b and c tie at the k-th score
    ag = agreement(ex, ap)
    assert ag["questions_differ"] == [] and ag["order_only"] == 1
    assert ag["slots_agree"] == ag["slots"] == 3  # review r2 F1: an exempt tie is not a disagreeing slot either
    far = run_eval(qs, lambda *_: _hits(("e.md", .9), ("a.md", .8), ("c.md", .4)), 3)  # a real miss still flags
    assert agreement(ex, far)["questions_differ"] == [1]


def test_agreement_count_and_named_questions_never_disagree():
    """Review r2 F1/F2: slots_agree < slots only together with a named question; a short HNSW list is named."""
    qs = [Question("q", (Expectation("e.md"),))]
    ex = run_eval(qs, lambda *_: _hits(("e.md", .9), ("a.md", .8), ("b.md", .5)), 3)
    short = run_eval(qs, lambda *_: _hits(("e.md", .9), ("a.md", .8)), 3)  # HNSW returned k-1: the k-th exact id is missing
    ag = agreement(ex, short)
    assert ag["questions_differ"] == [1] and ag["slots_agree"] == 2 and ag["order_only"] == 0
    assert ag["detail"][0]["missing"][0]["score"] == .5
    for ap_hits in ((("e.md", .9), ("a.md", .8), ("c.md", .5 - 1e-8)), (("e.md", .9), ("a.md", .8), ("c.md", .4))):
        ap = run_eval(qs, lambda *_, h=ap_hits: _hits(*h), 3)
        ag = agreement(ex, ap)
        assert (ag["slots_agree"] < ag["slots"]) == bool(ag["questions_differ"])
