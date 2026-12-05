"""The exact (brute-force) search used by `memdex eval`: it must read the filter and the vectors the way Chroma does.

Two failures are pinned here because each gave a false score once (P1-04): a hand-written `$ne` mask (13/33)
and a raw reader that missed vectors changed by an incremental ingest (25/33).
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest

from memdex import store
from memdex.config import load_config
from memdex.exact import ExactIndex
from memdex.ingest import run_ingest
from memdex.search import Hit, build_where, hit_from_record, search


def _seed(tmp_path, emb):
    coll = store.reset_collection(store.open_client(tmp_path / ".index"))
    rows = [
        ("r1", "alpha beta capture rollback", {"collection": "rules", "project": "P1", "superseded": False}),
        ("r2", "alpha gamma delta", {"collection": "rules", "project": "P2", "superseded": True}),
        ("f1", "alpha beta ferry nine", {"collection": "references", "project": "P1", "superseded": False}),
        ("f2", "epsilon zeta tide flood", {"collection": "references", "superseded": False}),  # no project
        ("a1", "alpha beta archived old", {"collection": "archive", "project": "P1", "superseded": False}),
        ("a2", "alpha archived superseded", {"collection": "archive", "project": "P2", "superseded": True}),
        ("n1", "alpha beta no collection key", {"project": "P1", "superseded": False}),  # the $ne missing-key case
    ]
    metas = [{"rel_path": i + ".md", "heading_path": i + ".md > h", "path": "x/" + i + ".md", "start_line": 1, "end_line": 2, **m} for i, _, m in rows]
    coll.add(ids=[r[0] for r in rows], documents=[r[1] for r in rows], metadatas=metas, embeddings=emb.embed([r[1] for r in rows]))
    return coll


def test_exact_honours_every_build_where_operator(tmp_path, fake_embedder):
    coll = _seed(tmp_path, fake_embedder)
    ex = ExactIndex.load(coll)
    qv = fake_embedder.embed(["alpha beta"])[0]
    for c, p, sup in itertools.product([None, "rules", "archive"], [None, "P1"], [False, True]):
        w = build_where(c, p, sup)
        want = set(coll.get(where=w)["ids"]) if w else set(coll.get()["ids"])
        got = ex.search(qv, len(ex), w)
        assert {h.id for h in got} == want, (c, p, sup)
        # HNSW is exact on a set this small, so the order must agree with search() too
        assert [h.id for h in got] == [h.id for h in search(fake_embedder, coll, "alpha beta", k=len(ex), collection=c, project=p, include_superseded=sup)], (c, p, sup)
    default = {h.id for h in ex.search(qv, len(ex), build_where())}
    assert default and "n1" in default  # $ne matches a record with no collection key
    assert not default & {"a1", "a2", "r2"}  # every archive and superseded record is hidden


def test_exact_index_ranks_by_cosine_and_filters(tmp_path, fake_embedder):
    coll = store.reset_collection(store.open_client(tmp_path / ".index"))
    texts = {"a": "alpha beta gamma", "b": "delta epsilon", "c": "alpha delta zeta", "d": "eta theta iota"}
    metas = {
        "a": {"rel_path": "a.md", "heading_path": "a.md > h", "path": "x/a.md", "start_line": 1, "end_line": 3, "collection": "rules", "superseded": False},
        "b": {"rel_path": "b.pdf", "heading_path": "b.pdf > page 2", "path": "x/b.pdf", "page": 2, "collection": "rules", "superseded": False},
        "c": {"rel_path": "c.xlsx", "heading_path": "c.xlsx > s2", "path": "x/c.xlsx", "sheet": 2, "row_start": 12, "row_end": 30, "collection": "rules", "superseded": False},
        "d": {"rel_path": "d.md", "heading_path": "d.md > h", "path": "x/d.md", "collection": "other", "superseded": False},
    }
    coll.add(ids=list(texts), documents=list(texts.values()), metadatas=[metas[i] for i in texts], embeddings=fake_embedder.embed(list(texts.values())))
    ex = ExactIndex.load(coll)
    q = "alpha delta"
    qv = fake_embedder.embed([q])[0]
    M = np.array(fake_embedder.embed(list(texts.values())), dtype=float)
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    qn = np.array(qv) / np.linalg.norm(qv)
    want = [list(texts)[i] for i in np.argsort(-(M @ qn), kind="stable")]
    assert [h.id for h in ex.search(qv, 4, None)] == want
    only_rules = build_where("rules")
    assert {h.id for h in ex.search(qv, 10, only_rules)} == {"a", "b", "c"}  # k above the allowed count returns only the allowed
    approx = search(fake_embedder, coll, q, k=4, include_superseded=True)
    exact = ex.search(qv, 4, None)
    assert [h.id for h in exact] == [h.id for h in approx]
    for e, a in zip(exact, approx):
        assert abs(e.score - a.score) < 1e-4
        assert {**e.as_dict(), "score": 0} == {**a.as_dict(), "score": 0}
    by_id = {h.id: h for h in exact}
    assert by_id["b"].page == 2 and by_id["c"].sheet == 2 and (by_id["c"].row_start, by_id["c"].row_end) == (12, 30)
    assert by_id["a"].text == "alpha beta gamma"


def test_exact_index_on_an_empty_collection_returns_nothing(tmp_path):
    coll = store.reset_collection(store.open_client(tmp_path / ".index"))
    ex = ExactIndex.load(coll)
    assert len(ex) == 0 and ex.search([0.1] * 16, 5, None) == [] and ex.search([0.1] * 16, 5, build_where()) == []


def test_hit_from_record_fills_every_hit_field():
    """A field added to Hit but not to hit_from_record would reach only some paths (page in M7, sheet/row_* in P1-11)."""
    skip = {"score", "text", "id"}
    values = {}
    for n, f in enumerate(dataclasses.fields(Hit), 3):
        if f.name in skip:
            continue
        values[f.name] = {str: f"v{n}", int: n, bool: True}[f.type if not isinstance(f.type, str) else {"str": str, "int": int, "bool": bool}[f.type]]
    h = hit_from_record("the-id", "the text", dict(values), 0.5)
    for name, v in values.items():
        assert getattr(h, name) == v, f"hit_from_record does not carry {name}"
    assert (h.id, h.text, h.score) == ("the-id", "the text", 0.5)


def _cfg(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\n## One\n\n" + "first section words about ferries. " * 6 + "\n\n## Two\n\n" + "middle section about tides and flood. " * 6 + "\n\n## Three\n\n" + "last section about rapids. " * 6 + "\n", encoding="utf-8")
    (docs / "b.md").write_text("# B\n\nAnother small file.\n", encoding="utf-8")
    path = tmp_path / "memdex.yaml"
    path.write_text("index_dir: .index\nmodel_dir: models\ndata_dir: data\nmax_chars: 250\nsources:\n  - path: docs\n    name: d\n    types: [md]\n", encoding="utf-8")
    return load_config(path), docs


def _check_vectors(coll, emb):
    ex = ExactIndex.load(coll)
    assert len(ex) > 0
    for i, doc, row in zip(ex.ids, ex.docs, ex._m):
        v = np.array(emb.embed([doc])[0], dtype=np.float64)
        v /= np.linalg.norm(v)
        assert np.allclose(row, v, atol=1e-9), f"stale vector for {i}"
    return ex


def test_exact_reads_the_latest_vectors_after_an_incremental_ingest(tmp_path, fake_embedder):
    cfg, docs = _cfg(tmp_path)
    client = store.open_client(cfg.index_dir)
    run_ingest(cfg, fake_embedder, client)
    before = dict(zip(*(lambda g: (g["ids"], g["documents"]))(store.get_collection(client).get())))
    text = (docs / "a.md").read_text(encoding="utf-8")
    new_mid = "## Two\n\n" + "completely different zanzibar quokka words. " * 6 + "\n\n"
    start, end = text.index("## Two"), text.index("## Three")
    (docs / "a.md").write_text(text[:start] + new_mid + text[end:], encoding="utf-8")
    report = run_ingest(cfg, fake_embedder, client)
    assert report.mode == "incremental" and report.chunks_embedded >= 1
    coll = store.get_collection(client)
    after = dict(zip(*(lambda g: (g["ids"], g["documents"]))(coll.get())))
    reused = [i for i in after if i in before and after[i] != before[i]]
    assert reused, "the edit must reuse a chunk id for new text, or this test does not exercise the stale-vector case"
    ex = _check_vectors(coll, fake_embedder)
    top = ex.search(fake_embedder.embed(["completely different zanzibar quokka words."])[0], 1, build_where())[0]
    assert top.id in reused and top.score > 0.9
    # and again after a release and reopen, as a fresh process would see it
    del coll, ex
    store.release_clients()
    ex = _check_vectors(store.get_collection(store.open_client(cfg.index_dir)), fake_embedder)
    assert ex.search(fake_embedder.embed(["completely different zanzibar quokka words."])[0], 1, build_where())[0].id in reused
