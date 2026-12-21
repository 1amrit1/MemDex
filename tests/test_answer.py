"""memdex.answer on canned model outputs: no model, no index, no network. E01 alone goes through P3A-05's fake
llama-server, to prove the two modules fit at the process boundary. Every hit and number here is invented."""

from __future__ import annotations

import ast
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from memdex import answer as ans
from memdex import search
from memdex.answer import (
    CANONICAL_CITATION_RE, SYSTEM_PROMPT, TEMPLATE_NAME, TEMPLATE_SHA256, answer, answers_log_path, citation,
    citation_spans, content_hashes, format_text, is_refusal, log_answer, parse_citations, place, prepare,
    read_answers, render_source, strip_citations, summarise,
)
from memdex.llm import ChatResult, LlamaServer, ModelSpec
from memdex.search import Hit, as_context, as_table

REPO = Path(__file__).resolve().parent.parent
FAKE = Path(__file__).resolve().parent / "fake_llama_server.py"

# The hash BUILD computed from the three template strings. Editing SYSTEM_PROMPT, SOURCE_TEMPLATE or
# USER_TEMPLATE must rename the template to memdex-answer-v2 and re-pin this literal (A01).
PINNED_TEMPLATE_SHA256 = "845f685f73eb366abe88835741ea5e7336fe75265141f1fef9d3888e59f30df9"

SPEC = ModelSpec(name="m1", file="m1.gguf", size=1, sha256="ab" * 32, repo="x/y", revision="r", url="u",
                 licence="MIT", template_family="granite")

KEYS = {"schema", "ts", "caller", "question", "status", "answer", "raw_answer", "cited", "citations", "sources",
        "dropped", "invalid_citations", "invalid_numbers", "ambiguous_brackets", "refusal_inline", "truncated",
        "finish_reason", "warnings", "k", "filters", "model", "adapter", "template", "sampling", "limits", "ms",
        "tokens"}


# ---------------------------------------------------------------- helpers

def _hit(n: int, kind: str = "md", body: str = "Body text.", superseded: bool = False, project: str = "") -> Hit:
    ext = {"md": "md", "pdf": "pdf", "xlsx": "xlsx"}[kind]
    rel = f"Docs/f{n}.{ext}"
    heading = f"{rel} > Sec {n}"
    extra = {}
    if kind == "pdf":
        extra["page"] = n
    if kind == "xlsx":
        extra.update(sheet=2, row_start=4, row_end=9)
    return Hit(round(0.9 - n / 100, 3), rel, f"x/{rel}", heading, 10 * n, 10 * n + 5, "rules", project,
               heading + "\n\n" + body, "2026-01-01", superseded, f"0:{rel}#{n}", **extra)


def _hits(count: int = 5, **kw) -> list:
    return [_hit(n, **kw) for n in range(1, count + 1)]


class FakeChat:
    def __init__(self, text: str, finish_reason: str = "stop"):
        self.text, self.finish_reason, self.calls = text, finish_reason, []

    def __call__(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return ChatResult(text=self.text, finish_reason=self.finish_reason, prompt_tokens=11, completion_tokens=7,
                          ms=1234.0, raw={})


class NeverChat:
    def __call__(self, *a, **k):
        raise AssertionError("the model must not be called")


def _run(text: str, hits=None, **kw):
    return answer("What is the rule?", hits if hits is not None else _hits(5), FakeChat(text), model=SPEC, **kw)


# ---------------------------------------------------------------- prompt and sources

def test_template_name_and_hash_pinned():  # A01
    assert TEMPLATE_NAME == "memdex-answer-v1"
    assert TEMPLATE_SHA256 == PINNED_TEMPLATE_SHA256


def test_system_prompt_states_the_contract():  # A02
    assert ans.REFUSAL_MARKER == "NOT IN SOURCES:"
    for needle in (ans.REFUSAL_MARKER, "ONLY", "[2]", "8 sentences"):
        assert needle in SYSTEM_PROMPT


def test_messages_render_exactly():  # A03
    hits = [_hit(1, "md", "Alpha rule."), _hit(2, "pdf", "Beta page text."), _hit(3, "xlsx", "Gamma row")]
    msgs = prepare("  What is alpha?  ", hits).messages
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert SYSTEM_PROMPT.startswith("You answer questions using ONLY the numbered sources")
    assert msgs[1] == {"role": "user", "content": (
        "Sources:\n\n"
        "[1] Docs/f1.md > Sec 1 (lines 10-15)\nAlpha rule.\n\n"
        "[2] Docs/f2.pdf > Sec 2 (page 2)\nBeta page text.\n\n"
        "[3] Docs/f3.xlsx > Sec 3 (sheet 2, rows 4-9)\nGamma row\n\n"
        "Question: What is alpha?")}
    assert len(msgs) == 2 and ans.build_messages("What is alpha?", hits) == msgs


def test_body_comes_from_search_body_without_citation(monkeypatch):  # A04
    h = _hit(1, body="The body.")
    assert render_source(1, h).endswith(")\nThe body.")
    assert render_source(1, h).count("Docs/f1.md > Sec 1") == 1  # heading line not repeated
    bare = Hit(0.5, "a.md", "x/a.md", "a.md > S", 1, 2, "rules", "", "no heading line here", "", False, "0:a.md#0")
    assert render_source(1, bare).endswith("\nno heading line here")
    monkeypatch.setattr(search, "_body_without_citation", lambda h: "SENTINEL")
    assert render_source(1, h).endswith(")\nSENTINEL")


@pytest.mark.parametrize("kind", ["md", "pdf", "xlsx"])
def test_place_equals_as_context_place(kind):  # A05
    h = _hit(3, kind)
    second_line = as_context([h], "q").splitlines()[3]
    assert place(h) == second_line.split(" \u00b7 ")[1]


def test_superseded_flag_in_prompt():  # A06
    assert render_source(1, _hit(1, superseded=True)).startswith("[1] Docs/f1.md > Sec 1 (SUPERSEDED) (lines 10-15)\n")
    assert "(SUPERSEDED)" not in render_source(1, _hit(1))


def test_prepare_is_deterministic():  # A07
    a, b = prepare("q?", _hits(4)), prepare("q?", _hits(4))
    assert a == b and a.messages == b.messages


# ---------------------------------------------------------------- citation parser

def test_single_citation():  # P01
    p = parse_citations("The limit is 30 [2].", 5)
    assert p.cited == (2,) and p.text == "The limit is 30 [2]." and p.invalid_citations == 0


@pytest.mark.parametrize("raw", ["[1, 3]", "[1,3]", "[1; 3]"])
def test_comma_and_semicolon_groups(raw):  # P02
    p = parse_citations(f"Fact {raw}.", 5)
    assert p.cited == (1, 3) and p.text == "Fact [1, 3]."


def test_adjacent_groups():  # P03
    p = parse_citations("Fact [1][3].", 5)
    assert p.cited == (1, 3) and p.text == "Fact [1][3]."


def test_invented_number_removed_and_counted():  # P04
    p = parse_citations("Fact [7].", 5)
    assert p.text == "Fact." and p.invalid_citations == 1 and p.invalid_numbers == (7,) and p.cited == ()


def test_mixed_group_keeps_valid():  # P05
    p = parse_citations("Fact [2, 9].", 5)
    assert p.text == "Fact [2]." and p.cited == (2,) and p.invalid_citations == 1


def test_zero_is_invalid():  # P06
    p = parse_citations("Fact [0].", 5)
    assert p.text == "Fact." and p.invalid_numbers == (0,) and p.invalid_citations == 1


def test_repeated_invalid_counted_per_occurrence():  # P07
    p = parse_citations("A [9] b [9].", 5)
    assert p.invalid_citations == 2 and p.invalid_numbers == (9,) and p.text == "A b."
    q = parse_citations("A [9, 9].", 5)
    assert q.invalid_citations == 1 and q.invalid_numbers == (9,)


def test_ranges():  # P08
    for raw in ("[1-3]", "[1\u20133]"):
        p = parse_citations(f"X {raw}.", 5)
        assert p.cited == (1, 2, 3) and p.text == "X [1, 2, 3]."
    p = parse_citations("X [4-7].", 5)
    assert p.text == "X [4, 5]." and p.invalid_citations == 2 and p.invalid_numbers == (6, 7)
    for raw in ("[3-1]", "[1-50]"):
        p = parse_citations(f"X {raw}.", 5)
        assert p.text == f"X {raw}." and p.ambiguous_brackets == 1 and p.invalid_citations == 0 and p.cited == ()
    # F3: a free-standing unusable range is not "attached to a word"; the warning must cover both causes
    r = _run("X [1-50]. Y [1].")
    assert r.ambiguous_brackets == 1 and any("range that could not be used" in w for w in r.warnings)


def test_source_prefix():  # P09
    assert parse_citations("A [Source 2].", 5).text == "A [2]."
    assert parse_citations("A [sources 1, 2].", 5).text == "A [1, 2]."


@pytest.mark.parametrize("text", [
    "a [x] b", "a [see above] b", "a [2026] b", "a [^1] b", "see [1](http://a.example) now", "use `arr[1]` here",
    "code:\n```\nx[3]\n```\nend", "```\nunclosed [3]", "empty [ ] box",
    "```a```b `c [1]`"])  # last: a fence closing mid-line, then inline code (F4)
def test_non_citations_untouched(text):  # P10
    p = parse_citations(text, 5)
    assert p.text == text and p.cited == () and p.invalid_citations == 0 and p.ambiguous_brackets == 0


def test_number_of_a_capped_source_is_invalid():  # P11
    small = [_hit(n, body="x" * 300) for n in range(1, 7)]
    lens = [len(render_source(n, h)) for n, h in enumerate(small, 1)]
    r = _run("Fact [4].", hits=small, max_chars=sum(lens[:3]))
    assert len(r.sources) == 3 and r.invalid_citations == 1 and r.invalid_numbers == (4,) and r.status == "uncited"


def test_first_appearance_order_and_dedupe():  # P12
    assert parse_citations("A [3] b [1] c [3].", 5).cited == (3, 1)


def test_word_attached_brackets():  # P13
    p = parse_citations("fact[1] is set.", 5)
    assert p.cited == (1,) and p.text == "fact [1] is set."
    p = parse_citations("heap[0] and args[7] are indexes", 5)
    assert p.text == "heap[0] and args[7] are indexes" and p.invalid_citations == 0 and p.ambiguous_brackets == 2
    r = _run("heap[0] and args[7] are indexes, see [2].")
    assert r.ambiguous_brackets == 2 and r.invalid_citations == 0 and r.status == "answered"
    assert any("attached to a word" in w for w in r.warnings)


# ---------------------------------------------------------------- statuses

def test_answered():  # S01
    r = _run("The limit is 30 [1]. The cap is 90 [3].")
    assert r.status == "answered" and r.cited == (1, 3) and r.invalid_citations == 0 and r.warnings == []
    assert r.answer == r.raw_answer == "The limit is 30 [1]. The cap is 90 [3]."


def test_uncited():  # S02
    r = _run("The limit is 30.")
    assert r.status == "uncited" and r.cited == ()
    text = format_text(r)
    assert "the model gave no source - check it against the sources below" in text
    assert all(f"[{s.n}] {s.citation}" in text for s in r.sources)


@pytest.mark.parametrize("text", [
    "NOT IN SOURCES: no font rule.", "**NOT IN SOURCES:** no font rule.", "not in sources - no font rule.",
    "\"NOT IN SOURCES: no font rule.", "\n\nNOT IN SOURCES: no font rule.", "Not in the sources: no font rule."])
def test_refusal_variants(text):  # S03
    r = _run(text)
    assert r.status == "refused" and is_refusal(text) and r.refusal_inline is False


def test_refusal_wins_over_citations():  # S04
    r = _run("NOT IN SOURCES: [2] gives X, not Y.")
    assert r.status == "refused" and r.cited == (2,)


def test_inline_marker_is_not_a_refusal():  # S05
    r = _run("X is 5 [1]. The rest is not in the sources.")
    assert r.status == "answered" and r.refusal_inline is True


@pytest.mark.parametrize("text", ["", "  \n"])
def test_empty(text):  # S06
    r = _run(text)
    assert r.status == "empty" and r.answer == "" and r.cited == ()
    assert format_text(r).startswith("the model returned an empty answer")


def test_only_invented_citations_is_uncited():  # S07
    r = _run("Fact [8].")
    assert r.status == "uncited" and r.invalid_citations == 1 and r.answer == "Fact."
    assert any("removed 1 citation number(s) the sources do not have: 8" in w for w in r.warnings)


def test_no_hits_never_calls_the_model():  # S08
    for chat in (NeverChat(), None):
        r = answer("Is there anything?", [], chat)
        assert r.status == "no_hits" and r.model is None and r.sources == () and r.cited == ()
        d = r.to_dict()
        assert set(d) == KEYS and d["finish_reason"] is None and d["ms"]["generation"] is None
        assert d["answer"] == "" and d["raw_answer"] == "" and d["sources"] == [] and d["citations"] == []
        assert format_text(r) == ("MemDex: no results for: Is there anything? - nothing to answer from; "
                                  "the model was not started.")


def test_truncated():  # S09
    r = answer("q?", _hits(3), FakeChat("Fact [1]. And then", finish_reason="length"), model=SPEC)
    assert r.truncated is True and r.status == "answered" and r.finish_reason == "length"
    assert "the answer hit the 600-token limit and may be cut off" in r.warnings


def test_think_block_removed():  # S10
    r = _run("<think>see [9]</think>Fact [1].")
    assert r.status == "answered" and r.invalid_citations == 0 and r.answer == "Fact [1]."
    assert r.raw_answer == "<think>see [9]</think>Fact [1]."
    assert ans._THINK_WARNING in r.warnings


# ---------------------------------------------------------------- cap

def test_under_cap_keeps_all():  # C01
    p = prepare("q?", _hits(5))
    assert [s.n for s in p.sources] == [1, 2, 3, 4, 5] and p.dropped == () and p.warnings == ()


def test_over_cap_drops_lowest_ranks_with_warning():  # C02
    hits = [_hit(n, body="x" * 100) for n in range(1, 6)]
    lens = [len(render_source(n, h)) for n, h in enumerate(hits, 1)]
    cap = sum(lens[:3])
    p = prepare("q?", hits, max_chars=cap)
    assert [s.n for s in p.sources] == [1, 2, 3]
    assert [(rank, h.id, chars) for rank, h, chars in p.dropped] == [(4, hits[3].id, lens[3]), (5, hits[4].id, lens[4])]
    assert p.warnings == (f"context cap: sources 4-5 of 5 were left out (over {cap:,} characters of source text); "
                          "the answer is based on sources 1-3 only",)


def test_cap_never_skips_a_middle_hit():  # C03
    hits = [_hit(1, body="a" * 50), _hit(2, body="b" * 1000), _hit(3, body="c" * 10)]
    lens = [len(render_source(n, h)) for n, h in enumerate(hits, 1)]
    p = prepare("q?", hits, max_chars=lens[0] + lens[2] + 5)
    assert [s.n for s in p.sources] == [1] and [d[0] for d in p.dropped] == [2, 3]


def test_top_hit_over_cap_kept_whole():  # C04
    hits = [_hit(1, body="a" * 500), _hit(2, body="b" * 5)]
    p = prepare("q?", hits, max_chars=100)
    n1 = p.sources[0].chars
    assert [s.n for s in p.sources] == [1] and [d[0] for d in p.dropped] == [2]
    assert f"source 1 alone is {n1:,} characters, over the 100 cap; it was kept whole" in p.warnings
    alone = prepare("q?", hits[:1], max_chars=100)
    assert len(alone.sources) == 1 and alone.dropped == () and len(alone.warnings) == 1


def test_more_than_max_sources_cut():  # C05
    p = prepare("q?", _hits(12))
    assert len(p.sources) == 10 and p.warnings == ("only the first 10 of 12 hits are given to the model (limit 10)",)


def test_chat_receives_the_capped_messages():  # C06
    hits = [_hit(n, body="x" * 100) for n in range(1, 6)]
    cap = sum(len(render_source(n, h)) for n, h in enumerate(hits[:2], 1))
    chat = FakeChat("Fact [1].")
    r = answer("q?", hits, chat, model=SPEC, max_chars=cap)
    assert len(chat.calls) == 1 and chat.calls[0][0] == prepare("q?", hits, max_chars=cap).messages
    assert len(r.sources) == 2 and len(r.dropped) == 3 and r.limits == {"max_sources": 10, "max_chars": cap}


# ---------------------------------------------------------------- citation equality with search

def test_sources_line_equals_search_line():  # X01
    hits = [_hit(1, "md", project="P1"), _hit(2, "pdf"), _hit(3, "xlsx", superseded=True), _hit(4, "md"),
            _hit(5, "pdf", project="P2", superseded=True)]
    table = as_table(hits).splitlines()
    r = _run("A [1]. B [2]. C [3]. D [4]. E [5].", hits=hits)
    text = format_text(r)
    for n, h in enumerate(hits, 1):
        want = as_table([h])
        assert want.startswith("1. ")
        assert citation(h) == want[3:] == table[n - 1].split(". ", 1)[1]
        assert f"[{n}] {want[3:]}" in text.splitlines()


def test_citation_is_taken_from_as_table(monkeypatch):  # X02
    monkeypatch.setattr(search, "as_table", lambda hits: "1. SENTINEL")
    r = _run("Fact [1].", hits=_hits(2))
    assert "[1] SENTINEL" in format_text(r).splitlines() and r.sources[0].citation == "SENTINEL"


def test_format_text_layout_per_status():  # X03
    hits = _hits(3)
    c = ["0.890  rules      Docs/f1.md:10-15  | Sec 1", "0.880  rules      Docs/f2.md:20-25  | Sec 2",
         "0.870  rules      Docs/f3.md:30-35  | Sec 3"]
    foot = "(%s; model m1; %d of 3 sources cited; 1.2 s)"
    assert format_text(_run("Fact [3].", hits=hits)) == "\n".join([
        "Fact [3].", "", "Sources:", f"[3] {c[2]}", "Also given to the model, not cited:", f"[1] {c[0]}",
        f"[2] {c[1]}", "", foot % ("answered", 1)])
    assert format_text(_run("Fact [1]. Also [2]. And [3].", hits=hits)) == "\n".join([
        "Fact [1]. Also [2]. And [3].", "", "Sources:", f"[1] {c[0]}", f"[2] {c[1]}", f"[3] {c[2]}", "",
        foot % ("answered", 3)])
    assert format_text(_run("No cite.", hits=hits)) == "\n".join([
        "No cite.", "", "the model gave no source - check it against the sources below", "Sources:",
        f"[1] {c[0]}", f"[2] {c[1]}", f"[3] {c[2]}", "", foot % ("uncited", 0)])
    assert format_text(_run("NOT IN SOURCES: no rule.", hits=hits)) == "\n".join([
        "NOT IN SOURCES: no rule.", "", "Searched (the answer was not found in these):",
        f"[1] {c[0]}", f"[2] {c[1]}", f"[3] {c[2]}", "", foot % ("refused", 0)])
    assert format_text(_run("", hits=hits)) == "\n".join([
        "the model returned an empty answer", "", "Sources:", f"[1] {c[0]}", f"[2] {c[1]}", f"[3] {c[2]}", "",
        foot % ("empty", 0)])
    assert format_text(answer("q?", [], None)).startswith("MemDex: no results for: q? - nothing")


# ---------------------------------------------------------------- record and log

def test_record_keys_fixed_for_every_status():  # J01
    results = [_run("Fact [1]."), _run("No cite."), _run("NOT IN SOURCES: x."), _run(""), answer("q?", [], None)]
    assert [r.status for r in results] == ["answered", "uncited", "refused", "empty", "no_hits"]
    for r in results:
        d = r.to_dict()
        assert set(d) == KEYS and d["schema"] == 1 and d["adapter"] is None
        assert json.loads(json.dumps(d)) == d
        assert d["template"] == {"name": TEMPLATE_NAME, "sha256": TEMPLATE_SHA256}
        assert d["filters"] == {"collection": None, "project": None, "superseded": False}


def test_citations_are_cited_sources_with_hash():  # J02
    hits = _hits(3)
    r = _run("A [3]. B [1].", hits=hits, content_hashes={hits[0].id: "h1"})
    d = r.to_dict()
    assert [c["n"] for c in d["citations"]] == [3, 1] and d["cited"] == [3, 1]
    assert [c["content_hash"] for c in d["citations"]] == ["", "h1"]
    assert [s["cited"] for s in d["sources"]] == [True, False, True]
    assert d["sources"][0]["id"] == hits[0].id and d["sources"][0]["place"] == "lines 10-15"
    assert d["model"] == {"name": "m1", "file": "m1.gguf", "sha256": "ab" * 32}


def test_content_hashes_one_get_call():  # J03
    class Coll:
        def __init__(self):
            self.calls = []

        def get(self, **kw):
            self.calls.append(kw)
            return {"ids": ["a", "b"], "metadatas": [{"content_hash": "ha"}, {}]}

    coll = Coll()
    assert content_hashes(coll, ["a", "b", "c"]) == {"a": "ha", "b": ""}
    assert coll.calls == [{"ids": ["a", "b", "c"], "include": ["metadatas"]}]
    assert content_hashes(coll, []) == {} and len(coll.calls) == 1


def test_sampling_recorded_equals_sampling_sent():  # J04
    chat = FakeChat("Fact [1].")
    r = answer("q?", _hits(2), chat, model=SPEC, chat_extra={"lora": [1]}, k=5, caller="ui",
               filters={"project": "P1"}, retrieval_ms=41.2, start_ms=3810.0)
    messages, kwargs = chat.calls[0]
    assert kwargs == {"max_tokens": 600, "temperature": 0.0, "seed": 42, "extra": {"lora": [1]}}
    d = r.to_dict()
    assert d["sampling"] == {"temperature": 0.0, "seed": 42, "max_tokens": 600}
    assert d["k"] == 5 and d["caller"] == "ui" and d["filters"]["project"] == "P1"
    assert d["ms"] == {"retrieval": 41.2, "start": 3810.0, "generation": 1234.0}
    assert d["tokens"] == {"prompt": 11, "completion": 7}
    chat2 = FakeChat("Fact [1].")
    answer("q?", _hits(2), chat2, model=SPEC)
    assert chat2.calls[0][1]["extra"] is None


def test_log_answer_appends_utf8_lines(tmp_cfg):  # J05
    cfg = tmp_cfg[1]()
    path = answers_log_path(cfg)
    assert path == cfg.data_dir / "logs" / "answers.jsonl" and not path.parent.exists()
    r1 = answer("caf\u00e9 rule \u2713?", _hits(2), FakeChat("Fact [1]."), model=SPEC)
    rec = log_answer(cfg, r1)
    log_answer(cfg, answer("second?", _hits(2), FakeChat("No cite."), model=SPEC))
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    assert len(lines) == 2 and "caf\u00e9 rule \u2713" in raw and "\\u00e9" not in raw
    assert json.loads(lines[0]) == rec == r1.to_dict()
    assert "Body text." not in raw  # source text is never logged


def test_read_answers_newest_first_skips_corrupt(tmp_cfg):  # J06
    cfg = tmp_cfg[1]()
    assert read_answers(cfg) == []
    for q in ("one?", "two?", "three?"):
        log_answer(cfg, answer(q, _hits(1), FakeChat("Fact [1]."), model=SPEC))
    with answers_log_path(cfg).open("a", encoding="utf-8") as f:
        f.write("{not json\n")
    assert [e["question"] for e in read_answers(cfg, n=2)] == ["three?", "two?"]
    assert len(read_answers(cfg, n=10)) == 3


def test_answer_writes_nothing(tmp_cfg, tmp_path):  # J07
    cfg = tmp_cfg[1]()
    before = {p for p in tmp_path.rglob("*")}
    answer("q?", _hits(3), FakeChat("Fact [1]."), model=SPEC)
    assert {p for p in tmp_path.rglob("*")} == before and not answers_log_path(cfg).exists()


def test_summarise_one_line():  # J08
    r = answer("x" * 100, _hits(3), FakeChat("A [1]. B [2]."), model=SPEC)
    s = summarise(r.to_dict())
    assert "\n" not in s and s == f"{r.ts}  answered  m1  cited 2/3  {'x' * 70}"
    assert summarise(answer("q?", [], None).to_dict()).endswith("  no_hits  -  cited 0/0  q?")


# ---------------------------------------------------------------- hygiene

IMPORT_PROBE = r"""
import json, sys, threading
sys.path.insert(0, sys.argv[1])
before = set(sys.modules)
import memdex.answer
new = sorted(set(sys.modules) - before)
print(json.dumps({"new": new, "threads": threading.active_count() - 1}))
"""


def test_import_is_light(tmp_path):  # H01
    out = subprocess.run([sys.executable, "-I", "-c", IMPORT_PROBE, str(REPO)], cwd=tmp_path, capture_output=True,
                         text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    info = json.loads(out.stdout.strip().splitlines()[-1])
    banned = ("memdex.llm", "memdex.store", "memdex.embedder", "chromadb", "onnxruntime", "numpy", "subprocess")
    bad = [m for m in info["new"] if m.split(".")[0] in {b.split(".")[0] for b in banned if "." not in b}
           or m in banned]
    assert not bad, bad
    assert info["threads"] == 0


def test_strip_citations():  # H02
    assert strip_citations("A [1]. B [2, 3]; C [Source 4] D [1-2][3].") == "A. B; C D."
    keep = "a [x] b [2026] `c [1]` ```\nd [2]\n``` e[^1] heap[0] f [1](http://u)"
    assert strip_citations(keep) == keep
    assert strip_citations("Fact [1].") == "Fact."


def test_answer_imports_only_stdlib_and_memdex():  # H03
    path = REPO / "memdex" / "answer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    assert names <= set(sys.stdlib_module_names) | {"memdex"}, names
    top = {a.module for n in tree.body if isinstance(n, ast.ImportFrom) for a in [n] if a.module}
    assert "memdex.llm" not in top and "memdex.config" not in top  # typing only, under TYPE_CHECKING (D17)


# Invented values of the shapes that matter (decimal, bare 2-3 digit integers, number + unit, word count, hyphenated
# model-like name with digits). ASOH's rule: no eval-set fact is quoted in a committed test.
@pytest.mark.parametrize("fact", ["0.71", "58", "47", "36", "83", "512", "61", "75 min", "0.42", "15 words",
                                  "zeta-net-77b"])
def test_cleaning_never_alters_fact_shapes(fact):  # H04
    text = f"It is {fact} [1]."
    p = parse_citations(text, 3)
    assert fact in p.text and p.cited == (1,)
    assert fact in strip_citations(p.text) and strip_citations(text) == f"It is {fact}."


def test_citation_spans_only_real_citations():  # F1
    p = parse_citations("use `arr[1]` and heap[0], args[7], year [2026], see [1] and [2, 3].", 5)
    spans = citation_spans(p.text)
    assert [p.text[a:b] for a, b in spans] == ["[1]", "[2, 3]"]
    # the shape alone is documented as insufficient: it matches the non-citations too
    assert len(CANONICAL_CITATION_RE.findall("arr[1] heap[0] [2]")) == 3
    assert citation_spans("a [1](http://u.example) b `[2]` c") == []
    q = parse_citations("fact[1] is set [2].", 5)  # a valid attached group is cleaned to `fact [1]` and then links
    assert [q.text[a:b] for a, b in citation_spans(q.text)] == ["[1]", "[2]"]


# ---------------------------------------------------------------- end to end

def test_end_to_end_through_fake_llama_server(tmp_path):  # E01
    model = tmp_path / "fake.gguf"
    model.write_text(json.dumps({"reply": "Fact one [1]. Invented [9].", "load_s": 0.1}), encoding="utf-8")
    srv = LlamaServer([sys.executable, "-I", str(FAKE)], model, log_path=tmp_path / "server.log", model_name="fake")
    hits = _hits(3)
    # Only `with` owns the child: it is stopped by LlamaServer.stop() on exit, and nothing here kills a pid.
    with srv:
        r = answer("What is the rule?", hits, srv.chat, model=SPEC, caller="test")
    assert srv.running is False
    assert r.status == "answered" and r.cited == (1,) and r.invalid_citations == 1 and r.invalid_numbers == (9,)
    assert r.answer == "Fact one [1]. Invented." and r.finish_reason == "stop"
    posts = [json.loads(ln) for ln in Path(str(model) + ".requests.jsonl").read_text(encoding="utf-8").splitlines()]
    body = [p for p in posts if p["method"] == "POST"][0]["body"]
    assert body["messages"] == prepare("What is the rule?", hits).messages
    assert body["temperature"] == 0 and body["seed"] == 42 and body["max_tokens"] == 600
    port = json.loads(Path(str(model) + ".record.json").read_text(encoding="utf-8"))["bound"][1]
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()


@pytest.mark.parametrize("raw, cleaned, cited", [
    ("fact [7][1].", "fact [1].", (1,)),
    ("fact [1][7].", "fact [1].", (1,)),
    ("fact [0, 9][2] end.", "fact [2] end.", (2,)),
])
def test_invalid_group_before_valid_keeps_valid_normal(raw, cleaned, cited):  # F5
    p = parse_citations(raw, 3)
    assert p.text == cleaned and p.cited == cited
    spans = citation_spans(p.text)
    assert [p.text[a:b] for a, b in spans] == ["[%d]" % cited[0]]
    assert strip_citations(p.text) == cleaned.replace(" [%d]" % cited[0], "")
