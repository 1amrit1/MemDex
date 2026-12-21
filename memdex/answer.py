"""`memdex answer`: ask the local model to answer ONLY from the hits `search` returned, then check its
citations. MemDex, not the model, guarantees every printed citation: numbers the sources do not have are
removed and counted, and each source is printed with search's own citation line. Pure: no retrieval, no
process, no file write here - the caller retrieves, opens the server and calls log_answer()."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Mapping, Sequence

# Called through the module at call time, never copied: a test that patches search's functions must change what
# this module prints (P3A-01 Done line: the printed citation equals search's for the same hit).
from memdex import search as _search_mod
from memdex.search import Hit

if TYPE_CHECKING:  # typing only: importing memdex.answer must load no process or socket code (D17)
    from memdex.config import Config
    from memdex.llm import ChatResult, ModelSpec

TEMPLATE_NAME = "memdex-answer-v1"
REFUSAL_MARKER = "NOT IN SOURCES:"

# One rule per line. Any edit to the three strings below must rename the template (-v2): A01 pins the hash.
SYSTEM_PROMPT = "\n".join([
    "You answer questions using ONLY the numbered sources in the user's message. "
    "The sources are excerpts from the user's own files.",
    "Rules:",
    "1. End every sentence that states a fact with the number of the source it comes from, in square brackets, "
    "e.g. [2]. Use only the numbers of the sources given.",
    f'2. If the sources do not contain the answer, reply with exactly "{REFUSAL_MARKER}" followed by one short '
    "sentence naming what is missing. Never guess and never use outside knowledge.",
    "3. Quote rules, commands, names and numbers exactly as they are written in the sources.",
    "4. Answer in at most 8 sentences or a short list.",
])
SOURCE_TEMPLATE = "[{n}] {heading}{flag} ({place})\n{body}"
USER_TEMPLATE = "Sources:\n\n{sources}\n\nQuestion: {question}"

TEMPLATE_SHA256 = hashlib.sha256(json.dumps(
    {"name": TEMPLATE_NAME, "system": SYSTEM_PROMPT, "source": SOURCE_TEMPLATE, "user": USER_TEMPLATE},
    sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

MAX_SOURCES = 10
MAX_SOURCE_CHARS = 12_000
MAX_TOKENS = 600
TEMPERATURE = 0.0
SEED = 42
STATUSES = ("answered", "uncited", "refused", "empty", "no_hits")
SCHEMA = 1
# Shape of a citation group in a cleaned answer. The shape alone is NOT enough to link: a cleaned answer also keeps
# `heap[0]`, `arr[1]` in code and the like, so P3A-10 must use citation_spans(), which applies the same
# code-zone and word-attached rules as the parser (review r1 F1).
CANONICAL_CITATION_RE = re.compile(r"\[\d{1,3}(?:, \d{1,3})*\](?!\()")

_ITEM = r"\d{1,3}(?:\s*[-\u2013]\s*\d{1,3})?"
_GROUP_RE = re.compile(rf"\[\s*(?:sources?\s*)?({_ITEM}(?:\s*[,;]\s*{_ITEM})*)\s*\](?!\()", re.IGNORECASE)
_ITEM_RE = re.compile(r"(\d{1,3})(?:\s*[-\u2013]\s*(\d{1,3}))?")
_THINK_RE = re.compile(r"\A\s*<think>.*?</think>\s*", re.DOTALL)
_REFUSAL_RE = re.compile(r"not\s+in\s+(?:the\s+)?sources?\b", re.IGNORECASE)
_REFUSAL_LEAD = " \t\r\n*_>\"'`#"
_MAX_RANGE = 10
_THINK_WARNING = "the model wrote reasoning text before the answer; it was removed before citations were checked"


# ---------------------------------------------------------------- records

@dataclass(frozen=True)
class Source:
    n: int
    hit: Hit
    block: str
    chars: int
    place: str
    citation: str  # search's own line for this hit, without its "1. " prefix


@dataclass(frozen=True)
class Prepared:
    question: str
    messages: list
    sources: tuple
    dropped: tuple  # (rank, hit, chars)
    warnings: tuple


@dataclass(frozen=True)
class Parsed:
    text: str  # cleaned: groups canonical, invalid numbers removed
    cited: tuple  # distinct valid n, first-appearance order
    invalid_citations: int  # invalid numbers, counted per group after de-duplication within the group
    invalid_numbers: tuple  # distinct, sorted
    ambiguous_brackets: int  # D9


@dataclass
class AnswerResult:
    question: str
    status: str
    answer: str
    raw_answer: str
    sources: tuple
    cited: tuple
    dropped: tuple
    invalid_citations: int
    invalid_numbers: tuple
    ambiguous_brackets: int
    refusal_inline: bool
    truncated: bool
    finish_reason: str | None
    warnings: list
    caller: str
    k: int | None
    filters: dict
    model: dict | None
    content_hashes: dict
    ms: dict
    tokens: dict | None
    ts: str
    limits: dict = field(default_factory=lambda: {"max_sources": MAX_SOURCES, "max_chars": MAX_SOURCE_CHARS})

    def to_dict(self) -> dict:
        cited = set(self.cited)

        def src(s: Source) -> dict:
            h = s.hit
            return {"n": s.n, "id": h.id, "rel_path": h.rel_path, "heading_path": h.heading_path, "place": s.place,
                    "citation": s.citation, "score": h.score, "collection": h.collection, "project": h.project,
                    "superseded": h.superseded, "content_hash": self.content_hashes.get(h.id, ""),
                    "chars": s.chars, "cited": s.n in cited}

        by_n = {s.n: s for s in self.sources}
        filters = {"collection": None, "project": None, "superseded": False}
        filters.update(self.filters or {})
        return {
            "schema": SCHEMA,
            "ts": self.ts,
            "caller": self.caller,
            "question": self.question,
            "status": self.status,
            "answer": self.answer,
            "raw_answer": self.raw_answer,
            "cited": list(self.cited),
            "citations": [src(by_n[n]) for n in self.cited if n in by_n],
            "sources": [src(s) for s in self.sources],
            "dropped": [{"rank": rank, "id": h.id, "rel_path": h.rel_path, "heading_path": h.heading_path,
                         "chars": chars} for rank, h, chars in self.dropped],
            "invalid_citations": self.invalid_citations,
            "invalid_numbers": list(self.invalid_numbers),
            "ambiguous_brackets": self.ambiguous_brackets,
            "refusal_inline": self.refusal_inline,
            "truncated": self.truncated,
            "finish_reason": self.finish_reason,
            "warnings": list(self.warnings),
            "k": self.k,
            "filters": filters,
            "model": self.model,
            "adapter": None,  # reserved for P3B-05 (D22)
            "template": {"name": TEMPLATE_NAME, "sha256": TEMPLATE_SHA256},
            "sampling": {"temperature": TEMPERATURE, "seed": SEED, "max_tokens": MAX_TOKENS},
            "limits": dict(self.limits),
            "ms": dict(self.ms),
            "tokens": None if self.tokens is None else dict(self.tokens),
        }


# ---------------------------------------------------------------- prompt

def place(h: Hit) -> str:
    """The place as `search.as_context` writes it. search.py exposes no helper for it, so test A05 compares the
    two for every hit kind and fails if either drifts."""
    if h.sheet:
        return f"sheet {h.sheet}, rows {h.row_start}-{h.row_end}"
    if h.page:
        return f"page {h.page}"
    return f"lines {h.start_line}-{h.end_line}"


def citation(h: Hit) -> str:
    """search's own table line for this hit minus its rank prefix; looked up at call time on purpose."""
    line = _search_mod.as_table([h])
    return line[3:] if line.startswith("1. ") else line


def render_source(n: int, h: Hit) -> str:
    flag = " (SUPERSEDED)" if h.superseded else ""
    body = _search_mod._body_without_citation(h).strip()
    return SOURCE_TEMPLATE.format(n=n, heading=h.heading_path, flag=flag, place=place(h), body=body)


def prepare(question: str, hits: list, *, max_sources: int = MAX_SOURCES, max_chars: int = MAX_SOURCE_CHARS) -> Prepared:
    q = (question or "").strip()
    if not q:
        raise ValueError("the question is empty")
    warnings: list = []
    cands = list(hits)
    if len(cands) > max_sources:
        warnings.append(f"only the first {max_sources} of {len(cands)} hits are given to the model (limit {max_sources})")
        cands = cands[:max_sources]
    rendered = [(n, h, render_source(n, h)) for n, h in enumerate(cands, 1)]
    # Cut from the lowest rank only and never skip a middle hit, so [n] in the answer, [n] in Sources and line n of
    # `memdex search` for the same query and k stay the same chunk (D5).
    keep = len(rendered)
    total = 0
    for i, (_, _, block) in enumerate(rendered):
        total += len(block)
        if total > max_chars:
            keep = max(i, 1)
            break
    sources = tuple(Source(n, h, block, len(block), place(h), citation(h)) for n, h, block in rendered[:keep])
    dropped = tuple((n, h, len(block)) for n, h, block in rendered[keep:])
    if dropped:
        warnings.append(f"context cap: sources {keep + 1}-{len(rendered)} of {len(rendered)} were left out "
                        f"(over {max_chars:,} characters of source text); the answer is based on sources 1-{keep} only")
    if sources and sources[0].chars > max_chars:
        warnings.append(f"source 1 alone is {sources[0].chars:,} characters, over the {max_chars:,} cap; it was kept whole")
    user = USER_TEMPLATE.format(sources="\n\n".join(s.block for s in sources), question=q)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    return Prepared(q, messages, sources, dropped, tuple(warnings))


def build_messages(question: str, hits: list, **cap) -> list:
    return prepare(question, hits, **cap).messages


# ---------------------------------------------------------------- citations

def _code_zones(text: str) -> list:
    """Spans nothing inside is parsed or changed: fenced code (to the end if unclosed), then inline code."""
    zones: list = []
    pos = 0
    while True:
        a = text.find("```", pos)
        if a < 0:
            break
        b = text.find("```", a + 3)
        end = len(text) if b < 0 else b + 3
        zones.append((a, end))
        pos = end
    # Inline code is looked for only between the fenced zones: searched over the whole text, a span starting inside a
    # fence could eat the opening backtick of a real inline span after a mid-line fence close (review r1 F4).
    edges = [0] + [x for z in zones for x in z] + [len(text)]
    for lo, hi in zip(edges[0::2], edges[1::2]):
        for m in re.finditer(r"`[^`\n]+`", text[lo:hi]):
            zones.append((lo + m.start(), lo + m.end()))
    return sorted(zones)


def _in_zone(zones: list, pos: int) -> bool:
    return any(a <= pos < b for a, b in zones)


def _attached(text: str, start: int) -> bool:
    return start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_")


def _group_numbers(body: str):
    """The numbers of one group in order, de-duplicated, or None when a range is unusable (rule 3)."""
    nums: list = []
    for part in re.split(r"\s*[,;]\s*", body.strip()):
        m = _ITEM_RE.fullmatch(part.strip())
        if not m:
            return None
        a = int(m.group(1))
        if m.group(2) is None:
            span = [a]
        else:
            b = int(m.group(2))
            if a < 1 or b < a or b - a > _MAX_RANGE:
                return None
            span = list(range(a, b + 1))
        for n in span:
            if n not in nums:
                nums.append(n)
    return nums


def parse_citations(text: str, n_sources: int) -> Parsed:
    zones = _code_zones(text)
    out: list = []
    pos = 0
    cited: list = []
    invalid_total = 0
    invalid_set: set = set()
    ambiguous = 0
    for m in _GROUP_RE.finditer(text):
        if _in_zone(zones, m.start()):
            continue
        nums = _group_numbers(m.group(1))
        if nums is None:
            ambiguous += 1  # an unusable range stays as text
            continue
        valid = [n for n in nums if 1 <= n <= n_sources]
        bad = [n for n in nums if not 1 <= n <= n_sources]
        attached = _attached(text, m.start())
        if attached and bad:
            ambiguous += 1  # heap[0], args[7]: indexing in prose or code, never an invented citation (D9)
            continue
        out.append(text[pos:m.start()])
        pos = m.end()
        invalid_total += len(bad)
        invalid_set.update(bad)
        for n in valid:
            if n not in cited:
                cited.append(n)
        if valid:
            # `fact[1]` becomes `fact [1]`: a cleaned answer never holds a word-attached group, so strip_citations
            # can leave `heap[0]` alone.
            # Judged on the cleaned text so far: `fact [7][1]` loses `[7]` and its space, so `[1]` must get one back.
            prev = "".join(out)[-1:]
            out.append((" " if prev.isalnum() or prev == "_" else "") + "[" + ", ".join(str(n) for n in valid) + "]")
        else:
            out[-1] = out[-1].rstrip(" \t")  # `fact [7].` -> `fact.`
    out.append(text[pos:])
    return Parsed("".join(out), tuple(cited), invalid_total, tuple(sorted(invalid_set)), ambiguous)


def citation_spans(cleaned: str) -> list:
    """(start, end) of every real citation group in an already-cleaned answer, for P3A-10's links: outside code, not
    attached to a word, not a Markdown link. Word-attached groups and code stay text, as parse_citations left them."""
    zones = _code_zones(cleaned)
    return [(m.start(), m.end()) for m in CANONICAL_CITATION_RE.finditer(cleaned)
            if not _in_zone(zones, m.start()) and not _attached(cleaned, m.start())]


def strip_citations(text: str) -> str:
    """Every citation group, canonical or raw, removed with the spaces before it, for the scorer's fact matching
    (so `[3]` can never satisfy a fact such as `3`). Word-attached groups (`heap[0]`) are left: they are not
    citations, and parse_citations never leaves one in a cleaned answer."""
    zones = _code_zones(text)
    out = ""
    pos = 0
    for m in _GROUP_RE.finditer(text):
        if _in_zone(zones, m.start()) or _attached(text, m.start()) or _group_numbers(m.group(1)) is None:
            continue
        out = (out + text[pos:m.start()]).rstrip(" \t")
        pos = m.end()
    return out + text[pos:]


def is_refusal(text: str) -> bool:
    return _REFUSAL_RE.match((text or "").lstrip(_REFUSAL_LEAD)) is not None


# ---------------------------------------------------------------- the answer

def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _model_dict(model) -> dict | None:
    if model is None:
        return None
    return {"name": getattr(model, "name", None), "file": getattr(model, "file", None),
            "sha256": getattr(model, "sha256", None)}


def answer(question: str, hits: list, chat: "Callable[..., ChatResult] | None", *, model: "ModelSpec | None" = None,
           content_hashes: Mapping | None = None, caller: str = "cli", k: int | None = None,
           filters: Mapping | None = None, retrieval_ms: float | None = None, start_ms: float | None = None,
           chat_extra: dict | None = None, max_sources: int = MAX_SOURCES,
           max_chars: int = MAX_SOURCE_CHARS) -> AnswerResult:
    q = (question or "").strip()
    if not q:
        raise ValueError("the question is empty")
    hashes = dict(content_hashes or {})
    common = dict(caller=caller, k=k, filters=dict(filters or {}), model=_model_dict(model),
                  limits={"max_sources": max_sources, "max_chars": max_chars}, ts=_now())
    if not hits:
        # Nothing to answer from: the model is never called (chat may be None) and the caller never starts it.
        return AnswerResult(question=q, status="no_hits", answer="", raw_answer="", sources=(), cited=(),
                            dropped=(), invalid_citations=0, invalid_numbers=(), ambiguous_brackets=0,
                            refusal_inline=False, truncated=False, finish_reason=None, warnings=[],
                            content_hashes={}, ms={"retrieval": retrieval_ms, "start": start_ms, "generation": None},
                            tokens=None, **{**common, "model": None})
    prep = prepare(q, hits, max_sources=max_sources, max_chars=max_chars)
    # Sampling is passed explicitly and recorded from the same constants, so the log never relies on chat's defaults.
    res = chat(prep.messages, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, seed=SEED, extra=chat_extra)
    raw = res.text
    warnings = list(prep.warnings)
    text = raw
    m = _THINK_RE.match(text)
    if m:
        text = text[m.end():]
        warnings.append(_THINK_WARNING)
    elif text.lstrip().startswith("<think>"):
        warnings.append(_THINK_WARNING)  # unclosed: left as it is (D12)
    parsed = parse_citations(text, len(prep.sources))
    cleaned = parsed.text.strip()
    refused = is_refusal(cleaned)
    if not cleaned:
        status = "empty"
    elif refused:
        status = "refused"
    elif parsed.cited:
        status = "answered"
    else:
        status = "uncited"
    if parsed.invalid_citations:
        warnings.append(f"removed {parsed.invalid_citations} citation number(s) the sources do not have: "
                        + ", ".join(str(n) for n in parsed.invalid_numbers))
    if parsed.ambiguous_brackets:
        warnings.append(f"left {parsed.ambiguous_brackets} bracketed number(s) as text (attached to a word, or a range "
                        "that could not be used; not counted as citations)")
    truncated = res.finish_reason == "length"
    if truncated:
        warnings.append(f"the answer hit the {MAX_TOKENS}-token limit and may be cut off")
    inline = (not refused) and bool(cleaned) and re.search(r"\b" + _REFUSAL_RE.pattern, cleaned, re.IGNORECASE) is not None
    return AnswerResult(
        question=q, status=status, answer=cleaned, raw_answer=raw, sources=prep.sources, cited=parsed.cited,
        dropped=prep.dropped, invalid_citations=parsed.invalid_citations, invalid_numbers=parsed.invalid_numbers,
        ambiguous_brackets=parsed.ambiguous_brackets, refusal_inline=inline, truncated=truncated,
        finish_reason=res.finish_reason, warnings=warnings,
        content_hashes={s.hit.id: hashes[s.hit.id] for s in prep.sources if s.hit.id in hashes},
        ms={"retrieval": retrieval_ms, "start": start_ms, "generation": res.ms},
        tokens={"prompt": res.prompt_tokens, "completion": res.completion_tokens}, **common)


def content_hashes(chroma_collection, ids: Sequence) -> dict:
    """File-level content hash of each chunk's file, read in one `get` (search.Hit does not carry it)."""
    ids = list(ids)
    if not ids:
        return {}
    got = chroma_collection.get(ids=ids, include=["metadatas"])
    out: dict = {}
    for id_, meta in zip(got.get("ids") or [], got.get("metadatas") or []):
        out[str(id_)] = str((meta or {}).get("content_hash", "") or "")
    return out


# ---------------------------------------------------------------- output

def _footer(r: AnswerResult) -> str:
    name = (r.model or {}).get("name") or "-"
    gen = r.ms.get("generation")
    secs = "-" if gen is None else f"{gen / 1000.0:.1f}"
    return f"({r.status}; model {name}; {len(r.cited)} of {len(r.sources)} sources cited; {secs} s)"


def format_text(result: AnswerResult) -> str:
    r = result
    if r.status == "no_hits":
        return f"MemDex: no results for: {r.question} - nothing to answer from; the model was not started."

    def line(s: Source) -> str:
        return f"[{s.n}] {s.citation}"

    allsrc = [line(s) for s in r.sources]
    if r.status == "answered":
        by_n = {s.n: s for s in r.sources}
        out = [r.answer, "", "Sources:"] + [line(by_n[n]) for n in r.cited if n in by_n]
        rest = [line(s) for s in r.sources if s.n not in set(r.cited)]
        if rest:
            out += ["Also given to the model, not cited:"] + rest
    elif r.status == "uncited":
        out = [r.answer, "", "the model gave no source - check it against the sources below", "Sources:"] + allsrc
    elif r.status == "refused":
        out = [r.answer, "", "Searched (the answer was not found in these):"] + allsrc
    else:
        out = ["the model returned an empty answer", "", "Sources:"] + allsrc
    return "\n".join(out + ["", _footer(r)])


# ---------------------------------------------------------------- answers log (G-029 item 7)

def answers_log_path(cfg: "Config") -> Path:
    return cfg.data_dir / "logs" / "answers.jsonl"


def log_answer(cfg: "Config", result: AnswerResult) -> dict:
    """Append one line. Question, answer and raw answer are kept; source text is not (ids + content_hash name it)."""
    rec = result.to_dict()
    path = answers_log_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def read_answers(cfg: "Config", n: int = 5) -> list:
    """Newest first; a line that does not parse is skipped, as in querylog."""
    path = answers_log_path(cfg)
    if not path.is_file():
        return []
    out: list = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(ln)
        except ValueError:
            continue
        if isinstance(e, dict):
            out.append(e)
    out.reverse()
    return out[: max(0, int(n))]


def summarise(record: dict) -> str:
    model = (record.get("model") or {}).get("name") or "-"
    cited = len(record.get("cited") or [])
    given = len(record.get("sources") or [])
    return (f"{record.get('ts', '')}  {record.get('status', '')}  {model}  cited {cited}/{given}  "
            f"{str(record.get('question', ''))[:70]}")
