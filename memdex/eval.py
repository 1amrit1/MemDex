"""Retrieval eval: a YAML list of questions with the file (and optionally heading) a good answer lives in.

recall@k = share of questions whose expected chunk appears in the top k. MRR = mean of 1/rank of the
first match.

memdex eval scores every question twice: by exact (brute-force) search over the stored vectors, and by the
HNSW search MemDex actually serves. The EXACT score is the judged number: a baseline "must not fall below"
rule is applied to it (G-003, ASOH 2026-11-29). The questions where the two differ show whether the search is
wide enough (P1-04).

Question file (YAML):
    k: 5
    questions:
      - q: what must happen before any write step
        collection: rules            # optional filter, like the CLI
        project: CLAUDE              # optional filter
        expect:                      # any one match counts
          - { rel_path: CLAUDE.md, heading: "1.4" }
          - { rel_path: CLAUDE.md, heading: "1.3" }
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import yaml

from memdex import store
from memdex.config import Config
from memdex.exact import ExactIndex
from memdex.search import Hit, build_where, search


class EvalError(ValueError):
    pass


@dataclass(frozen=True)
class Expectation:
    rel_path: str
    heading: str = ""


@dataclass(frozen=True)
class Question:
    q: str
    expect: tuple[Expectation, ...]
    collection: str | None = None
    project: str | None = None
    note: str = ""


@dataclass
class EvalResult:
    k: int
    rows: list[dict] = field(default_factory=list)
    ran_at: str = ""
    source: str = ""
    # Set by run_paired_eval only: this result is then the EXACT score and `hnsw` is the search's own.
    hnsw: "EvalResult | None" = None
    agreement: dict | None = None
    search_info: dict | None = None
    baseline: dict | None = None

    @property
    def n(self) -> int:
        return len(self.rows)

    @property
    def hits(self) -> int:
        return sum(1 for r in self.rows if r["hit"])

    @property
    def recall(self) -> float:
        return round(self.hits / self.n, 4) if self.n else 0.0

    @property
    def mrr(self) -> float:
        return round(sum(1.0 / r["rank"] for r in self.rows if r["rank"]) / self.n, 4) if self.n else 0.0

    def as_dict(self) -> dict:
        out = {
            "k": self.k,
            "n": self.n,
            "hits": self.hits,
            "recall_at_k": self.recall,
            "mrr": self.mrr,
            "ran_at": self.ran_at,
            "source": self.source,
            "rows": self.rows,
        }
        if self.hnsw is None:
            return out
        info = self.search_info or {}
        out.update(
            schema=2,
            judged_on="exact",
            hnsw={
                "hits": self.hnsw.hits,
                "recall_at_k": self.hnsw.recall,
                "mrr": self.hnsw.mrr,
                "ef_search": info.get("ef_search"),
                "wanted_ef_search": info.get("wanted_ef_search"),
                "rows": self.hnsw.rows,
            },
            agreement=self.agreement,
            exact_cost={"vectors": info.get("vectors"), "load_s": info.get("exact_load_s"), "search_s": info.get("exact_search_s")},
        )
        if self.baseline is not None:
            out["baseline"] = self.baseline
        return out


def load_questions(path: Path) -> tuple[int, list[Question]]:
    if not Path(path).is_file():
        raise EvalError(f"eval file not found: {path} (see eval.example.yaml)")
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw = data.get("questions") or []
    if not raw:
        raise EvalError(f"no questions in {path}")
    questions = []
    for n, item in enumerate(raw, 1):
        if not isinstance(item, dict) or not item.get("q"):
            raise EvalError(f"question #{n} has no q")
        exp = []
        for e in item.get("expect") or []:
            if isinstance(e, str):
                exp.append(Expectation(rel_path=e))
            elif isinstance(e, dict) and e.get("rel_path"):
                exp.append(Expectation(rel_path=str(e["rel_path"]), heading=str(e.get("heading") or "")))
            else:
                raise EvalError(f"question #{n}: each expect needs rel_path")
        if not exp:
            raise EvalError(f"question #{n} has no expect")
        questions.append(
            Question(
                q=str(item["q"]).strip(),
                expect=tuple(exp),
                collection=item.get("collection"),
                project=item.get("project"),
                note=str(item.get("note") or ""),
            )
        )
    return int(data.get("k") or 5), questions


def matches(hit: Hit, exp: Expectation) -> bool:
    want = exp.rel_path.replace("\\", "/").lower()
    got = hit.rel_path.replace("\\", "/").lower()
    if not (got == want or got.endswith("/" + want)):
        return False
    return (exp.heading.lower() in hit.heading_path.lower()) if exp.heading else True


SearchFn = Callable[[str, int, "str | None", "str | None"], list[Hit]]


def run_eval(questions: list[Question], search_fn: SearchFn, k: int, source: str = "") -> EvalResult:
    result = EvalResult(k=k, ran_at=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"), source=source)
    for q in questions:
        hits = search_fn(q.q, k, q.collection, q.project)
        rank = next((i for i, h in enumerate(hits, 1) if any(matches(h, e) for e in q.expect)), None)
        result.rows.append(
            {
                "q": q.q,
                "collection": q.collection,
                "project": q.project,
                "expect": [e.rel_path + (f" > *{e.heading}*" if e.heading else "") for e in q.expect],
                "hit": rank is not None,
                "rank": rank,
                "top": [{"rel_path": h.rel_path, "heading_path": h.heading_path, "score": h.score} for h in hits[:3]],
                "note": q.note,
                "ids": [h.id for h in hits],
                "scores": [h.score for h in hits],
            }
        )
    return result


# float32 resolution. The rule (ASOH's 165/165 check, P1-04 fix round 2): a coin-flip tie at the k-th slot is
# exempt from BOTH the count and the named list, so `slots_agree < slots` always comes with a named question.
TIE_TOLERANCE = 1e-6


def _only_boundary_tie(er: dict, ar: dict) -> bool:
    """True when the top-k id sets differ only by ids whose scores sit within TIE_TOLERANCE of the k-th exact score.

    Two chunks with equal scores (duplicate text) can swap places at slot k and k+1 in either search; counting
    that as a DIFF would fail the agreement check for no search fault. Counted as order-only instead (F8).
    Only a true swap qualifies: the same number of ids missing as extra, and at least one (a short HNSW list
    is a search fault, not a tie; review r2 F2).
    """
    if not er["scores"]:
        return False
    kth = min(er["scores"])
    e, a = er["ids"], ar["ids"]
    exact_score = dict(zip(e, er["scores"]))
    approx_score = dict(zip(a, ar["scores"]))
    missing = [exact_score[i] for i in e if i not in set(a)]
    extra = [approx_score[i] for i in a if i not in set(e)]
    if not missing or len(missing) != len(extra):
        return False
    return all(abs(sc - kth) <= TIE_TOLERANCE for sc in missing + extra)


def agreement(exact: EvalResult, approx: EvalResult) -> dict:
    """Where the HNSW search and the exact search disagree, question by question.

    A question is flagged when the expected hit's rank differs or the top-k id SET differs. A difference in
    order alone is only counted (`order_only`): float32 against float64 near-ties would otherwise flag noise.
    """
    slots = agree = order_only = 0
    differ: list[int] = []
    detail: list[dict] = []
    for n, (er, ar) in enumerate(zip(exact.rows, approx.rows), 1):
        e, a = er["ids"], ar["ids"]
        found = len(set(e) & set(a))
        slots += len(e)
        if er["rank"] == ar["rank"] and set(e) != set(a) and _only_boundary_tie(er, ar):
            agree += len(e)  # F1: an exempt tie counts as agreeing, so the count and the named list cannot disagree
            order_only += 1  # F8: a swap at the k-th slot between equal scores is not a search fault
            continue
        agree += found
        if er["rank"] != ar["rank"] or set(e) != set(a):
            differ.append(n)
            ar_score = dict(zip(a, ar["scores"]))
            er_score = dict(zip(e, er["scores"]))
            detail.append(
                {
                    "n": n,
                    "q": er["q"],
                    "rank_exact": er["rank"],
                    "rank_hnsw": ar["rank"],
                    "found": found,
                    "of": len(e),
                    "missing": [{"id": i, "score": er_score[i]} for i in e if i not in set(a)],
                    "extra": [{"id": i, "score": ar_score[i]} for i in a if i not in set(e)],
                }
            )
        elif e != a:
            order_only += 1
    return {"slots_agree": agree, "slots": slots, "questions_differ": differ, "order_only": order_only, "detail": detail}


class _MemoEmbedder:
    """Embeds each distinct text once, so both passes use one query vector and a disagreement can only come
    from the search, never from the query (P1-04 D5)."""

    def __init__(self, embedder) -> None:
        self._embedder = embedder
        self._cache: dict[str, list[float]] = {}

    def embed(self, texts: list[str]) -> list[list[float]]:
        for t in texts:
            if t not in self._cache:
                self._cache[t] = self._embedder.embed([t])[0]
        return [self._cache[t] for t in texts]


def run_paired_eval(questions: list[Question], k: int, embedder, coll, source: str = "", on_search=None) -> EvalResult:
    """Score every question by exact search and by the served HNSW search. The returned result IS the exact
    one (the judged score); `.hnsw` holds the search's own and `.agreement` the difference.

    `on_search(q, hits, ms, k, collection, project)` is called once per question for the HNSW pass only, so a
    caller can write its query log; the exact pass is never logged.
    """
    memo = _MemoEmbedder(embedder)
    ex = ExactIndex.load(coll)

    def hnsw_fn(q, kk, c, p):
        t0 = time.perf_counter()
        hits = search(memo, coll, q, k=kk, collection=c, project=p, include_superseded=False)
        ms = (time.perf_counter() - t0) * 1000
        if on_search is not None:
            on_search(q, hits, ms, kk, c, p)
        return hits

    def exact_fn(q, kk, c, p):
        q = q.strip()  # as search() does, so the memo never embeds two strings for one question
        if not q:
            return []
        return ex.search(memo.embed([q])[0], kk, build_where(c, p, False))

    approx = run_eval(questions, hnsw_fn, k, source=source)  # first, so the logged latency includes the embedding as before
    result = run_eval(questions, exact_fn, k, source=source)
    result.hnsw = approx
    result.agreement = agreement(result, approx)
    result.search_info = {
        "ef_search": ((coll.configuration or {}).get("hnsw") or {}).get("ef_search"),
        "wanted_ef_search": store.SEARCH_CONFIG.get("ef_search"),
        "vectors": len(ex),
        "exact_load_s": round(ex.load_seconds, 3),
        "exact_search_s": round(ex.search_seconds, 3),
    }
    return result


def validate_baseline(base: object, path: str) -> dict:
    """Check that `base` is shaped like a result saved by `memdex eval`; raise EvalError naming the file and what is missing."""
    hint = "pass a data\\eval\\last_result*.json file written by memdex eval"
    if not isinstance(base, dict):
        raise EvalError(f"{path} is not a result saved by memdex eval (the top level is not an object) - {hint}")
    missing = []
    if not isinstance(base.get("k"), int) or isinstance(base.get("k"), bool):
        missing.append("k")
    for key in ("hits", "mrr"):
        if not isinstance(base.get(key), (int, float)) or isinstance(base.get(key), bool):
            missing.append(key)
    rows = base.get("rows")
    if not isinstance(rows, list) or not all(isinstance(r, dict) and isinstance(r.get("q"), str) for r in rows):
        missing.append("rows (a list of questions, each with a q)")
    if missing:
        raise EvalError(f"{path} is not a result saved by memdex eval (missing or wrong: {', '.join(missing)}) - {hint}")
    return base


def compare_to_baseline(result: dict, baseline: dict, baseline_path: str) -> dict:
    """BELOW / HELD / ABOVE on recall (hits), with every rank change; NOT COMPARABLE when the question set or k differs.

    Works on dicts so it reads saved files. A baseline counts as exact when it says so (`judged_on`) or came
    from the exact-raw scripts (`source`). An older file's score is the search's own, so it is judged
    NOT COMPARABLE ("search-scored baseline", ASOH G-023); its rank changes are still listed.
    """
    exact_base = baseline.get("judged_on") == "exact" or baseline.get("source") == "exact-raw"
    out = {
        "file": baseline_path,
        "hits": baseline.get("hits"),
        "mrr": baseline.get("mrr"),
        "exact": exact_base,
        "hits_now": result.get("hits"),
        "mrr_now": result.get("mrr"),
        "changes": [],
    }
    now_q = [r["q"] for r in result.get("rows", [])]
    base_rows = {r["q"]: r for r in baseline.get("rows", [])}
    if set(now_q) != set(base_rows) or baseline.get("k") != result.get("k"):
        out.update(verdict="NOT COMPARABLE", added=len(set(now_q) - set(base_rows)), removed=len(set(base_rows) - set(now_q)))
        if baseline.get("k") != result.get("k"):
            out["k_differs"] = [baseline.get("k"), result.get("k")]
        if not exact_base:
            out["reason"] = "search-scored baseline"
        return out
    for n, r in enumerate(result["rows"], 1):
        before = base_rows[r["q"]].get("rank")
        if before != r["rank"]:
            out["changes"].append({"n": n, "q": r["q"], "rank_before": before, "rank_now": r["rank"]})
    if not exact_base:
        out["verdict"] = "NOT COMPARABLE"
        out["reason"] = "search-scored baseline"
        return out
    b, h = baseline.get("hits", 0), result.get("hits", 0)
    out["verdict"] = "BELOW" if h < b else "ABOVE" if h > b else "HELD"
    return out


def save_result(cfg: Config, result: EvalResult) -> Path:
    cfg.eval_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.eval_dir / "last_result.json"
    path.write_text(json.dumps(result.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_last(cfg: Config) -> dict | None:
    try:
        return json.loads((cfg.eval_dir / "last_result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
