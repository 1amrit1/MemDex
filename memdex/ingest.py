"""Walk the configured sources, chunk every file, embed the chunks locally, and write them to the store.

Milestone 3: ingest is INCREMENTAL by default. Every file is read and hashed first, and only files whose
fingerprint changed are re-embedded; files that were deleted or are no longer included are purged. A FULL
rebuild happens on `--full`, when there is no index, or when the index manifest (chunker/extractor code,
chunk size, embedding model, schema) differs from what this run would build. Orphan HNSW folders left by
rebuilds are pruned. The oracle for all of it: an incremental index equals a full rebuild of the same tree.
That oracle is about CONTENT (ids, text, metadata, vectors). The HNSW graph is never equal to a full rebuild's,
and it stays sound only because a re-embedded chunk is written as delete-then-upsert, never as an upsert onto
an id that exists (P1-04 DEBUG r4, G-023 item 1, P1-16).

A file that cannot be indexed (an image-only PDF, a locked PDF, workbook or Word document) is skipped with a WARNING, never an
exception: the run continues, and the report carries the message to show (runbook 4.8 D13/D16). The one
failure that is not per-file, PyMuPDF or openpyxl being absent, is checked before anything is purged or wiped.

Phase 2: the code store (`ingest --code`) is planned by `plan_code_ingest` and written by the same `_apply` as the
docs, so P1-16's delete-then-upsert holds for both. It rebuilds itself in full when its tombstones pass 25%
(`tombstones_over`); the docs index only gets the hint.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from memdex import chunker, codechunk, extract, extract_docx, extract_xlsx, store
from memdex.chunker import chunk_markdown, chunk_pages, chunk_sheets, chunk_word, doc_date, is_superseded
from memdex.codechunk import CODE_MAX_CHARS, chunk_code
from memdex.config import CODE_LABEL, CODE_LANGUAGES, MAX_CODE_BYTES, Config, Source, check_code_sources
from memdex.embedder import Embedder, ModelMissing
from memdex.extract import (
    ExtractError,
    ExtractorMissing,
    PdfSupportMissing,
    extractor_version,
    internal_message,
    kind_of,
    pdf_available,
    read_document,
)
from memdex.extract_xlsx import XlsxSupportMissing, xlsx_available

BATCH = 64
INDEX_SCHEMA = 2  # bump when chunk metadata or the id scheme changes: forces exactly one full rebuild
COMPACT_HINT = 0.25  # `status` recommends --full when HNSW deletes (tombstones, never reused) exceed this share
CODE_INDEX_SCHEMA = 1  # bump when code chunk metadata or the code id scheme changes: forces one full code rebuild


def tombstones_over(deletes: int, chunks: int) -> bool:
    """The one tombstone rule. The docs `status` turns it into a hint; the code planner turns it into a rebuild."""
    return deletes > COMPACT_HINT * max(chunks, 1)


class NothingToIngest(RuntimeError):
    pass


@dataclass
class IngestReport:
    files: int = 0
    chunks: int = 0
    truncated: int = 0  # chunks embedded THIS run that the model truncated
    by_collection: Counter = field(default_factory=Counter)
    by_project: Counter = field(default_factory=Counter)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[dict] = field(default_factory=list)  # [{rel_path, path, status, code, message}]
    seconds: float = 0.0
    max_chars: int = 0
    finished_at: str = ""
    mode: str = "full"  # "incremental" | "full"
    reason: str = ""  # why a full rebuild happened ("" when incremental)
    files_new: int = 0
    files_changed: int = 0
    files_unchanged: int = 0
    files_purged: int = 0
    purged: list[dict] = field(default_factory=list)  # [{rel_path, why}], why = deleted | excluded | unreadable
    chunks_embedded: int = 0
    chunks_updated: int = 0  # metadata-only updates, no embedding
    chunks_deleted: int = 0  # chunks that left the index: purged files, extra ordinals
    chunks_replaced: int = 0  # existing ids re-embedded: deleted, then upserted (one HNSW tombstone each)
    search_config: dict = field(default_factory=dict)
    orphans: dict = field(default_factory=dict)  # {removed, left, bytes}

    def as_dict(self) -> dict:
        d = asdict(self)
        d["by_collection"] = dict(sorted(self.by_collection.items()))
        d["by_project"] = dict(sorted(self.by_project.items()))
        d["seconds"] = round(self.seconds, 1)
        return d


def discover(source: Source) -> Iterator[tuple[Path, str]]:
    for path in sorted(source.path.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(source.path).as_posix()
        if source.wants(rel):
            yield path, rel


def _warning(rel: str, path: Path, code: str, status: int, message: str) -> dict:
    return {"rel_path": rel, "path": str(path), "status": status, "code": code, "message": message}


def _preflight(cfg: Config) -> None:
    """Everything that must be true BEFORE anything is purged or the index is wiped."""
    for kind, available, missing in (("pdf", pdf_available, PdfSupportMissing), ("xlsx", xlsx_available, XlsxSupportMissing)):
        if any(kind in s.types for s in cfg.sources) and not available():
            raise missing()


def _code_hash() -> str:
    """Fingerprint of the code that decides what a chunk is. Line endings are normalised first: ASOH's tree
    flips between LF and CRLF (git autocrlf, editors), and a flip alone must not force a full rebuild."""
    raw = b"".join(Path(m.__file__).read_bytes().replace(b"\r\n", b"\n") for m in (chunker, extract, extract_xlsx, extract_docx))
    return hashlib.sha256(raw).hexdigest()[:16]


def manifest_for(cfg: Config, embedder_id: str) -> dict:
    """What an index built by this code, with these settings, would record about itself."""
    code = _code_hash()
    return {"schema": INDEX_SCHEMA, "max_chars": cfg.max_chars, "embedder": embedder_id, "code": code}


@dataclass
class PlannedFile:
    key: str  # chunk-id prefix f"{s_idx}:{rel}"
    s_idx: int
    source: Source
    path: Path
    rel: str
    doc: object
    collection: str
    fingerprint: dict
    status: str  # new | changed | unchanged
    kind: str = "text"  # "text" | "pdf" | "xlsx" | "docx", from extract.kind_of
    chunks: list = field(default_factory=list)  # filled only for new / changed files

    @property
    def is_pdf(self) -> bool:
        return self.kind == "pdf"


@dataclass
class IngestPlan:
    full_reason: str  # "" = incremental
    files: list[PlannedFile]
    purge: dict[str, tuple[str, str]]  # key -> (rel, why)
    stored: dict[str, list[tuple[str, dict]]]  # key -> [(id, meta)], empty in full mode
    warnings: list[dict]
    skipped: list[tuple[str, str]]
    manifest: dict
    prev_deletes: int = 0


def _intact(rows: list[tuple[str, dict]] | None, key: str, fp: dict) -> bool:
    """A file is unchanged only if its stored rows are exactly key#0..n-1 and every fingerprint field matches."""
    if not rows:
        return False
    n = rows[0][1].get("n_chunks")
    if not isinstance(n, int) or len(rows) != n:
        return False
    if {i for i, _ in rows} != {f"{key}#{k}" for k in range(n)}:
        return False
    return all(m.get("n_chunks") == n and all(m.get(k) == v for k, v in fp.items()) for _, m in rows)


def _chunk_meta(pf: PlannedFile, ch, i: int) -> dict:
    text = pf.doc.text
    meta = {
        "path": str(pf.path),
        "rel_path": pf.rel,
        "source": str(pf.source.path),
        "project": pf.source.name,
        "collection": pf.collection,
        # A workbook's cells are data, not a header: a status column holding SUPERSEDED in rows 1-9 would
        # otherwise hide the whole file from search, and a date cell would become the "document date".
        "doc_date": "" if pf.kind == "xlsx" else doc_date(text),
        "superseded": False if pf.kind == "xlsx" else is_superseded(text),
        "content_hash": pf.doc.content_hash,
        "heading_path": ch.heading_path,
        "start_line": ch.start_line,
        "end_line": ch.end_line,
        "chunk": i,
        "n_chunks": len(pf.chunks),
    }
    if pf.is_pdf:  # only PDF chunks carry `page` and `extractor`, so Markdown chunks stay exactly as they were
        meta["page"] = ch.page
        meta["extractor"] = pf.fingerprint["extractor"]
    elif pf.kind == "xlsx":  # likewise only workbook chunks carry sheet and row range, so the others stay byte-identical
        meta["sheet"] = ch.sheet
        meta["row_start"] = ch.row_start
        meta["row_end"] = ch.row_end
        meta["extractor"] = pf.fingerprint["extractor"]
    return meta


def _full_reason(want: dict, have: dict | None, coll, full: bool) -> str:
    """Why this run must rebuild everything, or "" for an incremental run. Shared by the docs and code planners."""
    if full:
        return "--full"
    if coll is None:
        return "no index"
    if have is None:
        return "index has no manifest (built before M3)"
    diff = sorted(k for k in want if want[k] != have.get(k))
    return "settings changed: " + ", ".join(diff) if diff else ""


def _stored_rows(coll) -> dict[str, list[tuple[str, dict]]]:
    stored: dict[str, list[tuple[str, dict]]] = {}
    got = coll.get(include=["metadatas"])
    for i, m in zip(got["ids"], got["metadatas"]):
        stored.setdefault(i.rsplit("#", 1)[0], []).append((i, m))
    return stored


def _purge_map(stored: dict, planned_keys: set[str], unreadable: set[str]) -> dict[str, tuple[str, str]]:
    purge: dict[str, tuple[str, str]] = {}
    for key, rows in stored.items():
        if key in planned_keys:
            continue
        meta = rows[0][1]
        rel = meta.get("rel_path") or key.split(":", 1)[-1]
        if key in unreadable:
            why = "unreadable"
        elif meta.get("path") and Path(meta["path"]).exists():
            why = "excluded"
        else:
            why = "deleted"
        purge[key] = (rel, why)
    return purge


def _check_collisions(stored: dict, files: list) -> None:
    owner = {i: k for k, rows in stored.items() for i, _ in rows}
    for pf in files:
        for i in range(len(pf.chunks)):
            other = owner.get(f"{pf.key}#{i}")
            if other not in (None, pf.key):
                raise RuntimeError(f"chunk id collision: {pf.key}#{i} already belongs to {other}")


def plan_ingest(cfg: Config, coll, embedder_id: str, full: bool = False) -> IngestPlan:
    """Read, hash and classify every file. Writes nothing: `ingest` and `status` share it so they cannot disagree."""
    want = manifest_for(cfg, embedder_id)
    have = store.read_manifest(coll) if coll is not None else None
    full_reason = _full_reason(want, have, coll, full)
    stored = {} if full_reason else _stored_rows(coll)

    warnings: list[dict] = []
    skipped: list[tuple[str, str]] = []
    unreadable: set[str] = set()
    files: list[PlannedFile] = []
    for s_idx, source in enumerate(cfg.sources):
        for path, rel in discover(source):
            key = f"{s_idx}:{rel}"
            kind = kind_of(path)
            if kind == "docx" and path.name.startswith("~$"):
                # Word's owner/lock file while a document is open: ~160 bytes, not a document. Without this it
                # would raise a docx_corrupt warning on every ingest for as long as ASOH has the file open.
                skipped.append((str(path), "Word lock file, not a document"))
                continue
            try:
                doc = read_document(path)
            except OSError as exc:
                skipped.append((str(path), str(exc)))
                unreadable.add(key)
                continue
            except ExtractError as exc:
                warnings.append(_warning(rel, path, exc.code, exc.status, exc.message))
                unreadable.add(key)
                continue
            except ExtractorMissing:
                raise
            except Exception as exc:  # noqa: BLE001 - one bad PDF or workbook must not strand a half-built index
                if kind == "text":
                    raise
                warnings.append(_warning(rel, path, f"{kind}_internal", 500, internal_message(path.name, exc)))
                unreadable.add(key)
                continue
            collection = source.collection_for(rel)
            fp = {
                "content_hash": doc.content_hash, "collection": collection,
                "project": source.name, "path": str(path), "source": str(source.path),
            }
            if kind in ("pdf", "xlsx"):
                # Word is read by MemDex's own stdlib code, which the code hash already covers; stamping it with
                # extractor_version() would label its chunks with the PyMuPDF version.
                fp["extractor"] = extractor_version(kind)
            status = "unchanged" if _intact(stored.get(key), key, fp) else ("changed" if key in stored else "new")
            pf = PlannedFile(key, s_idx, source, path, rel, doc, collection, fp, status, kind)
            if status != "unchanged":
                if kind == "pdf":
                    pf.chunks = chunk_pages(doc, title=rel, max_chars=cfg.max_chars)
                elif kind == "xlsx":
                    pf.chunks = chunk_sheets(doc, title=rel, max_chars=cfg.max_chars)
                elif kind == "docx":
                    pf.chunks = chunk_word(doc, title=rel, max_chars=cfg.max_chars)
                else:
                    pf.chunks = chunk_markdown(doc.text, title=rel, max_chars=cfg.max_chars)
                if not pf.chunks:
                    skipped.append((str(path), "no content"))
                    unreadable.add(key)
                    continue
            warnings.extend(_warning(rel, path, w["code"], w["status"], w["message"]) for w in doc.warnings)
            files.append(pf)

    purge = _purge_map(stored, {pf.key for pf in files}, unreadable)
    _check_collisions(stored, files)
    prev = 0 if full_reason else int((have or {}).get("deletes_since_full") or 0)
    return IngestPlan(full_reason, files, purge, stored, warnings, skipped, want, prev)


def save_report(cfg: Config, report: IngestReport, path: Path | None = None) -> None:
    try:
        (path or cfg.last_ingest_path).write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")
    except OSError:
        pass  # the report is a convenience for the UI, never a reason to fail an ingest


def _batches(items: list, n: int = BATCH):
    for i in range(0, len(items), n):
        yield items[i:i + n]


def _apply(plan: IngestPlan, coll, embedder, report: IngestReport, meta_fn) -> None:
    """Purge, compare and write one store from a plan. The docs and the code ingest both call it, so P1-16's
    delete-then-upsert rule has one home and cannot drift between them."""
    # 1. purge files that are gone, no longer included, or unreadable (a full rebuild would drop them too)
    purge_ids = [i for key in plan.purge for i, _ in plan.stored[key]]
    for batch in _batches(purge_ids, 500):
        coll.delete(ids=batch)
    report.chunks_deleted += len(purge_ids)
    report.files_purged = len(plan.purge)
    report.purged = [{"rel_path": rel, "why": why} for rel, why in plan.purge.values()]

    # 2. changed files: compare ordinal by ordinal against what is stored
    old_docs: dict[str, str] = {}
    changed_ids = [i for pf in plan.files if pf.status == "changed" for i, _ in plan.stored[pf.key]]
    for batch in _batches(changed_ids, 500):
        got = coll.get(ids=batch, include=["documents"])
        old_docs.update(zip(got["ids"], got["documents"]))

    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict] = []
    upd_ids: list[str] = []
    upd_metas: list[dict] = []

    # Ids in the collection right now that this run may re-embed (one writer: the plan read them all).
    present = {i for pf in plan.files if pf.status == "changed" for i, _ in plan.stored[pf.key]}

    def flush() -> None:
        # Delete-then-upsert, NEVER an upsert onto an id that exists (G-023 item 1, ASOH 2026-12-07; P1-16).
        # Chroma 1.5.9 applies that upsert as an in-place HNSW update which rewires the neighbours' links, and the
        # unpersisted tail is replayed in a random order on every open, so chunks become unreachable at any ef
        # (P1-04 DEBUG r4). A delete leaves one tombstone, which is harmless and counted in deletes_since_full.
        # Embed first, so the delete->upsert gap is one call and an embedding error deletes nothing. A crash in
        # the gap leaves the file's ids incomplete, `_intact` fails, and the next ingest re-ingests the file.
        # Upsert, not add: Chroma's add of an existing id drops the record (P1-07 I21), and upsert writes either way.
        if ids:
            vectors = embedder.embed(docs)
            existing = [i for i in ids if i in present]
            if existing:
                coll.delete(ids=existing)
                present.difference_update(existing)
                report.chunks_replaced += len(existing)
            coll.upsert(ids=list(ids), documents=list(docs), metadatas=list(metas), embeddings=vectors)
            report.chunks_embedded += len(ids)
            ids.clear(), docs.clear(), metas.clear()

    def flush_updates() -> None:
        if upd_ids:
            coll.update(ids=list(upd_ids), metadatas=list(upd_metas))
            report.chunks_updated += len(upd_ids)
            upd_ids.clear(), upd_metas.clear()

    def queue(cid: str, text: str, meta: dict) -> None:
        if embedder.truncated(text):
            report.truncated += 1
        ids.append(cid), docs.append(text), metas.append(meta)
        if len(ids) >= BATCH:
            flush()

    for pf in plan.files:
        if pf.status == "unchanged":
            n = plan.stored[pf.key][0][1]["n_chunks"]
            report.files_unchanged += 1
            report.chunks += n
            report.by_collection[pf.collection] += n
            report.by_project[pf.source.name] += n
        else:
            report.files_new += pf.status == "new"
            report.files_changed += pf.status == "changed"
            report.chunks += len(pf.chunks)
            report.by_collection[pf.collection] += len(pf.chunks)
            report.by_project[pf.source.name] += len(pf.chunks)
            old = dict(plan.stored.get(pf.key, ()))
            for i, ch in enumerate(pf.chunks):
                cid = f"{pf.key}#{i}"
                meta = meta_fn(pf, ch, i)
                stale_keys = cid in old and bool(set(old[cid]) - set(meta))
                if cid in old and old_docs.get(cid) == ch.text and not stale_keys:
                    if old[cid] != meta:  # same text: the vector stays, only the metadata moves
                        upd_ids.append(cid), upd_metas.append(meta)
                        if len(upd_ids) >= BATCH:
                            flush_updates()
                else:  # new or different text, or stale keys (update() merges keys, so a dropped key would
                    queue(cid, ch.text, meta)  # survive): re-embedded, and flush() deletes the old id first
            keep = {f"{pf.key}#{k}" for k in range(len(pf.chunks))}
            extra = [i for i in old if i not in keep]
            for batch in _batches(extra, 500):
                coll.delete(ids=batch)
            report.chunks_deleted += len(extra)
        report.files += 1
    flush()
    flush_updates()


def _finish(plan: IngestPlan, coll, report: IngestReport, started: float) -> None:
    # Last, so a crashed full rebuild leaves no manifest and the next run starts over.
    deletes = 0 if plan.full_reason else plan.prev_deletes + report.chunks_deleted + report.chunks_replaced
    store.write_manifest(coll, {**plan.manifest, "deletes_since_full": deletes})
    report.seconds = time.perf_counter() - started
    report.finished_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def run_ingest(cfg: Config, embedder: Embedder, client, full: bool = False) -> IngestReport:
    if not cfg.sources:
        raise NothingToIngest("no sources: add folders to memdex.yaml or create a project in the UI")
    if not embedder.is_present():  # check before touching the old index
        raise ModelMissing(f"embedding model not found in {embedder.model_path} - run: memdex fetch-model")

    _preflight(cfg)

    started = time.perf_counter()
    report = IngestReport(max_chars=cfg.max_chars)
    report.orphans = store.prune_orphan_segments(cfg.index_dir)
    coll = store.get_collection(client)
    embedder_id = getattr(embedder, "MODEL_ID", type(embedder).__name__)
    plan = plan_ingest(cfg, coll, embedder_id, full)  # every read happens before the first write
    report.mode, report.reason = ("full", plan.full_reason) if plan.full_reason else ("incremental", "")
    report.warnings, report.skipped = plan.warnings, plan.skipped
    if plan.full_reason:  # the ONLY wipe, after every file has been read
        coll = store.reset_collection(client)
    report.search_config = store.ensure_search_config(coll)

    _apply(plan, coll, embedder, report, _chunk_meta)
    _finish(plan, coll, report, started)
    save_report(cfg, report)
    return report


def index_status(cfg: Config, coll) -> dict:
    """What the next `ingest` would do, from the same plan `ingest` uses. Read-only."""
    from memdex import embedder as embedder_module  # looked up at call time: tests and the CLI swap the class

    return _status(cfg, plan_ingest(cfg, coll, embedder_module.Embedder.MODEL_ID), coll, cfg.index_dir, last_ingest(cfg))


def _status(cfg: Config, plan: IngestPlan, coll, index_dir: Path, last: dict | None) -> dict:
    """The status dict for one store, from the plan its ingest would use. Shared by the docs and the code store."""
    by_status = {s: sorted(pf.rel for pf in plan.files if pf.status == s) for s in ("new", "changed", "unchanged")}
    purged = {why: sorted(rel for rel, w in plan.purge.values() if w == why) for why in ("deleted", "excluded", "unreadable")}
    chunks = coll.count()
    indexed = len(plan.stored) if not plan.full_reason else store.summarize(coll)["files"]
    deletes = int((store.read_manifest(coll) or {}).get("deletes_since_full") or 0)
    seg = store.vector_segment_folders(index_dir)
    ef = ((coll.configuration or {}).get("hnsw") or {}).get("ef_search")
    return {
        "index_dir": str(index_dir),
        "mode": "full" if plan.full_reason else "incremental",
        "full_reason": plan.full_reason,
        "files": {
            "indexed": indexed,
            "to_index": len(plan.files),
            "unchanged": len(by_status["unchanged"]),
            "changed": [] if plan.full_reason else by_status["changed"],
            "new": [] if plan.full_reason else by_status["new"],
            "deleted": purged["deleted"], "excluded": purged["excluded"], "unreadable": purged["unreadable"],
        },
        "chunks": chunks,
        "orphans": {"known": seg["known"], "count": len(seg["orphan"]), "bytes": seg["orphan_bytes"], "names": seg["orphan"],
                    "foreign": store.foreign_folders(index_dir, seg["orphan"])},
        "search": {"ef_search": ef, "wanted": dict(store.SEARCH_CONFIG)},
        "deletes_since_full": deletes,
        "compact_recommended": tombstones_over(deletes, chunks),
        "last_ingest": last,
    }


def last_ingest(cfg: Config, path: Path | None = None) -> dict | None:
    try:
        return json.loads((path or cfg.last_ingest_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---- code store (Phase 2) --------------------------------------------------------------------------------------

def _code_chunk_hash() -> str:
    """Fingerprint of codechunk.py, line endings normalised like `_code_hash`. It alone decides what a code chunk is."""
    raw = Path(codechunk.__file__).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()[:16]


def code_manifest_for(embedder_id: str) -> dict:
    """What a code store built by this code would record about itself (without `deletes_since_full`)."""
    return {"schema": CODE_INDEX_SCHEMA, "store": "code", "max_chars": CODE_MAX_CHARS, "embedder": embedder_id,
            "code": _code_chunk_hash()}


def code_last_ingest_path(cfg: Config) -> Path:
    return cfg.code_index_dir / "last_ingest.json"


def _code_meta(pf: PlannedFile, ch, i: int) -> dict:
    # `superseded` and `doc_date` are here because search.build_where always filters on superseded=False: a code
    # chunk without the key would never match a `-C code` search (P2-05 plan I9).
    return {
        "path": str(pf.path),
        "rel_path": pf.rel,
        "source": str(pf.source.path),
        "project": pf.source.name,
        "collection": CODE_LABEL,
        "doc_date": "",
        "superseded": False,
        "content_hash": pf.doc.content_hash,
        "heading_path": ch.heading_path,
        "start_line": ch.start_line,
        "end_line": ch.end_line,
        "chunk": i,
        "n_chunks": len(pf.chunks),
        "symbol": ch.symbol,
        "unit": ch.unit,
        "language": ch.language,
    }


def plan_code_ingest(cfg: Config, coll, embedder_id: str, full: bool = False) -> IngestPlan:
    """The code twin of `plan_ingest`. Writes nothing. Ids are `<source name>/<rel>#<n>`, so re-ordering the `code:`
    list re-embeds nothing. The caller has run `check_code_sources`: a missing folder would plan every file as deleted."""
    want = code_manifest_for(embedder_id)
    have = store.read_manifest(coll) if coll is not None else None
    full_reason = _full_reason(want, have, coll, full)  # the diff ignores deletes_since_full: `want` lacks it
    if not full_reason:
        d, n = int(have.get("deletes_since_full") or 0), coll.count()
        if tombstones_over(d, n):  # checked BEFORE the run, so `status` can predict it from this same plan
            full_reason = f"tombstones: {d} deleted since the last full rebuild, over {COMPACT_HINT:.0%} of {n} chunks"
    stored = {} if full_reason else _stored_rows(coll)
    warnings: list[dict] = []
    skipped: list[tuple[str, str]] = []
    unreadable: set[str] = set()
    files: list[PlannedFile] = []
    seen: dict[str, Path] = {}
    for s_idx, source in enumerate(cfg.code_sources):
        for path, rel in discover(source):
            key = f"{source.name}/{rel}"
            if key in seen:
                raise RuntimeError(f"two code sources give the file key {key} ({seen[key]} and {path}): give each source a unique name")
            seen[key] = path
            ext = path.suffix.lower().lstrip(".")
            language = CODE_LANGUAGES.get(ext, ext)
            try:
                size = path.stat().st_size
                if size > MAX_CODE_BYTES:
                    warnings.append(_warning(key, path, "code_too_large", 413,
                        f"{key}: {size:,} bytes is over the 1 MiB limit for code (usually generated code), so it was not indexed. "
                        "Exclude it in the code: list, or split it."))
                    unreadable.add(key)
                    continue
                doc = read_document(path)  # kind_of(.py) == "text": the same text and content_hash `show` will check
            except OSError as exc:
                skipped.append((str(path), str(exc)))
                unreadable.add(key)
                continue
            chunks, warns = chunk_code(doc.text, title=key, language=language)
            if not chunks:
                skipped.append((str(path), "no content"))
                unreadable.add(key)
                continue
            fp = {"content_hash": doc.content_hash, "collection": CODE_LABEL, "project": source.name,
                  "path": str(path), "source": str(source.path), "language": language}
            status = "unchanged" if _intact(stored.get(key), key, fp) else ("changed" if key in stored else "new")
            pf = PlannedFile(key, s_idx, source, path, key, doc, CODE_LABEL, fp, status, "code")
            if status != "unchanged":
                pf.chunks = chunks
            # Every file is chunked every run (0.2 s for 100 files), so a syntax warning repeats like a PDF's does.
            warnings.extend(_warning(key, path, w["code"], w["status"], w["message"]) for w in warns)
            files.append(pf)
    purge = _purge_map(stored, {pf.key for pf in files}, unreadable)
    _check_collisions(stored, files)
    prev = 0 if full_reason else int((have or {}).get("deletes_since_full") or 0)
    return IngestPlan(full_reason, files, purge, stored, warnings, skipped, want, prev)


def run_code_ingest(cfg: Config, embedder, client, full: bool = False) -> IngestReport:
    if not cfg.code_sources:
        raise NothingToIngest("no code sources: add a code: list to memdex.yaml")
    # Before the prune, the plan and any write: a moved repo would otherwise plan every file as deleted and purge the store.
    check_code_sources(cfg)
    if not embedder.is_present():
        raise ModelMissing(f"embedding model not found in {embedder.model_path} - run: memdex fetch-model")

    started = time.perf_counter()
    report = IngestReport(max_chars=CODE_MAX_CHARS)
    report.orphans = store.prune_orphan_segments(cfg.code_index_dir)
    coll = store.get_collection(client, name=store.CODE_COLLECTION)
    embedder_id = getattr(embedder, "MODEL_ID", type(embedder).__name__)
    plan = plan_code_ingest(cfg, coll, embedder_id, full)  # every read happens before the first write
    report.mode, report.reason = ("full", plan.full_reason) if plan.full_reason else ("incremental", "")
    report.warnings, report.skipped = plan.warnings, plan.skipped
    if plan.full_reason:  # the ONLY wipe, after every file has been read
        coll = store.reset_collection(client, name=store.CODE_COLLECTION)
    report.search_config = store.ensure_search_config(coll)

    _apply(plan, coll, embedder, report, _code_meta)
    _finish(plan, coll, report, started)
    save_report(cfg, report, code_last_ingest_path(cfg))
    return report


def code_index_status(cfg: Config, coll) -> dict:
    """What the next `ingest --code` would do. Read-only; same plan as the ingest."""
    from memdex import embedder as embedder_module

    check_code_sources(cfg)
    plan = plan_code_ingest(cfg, coll, embedder_module.Embedder.MODEL_ID)
    return _status(cfg, plan, coll, cfg.code_index_dir, last_ingest(cfg, code_last_ingest_path(cfg)))


def code_summary(coll) -> dict:
    """What is in the code store: chunk and file counts, and breakdowns by project, language and unit kind."""
    got = coll.get(include=["metadatas"])
    metas = got["metadatas"]
    return {
        "chunks": len(metas),
        "files": len({m.get("path") for m in metas}),
        "by_project": dict(sorted(Counter(m.get("project", "") for m in metas).items())),
        "by_language": dict(sorted(Counter(m.get("language", "") for m in metas).items())),
        "by_unit": dict(sorted(Counter(m.get("unit", "") for m in metas).items())),
    }
