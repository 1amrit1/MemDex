"""The on-disk vector store: one embedded Chroma collection per store folder; MemDex 'collections' (rules, status, ...)
and 'projects' are metadata fields.

Two stores exist and never share a folder (G-028 item 5): the docs collection `memdex` in `cfg.index_dir`, and the
code collection `memdex_code` in `cfg.code_index_dir`. Callers pass the folder and, for code, `name=CODE_COLLECTION`.

One physical collection keeps scores comparable across categories, and a `where` filter gives the
per-category / per-project view. Embeddings are always passed in explicitly, so Chroma's own embedding
function is never invoked.
"""

from __future__ import annotations

import gc
import json
import re
import shutil
import sqlite3
from collections import Counter
from pathlib import Path

import chromadb
from chromadb.config import Settings

COLLECTION = "memdex"
CODE_COLLECTION = "memdex_code"  # a distinct name in a distinct folder: a caller that forgets `name` reads "empty", never the wrong store
SEARCH_CONFIG: dict = {"ef_search": 1000}  # G-003 (ASOH 2026-11-29): Chroma's default 100 missed true top-5 hits (27 vs 28/33 on identical indexes); 1000 matched exact search on every measured run, +1 ms/query, no size cost (P1-04).
MANIFEST_KEY = "memdex_manifest"
HNSW_FILES = frozenset({"header.bin", "data_level0.bin", "length.bin", "link_lists.bin", "index_metadata.pickle"})
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)


class StoreMixError(RuntimeError):
    """Raised before any delete when a folder would hold both the docs and the code collection."""


def store_exists(index_dir: Path) -> bool:
    """True when the folder holds a Chroma catalogue. Creates nothing: read paths call this before `open_client`, which mkdirs."""
    return (Path(index_dir) / "chroma.sqlite3").is_file()


def open_client(index_dir: Path) -> chromadb.ClientAPI:
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(index_dir), settings=Settings(anonymized_telemetry=False))


def reset_collection(client: chromadb.ClientAPI, *, name: str = COLLECTION) -> chromadb.Collection:
    names = [c.name for c in client.list_collections()]
    other = CODE_COLLECTION if name == COLLECTION else COLLECTION
    if name in (COLLECTION, CODE_COLLECTION) and other in names:
        # Checked before the delete so a mistaken call destroys nothing.
        raise StoreMixError(f"{client.get_settings().persist_directory} already holds the '{other}' collection; the docs and code collections never share a folder.")
    if name in names:
        client.delete_collection(name)
    return client.create_collection(name, configuration={"hnsw": {"space": "cosine", **SEARCH_CONFIG}})


def get_collection(client: chromadb.ClientAPI, *, name: str = COLLECTION) -> chromadb.Collection | None:
    if name not in [c.name for c in client.list_collections()]:
        return None
    return client.get_collection(name)


def ensure_search_config(coll: chromadb.Collection) -> dict:
    """Apply SEARCH_CONFIG to an EXISTING collection, with no re-embed.

    An incremental index is rarely recreated, so a setting applied only at creation would never reach it
    (LIVE READ P1-07 probe 1: `modify` writes the value into `collections.schema_str`).
    """
    cur = (coll.configuration or {}).get("hnsw") or {}
    diff = {k: v for k, v in SEARCH_CONFIG.items() if cur.get(k) != v}
    if diff:
        coll.modify(configuration={"hnsw": diff})
    now = {**cur, **diff}
    return {"ef_search": now.get("ef_search"), "changed": diff}


def read_manifest(coll: chromadb.Collection) -> dict | None:
    raw = (coll.metadata or {}).get(MANIFEST_KEY)
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_manifest(coll: chromadb.Collection, manifest: dict) -> None:
    coll.modify(metadata={MANIFEST_KEY: json.dumps(manifest, sort_keys=True)})


def summarize(collection: chromadb.Collection) -> dict:
    """Counts straight from the store (not from the last ingest report)."""
    metas = collection.get(include=["metadatas"])["metadatas"] or []
    by_collection = Counter(m["collection"] for m in metas)
    by_project = Counter(m.get("project", "") for m in metas)
    files = {m["path"] for m in metas}
    superseded_files = {m["path"] for m in metas if m.get("superseded")}
    return {
        "chunks": len(metas),
        "files": len(files),
        "superseded_files": len(superseded_files),
        "by_collection": dict(sorted(by_collection.items())),
        "by_project": dict(sorted(by_project.items())),
        "chunks_without_project": by_project.get("", 0),  # > 0 means the index predates projects: re-ingest
    }


def index_size_bytes(index_dir: Path) -> int:
    index_dir = Path(index_dir)
    if not index_dir.is_dir():
        return 0
    return sum(p.stat().st_size for p in index_dir.rglob("*") if p.is_file())


def _live_vector_segments(index_dir: Path) -> set[str] | None:
    """Ids of the VECTOR segments the catalogue references; None when the catalogue cannot be read."""
    db = Path(index_dir) / "chroma.sqlite3"
    if not db.is_file():
        return None
    try:
        with sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True) as con:
            return {row[0] for row in con.execute("SELECT id FROM segments WHERE scope = 'VECTOR'")}
    except sqlite3.Error:
        return None


def vector_segment_folders(index_dir: Path) -> dict:
    """Which HNSW folders in the index belong to a live collection and which were left behind by a rebuild."""
    index_dir = Path(index_dir)
    folders = sorted(p.name for p in index_dir.iterdir() if p.is_dir() and _UUID.match(p.name)) if index_dir.is_dir() else []
    found = _live_vector_segments(index_dir)
    known = found is not None
    live = found or set()
    if known and not live and _collections_exist(index_dir):
        known = False  # same rule as the prune guard: an empty live set beside a collection means "cannot tell", not "all orphans"
    return {
        "live": [f for f in folders if f in live],
        "orphan": [f for f in folders if f not in live] if known else [],
        "known": known,
        "orphan_bytes": sum(index_size_bytes(index_dir / f) for f in folders if f not in live) if known else 0,
    }


def _has_foreign(entries) -> bool:
    """True when a folder holds anything but HNSW files: such a folder is never removed."""
    return any(not e.is_file() or e.name not in HNSW_FILES for e in entries)


def foreign_folders(index_dir: Path, names: list[str]) -> list[str]:
    """Of these UUID folders, the ones `prune_orphan_segments` would leave because they hold other files."""
    out = []
    for name in names:
        try:
            if _has_foreign(list((Path(index_dir) / name).iterdir())):
                out.append(name)
        except OSError:
            pass  # unreadable now: it is "in use", not foreign
    return out


def _collections_exist(index_dir: Path) -> bool:
    try:
        with sqlite3.connect(f"file:{(Path(index_dir) / 'chroma.sqlite3').as_posix()}?mode=ro", uri=True) as con:
            return con.execute("SELECT count(*) FROM collections").fetchone()[0] > 0
    except sqlite3.Error:
        return True  # cannot tell: be safe and prune nothing


def prune_orphan_segments(index_dir: Path) -> dict:
    """Remove the HNSW folders a rebuild left behind (the collection delete only drops the catalogue rows).

    Folders are listed BEFORE the live set is read: a segment's catalogue row exists from create_collection
    while its folder appears at the first add (I16), so a folder that is listed already has its row, even when
    a concurrent ingest has just created it. Only UUID-named folders holding nothing but HNSW files are
    touched; anything else is reported and left.
    """
    index_dir = Path(index_dir)
    listed = sorted(p for p in index_dir.iterdir() if p.is_dir() and _UUID.match(p.name)) if index_dir.is_dir() else []
    live = _live_vector_segments(index_dir)
    if live is None:
        return {"removed": [], "left": [], "bytes": 0, "skipped": "segments table unreadable"}
    if not live and _collections_exist(index_dir):  # a schema change must not turn the live folder into an "orphan"
        return {"removed": [], "left": [], "bytes": 0, "skipped": "no vector segment listed although a collection exists"}
    removed: list[str] = []
    left: list[dict] = []
    freed = 0
    for folder in listed:
        if folder.name in live:
            continue
        try:
            entries = list(folder.iterdir())
        except OSError:
            left.append({"name": folder.name, "reason": "in use"})
            continue
        if _has_foreign(entries):
            left.append({"name": folder.name, "reason": "foreign files"})
            continue
        size = sum(e.stat().st_size for e in entries)
        try:
            shutil.rmtree(folder)
        except OSError:  # Windows keeps data_level0.bin open in the process that just rebuilt (I19)
            left.append({"name": folder.name, "reason": "in use"})
            continue
        removed.append(folder.name)
        freed += size
    return {"removed": removed, "left": left, "bytes": freed}


def release_clients() -> None:
    """Close every Chroma system in this process so Windows lets go of the old segment's files (I19/I20).

    Invalidates every client and collection held in the process: for single-threaded callers (the CLI and `memdex mcp`),
    never the threaded UI server. The caller must hold no reference to a client or collection when it calls this.
    """
    from chromadb.api.shared_system_client import SharedSystemClient

    SharedSystemClient.clear_system_cache()
    gc.collect()
