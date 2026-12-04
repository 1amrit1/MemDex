"""Orphan HNSW folders, the search config and the manifest at the store level (Milestone 3).

Random-free fixed vectors and the fake embedder, tmp_path only.
"""

from __future__ import annotations

import sqlite3

from memdex import store
from test_incremental import CountingEmbedder, _build, _cfg, _corpus  # noqa: F401


def _vecs(n):
    return [[1.0] + [0.0] * 15 for _ in range(n)]


def _fill(coll, n, prefix="x"):
    ids = [f"{prefix}{i}" for i in range(n)]
    coll.add(ids=ids, embeddings=_vecs(n), documents=ids, metadatas=[{"k": 1}] * n)


def _folders(root):
    return sorted(p.name for p in root.iterdir() if p.is_dir() and store._UUID.match(p.name))


def test_prune_removes_only_unreferenced_hnsw_folders(tmp_path):
    root = tmp_path / "ix"
    client = store.open_client(root)
    coll = store.reset_collection(client)
    _fill(coll, 50)
    assert len(_folders(root)) == 1  # precondition (I16): a folder exists, so the test cannot pass vacuously
    coll = store.reset_collection(client)
    _fill(coll, 50, "y")
    del coll, client
    store.release_clients()
    client = store.open_client(root)
    live = store.vector_segment_folders(root)
    assert len(live["live"]) == 1 and len(live["orphan"]) == 1
    decoy = root / "11111111-2222-3333-4444-555555555555"
    decoy.mkdir()
    (decoy / "notes.txt").write_text("keep me", encoding="utf-8")
    (root / "not-a-uuid").mkdir()
    out = store.prune_orphan_segments(root)
    assert out["removed"] == live["orphan"] and out["bytes"] > 0
    assert [x["name"] for x in out["left"]] == [decoy.name] and out["left"][0]["reason"] == "foreign files"
    assert (root / "not-a-uuid").is_dir() and decoy.is_dir() and (root / live["live"][0]).is_dir()
    coll = store.get_collection(client)
    assert coll.query(query_embeddings=_vecs(1), n_results=3)["ids"][0]


def test_prune_in_the_rebuilding_process_reports_in_use_not_crash(tmp_path):
    root = tmp_path / "ix"
    client = store.open_client(root)
    _fill(store.reset_collection(client), 50)
    _fill(store.reset_collection(client), 50, "y")
    out = store.prune_orphan_segments(root)  # no release_clients(): Windows holds the old data_level0.bin
    assert len(out["removed"]) + len(out["left"]) == 1
    assert all(x["reason"] == "in use" for x in out["left"])


def test_ensure_search_config_reaches_an_existing_index(tmp_path, monkeypatch):
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    monkeypatch.setattr(store, "SEARCH_CONFIG", {"ef_search": 321}, raising=False)
    report, emb = _build(cfg)
    assert emb.texts == [] and report.search_config["ef_search"] == 321
    con = sqlite3.connect(f"file:{(cfg.index_dir / 'chroma.sqlite3').as_posix()}?mode=ro", uri=True)
    schema = " ".join(r[0] or "" for r in con.execute("select schema_str from collections"))
    con.close()
    assert '"ef_search":321' in schema.replace(" ", "")
    assert store.get_collection(store.open_client(cfg.index_dir)).configuration["hnsw"]["ef_search"] == 321


def test_manifest_write_keeps_the_search_config(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SEARCH_CONFIG", {"ef_search": 222}, raising=False)
    client = store.open_client(tmp_path / "ix")
    coll = store.reset_collection(client)
    assert store.read_manifest(coll) is None
    store.write_manifest(coll, {"schema": 2, "x": [1]})
    coll = store.get_collection(client)
    assert store.read_manifest(coll) == {"schema": 2, "x": [1]}
    assert coll.configuration["hnsw"]["ef_search"] == 222 and coll.configuration["hnsw"]["space"] == "cosine"


def test_vector_segment_folders_unchanged_by_refactor(tmp_path):
    root = tmp_path / "ix"
    client = store.open_client(root)
    _fill(store.reset_collection(client), 50)
    _fill(store.reset_collection(client), 50, "y")
    out = store.vector_segment_folders(root)
    assert set(out) == {"live", "orphan", "known", "orphan_bytes"}
    assert out["known"] is True and len(out["live"]) == 1 and len(out["orphan"]) == 1 and out["orphan_bytes"] > 0
    assert store.vector_segment_folders(tmp_path / "missing") == {"live": [], "orphan": [], "known": False, "orphan_bytes": 0}


def test_prune_skips_when_no_segment_is_listed_but_a_collection_exists(tmp_path):
    """F7: an empty live set must not turn the live HNSW folder into an orphan (a Chroma schema change)."""
    root = tmp_path / "ix"
    client = store.open_client(root)
    _fill(store.reset_collection(client), 50)
    del client
    store.release_clients()
    live = _folders(root)
    assert len(live) == 1
    con = sqlite3.connect(root / "chroma.sqlite3")
    con.execute("DELETE FROM segments WHERE scope = 'VECTOR'")
    con.commit()
    con.close()
    out = store.prune_orphan_segments(root)
    assert out["removed"] == [] and "skipped" in out
    assert _folders(root) == live
