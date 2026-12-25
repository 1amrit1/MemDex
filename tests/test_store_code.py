"""P2-04: the docs store and the code store side by side, in one process, in separate folders."""

import os
import time

import pytest

from memdex import store


def _vec(i):
    v = [0.0] * 8
    v[i % 8] = 1.0
    return v


def _fill(coll, prefix, n=3):
    coll.add(
        ids=[f"{prefix}{i}" for i in range(n)],
        embeddings=[_vec(i) for i in range(n)],
        documents=[f"doc {prefix}{i}" for i in range(n)],
        metadatas=[{"collection": "code" if prefix == "c" else "rules", "path": f"{prefix}{i}.py", "project": "p"}
                   for i in range(n)],
    )


def _stat(folder):
    return {str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in folder.rglob("*") if p.is_file()}


def _names(client):
    return sorted(c.name for c in client.list_collections())


@pytest.fixture
def stores(tmp_path):
    docs_dir, code_dir = tmp_path / ".index", tmp_path / ".index_code"
    dc, cc = store.open_client(docs_dir), store.open_client(code_dir)
    yield docs_dir, code_dir, dc, cc
    store.release_clients()


def test_s1_defaults_unchanged(tmp_path):
    assert store.COLLECTION == "memdex" and store.CODE_COLLECTION == "memdex_code"
    c = store.open_client(tmp_path / "ix")
    assert store.get_collection(c) is None
    store.reset_collection(c)
    assert store.get_collection(c).name == "memdex"
    store.release_clients()


def test_s2_stores_are_separate(stores):
    docs_dir, code_dir, dc, cc = stores
    d = store.reset_collection(dc)
    c = store.reset_collection(cc, name=store.CODE_COLLECTION)
    _fill(d, "d")
    _fill(c, "c")
    assert set(d.query(query_embeddings=[_vec(0)], n_results=10)["ids"][0]) == {"d0", "d1", "d2"}
    assert set(c.query(query_embeddings=[_vec(0)], n_results=10)["ids"][0]) == {"c0", "c1", "c2"}
    assert _names(dc) == ["memdex"] and _names(cc) == ["memdex_code"]


def test_s3_code_write_leaves_docs_folder_alone(stores):
    docs_dir, code_dir, dc, cc = stores
    _fill(store.reset_collection(dc), "d")
    before = _stat(docs_dir)
    time.sleep(1.2)
    _fill(store.reset_collection(cc, name=store.CODE_COLLECTION), "c")
    assert _stat(docs_dir) == before


def test_s4_forgotten_name_reads_empty(stores):
    docs_dir, code_dir, dc, cc = stores
    store.reset_collection(dc)
    store.reset_collection(cc, name=store.CODE_COLLECTION)
    assert store.get_collection(cc) is None
    assert store.get_collection(dc, name=store.CODE_COLLECTION) is None


def test_s5_never_mixes_in_one_folder(stores):
    docs_dir, code_dir, dc, cc = stores
    d = store.reset_collection(dc)
    _fill(d, "d")
    with pytest.raises(store.StoreMixError) as e:
        store.reset_collection(dc, name=store.CODE_COLLECTION)
    assert str(e.value) == (
        f"{docs_dir} already holds the 'memdex' collection; the docs and code collections never share a folder."
    )
    assert _names(dc) == ["memdex"] and store.get_collection(dc).count() == 3
    store.reset_collection(cc, name=store.CODE_COLLECTION)
    with pytest.raises(store.StoreMixError) as e:
        store.reset_collection(cc)
    assert str(e.value) == (
        f"{code_dir} already holds the 'memdex_code' collection; the docs and code collections never share a folder."
    )
    assert _names(cc) == ["memdex_code"]


def test_s5b_check_runs_before_any_delete(tmp_path):
    """F4: a folder that already holds the TARGET collection plus the other one; the refusal must leave the target intact."""
    folder = tmp_path / "mixed"
    client = store.open_client(folder)
    kw = {"configuration": {"hnsw": {"space": "cosine"}}}
    target = client.create_collection(store.COLLECTION, **kw)
    _fill(target, "d")
    client.create_collection(store.CODE_COLLECTION, **kw)
    with pytest.raises(store.StoreMixError) as e:
        store.reset_collection(client)
    assert str(e.value) == (
        f"{folder} already holds the 'memdex_code' collection; the docs and code collections never share a folder."
    )
    assert _names(client) == ["memdex", "memdex_code"]
    assert client.get_collection(store.COLLECTION).count() == 3
    store.release_clients()


def test_s6_store_exists_creates_nothing(tmp_path):
    missing = tmp_path / "nope"
    assert store.store_exists(missing) is False and not missing.exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert store.store_exists(empty) is False
    c = store.open_client(tmp_path / "real")
    store.reset_collection(c)
    assert store.store_exists(tmp_path / "real") is True
    store.release_clients()


def test_s7_helpers_work_on_code_collection(stores):
    docs_dir, code_dir, dc, cc = stores
    c = store.reset_collection(cc, name=store.CODE_COLLECTION)
    _fill(c, "c")
    assert store.ensure_search_config(c)["ef_search"] == 1000
    store.write_manifest(c, {"k": 1})
    assert store.read_manifest(store.get_collection(cc, name=store.CODE_COLLECTION)) == {"k": 1}
    s = store.summarize(c)
    assert s["chunks"] == 3 and s["files"] == 3 and s["by_collection"] == {"code": 3}


def test_s8_prune_touches_only_code_folder(stores):
    docs_dir, code_dir, dc, cc = stores
    _fill(store.reset_collection(dc), "d")
    _fill(store.reset_collection(cc, name=store.CODE_COLLECTION), "c")
    _fill(store.reset_collection(cc, name=store.CODE_COLLECTION), "c")
    before = _stat(docs_dir)
    time.sleep(1.2)
    store.release_clients()
    res = store.prune_orphan_segments(code_dir)
    assert "skipped" not in res
    named = res["removed"] + [x["name"] for x in res["left"]]
    assert named, "prune must have found at least one orphan folder under the code store"
    assert all(x["reason"] == "in use" for x in res["left"])
    assert all(not (code_dir / n).exists() for n in res["removed"])
    assert _stat(docs_dir) == before
    assert store.vector_segment_folders(code_dir)["known"] is True
