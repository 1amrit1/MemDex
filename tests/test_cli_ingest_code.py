"""`memdex ingest --code`, `--all`, `status` and `stats` with a `code:` list, through the real entry point in a child
process (the CHILD pattern of test_cli_ingest_m3.py). Fake embedder, a tmp config; never the real index.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from memdex import store

CHILD = """
import sys
sys.path.insert(0, {tests_dir!r})
import memdex.embedder as embedder_module
from fake_embedder import FakeEmbedder
embedder_module.Embedder = FakeEmbedder
from memdex.cli import app
app()
"""

MOD = "def alpha(x):\n    return x + 1\n\n\nclass Box:\n    def open(self):\n        return 1\n"


@pytest.fixture
def cfg_path(tmp_path):
    """A docs source and a code repo, with a code: list."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "notes.md").write_text("# Notes\n\nThe ferry leaves at nine.\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "mod.py").write_text(MOD, encoding="utf-8")
    (repo / "util.py").write_text("def util():\n    return 1\n", encoding="utf-8")
    path = tmp_path / "memdex.yaml"
    path.write_text(
        "index_dir: .index\nmodel_dir: models\ndata_dir: data\n"
        "sources:\n  - path: docs\n    name: d\n    types: [md]\n"
        "code:\n  - path: repo\n    name: MemDex\n    types: [py]\n", encoding="utf-8")
    return path


@pytest.fixture
def nocode_path(tmp_path):
    tmp_path = tmp_path / "plain"
    docs = tmp_path / "docs"
    docs.mkdir(parents=True)
    (docs / "notes.md").write_text("# Notes\n\nThe ferry leaves at nine.\n", encoding="utf-8")
    path = tmp_path / "memdex.yaml"
    path.write_text("index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n  - path: docs\n    name: d\n    types: [md]\n", encoding="utf-8")
    return path


def _run(cfg_path: Path, args: list[str]) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMDEX_")}
    env["PYTHONIOENCODING"] = "utf-8"
    script = CHILD.format(tests_dir=str(Path(__file__).parent))
    return subprocess.run([sys.executable, "-c", script, *args, "--config", str(cfg_path)],
                          capture_output=True, env=env, cwd=str(cfg_path.parent), timeout=180)


def _out(p):
    return p.stdout.decode("utf-8").replace("\r\n", "\n"), p.stderr.decode("utf-8").replace("\r\n", "\n")


def _one_folder(folder):
    v = store.vector_segment_folders(folder)
    assert v["known"] and len(v["live"]) == 1 and v["orphan"] == [], v


def test_cli_ingest_code_full_then_up_to_date(cfg_path):
    p = _run(cfg_path, ["ingest", "--code"])
    out, err = _out(p)
    assert p.returncode == 0, err
    assert "store:     code" in out and "mode:      full - no index" in out, out
    code_dir = cfg_path.parent / ".index_code"
    _one_folder(code_dir)
    p = _run(cfg_path, ["ingest", "--code"])
    out, err = _out(p)
    assert p.returncode == 0 and "mode:      incremental" in out and "up to date: nothing re-embedded" in out, (out, err)
    _one_folder(code_dir)
    assert not (cfg_path.parent / ".index").exists(), "a code ingest never creates the docs folder"


def test_cli_plain_ingest_never_creates_the_code_index(cfg_path):
    p = _run(cfg_path, ["ingest"])
    out, err = _out(p)
    assert p.returncode == 0 and "store:" not in out, err
    assert not (cfg_path.parent / ".index_code").exists()


def test_cli_ingest_all_runs_both(cfg_path):
    p = _run(cfg_path, ["ingest", "--all"])
    out, err = _out(p)
    assert p.returncode == 0, err
    docs_part, code_part = out.split("\n\n", 1)
    assert "store:" not in docs_part and "store:     code" in code_part, out
    _one_folder(cfg_path.parent / ".index")
    _one_folder(cfg_path.parent / ".index_code")


def test_cli_ingest_all_without_a_code_list_runs_docs_only(nocode_path):
    p = _run(nocode_path, ["ingest", "--all"])
    out, err = _out(p)
    assert p.returncode == 0 and "code:      no code: list in the config - code index not updated" in out, (out, err)
    assert not (nocode_path.parent / ".index_code").exists()


def test_cli_code_full_rebuild_leaves_one_hnsw_folder(cfg_path):
    _run(cfg_path, ["ingest", "--code"])
    for _ in range(2):
        p = _run(cfg_path, ["ingest", "--code", "--full"])
        out, err = _out(p)
        assert p.returncode == 0, err
        assert "orphans:   removed 1" in out, out
        _one_folder(cfg_path.parent / ".index_code")


def test_cli_ingest_code_without_code_list_creates_nothing(nocode_path):
    p = _run(nocode_path, ["ingest", "--code"])
    out, err = _out(p)
    assert p.returncode == 1 and "no code sources: add a code: list to memdex.yaml" in err, (out, err)
    assert not (nocode_path.parent / ".index_code").exists() and not (nocode_path.parent / ".index").exists()


def test_cli_code_and_all_together_exit_2(cfg_path):
    p = _run(cfg_path, ["ingest", "--code", "--all"])
    assert p.returncode == 2 and "use --code or --all, not both" in _out(p)[1]
    assert not (cfg_path.parent / ".index_code").exists()


def test_cli_status_and_stats_do_not_create_the_code_index(cfg_path):
    _run(cfg_path, ["ingest"])
    for cmd in ("status", "stats"):
        p = _run(cfg_path, [cmd])
        out, err = _out(p)
        assert p.returncode == 0 and "code index is empty - run: memdex ingest --code" in out, (cmd, out, err)
        assert not (cfg_path.parent / ".index_code").exists(), cmd


def test_cli_status_json_has_code_key_only_with_a_code_list(cfg_path, nocode_path):
    _run(nocode_path, ["ingest"])
    data = json.loads(_run(nocode_path, ["status", "--json"]).stdout.decode("utf-8"))
    assert "code" not in data
    _run(cfg_path, ["ingest", "--all"])
    data = json.loads(_run(cfg_path, ["status", "--json"]).stdout.decode("utf-8"))
    assert data["mode"] == "incremental"
    assert data["code"]["mode"] == "incremental" and data["code"]["files"]["indexed"] == 2
    assert data["code"]["deletes_since_full"] == 0


def test_cli_status_predicts_the_tombstone_rebuild(cfg_path):
    _run(cfg_path, ["ingest", "--all"])
    coll = store.get_collection(store.open_client(cfg_path.parent / ".index_code"), name=store.CODE_COLLECTION)
    n = coll.count()
    store.write_manifest(coll, {**store.read_manifest(coll), "deletes_since_full": n})
    store.release_clients()
    out, _ = _out(_run(cfg_path, ["status"]))
    docs_part, code_part = out.split("code index:", 1)
    assert "next ingest: FULL REBUILD - tombstones:" in code_part, out
    assert "FULL REBUILD" not in docs_part
    p = _run(cfg_path, ["ingest", "--code"])
    assert "mode:      full - tombstones:" in _out(p)[0]


def test_cli_stats_code_part(cfg_path):
    _run(cfg_path, ["ingest", "--all"])
    out, err = _out(_run(cfg_path, ["stats"]))
    assert "code index:" in out and "languages:" in out and "  python" in out and "units:" in out, (out, err)
    assert "  MemDex" in out.split("code index:", 1)[1]
    assert out.index("index:") < out.index("code index:")


def test_cli_missing_code_folder_exits_2_and_keeps_the_store(cfg_path):
    _run(cfg_path, ["ingest", "--all"])
    coll = store.get_collection(store.open_client(cfg_path.parent / ".index_code"), name=store.CODE_COLLECTION)
    n = coll.count()
    store.release_clients()
    (cfg_path.parent / "repo").rename(cfg_path.parent / "moved")
    p = _run(cfg_path, ["ingest", "--code"])
    assert p.returncode == 2 and "code source #1 path is not a folder:" in _out(p)[1], _out(p)
    p = _run(cfg_path, ["status"])
    out, err = _out(p)
    assert p.returncode == 2 and "index:" in out and "code source #1 path is not a folder:" in err, (out, err)
    coll = store.get_collection(store.open_client(cfg_path.parent / ".index_code"), name=store.CODE_COLLECTION)
    assert coll.count() == n


def test_cli_status_and_stats_with_only_the_code_store(cfg_path, tmp_path):
    """F1 (review r1): the D18/D19 branches - an empty docs store beside a populated code store is not an error."""
    _run(cfg_path, ["ingest", "--code"])
    out, err = _out(_run(cfg_path, ["status"]))
    p = _run(cfg_path, ["status"])
    assert p.returncode == 0, err
    assert out.startswith("index is empty - run: memdex ingest") and "code index:  " in out, out
    p = _run(cfg_path, ["status", "--json"])
    data = json.loads(p.stdout.decode("utf-8"))
    assert p.returncode == 0 and data["empty"] is True and "mode" not in data, data
    assert data["code"]["files"]["indexed"] == 2, data
    p = _run(cfg_path, ["stats"])
    out, err = _out(p)
    assert p.returncode == 0 and out.startswith("index is empty - run: memdex ingest"), (out, err)
    assert "code index:" in out and "  python" in out, out
    # nothing built at all: both stores empty is exit 1, for all three forms
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    (fresh / "repo").mkdir()
    (fresh / "memdex.yaml").write_text(
        "index_dir: .index\nmodel_dir: models\ndata_dir: data\n"
        "code:\n  - path: repo\n    name: R\n    types: [py]\n", encoding="utf-8")
    for args in (["status"], ["status", "--json"], ["stats"]):
        p = _run(fresh / "memdex.yaml", args)
        assert p.returncode == 1, (args, _out(p))
    assert not (fresh / ".index_code").exists()


def test_cli_missing_code_folder_on_stats_ingest_all_and_status_json(cfg_path):
    """F2 (review r1): AL4 on every command - exit 2, the message, the docs part kept, the code store untouched."""
    _run(cfg_path, ["ingest", "--all"])
    coll = store.get_collection(store.open_client(cfg_path.parent / ".index_code"), name=store.CODE_COLLECTION)
    n = coll.count()
    store.release_clients()
    (cfg_path.parent / "repo").rename(cfg_path.parent / "moved")
    msg = "code source #1 path is not a folder:"
    p = _run(cfg_path, ["stats"])
    out, err = _out(p)
    assert p.returncode == 2 and "files:" in out and msg in err, (out, err)
    p = _run(cfg_path, ["ingest", "--all"])
    out, err = _out(p)
    assert p.returncode == 2 and "mode:" in out and msg in err and "store:     code" not in out, (out, err)
    p = _run(cfg_path, ["status", "--json"])
    data = json.loads(p.stdout.decode("utf-8"))
    assert p.returncode == 2 and data["mode"] == "incremental", p.stderr
    assert set(data["code"]) == {"index_dir", "error"} and msg in data["code"]["error"], data["code"]
    coll = store.get_collection(store.open_client(cfg_path.parent / ".index_code"), name=store.CODE_COLLECTION)
    assert coll.count() == n
    store.release_clients()


def test_cli_ingest_all_with_a_code_list_but_no_docs_sources_exits_1(tmp_path):
    """F3 (review r1), pinned AS BUILT. Gate G-060 is ASOH's open question: if he answers "mirror D16" (skip docs with a
    note, run the code part), this test and the one `except ... Exit(1)` branch in cli.ingest change together."""
    (tmp_path / "repo").mkdir()
    (tmp_path / "repo" / "mod.py").write_text(MOD, encoding="utf-8")
    path = tmp_path / "memdex.yaml"
    path.write_text("index_dir: .index\nmodel_dir: models\ndata_dir: data\n"
                    "code:\n  - path: repo\n    name: R\n    types: [py]\n", encoding="utf-8")
    p = _run(path, ["ingest", "--all"])
    out, err = _out(p)
    assert p.returncode == 1 and "no sources:" in err, (out, err)
    assert "store:     code" not in out and not (tmp_path / ".index_code").exists()


def test_cli_code_status_orphan_note_names_the_code_command(cfg_path):
    """F5 (review r1): only `ingest --code` prunes the code folder, so the code part must not promise 'an ingest'."""
    _run(cfg_path, ["ingest", "--all"])
    (cfg_path.parent / ".index_code" / "11111111-2222-3333-4444-555555555555").mkdir()
    out, err = _out(_run(cfg_path, ["status"]))
    docs_part, code_part = out.split("code index:", 1)
    assert "orphans:     1 HNSW folders" in code_part and "memdex ingest --code removes them" in code_part, out
    assert "an ingest removes" not in code_part and "orphans:     0 HNSW folders" in docs_part, out
