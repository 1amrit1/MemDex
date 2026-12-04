"""`memdex ingest` (incremental) and `memdex status`, through the real entry point in a child process.

Fake embedder, a tmp config; never the real index.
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


@pytest.fixture
def cfg_path(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "notes.md").write_text("# Notes\n\nThe ferry leaves at nine.\n\n## Tides\n\nBig flood tide.\n", encoding="utf-8")
    (docs / "more.md").write_text("# More\n\nAnother file.\n", encoding="utf-8")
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
    return p.stdout.decode("utf-8"), p.stderr.decode("utf-8")


def _one_folder(cfg_path):
    v = store.vector_segment_folders(cfg_path.parent / ".index")
    assert v["known"] and len(v["live"]) == 1 and v["orphan"] == [], v


def test_cli_full_rebuild_leaves_one_hnsw_folder(cfg_path):
    out, err = _out(_run(cfg_path, ["ingest"]))
    assert "mode:      full - no index" in out, err
    _one_folder(cfg_path)
    for _ in range(2):
        p = _run(cfg_path, ["ingest", "--full"])
        out, err = _out(p)
        assert p.returncode == 0, err
        assert "orphans:   removed 1" in out, out
        _one_folder(cfg_path)


def test_cli_status_json_and_text(cfg_path):
    _run(cfg_path, ["ingest"])
    p = _run(cfg_path, ["status", "--json"])
    data = json.loads(p.stdout.decode("utf-8"))
    assert p.returncode == 0 and data["mode"] == "incremental" and data["files"]["changed"] == []
    (cfg_path.parent / "docs" / "notes.md").write_text("# Notes\n\nThe ferry leaves at ten.\n", encoding="utf-8")
    data = json.loads(_run(cfg_path, ["status", "--json"]).stdout.decode("utf-8"))
    assert data["files"]["changed"] == ["notes.md"]
    out, _ = _out(_run(cfg_path, ["status"]))
    assert "next ingest: incremental" in out and "notes.md" in out


def test_cli_status_orphan_line_promises_only_what_ingest_does(cfg_path):
    _run(cfg_path, ["ingest"])
    out, _ = _out(_run(cfg_path, ["status"]))
    assert "orphans:     0 HNSW folders" in out and "removes" not in out
    decoy = cfg_path.parent / ".index" / "11111111-2222-3333-4444-555555555555"
    decoy.mkdir()
    (decoy / "readme.txt").write_text("keep me", encoding="utf-8")
    out, _ = _out(_run(cfg_path, ["status"]))
    assert "orphans:     1 HNSW folders" in out and "hold other files and are left" in out and "removes 0" in out, out
    assert json.loads(_run(cfg_path, ["status", "--json"]).stdout.decode("utf-8"))["orphans"]["foreign"] == [decoy.name]
    _run(cfg_path, ["ingest"])
    assert decoy.is_dir()  # the promise matches what ingest does


def test_cli_search_archive_flag_is_an_alias_of_superseded(cfg_path):
    docs = cfg_path.parent / "docs"
    (docs / "old").mkdir()
    (docs / "old" / "gone.md").write_text("# Gone\n\nThe ferry once left at noon.\n", encoding="utf-8")
    cfg_path.write_text("index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n  - path: docs\n    name: d\n    types: [md]\n"
                        "    collections:\n      - { match: \"old/**\", collection: archive }\n", encoding="utf-8")
    _run(cfg_path, ["ingest"])

    def files(*flag):
        data = json.loads(_run(cfg_path, ["search", "ferry", "-k", "10", "--json", *flag]).stdout.decode("utf-8"))
        return sorted(h["rel_path"] for h in data["hits"])

    plain = files()
    assert "old/gone.md" not in plain and "notes.md" in plain  # archive hidden by default
    assert files("--archive") == files("--superseded") and "old/gone.md" in files("--archive")


def test_cli_status_without_index_exits_1(cfg_path):
    assert _run(cfg_path, ["status"]).returncode == 1


def test_cli_ingest_stdout_still_has_no_warning_word_and_files_line(cfg_path):
    out, err = _out(_run(cfg_path, ["ingest"]))
    assert "files:     2" in out and "warning" not in out.lower()
    out, err = _out(_run(cfg_path, ["ingest"]))
    assert "mode:      incremental" in out and "up to date: nothing re-embedded" in out and "files:     2" in out


def _orphan(cfg_path, name="11111111-2222-3333-4444-555555555555"):
    d = cfg_path.parent / ".index" / name
    d.mkdir()
    return d


def test_cli_status_orphan_wording_with_no_foreign_folder_keeps_the_held_open_caveat(cfg_path):
    _run(cfg_path, ["ingest"])
    _orphan(cfg_path)  # empty UUID folder: nothing foreign in it, so an ingest removes it
    out, _ = _out(_run(cfg_path, ["status"]))
    assert "orphans:     1 HNSW folders" in out and "an ingest removes them" in out, out
    assert "unless a running process still holds one open" in out, out


def test_cli_status_foreign_branch_keeps_the_held_open_caveat(cfg_path):
    """N1: 'removes 1' was promised while a held-open folder made ingest print 'removed 0 ... left 2'."""
    _run(cfg_path, ["ingest"])
    _orphan(cfg_path)
    decoy = _orphan(cfg_path, "22222222-2222-3333-4444-555555555555")
    (decoy / "readme.txt").write_text("keep me", encoding="utf-8")
    out, _ = _out(_run(cfg_path, ["status"]))
    assert "an ingest removes 1" in out and "hold other files and are left" in out, out
    assert "unless a running process still holds one open" in out, out


def test_vector_segment_folders_is_unknown_when_the_catalogue_lists_no_vector_segment(cfg_path):
    """N2: with no VECTOR row beside an existing collection, the live folder must not be called an orphan."""
    import sqlite3

    _run(cfg_path, ["ingest"])
    with sqlite3.connect(cfg_path.parent / ".index" / "chroma.sqlite3") as con:
        con.execute("DELETE FROM segments WHERE scope = 'VECTOR'")
    v = store.vector_segment_folders(cfg_path.parent / ".index")
    assert v["known"] is False and v["orphan"] == [] and v["orphan_bytes"] == 0 and v["live"] == [], v


UNKNOWN_CHILD = CHILD.replace("from memdex.cli import app", """from memdex import store
store.vector_segment_folders = lambda d: {{"live": [], "orphan": [], "known": False, "orphan_bytes": 0}}
from memdex.cli import app""")


def test_cli_status_says_unknown_instead_of_zero_orphans(cfg_path):
    _run(cfg_path, ["ingest"])
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMDEX_")}
    env["PYTHONIOENCODING"] = "utf-8"
    script = UNKNOWN_CHILD.format(tests_dir=str(Path(__file__).parent))
    p = subprocess.run([sys.executable, "-c", script, "status", "--config", str(cfg_path)],
                       capture_output=True, env=env, cwd=str(cfg_path.parent), timeout=180)
    out, err = _out(p)
    assert p.returncode == 0, err
    assert "orphans:     unknown" in out and "removes" not in out and "0 HNSW folders" not in out, out


SKIP_CHILD = CHILD.replace("from memdex.cli import app", """from memdex import store
_real = store.prune_orphan_segments
def _guarded(index_dir):
    return {{"removed": [], "left": [], "bytes": 0, "skipped": "no vector segment listed although a collection exists"}}
store.prune_orphan_segments = _guarded
from memdex.cli import app""")


def test_cli_ingest_prints_why_a_prune_was_skipped(cfg_path):
    """N2: the guard's reason was dropped on the way to the user."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMDEX_")}
    env["PYTHONIOENCODING"] = "utf-8"
    script = SKIP_CHILD.format(tests_dir=str(Path(__file__).parent))
    p = subprocess.run([sys.executable, "-c", script, "ingest", "--config", str(cfg_path)],
                       capture_output=True, env=env, cwd=str(cfg_path.parent), timeout=180)
    out, err = _out(p)
    assert p.returncode == 0, err
    assert "orphans:   not pruned - no vector segment listed although a collection exists" in out, out
    assert json.loads((cfg_path.parent / ".index" / "last_ingest.json").read_text(encoding="utf-8"))["orphans"]["skipped"], "report"
