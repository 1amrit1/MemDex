"""`memdex eval`: the exact score beside the search's own, the ef warning and `--baseline`, through the real entry point.

A child process, the fake embedder and a tmp config; never the real index.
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

QUESTIONS = (
    "k: 3\nquestions:\n"
    "  - q: the ferry leaves at nine\n    expect: [notes.md]\n"
    "  - q: Another file\n    expect: [more.md]\n"
    "  - q: nothing like this exists anywhere\n    expect: [absent.md]\n"
)


@pytest.fixture
def cfg_path(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "notes.md").write_text("# Notes\n\nThe ferry leaves at nine.\n\n## Tides\n\nBig flood tide.\n", encoding="utf-8")
    (docs / "more.md").write_text("# More\n\nAnother file.\n", encoding="utf-8")
    (tmp_path / "data" / "eval").mkdir(parents=True)
    (tmp_path / "data" / "eval" / "questions.yaml").write_text(QUESTIONS, encoding="utf-8")
    path = tmp_path / "memdex.yaml"
    path.write_text("index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n  - path: docs\n    name: d\n    types: [md]\n", encoding="utf-8")
    assert _run(path, ["ingest"]).returncode == 0
    return path


def _run(cfg_path: Path, args: list[str]) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMDEX_")}
    env["PYTHONIOENCODING"] = "utf-8"
    script = CHILD.format(tests_dir=str(Path(__file__).parent))
    return subprocess.run([sys.executable, "-c", script, *args, "--config", str(cfg_path)],
                          capture_output=True, env=env, cwd=str(cfg_path.parent), timeout=180)


def _saved(cfg_path):
    return json.loads((cfg_path.parent / "data" / "eval" / "last_result.json").read_text(encoding="utf-8"))


def test_cli_eval_prints_exact_beside_search_and_saves_schema_2(cfg_path):
    p = _run(cfg_path, ["eval"])
    out, err = p.stdout.decode("utf-8"), p.stderr.decode("utf-8")
    assert p.returncode == 0, err
    assert "recall@3 exact (judged):" in out and "recall@3 search:" in out and "DIFF" not in out
    saved = _saved(cfg_path)
    assert saved["schema"] == 2 and saved["judged_on"] == "exact" and saved["agreement"]["questions_differ"] == []
    s = saved["agreement"]["slots"]
    assert f"agreement: {s}/{s} top-3 slots" in out
    assert "warning" not in err  # a fresh index stores the ef MemDex wants
    log = [json.loads(line) for line in (cfg_path.parent / "data" / "logs" / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["caller"] for e in log].count("eval") == 3  # the exact pass is not logged


def test_cli_eval_warns_when_the_index_has_a_narrower_search(cfg_path):
    coll = store.get_collection(store.open_client(cfg_path.parent / ".index"))
    coll.modify(configuration={"hnsw": {"ef_search": 100}})
    del coll
    store.release_clients()
    p = _run(cfg_path, ["eval"])
    assert p.returncode == 0
    assert "stores ef_search 100; MemDex wants 1000" in p.stderr.decode("utf-8")


def test_cli_eval_baseline_verdict(cfg_path, tmp_path):
    assert _run(cfg_path, ["eval"]).returncode == 0
    first = _saved(cfg_path)
    same = tmp_path / "same.json"
    same.write_text(json.dumps(first), encoding="utf-8")
    p = _run(cfg_path, ["eval", "--baseline", str(same)])
    out = p.stdout.decode("utf-8")
    assert p.returncode == 0 and "HELD" in out and "rank changes: none" in out and "(exact)" in out

    better = {**first, "hits": first["hits"] + 1}
    f2 = tmp_path / "better.json"
    f2.write_text(json.dumps(better), encoding="utf-8")
    out = _run(cfg_path, ["eval", "--baseline", str(f2)]).stdout.decode("utf-8")
    assert "BELOW" in out

    old = {k: v for k, v in first.items() if k not in ("schema", "judged_on")}
    f3 = tmp_path / "old.json"
    f3.write_text(json.dumps(old), encoding="utf-8")
    assert "written before exact eval" in _run(cfg_path, ["eval", "--baseline", str(f3)]).stdout.decode("utf-8")

    p = _run(cfg_path, ["eval", "--baseline", str(tmp_path / "missing.json")])
    assert p.returncode == 2
