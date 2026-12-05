"""`memdex ingest` / `show` with Excel workbooks, through the real entry point in a child process (fake embedder).

A hidden sheet is a warning on stderr and the run still exits 0; a missing openpyxl is a failure (exit 1)
that happens before the index is touched, and `show` then prints the message and exits 2 with no traceback.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from xlsx_fixtures import workbook

CHILD = """
import sys
sys.path.insert(0, {tests_dir!r})
{prologue}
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
    (docs / "notes.md").write_text("# Notes\n\nThe ferry leaves at nine.\n", encoding="utf-8")
    (docs / "book.xlsx").write_bytes(workbook(
        [("Budget", [["Item", "Amount"], ["Rent", 1200]]), ("Lookup", [["zanzibar-lookup-7731"]])], hidden=("Lookup",)))
    path = tmp_path / "memdex.yaml"
    path.write_text(
        "index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n  - path: docs\n    name: d\n    types: [md, xlsx]\n",
        encoding="utf-8",
    )
    return path


def _run(cfg_path: Path, args: list[str], prologue: str = "") -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMDEX_")}
    env["PYTHONIOENCODING"] = "utf-8"
    script = CHILD.format(tests_dir=str(Path(__file__).parent), prologue=prologue)
    return subprocess.run(
        [sys.executable, "-c", script, *args, "--config", str(cfg_path)],
        capture_output=True, env=env, cwd=str(cfg_path.parent), timeout=180,
    )


def test_ingest_with_a_hidden_sheet_warns_on_stderr_and_exits_0(cfg_path):
    out = _run(cfg_path, ["ingest"])
    stdout, stderr = out.stdout.decode("utf-8"), out.stderr.decode("utf-8")
    assert out.returncode == 0, stderr
    assert "warning: book.xlsx: hidden sheet Lookup was not indexed" in stderr
    assert "warning" not in stdout and "files:     2" in stdout


def test_ingest_with_openpyxl_missing_exits_1_with_the_install_hint(cfg_path):
    out = _run(cfg_path, ["ingest"], prologue="sys.modules['openpyxl'] = None")
    assert out.returncode == 1
    assert "openpyxl package is missing" in out.stderr.decode("utf-8")
    assert b"files:" not in out.stdout


def test_show_on_a_workbook_with_openpyxl_missing_prints_the_message_and_exits_2(cfg_path):
    assert _run(cfg_path, ["ingest"]).returncode == 0
    out = _run(cfg_path, ["show", "book.xlsx"], prologue="sys.modules['openpyxl'] = None")
    err = out.stderr.decode("utf-8")
    assert out.returncode == 2 and "openpyxl package is missing" in err and "Traceback" not in err
