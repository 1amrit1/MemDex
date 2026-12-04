"""`memdex ingest` with PDFs, through the real entry point in a child process (fake embedder, no model, no network).

A skipped PDF is a warning on stderr and the run still exits 0; a missing PyMuPDF is a failure (exit 1)
that happens before the index is touched.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from pdf_fixtures import good, text_pdf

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
    (docs / "good.pdf").write_bytes(text_pdf([good("alpha")]))
    (docs / "scan.pdf").write_bytes(text_pdf([None, None]))
    path = tmp_path / "memdex.yaml"
    path.write_text(
        "index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n  - path: docs\n    name: d\n    types: [md, pdf]\n",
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


def test_ingest_with_a_scanned_pdf_warns_on_stderr_and_exits_0(cfg_path):
    out = _run(cfg_path, ["ingest"])
    stdout, stderr = out.stdout.decode("utf-8"), out.stderr.decode("utf-8")
    assert out.returncode == 0, stderr
    assert "warning: scan.pdf has no text layer: its 2 pages are images" in stderr
    assert "warning" not in stdout and "files:     2" in stdout  # notes.md and good.pdf; the report is unaffected


def test_ingest_with_pymupdf_missing_exits_1_with_the_install_hint(cfg_path):
    out = _run(cfg_path, ["ingest"], prologue="sys.modules['pymupdf'] = None")
    assert out.returncode == 1
    assert "PyMuPDF package is missing" in out.stderr.decode("utf-8")
    assert b"files:" not in out.stdout  # no report: nothing was indexed


# ---- `show` on a PDF that cannot be read: a message and exit 2, never a traceback ------------------------------

def test_show_on_a_pdf_with_pymupdf_missing_prints_the_message_and_exits_2(cfg_path):
    assert _run(cfg_path, ["ingest"]).returncode == 0
    out = _run(cfg_path, ["show", "good.pdf"], prologue="sys.modules['pymupdf'] = None")
    err = out.stderr.decode("utf-8")
    assert out.returncode == 2 and "PyMuPDF package is missing" in err and "Traceback" not in err


def test_show_on_a_pdf_whose_reader_faults_prints_the_internal_error_and_exits_2(cfg_path):
    assert _run(cfg_path, ["ingest"]).returncode == 0
    prologue = (
        "import memdex.extract as _x\n"
        "def _boom(data, name):\n    raise RuntimeError('mupdf blew up')\n"
        "_x.extract_pdf = _boom"
    )
    out = _run(cfg_path, ["show", "good.pdf"], prologue=prologue)
    err = out.stderr.decode("utf-8")
    assert out.returncode == 2 and "internal error (RuntimeError: mupdf blew up)" in err and "Traceback" not in err
