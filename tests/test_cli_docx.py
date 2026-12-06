"""`memdex ingest` / `show` with Word documents, through the real entry point in a child process (fake embedder).

A damaged document is a warning on stderr and the run still exits 0, like a damaged PDF or workbook.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from docx_fixtures import NOT_A_ZIP, heading_styles, make_docx, p, styles_xml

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
    (docs / "good.docx").write_bytes(make_docx(
        p("Ferry", "Heading1") + p("The ferry leaves at nine.") + p("Tides", "Heading1") + p("Flood tide at noon."),
        styles_xml=styles_xml(heading_styles()),
    ))
    (docs / "broken.docx").write_bytes(NOT_A_ZIP)
    path = tmp_path / "memdex.yaml"
    path.write_text(
        "index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n  - path: docs\n    name: d\n    types: [docx]\n",
        encoding="utf-8",
    )
    return path


def _run(cfg_path: Path, args: list[str]) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMDEX_")}
    env["PYTHONIOENCODING"] = "utf-8"
    script = CHILD.format(tests_dir=str(Path(__file__).parent))
    return subprocess.run(
        [sys.executable, "-c", script, *args, "--config", str(cfg_path)],
        capture_output=True, env=env, cwd=str(cfg_path.parent), timeout=180,
    )


def test_ingest_with_a_broken_docx_warns_on_stderr_and_exits_0(cfg_path):
    out = _run(cfg_path, ["ingest"])
    stdout, stderr = out.stdout.decode("utf-8"), out.stderr.decode("utf-8")
    assert out.returncode == 0, stderr
    assert "warning: broken.docx is damaged" in stderr
    assert "warning" not in stdout and "files:     1" in stdout


def test_show_prints_a_word_section_and_exits_0(cfg_path):
    assert _run(cfg_path, ["ingest"]).returncode == 0
    out = _run(cfg_path, ["show", "good.docx", "-H", "Tides"])
    assert out.returncode == 0, out.stderr.decode("utf-8")
    text = out.stdout.decode("utf-8")
    assert "Flood tide at noon." in text and "ferry leaves" not in text
