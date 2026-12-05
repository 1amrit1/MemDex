"""`memdex mcp` as a real child process: what a client actually sees on the pipe.

The in-process tests (test_mcp.py) cover the protocol and the tools. These cover what only a process boundary
shows: that stdout carries nothing but protocol even when a library prints, that CRLF lines are accepted,
that UTF-8 survives a cp1252 console, and that the process exits when the client closes stdin.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from memdex import store
from memdex.config import load_config
from memdex.ingest import run_ingest
from fake_embedder import FakeEmbedder
from test_cli_encoding import DOC, HOSTILE

# Same swap as test_cli_encoding.py: the CLI resolves Embedder at call time, so replacing the attribute is enough.
CHILD = """
import sys
sys.path.insert(0, {tests_dir!r})
import memdex.embedder as embedder_module
from fake_embedder import FakeEmbedder
embedder_module.Embedder = FakeEmbedder
{extra}
from memdex.cli import app
app()
"""

NOISE = """
import os
from memdex.mcpserver import Backend
_orig = Backend.search
def noisy(self, args):
    print("NOISE")                      # Python-level print
    os.write(1, b"NOISE\\n")             # C-level write straight to fd 1
    return _orig(self, args)
Backend.search = noisy
"""


@pytest.fixture
def indexed(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "HOSTILE.md").write_text(DOC, encoding="utf-8")
    cfg_path = tmp_path / "memdex.yaml"
    cfg_path.write_text(
        "index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n  - path: docs\n    name: hostile\n    types: [md]\n"
        '    collections: [{ match: "**", collection: rules }]\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    run_ingest(cfg, FakeEmbedder(), store.open_client(cfg.index_dir))
    store.release_clients()
    return cfg_path


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMDEX_")}
    env["PYTHONIOENCODING"] = "cp1252"
    return env


def _run(cwd: Path, args: list[str], lines: list[bytes], extra: str = ""):
    script = CHILD.format(tests_dir=str(Path(__file__).parent), extra=extra)
    return subprocess.run(
        [sys.executable, "-c", script, "mcp", *args],
        input=b"".join(lines), capture_output=True, env=_env(), cwd=str(cwd), timeout=60,
    )


def _msg(id_, method, params=None, eol=b"\n"):
    m = {"jsonrpc": "2.0", "id": id_, "method": method}
    if params is not None:
        m["params"] = params
    return json.dumps(m, ensure_ascii=False).encode("utf-8") + eol


def _parse(stdout: bytes) -> list[dict]:
    return [json.loads(line.decode("utf-8")) for line in stdout.splitlines()]


def _session(eol=b"\n"):
    return [
        _msg(1, "initialize", {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}, eol),
        b'{"jsonrpc":"2.0","method":"notifications/initialized"}' + eol,
        _msg(2, "tools/list", None, eol),
        _msg(3, "tools/call", {"name": "search", "arguments": {"query": f"marks that cp1252 cannot encode {HOSTILE}", "k": 3}}, eol),
        _msg(4, "ping", None, eol),
    ]


def test_a_full_session_over_a_cp1252_console(indexed):
    out = _run(indexed.parent, ["--config", str(indexed)], _session())
    err = out.stderr.decode("utf-8", "replace")
    assert out.returncode == 0, err  # exits at EOF of stdin
    replies = _parse(out.stdout)
    assert [r["id"] for r in replies] == [1, 2, 3, 4]
    assert len(replies[1]["result"]["tools"]) == 5
    result = replies[2]["result"]
    assert result["isError"] is False, result
    assert "✅" in result["content"][0]["text"], "the hostile characters must round-trip"
    assert any("✅" in h["text"] for h in result["structuredContent"]["hits"])
    assert replies[3]["result"] == {}


def test_stdout_stays_clean_when_a_library_prints(indexed):
    out = _run(indexed.parent, ["--config", str(indexed)], _session(), extra=NOISE)
    err = out.stderr.decode("utf-8", "replace")
    assert out.returncode == 0, err
    assert [r["id"] for r in _parse(out.stdout)] == [1, 2, 3, 4]  # every stdout line is still JSON-RPC
    assert err.count("NOISE") == 2, err


def test_crlf_lines_banner_and_silence_before_the_first_request(indexed):
    out = _run(indexed.parent, ["--config", str(indexed)], _session(eol=b"\r\n"))
    assert out.returncode == 0
    assert [r["id"] for r in _parse(out.stdout)] == [1, 2, 3, 4]
    err = out.stderr.decode("utf-8", "replace")
    assert str(indexed) in err and "offline guard on" in err and "first method: initialize" in err
    idle = _run(indexed.parent, ["--config", str(indexed)], [])
    assert idle.returncode == 0 and idle.stdout == b""


def test_without_a_config_it_still_starts_and_each_call_says_why(tmp_path):
    out = _run(tmp_path, [], _session())
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    replies = _parse(out.stdout)
    assert len(replies[1]["result"]["tools"]) == 5
    assert replies[2]["result"]["isError"] is True
    assert "(config_missing)" in replies[2]["result"]["content"][0]["text"]


def test_a_full_rebuild_under_a_running_server_leaves_no_orphan_folder(indexed):
    """F1/F2 (P1-10 review r1): the server must hold no HNSW file between calls (plan D10).

    OS-level on purpose: a child `memdex mcp` answers a search and stays alive; `memdex ingest --full` then runs in
    another process, and the old segment folder must be removable. An in-process check of Chroma's client cache
    passed even while Windows still held the files (that is how the first version of this test missed F1).
    """
    script = CHILD.format(tests_dir=str(Path(__file__).parent), extra="")
    server = subprocess.Popen(
        [sys.executable, "-c", script, "mcp", "--config", str(indexed)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=_env(), cwd=str(indexed.parent),
    )
    try:
        server.stdin.write(_msg(1, "initialize", {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}))
        server.stdin.write(_msg(2, "tools/call", {"name": "search", "arguments": {"query": "marks that cp1252 cannot encode", "k": 3}}))
        server.stdin.flush()
        for _ in range(2):  # both replies; the second proves the search ran and the index was opened
            reply = json.loads(server.stdout.readline().decode("utf-8"))
        assert reply["result"]["isError"] is False, reply
        assert server.poll() is None, "the server must still be running during the rebuild"

        rebuild = subprocess.run(
            [sys.executable, "-c", script, "ingest", "--full", "--config", str(indexed)],
            capture_output=True, env=_env(), cwd=str(indexed.parent), timeout=120,
        )
        assert rebuild.returncode == 0, rebuild.stderr.decode("utf-8", "replace")
        assert server.poll() is None
        folders = store.vector_segment_folders(load_config(indexed).index_dir)
        assert folders["known"] and folders["orphan"] == [], folders
    finally:
        server.stdin.close()
        server.wait(timeout=30)
