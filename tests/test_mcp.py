"""`memdex mcp`: the protocol and the five tools, in-process, with the fake embedder and a tmp index.

No real MCP client is needed: `McpServer.handle` takes the decoded message and returns the response, which is the
whole of the protocol surface. The child-process behaviour (stdout hygiene, CRLF, exit at EOF) is in
test_mcp_stdio.py.
"""

from __future__ import annotations

import json
import socket
import sqlite3

import pytest

from memdex import __version__, store
from memdex.config import load_config
from memdex.embedder import ModelMissing
from memdex.ingest import run_ingest
from memdex.mcpserver import PROTOCOL_VERSIONS, TOOLS, Backend, McpServer, format_hits, serve
from memdex.offline import NetworkBlocked, block_network
from memdex.querylog import read_log
from memdex.search import Hit, search
from fake_embedder import FakeEmbedder
from pdf_fixtures import good, locked_pdf, text_pdf

LONG = "\n\n".join(f"Paragraph {n} about harbour tides and ferry timetables for the island route." for n in range(60))
RULES = f"""# Rules

## Capture before change

Capture the current state before any write step and name the rollback.

## One line explanations

Keep every explanation to one line unless more is asked for.

## A long section

{LONG}
"""
STATUS = "# Status\n\n## Now\n\nThe ferry project is in review and the tide tables are posted.\n"
PLAN_A = "# Plan A\n\nAlpha plan about the harbour.\n"
PLAN_B = "# Plan B\n\nBravo plan about the harbour.\n"

CONFIG = (
    "index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n"
    "  - path: docs\n    name: docs\n    types: [md, pdf]\n"
    '    collections: [{ match: "rules/**", collection: rules }, { match: "status/**", collection: status }]\n'
)


def _build(tmp_path, with_pdf=True):
    docs = tmp_path / "docs"
    (docs / "rules").mkdir(parents=True)
    (docs / "status").mkdir()
    (docs / "rules" / "Rules.md").write_text(RULES, encoding="utf-8")
    (docs / "status" / "Status.md").write_text(STATUS, encoding="utf-8")
    (docs / "Plan A.md").write_text(PLAN_A, encoding="utf-8")
    (docs / "Plan B.md").write_text(PLAN_B, encoding="utf-8")
    if with_pdf:
        (docs / "guide.pdf").write_bytes(text_pdf([good("alpha"), good("bravo"), good("charlie")]))
    cfg_path = tmp_path / "memdex.yaml"
    cfg_path.write_text(CONFIG, encoding="utf-8")
    cfg = load_config(cfg_path)
    run_ingest(cfg, FakeEmbedder(), store.open_client(cfg.index_dir))
    store.release_clients()
    return cfg_path, cfg


@pytest.fixture
def built(tmp_path):
    return _build(tmp_path)


@pytest.fixture
def srv(built):
    cfg_path, cfg = built
    server = McpServer(Backend(str(cfg_path), embedder_factory=lambda c: FakeEmbedder()))
    server.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}})
    return server


_ids = iter(range(1, 10**6))


def rpc(server, method, params=None):
    msg = {"jsonrpc": "2.0", "id": next(_ids), "method": method}
    if params is not None:
        msg["params"] = params
    return server.handle(msg)


def call(server, name, args=None):
    out = rpc(server, "tools/call", {"name": name, "arguments": args or {}})
    assert "result" in out, out
    return out["result"]


def text_of(result):
    return result["content"][0]["text"]


def assert_failure(result, status, code):
    assert result["isError"] is True, result
    assert text_of(result).startswith(f"MemDex error {status} ({code}):"), text_of(result)
    assert "structuredContent" not in result


# ---- 1-5: the protocol --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("version", PROTOCOL_VERSIONS)
def test_initialize_echoes_every_supported_version(version):
    server = McpServer(Backend(None))
    res = rpc(server, "initialize", {"protocolVersion": version})["result"]
    assert res["protocolVersion"] == version
    assert res["capabilities"]["tools"] is not None
    assert res["serverInfo"]["name"] == "memdex" and res["serverInfo"]["version"] == __version__
    assert res["instructions"]


def test_initialize_answers_latest_for_an_unknown_version():
    res = rpc(McpServer(Backend(None)), "initialize", {"protocolVersion": "1999-01-01"})["result"]
    assert res["protocolVersion"] == "2025-11-25"


def test_structured_output_only_from_2025_06_18(built):
    cfg_path, _ = built

    def session(version):
        s = McpServer(Backend(str(cfg_path), embedder_factory=lambda c: FakeEmbedder()))
        rpc(s, "initialize", {"protocolVersion": version})
        return s

    old, new = session("2024-11-05"), session("2025-11-25")
    old_tools = rpc(old, "tools/list")["result"]["tools"]
    new_tools = rpc(new, "tools/list")["result"]["tools"]
    assert all("outputSchema" not in t and "title" not in t for t in old_tools)
    assert all("outputSchema" in t and "title" in t for t in new_tools)
    assert "title" not in rpc(old, "initialize", {"protocolVersion": "2024-11-05"})["result"]["serverInfo"]
    assert "structuredContent" not in call(old, "search", {"query": "harbour tides"})
    assert "structuredContent" in call(new, "search", {"query": "harbour tides"})


def test_tools_list_is_the_five_read_only_tools_in_a_fixed_order(srv):
    first = rpc(srv, "tools/list")["result"]["tools"]
    assert first == rpc(srv, "tools/list")["result"]["tools"]
    assert [t["name"] for t in first] == ["search", "rules", "list_files", "outline", "show"]
    assert [t["name"] for t in TOOLS] == [t["name"] for t in first]
    for t in first:
        assert t["inputSchema"]["type"] == "object" and t["inputSchema"]["additionalProperties"] is False
        assert t["annotations"]["readOnlyHint"] is True and t["annotations"]["openWorldHint"] is False
        assert len("mcp__memdex__" + t["name"]) <= 128


def test_ping_and_unknown_methods(srv):
    assert rpc(srv, "ping")["result"] == {}
    for method in ("server/discover", "resources/list", "nonsense"):
        err = rpc(srv, method)["error"]
        # -32022 would tell a dual-era client the server speaks the new revision and then break the handshake
        assert err["code"] == -32601 and err["code"] != -32022


def test_notifications_get_no_reply(srv):
    for msg in (
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}},
        {"jsonrpc": "2.0", "method": "tools/list"},
    ):
        assert srv.handle(msg) is None


# ---- 6: malformed input -------------------------------------------------------------------------------------------

def test_malformed_input(srv):
    sent = [b"{not json\n", b"[1, 2]\n", b'{"jsonrpc":"2.0","id":7}\n',
            json.dumps({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "nope"}}).encode() + b"\n",
            json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "search", "arguments": []}}).encode() + b"\n",
            b"\xff\xfe\n", b"\n"]
    out: list[bytes] = []
    assert serve(iter(sent), out.append, srv) == 0
    replies = [json.loads(b) for b in out]
    assert [(r["id"], r["error"]["code"]) for r in replies] == [(None, -32700), (None, -32600), (7, -32600), (8, -32602), (9, -32602), (None, -32700)]
    assert all(b.endswith(b"\n") and b"\n" not in b[:-1] for b in out)


# ---- 7-11: search and rules ---------------------------------------------------------------------------------------

def test_search_matches_the_library_call(srv, built):
    _, cfg = built
    res = call(srv, "search", {"query": "harbour tides ferry", "k": 4, "collection": "rules"})
    coll = store.get_collection(store.open_client(cfg.index_dir))
    expect = [h.as_dict() for h in search(FakeEmbedder(), coll, "harbour tides ferry", k=4, collection="rules")]
    store.release_clients()
    assert res["structuredContent"]["hits"] == expect and expect
    assert res["isError"] is False


def test_every_hit_is_cited(srv):
    res = call(srv, "search", {"query": "capture rollback write step ferry harbour", "k": 8})
    hits = res["structuredContent"]["hits"]
    body = text_of(res)
    assert hits
    for h in hits:
        place = f"page {h['page']}" if h["page"] else f"lines {h['start_line']}-{h['end_line']}"
        assert place in body
        assert h["heading_path"] in body  # in the header or opening the body, never absent


def _hit(text, heading="notes.md > Notes > Deep", page=0):
    return Hit(0.612, "notes.md", "C:/x/notes.md", heading, 3, 9, "docs", "P", text, "", False, "0:notes.md#0", page)


def test_citation_added_when_the_body_does_not_carry_it():
    """The 4.5a regression: a body that does not open with its heading path must not be printed uncited."""
    bare = format_hits("results", [_hit("just a body with no path")], "q", 5, 1.0)
    assert "notes.md § notes.md > Notes > Deep" in bare and "lines 3-9" in bare
    carried = format_hits("results", [_hit("notes.md > Notes > Deep\n\nbody")], "q", 5, 1.0)
    assert "§" not in carried  # already carried by the body: not repeated
    assert carried.count("notes.md > Notes > Deep") == 1


def test_a_pdf_hit_prints_its_page_not_lines():
    text = format_hits("results", [_hit("guide.pdf > page 3 of 3\nx", "guide.pdf > page 3 of 3", page=3)], "q", 5, 1.0)
    assert "page 3 ·" in text and "lines" not in text


def test_an_xlsx_hit_prints_its_sheet_and_rows_not_lines():
    """F5: the same citation as the CLI and the UI (`sheet 2, rows 15-20`)."""
    h = Hit(0.19, "b.xlsx", "C:/x/b.xlsx", "b.xlsx > sheet 2 of 4: Contacts", 28, 33, "docs", "P",
            "b.xlsx > sheet 2 of 4: Contacts\n\nrow 15 | x", "", False, "0:b.xlsx#0", 0, 2, 15, 20)
    text = format_hits("results", [h], "q", 5, 1.0)
    assert "sheet 2, rows 15-20 ·" in text and "lines" not in text


def test_pdf_search_cites_the_page(srv):
    res = call(srv, "search", {"query": "alpha ferries harbour tide tables", "collection": "references", "k": 10})
    pdf_hits = [h for h in res["structuredContent"]["hits"] if h["rel_path"] == "guide.pdf"]
    assert pdf_hits and all(h["page"] > 0 for h in pdf_hits)
    assert "page 1" in text_of(res) or "page 2" in text_of(res)


def test_rules_use_only_the_rules_collection_and_the_floor(srv):
    res = call(srv, "rules", {"query": "capture before change rollback write step", "min_score": 0.0})
    hits = res["structuredContent"]["hits"]
    assert hits and {h["collection"] for h in hits} == {"rules"}
    assert "Quote these as stored" in text_of(res)
    strict = call(srv, "rules", {"query": "capture before change rollback write step", "min_score": 1.0})
    assert strict["isError"] is False and "no hits" in text_of(strict) and strict["structuredContent"]["hits"] == []


# ---- 12-13: validation --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tool,args", [
    ("search", {"query": "x", "k": 0}),
    ("search", {"query": "x", "k": 21}),
    ("search", {"query": "x", "k": "5"}),
    ("search", {"query": "x", "k": True}),
    ("search", {"query": "   "}),
    ("search", {"query": "x", "bogus": 1}),
    ("rules", {"query": "x", "min_score": 1.5}),
    ("show", {"file": "Rules.md", "max_chars": 100}),
])
def test_bad_arguments_are_400s_the_model_can_read(srv, tool, args):
    assert_failure(call(srv, tool, args), 400, "bad_argument")


def test_unknown_collection_or_project_lists_the_valid_ones(srv):
    res = call(srv, "search", {"query": "harbour", "collection": "nope"})
    assert_failure(res, 400, "bad_argument")
    assert "rules" in text_of(res) and "status" in text_of(res)
    res = call(srv, "search", {"query": "harbour", "project": "nope"})
    assert_failure(res, 400, "bad_argument")
    assert "docs" in text_of(res)


# ---- 14-17: environment faults ------------------------------------------------------------------------------------

def test_missing_index_is_409_and_is_not_created(tmp_path):
    cfg_path = tmp_path / "memdex.yaml"
    cfg_path.write_text(CONFIG, encoding="utf-8")
    (tmp_path / "docs").mkdir()
    s = McpServer(Backend(str(cfg_path), embedder_factory=lambda c: FakeEmbedder()))
    assert_failure(call(s, "search", {"query": "x"}), 409, "no_index")
    assert not (tmp_path / ".index").exists()  # open_client would have mkdir'd it: read-only is structural


def test_database_without_a_memdex_collection_is_409(tmp_path):
    cfg_path = tmp_path / "memdex.yaml"
    cfg_path.write_text(CONFIG, encoding="utf-8")
    (tmp_path / "docs").mkdir()
    client = store.open_client(tmp_path / ".index")  # creates chroma.sqlite3, no collection
    del client
    store.release_clients()
    s = McpServer(Backend(str(cfg_path), embedder_factory=lambda c: FakeEmbedder()))
    assert_failure(call(s, "list_files"), 409, "no_index")


def test_missing_model_is_503(built):
    cfg_path, _ = built

    def boom(cfg):
        raise ModelMissing("embedding model not found in X - run: memdex fetch-model")

    s = McpServer(Backend(str(cfg_path), embedder_factory=boom))
    assert_failure(call(s, "search", {"query": "x"}), 503, "model_missing")


def test_config_faults_are_reported_per_call_and_tools_list_still_works(tmp_path):
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("sources: 5\n", encoding="utf-8")
    unparseable = tmp_path / "unparseable.yaml"
    unparseable.write_text("sources: [unclosed\n  - : :\n", encoding="utf-8")  # a YAMLError, which is not a ValueError (F3)
    for backend, code in ((Backend(None), "config_missing"), (Backend(str(tmp_path / "absent.yaml")), "config_error"),
                          (Backend(str(bad_yaml)), "config_error"), (Backend(str(unparseable)), "config_error")):
        s = McpServer(backend)
        assert len(rpc(s, "tools/list")["result"]["tools"]) == 5
        assert_failure(call(s, "search", {"query": "x"}), 500, code)


# ---- 18-20: regions -----------------------------------------------------------------------------------------------

def test_file_resolution_errors(srv):
    assert_failure(call(srv, "outline", {"file": "nothing-like-this"}), 404, "not_found")
    assert_failure(call(srv, "show", {"file": "../../Windows/win.ini"}), 404, "not_found")
    res = call(srv, "outline", {"file": "Plan"})
    assert_failure(res, 400, "ambiguous_file")
    assert "Plan A.md" in text_of(res) and "Plan B.md" in text_of(res)


def test_show_selector_errors(srv):
    assert_failure(call(srv, "show", {"file": "Rules.md", "heading": "No such section"}), 404, "not_found")
    assert_failure(call(srv, "show", {"file": "Rules.md", "heading": "Capture", "chunk": 0}), 400, "bad_argument")
    assert_failure(call(srv, "show", {"file": "Rules.md", "end_line": 5}), 400, "bad_argument")
    assert_failure(call(srv, "show", {"file": "Rules.md", "start_line": 9, "end_line": 5}), 400, "bad_argument")
    assert_failure(call(srv, "show", {"file": "Rules.md", "start_line": 99999}), 400, "bad_request")
    assert_failure(call(srv, "show", {"file": "Rules.md", "chunk": 999}), 404, "not_found")


def test_source_deleted_after_ingest_is_409(srv, built):
    cfg_path, _ = built
    (cfg_path.parent / "docs" / "status" / "Status.md").unlink()
    assert_failure(call(srv, "show", {"file": "Status.md"}), 409, "file_changed")


def test_unreadable_pdf_is_422_and_missing_support_is_503(srv, built, monkeypatch):
    cfg_path, _ = built
    (cfg_path.parent / "docs" / "guide.pdf").write_bytes(locked_pdf())
    assert_failure(call(srv, "show", {"file": "guide.pdf"}), 422, "unreadable")

    from memdex import regions
    from memdex.extract import PdfSupportMissing

    def missing(path):
        raise PdfSupportMissing()

    monkeypatch.setattr(regions, "read_document", missing)
    assert_failure(call(srv, "show", {"file": "Rules.md"}), 503, "pdf_support_missing")


def test_outline_and_list_files(srv):
    res = call(srv, "list_files", {"filter": "plan"})
    assert res["structuredContent"]["files"] == ["Plan A.md", "Plan B.md"]
    out = call(srv, "outline", {"file": "Rules.md"})
    assert out["structuredContent"]["file"] == "rules/Rules.md"
    assert 'show(file="rules/Rules.md"' in text_of(out) and "memdex show" not in text_of(out)


def test_show_truncates_and_says_how_to_continue(srv):
    res = call(srv, "show", {"file": "Rules.md", "heading": "A long section", "max_chars": 500})
    sc = res["structuredContent"]
    assert sc["truncated"] is True and sc["next"]["start_line"] > sc["start_line"]
    assert f'show(file="rules/Rules.md", start_line={sc["next"]["start_line"]}' in text_of(res)
    follow = call(srv, "show", {"file": "Rules.md", **{k: sc["next"][k] for k in ("start_line", "end_line")}, "max_chars": 39000})
    assert follow["structuredContent"]["truncated"] is False and follow["structuredContent"]["next"] is None


def test_show_a_whole_section_is_not_truncated(srv):
    res = call(srv, "show", {"file": "Rules.md", "heading": "Capture before change"})
    assert "Capture the current state" in text_of(res) and res["structuredContent"]["next"] is None


def test_stale_file_is_said_in_the_text(srv, built):
    cfg_path, _ = built
    p = cfg_path.parent / "docs" / "status" / "Status.md"
    p.write_text(STATUS + "\nAn extra line added after the ingest.\n", encoding="utf-8")
    res = call(srv, "show", {"file": "Status.md"})
    assert "has changed on disk since the last ingest" in text_of(res) and res["structuredContent"]["stale"] is True


# ---- 21-22: faults inside a tool ----------------------------------------------------------------------------------

def test_an_unexpected_exception_is_a_labelled_500_with_a_traceback_on_stderr(srv, monkeypatch, capsys):
    def boom(self, args):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(Backend, "search", boom)
    res = call(srv, "search", {"query": "x"})
    assert_failure(res, 500, "internal")
    assert "MemDex fault" in text_of(res) or "MemDex hit an internal error" in text_of(res)
    assert "RuntimeError: kaboom" in capsys.readouterr().err


def test_a_network_call_is_blocked_and_reported(srv, monkeypatch):
    block_network()

    def phone_home(self, args):
        socket.create_connection(("8.8.8.8", 53), timeout=1)

    monkeypatch.setattr(Backend, "search", phone_home)
    assert_failure(call(srv, "search", {"query": "x"}), 500, "network_blocked")


# ---- 23-26: log, read-only, freshness, release --------------------------------------------------------------------

def _all_five(srv):
    call(srv, "search", {"query": "harbour"})
    call(srv, "rules", {"query": "capture before change"})
    call(srv, "list_files")
    call(srv, "outline", {"file": "Rules.md"})
    call(srv, "show", {"file": "Rules.md", "heading": "Capture"})


def test_every_tool_call_is_logged_with_caller_mcp(srv, built):
    _, cfg = built
    _all_five(srv)
    entries = read_log(cfg, n=20, caller="mcp")
    assert len(entries) == 5
    kinds = {e["query"].split()[0]: e["filters"].get("kind") for e in entries}
    assert kinds["outline"] == "outline" and kinds["show"] == "show"


def _counts(index_dir):
    con = sqlite3.connect(f"file:{(index_dir / 'chroma.sqlite3').as_posix()}?mode=ro", uri=True)
    try:
        return con.execute("select count(*) from embeddings").fetchone()[0], con.execute("select count(*) from embedding_metadata").fetchone()[0]
    finally:
        con.close()


def test_the_tools_never_write_the_index(srv, built):
    _, cfg = built
    before = (_counts(cfg.index_dir), sorted(p.name for p in cfg.index_dir.iterdir()))
    _all_five(srv)
    assert (_counts(cfg.index_dir), sorted(p.name for p in cfg.index_dir.iterdir())) == before


def test_an_ingest_between_calls_is_seen_by_the_next_call(srv, built):
    cfg_path, cfg = built
    def bodies():  # the header repeats the query, so look at the passages only
        return " ".join(h["text"] for h in call(srv, "search", {"query": "zebra crossing"})["structuredContent"]["hits"])

    assert "zebra" not in bodies()
    (cfg_path.parent / "docs" / "status" / "Status.md").write_text("# Status\n\n## Now\n\nzebra crossing zebra\n", encoding="utf-8")
    run_ingest(cfg, FakeEmbedder(), store.open_client(cfg.index_dir))
    store.release_clients()
    assert "zebra" in bodies()


# The "client released" check is OS-level, in test_mcp_stdio.py (a child server, then ingest --full): an assertion on
# Chroma's own client cache passed even while the files were still held (review r1 F2).


def test_show_ceiling_keeps_the_whole_text_block_under_40000_chars(srv):
    assert_failure(call(srv, "show", {"file": "Rules.md", "max_chars": 40000}), 400, "bad_argument")
    res = call(srv, "show", {"file": "Rules.md", "heading": "A long section", "max_chars": 39000})
    assert len(text_of(res)) < 40000


def test_the_409_says_what_to_do(srv, built):
    cfg_path, _ = built
    (cfg_path.parent / "docs" / "status" / "Status.md").unlink()
    msg = text_of(call(srv, "show", {"file": "Status.md"}))
    assert "moved, deleted or locked" in msg and "memdex ingest" in msg


def test_next_keeps_the_callers_page_size(srv):
    res = call(srv, "show", {"file": "Rules.md", "heading": "A long section", "max_chars": 700})
    nxt = res["structuredContent"]["next"]
    assert nxt["max_chars"] == 700 and "max_chars=700" in text_of(res)
    follow = call(srv, "show", {"file": "Rules.md", **nxt})
    assert follow["structuredContent"]["chars"] >= 0 and follow["isError"] is False


def _blocks(res):
    import re
    return [b for b in re.split(r"\n(?=\[\d+\] )", text_of(res)) if re.match(r"\[\d+\] ", b)]


def test_every_hit_block_carries_its_own_citation(srv):
    res = call(srv, "search", {"query": "capture rollback write step ferry harbour", "k": 8})
    hits = res["structuredContent"]["hits"]
    blocks = _blocks(res)
    assert hits and len(blocks) == len(hits)
    for h, b in zip(hits, blocks):
        place = f"page {h['page']}" if h["page"] else f"lines {h['start_line']}-{h['end_line']}"
        assert place in b and h["heading_path"] in b


def test_show_header_names_the_section_and_its_lines(srv, built):
    plain = call(srv, "show", {"file": "Rules.md", "heading": "Capture before change"})
    sc = plain["structuredContent"]
    assert f"--- {sc['heading_path']}  (lines {sc['start_line']}-{sc['end_line']}," in text_of(plain)
    cut = call(srv, "show", {"file": "Rules.md", "heading": "A long section", "max_chars": 500})
    sc = cut["structuredContent"]
    assert f"--- {sc['heading_path']}  (lines {sc['start_line']}-{sc['end_line']}," in text_of(cut)
    cfg_path, _ = built
    p = cfg_path.parent / "docs" / "status" / "Status.md"
    p.write_text(STATUS + "\nExtra.\n", encoding="utf-8")
    stale = call(srv, "show", {"file": "Status.md"})
    assert f"--- {stale['structuredContent']['heading_path']}  (lines " in text_of(stale)
