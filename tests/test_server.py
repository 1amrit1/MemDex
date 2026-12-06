"""End-to-end through the HTTP API with the fake embedder: projects -> upload -> ingest -> search -> log -> eval."""

import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from memdex.ui.server import AppState, make_server, parse_multipart


@pytest.fixture
def server(tmp_cfg, fake_embedder):
    _, load = tmp_cfg
    state = AppState(load, embedder_factory=lambda cfg: fake_embedder)
    srv = make_server(state, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{state.port}", state
    finally:
        srv.shutdown()
        srv.server_close()


def _call(base, path, method="GET", body=None, ctype="application/json"):
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = Request(base + path, data=data, method=method, headers={"Content-Type": ctype} if data else {})
    try:
        with urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode())
    except HTTPError as e:
        return e.code, json.loads(e.read().decode())


def _multipart(fields: dict, files: list[tuple[str, bytes]]):
    b = b"----memdex-test-boundary"
    out = []
    for k, v in fields.items():
        out.append(b"--" + b + b"\r\nContent-Disposition: form-data; name=\"" + k.encode() + b"\"\r\n\r\n" + v.encode() + b"\r\n")
    for name, data in files:
        out.append(b"--" + b + b"\r\nContent-Disposition: form-data; name=\"files\"; filename=\"" + name.encode() + b"\"\r\nContent-Type: application/octet-stream\r\n\r\n" + data + b"\r\n")
    out.append(b"--" + b + b"--\r\n")
    return b"".join(out), f"multipart/form-data; boundary={b.decode()}"


def test_parse_multipart_roundtrip():
    body, ctype = _multipart({"project": "P", "folder": "a/b"}, [("x.md", b"# hi\n\xe2\x9c\x93 utf8 and \x00 binary")])
    fields, files = parse_multipart(ctype, body)
    assert fields == {"project": "P", "folder": "a/b"} and files == [("x.md", b"# hi\n\xe2\x9c\x93 utf8 and \x00 binary")]


def test_full_flow(server, tmp_path):
    base, state = server
    status, page = 200, urlopen(base + "/", timeout=10).read()
    assert b"<title>MemDex</title>" in page

    code, h = _call(base, "/api/health")
    assert code == 200 and h["chunks"] == 0 and h["index_open"] is True and h["projects"] == 0 and h["setup"]["hook_json"]

    assert _call(base, "/api/search?q=anything")[0] == 409  # no index yet
    assert _call(base, "/api/search?q=")[0] == 400

    code, r = _call(base, "/api/projects", "POST", {"name": "Travel"})
    assert code == 201 and r["created"] is True
    assert _call(base, "/api/projects", "POST", {"name": "../x"})[0] == 400
    code, r = _call(base, "/api/projects/folders", "POST", {"project": "Travel", "folder": "2026"})
    assert code == 201

    body, ctype = _multipart({"project": "Travel", "folder": "2026", "reindex": "true"},
                             [("ferry.md", b"# Ferry\n\nThe ferry to Langdale leaves at nine from Horseshoe Bay.\n"),
                              ("bad.pdf", b"%PDF-1.4"),
                              ("notes.txt", b"Skookumchuck rapids are best at a big flood tide.\n")])
    code, r = _call(base, "/api/upload", "POST", body, ctype)
    assert code == 200 and [s["rel_path"] for s in r["saved"]] == ["2026/ferry.md", "2026/notes.txt"]
    assert r["errors"][0]["name"] == "bad.pdf" and r["errors"][0]["status"] == 422 and r["errors"][0]["code"] == "pdf_corrupt"
    assert "damaged or is not a real PDF" in r["errors"][0]["error"]
    assert r["reindex_started"] is True

    for _ in range(100):
        if not state.ingest_status["running"]:
            break
        time.sleep(0.1)
    st = state.ingest_status
    assert st["error"] is None, st
    assert st["report"]["files"] == 2 and st["report"]["by_project"] == {"Travel": st["report"]["chunks"]}

    code, p = _call(base, "/api/projects")
    assert p["projects"][0]["files"] == 2 and p["projects"][0]["folders"] == ["2026"]

    code, s = _call(base, "/api/search?q=ferry+to+Langdale+leaves+at+nine+from+Horseshoe+Bay&k=5&project=Travel")
    assert code == 200 and s["hits"][0]["rel_path"] == "2026/ferry.md" and s["hits"][0]["project"] == "Travel" and s["hits"][0]["collection"] == "docs"
    assert "## MemDex results for" in s["context"]
    # each hit is cited once, in its ### header: no body line may repeat a heading path (P1-05)
    paths = {h["heading_path"] for h in s["hits"]}
    assert not any(line in paths for line in s["context"].split("\n"))
    assert _call(base, "/api/search?q=ferry&project=Nope")[1]["hits"] == []

    code, lg = _call(base, "/api/log?n=5")
    assert lg["total"] == 2 and lg["entries"][0]["caller"] == "ui" and lg["entries"][0]["query"] == "ferry"
    assert _call(base, "/api/log?n=5&caller=bogus")[0] == 400

    code, h = _call(base, "/api/health")
    assert h["files"] == 2 and h["by_project"] == {"Travel": h["chunks"]} and h["needs_reingest"] is False and h["last_ingest"]["files"] == 2

    cfg = state.cfg
    cfg.eval_dir.mkdir(parents=True)
    (cfg.eval_dir / "questions.yaml").write_text(
        "k: 3\nquestions:\n  - q: ferry to Langdale leaves at nine from Horseshoe Bay\n    project: Travel\n    expect: [{rel_path: 2026/ferry.md, heading: Ferry}]\n"
        "  - q: Skookumchuck rapids are best at a big flood tide\n    expect: [2026/notes.txt]\n  - q: completely unrelated zebra\n    expect: [nothing.md]\n", encoding="utf-8")
    code, ev = _call(base, "/api/eval/run", "POST", {})
    assert code == 200 and ev["result"]["n"] == 3 and ev["result"]["hits"] == 2 and ev["result"]["rows"][0]["rank"] == 1
    assert ev["result"]["judged_on"] == "exact" and ev["result"]["hnsw"]["hits"] == 2 and ev["result"]["agreement"]["questions_differ"] == []
    assert _call(base, "/api/eval")[1]["result"]["recall_at_k"] == round(2 / 3, 4)

    assert _call(base, "/api/nope")[0] == 404


def test_search_tab_has_download_button_disabled_until_results(server):
    base, _ = server
    page = urlopen(base + "/", timeout=10).read().decode()
    assert 'id="s-dl" disabled' in page and 'id="s-copy" disabled' in page
    assert "function contextFilename" in page


def test_health_env_overrides_quiet_when_nothing_set(server, tmp_path, monkeypatch):
    base, _ = server
    monkeypatch.chdir(tmp_path)
    status, h = _call(base, "/api/health")
    assert status == 200 and h["env_overrides"]["settings"] == {} and h["env_overrides"]["warning"] is None
    assert h["env_overrides"]["env_file"] is None


def test_health_warns_about_cwd_env_outside_config_folder(server, tmp_path, monkeypatch):
    base, _ = server
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / ".env").write_text("MEMDEX_MODEL_DIR=models\n", encoding="utf-8")
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("MEMDEX_MODEL_DIR", "models")  # what load_env() does at CLI start-up
    _, h = _call(base, "/api/health")
    ov = h["env_overrides"]
    assert ov["settings"]["MEMDEX_MODEL_DIR"]["source"] == ".env" and ov["env_file_outside_config"] is True
    assert "MEMDEX_MODEL_DIR" in ov["warning"] and ov["env_file"].endswith(".env")


def test_health_no_warning_when_env_is_in_config_folder_or_is_real_env(server, tmp_path, monkeypatch):
    base, _ = server
    # .env beside memdex.yaml (tmp_path) is the supported setup -> reported but no warning
    (tmp_path / ".env").write_text("MEMDEX_MAX_CHARS=800\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MEMDEX_MAX_CHARS", "800")
    _, h = _call(base, "/api/health")
    assert h["env_overrides"]["settings"]["MEMDEX_MAX_CHARS"]["source"] == ".env" and h["env_overrides"]["warning"] is None
    # a real environment variable that differs from the cwd .env is labelled "environment", not blamed on the file
    other = tmp_path / "other"
    other.mkdir()
    (other / ".env").write_text("MEMDEX_MAX_CHARS=900\n", encoding="utf-8")
    monkeypatch.chdir(other)
    _, h = _call(base, "/api/health")
    assert h["env_overrides"]["settings"]["MEMDEX_MAX_CHARS"]["source"] == "environment" and h["env_overrides"]["warning"] is None


# ---- PDF uploads and the error contract (Milestone 7, runbook 4.8 D12/D13/D16/D17, 10.9) ---------------------

import sys

from memdex import extract
from memdex.ui import server as server_module
from pdf_fixtures import good, locked_pdf, text_pdf


def _upload_pdf(base, files, project="Docs", reindex="false"):
    _call(base, "/api/projects", "POST", {"name": project})
    body, ctype = _multipart({"project": project, "folder": "", "reindex": reindex}, files)
    return _call(base, "/api/upload", "POST", body, ctype)


def _wait(state):
    for _ in range(100):
        if not state.ingest_status["running"]:
            return
        time.sleep(0.1)
    raise AssertionError("ingest did not finish")


def test_upload_image_only_pdf_is_422_with_the_message(server):
    base, _ = server
    code, r = _upload_pdf(base, [("scan.pdf", text_pdf([None, None]))])
    assert code == 422 and r["saved"] == []
    [e] = r["errors"]
    assert (e["name"], e["status"], e["code"]) == ("scan.pdf", 422, "pdf_image_only")
    assert e["error"].startswith("scan.pdf has no text layer: its 2 pages are images")


def test_upload_encrypted_pdf_is_422(server):
    base, _ = server
    code, r = _upload_pdf(base, [("locked.pdf", locked_pdf("pw"))])
    assert code == 422 and r["errors"][0]["code"] == "pdf_encrypted"


def test_upload_oversize_pdf_is_413(server, monkeypatch):
    base, _ = server
    monkeypatch.setattr(extract, "MAX_PDF_BYTES", 100)
    code, r = _upload_pdf(base, [("big.pdf", text_pdf([good("a")]))])
    assert code == 413 and r["errors"][0]["code"] == "pdf_too_large"


def test_upload_rtf_is_415(server):
    base, _ = server
    code, r = _upload_pdf(base, [("notes.rtf", b"not really rtf")])
    assert code == 415 and r["errors"][0]["error"] == (
        "notes.rtf: MemDex reads .md, .txt, .pdf, .xlsx and .docx files. Save it as PDF, Word (.docx) or plain text and add that."
    )


def test_upload_mixed_failures_with_nothing_saved_is_400_and_each_entry_keeps_its_status(server):
    base, _ = server
    code, r = _upload_pdf(base, [("scan.pdf", text_pdf([None])), ("notes.rtf", b"x")])
    assert code == 400 and sorted(e["status"] for e in r["errors"]) == [415, 422]


def test_upload_good_plus_scan_is_200_and_lists_the_refusal(server):
    base, _ = server
    code, r = _upload_pdf(base, [("good.pdf", text_pdf([good("a")])), ("scan.pdf", text_pdf([None]))])
    assert code == 200 and [s["name"] for s in r["saved"]] == ["good.pdf"] and r["saved"][0]["warnings"] == []
    assert r["errors"][0]["name"] == "scan.pdf" and r["errors"][0]["status"] == 422


def test_upload_partly_scanned_pdf_is_200_with_a_warning_and_is_saved(server):
    base, state = server
    code, r = _upload_pdf(base, [("mixed.pdf", text_pdf([good("a"), None, good("c")]))])
    assert code == 200 and r["errors"] == []
    [w] = r["saved"][0]["warnings"]
    assert (w["code"], w["status"]) == ("pdf_partly_scanned", 200) and "page 2 of 3" in w["message"]
    assert (state.cfg.sources_dir / "Docs" / "mixed.pdf").is_file()


def test_a_refused_pdf_is_not_written_to_the_project(server):
    base, state = server
    _upload_pdf(base, [("scan.pdf", text_pdf([None]))])
    assert not (state.cfg.sources_dir / "Docs" / "scan.pdf").exists()


def test_upload_with_pymupdf_missing_is_503(server, monkeypatch):
    base, _ = server
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    code, r = _upload_pdf(base, [("good.pdf", text_pdf([good("a")]))])
    assert code == 503 and "PyMuPDF package is missing" in r["error"]


def test_ingest_poll_reports_a_failed_job_with_its_own_status(server, fake_embedder, monkeypatch):
    base, state = server
    _upload_pdf(base, [("n.md", b"# Hello\n\nworld text here\n")])
    monkeypatch.setattr(fake_embedder, "is_present", lambda: False)
    assert _call(base, "/api/ingest", "POST")[0] == 202
    _wait(state)
    code, st = _call(base, "/api/ingest/status")
    assert code == 503 and st["error"]["status"] == 503 and st["error"]["code"] == "model_missing"
    assert "embedding model not found" in st["error"]["message"] and st["running"] is False


def test_ingest_poll_with_nothing_to_index_is_409(server):
    base, state = server
    assert _call(base, "/api/ingest", "POST")[0] == 202
    _wait(state)
    code, st = _call(base, "/api/ingest/status")
    assert code == 409 and st["error"]["code"] == "nothing_to_ingest"


def test_ingest_poll_unexpected_failure_is_500_internal(server, monkeypatch):
    base, state = server
    _upload_pdf(base, [("n.md", b"# Hello\n\nworld text here\n")])

    def boom(*a, **k):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(server_module, "run_ingest", boom)
    _call(base, "/api/ingest", "POST")
    _wait(state)
    code, st = _call(base, "/api/ingest/status")
    assert code == 500 and st["error"]["code"] == "internal"
    assert st["error"]["message"].startswith("Indexing failed with an internal error (RuntimeError: disk on fire).")


def test_ingest_poll_missing_pymupdf_is_503_and_the_index_is_untouched(server, monkeypatch):
    base, state = server
    _upload_pdf(base, [("n.md", b"# Hello\n\nworld text here\n"), ("good.pdf", text_pdf([good("a")]))], reindex="true")
    _wait(state)
    assert state.ingest_status["error"] is None
    before = _call(base, "/api/health")[1]["chunks"]
    assert before > 0
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    _call(base, "/api/ingest", "POST")
    _wait(state)
    code, st = _call(base, "/api/ingest/status")
    assert code == 503 and st["error"]["code"] == "pdf_support_missing"
    assert _call(base, "/api/health")[1]["chunks"] == before


def test_ingest_report_carries_per_file_warnings(server):
    base, state = server
    _upload_pdf(base, [("n.md", b"# Hello\n\nworld text here\n")])
    (state.cfg.sources_dir / "Docs" / "scan.pdf").write_bytes(text_pdf([None]))  # dropped in by hand, not uploaded
    _call(base, "/api/ingest", "POST")
    _wait(state)
    code, st = _call(base, "/api/ingest/status")
    assert code == 200 and st["error"] is None
    [w] = st["report"]["warnings"]
    assert (w["rel_path"], w["status"], w["code"]) == ("scan.pdf", 422, "pdf_image_only")


def test_a_bad_config_is_a_500_not_the_users_fault(server, tmp_cfg):
    base, _ = server
    yaml_path, _ = tmp_cfg
    yaml_path.write_text("sources: nope\n", encoding="utf-8")
    code, r = _call(base, "/api/projects")
    assert code == 500 and r["error"].startswith("memdex.yaml could not be used")


def test_non_numeric_query_numbers_are_400(server):
    base, _ = server
    assert _call(base, "/api/log?n=abc")[0] == 400
    code, r = _call(base, "/api/search?q=x&k=lots")
    assert code == 400 and "k must be a whole number" in r["error"]


def test_a_bare_valueerror_inside_memdex_is_500_not_400(server, monkeypatch):
    base, _ = server

    def bug(self, *a, **k):
        raise ValueError("an internal bug")

    monkeypatch.setattr(server_module.AppState, "do_search", bug)
    code, r = _call(base, "/api/search?q=x")
    assert code == 500 and "internal error (ValueError: an internal bug)" in r["error"]


def test_malformed_json_body_is_400_and_oversize_body_is_413(server, monkeypatch):
    base, _ = server
    assert _call(base, "/api/projects", "POST", b"{not json")[0] == 400
    assert _call(base, "/api/projects", "POST", b"[1, 2]")[0] == 400
    monkeypatch.setattr(server_module, "MAX_BODY", 10)
    code, r = _call(base, "/api/projects", "POST", {"name": "Plenty of bytes in this body"})
    assert code == 413 and "accepts up to" in r["error"]


def test_index_page_accepts_pdf_and_shows_the_job_error_message(server):
    base, _ = server
    page = urlopen(base + "/", timeout=10).read().decode()
    assert ".pdf" in page and "Milestone 7" not in page
    assert "s.error.message" in page and "data.error.message" in page


def test_upload_unexpected_pdf_reader_fault_is_that_files_500_and_the_rest_still_save(server, monkeypatch):
    base, state = server

    def boom(data, name):
        raise RuntimeError("mupdf blew up")

    monkeypatch.setattr("memdex.projects.extract_pdf", boom)
    code, r = _upload_pdf(base, [("a.md", b"# A\n\nsome text here\n"), ("b.pdf", b"%PDF-1.4 x")], reindex="true")
    _wait(state)
    assert code == 200 and [s["name"] for s in r["saved"]] == ["a.md"]
    [e] = r["errors"]
    assert (e["name"], e["status"], e["code"]) == ("b.pdf", 500, "pdf_internal")
    assert e["error"] == (
        "MemDex could not read b.pdf because of an internal error (RuntimeError: mupdf blew up). "
        "This is a MemDex fault, not a problem with your file."
    )
    assert r["reindex_started"] is True
    assert not (state.cfg.sources_dir / "Docs" / "b.pdf").exists()


def test_upload_with_pymupdf_missing_writes_nothing_even_for_a_mixed_upload(server, monkeypatch):
    base, state = server
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    code, r = _upload_pdf(base, [("a.md", b"# A\n\nsome text here\n"), ("b.pdf", b"%PDF-1.4 x")])
    assert code == 503 and r["error"] == extract.PDF_SUPPORT_MESSAGE
    assert not (state.cfg.sources_dir / "Docs" / "a.md").exists()


# ---- 4.9 D4: nothing saved with a server fault among the errors is 5xx (ASOH, G-001; 10.9) ----


def test_upload_nothing_saved_with_a_server_fault_among_the_errors_is_500(server, monkeypatch):
    base, state = server

    def boom(data, name):
        raise RuntimeError("mupdf blew up")

    monkeypatch.setattr("memdex.projects.extract_pdf", boom)
    code, r = _upload_pdf(base, [("b.pdf", b"%PDF-1.4 x"), ("notes.rtf", b"x")])
    assert code == 500
    assert r["saved"] == []
    assert sorted(e["status"] for e in r["errors"]) == [415, 500]
    assert not (state.cfg.sources_dir / "Docs" / "b.pdf").exists()


def test_upload_status_rule():
    from memdex.ui.server import _upload_status  # inside the test so a missing name fails only this test

    def E(*s):
        return [{"status": x} for x in s]

    assert _upload_status([{"name": "a"}], E(500)) == 200
    assert _upload_status([], E(422, 422)) == 422
    assert _upload_status([], E(415, 422)) == 400
    assert _upload_status([], E(415, 500)) == 500
    assert _upload_status([], E(503, 415)) == 503
    assert _upload_status([], E(503, 500, 415)) == 500


def test_health_prints_the_mcp_registration(server):
    """The Health tab used to say 'Milestone 6 adds an MCP server'; it now carries the real commands (P1-10)."""
    base, state = server
    code, h = _call(base, "/api/health")
    setup = h["setup"]
    assert code == 200
    assert "mcp --config" in setup["mcp"] and "claude mcp add" in setup["mcp"] and "Milestone 6" not in setup["mcp"]
    desktop = json.loads(setup["mcp_desktop_json"])["mcpServers"]["memdex"]
    # native Windows paths: json.dumps escapes the backslashes, which claude_desktop_config.json needs
    assert desktop["args"] == ["mcp", "--config", str(state.cfg.path)]
    assert desktop["command"] == str(state.memdex_exe())
    assert "claude_desktop_config.json" in setup["mcp_where"]


# ---- Excel workbooks (M7 Excel, P1-11) -----------------------------------------------------------------------------

from xlsx_fixtures import ENCRYPTED_STUB, NOT_A_ZIP, workbook  # noqa: E402

_SHEET = [["Item", "Amount"], ["Rent", 1200]]


def test_upload_good_xlsx_is_200_and_saved(server):
    base, state = server
    code, r = _upload_pdf(base, [("budget.xlsx", workbook([("Budget", _SHEET)]))])
    assert code == 200 and [s["name"] for s in r["saved"]] == ["budget.xlsx"] and r["saved"][0]["warnings"] == []
    assert (state.cfg.sources_dir / "Docs" / "budget.xlsx").exists()


def test_upload_encrypted_corrupt_and_oversize_xlsx_are_refused_and_not_written(server, monkeypatch):
    base, state = server
    code, r = _upload_pdf(base, [("locked.xlsx", ENCRYPTED_STUB), ("junk.xlsx", NOT_A_ZIP)])
    assert code == 422 and r["saved"] == []
    assert sorted((e["name"], e["code"], e["status"]) for e in r["errors"]) == [("junk.xlsx", "xlsx_corrupt", 422), ("locked.xlsx", "xlsx_encrypted", 422)]
    monkeypatch.setattr("memdex.extract_xlsx.MAX_XLSX_BYTES", 100)
    code, r = _upload_pdf(base, [("big.xlsx", workbook([("Budget", _SHEET)]))])
    assert code == 413 and r["errors"][0]["code"] == "xlsx_too_large"
    assert not list((state.cfg.sources_dir / "Docs").glob("*.xlsx"))


@pytest.mark.parametrize("name,what", [("old.xls", ".xls"), ("book.xlsm", "macro-enabled .xlsm"), ("book.xlsb", "binary .xlsb")])
def test_upload_old_excel_formats_are_415_with_the_save_as_text(server, name, what):
    base, _ = server
    code, r = _upload_pdf(base, [(name, b"x")])
    assert code == 415 and r["errors"][0]["error"] == (
        f"{name}: MemDex reads Excel workbooks saved as .xlsx, not {what}. Open it in Excel, use Save As > Excel Workbook (.xlsx), and add that.")


def test_upload_xlsx_with_a_hidden_sheet_is_200_with_a_warning_on_the_saved_file(server):
    base, _ = server
    data = workbook([("Vis", _SHEET), ("Lookup", [["secret"]])], hidden=("Lookup",))
    code, r = _upload_pdf(base, [("b.xlsx", data)])
    assert code == 200
    [w] = r["saved"][0]["warnings"]
    assert (w["code"], w["status"]) == ("xlsx_hidden_sheets", 200)


def test_upload_with_openpyxl_missing_writes_nothing_even_for_a_mixed_upload(server, monkeypatch):
    base, state = server
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    code, r = _upload_pdf(base, [("a.md", b"# A\n\nsome text here\n"), ("b.xlsx", workbook([("S", _SHEET)]))])
    assert code == 503 and "openpyxl package is missing" in r["error"]
    assert not (state.cfg.sources_dir / "Docs" / "a.md").exists()


def test_an_xlsx_extractor_fault_is_that_files_500_and_the_rest_still_save(server, monkeypatch):
    base, state = server

    def boom(data, name):
        raise RuntimeError("openpyxl blew up")

    monkeypatch.setattr("memdex.extract_xlsx.extract_xlsx", boom)
    code, r = _upload_pdf(base, [("a.md", b"# A\n\nsome text here\n"), ("b.xlsx", b"x")])
    assert [s["name"] for s in r["saved"]] == ["a.md"]
    [e] = r["errors"]
    assert (e["name"], e["status"], e["code"]) == ("b.xlsx", 500, "xlsx_internal")
    assert "internal error (RuntimeError: openpyxl blew up)" in e["error"]
    assert not (state.cfg.sources_dir / "Docs" / "b.xlsx").exists()


def test_the_index_page_accepts_xlsx(server):
    base, _ = server
    page = urlopen(base + "/", timeout=10).read().decode("utf-8")
    assert ".xlsx,.docx,.MD,.TXT,.PDF,.XLSX,.DOCX" in page and "sheet " in page and "Word support is planned" not in page


def test_an_uploaded_workbook_is_searchable_with_its_sheet_citation(server):
    base, state = server
    code, r = _upload_pdf(base, [("budget.xlsx", workbook([("Budget", _SHEET)]))], reindex="true")
    assert code == 200 and r["reindex_started"] is True
    _wait(state)
    code, found = _call(base, "/api/search?q=Item+Rent+Amount&k=3")
    assert code == 200 and found["hits"][0]["sheet"] == 1 and found["hits"][0]["heading_path"] == "budget.xlsx > sheet 1 of 1: Budget"


# ---- Word uploads (M7 Word, P1-12) ---------------------------------------------------------------------------------

from docx_fixtures import CFB_ENCRYPTED, NOT_A_ZIP as DOCX_NOT_A_ZIP, heading_styles, make_docx, p as docx_p, styles_xml  # noqa: E402


def _word(body="Plan"):
    return make_docx(docx_p(body, "Heading1") + docx_p("ferry at nine"), styles_xml=styles_xml(heading_styles()))


def test_upload_good_docx_is_200_and_saved(server):
    base, state = server
    code, r = _upload_pdf(base, [("plan.docx", _word())])
    assert code == 200 and [s["name"] for s in r["saved"]] == ["plan.docx"] and r["saved"][0]["warnings"] == []
    assert (state.cfg.sources_dir / "Docs" / "plan.docx").exists()


def test_upload_encrypted_corrupt_and_oversize_docx_are_refused_and_not_written(server, monkeypatch):
    base, state = server
    code, r = _upload_pdf(base, [("locked.docx", CFB_ENCRYPTED), ("junk.docx", DOCX_NOT_A_ZIP)])
    assert code == 422 and r["saved"] == []
    assert sorted((e["name"], e["code"], e["status"]) for e in r["errors"]) == [("junk.docx", "docx_corrupt", 422), ("locked.docx", "docx_encrypted", 422)]
    monkeypatch.setattr("memdex.extract_docx.MAX_DOCX_BYTES", 100)
    code, r = _upload_pdf(base, [("big.docx", _word())])
    assert code == 413 and r["errors"][0]["code"] == "docx_too_large"
    assert not list((state.cfg.sources_dir / "Docs").glob("*.docx"))


@pytest.mark.parametrize("name, what", [("old.doc", "Word 97-2003 .doc"), ("macros.docm", "macro-enabled .docm")])
def test_upload_doc_and_docm_are_415_with_their_texts(server, name, what):
    base, _ = server
    code, r = _upload_pdf(base, [(name, b"x")])
    assert code == 415 and r["errors"][0]["error"] == (
        f"{name}: MemDex reads Word documents saved as .docx, not {what}. "
        "Open it in Word, use Save As > Word Document (.docx), and add that."
    )


def test_upload_docx_with_tracked_changes_is_200_with_a_warning_on_the_saved_file(server):
    base, _ = server
    data = make_docx(docx_p('<w:ins w:id="1"><w:r><w:t>added</w:t></w:r></w:ins>'))
    code, r = _upload_pdf(base, [("edited.docx", data)])
    assert code == 200 and r["saved"][0]["warnings"][0]["code"] == "docx_tracked_changes"


def test_a_docx_extractor_fault_is_that_files_500(server, monkeypatch):
    base, state = server

    def boom(data, name):
        raise RuntimeError("docx blew up")

    monkeypatch.setattr("memdex.extract_docx.extract_docx", boom)
    code, r = _upload_pdf(base, [("a.md", b"# A\n\nsome text here\n"), ("b.docx", b"x")])
    assert code == 200 and [s["name"] for s in r["saved"]] == ["a.md"]
    [e] = r["errors"]
    assert (e["name"], e["status"], e["code"]) == ("b.docx", 500, "docx_internal")
    assert not (state.cfg.sources_dir / "Docs" / "b.docx").exists()


def test_an_uploaded_docx_is_searchable_with_its_word_citation(server):
    base, state = server
    code, r = _upload_pdf(base, [("plan.docx", _word())], reindex="true")
    assert code == 200 and r["reindex_started"] is True
    _wait(state)
    code, found = _call(base, "/api/search?q=ferry+at+nine&k=3")
    hit = found["hits"][0]
    assert code == 200 and hit["heading_path"] == "plan.docx > Plan" and hit["page"] == 0 and hit["sheet"] == 0
    assert hit["start_line"] <= hit["end_line"]
