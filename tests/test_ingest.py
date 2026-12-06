"""Ingest with PDFs: per-file warnings, an untouched Markdown path, and no half-built index.

The fake embedder and tmp_path only: nothing here touches the real index or the network.
"""

from __future__ import annotations

import sys

import pytest

from memdex import extract, store
from memdex.config import load_config
from memdex.extract import PdfSupportMissing
from memdex.ingest import run_ingest
from pdf_fixtures import good, locked_pdf, text_pdf

NOTES = "# Notes\n\nIntro line.\n\n## Ferry\n\nThe ferry leaves at nine.\n\n## Tides\n\nBig flood tide at noon.\n"


def _setup(tmp_path, types="[md, pdf]", with_pdfs=True):
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "notes.md").write_text(NOTES, encoding="utf-8")
    if with_pdfs:
        (docs / "good.pdf").write_bytes(text_pdf([good("alpha"), good("bravo")]))
        (docs / "scan.pdf").write_bytes(text_pdf([None, None]))
        (docs / "locked.pdf").write_bytes(locked_pdf("pw"))
    cfg_path = tmp_path / "memdex.yaml"
    cfg_path.write_text(
        f"index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n  - path: docs\n    name: d\n    types: {types}\n",
        encoding="utf-8",
    )
    return load_config(cfg_path)


def _rows(client, suffix=""):
    got = store.get_collection(client).get(include=["documents", "metadatas"])
    rows = {i: (d, dict(m)) for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])}
    return {i: v for i, v in rows.items() if i.split(":", 1)[1].split("#")[0].endswith(suffix)}


def test_good_and_scan_and_locked_and_notes_index_two_and_warn_twice(tmp_path, fake_embedder):
    cfg = _setup(tmp_path)
    client = store.open_client(cfg.index_dir)
    report = run_ingest(cfg, fake_embedder, client)

    assert report.files == 2  # notes.md and good.pdf
    by_name = {w["rel_path"]: w for w in report.warnings}
    assert set(by_name) == {"scan.pdf", "locked.pdf"}
    assert (by_name["scan.pdf"]["code"], by_name["scan.pdf"]["status"]) == ("pdf_image_only", 422)
    assert (by_name["locked.pdf"]["code"], by_name["locked.pdf"]["status"]) == ("pdf_encrypted", 422)
    assert by_name["scan.pdf"]["path"].endswith("scan.pdf") and "no text layer" in by_name["scan.pdf"]["message"]
    assert report.as_dict()["warnings"] == report.warnings  # reaches the status poll and last_ingest.json

    pdf_rows = _rows(client, ".pdf")
    assert pdf_rows and all(set(m) >= {"page"} for _, m in pdf_rows.values())
    assert {m["rel_path"] for _, m in pdf_rows.values()} == {"good.pdf"}
    assert sorted({m["page"] for _, m in pdf_rows.values()}) == [1, 2]
    assert all(m["heading_path"] == f"good.pdf > page {m['page']} of 2" for _, m in pdf_rows.values())


def test_partly_scanned_pdf_is_indexed_and_warned_with_status_200(tmp_path, fake_embedder):
    cfg = _setup(tmp_path, with_pdfs=False)
    (tmp_path / "docs" / "mixed.pdf").write_bytes(text_pdf([good("a"), None, good("c")]))
    report = run_ingest(cfg, fake_embedder, store.open_client(cfg.index_dir))
    assert report.files == 2
    [w] = report.warnings
    assert (w["rel_path"], w["code"], w["status"]) == ("mixed.pdf", "pdf_partly_scanned", 200)


def test_markdown_chunks_are_identical_with_and_without_pdf_enabled(tmp_path, fake_embedder):
    """D11: only PDF chunks may differ. Same ids, same documents, same metadata, and no `page` key on .md."""
    cfg_md = _setup(tmp_path, types="[md]")
    c1 = store.open_client(cfg_md.index_dir)
    run_ingest(cfg_md, fake_embedder, c1)
    before = _rows(c1, ".md")
    assert before and not any("page" in m for _, m in before.values())

    cfg_both = _setup(tmp_path, types="[md, pdf]")
    c2 = store.open_client(cfg_both.index_dir)
    run_ingest(cfg_both, fake_embedder, c2)
    after = _rows(c2, ".md")
    assert after == before


def test_an_unexpected_extractor_error_becomes_a_500_warning_and_the_run_completes(tmp_path, fake_embedder, monkeypatch):
    cfg = _setup(tmp_path, with_pdfs=False)
    (tmp_path / "docs" / "boom.pdf").write_bytes(text_pdf([good("a")]))

    def explode(data, name):
        raise RuntimeError("mupdf blew up")

    monkeypatch.setattr(extract, "extract_pdf", explode)
    report = run_ingest(cfg, fake_embedder, store.open_client(cfg.index_dir))
    assert report.files == 1  # notes.md still indexed
    [w] = report.warnings
    assert (w["rel_path"], w["code"], w["status"]) == ("boom.pdf", "pdf_internal", 500)
    assert w["message"] == (
        "MemDex could not read boom.pdf because of an internal error (RuntimeError: mupdf blew up). "
        "This is a MemDex fault, not a problem with your file."
    )


def test_missing_pymupdf_fails_before_the_old_index_is_wiped(tmp_path, fake_embedder, monkeypatch):
    md_only = _setup(tmp_path, types="[md]", with_pdfs=False)
    client = store.open_client(md_only.index_dir)
    run_ingest(md_only, fake_embedder, client)
    count = store.get_collection(client).count()
    assert count > 0

    with_pdf = _setup(tmp_path, types="[md, pdf]", with_pdfs=False)
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    with pytest.raises(PdfSupportMissing):
        run_ingest(with_pdf, fake_embedder, client)
    assert store.get_collection(client).count() == count  # the previous index is intact


# ---- Excel workbooks (M7 Excel, P1-11) -----------------------------------------------------------------------------

from xlsx_fixtures import ENCRYPTED_STUB, NOT_A_ZIP, workbook  # noqa: E402

SHEET = [["Item", "Amount"], ["Rent", 1200], ["Utilities", 85]]


def _xlsx_setup(tmp_path, types="[md, pdf, xlsx]"):
    cfg = _setup(tmp_path, types=types, with_pdfs=False)
    (tmp_path / "docs" / "good.pdf").write_bytes(text_pdf([good("alpha"), good("bravo")]))
    (tmp_path / "docs" / "budget.xlsx").write_bytes(workbook([("Budget", SHEET), ("Notes", [["Remember the deposit"]])]))
    return cfg


def test_xlsx_chunks_carry_sheet_rows_and_extractor(tmp_path, fake_embedder):
    cfg = _xlsx_setup(tmp_path)
    client = store.open_client(cfg.index_dir)
    run_ingest(cfg, fake_embedder, client)
    rows = _rows(client, "budget.xlsx")
    assert len(rows) == 2
    metas = sorted((m for _, m in rows.values()), key=lambda m: m["chunk"])
    assert [m["sheet"] for m in metas] == [1, 2]
    assert (metas[0]["row_start"], metas[0]["row_end"]) == (1, 3)
    assert metas[0]["heading_path"] == "budget.xlsx > sheet 1 of 2: Budget"
    assert metas[0]["extractor"] == extract.extractor_version("xlsx") and metas[0]["extractor"].startswith("openpyxl ")
    assert "page" not in metas[0]


def test_md_and_pdf_chunks_are_identical_with_and_without_xlsx_in_types(tmp_path, fake_embedder):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    plain = _setup(tmp_path / "a", types="[md, pdf]", with_pdfs=False)
    (tmp_path / "a" / "docs" / "good.pdf").write_bytes(text_pdf([good("alpha"), good("bravo")]))
    with_x = _setup(tmp_path / "b", types="[md, pdf, xlsx]", with_pdfs=False)
    (tmp_path / "b" / "docs" / "good.pdf").write_bytes(text_pdf([good("alpha"), good("bravo")]))
    (tmp_path / "b" / "docs" / "budget.xlsx").write_bytes(workbook([("Budget", SHEET)]))
    ca, cb = store.open_client(plain.index_dir), store.open_client(with_x.index_dir)
    run_ingest(plain, fake_embedder, ca)
    run_ingest(with_x, fake_embedder, cb)

    def strip(rows):
        # the source folder differs between the two trees, so compare everything except the absolute paths
        return {i: (d, {k: v for k, v in m.items() if k not in ("path", "source")}) for i, (d, m) in rows.items()}

    ra = {i: v for i, v in strip(_rows(ca)).items()}
    rb = {i: v for i, v in strip(_rows(cb)).items() if "budget.xlsx" not in i}
    assert ra == rb and len(ra) > 0


def test_cells_never_set_superseded_or_doc_date(tmp_path, fake_embedder):
    cfg = _setup(tmp_path, types="[md, xlsx]", with_pdfs=False)
    (tmp_path / "docs" / "status.xlsx").write_bytes(
        workbook([("S", [["Status", "Date"], ["SUPERSEDED", "2026-11-29"], ["open", "2026-12-01"]])]))
    client = store.open_client(cfg.index_dir)
    run_ingest(cfg, fake_embedder, client)
    for _, m in _rows(client, "status.xlsx").values():
        assert m["superseded"] is False and m["doc_date"] == ""


def test_encrypted_and_corrupt_workbooks_warn_with_their_codes_and_the_run_completes(tmp_path, fake_embedder):
    cfg = _xlsx_setup(tmp_path)
    (tmp_path / "docs" / "locked.xlsx").write_bytes(ENCRYPTED_STUB)
    (tmp_path / "docs" / "junk.xlsx").write_bytes(NOT_A_ZIP)
    report = run_ingest(cfg, fake_embedder, store.open_client(cfg.index_dir))
    by_name = {w["rel_path"]: w for w in report.warnings}
    assert (by_name["locked.xlsx"]["code"], by_name["locked.xlsx"]["status"]) == ("xlsx_encrypted", 422)
    assert (by_name["junk.xlsx"]["code"], by_name["junk.xlsx"]["status"]) == ("xlsx_corrupt", 422)
    assert report.files == 3  # notes.md, good.pdf, budget.xlsx


def test_an_unexpected_xlsx_extractor_error_becomes_a_500_warning(tmp_path, fake_embedder, monkeypatch):
    from memdex import extract_xlsx

    cfg = _xlsx_setup(tmp_path)

    def explode(data, name):
        raise RuntimeError("openpyxl blew up")

    monkeypatch.setattr(extract_xlsx, "extract_xlsx", explode)
    report = run_ingest(cfg, fake_embedder, store.open_client(cfg.index_dir))
    [w] = report.warnings
    assert (w["rel_path"], w["code"], w["status"]) == ("budget.xlsx", "xlsx_internal", 500)
    assert "internal error (RuntimeError: openpyxl blew up)" in w["message"]
    assert report.files == 2


def test_missing_openpyxl_fails_before_the_old_index_is_wiped(tmp_path, fake_embedder, monkeypatch):
    from memdex.extract_xlsx import XlsxSupportMissing

    md_only = _setup(tmp_path, types="[md]", with_pdfs=False)
    client = store.open_client(md_only.index_dir)
    run_ingest(md_only, fake_embedder, client)
    count = store.get_collection(client).count()
    assert count > 0
    with_x = _setup(tmp_path, types="[md, xlsx]", with_pdfs=False)
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    with pytest.raises(XlsxSupportMissing):
        run_ingest(with_x, fake_embedder, client)
    assert store.get_collection(client).count() == count


def test_a_second_run_leaves_the_workbook_unchanged_and_embeds_nothing(tmp_path, fake_embedder):
    cfg = _xlsx_setup(tmp_path)
    client = store.open_client(cfg.index_dir)
    run_ingest(cfg, fake_embedder, client)
    again = run_ingest(cfg, fake_embedder, client)
    assert again.mode == "incremental" and again.files_unchanged == 3 and again.chunks_embedded == 0


# ---- Word documents (M7 Word, P1-12) -------------------------------------------------------------------------------

from docx_fixtures import CFB_MAGIC, NOT_A_ZIP as DOCX_NOT_A_ZIP, heading_styles, make_docx, p as para, styles_xml  # noqa: E402


def _docx(*items, **kw):
    body = "".join(para(t, s) for t, s in items)
    return make_docx(body, styles_xml=styles_xml(heading_styles()), **kw)


def _docx_setup(tmp_path, types="[md, docx]"):
    cfg = _setup(tmp_path, types=types, with_pdfs=False)
    (tmp_path / "docs" / "good.docx").write_bytes(_docx(("Plan", "Heading1"), ("The ferry leaves at nine.", None), ("Tides", "Heading2"), ("Flood at noon.", None)))
    (tmp_path / "docs" / "broken.docx").write_bytes(DOCX_NOT_A_ZIP)
    return cfg


def test_docx_indexes_with_markdown_metadata_only_and_a_broken_one_warns(tmp_path, fake_embedder):
    cfg = _docx_setup(tmp_path)
    client = store.open_client(cfg.index_dir)
    report = run_ingest(cfg, fake_embedder, client)
    assert report.files == 2  # notes.md and good.docx
    [w] = report.warnings
    assert (w["rel_path"], w["code"], w["status"]) == ("broken.docx", "docx_corrupt", 422)
    rows = _rows(client, "good.docx")
    assert len(rows) == 2
    for _, m in rows.values():
        assert "page" not in m and "sheet" not in m and "extractor" not in m
        assert m["heading_path"].startswith("good.docx > Plan")
    assert sorted(m["heading_path"] for _, m in rows.values()) == ["good.docx > Plan", "good.docx > Plan > Tides"]


def test_markdown_chunks_are_identical_with_and_without_docx_in_types(tmp_path, fake_embedder):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    plain = _setup(tmp_path / "a", types="[md, pdf, xlsx]", with_pdfs=False)
    with_d = _setup(tmp_path / "b", types="[md, pdf, xlsx, docx]", with_pdfs=False)
    ca, cb = store.open_client(plain.index_dir), store.open_client(with_d.index_dir)
    run_ingest(plain, fake_embedder, ca)
    run_ingest(with_d, fake_embedder, cb)

    def strip(rows):
        return {i: (d, {k: v for k, v in m.items() if k not in ("path", "source")}) for i, (d, m) in rows.items()}

    assert strip(_rows(ca)) == strip(_rows(cb)) and len(_rows(ca)) > 0


def test_an_unexpected_docx_extractor_error_becomes_a_500_warning(tmp_path, fake_embedder, monkeypatch):
    from memdex import extract_docx

    cfg = _docx_setup(tmp_path)

    def explode(data, name):
        raise RuntimeError("docx blew up")

    monkeypatch.setattr(extract_docx, "extract_docx", explode)
    report = run_ingest(cfg, fake_embedder, store.open_client(cfg.index_dir))
    by_name = {w["rel_path"]: w for w in report.warnings}
    assert set(by_name) == {"good.docx", "broken.docx"}
    assert (by_name["good.docx"]["code"], by_name["good.docx"]["status"]) == ("docx_internal", 500)
    assert "internal error (RuntimeError: docx blew up)" in by_name["good.docx"]["message"]
    assert report.files == 1


def test_a_second_docx_run_is_incremental_and_editing_re_embeds_only_that_file(tmp_path, fake_embedder):
    cfg = _docx_setup(tmp_path)
    client = store.open_client(cfg.index_dir)
    run_ingest(cfg, fake_embedder, client)
    again = run_ingest(cfg, fake_embedder, client)
    assert again.mode == "incremental" and again.files_unchanged == 2 and again.chunks_embedded == 0
    (tmp_path / "docs" / "good.docx").write_bytes(_docx(("Plan", "Heading1"), ("The ferry leaves at ten.", None)))
    edited = run_ingest(cfg, fake_embedder, client)
    assert edited.mode == "incremental" and edited.files_unchanged == 1 and edited.chunks_embedded == 1


def test_a_word_lock_file_is_skipped_without_a_warning(tmp_path, fake_embedder):
    cfg = _docx_setup(tmp_path)
    (tmp_path / "docs" / "~$good.docx").write_bytes(b"\x05Owner" + b" " * 150)
    report = run_ingest(cfg, fake_embedder, store.open_client(cfg.index_dir))
    assert [w["rel_path"] for w in report.warnings] == ["broken.docx"]
    assert any(path.endswith("~$good.docx") and "Word lock file" in why for path, why in report.skipped)


def test_a_docx_with_a_legacy_container_warns_docx_legacy(tmp_path, fake_embedder):
    cfg = _docx_setup(tmp_path)
    (tmp_path / "docs" / "old.docx").write_bytes(CFB_MAGIC + bytes(504) + "WordDocument".encode("utf-16-le"))
    report = run_ingest(cfg, fake_embedder, store.open_client(cfg.index_dir))
    assert {w["rel_path"]: w["code"] for w in report.warnings} == {"broken.docx": "docx_corrupt", "old.docx": "docx_legacy"}
