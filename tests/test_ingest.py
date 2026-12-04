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
