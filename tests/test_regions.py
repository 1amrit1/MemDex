"""`outline` and `show`: fetching a NAMED region instead of the k nearest chunks.

The case these exist for: retrieval put all five hits inside the right file and the assistant still had to
read the file, because top-k cannot enumerate a document. So the tests that matter here are the ones about
addressing a region by name and reading it from DISK - not about scores.
"""

from __future__ import annotations

import hashlib

import pytest

from memdex import store
from memdex.regions import (
    RegionError,
    as_outline_text,
    list_files,
    outline,
    resolve_file,
    show,
)

# A real file on disk, because `show` reads the source rather than the stored chunk text.
SOURCE = """# Guide

Intro line.

## Alpha

Alpha one.

Alpha two after a blank line.

## Beta

Beta body.
"""


def _seed(tmp_path, emb):
    """Two files. `guide.md` exists on disk; its stored chunks deliberately differ from the source, the
    way the real chunker's output does (it drops blank lines and the heading lines themselves)."""
    src = tmp_path / "guide.md"
    src.write_text(SOURCE, encoding="utf-8")
    digest = hashlib.sha256(SOURCE.encode("utf-8")).hexdigest()

    client = store.open_client(tmp_path / ".index")
    coll = store.reset_collection(client)
    rows = [
        # id, text, meta
        ("g0", "guide.md > Guide\nIntro line.",
         dict(rel_path="guide.md", path=str(src), heading_path="guide.md > Guide",
              start_line=3, end_line=3, chunk=0, content_hash=digest)),
        ("g1", "guide.md > Guide > Alpha\nAlpha one.",
         dict(rel_path="guide.md", path=str(src), heading_path="guide.md > Guide > Alpha",
              start_line=7, end_line=7, chunk=1, content_hash=digest)),
        ("g2", "guide.md > Guide > Alpha\nAlpha two after a blank line.",
         dict(rel_path="guide.md", path=str(src), heading_path="guide.md > Guide > Alpha",
              start_line=9, end_line=9, chunk=2, content_hash=digest)),
        ("g3", "guide.md > Guide > Beta\nBeta body.",
         dict(rel_path="guide.md", path=str(src), heading_path="guide.md > Guide > Beta",
              start_line=13, end_line=13, chunk=3, content_hash=digest)),
        ("o0", "other.md > Other\nsomething else",
         dict(rel_path="notes/other.md", path=str(tmp_path / "other.md"),
              heading_path="notes/other.md > Other", start_line=1, end_line=1, chunk=0, content_hash="deadbeef")),
    ]
    coll.add(
        ids=[r[0] for r in rows],
        documents=[r[1] for r in rows],
        metadatas=[{**r[2], "collection": "docs", "project": "P", "superseded": False} for r in rows],
        embeddings=emb.embed([r[1] for r in rows]),
    )
    return coll, src


def test_outline_merges_consecutive_chunks_of_one_section(tmp_path, fake_embedder):
    coll, _ = _seed(tmp_path, fake_embedder)
    secs = outline(coll, "guide.md")
    assert [s.title for s in secs] == ["Guide", "Alpha", "Beta"]
    alpha = secs[1]
    assert alpha.chunks == 2  # g1 + g2 merged
    assert (alpha.start_line, alpha.end_line) == (7, 9)  # span covers both
    assert alpha.chars == len("guide.md > Guide > Alpha\nAlpha one.") + len("guide.md > Guide > Alpha\nAlpha two after a blank line.")


def test_outline_text_names_the_next_command(tmp_path, fake_embedder):
    coll, _ = _seed(tmp_path, fake_embedder)
    text = as_outline_text("guide.md", outline(coll, "guide.md"))
    assert "3 sections, 4 chunks" in text
    assert "memdex show guide.md --heading" in text  # discoverability is the point of outline


def test_resolve_file_is_exact_unique_or_an_error(tmp_path, fake_embedder):
    coll, _ = _seed(tmp_path, fake_embedder)
    assert resolve_file(coll, "guide.md") == "guide.md"
    assert resolve_file(coll, "other") == "notes/other.md"  # unique substring
    assert sorted(list_files(coll)) == ["guide.md", "notes/other.md"]
    with pytest.raises(RegionError, match="no indexed file"):
        resolve_file(coll, "nope.md")
    with pytest.raises(RegionError, match="name a file"):
        resolve_file(coll, "   ")
    with pytest.raises(RegionError) as exc:  # ".md" matches both -> must list, never guess
        resolve_file(coll, ".md")
    assert "guide.md" in str(exc.value) and "notes/other.md" in str(exc.value)


def test_show_reads_the_file_not_the_stored_chunk(tmp_path, fake_embedder):
    """The whole reason `show` exists: stored text is not verbatim source."""
    coll, _ = _seed(tmp_path, fake_embedder)
    region = show(coll, "guide.md", heading="Alpha")
    assert region.start_line == 7 and region.end_line == 9
    # The blank line between the two Alpha paragraphs is in the FILE but in no stored chunk.
    assert region.text == "Alpha one.\n\nAlpha two after a blank line."
    assert "guide.md > Guide > Alpha" not in region.text  # the chunker's title prefix is not in the source
    assert region.stale is False


def test_show_by_lines_chunk_and_whole_file(tmp_path, fake_embedder):
    coll, _ = _seed(tmp_path, fake_embedder)
    assert show(coll, "guide.md", lines=(5, 7)).text == "## Alpha\n\nAlpha one."
    assert show(coll, "guide.md", chunk=3).text == "Beta body."
    whole = show(coll, "guide.md")
    assert whole.text.startswith("# Guide") and whole.text.rstrip().endswith("Beta body.")
    assert whole.end_line == len(SOURCE.splitlines())


def test_show_truncates_to_the_budget_and_flags_it(tmp_path, fake_embedder):
    coll, _ = _seed(tmp_path, fake_embedder)
    region = show(coll, "guide.md", max_chars=12)
    assert region.truncated is True and region.chars == 12
    assert show(coll, "guide.md", max_chars=0).truncated is False  # 0 = no limit


def test_show_flags_a_file_that_moved_on_since_ingest(tmp_path, fake_embedder):
    coll, src = _seed(tmp_path, fake_embedder)
    assert show(coll, "guide.md", heading="Beta").stale is False
    src.write_text(SOURCE + "\n## Gamma\n\nAdded later.\n", encoding="utf-8")
    assert show(coll, "guide.md", heading="Beta").stale is True  # content_hash no longer matches


def test_show_rejects_what_it_cannot_address(tmp_path, fake_embedder):
    coll, _ = _seed(tmp_path, fake_embedder)
    with pytest.raises(RegionError, match="no section"):
        show(coll, "guide.md", heading="Delta")
    with pytest.raises(RegionError, match="no chunk 99"):
        show(coll, "guide.md", chunk=99)
    with pytest.raises(RegionError, match="not in the index"):
        show(coll, "missing.md")


# ---- PDF pages (Milestone 7): sections are pages, `show` re-reads the PDF through the same extractor -------

from memdex.config import load_config
from memdex.ingest import run_ingest
from pdf_fixtures import good, locked_pdf, text_pdf


def _pdf_index(tmp_path, emb, pages=None):
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    pdf = docs / "guide.pdf"
    pdf.write_bytes(text_pdf(pages or [good("alpha"), good("bravo"), good("charlie")]))
    cfg_path = tmp_path / "memdex.yaml"
    cfg_path.write_text(
        "index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n  - path: docs\n    name: d\n    types: [pdf]\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    client = store.open_client(cfg.index_dir)
    run_ingest(cfg, emb, client)
    return store.get_collection(client), pdf


def test_pdf_outline_lists_one_section_per_page_with_page_numbers(tmp_path, fake_embedder):
    coll, _ = _pdf_index(tmp_path, fake_embedder)
    secs = outline(coll, "guide.pdf")
    assert [s.title for s in secs] == ["page 1 of 3", "page 2 of 3", "page 3 of 3"]
    assert [(s.page_start, s.page_end) for s in secs] == [(1, 1), (2, 2), (3, 3)]
    text = as_outline_text("guide.pdf", secs)
    assert "page    2" in text and "page 2 of 3" in text


def test_pdf_show_by_heading_returns_that_page_only(tmp_path, fake_embedder):
    coll, _ = _pdf_index(tmp_path, fake_embedder)
    region = show(coll, "guide.pdf", heading="page 2 of 3")
    assert "bravo ferries" in region.text and "alpha" not in region.text and "charlie" not in region.text
    assert (region.page_start, region.page_end) == (2, 2) and region.stale is False
    from memdex.regions import as_region_text
    assert "(page 2, lines" in as_region_text(region)
    # "page 1" must not match "page 12": the label carries the total, and 'page 1 of 3' is distinct
    assert show(coll, "guide.pdf", heading="page 1 of").heading_path.endswith("page 1 of 3")


def test_pdf_show_whole_file_and_lines_report_pages(tmp_path, fake_embedder):
    coll, _ = _pdf_index(tmp_path, fake_embedder)
    whole = show(coll, "guide.pdf", max_chars=0)
    assert (whole.page_start, whole.page_end) == (1, 3) and whole.text.startswith("[page 1 of 3]")
    assert whole.end_line == len(whole.text.splitlines())


def test_pdf_show_is_stale_after_the_file_is_replaced(tmp_path, fake_embedder):
    coll, pdf = _pdf_index(tmp_path, fake_embedder)
    pdf.write_bytes(text_pdf([good("alpha"), good("DIFFERENT"), good("charlie")]))
    assert show(coll, "guide.pdf", heading="page 2 of 3").stale is True


def test_pdf_that_is_now_encrypted_raises_region_error_with_the_message(tmp_path, fake_embedder):
    coll, pdf = _pdf_index(tmp_path, fake_embedder)
    pdf.write_bytes(locked_pdf("pw"))
    with pytest.raises(RegionError) as err:
        show(coll, "guide.pdf", heading="page 2 of 3")
    assert "guide.pdf is password-protected" in str(err.value)


def test_markdown_show_hashes_a_bom_file_the_way_ingest_does(tmp_path, fake_embedder):
    """The BOM mismatch (ingest read utf-8-sig, show read utf-8) made every BOM file look stale."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "bom.md").write_bytes(b"\xef\xbb\xbf# Title\n\nbody text\n")
    cfg_path = tmp_path / "memdex.yaml"
    cfg_path.write_text("index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n  - path: docs\n    name: d\n", encoding="utf-8")
    cfg = load_config(cfg_path)
    client = store.open_client(cfg.index_dir)
    run_ingest(cfg, fake_embedder, client)
    region = show(store.get_collection(client), "bom.md", max_chars=0)
    assert region.stale is False and region.text.startswith("# Title")


def test_pdf_show_with_pymupdf_missing_is_a_region_error_not_a_traceback(tmp_path, fake_embedder, monkeypatch):
    import sys
    from memdex.extract import PDF_SUPPORT_MESSAGE
    coll, _ = _pdf_index(tmp_path, fake_embedder)
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    with pytest.raises(RegionError) as err:
        show(coll, "guide.pdf", heading="page 2 of 3")
    assert str(err.value) == PDF_SUPPORT_MESSAGE


def test_pdf_show_with_an_unexpected_reader_fault_is_a_region_error(tmp_path, fake_embedder, monkeypatch):
    from memdex import extract
    coll, _ = _pdf_index(tmp_path, fake_embedder)

    def boom(data, name):
        raise RuntimeError("mupdf blew up")

    monkeypatch.setattr(extract, "extract_pdf", boom)
    with pytest.raises(RegionError) as err:
        show(coll, "guide.pdf", heading="page 2 of 3")
    assert str(err.value) == (
        "MemDex could not read guide.pdf because of an internal error (RuntimeError: mupdf blew up). "
        "This is a MemDex fault, not a problem with your file."
    )


# ---- Excel workbooks (M7 Excel, P1-11) -----------------------------------------------------------------------------

from xlsx_fixtures import ENCRYPTED_STUB, workbook  # noqa: E402


def _xlsx_index(tmp_path, emb):
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    book = docs / "book.xlsx"
    book.write_bytes(workbook([("Budget", [["Item", "Amount"], ["Rent", 1200]]), ("Contacts", [["Name", "Phone"], ["Ana the plumber", "555-0199"]])]))
    cfg_path = tmp_path / "memdex.yaml"
    cfg_path.write_text(
        "index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n  - path: docs\n    name: d\n    types: [xlsx]\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    client = store.open_client(cfg.index_dir)
    run_ingest(cfg, emb, client)
    return store.get_collection(client), book


def test_xlsx_outline_lists_one_section_per_sheet(tmp_path, fake_embedder):
    coll, _ = _xlsx_index(tmp_path, fake_embedder)
    assert [s.title for s in outline(coll, "book.xlsx")] == ["sheet 1 of 2: Budget", "sheet 2 of 2: Contacts"]


def test_xlsx_show_by_heading_returns_that_sheet_only(tmp_path, fake_embedder):
    coll, _ = _xlsx_index(tmp_path, fake_embedder)
    region = show(coll, "book.xlsx", heading="sheet 2 of 2")
    assert "Name: Ana the plumber" in region.text and "Rent" not in region.text and region.stale is False


def test_xlsx_show_is_stale_after_the_file_is_replaced(tmp_path, fake_embedder):
    coll, book = _xlsx_index(tmp_path, fake_embedder)
    book.write_bytes(workbook([("Budget", [["Item", "Amount"], ["Rent", 9999]]), ("Contacts", [["Name", "Phone"], ["Bo", "1"]])]))
    assert show(coll, "book.xlsx", heading="sheet 1 of 2").stale is True


def test_xlsx_now_encrypted_or_openpyxl_missing_is_a_region_error(tmp_path, fake_embedder, monkeypatch):
    import sys

    coll, book = _xlsx_index(tmp_path, fake_embedder)
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    with pytest.raises(RegionError) as err:
        show(coll, "book.xlsx", heading="sheet 2 of 2")
    assert "openpyxl package is missing" in str(err.value) and (err.value.status, err.value.code) == (503, "xlsx_support_missing")
    monkeypatch.undo()
    book.write_bytes(ENCRYPTED_STUB)
    with pytest.raises(RegionError) as err:
        show(coll, "book.xlsx", heading="sheet 2 of 2")
    assert "book.xlsx is password-protected" in str(err.value)


# ---- Word documents (M7 Word, P1-12) -------------------------------------------------------------------------------

from docx_fixtures import CFB_ENCRYPTED, heading_styles, make_docx, p, styles_xml  # noqa: E402


def _docx_bytes(ferrari="Ferrari"):
    body = (p("Drawing Room", "Heading1") + p("an interview") + p("SILENT B-ROLL", "Heading1") + p(f"a {ferrari} in a camel coat")
            + p("Sub part", "Heading2") + p("deeper text"))
    return make_docx(body, styles_xml=styles_xml(heading_styles()))


def _docx_index(tmp_path, emb):
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    doc = docs / "prompts.docx"
    doc.write_bytes(_docx_bytes())
    cfg_path = tmp_path / "memdex.yaml"
    cfg_path.write_text(
        "index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n  - path: docs\n    name: d\n    types: [docx]\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    client = store.open_client(cfg.index_dir)
    run_ingest(cfg, emb, client)
    return store.get_collection(client), doc


def test_docx_outline_lists_the_word_sections_in_order(tmp_path, fake_embedder):
    coll, _ = _docx_index(tmp_path, fake_embedder)
    assert [s.title for s in outline(coll, "prompts.docx")] == ["Drawing Room", "SILENT B-ROLL", "Sub part"]


def test_docx_show_by_heading_returns_that_section_from_disk(tmp_path, fake_embedder):
    coll, _ = _docx_index(tmp_path, fake_embedder)
    region = show(coll, "prompts.docx", heading="SILENT B-ROLL")
    assert "Ferrari" in region.text and "an interview" not in region.text and region.stale is False


def test_docx_show_is_stale_after_the_file_is_replaced(tmp_path, fake_embedder):
    coll, doc = _docx_index(tmp_path, fake_embedder)
    doc.write_bytes(_docx_bytes("Lamborghini"))
    assert show(coll, "prompts.docx", heading="SILENT B-ROLL").stale is True


def test_docx_that_is_now_damaged_raises_region_error_422_with_the_message(tmp_path, fake_embedder):
    coll, doc = _docx_index(tmp_path, fake_embedder)
    doc.write_bytes(b"not a zip at all")
    with pytest.raises(RegionError) as err:
        show(coll, "prompts.docx", heading="SILENT B-ROLL")
    assert err.value.status == 422 and "prompts.docx is damaged or is not a real Word .docx document" in str(err.value)
    doc.write_bytes(CFB_ENCRYPTED)
    with pytest.raises(RegionError) as err:
        show(coll, "prompts.docx", heading="SILENT B-ROLL")
    assert "prompts.docx is password-protected" in str(err.value)
