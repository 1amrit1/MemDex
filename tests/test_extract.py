"""PDF extraction: what is indexed, what is refused, and the exact status and message for each refusal.

Every PDF here is built in the test (tests/pdf_fixtures.py). Nothing is skipped when PyMuPDF is missing.
"""

from __future__ import annotations

import sys

import pytest

from memdex import extract
from memdex.extract import (
    ExtractError,
    PdfSupportMissing,
    extract_pdf,
    garbled_ratio,
    page_ranges,
    pdf_available,
    read_document,
)
from pdf_fixtures import ZERO_PAGES, blank_pdf, good, locked_pdf, text_pdf


def _err(data: bytes, name: str = "f.pdf") -> ExtractError:
    with pytest.raises(ExtractError) as err:
        extract_pdf(data, name)
    return err.value


def test_one_text_page():
    doc = extract_pdf(text_pdf([good("alpha")]), "one.pdf")
    assert doc.page_count == 1 and doc.warnings == () and doc.repaired is False
    assert doc.text.splitlines()[0] == "[page 1 of 1]" and "alpha ferries" in doc.text
    assert [(p.number, p.kind, p.start_line) for p in doc.pages] == [(1, "text", 1)]


def test_three_pages_have_contiguous_line_ranges_that_match_the_text():
    doc = extract_pdf(text_pdf([good("alpha"), good("bravo"), good("charlie")]), "three.pdf")
    lines = doc.text.splitlines()
    assert [p.kind for p in doc.pages] == ["text"] * 3
    for page in doc.pages:
        assert lines[page.start_line - 1] == f"[page {page.number} of 3]"
    # one blank line between pages, nothing else: each page starts right after the previous one's blank line
    for a, b in zip(doc.pages, doc.pages[1:]):
        assert b.start_line == a.end_line + 2 and lines[a.end_line] == ""
    assert doc.pages[-1].end_line == len(lines)
    assert "bravo" in "\n".join(lines[doc.pages[1].start_line - 1 : doc.pages[1].end_line])


def test_paragraphs_are_separated_by_a_blank_line_and_never_contain_one():
    doc = extract_pdf(text_pdf([good("alpha") + "\n\n" + good("bravo")]), "p.pdf")
    body = doc.text.splitlines()[1:]
    assert "" in body and body[0] != "" and body[-1] != ""
    assert doc.content_hash == extract.hashlib.sha256(doc.text.encode("utf-8")).hexdigest()


def test_image_only_pdf_is_422_image_only():
    e = _err(text_pdf([None]), "scan.pdf")
    assert (e.code, e.status) == ("pdf_image_only", 422)
    assert e.message == (
        "scan.pdf has no text layer: its 1 page is an image (a scanned or image-only PDF), and MemDex has no OCR. "
        "Run OCR on it, or export a text PDF, and add it again."
    )
    assert "its 3 pages are images" in _err(text_pdf([None, None, None]), "scan.pdf").message


def test_one_of_three_scanned_warns_naming_page_2_and_indexes_the_rest():
    doc = extract_pdf(text_pdf([good("alpha"), None, good("charlie")]), "report.pdf")
    assert [p.kind for p in doc.pages] == ["text", "scanned", "text"]
    assert doc.pages[1].start_line == 0
    [w] = doc.warnings
    assert (w["code"], w["status"]) == ("pdf_partly_scanned", 200)
    assert w["message"] == (
        "report.pdf: page 2 of 3 is an image only (scanned) and was not indexed; the other 2 pages were. "
        "Run OCR on the file to make those pages searchable."
    )
    # the skipped page keeps its number: the next text page is still "page 3 of 3"
    assert "[page 3 of 3]" in doc.text and "[page 2 of 3]" not in doc.text


def test_several_scanned_pages_are_listed_as_ranges():
    doc = extract_pdf(text_pdf([good("a"), good("b"), good("c"), None, good("e"), good("f"), None, None, None, good("j")]), "r.pdf")
    assert "pages 4, 7-9 of 10 are images only (scanned) and were not indexed; the other 6 pages were." in doc.warnings[0]["message"]


def test_two_of_three_scanned_is_422_mostly_scanned():
    e = _err(text_pdf([good("alpha"), None, None]), "report.pdf")
    assert (e.code, e.status) == ("pdf_mostly_scanned", 422)
    assert e.message == (
        "report.pdf: 2 of 3 pages are images only (scanned), so MemDex did not index it. "
        "Run OCR on the file, or export a text PDF, and add it again."
    )


def test_exactly_half_scanned_is_indexed_with_a_warning():
    doc = extract_pdf(text_pdf([good("a"), None]), "half.pdf")  # Q2: <=50% indexes, >50% rejects
    assert doc.warnings[0]["code"] == "pdf_partly_scanned" and doc.page_count == 2


def test_password_protected_is_422_encrypted():
    e = _err(locked_pdf("secret-password"), "locked.pdf")
    assert (e.code, e.status) == ("pdf_encrypted", 422)
    assert e.message == (
        "locked.pdf is password-protected, so MemDex cannot read it. "
        "Open it with the password, save an unprotected copy, and add that."
    )


def test_owner_password_only_pdf_is_readable():
    doc = extract_pdf(locked_pdf(""), "owner.pdf")
    assert doc.page_count == 1 and "secret ferries" in doc.text and doc.warnings == ()


@pytest.mark.parametrize("data", [b"this is not a pdf at all", b"%PDF-1.4", b""])
def test_garbage_and_header_only_are_422_corrupt(data):
    e = _err(data, "broken.pdf")
    assert (e.code, e.status) == ("pdf_corrupt", 422)
    assert e.message == (
        "broken.pdf is damaged or is not a real PDF, so MemDex cannot read it. "
        "Download or export it again and add the new copy."
    )


def test_a_truncated_real_pdf_is_never_indexed_silently():
    data = text_pdf([good(str(i)) for i in range(6)])
    # headers and a few objects only: nothing to repair
    e = _err(data[:300], "cut.pdf")
    assert (e.code, e.status) == ("pdf_corrupt", 422)
    # a third of the file: MuPDF can rebuild the first pages, so it is indexed - but only with the warning
    doc = extract_pdf(data[: len(data) // 3], "cut.pdf")
    assert doc.repaired is True and [w["code"] for w in doc.warnings] == ["pdf_repaired"]
    assert [p.kind for p in doc.pages].count("text") < 6 and doc.page_count == 6


def test_ninety_percent_of_a_real_pdf_is_repaired_with_a_warning():
    data = text_pdf([good(str(i)) for i in range(6)])
    doc = extract_pdf(data[: int(len(data) * 0.9)], "cut.pdf")
    assert doc.repaired is True and doc.page_count == 6
    [w] = doc.warnings
    assert (w["code"], w["status"]) == ("pdf_repaired", 200)
    assert w["message"] == (
        "cut.pdf was damaged; MemDex repaired it in memory and indexed the 6 pages it could read. "
        "Export it again to be sure nothing is missing."
    )


def test_zero_page_pdf_is_422_no_pages():
    e = _err(ZERO_PAGES, "empty.pdf")
    assert (e.code, e.status) == ("pdf_no_pages", 422)
    assert e.message == "empty.pdf has no pages. Export it again and add the new copy."


def test_blank_pages_only_is_422_no_text():
    e = _err(blank_pdf(2), "drawing.pdf")
    assert (e.code, e.status) == ("pdf_no_text", 422)
    assert e.message == (
        "drawing.pdf has no text MemDex can read (its pages are blank or drawings only). "
        "Export a version with text, or run OCR on it."
    )


def test_blank_page_among_text_pages_is_skipped_silently():
    doc = extract_pdf(text_pdf([good("a"), ""]), "b.pdf")  # "" -> a page with no text and no image
    assert [p.kind for p in doc.pages] == ["text", "blank"] and doc.warnings == ()


def test_garbled_ratio():
    assert garbled_ratio("") == 0.0 and garbled_ratio("   \n") == 0.0
    assert garbled_ratio("clean readable text") == 0.0
    assert garbled_ratio("�" * 3 + "a" * 27) == pytest.approx(0.10)  # exactly the threshold: not garbled
    assert garbled_ratio("�" * 11 + "a" * 89) == pytest.approx(0.11)
    assert garbled_ratio(" abc\x01") == pytest.approx(3 / 6)  # private-use and control count; spaces do not


def test_garbled_pages_are_rejected_or_warned_like_scanned_ones():
    page = {1: ["x" * 30]}
    # all pages garbled -> rejected; no text pages at all
    e = pytest.raises(ExtractError, extract._assemble, "odd.pdf", 2, {1: "garbled", 2: "garbled"}, {}, False).value
    assert (e.code, e.status) == ("pdf_garbled", 422) and "no character map" in e.message
    # 2 of 3 garbled -> rejected even though one page reads
    e = pytest.raises(ExtractError, extract._assemble, "odd.pdf", 3, {1: "text", 2: "garbled", 3: "garbled"}, page, False).value
    assert e.code == "pdf_garbled"
    # 1 of 3 garbled -> indexed, and the skipped page is named
    doc = extract._assemble("odd.pdf", 3, {1: "text", 2: "text", 3: "garbled"}, {1: [["a" * 30]], 2: [["b" * 30]]}, False)
    assert doc.warnings[0]["code"] == "pdf_partly_garbled" and "page 3 of 3" in doc.warnings[0]["message"]


def test_page_ranges():
    assert page_ranges([4, 7, 8, 9]) == "4, 7-9"
    assert page_ranges([9, 7, 8, 4, 4]) == "4, 7-9"
    assert page_ranges([2]) == "2" and page_ranges([]) == "" and page_ranges([1, 2]) == "1-2"


def test_too_many_pages_is_413(monkeypatch):
    monkeypatch.setattr(extract, "MAX_PDF_PAGES", 2)
    e = _err(text_pdf([good("a"), good("b"), good("c")]), "book.pdf")
    assert (e.code, e.status) == ("pdf_too_many_pages", 413)
    assert e.message == "book.pdf has 3 pages; MemDex reads PDFs up to 2 pages. Split it into parts and add those."


def test_too_large_is_413(monkeypatch):
    data = text_pdf([good("a")])
    monkeypatch.setattr(extract, "MAX_PDF_BYTES", 1024 * 1024)
    assert extract_pdf(data, "ok.pdf").page_count == 1
    monkeypatch.setattr(extract, "MAX_PDF_BYTES", 100)
    e = _err(data, "big.pdf")
    assert (e.code, e.status) == ("pdf_too_large", 413)
    assert e.message.startswith("big.pdf is 0 MB; MemDex reads PDFs up to 0 MB.")  # whole-MB rounding at test scale


def test_too_large_message_in_megabytes(monkeypatch):
    monkeypatch.setattr(extract, "MAX_PDF_BYTES", 50 * 1024 * 1024)
    e = _err(b"%PDF-1.4" + b"x" * (72 * 1024 * 1024), "big.pdf")
    assert e.message == "big.pdf is 72 MB; MemDex reads PDFs up to 50 MB. Split it into smaller files and add those."


def test_pdf_available_false_when_pymupdf_cannot_be_imported(monkeypatch):
    assert pdf_available() is True
    monkeypatch.setitem(sys.modules, "pymupdf", None)  # `import pymupdf` now raises ImportError
    assert pdf_available() is False
    with pytest.raises(PdfSupportMissing) as err:
        extract_pdf(b"%PDF-1.4", "x.pdf")
    assert "PyMuPDF package is missing" in str(err.value) and "pip install -r requirements.txt" in str(err.value)


def test_read_document_reads_text_files_with_a_bom_stripped(tmp_path):
    f = tmp_path / "n.md"
    f.write_bytes(b"\xef\xbb\xbf# Title\n\nbody\n")
    doc = read_document(f)
    assert doc.text == "# Title\n\nbody\n" and doc.pages == () and doc.page_count == 0 and doc.is_pdf is False


def test_read_document_dispatches_pdf_by_extension_and_names_the_file(tmp_path):
    f = tmp_path / "Report.PDF"
    f.write_bytes(text_pdf([None]))
    with pytest.raises(ExtractError) as err:
        read_document(f)
    assert err.value.message.startswith("Report.PDF has no text layer")
    f.write_bytes(text_pdf([good("alpha")]))
    assert read_document(f).is_pdf is True


# ---- review fixes: the real classification line, and the warning wording --------------------------------------

def _garble_pages_labelled_bad(monkeypatch):
    """Drive the real classification in extract_pdf: pages whose text starts with "bad" read as garbled."""
    real = extract.garbled_ratio
    monkeypatch.setattr(extract, "garbled_ratio", lambda text: 1.0 if text.startswith("bad") else real(text))


def test_extract_pdf_classifies_all_garbled_pages_as_pdf_garbled(monkeypatch):
    _garble_pages_labelled_bad(monkeypatch)
    e = _err(text_pdf([good("bad1"), good("bad2")]), "odd.pdf")
    assert (e.code, e.status) == ("pdf_garbled", 422) and "no character map" in e.message


def test_extract_pdf_warns_for_one_garbled_page_of_three_with_singular_wording(monkeypatch):
    _garble_pages_labelled_bad(monkeypatch)
    doc = extract_pdf(text_pdf([good("a"), good("b"), good("bad3")]), "odd.pdf")
    assert [p.kind for p in doc.pages] == ["text", "text", "garbled"]
    assert doc.warnings[0]["message"] == (
        "odd.pdf: page 3 of 3 has a text layer MemDex cannot decode and was not indexed; the other 2 pages were. "
        "Run OCR on the file to make those pages searchable."
    )


def test_garbled_warning_plural_wording_for_two_pages(monkeypatch):
    _garble_pages_labelled_bad(monkeypatch)
    doc = extract_pdf(text_pdf([good("a"), good("b"), good("c"), good("bad4"), good("bad5")]), "odd.pdf")
    assert doc.warnings[0]["message"] == (
        "odd.pdf: pages 4-5 of 5 have a text layer MemDex cannot decode and were not indexed; the other 3 pages were. "
        "Run OCR on the file to make those pages searchable."
    )


def test_scanned_warning_counts_add_up_when_a_page_is_blank():
    doc = extract_pdf(text_pdf([good("a"), None, good("c"), good("d")]), "r.pdf")
    assert "the other 3 pages were. " in doc.warnings[0]["message"]  # no blank page: the D16 text, unchanged
    import pymupdf
    src = pymupdf.open(stream=text_pdf([good("a"), None, good("c")]), filetype="pdf")
    src.new_page()  # a 4th, empty page
    doc = extract_pdf(src.tobytes(), "r.pdf")
    assert doc.warnings[0]["message"] == (
        "r.pdf: page 2 of 4 is an image only (scanned) and was not indexed; the other 2 pages were; 1 page is blank. "
        "Run OCR on the file to make those pages searchable."
    )


def test_garbled_warning_counts_add_up_when_pages_are_blank(monkeypatch):
    _garble_pages_labelled_bad(monkeypatch)
    import pymupdf
    src = pymupdf.open(stream=text_pdf([good("a"), good("b"), good("bad3"), good("d")]), filetype="pdf")
    src.new_page()
    src.new_page()
    doc = extract_pdf(src.tobytes(), "r.pdf")
    assert doc.warnings[0]["message"] == (
        "r.pdf: page 3 of 6 has a text layer MemDex cannot decode and was not indexed; the other 3 pages were; 2 pages are blank. "
        "Run OCR on the file to make those pages searchable."
    )


# ---- 4.9 D1: scanned and garbled pages share one 50% limit (ASOH, G-001) ----


def test_scanned_plus_garbled_over_half_is_refused_even_when_neither_alone_is(monkeypatch):
    _garble_pages_labelled_bad(monkeypatch)
    pdf = text_pdf([good("a"), None, good("bad3"), good("d"), None, good("bad6"), good("g"), None, good("bad9"), good("j")])
    e = _err(pdf, "report.pdf")
    assert (e.code, e.status) == ("pdf_mostly_unreadable", 422)
    assert e.message == (
        "report.pdf: 3 of 10 pages are images only (scanned) and 3 have a text layer MemDex cannot decode, "
        "so MemDex did not index it. Run OCR on the file, or export a text PDF, and add it again."
    )


def test_combined_refusal_uses_singular_wording_for_one_page_each():
    e = pytest.raises(ExtractError, extract._assemble, "x.pdf", 3, {1: "text", 2: "scanned", 3: "garbled"}, {1: [["a" * 30]]}, False).value
    assert e.code == "pdf_mostly_unreadable"
    assert e.message == (
        "x.pdf: 1 of 3 pages is an image only (scanned) and 1 has a text layer MemDex cannot decode, "
        "so MemDex did not index it. Run OCR on the file, or export a text PDF, and add it again."
    )


def test_exactly_half_scanned_plus_garbled_is_indexed_with_both_warnings(monkeypatch):
    _garble_pages_labelled_bad(monkeypatch)
    doc = extract_pdf(text_pdf([good("a"), None, good("bad3"), good("d")]), "half.pdf")
    assert [w["code"] for w in doc.warnings] == ["pdf_partly_scanned", "pdf_partly_garbled"]
    assert [p.kind for p in doc.pages] == ["text", "scanned", "garbled", "text"]


def test_a_single_cause_over_half_keeps_its_own_code_when_the_other_is_present():
    blocks = {1: [["a" * 30]]}
    e = pytest.raises(ExtractError, extract._assemble, "x.pdf", 5, {1: "text", 2: "scanned", 3: "scanned", 4: "scanned", 5: "garbled"}, blocks, False).value
    assert e.code == "pdf_mostly_scanned"
    e = pytest.raises(ExtractError, extract._assemble, "x.pdf", 5, {1: "text", 2: "garbled", 3: "garbled", 4: "garbled", 5: "scanned"}, blocks, False).value
    assert e.code == "pdf_garbled"
