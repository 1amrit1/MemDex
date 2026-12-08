"""Excel extraction (M7 Excel, P1-11): the text layout, the sheet rules and the section 10.9 error contract.

Workbooks are built in the test with openpyxl (tests/xlsx_fixtures.py); there is no importorskip, because a
suite that skips itself when the package is missing would pass while proving nothing.
"""

from __future__ import annotations

import datetime as dt
import sys
import warnings

import pytest

from memdex import chunker, extract, extract_xlsx
from memdex.chunker import Chunk, chunk_sheets, one_line, sheet_label
from memdex.extract import Document, ExtractError, ExtractorMissing, PdfSupportMissing, Sheet, kind_of, read_document
from memdex.extract_xlsx import XlsxSupportMissing, _fmt, extract_xlsx as read_xlsx, xlsx_available
from pdf_fixtures import good, text_pdf
from xlsx_fixtures import (
    BUDGET,
    ENCRYPTED_STUB,
    NOT_A_ZIP,
    XLS_STUB,
    cached_formula_xlsx,
    workbook,
    zip_without_workbook,
)


def _err(data, name="book.xlsx") -> ExtractError:
    with pytest.raises(ExtractError) as err:
        read_xlsx(data, name)
    return err.value


# ---- T1 / T2 layout -----------------------------------------------------------------------------------------------

def test_t1_exact_text_for_one_sheet_with_a_header_and_line_numbers_match():
    doc = read_xlsx(workbook([("Budget", BUDGET)]), "book.xlsx")
    assert doc.text == "\n".join([
        "[sheet 1 of 1: Budget]",
        "row 1 | Household budget 2026",
        "row 3 (header) | Item | Jan | Feb",
        "row 4 | Item: Rent | Jan: 1200 | Feb: 1200",
        "row 5 | Item: Utilities | Jan: 85.5 | Feb: 90",
    ])
    [sheet] = doc.sheets
    lines = doc.text.splitlines()
    assert (sheet.start_line, sheet.end_line) == (1, len(lines)) and lines[sheet.start_line - 1] == "[sheet 1 of 1: Budget]"
    assert doc.is_xlsx and doc.sheet_count == 1 and not doc.is_pdf and doc.warnings == ()


def test_t2_an_empty_middle_sheet_keeps_its_number_and_is_skipped_silently():
    doc = read_xlsx(workbook([("A", [["x", "y"], ["1", "2"]]), ("Blank", []), ("Notes", [["remember the milk"]])]), "b.xlsx")
    assert [(s.number, s.kind) for s in doc.sheets] == [(1, "text"), (2, "empty"), (3, "text")]
    assert "[sheet 3 of 3: Notes]" in doc.text and "Blank" not in doc.text and doc.warnings == ()
    assert doc.sheets[1].start_line == 0 == doc.sheets[1].end_line


# ---- T3 / T4 header rules -----------------------------------------------------------------------------------------

def test_t3_header_rules():
    doc = read_xlsx(workbook([("S", [["Title only"], [], ["Name", "Role"], ["Ana", "Plumber"]])]), "b.xlsx")
    assert "row 3 (header) | Name | Role" in doc.text and "row 4 | Name: Ana | Role: Plumber" in doc.text
    assert "row 1 | Title only" in doc.text  # before the header: plain values

    numeric = read_xlsx(workbook([("S", [[1, 2], [3, 4]])]), "b.xlsx")
    assert "(header)" not in numeric.text and "row 1 | 1 | 2" in numeric.text

    one_row = read_xlsx(workbook([("S", [["Name", "Role"]])]), "b.xlsx")
    assert "(header)" not in one_row.text and "row 1 | Name | Role" in one_row.text  # nothing follows it


def test_t4_empty_header_cells_and_columns_past_the_header_use_column_letters():
    doc = read_xlsx(workbook([("S", [["Item", None, "Total"], ["Rent", "note", 5, "extra"]])]), "b.xlsx")
    assert "row 1 (header) | Item | Total" in doc.text
    assert "row 2 | Item: Rent | B: note | Total: 5 | D: extra" in doc.text


# ---- T5 values ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value,expected", [
    (None, ""), (True, "TRUE"), (False, "FALSE"), (1200, "1200"), (1200.0, "1200"), (0.25, "0.25"),
    (0.1 + 0.2, "0.3"), (1 / 3, "0.333333333333333"), (-7.5, "-7.5"),
    (dt.datetime(2026, 11, 29), "2026-11-29"), (dt.datetime(2026, 11, 29, 14, 30), "2026-11-29 14:30"),
    (dt.date(2026, 11, 29), "2026-11-29"), (dt.time(14, 30), "14:30:00"), (dt.timedelta(hours=26), "1 day, 2:00:00"),
    ("#DIV/0!", "#DIV/0!"), ("  padded  ", "padded"),
])
def test_t5_value_formatting(value, expected):
    assert _fmt(value) == expected


def test_t5_every_line_break_character_still_gives_one_line_per_row():
    # openpyxl refuses to WRITE NUL, VT, FF and the 0x1c-0x1e separators, so those go through _fmt directly; a real file can hold them.
    assert _fmt("a\vb\fc\x1cd\x1de\x1ef\x00g") == "a b c d e fg"
    doc = read_xlsx(workbook([("S", [["Head", "Body"], ["r1", "a\nb\rc\x85d\u2028e\u2029f"], ["r2", "plain"]])]), "b.xlsx")
    assert len(doc.text.splitlines()) == 4  # marker + header + 2 rows
    assert "Body: a b c d e f" in doc.text
    assert one_line("x\ny") == "x y"


# ---- T6 merged cells --------------------------------------------------------------------------------------------------

def test_t6_a_merged_range_is_read_once_at_its_anchor():
    doc = read_xlsx(workbook([("S", [["Quarterly", None, None], ["a", "b", "c"], [1, 2, 3]])], merged={"S": "A1:C1"}), "b.xlsx")
    assert doc.text.count("Quarterly") == 1 and "row 1 | Quarterly" in doc.text


# ---- T7 hidden sheets -------------------------------------------------------------------------------------------------

def test_t7_hidden_and_very_hidden_sheets_are_skipped_counted_and_warned_once():
    data = workbook([("Vis", [["a", "b"], [1, 2]]), ("Lookup", [["secret-token", "x"]]), ("Calc", [["zzz"]])],
                    hidden=("Lookup",), very_hidden=("Calc",))
    doc = read_xlsx(data, "b.xlsx")
    assert "secret-token" not in doc.text and "zzz" not in doc.text and "[sheet 1 of 3: Vis]" in doc.text
    assert [s.kind for s in doc.sheets] == ["text", "hidden", "hidden"]
    [w] = doc.warnings
    assert (w["code"], w["status"]) == ("xlsx_hidden_sheets", 200)
    assert w["message"] == ("b.xlsx: hidden sheets Lookup, Calc were not indexed; the other 1 sheet was. "
                            "Unhide them in Excel and save, to make them searchable.")

    one = read_xlsx(workbook([("A", [["a", "b"], [1, 2]]), ("B", [["c", "d"], [3, 4]]), ("Lookup", [["q"]])], hidden=("Lookup",)), "b.xlsx")
    assert one.warnings[0]["message"] == ("b.xlsx: hidden sheet Lookup was not indexed; the other 2 sheets were. "
                                          "Unhide it in Excel and save, to make it searchable.")


# ---- T8 chart sheets --------------------------------------------------------------------------------------------------

def test_t8_a_chartsheet_is_numbered_and_skipped_silently():
    doc = read_xlsx(workbook([("Data", [["a", "b"], [1, 2]])], chartsheet="Chart1"), "b.xlsx")
    assert [(s.number, s.kind) for s in doc.sheets] == [(1, "text"), (2, "chart")]
    assert "[sheet 1 of 2: Data]" in doc.text and doc.warnings == ()


# ---- T9 nothing to read ----------------------------------------------------------------------------------------------

def test_t9_all_sheets_empty_is_422_no_text_and_hidden_cells_are_named():
    e = _err(workbook([("A", []), ("B", [])]))
    assert (e.code, e.status) == ("xlsx_no_text", 422)
    assert e.message == ("book.xlsx has no cell text MemDex can read (its visible sheets are empty, or hold only charts or "
                         "pictures). Put the data in cells on a visible sheet and add it again.")
    e = _err(workbook([("A", []), ("Lookup", [["data here"]])], hidden=("Lookup",)))
    assert e.code == "xlsx_no_text" and e.message.endswith(" Its hidden sheet Lookup was not read; unhide it in Excel and save.")


# ---- T10 formulas ---------------------------------------------------------------------------------------------------

def test_t10_uncalculated_formulas_beside_values_index_the_values_and_warn():
    doc = read_xlsx(workbook([("Totals", [["a", "b"], ["x", "=1+2"], ["y", "=2+2"]])]), "b.xlsx")
    # F4: two asserts; the old single line parsed as (A and B) or C, so leaked formula text still passed
    assert "=" not in doc.text
    assert "row 2 | a: x" in doc.text
    [w] = doc.warnings
    assert (w["code"], w["status"]) == ("xlsx_formulas_not_calculated", 200)
    assert w["message"] == ("b.xlsx: 2 formula cells on sheet Totals have no saved result and were not indexed; "
                            "the rest of the workbook was. Open it in Excel or LibreOffice and save it to include them.")
    single = read_xlsx(workbook([("Totals", [["a", "b"], ["x", "=1+2"]])]), "b.xlsx")
    assert "1 formula cell on sheet Totals has no saved result and was not indexed" in single.warnings[0]["message"]


def test_t10_a_workbook_of_only_uncalculated_formulas_is_422_not_calculated():
    e = _err(workbook([("S", [["=1+2"], ["=3+4"]])]))
    assert (e.code, e.status) == ("xlsx_not_calculated", 422)
    assert e.message.startswith("book.xlsx holds formulas but no saved results")


def test_t10_a_cached_formula_result_is_indexed_with_no_warning():
    doc = read_xlsx(cached_formula_xlsx(), "b.xlsx")
    assert "row 3 | 3" in doc.text and doc.warnings == ()


# ---- T11 encrypted and corrupt -----------------------------------------------------------------------------------------

def test_t11_encrypted_is_422_and_everything_unreadable_is_corrupt():
    e = _err(ENCRYPTED_STUB)
    assert (e.code, e.status) == ("xlsx_encrypted", 422)
    assert e.message == ("book.xlsx is password-protected (encrypted), so MemDex cannot read it. Open it in Excel with the "
                         "password, remove the password, save it, and add that copy.")
    good_bytes = workbook([("S", [["a", "b"], [1, 2]])])
    for bad in (XLS_STUB, NOT_A_ZIP, zip_without_workbook(), good_bytes[: len(good_bytes) // 3]):
        e = _err(bad)
        assert (e.code, e.status) == ("xlsx_corrupt", 422)
        assert e.message.startswith("book.xlsx is damaged or is not a real Excel .xlsx workbook")


# ---- T12 protection ----------------------------------------------------------------------------------------------------

def test_t12_sheet_protection_and_a_locked_structure_are_indexed_with_no_warning():
    doc = read_xlsx(workbook([("S", [["a", "b"], [1, 2]])], protect=True), "b.xlsx")
    assert "row 2 | a: 1 | b: 2" in doc.text and doc.warnings == ()


# ---- T13 limits -------------------------------------------------------------------------------------------------------

def test_t13_limits_are_checked_in_order_and_say_what_to_do(monkeypatch):
    data = workbook([("S", [["a", "b"]] + [[i, "text"] for i in range(50)])])
    monkeypatch.setattr(extract_xlsx, "MAX_XLSX_BYTES", 100)
    e = _err(data)
    assert (e.code, e.status) == ("xlsx_too_large", 413) and "MemDex reads Excel workbooks up to 0 MB" in e.message
    monkeypatch.setattr(extract_xlsx, "MAX_XLSX_BYTES", 20 * 1024 * 1024)

    monkeypatch.setattr(extract_xlsx, "MAX_XLSX_UNPACKED", 100)
    e = _err(data)
    assert (e.code, e.status) == ("xlsx_too_large", 413) and " unpacks to " in e.message
    monkeypatch.setattr(extract_xlsx, "MAX_XLSX_UNPACKED", 200 * 1024 * 1024)

    monkeypatch.setattr(extract_xlsx, "MAX_XLSX_ROWS", 10)
    e = _err(data)
    assert (e.code, e.status) == ("xlsx_too_much_text", 413) and "100,000 rows" not in e.message  # patched figure shown
    monkeypatch.setattr(extract_xlsx, "MAX_XLSX_ROWS", 100_000)

    monkeypatch.setattr(extract_xlsx, "MAX_XLSX_CHARS", 50)
    e = _err(data)
    assert (e.code, e.status) == ("xlsx_too_much_text", 413) and "characters of row text" in e.message


def test_t13_a_hidden_sheet_is_held_to_the_row_limit_and_scanned_quickly(monkeypatch):
    """F3: a hidden sheet whose only text sits far below the limit gets the same 413 as a visible one, and the
    scan is bounded by rows, not by the stored width times a million rows."""
    import time

    from openpyxl import Workbook
    import io

    wb = Workbook()
    wb.active.title = "text"
    wb.active.append(["a", "b"])
    wb.active.append([1, 2])
    h = wb.create_sheet("hidden")
    h["A1"] = " "
    h["XFD400"] = "x"  # the far corner pads every empty row at full width unless dimensions are reset
    h.sheet_state = "hidden"
    buf = io.BytesIO()
    wb.save(buf)
    monkeypatch.setattr(extract_xlsx, "MAX_XLSX_ROWS", 100)
    t = time.perf_counter()
    e = _err(buf.getvalue())
    assert (e.code, e.status) == ("xlsx_too_much_text", 413)
    assert time.perf_counter() - t < 5


# ---- T14 missing package ----------------------------------------------------------------------------------------------

def test_t14_openpyxl_missing_is_a_503_class_error_and_dispatch_is_case_insensitive(monkeypatch, tmp_path):
    data = workbook([("S", [["a", "b"], [1, 2]])])
    for name in ("book.xlsx", "BOOK.XLSX"):
        (tmp_path / name).write_bytes(data)
        assert "[sheet 1 of 1: S]" in read_document(tmp_path / name).text
    assert xlsx_available() is True
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    assert xlsx_available() is False
    with pytest.raises(XlsxSupportMissing) as err:
        read_xlsx(data, "book.xlsx")
    assert isinstance(err.value, ExtractorMissing) and err.value.code == "xlsx_support_missing"
    assert "openpyxl package is missing" in str(err.value)
    with pytest.raises(XlsxSupportMissing):
        read_document(tmp_path / "BOOK.XLSX")


# ---- T15 warnings -----------------------------------------------------------------------------------------------------

def test_t15_openpyxl_userwarnings_do_not_leak(recwarn):
    read_xlsx(workbook([("S", [["a", "b"], [1, 2]])], validation=True), "b.xlsx")
    assert [str(w.message) for w in recwarn.list] == []


# ---- T16 sheet names --------------------------------------------------------------------------------------------------

def test_t16_a_greater_than_in_a_sheet_name_cannot_split_the_label():
    label = sheet_label(1, 2, "a > b")
    assert " > " not in label and label == "sheet 1 of 2: a › b"
    doc = read_xlsx(workbook([("a > b", [["x", "y"], [1, 2]])]), "book.xlsx")
    [chunk] = chunk_sheets(doc, "book.xlsx", 700)
    from memdex.regions import Section

    assert Section(chunk.heading_path, 1, 1, 1, 1, 0).title == "sheet 1 of 1: a › b"


# ---- T17 determinism ---------------------------------------------------------------------------------------------------

def test_t17_bytes_and_path_give_the_same_document_and_the_hash_is_stable(tmp_path):
    data = workbook([("S", BUDGET)])
    p = tmp_path / "b.xlsx"
    p.write_bytes(data)
    a, b, c = read_xlsx(data, "b.xlsx"), read_xlsx(p, "b.xlsx"), read_document(p)
    assert a.text == b.text == c.text and a.content_hash == b.content_hash == c.content_hash


# ---- the rest of the contract -----------------------------------------------------------------------------------------

def test_regression_pdf_and_markdown_paths_are_unchanged(tmp_path):
    md = tmp_path / "n.md"
    md.write_text("# T\n\nbody\n", encoding="utf-8")
    d = read_document(md)
    assert d.text == "# T\n\nbody\n" and d.sheets == () and d.sheet_count == 0 and not d.is_xlsx
    pdf = tmp_path / "g.pdf"
    pdf.write_bytes(text_pdf([good("alpha")]))
    d = read_document(pdf)
    assert d.is_pdf and d.text.startswith("[page 1 of 1]") and d.sheets == ()


def test_kind_of_and_the_shared_error_base():
    assert [kind_of(n) for n in ("a.PDF", "b.xlsx", "c.XLSX", "d.md", "e.txt", "f")] == ["pdf", "xlsx", "xlsx", "text", "text", "text"]
    assert issubclass(PdfSupportMissing, ExtractorMissing) and issubclass(XlsxSupportMissing, ExtractorMissing)
    assert PdfSupportMissing().code == "pdf_support_missing"
    assert extract.pdf_internal_message is extract.internal_message


def test_missing_support_names_the_first_missing_reader(monkeypatch):
    assert extract.missing_support(["a.md", "b.xlsx", "c.pdf"]) is None
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    assert isinstance(extract.missing_support(["a.md", "b.XLSX"]), XlsxSupportMissing)
    assert extract.missing_support(["a.md", "b.pdf"]) is None
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    assert isinstance(extract.missing_support(["b.pdf", "b.xlsx"]), PdfSupportMissing)


def test_pair_with_header_off_writes_plain_rows(monkeypatch):
    monkeypatch.setattr(extract_xlsx, "PAIR_WITH_HEADER", False)
    doc = read_xlsx(workbook([("S", BUDGET)]), "b.xlsx")
    assert "row 4 | Rent | 1200 | 1200" in doc.text


# ---- chunk_sheets (the chunker side of the same feature) -------------------------------------------------------------

def _doc(rows_by_sheet: list[tuple[str, list[list]]]) -> Document:
    return read_xlsx(workbook(rows_by_sheet), "book.xlsx")


def test_a_chunk_never_crosses_a_sheet_and_carries_its_label_and_rows():
    rows = [["Item", "Amount"]] + [[f"thing {i}", i] for i in range(40)]
    doc = _doc([("One", rows), ("Two", rows)])
    chunks = chunk_sheets(doc, "book.xlsx", 300)
    assert len(chunks) > 2
    for c in chunks:
        assert c.heading_path in ("book.xlsx > sheet 1 of 2: One", "book.xlsx > sheet 2 of 2: Two")
        assert c.text.startswith(c.heading_path + "\n\n") and c.sheet == (1 if "One" in c.heading_path else 2)
        assert len(c.text) <= 300
    assert {c.sheet for c in chunks} == {1, 2}


def test_rows_are_joined_by_a_single_newline_and_row_bounds_are_right():
    doc = _doc([("S", [["Item", "Amount"], ["a", 1], ["b", 2], ["c", 3]])])
    [c] = chunk_sheets(doc, "b.xlsx", 700)
    assert c.text.split("\n\n", 1)[1] == "\n".join([
        "row 1 (header) | Item | Amount", "row 2 | Item: a | Amount: 1", "row 3 | Item: b | Amount: 2", "row 4 | Item: c | Amount: 3",
    ])
    assert (c.row_start, c.row_end) == (1, 4) and (c.start_line, c.end_line) == (2, 5)


def test_a_wide_row_splits_at_pipes_with_a_continuation_prefix_and_stays_inside_the_budget():
    note = "word " * 240  # one 1,200-character cell
    doc = _doc([("Log", [["Title", "Notes"], ["Dune", note], ["Emma", "short"]])])
    chunks = chunk_sheets(doc, "log.xlsx", 400)
    assert all(len(c.text) <= 400 for c in chunks)
    lines = [ln for c in chunks for ln in c.text.split("\n\n", 1)[1].split("\n")]
    cont = [ln.split(" | ", 1)[1] for ln in lines if ln.startswith("row 2 (cont.) | ")]
    assert cont, "the 1,200-character cell must continue on later pieces"
    assert "".join(cont) == "Notes: " + note.strip()  # nothing lost or doubled across the cuts
    assert chunks[-1].row_end == 3 and "row 3 | Title: Emma | Notes: short" in lines


def test_a_cell_starting_with_a_hash_is_text_not_a_heading():
    doc = _doc([("S", [["# not a heading", "b"], ["x", "y"]])])
    [c] = chunk_sheets(doc, "b.xlsx", 700)
    assert c.heading_path == "b.xlsx > sheet 1 of 1: S" and "# not a heading" in c.text


def test_t13_the_character_cap_counts_the_written_row_lines_not_bare_cells(monkeypatch):
    """F2 (ASOH, G-020 item 1): the cap counts the `row 12 | Item: Rent | Jan: 1200` lines handed to the chunker,
    so the row prefix and the header labels count. Bare cell text here is 10 + 20*7 + 30 = 180 chars, under a cap of 300;
    the written lines are well over it."""
    rows = [["item", "amount"]] + [[f"name{i:03d}", i] for i in range(20)]
    data = workbook([("S", rows)])
    bare = sum(len(str(c)) for r in rows for c in r)
    written = len(read_xlsx(data, "book.xlsx").text)  # read under the real cap, before it is patched small
    monkeypatch.setattr(extract_xlsx, "MAX_XLSX_CHARS", 300)
    assert bare < 300 < written  # the fixture really sits between the two counts
    e = _err(data)
    assert (e.code, e.status) == ("xlsx_too_much_text", 413) and "characters of" in e.message


def test_t13_a_workbook_under_both_counts_is_accepted(monkeypatch):
    rows = [["item", "amount"]] + [[f"name{i:03d}", i] for i in range(20)]
    data = workbook([("S", rows)])
    written = len(read_xlsx(data, "book.xlsx").text)
    monkeypatch.setattr(extract_xlsx, "MAX_XLSX_CHARS", written + 50)
    assert read_xlsx(data, "book.xlsx").sheet_count == 1
