"""Read an Excel .xlsx workbook into text MemDex can chunk, through openpyxl (Milestone 7, Excel).

This is the only module that imports openpyxl, and it does so lazily, so every other module (and every test
that never opens a workbook) imports fine on a machine where openpyxl is missing. `xlsx_available()` is the
check ingest runs BEFORE it wipes the index, exactly as `pdf_available()` does for PDFs.

Text layout, the workbook twin of the PDF layout in `extract.py`: sheets in tab order joined by one blank
line, each opened by `[sheet N of M: name]`, then one line per non-empty row and no blank lines inside a
sheet. M counts every tab (hidden and chart sheets too), so "sheet 3" is always the third tab, as "page 7" is
always the seventh page. A row is `row 12 | Item: Rent | Jan: 1200`: the header row's text paired with each
value, so a chunk far below the header still says what its numbers mean (ASOH, G-010 item 1).

Only the CACHED result of a formula is read (`data_only`), never the formula and never a calculation: openpyxl
cannot calculate, and a workbook written by a program and never saved in Excel has no cached results. Those
cells are counted and reported instead of being indexed as empty (runbook 10.9: say what was not read).

Failures are `ExtractError`s carrying the HTTP status and the message the user is shown. Only openpyxl's own
reading is inside a `try` that means "the file is damaged"; every line of MemDex's formatting runs outside
it, so a MemDex bug is reported as one (500) and never blamed on the user's file.
"""

from __future__ import annotations

import io
import warnings
import zipfile
from datetime import date, datetime, time, timedelta
from pathlib import Path

from memdex.chunker import one_line, sheet_label
from memdex.extract import Document, ExtractError, ExtractorMissing, Sheet

MAX_XLSX_BYTES = 20 * 1024 * 1024
MAX_XLSX_UNPACKED = 200 * 1024 * 1024  # also the zip-bomb stop: the sum of the sizes the archive declares
MAX_XLSX_ROWS = 100_000  # rows scanned, empty ones included, so a lone cell at row 1,000,000 is bounded too
MAX_XLSX_CHARS = 1_000_000  # counted on the written row lines; the "about N results" figure in `too_much` is measured (F2)
HEADER_SCAN_ROWS = 10
PAIR_WITH_HEADER = True  # a module constant so a RUN check can A/B `Item: Rent` against `Rent` by monkeypatch

XLSX_SUPPORT_MESSAGE = (
    "Excel support is not installed in this copy of MemDex (the openpyxl package is missing), so .xlsx files "
    "cannot be read. Reinstall MemDex with its requirements: venv\\Scripts\\pip install -r requirements.txt"
)

_CFB_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # an OLE2 container: an encrypted .xlsx, or a real .xls


class XlsxSupportMissing(ExtractorMissing):
    """openpyxl is not importable."""

    code = "xlsx_support_missing"

    def __init__(self, message: str = XLSX_SUPPORT_MESSAGE) -> None:
        super().__init__(message)


def xlsx_available() -> bool:
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        return False
    return True


def _plural(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


def _fmt(value: object) -> str:
    """One cell as one line of text (runbook M7 Excel D6/D7). Number formats are NOT applied: 0.25 stays 0.25."""
    if value is None:
        return ""
    if isinstance(value, bool):
        s = "TRUE" if value else "FALSE"
    elif isinstance(value, int):
        s = str(value)
    elif isinstance(value, float):
        s = str(int(value)) if value.is_integer() else f"{value:.15g}"  # the 15 digits Excel itself keeps
    elif isinstance(value, datetime):
        s = value.strftime("%Y-%m-%d") if value.time() == time(0) else value.strftime("%Y-%m-%d %H:%M")
    elif isinstance(value, date):
        s = value.isoformat()
    elif isinstance(value, time):
        s = value.strftime("%H:%M:%S")
    elif isinstance(value, timedelta):
        s = str(value)
    else:
        s = str(value)
    return one_line(s)


def _is_formula(value: object) -> bool:
    if isinstance(value, str):
        return value.startswith("=")
    return type(value).__name__ in ("ArrayFormula", "DataTableFormula")


def _col(index: int) -> str:
    from openpyxl.utils import get_column_letter

    return get_column_letter(index + 1)


# One non-empty row: (spreadsheet row number, cell texts by column with "" for empty, is-a-string flags).
_Row = tuple[int, list[str], list[bool]]


def _row_line(r: int, cells: list[str], header: list[str] | None, is_header: bool = False) -> str:
    """`row 12 | Item: Rent | Jan: 1200` with a header, `row 1 | Household budget 2026` without one."""
    if is_header:
        return " | ".join([f"row {r} (header)"] + [c for c in cells if c])
    parts = [f"row {r}"]
    for j, c in enumerate(cells):
        if not c:
            continue
        if header is not None and PAIR_WITH_HEADER:
            label = header[j] if j < len(header) and header[j] else _col(j)
            parts.append(f"{label}: {c}")
        else:
            parts.append(c)
    return " | ".join(parts)


def _find_header(rows: list[_Row]) -> int:
    """Index in `rows` of the header row, or -1. Within the first HEADER_SCAN_ROWS non-empty rows, the first
    with two or more non-empty cells that are all strings and at least one more non-empty row after it."""
    for i, (_, cells, strs) in enumerate(rows[:HEADER_SCAN_ROWS]):
        filled = [s for c, s in zip(cells, strs) if c]
        if len(filled) >= 2 and all(filled) and i < len(rows) - 1:
            return i
    return -1


def extract_xlsx(data: "bytes | Path", name: str) -> Document:
    """Extract a workbook. `data` is the file's bytes (an upload, checked before it is written) or its path."""
    try:
        import openpyxl
        from openpyxl.chartsheet import Chartsheet
        from openpyxl.utils.exceptions import InvalidFileException
    except ImportError:
        raise XlsxSupportMissing() from None
    import xml.etree.ElementTree as ET

    mb = 1024 * 1024
    size = len(data) if isinstance(data, (bytes, bytearray)) else Path(data).stat().st_size
    if size > MAX_XLSX_BYTES:
        raise ExtractError(
            "xlsx_too_large", 413,
            f"{name} is {size / mb:.0f} MB; MemDex reads Excel workbooks up to {MAX_XLSX_BYTES // mb} MB. "
            "Split it into smaller workbooks, or remove pictures you do not need, and add those.",
        )
    raw = bytes(data) if isinstance(data, (bytes, bytearray)) else Path(data).read_bytes()

    corrupt = ExtractError(
        "xlsx_corrupt", 422,
        f"{name} is damaged or is not a real Excel .xlsx workbook, so MemDex cannot read it. If it is an older .xls "
        "file renamed to .xlsx, open it in Excel and use Save As .xlsx; otherwise download or export it again and add the new copy.",
    )
    if raw.startswith(_CFB_MAGIC):
        # An encrypted .xlsx is not a zip but an OLE2 container holding an EncryptionInfo stream; any other
        # OLE2 file is a real .xls under the wrong name.
        if "EncryptionInfo".encode("utf-16-le") in raw:
            raise ExtractError(
                "xlsx_encrypted", 422,
                f"{name} is password-protected (encrypted), so MemDex cannot read it. Open it in Excel with the "
                "password, remove the password, save it, and add that copy.",
            )
        raise corrupt
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            names = set(zf.namelist())
            unpacked = sum(i.file_size for i in zf.infolist())
    except (zipfile.BadZipFile, ValueError, OSError, EOFError, NotImplementedError):
        raise corrupt from None
    if "xl/workbook.xml" not in names:
        raise corrupt
    if unpacked > MAX_XLSX_UNPACKED:
        raise ExtractError(
            "xlsx_too_large", 413,
            f"{name} unpacks to {unpacked / mb:.0f} MB of data; MemDex reads Excel workbooks that unpack to at most "
            f"{MAX_XLSX_UNPACKED // mb} MB. Split it into smaller workbooks and add those.",
        )

    broken = (zipfile.BadZipFile, KeyError, ValueError, TypeError, IndexError, ET.ParseError, InvalidFileException)

    def pull(ws):
        """Raw row tuples; only the reading itself sits inside the `try`."""
        it = ws.iter_rows(values_only=True)
        while True:
            try:
                row = next(it)
            except StopIteration:
                return
            except broken:
                raise corrupt from None
            yield row

    too_much = ExtractError(
        "xlsx_too_much_text", 413,
        f"{name} holds more than MemDex indexes from one workbook (the limit is {MAX_XLSX_ROWS:,} rows or "
        f"{MAX_XLSX_CHARS:,} characters of row text, about 1,500 search results, measured). Split it into smaller "
        "workbooks, or delete the sheets you do not need, and add those.",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # openpyxl's "Data Validation extension is not supported" etc.
        try:
            wb = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True, keep_links=False)
        except broken:
            raise corrupt from None
        try:
            total = len(wb.sheetnames)
            kinds: dict[int, str] = {}
            sheet_rows: dict[int, list[_Row]] = {}
            by_row: dict[int, dict[int, list[str]]] = {}
            hidden_with_cells: list[str] = []
            rows_seen = chars = written = 0
            for n, sname in enumerate(wb.sheetnames, 1):
                ws = wb[sname]
                if isinstance(ws, Chartsheet):
                    kinds[n] = "chart"
                    continue
                if str(getattr(ws, "sheet_state", "visible")) != "visible":
                    kinds[n] = "hidden"
                    # F3: a hidden sheet is held to the same row budget and the same reset_dimensions() as a visible
                    # one, or a lone far-away cell walks every empty row at the stored width. It stops at the first
                    # cell with text, since only "has cells or not" is needed.
                    try:
                        ws.reset_dimensions()
                    except broken:
                        raise corrupt from None
                    for row in pull(ws):
                        rows_seen += 1
                        if rows_seen > MAX_XLSX_ROWS:
                            raise too_much
                        if any(c is not None and _fmt(c) for c in row):
                            hidden_with_cells.append(sname)
                            break
                    continue
                try:
                    ws.reset_dimensions()  # the stored dimension is often wrong, and a wrong one cuts rows off
                except broken:
                    raise corrupt from None
                rows: list[_Row] = []
                for r, row in enumerate(pull(ws), 1):
                    rows_seen += 1
                    if rows_seen > MAX_XLSX_ROWS:
                        raise too_much
                    cells = [_fmt(v) for v in row]
                    while cells and not cells[-1]:
                        cells.pop()
                    if not cells or not any(cells):
                        continue
                    chars += sum(len(c) for c in cells)
                    if chars > MAX_XLSX_CHARS:
                        raise too_much
                    rows.append((r, cells, [isinstance(v, str) for v in row][: len(cells)]))
                # F2 (ASOH, G-020 item 1): the cap counts the written row lines (row prefix, header labels, values and
                # separators), which is what the chunker receives, not the bare cell text counted above.
                h = _find_header(rows)
                for i, (r, cells, _) in enumerate(rows):
                    is_hdr = h >= 0 and i == h
                    written += len(_row_line(r, cells, rows[h][1] if h >= 0 and i > h else None, is_hdr)) + 1
                    if written > MAX_XLSX_CHARS:
                        raise too_much
                kinds[n] = "text" if rows else "empty"
                sheet_rows[n] = rows
                by_row[n] = {r: cells for r, cells, _ in rows}

            # Second pass over the same file with the formulas visible: a formula whose cached result was
            # empty has not been calculated, and must not pass for an empty cell.
            uncalculated: dict[str, int] = {}
            wb2 = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=False, keep_links=False)
            try:
                for n, sname in enumerate(wb2.sheetnames, 1):
                    if kinds.get(n) not in ("text", "empty"):
                        continue
                    ws2 = wb2[sname]
                    try:
                        ws2.reset_dimensions()
                    except broken:
                        raise corrupt from None
                    for r, row in enumerate(pull(ws2), 1):
                        have = by_row[n].get(r, [])
                        for j, v in enumerate(row):
                            if _is_formula(v) and (j >= len(have) or not have[j]):
                                uncalculated[sname] = uncalculated.get(sname, 0) + 1
            finally:
                wb2.close()
            sheetnames = list(wb.sheetnames)
        finally:
            wb.close()

    return _assemble(name, sheetnames, total, kinds, sheet_rows, hidden_with_cells, uncalculated)


def _assemble(
    name: str,
    sheetnames: list[str],
    total: int,
    kinds: dict[int, str],
    sheet_rows: dict[int, list[_Row]],
    hidden_with_cells: list[str],
    uncalculated: dict[str, int],
) -> Document:
    hidden = [sheetnames[n - 1] for n, k in kinds.items() if k == "hidden"]
    text_sheets = [n for n, k in kinds.items() if k == "text"]
    n_uncalc = sum(uncalculated.values())

    if not text_sheets:
        if n_uncalc:
            raise ExtractError(
                "xlsx_not_calculated", 422,
                f"{name} holds formulas but no saved results (it was probably written by a program rather than saved "
                "in Excel), so MemDex has nothing to index. Open it in Excel or LibreOffice, save it, and add it again.",
            )
        suffix = ""
        if hidden_with_cells:
            one = len(hidden_with_cells) == 1
            suffix = (f" Its hidden {_plural(len(hidden_with_cells), 'sheet', 'sheets')} {', '.join(hidden_with_cells)} "
                      f"{'was' if one else 'were'} not read; unhide {'it' if one else 'them'} in Excel and save.")
        raise ExtractError(
            "xlsx_no_text", 422,
            f"{name} has no cell text MemDex can read (its visible sheets are empty, or hold only charts or pictures). "
            f"Put the data in cells on a visible sheet and add it again.{suffix}",
        )

    warns: list[dict] = []
    if hidden:
        one = len(hidden) == 1
        warns.append({
            "code": "xlsx_hidden_sheets", "status": 200,
            "message": f"{name}: hidden {_plural(len(hidden), 'sheet', 'sheets')} {', '.join(hidden)} "
                       f"{'was' if one else 'were'} not indexed; the other {len(text_sheets)} "
                       f"{_plural(len(text_sheets), 'sheet was', 'sheets were')}. Unhide {'it' if one else 'them'} "
                       f"in Excel and save, to make {'it' if one else 'them'} searchable.",
        })
    if n_uncalc:
        names = ", ".join(uncalculated)
        warns.append({
            "code": "xlsx_formulas_not_calculated", "status": 200,
            "message": f"{name}: {n_uncalc} {_plural(n_uncalc, 'formula cell', 'formula cells')} on "
                       f"{_plural(len(uncalculated), 'sheet', 'sheets')} {names} "
                       f"{'has' if n_uncalc == 1 else 'have'} no saved result and "
                       f"{'was' if n_uncalc == 1 else 'were'} not indexed; the rest of the workbook was. "
                       "Open it in Excel or LibreOffice and save it to include them.",
        })

    lines: list[str] = []
    sheets: list[Sheet] = []
    for n in range(1, total + 1):
        sname = sheetnames[n - 1]
        if kinds.get(n) != "text":
            sheets.append(Sheet(n, sname, kinds.get(n, "empty"), 0, 0))
            continue
        if lines:
            lines.append("")
        start = len(lines) + 1
        lines.append(f"[{sheet_label(n, total, sname)}]")
        rows = sheet_rows[n]
        h = _find_header(rows)
        header = rows[h][1] if h >= 0 else None
        for i, (r, cells, _) in enumerate(rows):
            if h >= 0 and i == h:
                lines.append(_row_line(r, cells, None, is_header=True))
            else:
                lines.append(_row_line(r, cells, header if h >= 0 and i > h else None))
        sheets.append(Sheet(n, sname, "text", start, len(lines)))
    return Document(text="\n".join(lines), sheets=tuple(sheets), sheet_count=total, warnings=tuple(warns))
