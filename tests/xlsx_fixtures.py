"""Workbooks built in the test, with openpyxl, so no binary fixture is committed and no test is skipped.

There is deliberately no `pytest.importorskip("openpyxl")` anywhere: openpyxl is a pinned requirement, and a
suite that skips itself when it is missing would pass while proving nothing (the PDF suite's rule, 4.8 D20).
"""

from __future__ import annotations

import io
import zipfile

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference

CFB_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
# A stub, not a real encrypted file: making one needs Excel. It has what the detector reads (the OLE2 magic
# and an EncryptionInfo stream name), and the QA request asks ASOH to try a genuine one.
ENCRYPTED_STUB = CFB_MAGIC + b"\x00" * 504 + "EncryptionInfo".encode("utf-16-le") + "EncryptedPackage".encode("utf-16-le")
XLS_STUB = CFB_MAGIC + b"\x00" * 504 + "Workbook".encode("utf-16-le")
NOT_A_ZIP = b"this is plainly not a workbook, just some text"


def workbook(
    sheets: list[tuple[str, list[list]]],
    hidden: tuple[str, ...] = (),
    very_hidden: tuple[str, ...] = (),
    merged: dict[str, str] | None = None,
    chartsheet: str | None = None,
    protect: bool = False,
    validation: bool = False,
) -> bytes:
    """One sheet per (name, rows). `merged` maps a sheet name to a range such as "A1:C1"."""
    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets:
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
        if name in hidden:
            ws.sheet_state = "hidden"
        if name in very_hidden:
            ws.sheet_state = "veryHidden"
        if merged and name in merged:
            ws.merge_cells(merged[name])
        if protect:
            ws.protection.sheet = True
        if validation:
            from openpyxl.worksheet.datavalidation import DataValidation

            dv = DataValidation(type="list", formula1='"a,b,c"')
            ws.add_data_validation(dv)
            dv.add("A2")
    if chartsheet:
        cs = wb.create_chartsheet(chartsheet)
        chart = BarChart()
        src = wb[sheets[0][0]]
        chart.add_data(Reference(src, min_col=1, min_row=1, max_row=2), titles_from_data=True)
        cs.add_chart(chart)
    if protect:
        wb.security.lockStructure = True
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def cached_formula_xlsx() -> bytes:
    """Sheet `S` with A1 = 1, A2 = 2 and A3 = `=A1+A2` carrying a cached result of 3, as Excel saves it.
    openpyxl cannot write cached results, so the sheet XML is rewritten inside the zip."""
    src = workbook([("S", [[1], [2], ["=A1+A2"]])])
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(src)) as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                text = data.decode("utf-8")
                assert "<f>A1+A2</f><v></v>" in text or "<f>A1+A2</f><v />" in text or "<f>A1+A2</f>" in text
                text = text.replace("<f>A1+A2</f><v></v>", "<f>A1+A2</f><v>3</v>").replace("<f>A1+A2</f><v />", "<f>A1+A2</f><v>3</v>")
                if "<v>3</v>" not in text:
                    text = text.replace("<f>A1+A2</f>", "<f>A1+A2</f><v>3</v>")
                data = text.encode("utf-8")
            zout.writestr(item, data)
    return out.getvalue()


def zip_without_workbook() -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("hello.txt", "a zip, but not a workbook")
    return out.getvalue()


BUDGET = [
    ["Household budget 2026"],
    [],
    ["Item", "Jan", "Feb"],
    ["Rent", 1200, 1200],
    ["Utilities", 85.5, 90],
]
