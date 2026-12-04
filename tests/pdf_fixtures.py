"""PDFs built in the test, with PyMuPDF, so no binary fixture is committed and no test is skipped.

There is deliberately no `pytest.importorskip("pymupdf")` anywhere: PyMuPDF is a pinned requirement, and a
suite that skips itself when it is missing would pass while proving nothing (runbook 4.8 D20).
"""

from __future__ import annotations

import pymupdf

SENTENCE = "ferries leave the harbour at nine and the tide tables are posted by the dock"


def _page_text(label: str) -> str:
    return f"{label} {SENTENCE}"


def text_pdf(pages: list[str | None], encryption: dict | None = None) -> bytes:
    """One page per entry. A string is the page's text (long enough to count as a text page); None is a
    scanned page: no text, one image covering the whole page."""
    doc = pymupdf.open()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 60))
    pix.clear_with(200)
    for body in pages:
        page = doc.new_page()
        if body is None:
            page.insert_image(page.rect, pixmap=pix)
        else:
            y = 72
            for para in body.split("\n\n"):
                page.insert_text((72, y), para)
                y += 40
    return doc.tobytes(**(encryption or {}))


def blank_pdf(n: int = 2) -> bytes:
    doc = pymupdf.open()
    for _ in range(n):
        doc.new_page()
    return doc.tobytes()


def locked_pdf(user_pw: str = "u") -> bytes:
    """AES-256. With a user password it cannot be opened; with only an owner password (user_pw='') it can."""
    return text_pdf(
        [_page_text("secret")],
        encryption={"encryption": pymupdf.PDF_ENCRYPT_AES_256, "user_pw": user_pw, "owner_pw": "owner"},
    )


ZERO_PAGES = (
    b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[]/Count 0>>endobj\ntrailer<</Root 1 0 R/Size 3>>\n%%EOF\n"
)


def good(label: str = "alpha") -> str:
    return _page_text(label)
