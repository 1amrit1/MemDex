"""Read a file into text MemDex can chunk: plain text as-is, a PDF through PyMuPDF, a workbook through
`memdex/extract_xlsx.py` (which shares this module's types and error classes), a Word .docx through
`memdex/extract_docx.py` (standard library only).

This is the only module that imports PyMuPDF, and it does so lazily, so every other module (and every
test that never opens a PDF) imports fine on a machine where PyMuPDF is missing. `pdf_available()` is the
check ingest runs BEFORE it wipes the index: a half-built index is the worst outcome of a missing package.

`read_document` is the one reader for ingest, `outline` and `show`. Sharing it is what keeps the three
agreeing on the same line numbers and the same content hash. (It also ends a mismatch that predates PDFs:
ingest read `utf-8-sig` and `show` read `utf-8`, so a file with a BOM could never compare equal.)

Extracted PDF text is laid out as pages joined by a blank line, each opened by `[page N of M]`, with the
page's text blocks separated by a blank line. Only text pages are written; a skipped page keeps its number,
so "page 7 of 15" always means the 7th page of the PDF. Blank lines inside a block are dropped and every
line is guaranteed free of characters `str.splitlines` would split on, because the chunker and `show` both
count lines with it - a stray form feed in a PDF would otherwise shift every line number after it.

Failures are `ExtractError`s carrying the HTTP status and the message the user is shown (runbook 4.8 D16).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

# Thresholds measured on the real corpus (runbook 4.8 D4): its sparsest text page holds 47 non-whitespace
# characters, so 20 separates "has text" from "is an image or blank" with room to spare.
MIN_PAGE_CHARS = 20
SCANNED_IMAGE_COVER = 0.5  # a page with no text and images over at least this share of it is a scan
GARBLED_RATIO = 0.10  # share of a page's characters that are U+FFFD / private-use / control
MAX_SCANNED_SHARE = 0.5  # more than this share of pages scanned, garbled, or both together rejects the whole file
MAX_PDF_PAGES = 500  # 500 pages is about 1,600 chunks, 65% of the index at the time this was set
MAX_PDF_BYTES = 50 * 1024 * 1024

PDF_SUPPORT_MESSAGE = (
    "PDF support is not installed in this copy of MemDex (the PyMuPDF package is missing), so PDFs cannot "
    "be read. Reinstall MemDex with its requirements: venv\\Scripts\\pip install -r requirements.txt"
)


def internal_message(name: str, exc: BaseException) -> str:
    """The D16 `<kind>_internal` text, shared by upload, ingest and `show`/`outline`, for every extractor."""
    return (
        f"MemDex could not read {name} because of an internal error ({type(exc).__name__}: {exc}). "
        "This is a MemDex fault, not a problem with your file."
    )


pdf_internal_message = internal_message  # the name the PDF code and its tests already use


def kind_of(path: "str | Path") -> str:
    """Which reader a file needs, by lower-cased suffix: "pdf" | "xlsx" | "docx" | "text". The one dispatch every
    caller shares, so ingest, upload and `show` cannot disagree about what counts as a binary type."""
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix == ".xlsx":
        return "xlsx"
    if suffix == ".docx":
        return "docx"
    return "text"


class ExtractError(Exception):
    """A file that cannot be indexed, with the status and message to show for it."""

    def __init__(self, code: str, status: int, message: str) -> None:
        super().__init__(message)
        self.code, self.status, self.message = code, status, message


class ExtractorMissing(RuntimeError):
    """A reader's third-party package is not importable. Server side (503): the user's file is fine.
    One base for every extractor, so each catch site (ingest, upload, `show`, the CLI) names this one class
    and a new file type adds no new `except`."""

    code = "extractor_missing"


class PdfSupportMissing(ExtractorMissing):
    """PyMuPDF is not importable."""

    code = "pdf_support_missing"

    def __init__(self, message: str = PDF_SUPPORT_MESSAGE) -> None:
        super().__init__(message)


@dataclass(frozen=True)
class Page:
    number: int  # 1-based, as printed in the PDF
    kind: str  # "text" | "scanned" | "blank" | "garbled"
    start_line: int  # the `[page N of M]` line; 0 for a page that was not written
    end_line: int  # last line of the page's text; 0 for a page that was not written


@dataclass(frozen=True)
class Sheet:
    number: int  # 1-based tab order, hidden and chart sheets counted
    name: str
    kind: str  # "text" | "empty" | "hidden" | "chart"
    start_line: int  # the `[sheet N of M: name]` line; 0 for a sheet that was not written
    end_line: int  # last row line of the sheet; 0 for a sheet that was not written


@dataclass(frozen=True)
class WordBlock:
    kind: str  # "heading" | "para" | "table"
    level: int  # heading level 1-9; 0 for anything else
    title: str  # the heading's text; "" for anything else
    start_line: int  # 1-based, inclusive, on the extracted text's `splitlines`
    end_line: int


@dataclass(frozen=True)
class Document:
    text: str
    pages: tuple[Page, ...] = ()  # empty for plain text
    page_count: int = 0  # pages in the PDF, 0 for plain text
    repaired: bool = False
    warnings: tuple[dict, ...] = field(default_factory=tuple)  # [{code, status, message}], file still indexed
    sheets: tuple[Sheet, ...] = ()  # empty unless a workbook
    sheet_count: int = 0  # sheets in the workbook, 0 for anything else
    blocks: tuple[WordBlock, ...] = ()  # empty unless a Word document

    @property
    def is_pdf(self) -> bool:
        return self.page_count > 0

    @property
    def is_xlsx(self) -> bool:
        return self.sheet_count > 0

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def extractor_version(kind: str = "pdf") -> str:
    """Stored on each PDF / workbook chunk, so an upgrade of the reader re-embeds only those files."""
    package, label = ("openpyxl", "openpyxl") if kind == "xlsx" else ("pymupdf", "pymupdf")
    try:
        return f"{label} " + importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return f"{label} ?"


def pdf_available() -> bool:
    try:
        import pymupdf  # noqa: F401
    except ImportError:
        return False
    return True


def missing_support(names: "list[str]") -> "ExtractorMissing | None":
    """The first reader these file names need that is not installed, or None. The upload preflight uses it to
    refuse a request BEFORE anything is written (a package missing is server side, so the whole request is 503)."""
    from memdex import extract_xlsx  # lazy: extract_xlsx imports this module

    kinds = {kind_of(n) for n in names}
    if "pdf" in kinds and not pdf_available():
        return PdfSupportMissing()
    if "xlsx" in kinds and not extract_xlsx.xlsx_available():
        return extract_xlsx.XlsxSupportMissing()
    return None


def page_ranges(nums: list[int]) -> str:
    """[4, 7, 8, 9] -> '4, 7-9'."""
    out: list[str] = []
    run: list[int] = []
    for n in sorted(set(nums)):
        if run and n == run[-1] + 1:
            run.append(n)
            continue
        if run:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [n]
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ", ".join(out)


def garbled_ratio(text: str) -> float:
    """Share of the non-whitespace characters that are U+FFFD, private-use or control: what a font with no
    character map produces. 0.0 for an empty string."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    bad = sum(1 for c in chars if c == "�" or unicodedata.category(c) in ("Co", "Cc"))
    return bad / len(chars)


def _plural(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


def _page_lines(blocks: list) -> list[list[str]]:
    """PyMuPDF text blocks -> blocks of clean lines (no blank lines, nothing `splitlines` would split on)."""
    out: list[list[str]] = []
    for b in blocks:
        if len(b) > 6 and b[6] != 0:  # 0 = text block; 1 = image block
            continue
        lines = [ln.strip() for ln in str(b[4]).replace("\x00", "").splitlines()]
        lines = [ln for ln in lines if ln]
        if lines:
            out.append(lines)
    return out


def _image_cover(page) -> float:
    """Share of the page covered by images (overlaps counted twice, then capped at 1)."""
    import pymupdf

    area = abs(page.rect.width * page.rect.height) or 1.0
    covered = 0.0
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & page.rect
        if not r.is_empty:
            covered += abs(r.width * r.height)
    return min(1.0, covered / area)


def extract_pdf(data: "bytes | Path", name: str) -> Document:
    """Extract a PDF. `data` is the file's bytes (an upload, checked before it is written) or its path."""
    try:
        import pymupdf
    except ImportError:
        raise PdfSupportMissing() from None

    size = len(data) if isinstance(data, (bytes, bytearray)) else Path(data).stat().st_size
    if size > MAX_PDF_BYTES:
        raise ExtractError(
            "pdf_too_large", 413,
            f"{name} is {size / (1024 * 1024):.0f} MB; MemDex reads PDFs up to {MAX_PDF_BYTES // (1024 * 1024)} MB. "
            "Split it into smaller files and add those.",
        )
    corrupt = ExtractError(
        "pdf_corrupt", 422,
        f"{name} is damaged or is not a real PDF, so MemDex cannot read it. Download or export it again and add the new copy.",
    )
    try:
        if isinstance(data, (bytes, bytearray)):
            doc = pymupdf.open(stream=bytes(data), filetype="pdf")
        else:
            doc = pymupdf.open(str(data))
    except Exception:  # noqa: BLE001 - whatever PyMuPDF raises at open time, the file is what is wrong
        raise corrupt from None
    try:
        if doc.needs_pass:
            raise ExtractError(
                "pdf_encrypted", 422,
                f"{name} is password-protected, so MemDex cannot read it. Open it with the password, save an unprotected copy, and add that.",
            )
        n = doc.page_count
        if n == 0:
            raise ExtractError("pdf_no_pages", 422, f"{name} has no pages. Export it again and add the new copy.")
        if n > MAX_PDF_PAGES:
            raise ExtractError(
                "pdf_too_many_pages", 413,
                f"{name} has {n:,} pages; MemDex reads PDFs up to {MAX_PDF_PAGES} pages. Split it into parts and add those.",
            )
        repaired = bool(getattr(doc, "is_repaired", False))

        kinds: dict[int, str] = {}
        page_blocks: dict[int, list[list[str]]] = {}
        for i in range(n):
            page = doc[i]
            blocks = _page_lines(page.get_text("blocks"))
            text = "\n".join("\n".join(b) for b in blocks)
            if sum(1 for c in text if not c.isspace()) >= MIN_PAGE_CHARS:
                kinds[i + 1] = "garbled" if garbled_ratio(text) > GARBLED_RATIO else "text"
                page_blocks[i + 1] = blocks
            else:
                kinds[i + 1] = "scanned" if _image_cover(page) >= SCANNED_IMAGE_COVER else "blank"
    finally:
        doc.close()

    return _assemble(name, n, kinds, page_blocks, repaired)


def _assemble(name: str, n: int, kinds: dict[int, str], page_blocks: dict[int, list[list[str]]], repaired: bool) -> Document:
    scanned = [p for p, k in kinds.items() if k == "scanned"]
    garbled = [p for p, k in kinds.items() if k == "garbled"]
    text_pages = [p for p, k in kinds.items() if k == "text"]

    if not text_pages:
        if scanned:
            raise ExtractError(
                "pdf_image_only", 422,
                f"{name} has no text layer: its {len(scanned)} {_plural(len(scanned), 'page is an image', 'pages are images')} "
                "(a scanned or image-only PDF), and MemDex has no OCR. Run OCR on it, or export a text PDF, and add it again.",
            )
        if garbled:
            raise _garbled(name)
        raise ExtractError(
            "pdf_no_text", 422,
            f"{name} has no text MemDex can read (its pages are blank or drawings only). Export a version with text, or run OCR on it.",
        )
    if len(scanned) / n > MAX_SCANNED_SHARE:
        raise ExtractError(
            "pdf_mostly_scanned", 422,
            f"{name}: {len(scanned)} of {n} pages are images only (scanned), so MemDex did not index it. "
            "Run OCR on the file, or export a text PDF, and add it again.",
        )
    if len(garbled) / n > MAX_SCANNED_SHARE:
        raise _garbled(name)
    # Scanned and garbled pages are both pages MemDex cannot read, so they share one limit (runbook 4.9 D1,
    # ASOH G-001): 3 scanned + 3 garbled of 10 pages is refused. The single-cause checks above run first,
    # so their own messages are unchanged whenever one cause alone is enough.
    if (len(scanned) + len(garbled)) / n > MAX_SCANNED_SHARE:
        raise ExtractError(
            "pdf_mostly_unreadable", 422,
            f"{name}: {len(scanned)} of {n} pages {_plural(len(scanned), 'is an image', 'are images')} only (scanned) "
            f"and {len(garbled)} {_plural(len(garbled), 'has', 'have')} a text layer MemDex cannot decode, "
            "so MemDex did not index it. Run OCR on the file, or export a text PDF, and add it again.",
        )

    blank = [p for p, k in kinds.items() if k == "blank"]
    # The "other N pages" count excludes blank pages, so when there are any, say so and the numbers add up.
    blank_note = f"; {len(blank)} {_plural(len(blank), 'page is', 'pages are')} blank" if blank else ""
    warnings: list[dict] = []
    if scanned:
        one = len(scanned) == 1
        warnings.append({
            "code": "pdf_partly_scanned", "status": 200,
            "message": f"{name}: {_plural(len(scanned), 'page', 'pages')} {page_ranges(scanned)} of {n} "
                       f"{'is an image only' if one else 'are images only'} (scanned) and {'was' if one else 'were'} not indexed; "
                       f"the other {len(text_pages)} {_plural(len(text_pages), 'page was', 'pages were')}{blank_note}. "
                       "Run OCR on the file to make those pages searchable.",
        })
    if garbled:
        warnings.append({
            "code": "pdf_partly_garbled", "status": 200,
            "message": f"{name}: {_plural(len(garbled), 'page', 'pages')} {page_ranges(garbled)} of {n} {'has' if len(garbled) == 1 else 'have'} a text layer "
                       f"MemDex cannot decode and {'was' if len(garbled) == 1 else 'were'} not indexed; "
                       f"the other {len(text_pages)} {_plural(len(text_pages), 'page was', 'pages were')}{blank_note}. Run OCR on the file to make those pages searchable.",
        })
    if repaired:
        warnings.append({
            "code": "pdf_repaired", "status": 200,
            "message": f"{name} was damaged; MemDex repaired it in memory and indexed the {len(text_pages)} "
                       f"{_plural(len(text_pages), 'page', 'pages')} it could read. Export it again to be sure nothing is missing.",
        })

    lines: list[str] = []
    pages: list[Page] = []
    for p in range(1, n + 1):
        if kinds[p] != "text":
            pages.append(Page(p, kinds[p], 0, 0))
            continue
        if lines:
            lines.append("")
        start = len(lines) + 1
        lines.append(f"[page {p} of {n}]")
        for k, block in enumerate(page_blocks[p]):
            if k:
                lines.append("")
            lines.extend(block)
        pages.append(Page(p, "text", start, len(lines)))
    return Document(text="\n".join(lines), pages=tuple(pages), page_count=n, repaired=repaired, warnings=tuple(warnings))


def _garbled(name: str) -> ExtractError:
    return ExtractError(
        "pdf_garbled", 422,
        f"{name} has a text layer MemDex cannot decode (its fonts carry no character map), so indexing it would store garbage. "
        "Run OCR on it, or export it again as a text PDF.",
    )


def read_document(path: Path) -> Document:
    """Plain text (md, txt), a PDF, an .xlsx workbook or a .docx document, by extension. Raises OSError, ExtractError or ExtractorMissing."""
    path = Path(path)
    kind = kind_of(path)
    if kind == "pdf":
        return extract_pdf(path, path.name)
    if kind == "xlsx":
        from memdex.extract_xlsx import extract_xlsx  # lazy: the module imports this one

        return extract_xlsx(path, path.name)
    if kind == "docx":
        from memdex.extract_docx import extract_docx  # lazy: the module imports this one

        return extract_docx(path, path.name)
    return Document(text=path.read_text(encoding="utf-8-sig", errors="replace"))
