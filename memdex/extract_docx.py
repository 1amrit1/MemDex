"""Read a Word .docx document into text MemDex can chunk, with the standard library alone (Milestone 7, Word).

A .docx is a zip of XML parts, so `zipfile` and `xml.etree.ElementTree` are enough and no package is added
(ASOH, G-012 item 1). This module imports nothing outside the standard library and MemDex itself, so unlike PDF
and Excel there is no "support missing" case and no pre-ingest availability check.

Word text is never parsed as Markdown. A heading `Learn C#` would lose its `#`, and a body line that starts
with `# ` would become a heading and re-root every citation under it. Headings come from Word's own structure
instead: the paragraph's outline level, or the heading style it uses (a style's own outline level, or its
name `Heading N`, followed down its `basedOn` chain). Style NAMES count as well as outline levels because the
corpus's Word files carry no outline level at all, only `Heading 1` / `heading 1` style names. The extractor
returns one `WordBlock` per heading, paragraph or table with its line range in the extracted text, and
`chunker.chunk_word` builds sections from those, so a Word hit is cited like a Markdown one:
`notes.docx > Heading 1 > Heading 2`, `lines a-b`. A .docx stores no page numbers (Word lays pages out when it
opens the file), so there are none to cite.

What is read, in document order: paragraphs (runs, hyperlinks, fields' shown text, content controls, math),
tables (one line per row, `| a | b |`), list items (`- ` or `1. `), text boxes (once, from the copy Word writes
for current readers and not from its `mc:Fallback` twin), and footnotes and endnotes (at the end, under
`Footnotes` / `Endnotes`). Tracked changes are read as if accepted: inserted text is kept, deleted text left
out, and one warning says so. Not indexed, and not warned about: comments, headers, footers, images, embedded
objects, charts and SmartArt.

Failures are `ExtractError`s carrying the HTTP status and the message the user is shown. Only the zip and XML
reading sits inside the `try` that means "the file is damaged"; the walker and the layout run outside it, so a
MemDex bug is reported as one (500) and never blamed on the user's file (the lesson of `extract_xlsx.py`).
"""

from __future__ import annotations

import io
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

from memdex.chunker import one_line
from memdex.extract import Document, ExtractError, WordBlock

MAX_DOCX_BYTES = 50 * 1024 * 1024  # resumes run 4.3 MB for 4 KB of text (embedded fonts), so this is generous
MAX_DOCX_XML_BYTES = 64 * 1024 * 1024  # declared uncompressed size of any ONE part read; also the zip-bomb stop
MAX_DOCX_CHARS = 800_000  # counted on the extracted text

_CFB_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # an OLE2 container: an encrypted .docx, or a real .doc

_W_NAMESPACES = (
    "http://schemas.openxmlformats.org/wordprocessingml/2006/main",  # transitional: what Word writes
    "http://purl.oclc.org/ooxml/wordprocessingml/main",  # strict
)
_MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
_MAIN_CONTENT_TYPES = (
    "wordprocessingml.document.main+xml",
    "wordprocessingml.template.main+xml",
    "ms-word.document.macroEnabled.main+xml",  # macros never run: only the XML is read
    "ms-word.template.macroEnabledTemplate.main+xml",
)

_HEADING_NAME = re.compile(r"^heading\s*([1-9])$", re.IGNORECASE)
_TOC_NAME = re.compile(r"^toc\s*\d", re.IGNORECASE)
# Elements whose children are paragraph content read in place.
_INLINE_WRAPPERS = frozenset({"hyperlink", "smartTag", "customXml", "fldSimple", "ins", "moveTo", "dir", "bdo"})
# Block-level wrappers `_through` looks into. Deleted content (`del`, `moveFrom`) is simply never yielded.
_BLOCK_WRAPPERS = frozenset({"customXml", "ins", "moveTo"})
_NOTE_SKIP_TYPES = {"separator", "continuationSeparator", "continuationNotice"}


def _plural(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


def _split(tag: object) -> tuple[str, str]:
    """'{ns}local' -> (ns, local); anything else (a comment or processing instruction) -> ('', '')."""
    if not isinstance(tag, str):
        return "", ""
    if tag.startswith("{"):
        ns, _, local = tag[1:].partition("}")
        return ns, local
    return "", tag


def _clean(text: str) -> str:
    """One line: every run of whitespace is one space, and nothing `str.splitlines` splits on survives (the
    chunker and `show` count lines with it, so one stray U+2028 would shift every line number after it)."""
    return one_line(re.sub(r"\s+", " ", text))


@dataclass
class _Item:
    kind: str  # "heading" | "para" | "table"
    level: int
    title: str
    lines: list[str]


def _corrupt(name: str) -> ExtractError:
    return ExtractError(
        "docx_corrupt", 422,
        f"{name} is damaged or is not a real Word .docx document, so MemDex cannot read it. "
        "Open it in Word and save it again, or export it again, and add the new copy.",
    )


def _too_big_part(name: str, size: int) -> ExtractError:
    mb = 1024 * 1024
    return ExtractError(
        "docx_too_large", 413,
        f"{name} unpacks to {-(-size // mb)} MB of document text and markup; MemDex reads up to "
        f"{MAX_DOCX_XML_BYTES // mb} MB. Split it into smaller documents and add those.",
    )


def _read_part(zf: zipfile.ZipFile, part: str, name: str) -> ET.Element:
    """One XML part. Its declared size is checked first; zipfile then stops at that size and fails the CRC if the
    part held more (the zip-bomb stop). A DOCTYPE is refused: Word never writes one, and entities need one."""
    info = zf.getinfo(part)  # KeyError when the part is missing
    if info.file_size > MAX_DOCX_XML_BYTES:
        raise _too_big_part(name, info.file_size)
    data = zf.read(info)
    if b"<!DOCTYPE" in data[:4096]:
        raise _corrupt(name)
    return ET.fromstring(data)


def _resolve(base_dir: str, target: str) -> str:
    return target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join(base_dir, target))


def _related(rels: ET.Element, base_dir: str) -> dict[str, str]:
    """Relationship Type's last path segment -> part name, for the internal relationships of one rels part."""
    out: dict[str, str] = {}
    for rel in rels.findall(f"{{{_REL_NS}}}Relationship"):
        if rel.get("TargetMode") == "External" or not rel.get("Target") or not rel.get("Type"):
            continue
        out.setdefault(rel.get("Type", "").rsplit("/", 1)[-1], _resolve(base_dir, rel.get("Target", "")))
    return out


def _load_parts(raw: bytes, name: str) -> dict[str, ET.Element | None]:
    """Everything that is zip or XML reading, and nothing else: the one place "damaged" is decided (D17)."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            content_types = _read_part(zf, "[Content_Types].xml", name)
            root_rels = _read_part(zf, "_rels/.rels", name)
            main_name = _related(root_rels, "").get("officeDocument")
            if not main_name:
                raise _corrupt(name)
            content_type = ""
            for node in content_types:
                _, local = _split(node.tag)
                if local == "Override" and node.get("PartName", "").lstrip("/") == main_name:
                    content_type = node.get("ContentType", "")
                    break
            else:
                ext = main_name.rsplit(".", 1)[-1].lower()
                for node in content_types:
                    if _split(node.tag)[1] == "Default" and node.get("Extension", "").lower() == ext:
                        content_type = node.get("ContentType", "")
            if not content_type.endswith(_MAIN_CONTENT_TYPES):
                raise _corrupt(name)
            main = _read_part(zf, main_name, name)
            ns, local = _split(main.tag)
            if ns not in _W_NAMESPACES or local != "document" or main.find(f"{{{ns}}}body") is None:
                raise _corrupt(name)
            base_dir = posixpath.dirname(main_name)
            rels_name = posixpath.join(base_dir, "_rels", posixpath.basename(main_name) + ".rels")
            related: dict[str, str] = {}
            if rels_name in zf.namelist():
                related = _related(_read_part(zf, rels_name, name), base_dir)
            parts: dict[str, ET.Element | None] = {"main": main}
            for kind in ("styles", "numbering", "footnotes", "endnotes"):
                part = related.get(kind)
                parts[kind] = _read_part(zf, part, name) if part and part in zf.namelist() else None  # absent is not corrupt
            return parts
    # RuntimeError: zipfile's "password required" for an encrypted entry. zlib.error: a damaged deflate stream.
    except (zipfile.BadZipFile, KeyError, ET.ParseError, ValueError, EOFError, NotImplementedError, RuntimeError,
            zlib.error, OSError):
        raise _corrupt(name) from None


def _styles(root: ET.Element | None, ns: str) -> dict[str, tuple[str, int | None, tuple[str, str] | None]]:
    """styleId -> (name, heading level 1-9 or None, (numId, ilvl) or None). The level is the first of the style,
    then its `basedOn` chain, to carry an outline level (9 means body text) or a name `heading N`. The list is
    resolved the same way, so "List Bullet" and "List Number" keep their markers. A cycle ends the walk."""
    if root is None:
        return {}
    w = f"{{{ns}}}"
    raw: dict[str, tuple[str, int | None, str, tuple[str, str] | None]] = {}
    for st in root.findall(f"{w}style"):
        sid = st.get(f"{w}styleId")
        if not sid:
            continue
        name_el, based_el = st.find(f"{w}name"), st.find(f"{w}basedOn")
        outline = None
        lvl = st.find(f"{w}pPr/{w}outlineLvl")
        if lvl is not None:
            outline = _int(lvl.get(f"{w}val"))
        numpr = st.find(f"{w}pPr/{w}numPr")
        listed = None
        if numpr is not None and numpr.find(f"{w}numId") is not None:
            ilvl = numpr.find(f"{w}ilvl")
            listed = (numpr.find(f"{w}numId").get(f"{w}val", ""), ilvl.get(f"{w}val", "0") if ilvl is not None else "0")
        raw[sid] = (
            name_el.get(f"{w}val", "") if name_el is not None else "",
            outline,
            based_el.get(f"{w}val", "") if based_el is not None else "",
            listed,
        )

    def level_of(sid: str) -> int | None:
        seen: set[str] = set()
        while sid and sid in raw and sid not in seen:
            seen.add(sid)
            name, outline, based, _ = raw[sid]
            if outline is not None:
                return outline + 1 if 0 <= outline <= 8 else None
            m = _HEADING_NAME.match(name.strip())
            if m:
                return int(m.group(1))
            sid = based
        return None

    def list_of(sid: str) -> tuple[str, str] | None:
        seen: set[str] = set()
        while sid and sid in raw and sid not in seen:
            seen.add(sid)
            if raw[sid][3] is not None:
                return raw[sid][3]
            sid = raw[sid][2]
        return None

    return {sid: (raw[sid][0], level_of(sid), list_of(sid)) for sid in raw}


def _int(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _numbering(root: ET.Element | None, ns: str) -> dict[tuple[str, str], str]:
    """(numId, ilvl) -> numFmt ("bullet", "decimal", ...), through each list's abstract definition."""
    if root is None:
        return {}
    w = f"{{{ns}}}"
    abstract: dict[str, dict[str, str]] = {}
    for an in root.findall(f"{w}abstractNum"):
        levels = {}
        for lvl in an.findall(f"{w}lvl"):
            fmt = lvl.find(f"{w}numFmt")
            levels[lvl.get(f"{w}ilvl", "0")] = fmt.get(f"{w}val", "") if fmt is not None else ""
        abstract[an.get(f"{w}abstractNumId", "")] = levels
    out: dict[tuple[str, str], str] = {}
    for num in root.findall(f"{w}num"):
        aid = num.find(f"{w}abstractNumId")
        if aid is None:
            continue
        for ilvl, fmt in abstract.get(aid.get(f"{w}val", ""), {}).items():
            out[(num.get(f"{w}numId", ""), ilvl)] = fmt
    return out


class _Walker:
    """The document body as `_Item`s. Runs outside the "damaged" try: a bug here is a 500, not a bad file."""

    def __init__(self, ns: str, styles: dict[str, tuple[str, int | None, tuple[str, str] | None]], numbering: dict[tuple[str, str], str]) -> None:
        self.ns = ns
        self.w = f"{{{ns}}}"
        self.styles = styles
        self.numbering = numbering
        self.counters: dict[str, list[int]] = {}
        self.images = 0
        self.altchunks = 0
        self._pending: list[ET.Element] = []  # text boxes found in the paragraph being read

    # ---- structure ------------------------------------------------------------------------------------

    def _through(self, parent: ET.Element):
        """Children of `parent`, looking into the wrappers that hold block content. Deleted content is skipped."""
        for el in parent:
            ns, local = _split(el.tag)
            if local == "sdt" and ns == self.ns:
                content = el.find(f"{self.w}sdtContent")
                if content is not None:
                    yield from self._through(content)
            elif local in _BLOCK_WRAPPERS and ns == self.ns:
                yield from self._through(el)
            elif local == "AlternateContent" and ns == _MC:
                choice = el.find(f"{{{_MC}}}Choice")
                if choice is not None:
                    yield from self._through(choice)
            else:
                yield el

    def blocks(self, parent: ET.Element, heading_ok: bool):
        for el in self._through(parent):
            ns, local = _split(el.tag)
            if ns != self.ns:
                continue
            if local == "p":
                yield from self._paragraph(el, heading_ok)
            elif local == "tbl":
                yield from self._table(el)
            elif local == "altChunk":
                self.altchunks += 1

    # ---- paragraph text -------------------------------------------------------------------------------

    def _collect(self, el: ET.Element, out: list[str]) -> None:
        for ch in el:
            ns, local = _split(ch.tag)
            if local == "r" and ns == self.ns:
                self._run(ch, out)
            elif local in _INLINE_WRAPPERS and ns == self.ns:
                self._collect(ch, out)
            elif local == "sdt" and ns == self.ns:
                content = ch.find(f"{self.w}sdtContent")
                if content is not None:
                    self._collect(content, out)
            elif local in ("oMath", "oMathPara") and ns.endswith("/math"):
                out.append("".join(t.text or "" for t in ch.iter() if _split(t.tag)[1] == "t" and _split(t.tag)[0].endswith("/math")))
            elif local == "AlternateContent" and ns == _MC:
                choice = ch.find(f"{{{_MC}}}Choice")
                if choice is not None:
                    self._collect(choice, out)
            elif local == "ruby" and ns == self.ns:
                base = ch.find(f"{self.w}rubyBase")  # the guide text (`rt`) is left out
                if base is not None:
                    self._collect(base, out)

    def _run(self, r: ET.Element, out: list[str]) -> None:
        rpr = r.find(f"{self.w}rPr")
        if rpr is not None:
            vanish = rpr.find(f"{self.w}vanish")
            if vanish is not None and vanish.get(f"{self.w}val", "true") not in ("0", "false", "off"):
                return
        self._run_children(r, out)

    def _run_children(self, r: ET.Element, out: list[str]) -> None:
        for ch in r:
            ns, local = _split(ch.tag)
            if ns == self.ns:
                if local == "t":
                    out.append(ch.text or "")
                elif local in ("tab", "ptab"):
                    out.append(" ")
                elif local in ("br", "cr"):
                    out.append("\n")
                elif local == "noBreakHyphen":
                    out.append("-")
                elif local in ("drawing", "pict", "object"):
                    boxes: list[ET.Element] = []
                    self._find_boxes(ch, boxes)
                    if boxes:
                        self._pending.extend(boxes)
                    else:
                        self.images += 1
                # softHyphen, sym, delText, instrText and every reference element add nothing
            elif local == "AlternateContent" and ns == _MC:
                choice = ch.find(f"{{{_MC}}}Choice")
                if choice is not None:
                    self._run_children(choice, out)

    def _find_boxes(self, el: ET.Element, found: list[ET.Element]) -> None:
        """Text boxes under a drawing, once each: `mc:Fallback` holds the same box again for old readers."""
        for ch in el:
            ns, local = _split(ch.tag)
            if ns == _MC and local == "Fallback":
                continue
            if local == "txbxContent":
                found.append(ch)
            else:
                self._find_boxes(ch, found)

    # ---- paragraphs, lists, tables --------------------------------------------------------------------

    def _heading_level(self, ppr: ET.Element | None) -> int | None:
        if ppr is None:
            return None
        direct = ppr.find(f"{self.w}outlineLvl")
        if direct is not None:
            lvl = _int(direct.get(f"{self.w}val"))
            if lvl is not None:
                return lvl + 1 if 0 <= lvl <= 8 else None
        style = ppr.find(f"{self.w}pStyle")
        sid = style.get(f"{self.w}val", "") if style is not None else ""
        if sid in self.styles:
            return self.styles[sid][1]
        m = _HEADING_NAME.match(sid)  # no styles part to look the id up in
        return int(m.group(1)) if m else None

    def _is_toc(self, ppr: ET.Element | None) -> bool:
        style = ppr.find(f"{self.w}pStyle") if ppr is not None else None
        if style is None:
            return False
        sid = style.get(f"{self.w}val", "")
        return bool(_TOC_NAME.match(self.styles.get(sid, (sid, None))[0]) or _TOC_NAME.match(sid))

    def _marker(self, ppr: ET.Element | None) -> str:
        """The list prefix of a paragraph: '' for none, `- ` for a bullet, `N. ` for a numbered item; two spaces
        of indent per level. Counters run per (list, level) and a shallower item restarts the deeper ones."""
        numpr = ppr.find(f"{self.w}numPr") if ppr is not None else None
        if numpr is not None:
            num, lvl = numpr.find(f"{self.w}numId"), numpr.find(f"{self.w}ilvl")
            num_id = num.get(f"{self.w}val", "") if num is not None else ""
            ilvl_raw = lvl.get(f"{self.w}val") if lvl is not None else None
        else:  # no direct list formatting: the paragraph style (or one it is based on) may carry the list
            style = ppr.find(f"{self.w}pStyle") if ppr is not None else None
            sid = style.get(f"{self.w}val", "") if style is not None else ""
            num_id, ilvl_raw = (self.styles.get(sid, ("", None, None))[2] or ("", None))
        if not num_id or num_id == "0":
            return ""
        ilvl = max(0, min(_int(ilvl_raw) or 0, 8))
        fmt = self.numbering.get((num_id, str(ilvl)), "bullet")
        indent = "  " * ilvl
        if fmt in ("bullet", "none", ""):
            return indent + "- "
        counts = self.counters.setdefault(num_id, [0] * 9)
        counts[ilvl] += 1
        for k in range(ilvl + 1, 9):
            counts[k] = 0
        return f"{indent}{counts[ilvl]}. "

    def _paragraph(self, p: ET.Element, heading_ok: bool):
        saved, self._pending = self._pending, []
        try:
            ppr = p.find(f"{self.w}pPr")
            out: list[str] = []
            self._collect(p, out)
            pending = self._pending
        finally:
            self._pending = saved
        if not self._is_toc(ppr):
            parts = [c for c in (_clean(x) for x in "".join(out).split("\n")) if c]
            level = self._heading_level(ppr) if heading_ok else None
            if parts and level:
                title = " ".join(parts)
                yield _Item("heading", level, title, ["#" * min(level, 6) + " " + title])
            elif parts:
                marker = self._marker(ppr)
                lines = [marker + parts[0]] + [" " * len(marker) + x for x in parts[1:]]
                yield _Item("para", 0, "", lines)
        for box in pending:
            yield from self.blocks(box, False)

    def _cell_text(self, tc: ET.Element) -> str:
        tcpr = tc.find(f"{self.w}tcPr")
        merge = tcpr.find(f"{self.w}vMerge") if tcpr is not None else None
        if merge is not None and merge.get(f"{self.w}val", "continue") != "restart":
            return ""  # the continuation of a cell merged downwards repeats nothing
        items = list(self.blocks(tc, False))  # a nested table is flattened into the cell's text
        return _clean(" ".join(" ".join(i.lines) for i in items)).replace("|", "\\|")

    def _table(self, tbl: ET.Element):
        rows = [tr for tr in self._through(tbl) if _split(tr.tag) == (self.ns, "tr")]
        cells_by_row = [[tc for tc in self._through(tr) if _split(tc.tag) == (self.ns, "tc")] for tr in rows]
        if len(rows) == 1 and len(cells_by_row[0]) == 1:
            yield from self.blocks(cells_by_row[0][0], False)  # a 1x1 table is a framed paragraph
            return
        lines = []
        for cells in cells_by_row:
            texts = [self._cell_text(tc) for tc in cells]  # gridSpan: the merged cell is written once
            if any(texts):
                lines.append("| " + " | ".join(texts) + " |")
        if lines:
            yield _Item("table", 0, "", lines)

    # ---- notes ----------------------------------------------------------------------------------------

    def notes(self, root: ET.Element | None, tag: str) -> list[str]:
        """`[n] text` for each footnote or endnote that holds text; separators are not notes."""
        out: list[str] = []
        if root is None:
            return out
        for note in root.findall(f"{self.w}{tag}"):
            if note.get(f"{self.w}type") in _NOTE_SKIP_TYPES:
                continue
            text = _clean(" ".join(" ".join(i.lines) for i in self.blocks(note, False)))
            if text:
                out.append(f"[{note.get(f'{self.w}id', '?')}] {text}")
        return out


def _count_tracked(roots: list[ET.Element | None], ns: str) -> int:
    n = 0
    for root in roots:
        if root is None:
            continue
        for tag in ("ins", "del", "moveFrom", "moveTo"):
            n += sum(1 for _ in root.iter(f"{{{ns}}}{tag}"))
    return n


def extract_docx(data: "bytes | Path", name: str) -> Document:
    """Extract a Word document. `data` is the file's bytes (an upload, checked before it is written) or its path."""
    mb = 1024 * 1024  # sizes are quoted rounded UP, so a file just over the limit never reads "at" it (ASOH's review)
    size = len(data) if isinstance(data, (bytes, bytearray)) else Path(data).stat().st_size
    if size > MAX_DOCX_BYTES:
        raise ExtractError(
            "docx_too_large", 413,
            f"{name} is {-(-size // mb)} MB; MemDex reads Word documents up to {MAX_DOCX_BYTES // mb} MB. "
            "Remove large pictures, or split it into smaller documents, and add those.",
        )
    raw = bytes(data) if isinstance(data, (bytes, bytearray)) else Path(data).read_bytes()

    if raw.startswith(_CFB_MAGIC):
        # An encrypted .docx is not a zip but an OLE2 container holding EncryptionInfo and EncryptedPackage
        # streams; any other OLE2 file is a real Word 97-2003 .doc under the wrong name.
        if "EncryptionInfo".encode("utf-16-le") in raw or "EncryptedPackage".encode("utf-16-le") in raw:
            raise ExtractError(
                "docx_encrypted", 422,
                f"{name} is password-protected (encrypted), so MemDex cannot read it. Open it in Word with the "
                "password, remove the password (File > Info > Protect Document), save it, and add that copy.",
            )
        if "WordDocument".encode("utf-16-le") in raw:
            raise ExtractError(
                "docx_legacy", 422,
                f"{name} is really an older Word 97-2003 file with a .docx name, so MemDex cannot read it. "
                "Open it in Word, use Save As > Word Document (.docx), and add that.",
            )
        raise _corrupt(name)

    parts = _load_parts(raw, name)  # the only call that can say "damaged"

    main = parts["main"]
    ns = _split(main.tag)[0]
    walker = _Walker(ns, _styles(parts["styles"], ns), _numbering(parts["numbering"], ns))
    body = main.find(f"{{{ns}}}body")
    items = list(walker.blocks(body, True))
    for tag, label, root in (("footnote", "Footnotes", parts["footnotes"]), ("endnote", "Endnotes", parts["endnotes"])):
        notes = walker.notes(root, tag)
        if notes:
            items.append(_Item("heading", 1, label, [f"# {label}"]))
            items.extend(_Item("para", 0, "", [n]) for n in notes)
    tracked = _count_tracked([main, parts["footnotes"], parts["endnotes"]], ns)
    return _assemble(name, items, walker.images, tracked, walker.altchunks)


def _assemble(name: str, items: list[_Item], n_images: int, n_tracked: int, n_altchunk: int) -> Document:
    lines: list[str] = []
    blocks: list[WordBlock] = []
    for item in items:
        if not item.lines:
            continue
        if lines:
            lines.append("")
        start = len(lines) + 1
        lines.extend(item.lines)
        blocks.append(WordBlock(item.kind, item.level if item.kind == "heading" else 0, item.title, start, len(lines)))
    text = "\n".join(lines)

    if len(text) > MAX_DOCX_CHARS:
        raise ExtractError(
            "docx_too_long", 413,
            f"{name} holds {len(text):,} characters of text; MemDex reads Word documents up to {MAX_DOCX_CHARS:,}. "
            "Split it into parts and add those.",
        )
    if not text:
        if n_images:
            raise ExtractError(
                "docx_image_only", 422,
                f"{name} has no text MemDex can read: it holds only {_plural(n_images, 'an image', 'images')} ({n_images}), "
                "and MemDex has no OCR. Add the text itself, or run OCR on the images, and add it again.",
            )
        if n_altchunk:
            raise ExtractError(
                "docx_altchunk_only", 422,
                f"{name} holds only content imported from another format ({n_altchunk} "
                f"{_plural(n_altchunk, 'piece', 'pieces')}), which MemDex cannot read, so it has no text MemDex can read. "
                "Open it in Word, save it again, and add the new copy.",
            )
        raise ExtractError(
            "docx_no_text", 422,
            f"{name} has no text MemDex can read. Add some text in Word, save it, and add it again.",
        )

    warns: list[dict] = []
    if n_tracked:
        warns.append({
            "code": "docx_tracked_changes", "status": 200,
            "message": f"{name} has tracked changes that are not accepted yet; MemDex indexed it as if all of them were "
                       "accepted (deleted text left out). Accept or reject the changes in Word and add it again if that "
                       "is not what you mean.",
        })
    if n_altchunk:
        warns.append({
            "code": "docx_altchunk", "status": 200,
            "message": f"{name} contains {n_altchunk} {_plural(n_altchunk, 'piece', 'pieces')} of content imported from "
                       "another format, which MemDex cannot read; the rest was indexed. Open it in Word, save it again, "
                       "and add the new copy.",
        })
    return Document(text=text, blocks=tuple(blocks), warnings=tuple(warns))
