"""Heading-aware Markdown chunking.

A file is split into sections at H1-H3 headings. Each section is packed into chunks of at most
`max_chars`, cutting only between blocks (paragraphs, tables, fenced code), so a table or code
block is never split unless that one block alone is larger than `max_chars`. A Word document is chunked by
`chunk_word` from the heading structure its extractor found, with the same H1-H3 rule.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
# A fence line, split into indent + the whole run of backticks/tildes + the info string. Getting any part
# of the CommonMark close rule wrong lets a fence end early, and every line of code after it is then read
# as Markdown - which is how a shell comment becomes an H1 and silently re-roots every citation below it
# (LIVE READ 2026-10-20: with a fixed 3-character marker, 16 chunks of ASOH's CLAUDE.md carried a heading
# path rooted at "# 2. confirm - must print the project path"). `_opens` and `_closes` carry the rules.
FENCE = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")
SECTION_LEVEL = 3  # H1-H3 start a new section; H4+ stay inside their parent section
DATE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
SUPERSEDED = re.compile(r"\bSUPERSEDED\b")


@dataclass(frozen=True)
class Chunk:
    text: str  # heading path + section content — this is what gets embedded and returned
    heading_path: str
    start_line: int  # 1-based, inclusive
    end_line: int
    page: int = 0  # PDF page the chunk came from; 0 for Markdown and text, which have no pages
    sheet: int = 0  # workbook sheet (tab order) the chunk came from; 0 for everything but .xlsx
    row_start: int = 0  # first and last spreadsheet row the chunk holds; 0 for everything but .xlsx
    row_end: int = 0


@dataclass
class _Block:
    lines: list[str]
    start: int  # 1-based
    end: int

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def doc_date(text: str) -> str:
    """The first ISO date in the first 5 lines (the byline convention), or ''."""
    for line in text.splitlines()[:5]:
        m = DATE.search(line)
        if m:
            return m.group(1)
    return ""


def is_superseded(text: str) -> bool:
    """True when the header (first 10 lines) carries an upper-case SUPERSEDED marker."""
    return any(SUPERSEDED.search(line) for line in text.splitlines()[:10])


def _opens(line: str) -> tuple[str, str] | None:
    """(indent, marker) when the line opens a fenced code block, else None."""
    m = FENCE.match(line)
    if not m:
        return None
    indent, marker, info = m.groups()
    if marker[0] == "`" and "`" in info:
        return None  # a backtick fence's info string may not contain a backtick, so this is not a fence
    return indent, marker


def _closes(line: str, indent: str, marker: str) -> bool:
    """CommonMark's three conditions for closing the fence opened by (indent, marker)."""
    m = FENCE.match(line)
    if not m:
        return False
    c_indent, c_marker, c_info = m.groups()
    return (
        c_marker[0] == marker[0]  # same character ...
        and len(c_marker) >= len(marker)  # ... repeated at least as many times ...
        and not c_info.strip()  # ... with nothing after it (a closing fence carries no info string) ...
        and len(c_indent) - len(indent) <= 3  # ... indented no more than 3 further than the opener
    )


def _blocks(lines: list[str]) -> list[tuple[int, str, _Block]]:
    """Group lines into (heading_level, heading_title, block); level 0 means a content block."""
    out: list[tuple[int, str, _Block]] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if not line.strip() or line.strip() == "---":
            i += 1
            continue
        opened = _opens(line)
        if opened:
            indent, marker = opened
            j = i + 1
            while j < n and not _closes(lines[j], indent, marker):
                j += 1
            j = min(j, n - 1)
            # A fence is the one block that may hold blank lines, so end_line is pulled back to the last
            # line with content: the text is unchanged, the reported range just stops pointing at a blank.
            end = j
            while end > i and not lines[end].strip():
                end -= 1
            out.append((0, "", _Block(lines[i : j + 1], i + 1, end + 1)))
            i = j + 1
            continue
        h = HEADING.match(line)
        if h:
            level = len(h.group(1))
            out.append((level, h.group(2), _Block([line], i + 1, i + 1)))
            i += 1
            continue
        is_table = line.lstrip().startswith("|")
        j = i
        while j + 1 < n:
            nxt = lines[j + 1]
            if not nxt.strip() or nxt.strip() == "---" or _opens(nxt) or HEADING.match(nxt):
                break
            if nxt.lstrip().startswith("|") != is_table:
                break
            j += 1
        out.append((0, "", _Block(lines[i : j + 1], i + 1, j + 1)))
        i = j + 1
    return out


def _split_oversize(block: _Block, max_chars: int) -> list[_Block]:
    """Last resort for a single block larger than max_chars: cut between lines, then inside a line.

    Only a fenced block reaches here with blank lines in it, and a blank line must never become a piece's
    reported start or end - `lines 6-7` where line 7 is empty is a citation pointing past its own content
    (LIVE READ 2026-10-20: 60 chunks of the live index ended on a blank line this way). So each piece
    reports the first and last line it holds that actually has content.
    """
    pieces: list[_Block] = []
    cur: list[str] = []
    content: list[int] = []  # the lines in `cur` that are not blank
    fallback = block.start  # for a piece that is all blank: the last line with content before it

    def flush() -> None:
        nonlocal cur, content, fallback
        start = content[0] if content else fallback
        end = content[-1] if content else fallback
        pieces.append(_Block(cur, start, end))
        fallback = end
        cur, content = [], []

    for offset, line in enumerate(block.lines):
        lineno = block.start + offset
        for seg in [line[k : k + max_chars] for k in range(0, len(line), max_chars)] or [""]:
            if cur and len("\n".join(cur + [seg])) > max_chars:
                flush()
            cur.append(seg)
            if line.strip():
                content.append(lineno)
    if cur:
        flush()
    return pieces


def chunk_markdown(text: str, title: str, max_chars: int = 1000) -> list[Chunk]:
    lines = text.splitlines()
    stack: list[str] = []
    sections: list[tuple[str, list[_Block]]] = []
    current: list[_Block] = []
    current_path = title

    for level, heading, block in _blocks(lines):
        if 1 <= level <= SECTION_LEVEL:
            if current:
                sections.append((current_path, current))
            stack = stack[: level - 1] + [""] * max(0, level - 1 - len(stack)) + [heading]
            current_path = " > ".join([title] + [s for s in stack if s])
            current = []
            continue
        current.append(block)
    if current:
        sections.append((current_path, current))

    chunks: list[Chunk] = []
    for heading_path, blocks in sections:
        chunks.extend(_pack(heading_path, blocks, max_chars))
    return chunks


def _pack(heading_path: str, blocks: list[_Block], max_chars: int, page: int = 0) -> list[Chunk]:
    """Greedy packing of one section's blocks into chunks of at most `max_chars`, cutting only between blocks."""
    chunks: list[Chunk] = []
    budget = max(200, max_chars - len(heading_path) - 2)
    parts: list[_Block] = []
    for b in blocks:
        parts.extend(_split_oversize(b, budget) if len(b.text) > budget else [b])

    group: list[_Block] = []
    size = 0
    for b in parts:
        added = len(b.text) + (2 if group else 0)
        if group and size + added > budget:
            chunks.append(_make_chunk(heading_path, group, page))
            group, size = [], 0
            added = len(b.text)
        group.append(b)
        size += added
    if group:
        chunks.append(_make_chunk(heading_path, group, page))
    return chunks


def page_label(number: int, total: int) -> str:
    """'page 2 of 3'. The ' of M' matters: the eval matches headings by substring, so without it 'page 1'
    would also match 'page 12'."""
    return f"page {number} of {total}"


def chunk_pages(doc, title: str, max_chars: int = 1000) -> list[Chunk]:
    """Chunks for an extracted PDF (`memdex.extract.Document`), never crossing a page.

    PDF text is never parsed as Markdown: a line that happens to start with `# ` is a line of text, not a
    heading, and font sizes are not reliable enough to infer headings (runbook 4.8 D1). Blocks are the
    paragraphs extraction left separated by a blank line within each page's line range.
    """
    lines = doc.text.splitlines()
    chunks: list[Chunk] = []
    for page in doc.pages:
        if page.kind != "text":
            continue
        blocks: list[_Block] = []
        cur: list[str] = []
        first = 0
        # start_line is the `[page N of M]` marker; the content follows it
        for lineno in range(page.start_line + 1, page.end_line + 1):
            line = lines[lineno - 1]
            if line.strip():
                if not cur:
                    first = lineno
                cur.append(line)
            elif cur:
                blocks.append(_Block(cur, first, lineno - 1))
                cur = []
        if cur:
            blocks.append(_Block(cur, first, page.end_line))
        if blocks:
            chunks.extend(_pack(f"{title} > {page_label(page.number, doc.page_count)}", blocks, max_chars, page.number))
    return chunks


_LINE_BREAKS = "\n\r\v\f\x1c\x1d\x1e\x85  "  # every character str.splitlines splits on
ROW = re.compile(r"^row (\d+)")


def one_line(value: str) -> str:
    """`value` with every character `str.splitlines` splits on turned into a space and NUL dropped, then
    stripped. The chunker and `show` both count lines with splitlines, so one stray form feed in a cell would
    otherwise shift every line number after it (the same guarantee the PDF extractor gives)."""
    return "".join(" " if c in _LINE_BREAKS else c for c in value if c != "\x00").strip()


def sheet_label(number: int, total: int, name: str) -> str:
    """'sheet 2 of 3: Budget'. The ' of M' keeps the eval's substring match from reading 'sheet 1' into
    'sheet 12'. A '>' in the tab name becomes '›', so ' > ' can never split `Section.title` mid-label."""
    return f"sheet {number} of {total}: {one_line(name).replace('>', '›')}"


def _split_row(line: str, budget: int) -> list[str]:
    """One row line cut at ' | ' boundaries into pieces of at most `budget`, every continuation re-opened
    with `row R (cont.) | ` so a piece never loses which row it belongs to. A single value longer than the
    room left is the only thing cut inside itself."""
    if len(line) <= budget:
        return [line]
    m = ROW.match(line)
    r = m.group(1) if m else "0"
    parts = line.split(" | ")
    head, rest = parts[0], parts[1:]
    cont = f"row {r} (cont.)"
    pieces: list[str] = []
    cur = head
    for part in rest:
        while len(cur) + 3 + len(part) > budget:
            if cur in (head, cont):  # nothing but the prefix on the line yet: cut the value itself
                room = budget - len(cur) - 3
                pieces.append(f"{cur} | {part[:room]}")
                part, cur = part[room:], cont
            else:
                pieces.append(cur)
                cur = cont
        if part:
            cur = f"{cur} | {part}"
    if cur != cont:
        pieces.append(cur)
    return pieces


def chunk_sheets(doc, title: str, max_chars: int = 1000) -> list[Chunk]:
    """Chunks for an extracted workbook (`memdex.extract.Document`), never crossing a sheet.

    Like a PDF, a workbook is never parsed as Markdown: a cell that starts with `# ` is a value. Rows are
    joined by a single newline (a table, not paragraphs), and a row wider than the budget is cut at its
    ` | ` boundaries with `row R (cont.)` on every continuation.
    """
    lines = doc.text.splitlines()
    chunks: list[Chunk] = []
    for sheet in doc.sheets:
        if sheet.kind != "text":
            continue
        hp = f"{title} > {sheet_label(sheet.number, doc.sheet_count, sheet.name)}"
        budget = max(200, max_chars - len(hp) - 2)  # the `_pack` formula
        pieces: list[tuple[str, int, int]] = []  # (text, source line, spreadsheet row)
        for lineno in range(sheet.start_line + 1, sheet.end_line + 1):
            line = lines[lineno - 1]
            m = ROW.match(line)
            for piece in _split_row(line, budget):
                pieces.append((piece, lineno, int(m.group(1)) if m else 0))
        group: list[tuple[str, int, int]] = []
        size = 0

        def emit() -> None:
            body = "\n".join(p[0] for p in group)
            chunks.append(Chunk(
                text=f"{hp}\n\n{body}", heading_path=hp, start_line=group[0][1], end_line=group[-1][1],
                sheet=sheet.number, row_start=group[0][2], row_end=group[-1][2],
            ))

        for piece in pieces:
            added = len(piece[0]) + (1 if group else 0)
            if group and size + added > budget:
                emit()
                group, size = [], 0
                added = len(piece[0])
            group.append(piece)
            size += added
        if group:
            emit()
    return chunks


def chunk_word(doc, title: str, max_chars: int = 1000) -> list[Chunk]:
    """Chunks for an extracted Word document (`memdex.extract.Document`), split at its Word headings.

    Word text is never parsed as Markdown: a heading `Learn C#` would lose its `#`, and a body line that starts
    with `# ` would become a heading and re-root every citation below it. The headings are the extractor's
    `WordBlock`s instead. Levels 1-3 open a section exactly as `chunk_markdown` does; a level 4+ heading stays
    inside its section as a content line. A document with no headings is cited by its file name alone.
    """
    lines = doc.text.splitlines()
    stack: list[str] = []
    sections: list[tuple[str, list[_Block]]] = []
    current: list[_Block] = []
    current_path = title

    for b in doc.blocks:
        if b.kind == "heading" and 1 <= b.level <= SECTION_LEVEL:
            if current:
                sections.append((current_path, current))
            level = b.level
            # the same stack rule as chunk_markdown, so a Word and a Markdown file cite alike (a test locks them together)
            stack = stack[: level - 1] + [""] * max(0, level - 1 - len(stack)) + [b.title]
            current_path = " > ".join([title] + [s for s in stack if s])
            current = []
            continue
        current.append(_Block(lines[b.start_line - 1 : b.end_line], b.start_line, b.end_line))
    if current:
        sections.append((current_path, current))

    chunks: list[Chunk] = []
    for heading_path, blocks in sections:
        chunks.extend(_pack(heading_path, blocks, max_chars))
    return chunks


def _make_chunk(heading_path: str, group: list[_Block], page: int = 0) -> Chunk:
    body = "\n\n".join(b.text for b in group)
    return Chunk(
        text=f"{heading_path}\n\n{body}",
        heading_path=heading_path,
        start_line=group[0].start,
        end_line=group[-1].end,
        page=page,
    )
