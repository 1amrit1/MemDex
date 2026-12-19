"""Code chunking (Phase 2): Python by function / method / class / module with the stdlib `ast`, anything else by line windows.

A Python file is cut into units: every function and class that is not inside a function (Python's own
`__qualname__`, so a method is `Class.method` and a nested class `Outer.Inner`), plus `<module>` for what is
left at the top level (imports, constants, top-level code). A def inside a top-level `if` / `try` / `with` is
still a unit, because Python gives it no enclosing scope. A function nested in a function stays inside its
parent. Decorators and the comment lines directly above a def or class belong to it, and so do comment lines
after its last statement that are indented into its body.

Every line belongs to exactly one unit. A unit's own lines are grouped into contiguous runs (a class's header
is one run, statements between its methods are others; `<module>` is one run per stretch between units), and
each run is packed into chunks of at most `max_chars` (heading path included), cutting between lines and
inside a line only when that one line is too long. A chunk that continues a function or class re-opens with
that unit's def/class line plus `  # (cont.)`, so the model still sees which signature it is reading.

Line numbers count `\\n` only, after CRLF and lone CR are read as `\\n`: that is how `ast` counts them.
`str.splitlines` also splits on U+2028, form feed and five more, so code must be shown with `split_lines`
(LIVE READ 2026-12-10: MemDex's own chunker.py holds U+2028/U+2029 in a string; splitlines finds 385 lines
there, ast 383).

Blank lines are left out of the text and never start or end a chunk. A file `ast` cannot parse is chunked by
`chunk_windows` and reported with a `code_syntax_error` warning, so it stays searchable by file.
"""

from __future__ import annotations

import ast
import warnings
from dataclasses import dataclass

CODE_MAX_CHARS = 500  # whole embedded text, heading included: at 700, 45% of code windows exceed 256 tokens (P2-01 I15)
MIN_BODY = 200  # the docs `_pack` floor: a very long heading path never leaves less than this for the code
MODULE = "<module>"  # the module-remainder symbol; the code eval matches it literally (P2-02 D8)
CONT = "  # (cont.)"
HEADER_CAP = 100  # a continuation repeats at most this much of the def/class line
UNIT_KINDS = ("function", "method", "class", "module", "window")


class CodeSyntaxError(ValueError):
    """`ast` could not parse the file; `line` is 0 when the parser gave none."""

    def __init__(self, line: int, message: str, too_complex: bool = False) -> None:
        super().__init__(f"line {line}: {message}" if line else message)
        self.line = line
        self.too_complex = too_complex  # nesting too deep to parse: there is no syntax error to fix


@dataclass(frozen=True)
class CodeChunk:
    text: str  # heading_path + "\n\n" + body: what gets embedded and returned
    heading_path: str  # "<title> > <symbol>" for a unit; "<title>" alone for a window
    start_line: int  # 1-based, inclusive, on split_lines(); never a blank line
    end_line: int
    symbol: str  # qualname ("f", "Class.method", "Outer.Inner"), "<module>", or "" for a window
    unit: str  # one of UNIT_KINDS
    language: str  # "python" for every .py file, parsed or not; the caller's label otherwise
    part: int = 1  # 1-based position of this chunk within its run (a window's run is the whole file)
    parts: int = 1


@dataclass(frozen=True)
class _Unit:
    symbol: str
    kind: str
    start: int
    end: int
    header: int  # line of the `def` / `class` keyword
    col: int


def normalise(text: str) -> str:
    """CRLF and lone CR read as LF, a leading BOM dropped - the same text `Path.read_text` gives, from any caller."""
    if text.startswith("\ufeff"):
        text = text[1:]
    return text.replace("\r\n", "\n").replace("\r", "\n")


def split_lines(text: str) -> list[str]:
    """The lines code line numbers count: split on newline only (as `ast` does), not `str.splitlines`."""
    lines = normalise(text).split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # a final newline ends the last line; it does not open another
    return lines


def _blank(line: str) -> bool:
    return not line.strip()


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _string_lines(tree: ast.AST) -> set[int]:
    """Lines 2..n of every multi-line string: a `#` there is text, not a comment."""
    out: set[int] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.JoinedStr) or (isinstance(n, ast.Constant) and isinstance(n.value, (str, bytes))):
            if n.end_lineno and n.end_lineno > n.lineno:
                out.update(range(n.lineno + 1, n.end_lineno + 1))
    return out


def _child_blocks(node: ast.stmt):
    """The statement lists inside a compound statement (if/for/while/try/with/match), which open no scope."""
    for name in ("body", "orelse", "finalbody"):
        v = getattr(node, name, None)
        if isinstance(v, list):
            yield v
    for h in getattr(node, "handlers", None) or []:
        yield h.body
    for c in getattr(node, "cases", None) or []:
        yield c.body


def _units(tree: ast.Module, lines: list[str]) -> list[_Unit]:
    """Every def/class not inside a function, parents before children."""
    strings = _string_lines(tree)
    n = len(lines)

    def comment(i: int) -> bool:  # 1-based line i is a comment-only line
        return lines[i - 1].lstrip().startswith("#") and i not in strings

    out: list[_Unit] = []

    def visit(stmts: list, prefix: str, in_class: bool) -> None:
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                is_class = isinstance(node, ast.ClassDef)
                kind = "class" if is_class else ("method" if in_class else "function")
                start = min([d.lineno for d in node.decorator_list] + [node.lineno])
                while start > 1 and comment(start - 1) and _indent(lines[start - 2]) == node.col_offset:
                    start -= 1  # comment lines directly above, at the def's own indent
                end = j = node.end_lineno
                while j < n and (_blank(lines[j]) or (comment(j + 1) and _indent(lines[j]) > node.col_offset)):
                    j += 1  # comment lines after the last statement, indented into the body
                while j > end and _blank(lines[j - 1]):
                    j -= 1
                out.append(_Unit(prefix + node.name, kind, start, j, node.lineno, node.col_offset))
                if is_class:
                    visit(node.body, prefix + node.name + ".", True)
            else:
                for block in _child_blocks(node):
                    visit(block, prefix, in_class)

    visit(tree.body, "", False)
    return out


def _pack(
    title: str, symbol: str, kind: str, language: str, items: list[tuple[int, str]], max_chars: int,
    header_text: str | None = None, header_line: int = 0,
) -> list[CodeChunk]:
    """One run of (line number, line) packed greedily into chunks; the same rule for units and windows."""
    hp = title if kind == "window" else f"{title} > {symbol}"
    budget = max(MIN_BODY, max_chars - len(hp) - 2)
    hdr = header_text.rstrip()[:HEADER_CAP] + CONT if header_text is not None else None
    cut = budget - (len(hdr) + 1 if hdr else 0)  # > 0: budget >= 200, hdr <= 111
    pieces = [(ln, line[k : k + cut]) for ln, line in items for k in range(0, len(line), cut)]

    def body(group: list[tuple[int, str]]) -> str:
        head = [hdr] if hdr and group[0][0] > header_line else []  # only a chunk that starts after the def line
        return "\n".join(head + [p[1] for p in group])

    groups: list[list[tuple[int, str]]] = []
    cur: list[tuple[int, str]] = []
    for p in pieces:
        if cur and len(body(cur + [p])) > budget:
            groups.append(cur)
            cur = []
        cur.append(p)
    if cur:
        groups.append(cur)
    sym = "" if kind == "window" else symbol
    return [
        CodeChunk(f"{hp}\n\n{body(g)}", hp, g[0][0], g[-1][0], sym, kind, language, i, len(groups))
        for i, g in enumerate(groups, 1)
    ]


def chunk_windows(text: str, title: str, max_chars: int = CODE_MAX_CHARS, language: str = "") -> list[CodeChunk]:
    """Consecutive non-blank lines packed to `max_chars`, no overlap, cited by the file alone (the comparison arm)."""
    items = [(i, ln) for i, ln in enumerate(split_lines(text), 1) if not _blank(ln)]
    return _pack(title, "", "window", language, items, max_chars) if items else []


def chunk_python(text: str, title: str, max_chars: int = CODE_MAX_CHARS) -> list[CodeChunk]:
    """Units as the module docstring says; raises CodeSyntaxError when `ast` cannot parse the text."""
    src = normalise(text)
    lines = split_lines(src)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # an invalid escape is a warning, and under -W error it would be a SyntaxError
            tree = ast.parse(src)
    except SyntaxError as exc:
        raise CodeSyntaxError(exc.lineno or 0, exc.msg) from None
    except ValueError as exc:  # null bytes (older Pythons)
        raise CodeSyntaxError(0, str(exc) or type(exc).__name__) from None
    except (RecursionError, MemoryError):  # one cause, two exceptions: Python 3.11 raises MemoryError for a file nested too deeply to parse, other versions may raise RecursionError (P2-03 review r2 F1)
        raise CodeSyntaxError(0, "nested too deeply for the parser", too_complex=True) from None
    units = _units(tree, lines)
    owner: list[int] = [-1] * (len(lines) + 1)  # -1 = <module>
    for idx, u in enumerate(units):  # parents come first, so the innermost unit wins
        for ln in range(u.start, u.end + 1):
            owner[ln] = idx
    runs: list[tuple[int, list[tuple[int, str]]]] = []
    for ln in range(1, len(lines) + 1):
        if _blank(lines[ln - 1]):
            continue  # a blank line neither breaks a run nor belongs to it
        if runs and runs[-1][0] == owner[ln]:
            runs[-1][1].append((ln, lines[ln - 1]))
        else:
            runs.append((owner[ln], [(ln, lines[ln - 1])]))
    chunks: list[CodeChunk] = []
    for o, items in runs:
        if o < 0:
            chunks.extend(_pack(title, MODULE, "module", "python", items, max_chars))
        else:
            u = units[o]
            chunks.extend(_pack(title, u.symbol, u.kind, "python", items, max_chars, lines[u.header - 1], u.header))
    return chunks


def chunk_code(text: str, title: str, language: str, max_chars: int = CODE_MAX_CHARS) -> tuple[list[CodeChunk], list[dict]]:
    """The one entry point for ingest: (chunks in file order, warnings shaped like Document.warnings)."""
    if language != "python":
        return chunk_windows(text, title, max_chars, language), []
    try:
        return chunk_python(text, title, max_chars), []
    except CodeSyntaxError as exc:
        # runbook 10.9: what is wrong, which file, and what the user can do - which depends on the cause (review r2 F2)
        if exc.too_complex:
            todo = ("Simplify or split the deeply nested expression and re-ingest to get symbol-level hits; "
                    "until then the file stays searchable as line windows.")
        else:
            todo = "Fix the syntax error and re-ingest to get symbol-level hits."
        msg = (
            f"{title}: not parsed as Python ({exc}), so it is indexed as plain line windows and its hits carry no "
            f"function or class name. {todo}"
        )
        return chunk_windows(text, title, max_chars, language), [{"code": "code_syntax_error", "status": 200, "message": msg}]
