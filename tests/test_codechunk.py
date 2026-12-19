"""Tests for memdex/codechunk.py (P2-03): units, line windows, the 500-char budget and the coverage oracle.

No network and no embedding model are needed, except test_at_most_3_percent_over_256_tokens, which uses the
real tokenizer and skips itself on a fresh clone without models/.
"""

from __future__ import annotations

import ast
import warnings
from functools import lru_cache
from pathlib import Path

import pytest

from memdex import codechunk as cc
from memdex.codechunk import (
    CONT,
    MIN_BODY,
    MODULE,
    CodeSyntaxError,
    chunk_code,
    chunk_python,
    chunk_windows,
    normalise,
    split_lines,
)

REPO = Path(__file__).resolve().parents[1]
SIBLINGS = [REPO.parent / "FINANCIAL_TOOL", REPO.parent / "REPO_MONITORING_AGENT"]
EXCL = {"venv", ".venv", "env", "__pycache__", ".git", "node_modules", "build", "dist", "bin", "obj", "site-packages"}


def _py_files(root: Path):
    for p in sorted(root.rglob("*.py")):
        parts = p.relative_to(root).parts[:-1]
        if not any(x in EXCL or x.startswith(".index") for x in parts):
            yield p


def _oracle(text, chunks):
    """[] when every non-blank line is in exactly one chunk (a line cut inside itself: in consecutive chunks),
    in file order, verbatim, with ranges that round-trip to split_lines(text)."""
    lines = cc.split_lines(text)
    errs = []
    out = []
    prev = None
    for c in chunks:
        if not c.text.startswith(c.heading_path + "\n\n"):
            errs.append(f"{c.start_line}: text does not open with its heading path")
            continue
        body = c.text[len(c.heading_path) + 2:].split("\n")
        if body[0].endswith(cc.CONT):
            if c.unit not in ("function", "method", "class"):
                errs.append(f"{c.start_line}: continuation line on a {c.unit} chunk")
            body = body[1:]
        if not lines[c.start_line - 1].strip() or not lines[c.end_line - 1].strip():
            errs.append(f"{c.start_line}-{c.end_line}: range starts or ends on a blank line")
        want = [lines[i - 1] for i in range(c.start_line, c.end_line + 1) if lines[i - 1].strip()]
        if len(want) != len(body):
            errs.append(f"{c.start_line}-{c.end_line}: {len(body)} lines in the chunk, {len(want)} non-blank on disk")
        else:
            for k, (w, g) in enumerate(zip(want, body)):
                # A line cut into 3+ pieces has a middle piece that is neither suffix nor prefix: it sits alone in its
                # chunk, so a one-line chunk may be any piece of its line (the join check proves exact reconstruction).
                alone = len(body) == 1 and c.start_line == c.end_line and g in w
                if not (w == g or alone or (k == 0 and w.endswith(g)) or (k == len(body) - 1 and w.startswith(g))):
                    errs.append(f"{c.start_line + k}: text differs from disk")
                    break
        if prev and c.start_line < prev.end_line:
            errs.append(f"{c.start_line}: overlaps the chunk before")
        out.append(("" if prev is None or c.start_line == prev.end_line else "\n") + "\n".join(body))
        prev = c
    if "".join(out) != "\n".join(ln for ln in lines if ln.strip()):
        errs.append("chunks joined != the file's non-blank lines")
    return errs


def _checker_units(src):
    """P2-02 check_yaml.py units(), same logic."""
    t = ast.parse(src)
    out = {}
    mod = False
    for n in t.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[n.name] = "def"
        elif isinstance(n, ast.ClassDef):
            out[n.name] = "class"
            for m in n.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out[f"{n.name}.{m.name}"] = "method"
        else:
            mod = True
            for sub in ast.walk(n):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.setdefault(sub.name, "conditional")
    return list(out) + ([cc.MODULE] if mod else [])


def _body(c):
    return c.text[len(c.heading_path) + 2:]


ANATOMY = '''"""Module doc."""
import os

LIMIT = 3  # a constant


# about helper
@decorator
async def helper(x):
    def inner():
        return x
    return inner
    # trailing, indented into the body

# module comment, dedented


class Store:
    """Store doc."""
    size = 1

    def get(self):
        return 1

    other = 2

    @property
    def value(self):
        return 1

    @value.setter
    def value(self, v):
        pass

    class Meta:
        def m(self):
            pass


if os.name == "nt":
    def win_only():
        pass
else:
    pass

X = """
text
# closing line"""
def after_string():
    pass

if __name__ == "__main__":
    helper(1)
'''
EXPECTED = [  # (start, end, unit, symbol, first body line)
    (1, 4, "module", "<module>", '"""Module doc."""'),
    (7, 13, "function", "helper", "# about helper"),
    (15, 15, "module", "<module>", "# module comment, dedented"),
    (18, 20, "class", "Store", "class Store:"),
    (22, 23, "method", "Store.get", "    def get(self):"),
    (25, 25, "class", "Store", "class Store:  # (cont.)"),
    (27, 29, "method", "Store.value", "    @property"),
    (31, 33, "method", "Store.value", "    @value.setter"),
    (35, 35, "class", "Store.Meta", "    class Meta:"),
    (36, 37, "method", "Store.Meta.m", "        def m(self):"),
    (40, 40, "module", "<module>", 'if os.name == "nt":'),
    (41, 42, "function", "win_only", "    def win_only():"),
    (43, 48, "module", "<module>", "else:"),
    (49, 50, "function", "after_string", "def after_string():"),
    (52, 53, "module", "<module>", 'if __name__ == "__main__":'),
]

BIG = "def big():\n" + "".join(f"    value_{i} = compute_something(argument_{i}, other_{i})\n" for i in range(40))


def test_anatomy_units_ranges_and_first_lines():
    got = [
        (c.start_line, c.end_line, c.unit, c.symbol, c.text.split("\n")[2])
        for c in chunk_python(ANATOMY, "R/f.py")
    ]
    assert got == EXPECTED


def test_heading_path_and_text_shape():
    for c in chunk_python(ANATOMY, "R/f.py"):
        assert c.heading_path == f"R/f.py > {c.symbol}"
        assert c.text.startswith(c.heading_path + "\n\n")
        assert all(ln.strip() for ln in _body(c).split("\n"))
        assert c.language == "python"
        assert (c.part, c.parts) == (1, 1)
    assert _oracle(ANATOMY, chunk_python(ANATOMY, "R/f.py")) == []


def test_module_symbol_is_literal():
    assert MODULE == "<module>"
    mods = [c for c in chunk_python(ANATOMY, "R/f.py") if c.unit == "module"]
    assert mods
    assert all(c.heading_path.endswith(" > <module>") for c in mods)


def test_long_function_splits_with_continuation_header():
    chunks = chunk_python(BIG, "R/l.py")
    assert len(chunks) == 5
    assert {c.heading_path for c in chunks} == {"R/l.py > big"}
    assert {c.symbol for c in chunks} == {"big"}
    assert [(c.part, c.parts) for c in chunks] == [(i, 5) for i in range(1, 6)]
    assert (chunks[0].start_line, chunks[0].end_line) == (1, 9)
    assert (chunks[1].start_line, chunks[1].end_line) == (10, 17)
    for a, b in zip(chunks, chunks[1:]):
        assert b.start_line == a.end_line + 1  # no blank lines in BIG, so the ranges touch
    assert chunks[-1].end_line == 41
    assert _body(chunks[0]).split("\n")[0] == "def big():"
    for c in chunks[1:]:
        assert _body(c).split("\n")[0] == "def big():" + CONT
    assert all(len(c.text) <= 500 for c in chunks)
    assert _oracle(BIG, chunks) == []


def test_continuation_header_is_capped():
    long_def = "def f(" + "a" * 294 + "):"
    assert len(long_def) == 302
    text = long_def + "\n" + "".join(f"    x_{i} = {i} + {i}\n" for i in range(60))
    chunks = chunk_python(text, "R/c.py")
    assert len(chunks) > 1
    assert _body(chunks[1]).split("\n")[0] == long_def[:100] + CONT


def test_a_single_long_line_is_cut_inside_itself():
    text = "X = '" + "y" * 1200 + "'\n"
    chunks = chunk_python(text, "R/x.py")
    assert len(chunks) == 3
    assert all((c.start_line, c.end_line) == (1, 1) for c in chunks)
    assert [len(c.text) for c in chunks] == [500, 500, 263]
    assert "".join(_body(c) for c in chunks) == text.rstrip("\n")
    assert _oracle(text, chunks) == []  # F2: the middle piece of a 3-piece line is legal
    two = "X = '" + "y" * 700 + "'\n"
    two_chunks = chunk_python(two, "R/x.py")
    assert len(two_chunks) == 2
    assert _oracle(two, two_chunks) == []


def test_long_title_keeps_a_200_char_body():
    title = "R/" + "d/" * 200 + "l.py"
    chunks = chunk_python(BIG, title)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) <= len(c.heading_path) + 2 + MIN_BODY
    assert max(len(c.text) for c in chunks) > 500  # the floor wins over the 500 budget (the last chunk may be a short tail)


def test_line_endings_and_bom_do_not_change_chunks():
    want = chunk_python(ANATOMY, "R/f.py")
    assert chunk_python(ANATOMY.replace("\n", "\r\n"), "R/f.py") == want
    assert chunk_python(ANATOMY.replace("\n", "\r"), "R/f.py") == want
    assert chunk_python("\ufeff" + ANATOMY, "R/f.py") == want


def test_split_lines_counts_newlines_only():
    text = 's = "a\u2028b"\n\ndef f():\n    pass\n'
    assert len(text.splitlines()) == 5
    assert len(split_lines(text)) == 4
    f = [c for c in chunk_python(text, "R/u.py") if c.symbol == "f"]
    assert f and f[0].start_line == split_lines(text).index("def f():") + 1 == 3


@pytest.mark.parametrize("src", ["print 'py2'\n", "a = 1\x00\n", "def f(:\n  pass\n"])
def test_syntax_error_falls_back_to_windows_with_one_warning(src):
    chunks, warns = chunk_code(src, "R/s.py", "python")
    assert chunks
    for c in chunks:
        assert c.unit == "window"
        assert c.heading_path == "R/s.py"
        assert c.symbol == ""
        assert c.language == "python"
    assert len(warns) == 1
    assert warns[0]["code"] == "code_syntax_error"
    assert warns[0]["status"] == 200
    msg = warns[0]["message"]  # runbook 10.9: what is wrong, the file, what the user can do
    assert msg.startswith("R/s.py: ")
    assert "not parsed as Python" in msg
    assert "re-ingest" in msg
    assert "Fix the syntax error" in msg
    assert "Simplify" not in msg
    with pytest.raises(CodeSyntaxError):
        chunk_python(src, "R/s.py")


def test_parse_warnings_never_cause_a_fallback():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chunks, warns = chunk_code('x = "\\d"\ndef f():\n    pass\n', "R/w.py", "python")
    assert [c.symbol for c in chunks] == ["<module>", "f"]
    assert warns == []


def test_syntax_error_message_names_the_line():
    _chunks, warns = chunk_code("x = 1\ndef f(:\n  pass\n", "R/s.py", "python")
    assert "line 2" in warns[0]["message"]


def _assert_too_complex(chunks, warns, title):
    assert chunks and all(c.unit == "window" for c in chunks)
    assert [w["code"] for w in warns] == ["code_syntax_error"]
    msg = warns[0]["message"]
    assert msg.startswith(f"{title}: ")
    assert "nested too deeply" in msg
    assert "Simplify or split" in msg and "line windows" in msg  # the action fits the cause (runbook 10.9)
    assert "Fix the syntax error" not in msg  # there is no syntax error to fix


def test_a_too_complex_file_falls_back_to_windows():
    # Python 3.11 raises MemoryError for this; another version may raise RecursionError. Either way, one message.
    src = "x = " + "-" * 100000 + "1\ny = 2\n"
    chunks, warns = chunk_code(src, "R/deep.py", "python")
    _assert_too_complex(chunks, warns, "R/deep.py")


@pytest.mark.parametrize("exc", [MemoryError, RecursionError])
def test_both_too_deep_exceptions_give_the_same_message(monkeypatch, exc):
    def boom(*_a, **_k):
        raise exc
    monkeypatch.setattr(cc.ast, "parse", boom)  # deterministic on any Python version
    chunks, warns = chunk_code("a = 1\n", "R/m.py", "python")
    _assert_too_complex(chunks, warns, "R/m.py")


def test_empty_whitespace_and_comment_only_files():
    assert chunk_code("", "R/e.py", "python") == ([], [])
    assert chunk_code("\n  \n", "R/e.py", "python") == ([], [])
    chunks, warns = chunk_code("# a\n# b\n", "R/e.py", "python")
    assert warns == []
    assert [(c.unit, c.symbol, c.start_line, c.end_line) for c in chunks] == [("module", "<module>", 1, 2)]


def test_window_chunker_shape():
    chunks = chunk_windows(ANATOMY, "R/f.py")
    assert chunks
    prev_end = 0
    for c in chunks:
        assert c.unit == "window"
        assert c.symbol == ""
        assert c.heading_path == "R/f.py"
        assert c.start_line > prev_end
        prev_end = c.end_line
        assert len(c.text) <= 500
    assert _oracle(ANATOMY, chunks) == []

    t = "".join(f'SETTING_{i} = {{"name": "value_{i}", "limit": {i * 100}, "enabled": True}}\n' for i in range(30))
    win = chunk_windows(t, "R/m.py > <module>")
    mod = chunk_python(t, "R/m.py")
    assert [_body(c) for c in win] == [_body(c) for c in mod]
    assert [(c.start_line, c.end_line) for c in win] == [(1, 7), (8, 14), (15, 21), (22, 28), (29, 30)]
    assert len(mod) == 5


def test_non_python_goes_to_windows():
    chunks, warns = chunk_code("class A {\n}\n", "R/a.cs", "csharp")
    assert warns == []
    assert chunks and all(c.unit == "window" and c.language == "csharp" for c in chunks)


def test_output_is_in_file_order_and_deterministic():
    sources = {
        "anatomy": ANATOMY,
        "chunker": (REPO / "memdex" / "chunker.py").read_text(encoding="utf-8-sig", errors="replace"),
    }
    for name, text in sources.items():
        a = chunk_python(text, f"R/{name}.py")
        starts = [c.start_line for c in a]
        assert starts == sorted(starts)
        assert a == chunk_python(text, f"R/{name}.py")


def test_codechunk_imports_only_the_standard_library():
    tree = ast.parse((REPO / "memdex" / "codechunk.py").read_text(encoding="utf-8"))
    mods = set()
    for n in ast.walk(tree):  # the whole tree: an import inside a function counts too
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    assert mods <= {"__future__", "ast", "warnings", "dataclasses"}


@lru_cache(maxsize=None)
def _tree_results(root_str: str, prefix: str):
    """[(title, text, unit chunks, warnings, window chunks)] for every .py file under a root; read once, shared."""
    root = Path(root_str)
    out = []
    for p in _py_files(root):
        title = f"{prefix}/{p.relative_to(root).as_posix()}"
        text = p.read_text(encoding="utf-8-sig", errors="replace")
        units, warns = chunk_code(text, title, "python")
        out.append((title, text, units, warns, chunk_windows(text, title, language="python")))
    return out


def _assert_tree_ok(results, skip_on_syntax=False):
    assert results
    unparsed = []
    for title, text, units, warns, windows in results:
        if skip_on_syntax and warns:  # another project's half-edited file is not MemDex's failure
            unparsed.append(f"{title}: {warns[0]['message']}")  # ASOH: still run the oracle on it, skip once at the end
        else:
            assert warns == [], title
        assert _oracle(text, units) == [], title
        assert _oracle(text, windows) == [], title
    if unparsed:
        pytest.skip(f"{len(unparsed)} file(s) do not parse right now, oracle passed on all: " + "; ".join(unparsed))


def test_an_unparsed_sibling_file_does_not_hide_a_later_oracle_failure():
    bad_src, good_src = "def f(:\n  pass\n", "a = 1\nb = 2\n"
    unparsed = ("S/bad.py", bad_src, *chunk_code(bad_src, "S/bad.py", "python"), chunk_windows(bad_src, "S/bad.py", language="python"))
    units, warns = chunk_code(good_src, "S/good.py", "python")
    broken = ("S/good.py", good_src, units[:0], warns, chunk_windows(good_src, "S/good.py", language="python"))  # no chunks: oracle fails
    with pytest.raises(AssertionError):  # the old code skipped at the first unparsed file and never got here
        _assert_tree_ok([(unparsed[0], unparsed[1], unparsed[2], unparsed[3], unparsed[4]), broken], skip_on_syntax=True)
    with pytest.raises(pytest.skip.Exception, match="S/bad.py"):  # all oracles pass: skip once, naming the file
        _assert_tree_ok([unparsed], skip_on_syntax=True)


def test_oracle_on_memdex_own_tree():
    _assert_tree_ok(_tree_results(str(REPO), "MemDex"))


@pytest.mark.parametrize("root", SIBLINGS, ids=lambda p: p.name)
def test_oracle_on_sibling_repos(root):
    if not root.is_dir():
        pytest.skip(f"{root} not present")
    _assert_tree_ok(_tree_results(str(root), root.name), skip_on_syntax=True)


def _all_trees():
    trees = [_tree_results(str(REPO), "MemDex")]
    trees += [_tree_results(str(r), r.name) for r in SIBLINGS if r.is_dir()]
    return trees


def test_at_most_3_percent_over_256_tokens():
    from memdex.embedder import Embedder, model_present

    if not model_present(REPO / "models"):
        pytest.skip("embedding model not present (fresh clone)")
    emb = Embedder(REPO / "models")
    n = {"unit": 0, "window": 0}
    over = {"unit": 0, "window": 0}
    for tree in _all_trees():
        for _title, _text, units, _w, windows in tree:
            for mode, chunks in (("unit", units), ("window", windows)):
                n[mode] += len(chunks)
                over[mode] += sum(emb.truncated(c.text) for c in chunks)
    for mode in n:
        print(f"{mode}: {over[mode]} of {n[mode]} chunks over 256 tokens")
        assert n[mode] > 0
        assert over[mode] / n[mode] <= 0.03, mode


def test_every_unit_the_eval_checker_accepts_is_a_chunk_symbol():
    for tree in _all_trees():
        for title, text, units, warns, _w in tree:
            for name in _checker_units(normalise(text)):
                key = ("> " + name).lower()
                hit = [c for c in units if key in c.heading_path.lower()]
                assert any(c.symbol == name or c.symbol.startswith(name + ".") for c in hit), (title, name)


def test_oracle_catches_broken_chunk_lists():
    good = chunk_python(BIG, "R/l.py")
    assert _oracle(BIG, good) == []
    assert len(good) >= 3
    mutations = {
        "drop": good[:1] + good[2:],
        "duplicate": good[:2] + good[1:],
        "shift": [good[0], cc.CodeChunk(**{**good[1].__dict__, "start_line": good[1].start_line + 1})] + good[2:],
        "reorder": [good[1], good[0]] + good[2:],
        "edited": [good[0], cc.CodeChunk(**{**good[1].__dict__, "text": good[1].text.replace("value_", "valuE_", 1)})] + good[2:],
        "relabel": [good[0], cc.CodeChunk(**{**good[1].__dict__, "start_line": good[1].start_line + 1, "end_line": good[1].end_line + 1})] + good[2:],
        "widen": [cc.CodeChunk(**{**good[0].__dict__, "end_line": good[0].end_line + 1})] + good[1:],
    }
    for name, bad in mutations.items():
        assert _oracle(BIG, bad), name
    for name in ("edited", "relabel"):  # only the per-line text check can see these two
        assert any("text differs from disk" in e for e in _oracle(BIG, mutations[name])), name
