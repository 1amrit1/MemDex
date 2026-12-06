from memdex.chunker import chunk_markdown, doc_date, is_superseded

DOC = """# Title

2026-10-12 · Someone

Intro paragraph.

---

## Part A

Para A1.

| col | col |
|---|---|
| a | b |

### Sub A.1

```powershell
# a comment that looks like a heading
Get-Location
```

#### Deep heading stays inside Sub A.1

Deep text.

## Part B

Para B.
"""


def test_sections_and_heading_paths():
    paths = [c.heading_path for c in chunk_markdown(DOC, "doc.md", max_chars=2000)]
    assert paths == [
        "doc.md > Title",
        "doc.md > Title > Part A",
        "doc.md > Title > Part A > Sub A.1",
        "doc.md > Title > Part B",
    ]


def test_fence_comment_is_not_a_heading_and_h4_stays_in_section():
    sub = [c for c in chunk_markdown(DOC, "doc.md", 2000) if c.heading_path.endswith("Sub A.1")][0]
    assert "# a comment that looks like a heading" in sub.text
    assert "#### Deep heading stays inside Sub A.1" in sub.text


def test_table_kept_whole_and_rules_dropped():
    part_a = [c for c in chunk_markdown(DOC, "doc.md", 2000) if c.heading_path.endswith("Part A")][0]
    assert "| col | col |\n|---|---|\n| a | b |" in part_a.text
    assert "\n---\n" not in part_a.text


def test_line_numbers_point_at_source():
    lines = DOC.splitlines()
    for c in chunk_markdown(DOC, "doc.md", 2000):
        assert lines[c.start_line - 1].strip() and lines[c.end_line - 1].strip()


def test_max_chars_respected():
    big = "## H\n\n" + "\n\n".join(f"paragraph {i} " + "x" * 300 for i in range(20)) + "\n\n" + "y" * 5000
    chunks = chunk_markdown(big, "big.md", max_chars=1000)
    assert len(chunks) > 5
    assert all(len(c.text) <= 1000 for c in chunks)


NESTED_FENCE = """# Doc

## 2.4b Comments inside the block

A four-backtick block that wraps three-backtick blocks:

````
```powershell
# 1. move to the project directory
Set-Location C:\\project

# 2. confirm - must print the project path
Get-Location
```
````

## 3.1 Next real section

Body of 3.1.
"""


def test_nested_fence_does_not_close_early():
    """A ```` fence closes only on 4+ backticks, so comments inside it never become headings."""
    chunks = chunk_markdown(NESTED_FENCE, "doc.md", max_chars=2000)
    paths = [c.heading_path for c in chunks]
    assert paths == ["doc.md > Doc > 2.4b Comments inside the block", "doc.md > Doc > 3.1 Next real section"]
    assert not any("confirm" in p or "move to the" in p for p in paths)
    block = chunks[0].text
    assert "# 1. move to the project directory" in block and "Get-Location" in block


INFO_STRING_CLOSER = """# Doc

## S1

```
code
```python
# not a heading - a closing fence carries no info string, so the block is still open
```

## S2

Body of S2.
"""


def test_closing_fence_may_not_carry_an_info_string():
    """```python inside an open ``` block is content, not a close (CommonMark).

    Before this was enforced the fence ended on that line, the comment below it became an H1, and S2 -
    a real heading - was swallowed by the fence the chunker then opened. Same silent re-rooting as the
    four-backtick bug, reached through a different wrong close.
    """
    paths = [c.heading_path for c in chunk_markdown(INFO_STRING_CLOSER, "doc.md", max_chars=2000)]
    assert paths == ["doc.md > Doc > S1", "doc.md > Doc > S2"]
    assert not any("not a heading" in p for p in paths)


INDENTED_CLOSER = """# Doc

## S1

```
code
    ```
# not a heading - that closer is indented 4 further than the opener
```

## S2

Body of S2.
"""


def test_closing_fence_indented_four_further_does_not_close():
    """A closing fence may be indented at most 3 further than its opener, so the 4-space one is content."""
    paths = [c.heading_path for c in chunk_markdown(INDENTED_CLOSER, "doc.md", max_chars=2000)]
    assert paths == ["doc.md > Doc > S1", "doc.md > Doc > S2"]
    assert not any("not a heading" in p for p in paths)


def test_indented_fence_in_a_list_item_still_pairs():
    """Control for the rule above: a list-item fence is itself indented, and its opener and closer must
    still match - ASOH's 7D_AI_STEPS.MD has 8 of them, and if they stop pairing the shell comments
    inside them become headings."""
    doc = "# Doc\n\n## S1\n\n- item\n\n  ```\n  # not a heading\n  ```\n\n## S2\n\nBody.\n"
    paths = [c.heading_path for c in chunk_markdown(doc, "doc.md", max_chars=2000)]
    assert paths == ["doc.md > Doc > S1", "doc.md > Doc > S2"]


def test_backtick_in_info_string_is_not_a_fence():
    """A backtick fence's info string may not contain a backtick, so that line opens nothing and the
    heading under it is real. Before the fix it opened a fence that ran to end of file and swallowed it.
    The expected path has no `Doc` in it because an H1 resets the heading stack to its own level."""
    doc = "# Doc\n\n## S1\n\n```a`b\n# Real heading\n\nBody under the real heading.\n"
    paths = [c.heading_path for c in chunk_markdown(doc, "doc.md", max_chars=2000)]
    assert "doc.md > Real heading" in paths


def test_line_numbers_never_point_at_a_blank_line_inside_a_split_fence():
    """A fence is the one block that holds blank lines, and splitting it must not report one.

    LIVE READ 2026-10-20: 60 chunks of the live index ended on a blank line - `lines 6-7` where line 7
    was empty - because the splitter advanced its end marker over blank lines. The text was right, so
    nothing failed; the citation just pointed one line past its own content.
    """
    doc = "# Doc\n\n```\n" + "\n\n".join(f"content line {i} " + "x" * 200 for i in range(6)) + "\n```\n"
    src = doc.splitlines()
    chunks = chunk_markdown(doc, "doc.md", max_chars=400)
    assert len(chunks) > 2, "the oversize fence must actually have been split"
    for c in chunks:
        assert src[c.start_line - 1].strip(), f"start_line {c.start_line} points at a blank line"
        assert src[c.end_line - 1].strip(), f"end_line {c.end_line} points at a blank line"
        body = c.text.split("\n\n", 1)[1]
        first = next(x.strip() for x in body.split("\n") if x.strip())
        last = next(x.strip() for x in reversed(body.split("\n")) if x.strip())
        assert first in src[c.start_line - 1]
        assert last in src[c.end_line - 1]


def test_byline_date_and_superseded():
    assert doc_date(DOC) == "2026-10-12"
    assert not is_superseded(DOC)
    assert is_superseded("# X\n\n> **SUPERSEDED 2026-10-12** - see Y")
    assert not is_superseded("# X\n\n**Supersedes:** old file")


# ---- PDF pages (Milestone 7) ------------------------------------------------------------------------------

from memdex.chunker import chunk_pages, page_label
from memdex.extract import extract_pdf
from pdf_fixtures import good, text_pdf


def test_page_label_carries_the_total():
    assert page_label(2, 3) == "page 2 of 3" and page_label(1, 12) == "page 1 of 12"


def test_pdf_chunks_never_cross_a_page_and_carry_the_label():
    doc = extract_pdf(text_pdf([good("alpha"), good("bravo"), good("charlie")]), "x.pdf")
    chunks = chunk_pages(doc, "x.pdf", max_chars=2000)
    assert [c.heading_path for c in chunks] == [f"x.pdf > page {n} of 3" for n in (1, 2, 3)]
    assert [c.page for c in chunks] == [1, 2, 3]
    for c, word in zip(chunks, ("alpha", "bravo", "charlie")):
        assert c.text.startswith(c.heading_path + "\n\n") and word in c.text
        assert [w for w in ("alpha", "bravo", "charlie") if w in c.text] == [word]
    # a page's chunk lines sit inside that page's line range, after its marker line
    lines = doc.text.splitlines()
    for c, page in zip(chunks, doc.pages):
        assert page.start_line < c.start_line <= c.end_line <= page.end_line
        assert lines[c.start_line - 1] in c.text


def test_a_pdf_line_starting_with_hash_is_not_a_heading():
    doc = extract_pdf(text_pdf(["# Chapter one of the ferry timetable and the tide tables posted at the dock"]), "x.pdf")
    [c] = chunk_pages(doc, "x.pdf", max_chars=2000)
    assert c.heading_path == "x.pdf > page 1 of 1" and "# Chapter one" in c.text


def test_an_oversize_pdf_page_splits_but_stays_on_its_page():
    paras = "\n\n".join(good(f"para{i}") for i in range(12))
    doc = extract_pdf(text_pdf([paras, good("second")]), "x.pdf")
    chunks = chunk_pages(doc, "x.pdf", max_chars=300)
    first = [c for c in chunks if c.page == 1]
    assert len(first) > 1 and all(c.heading_path == "x.pdf > page 1 of 2" for c in first)
    assert all(len(c.text) <= 300 for c in chunks)
    assert [c.page for c in chunks][-1] == 2 and "second" in chunks[-1].text


def test_markdown_chunks_carry_no_page():
    assert {c.page for c in chunk_markdown(DOC, "doc.md", 2000)} == {0}


# ---- Word documents (M7 Word, P1-12) -------------------------------------------------------------------------------

from docx_fixtures import heading_styles, make_docx, p, styles_xml, table  # noqa: E402
from memdex.chunker import chunk_word  # noqa: E402
from memdex.extract_docx import extract_docx  # noqa: E402


def _word(body: str, title: str = "x.docx", max_chars: int = 700):
    doc = extract_docx(make_docx(body, styles_xml=styles_xml(heading_styles())), title)
    return doc, chunk_word(doc, title, max_chars)


def test_a_word_hit_is_cited_like_the_equivalent_markdown_file():
    # the M7 Word success signal: the same structure gives the same heading paths and the same number of chunks
    md = "# A\n\nbody a\n\n## B\n\nbody b\n\n### C\n\nbody c\n\n#### D\n\nbody d\n\n## B2\n\nbody b2\n"
    body = (p("A", "Heading1") + p("body a") + p("B", "Heading2") + p("body b") + p("C", "Heading3") + p("body c")
            + p("D", "Heading4") + p("body d") + p("B2", "Heading2") + p("body b2"))
    _, word = _word(body)
    md_chunks = chunk_markdown(md, "x.md", 700)
    assert [c.heading_path.split(" > ", 1)[1] for c in word] == [c.heading_path.split(" > ", 1)[1] for c in md_chunks]
    assert len(word) == len(md_chunks)
    assert all(c.page == 0 and c.sheet == 0 for c in word)


def test_a_body_line_starting_with_hash_does_not_change_the_word_path():
    _, chunks = _word(p("Real", "Heading1") + p("# not a heading") + p("tail"))
    assert {c.heading_path for c in chunks} == {"x.docx > Real"} and "# not a heading" in chunks[0].text


def test_a_heading_keeps_its_hash_characters():
    _, chunks = _word(p("Learn C#", "Heading1") + p("body") + p("#1 — Drawing Room", "Heading1") + p("more"))
    assert [c.heading_path for c in chunks] == ["x.docx > Learn C#", "x.docx > #1 — Drawing Room"]


def test_a_word_file_with_no_headings_is_cited_by_its_name():
    _, chunks = _word(p("just text") + p("and more"))
    assert [c.heading_path for c in chunks] == ["x.docx"]


def test_a_word_paragraph_over_the_budget_splits_within_it():
    _, chunks = _word(p("Top", "Heading1") + p("word " * 600), max_chars=700)
    assert len(chunks) > 1 and all(len(c.text) <= 700 for c in chunks)


def test_a_word_table_that_fits_is_one_chunk():
    _, chunks = _word(p("Top", "Heading1") + table([["a", "b"], ["c", "d"]]))
    [c] = chunks
    assert "| a | b |\n| c | d |" in c.text and (c.start_line, c.end_line) == (3, 4)


def test_a_word_file_of_only_headings_gives_no_chunks():
    _, chunks = _word(p("One", "Heading1") + p("Two", "Heading2"))
    assert chunks == [] and chunk_markdown("# One\n\n## Two\n", "x.md", 700) == []


def test_a_level_4_word_heading_is_content_of_its_section():
    _, chunks = _word(p("Top", "Heading1") + p("Deep", "Heading4") + p("under deep"))
    [c] = chunks
    assert c.heading_path == "x.docx > Top" and "#### Deep" in c.text and "under deep" in c.text


def test_word_chunk_lines_point_at_the_extracted_text():
    doc, chunks = _word(p("Top", "Heading1") + p("first") + p("second"))
    lines = doc.text.splitlines()
    assert lines[chunks[0].start_line - 1] == "first" and lines[chunks[0].end_line - 1] == "second"
