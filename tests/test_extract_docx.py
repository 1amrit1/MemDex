"""`memdex.extract_docx`: Word documents built from raw XML in the test (no binary fixture, no corpus file).

Every refusal is checked for its code, status and exact message (runbook 10.9: the message is the product).
"""

from __future__ import annotations

import zipfile
import io

import pytest

from docx_fixtures import (
    CFB_ENCRYPTED, CFB_LEGACY, CFB_MAGIC, MACRO_CT, NOT_A_ZIP, SHEET_CT, W, drawing, heading_styles, make_docx, notes_xml,
    numbering_xml, p, run, simple_docx, styles_xml, table, textbox, zip_without_main,
)
from memdex import extract, extract_docx
from memdex.extract import ExtractError, kind_of, read_document
from memdex.extract_docx import extract_docx as read


def _blocks(doc):
    return [(b.kind, b.level, b.title) for b in doc.blocks]


def _headings(doc):
    return [(b.level, b.title) for b in doc.blocks if b.kind == "heading"]


def _doc(body, **kw):
    kw.setdefault("styles_xml", styles_xml(heading_styles()))
    return read(make_docx(body, **kw), "t.docx")


def _refusal(data, name="t.docx"):
    with pytest.raises(ExtractError) as err:
        read(data, name)
    return err.value


# ---- headings ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("lowercase", [False, True])
def test_a_style_named_heading_n_is_level_n_even_with_no_outline_level(lowercase):
    doc = _doc(p("Top", "Heading1") + p("body") + p("Sub", "Heading2"), styles_xml=styles_xml(heading_styles(lowercase)))
    assert _headings(doc) == [(1, "Top"), (2, "Sub")]
    assert doc.text.splitlines()[0] == "# Top"


def test_a_style_outline_level_makes_a_heading_whatever_the_style_is_called():
    custom = '<w:style w:type="paragraph" w:styleId="Chapter"><w:name w:val="Chapter"/><w:pPr><w:outlineLvl w:val="1"/></w:pPr></w:style>'
    assert _headings(_doc(p("Intro", "Chapter"), styles_xml=styles_xml(custom))) == [(2, "Intro")]


def test_a_direct_outline_level_on_the_paragraph_wins():
    assert _headings(_doc(p("Direct", outline=2))) == [(3, "Direct")]
    assert _headings(_doc(p("Body again", "Heading1", outline=9) + p("x"))) == []


def test_a_custom_style_based_on_heading_2_is_level_2():
    custom = '<w:style w:type="paragraph" w:styleId="Mine"><w:name w:val="Mine"/><w:basedOn w:val="Heading2"/></w:style>'
    assert _headings(_doc(p("Mine", "Mine"), styles_xml=styles_xml(heading_styles(), custom))) == [(2, "Mine")]


def test_outline_level_9_is_body_text():
    custom = '<w:style w:type="paragraph" w:styleId="Plain"><w:name w:val="Plain"/><w:pPr><w:outlineLvl w:val="9"/></w:pPr></w:style>'
    assert _headings(_doc(p("flat", "Plain"), styles_xml=styles_xml(custom))) == []


def test_title_is_body_text():
    doc = _doc(p("Report", "Title") + p("Chapter", "Heading1"))
    assert _blocks(doc) == [("para", 0, ""), ("heading", 1, "Chapter")]


def test_an_empty_heading_is_dropped():
    doc = _doc(p("", "Heading1") + p("Real", "Heading1") + p("text"))
    assert _headings(doc) == [(1, "Real")]


def test_toc_paragraphs_are_skipped():
    toc = '<w:style w:type="paragraph" w:styleId="TOC1"><w:name w:val="toc 1"/></w:style>'
    doc = _doc(p("Contents line", "TOC1") + p("Body"), styles_xml=styles_xml(heading_styles(), toc))
    assert "Contents line" not in doc.text


def test_a_heading_style_inside_a_table_or_text_box_is_plain_text():
    body = table([[p("In a table", "Heading1")]] * 2) + p(textbox("not a heading")) + p("Real", "Heading1")
    doc = _doc(body.replace("not a heading", "boxed"))
    assert _headings(doc) == [(1, "Real")]
    assert "In a table" in doc.text and "boxed" in doc.text


def test_a_basedon_cycle_ends():
    a = '<w:style w:type="paragraph" w:styleId="A"><w:name w:val="A"/><w:basedOn w:val="B"/></w:style>'
    b = '<w:style w:type="paragraph" w:styleId="B"><w:name w:val="B"/><w:basedOn w:val="A"/></w:style>'
    assert _headings(_doc(p("loop", "A"), styles_xml=styles_xml(a, b))) == []


def test_levels_4_to_9_stay_content_with_their_hash_marks():
    doc = _doc(p("Deep", "Heading4") + p("Deeper", "Heading9"))
    assert doc.text.splitlines() == ["#### Deep", "", "###### Deeper"]
    assert [b.level for b in doc.blocks] == [4, 9]


# ---- text ----------------------------------------------------------------------------------------------

def test_split_runs_join_and_a_tab_is_a_space():
    doc = _doc(p("<w:r><w:t>Hel</w:t></w:r><w:r><w:t>lo</w:t><w:tab/><w:t>there</w:t></w:r>"))
    assert doc.text == "Hello there"


def test_a_line_break_stays_in_the_same_block_and_a_double_one_leaves_no_blank_line():
    doc = _doc(p("<w:r><w:t>one</w:t><w:br/><w:t>two</w:t><w:br/><w:br/><w:t>three</w:t></w:r>"))
    assert doc.text.splitlines() == ["one", "two", "three"]
    assert len(doc.blocks) == 1 and (doc.blocks[0].start_line, doc.blocks[0].end_line) == (1, 3)


def test_hyphens():
    doc = _doc(p("<w:r><w:t>well</w:t><w:noBreakHyphen/><w:t>known</w:t><w:softHyphen/><w:t>ish</w:t></w:r>"))
    assert doc.text == "well-knownish"


def test_characters_splitlines_splits_on_never_split_a_line():
    doc = _doc(p("a b c d e f") + p("x\x85y"))
    assert len(doc.text.splitlines()) == len(doc.text.split("\n")) == 3
    assert doc.blocks[-1].end_line == len(doc.text.splitlines())


def test_hyperlink_smarttag_inline_sdt_and_simple_field_text_is_kept():
    body = p(
        '<w:hyperlink w:anchor="x"><w:r><w:t>link </w:t></w:r></w:hyperlink>'
        '<w:smartTag w:uri="u" w:element="e"><w:r><w:t>tag </w:t></w:r></w:smartTag>'
        '<w:sdt><w:sdtPr><w:alias w:val="hidden alias"/></w:sdtPr><w:sdtContent><w:r><w:t>control </w:t></w:r></w:sdtContent></w:sdt>'
        '<w:fldSimple w:instr="PAGE"><w:r><w:t>field</w:t></w:r></w:fldSimple>'
    )
    doc = _doc(body)
    assert doc.text == "link tag control field"


def test_field_code_hidden_text_and_symbols_are_dropped():
    body = p(
        "<w:r><w:instrText> HYPERLINK secret </w:instrText></w:r>" + run("shown ") + run("hidden ", vanish=True)
        + '<w:r><w:sym w:font="Wingdings" w:char="F0FC"/></w:r>' + run("end")
    )
    assert _doc(body).text == "shown end"


def test_math_text_is_kept():
    body = '<w:p><m:oMath><m:r><m:t>x+1</m:t></m:r></m:oMath></w:p>'
    assert _doc(body).text == "x+1"


def test_a_block_level_content_control_is_read():
    body = f"<w:sdt><w:sdtContent>{p('Inside', 'Heading1')}{p('wrapped')}</w:sdtContent></w:sdt>"
    assert _headings(_doc(body)) == [(1, "Inside")]


# ---- tracked changes -----------------------------------------------------------------------------------

def test_tracked_changes_are_read_as_accepted_with_one_warning():
    body = p(
        '<w:ins w:id="1"><w:r><w:t>added </w:t></w:r></w:ins><w:del w:id="2"><w:r><w:delText>removed </w:delText></w:r></w:del>'
        '<w:moveTo w:id="3"><w:r><w:t>moved-in </w:t></w:r></w:moveTo><w:moveFrom w:id="4"><w:r><w:t>moved-out </w:t></w:r></w:moveFrom>'
        + run("kept")
    )
    doc = _doc(body)
    assert doc.text == "added moved-in kept"
    [w] = doc.warnings
    assert (w["code"], w["status"]) == ("docx_tracked_changes", 200)
    assert w["message"] == (
        "t.docx has tracked changes that are not accepted yet; MemDex indexed it as if all of them were accepted "
        "(deleted text left out). Accept or reject the changes in Word and add it again if that is not what you mean."
    )


def test_a_formatting_only_revision_gives_no_warning():
    body = p('<w:r><w:rPr><w:b/><w:rPrChange w:id="1"><w:rPr/></w:rPrChange></w:rPr><w:t>bold now</w:t></w:r>')
    assert _doc(body).warnings == ()


def test_tracked_changes_in_a_footnote_count():
    doc = _doc(p("body"), footnotes_xml=notes_xml("footnote", (1, "", None)).replace("<w:p/>", "").replace(
        "</w:footnote>", '<w:p><w:ins w:id="9"><w:r><w:t>n</w:t></w:r></w:ins></w:p></w:footnote>'))
    assert [w["code"] for w in doc.warnings] == ["docx_tracked_changes"]


# ---- text boxes, notes, parts that are not indexed -----------------------------------------------------

def test_a_text_box_is_read_once_after_its_paragraph():
    doc = _doc(p(run("anchor ") + textbox("boxed words")) + p("next"))
    assert doc.text.splitlines() == ["anchor", "", "boxed words", "", "next"]
    assert doc.text.count("boxed words") == 1


def test_footnotes_come_at_the_end_under_their_own_section_and_separators_are_ignored():
    fn = notes_xml("footnote", (-1, "", "separator"), (0, "", "continuationSeparator"), (1, "First note", None), (2, "Second", None))
    doc = _doc(p("Body", "Heading1") + p("text"), footnotes_xml=fn)
    assert doc.text.splitlines()[-5:] == ["# Footnotes", "", "[1] First note", "", "[2] Second"]
    assert _headings(doc) == [(1, "Body"), (1, "Footnotes")]
    assert "[1] First note" in doc.text and "[2] Second" in doc.text and "separator" not in doc.text


def test_endnotes_get_their_own_section():
    doc = _doc(p("x"), endnotes_xml=notes_xml("endnote", (1, "An endnote", None)))
    assert _headings(doc) == [(1, "Endnotes")] and "[1] An endnote" in doc.text


def test_comments_headers_and_footers_are_not_indexed():
    doc = _doc(
        p("visible"),
        comments_xml=f'<w:comments xmlns:w="{W}"><w:comment w:id="0">{p("COMMENT-MARKER")}</w:comment></w:comments>',
        header_xml=f'<w:hdr xmlns:w="{W}">{p("HEADER-MARKER")}</w:hdr>',
        footer_xml=f'<w:ftr xmlns:w="{W}">{p("FOOTER-MARKER")}</w:ftr>',
    )
    assert doc.text == "visible"


# ---- tables and lists ----------------------------------------------------------------------------------

def test_a_2x2_table_is_two_pipe_lines_in_one_block():
    doc = _doc(table([["a", "b"], ["c", "d"]]))
    assert doc.text.splitlines() == ["| a | b |", "| c | d |"]
    assert _blocks(doc) == [("table", 0, "")]


def test_a_pipe_in_a_cell_is_escaped():
    assert _doc(table([["a|b", "c"], ["d", "e"]])).text.splitlines()[0] == "| a\\|b | c |"


def test_a_vertical_merge_continuation_is_empty():
    body = table([["h1", "h2"], ["top", "x"], ["", "y"]], merges={(1, 0): "restart", (2, 0): "continue"})
    assert _doc(body).text.splitlines() == ["| h1 | h2 |", "| top | x |", "|  | y |"]


def test_a_grid_span_cell_is_written_once():
    row = '<w:tr><w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr>' + p("wide") + "</w:tc></w:tr>"
    body = f"<w:tbl>{row}{row.replace('wide', 'wide2')}</w:tbl>"
    assert _doc(body).text.splitlines() == ["| wide |", "| wide2 |"]


def test_a_nested_table_is_flattened_into_its_cell():
    inner = table([["i1", "i2"], ["i3", "i4"]])
    body = table([[p("outer") + inner, "side"], ["r2", "r2b"]])
    lines = _doc(body).text.splitlines()
    assert lines[0].startswith("| outer ") and "i1" in lines[0] and "i4" in lines[0] and lines[0].endswith("| side |")
    assert len(lines) == 2


def test_a_1x1_table_is_unwrapped_into_paragraphs():
    doc = _doc(table([[p("framed one") + p("framed two")]]))
    assert doc.text.splitlines() == ["framed one", "", "framed two"]
    assert [b.kind for b in doc.blocks] == ["para", "para"]


def test_an_all_empty_table_emits_nothing():
    doc = _doc(table([["", ""], ["", ""]]) + p("after"))
    assert doc.text == "after"


def test_bullets_and_numbers_with_a_counter_that_restarts_below_a_shallower_item():
    num = numbering_xml((1, "bullet"), (2, "decimal"))
    body = (
        p("bullet", numpr=(1, 0)) + p("one", numpr=(2, 0)) + p("one-a", numpr=(2, 1)) + p("one-b", numpr=(2, 1))
        + p("two", numpr=(2, 0)) + p("two-a", numpr=(2, 1))
    )
    assert _doc(body, numbering_xml=num).text.split("\n\n") == [
        "- bullet", "1. one", "  1. one-a", "  2. one-b", "2. two", "  1. two-a",
    ]


def test_a_list_defined_by_a_paragraph_style_keeps_its_markers():
    """"List Bullet" / "List Number" keep numPr in styles.xml, not on the paragraph; a style based on one inherits it."""
    def style(sid, num_id, based=None):
        b = f'<w:basedOn w:val="{based}"/>' if based else ""
        n = f'<w:pPr><w:numPr><w:numId w:val="{num_id}"/></w:numPr></w:pPr>' if num_id else ""
        return f'<w:style w:type="paragraph" w:styleId="{sid}"><w:name w:val="{sid}"/>{b}{n}</w:style>'

    styles = styles_xml(heading_styles(), style("ListBullet", 1), style("ListNumber", 2), style("MyBullet", 0, "ListBullet"))
    body = p("dot", "ListBullet") + p("mine", "MyBullet") + p("first", "ListNumber") + p("second", "ListNumber") + p("plain")
    doc = _doc(body, styles_xml=styles, numbering_xml=numbering_xml((1, "bullet"), (2, "decimal")))
    assert doc.text.split("\n\n") == ["- dot", "- mine", "1. first", "2. second", "plain"]


def test_a_list_item_that_is_a_heading_style_is_a_heading():
    doc = _doc(p("Numbered heading", "Heading1", numpr=(1, 0)), numbering_xml=numbering_xml((1, "decimal")))
    assert doc.text == "# Numbered heading"


# ---- refusals ------------------------------------------------------------------------------------------

CORRUPT = (
    "{n} is damaged or is not a real Word .docx document, so MemDex cannot read it. "
    "Open it in Word and save it again, or export it again, and add the new copy."
)


def _malformed(part_bytes: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(make_docx(p("x"))), "r") as src, zipfile.ZipFile(buf, "w") as out:
        for info in src.infolist():
            out.writestr(info.filename, part_bytes if info.filename == "word/document.xml" else src.read(info))
    return buf.getvalue()


@pytest.mark.parametrize("data", [
    NOT_A_ZIP,
    b"",
    zip_without_main(),
    _malformed(b"<w:document"),
    _malformed(b'<?xml version="1.0"?><!DOCTYPE d [<!ENTITY e "boom">]><w:document xmlns:w="x">&e;</w:document>'),
    _malformed(f'<w:document xmlns:w="{W}"/>'.encode()),  # no body
    make_docx(p("x"), main_content_type=SHEET_CT),
    CFB_MAGIC + bytes(600),  # an OLE2 container that is neither encrypted nor Word
])
def test_a_damaged_or_foreign_file_is_docx_corrupt(data):
    err = _refusal(data, "broken.docx")
    assert (err.code, err.status) == ("docx_corrupt", 422)
    assert err.message == CORRUPT.format(n="broken.docx")


def test_a_password_protected_document_is_docx_encrypted():
    err = _refusal(CFB_ENCRYPTED, "locked.docx")
    assert (err.code, err.status) == ("docx_encrypted", 422)
    assert err.message == (
        "locked.docx is password-protected (encrypted), so MemDex cannot read it. Open it in Word with the password, "
        "remove the password (File > Info > Protect Document), save it, and add that copy."
    )


def test_a_word_97_file_renamed_docx_is_docx_legacy():
    err = _refusal(CFB_LEGACY, "old.docx")
    assert (err.code, err.status) == ("docx_legacy", 422)
    assert err.message == (
        "old.docx is really an older Word 97-2003 file with a .docx name, so MemDex cannot read it. "
        "Open it in Word, use Save As > Word Document (.docx), and add that."
    )


def test_a_file_over_the_size_limit_is_docx_too_large(monkeypatch):
    monkeypatch.setattr(extract_docx, "MAX_DOCX_BYTES", 1024 * 1024)
    err = _refusal(b"\x00" * (3 * 1024 * 1024), "big.docx")
    assert (err.code, err.status) == ("docx_too_large", 413)
    assert err.message == (
        "big.docx is 3 MB; MemDex reads Word documents up to 1 MB. Remove large pictures, or split it into smaller "
        "documents, and add those."
    )


def test_a_file_one_byte_over_the_limit_is_not_reported_at_it(monkeypatch):
    monkeypatch.setattr(extract_docx, "MAX_DOCX_BYTES", 1024 * 1024)
    err = _refusal(b"\x00" * (1024 * 1024 + 1), "big.docx")
    assert err.code == "docx_too_large"
    assert err.message.startswith("big.docx is 2 MB; MemDex reads Word documents up to 1 MB.")


def test_a_part_one_byte_over_the_limit_is_not_reported_at_it(monkeypatch):
    monkeypatch.setattr(extract_docx, "MAX_DOCX_XML_BYTES", 1024 * 1024)
    err = extract_docx._too_big_part("big.docx", 1024 * 1024 + 1)
    assert err.message.startswith("big.docx unpacks to 2 MB of document text and markup; MemDex reads up to 1 MB.")


def test_a_part_that_declares_too_much_is_docx_too_large(monkeypatch):
    monkeypatch.setattr(extract_docx, "MAX_DOCX_XML_BYTES", 100)
    err = _refusal(make_docx(p("x" * 500)), "big.docx")
    assert (err.code, err.status) == ("docx_too_large", 413)
    assert err.message.startswith("big.docx unpacks to ") and "of document text and markup; MemDex reads up to " in err.message


def test_a_part_that_declares_less_than_it_holds_is_corrupt_without_being_read_whole():
    # a zip bomb tells the truth about nothing: zipfile stops at the declared size and fails the CRC
    good = make_docx(p("x"))
    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(good)) as src, zipfile.ZipFile(buf, "w") as out:
        for info in src.infolist():
            out.writestr(info, src.read(info))
    raw = bytearray(buf.getvalue())
    at = raw.rindex(b"PK", 0, raw.rindex(b"word/document.xml"))  # that part's central directory entry
    raw[at + 24:at + 28] = (1).to_bytes(4, "little")  # declared uncompressed size: 1 byte
    err = _refusal(bytes(raw))
    assert err.code == "docx_corrupt"


def test_too_much_text_is_docx_too_long(monkeypatch):
    monkeypatch.setattr(extract_docx, "MAX_DOCX_CHARS", 50)
    err = _refusal(make_docx(p("word " * 40)), "book.docx")
    assert (err.code, err.status) == ("docx_too_long", 413)
    assert err.message == (
        "book.docx holds 199 characters of text; MemDex reads Word documents up to 50. Split it into parts and add those."
    )


@pytest.mark.parametrize("n, phrase", [(1, "only an image (1)"), (3, "only images (3)")])
def test_a_document_of_only_images_is_docx_image_only(n, phrase):
    err = _refusal(make_docx("".join(p(drawing()) for _ in range(n))), "scan.docx")
    assert (err.code, err.status) == ("docx_image_only", 422)
    assert err.message == (
        f"scan.docx has no text MemDex can read: it holds {phrase}, and MemDex has no OCR. "
        "Add the text itself, or run OCR on the images, and add it again."
    )


def test_an_empty_body_is_docx_no_text():
    err = _refusal(make_docx(p("") + p("   ")), "empty.docx")
    assert (err.code, err.status) == ("docx_no_text", 422)
    assert err.message == "empty.docx has no text MemDex can read. Add some text in Word, save it, and add it again."


@pytest.mark.parametrize("n, phrase", [(1, "1 piece"), (2, "2 pieces")])
def test_a_document_of_only_imported_content_is_refused_for_that_reason(n, phrase):
    err = _refusal(make_docx('<w:altChunk r:id="x" xmlns:r="r"/>' * n), "page.docx")
    assert (err.code, err.status) == ("docx_altchunk_only", 422)
    assert err.message == (
        f"page.docx holds only content imported from another format ({phrase}), which MemDex cannot read, so it has "
        "no text MemDex can read. Open it in Word, save it again, and add the new copy."
    )


@pytest.mark.parametrize("n, phrase", [(1, "1 piece"), (2, "2 pieces")])
def test_imported_content_is_a_warning_and_the_rest_is_indexed(n, phrase):
    doc = _doc(p("kept") + '<w:altChunk r:id="x" xmlns:r="r"/>' * n)
    [w] = doc.warnings
    assert (w["code"], w["status"]) == ("docx_altchunk", 200)
    assert w["message"] == (
        f"t.docx contains {phrase} of content imported from another format, which MemDex cannot read; the rest "
        "was indexed. Open it in Word, save it again, and add the new copy."
    )


def test_a_bug_in_the_walker_is_not_blamed_on_the_file(monkeypatch):
    def boom(self, parent, heading_ok):
        raise RuntimeError("walker bug")

    monkeypatch.setattr(extract_docx._Walker, "blocks", boom)
    with pytest.raises(RuntimeError, match="walker bug"):
        read(make_docx(p("x")), "t.docx")


# ---- namespaces, macros, contract ----------------------------------------------------------------------

def test_a_strict_namespace_document_reads_like_its_transitional_twin():
    body = p("Top", "Heading1") + p("text")
    strict = read(make_docx(body, styles_xml=styles_xml(heading_styles(), strict=True), strict=True), "s.docx")
    plain = read(make_docx(body, styles_xml=styles_xml(heading_styles())), "s.docx")
    assert strict.text == plain.text and _blocks(strict) == _blocks(plain)


def test_a_macro_enabled_main_part_is_read_as_text():
    doc = read(make_docx(p("macro doc"), main_content_type=MACRO_CT), "m.docx")
    assert doc.text == "macro doc"


def test_bytes_and_a_path_give_the_same_document(tmp_path):
    data = simple_docx(("Top", "Heading1"), ("body", None))
    f = tmp_path / "a.docx"
    f.write_bytes(data)
    assert read(f, "a.docx") == read(data, "a.docx")
    assert read(data, "a.docx").content_hash == read(data, "a.docx").content_hash


def test_every_block_range_lies_inside_the_text_and_starts_on_a_real_line():
    doc = _doc(p("A", "Heading1") + table([["a", "b"], ["c", "d"]]) + p("tail") + p("B", "Heading2") + p("more"))
    lines = doc.text.splitlines()
    for b in doc.blocks:
        assert 1 <= b.start_line <= b.end_line <= len(lines)
        assert lines[b.start_line - 1].strip()


def test_kind_of_and_read_document_know_docx(tmp_path):
    assert kind_of("a.DOCX") == "docx" and kind_of("a.doc") == "text" and kind_of("a.docm") == "text"
    f = tmp_path / "x.docx"
    f.write_bytes(simple_docx(("Top", "Heading1"), ("body", None)))
    doc = read_document(f)
    assert doc.blocks and doc.blocks[0].title == "Top"
    assert extract.missing_support(["x.docx"]) is None
