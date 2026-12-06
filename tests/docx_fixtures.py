"""Word documents built in the test, from raw XML and the standard library, so no binary fixture is committed
and no corpus file is read. Only the parts a test names are written; everything else is absent on purpose.

The shapes follow what the real files carry (runbook 10.9, P1-12 plan I13): heading styles that have a NAME
(`Heading 1`, or lowercase `heading 1`) and no outline level, which is why `heading_styles()` writes none.
"""

from __future__ import annotations

import io
import zipfile
from xml.sax.saxutils import escape

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W_STRICT = "http://purl.oclc.org/ooxml/wordprocessingml/main"
MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
OD = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
OD_STRICT = "http://purl.oclc.org/ooxml/officeDocument/relationships"
MAIN_CT = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
MACRO_CT = "application/vnd.ms-word.document.macroEnabled.main+xml"
SHEET_CT = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"

CFB_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
# Stubs, not real files: making a genuine encrypted .docx needs Word, and the QA request asks ASOH to try one.
CFB_ENCRYPTED = CFB_MAGIC + b"\x00" * 504 + "EncryptionInfo".encode("utf-16-le") + "EncryptedPackage".encode("utf-16-le")
CFB_LEGACY = CFB_MAGIC + b"\x00" * 504 + "WordDocument".encode("utf-16-le")
NOT_A_ZIP = b"this is plainly not a Word document, just some text"


def p(text: str = "", style: str | None = None, numpr: tuple[int, int] | None = None, outline: int | None = None) -> str:
    """A paragraph holding one run. `text` may already be markup when it starts with `<`."""
    ppr = ""
    if style:
        ppr += f'<w:pStyle w:val="{style}"/>'
    if numpr:
        ppr += f'<w:numPr><w:ilvl w:val="{numpr[1]}"/><w:numId w:val="{numpr[0]}"/></w:numPr>'
    if outline is not None:
        ppr += f'<w:outlineLvl w:val="{outline}"/>'
    body = text if text.startswith("<") else run(text)
    return f"<w:p>{'<w:pPr>' + ppr + '</w:pPr>' if ppr else ''}{body}</w:p>"


def run(text: str, vanish: bool = False) -> str:
    rpr = "<w:rPr><w:vanish/></w:rPr>" if vanish else ""
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def table(rows: list[list[str]], merges: dict[tuple[int, int], str] | None = None) -> str:
    """`merges` maps (row, col) to "restart" / "continue" for a vertical merge; spans are written by the test."""
    out = ["<w:tbl>"]
    for r, row in enumerate(rows):
        out.append("<w:tr>")
        for c, cell in enumerate(row):
            tcpr = ""
            if merges and (r, c) in merges:
                tcpr = '<w:tcPr><w:vMerge w:val="restart"/></w:tcPr>' if merges[(r, c)] == "restart" else "<w:tcPr><w:vMerge/></w:tcPr>"
            out.append(f"<w:tc>{tcpr}{cell if cell.startswith('<w:') else p(cell)}</w:tc>")
        out.append("</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def textbox(text: str) -> str:
    """A run holding a text box the way Word writes one: the `Choice` copy and the `Fallback` copy of it."""
    inner = f"<w:txbxContent>{p(text)}</w:txbxContent>"
    return (
        '<w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing><a:graphic xmlns:a="a"><a:graphicData>'
        f"<wps:wsp xmlns:wps=\"wps\"><wps:txbx>{inner}</wps:txbx></wps:wsp></a:graphicData></a:graphic></w:drawing></mc:Choice>"
        f'<mc:Fallback><w:pict><v:shape xmlns:v="v"><v:textbox>{inner}</v:textbox></v:shape></w:pict></mc:Fallback>'
        "</mc:AlternateContent></w:r>"
    )


def drawing() -> str:
    return '<w:r><w:drawing><a:graphic xmlns:a="a"><a:graphicData/></a:graphic></w:drawing></w:r>'


def heading_styles(lowercase: bool = False, outline: bool = False) -> str:
    """Heading 1-9 as styles with names only (the corpus shape); `outline=True` adds outlineLvl as well."""
    out = []
    for n in range(1, 10):
        name = f"heading {n}" if lowercase else f"Heading {n}"
        lvl = f'<w:pPr><w:outlineLvl w:val="{n - 1}"/></w:pPr>' if outline else ""
        out.append(f'<w:style w:type="paragraph" w:styleId="Heading{n}"><w:name w:val="{name}"/>{lvl}</w:style>')
    out.append('<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/></w:style>')
    return "".join(out)


def styles_xml(*styles: str, strict: bool = False) -> str:
    return f'<w:styles xmlns:w="{W_STRICT if strict else W}">{"".join(styles)}</w:styles>'


def numbering_xml(*nums: tuple[int, str]) -> str:
    """One list per (numId, numFmt), all nine levels the same format."""
    out = [f'<w:numbering xmlns:w="{W}">']
    for num_id, fmt in nums:
        out.append(f'<w:abstractNum w:abstractNumId="{num_id}">')
        out.extend(f'<w:lvl w:ilvl="{i}"><w:numFmt w:val="{fmt}"/></w:lvl>' for i in range(9))
        out.append("</w:abstractNum>")
        out.append(f'<w:num w:numId="{num_id}"><w:abstractNumId w:val="{num_id}"/></w:num>')
    out.append("</w:numbering>")
    return "".join(out)


def notes_xml(tag: str, *notes: tuple[int, str, str | None]) -> str:
    """(id, text, type) per note; type is `separator` for a separator."""
    out = [f'<w:{tag}s xmlns:w="{W}">']
    for nid, text, typ in notes:
        attr = f' w:type="{typ}"' if typ else ""
        out.append(f'<w:{tag} w:id="{nid}"{attr}>{p(text) if text else p()}</w:{tag}>')
    out.append(f"</w:{tag}s>")
    return "".join(out)


def make_docx(
    body_xml: str,
    styles_xml: str | None = None,
    numbering_xml: str | None = None,
    footnotes_xml: str | None = None,
    endnotes_xml: str | None = None,
    comments_xml: str | None = None,
    header_xml: str | None = None,
    footer_xml: str | None = None,
    strict: bool = False,
    main_content_type: str = MAIN_CT,
    extra_parts: dict[str, bytes | str] | None = None,
) -> bytes:
    ns = W_STRICT if strict else W
    od = OD_STRICT if strict else OD
    optional = [
        ("styles", "styles.xml", styles_xml, "styles"),
        ("numbering", "numbering.xml", numbering_xml, "numbering"),
        ("footnotes", "footnotes.xml", footnotes_xml, "footnotes"),
        ("endnotes", "endnotes.xml", endnotes_xml, "endnotes"),
        ("comments", "comments.xml", comments_xml, "comments"),
        ("header", "header1.xml", header_xml, "header"),
        ("footer", "footer1.xml", footer_xml, "footer"),
    ]
    rels = "".join(
        f'<Relationship Id="r{i}" Type="{od}/{kind}" Target="{target}"/>'
        for i, (kind, target, xml, _) in enumerate(optional) if xml is not None
    )
    document = (
        f'<w:document xmlns:w="{ns}" xmlns:mc="{MC}" xmlns:m="{M}" xmlns:wps="wps" xmlns:v="v">'
        f"<w:body>{body_xml}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            f'<Default Extension="xml" ContentType="application/xml"/>'
            f'<Override PartName="/word/document.xml" ContentType="{main_content_type}"/></Types>',
        )
        zf.writestr("_rels/.rels", f'<Relationships xmlns="{REL}"><Relationship Id="rId1" Type="{od}/officeDocument" Target="word/document.xml"/></Relationships>')
        zf.writestr("word/_rels/document.xml.rels", f'<Relationships xmlns="{REL}">{rels}</Relationships>')
        zf.writestr("word/document.xml", document)
        for _, target, xml, _label in optional:
            if xml is not None:
                zf.writestr(f"word/{target}", xml)
        for part, data in (extra_parts or {}).items():
            zf.writestr(part, data)
    return buf.getvalue()


def zip_without_main() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hello.txt", "no Word part in here")
    return buf.getvalue()


def simple_docx(*paragraphs: tuple[str, str | None]) -> bytes:
    """A document of (text, style) paragraphs with the heading styles defined."""
    return make_docx("".join(p(t, s) for t, s in paragraphs), styles_xml=styles_xml(heading_styles()))
