import pytest

from memdex.projects import ProjectError, create_folder, create_project, list_projects, save_upload, validate_filename, validate_folder, validate_name


def test_validate_names():
    assert validate_name("  My Notes 2026 ") == "My Notes 2026"
    for bad in ("", ".hidden", "a/b", "x" * 64, "trailing.", "a..b", "semi;colon"):
        with pytest.raises(ProjectError):
            validate_name(bad)
    assert validate_folder("") == "" and validate_folder("\\notes\\2026\\") == "notes/2026"
    with pytest.raises(ProjectError):
        validate_folder("notes/../etc")


def test_validate_filename_types():
    assert validate_filename("C:\\Users\\me\\Plan.MD") == "Plan.MD"
    assert validate_filename("notes (final).txt") == "notes (final).txt"
    assert validate_filename("report.PDF") == "report.PDF"
    assert validate_filename("Budget.XLSX") == "Budget.XLSX"
    assert validate_filename("doc.docx") == "doc.docx" and validate_filename("Plan.DOCX") == "Plan.DOCX"
    for bad in ("notes.rtf",):
        with pytest.raises(ProjectError) as err:
            validate_filename(bad)
        assert err.value.status == 415 and err.value.code == "unsupported_type"
        assert str(err.value) == (f"{bad}: MemDex reads .md, .txt, .pdf, .xlsx and .docx files. "
                                  "Save it as PDF, Word (.docx) or plain text and add that.")
    for bad, what in (("old.doc", "Word 97-2003 .doc"), ("macros.docm", "macro-enabled .docm")):
        with pytest.raises(ProjectError) as err:
            validate_filename(bad)
        assert err.value.status == 415 and err.value.code == "unsupported_type"
        assert str(err.value) == (f"{bad}: MemDex reads Word documents saved as .docx, not {what}. "
                                  "Open it in Word, use Save As > Word Document (.docx), and add that.")
    for bad, what in (("old.xls", ".xls"), ("book.xlsm", "macro-enabled .xlsm"), ("book.xlsb", "binary .xlsb")):
        with pytest.raises(ProjectError) as err:
            validate_filename(bad)
        assert err.value.status == 415 and err.value.code == "unsupported_type"
        assert str(err.value) == (f"{bad}: MemDex reads Excel workbooks saved as .xlsx, not {what}. "
                                  "Open it in Excel, use Save As > Excel Workbook (.xlsx), and add that.")
    for bad in (".env", "x.md.", "bad:name.md"):
        with pytest.raises(ProjectError) as err:
            validate_filename(bad)
        assert err.value.status == 400


def test_projects_folders_and_uploads(tmp_cfg):
    _, load = tmp_cfg
    cfg = load()
    assert list_projects(cfg) == []
    path, created = create_project(cfg, "Travel")
    assert created and path == cfg.sources_dir / "Travel"
    assert create_project(cfg, "Travel")[1] is False

    fpath, created = create_folder(cfg, "Travel", "2026/sunshine coast")
    assert created and fpath == path / "2026" / "sunshine coast"
    with pytest.raises(ProjectError):
        create_folder(cfg, "Nope", "x")

    saved = save_upload(cfg, "Travel", "2026/sunshine coast", "plan.md", b"# Plan\n\nferry at 9\n")
    assert saved["rel_path"] == "2026/sunshine coast/plan.md" and saved["replaced"] is False
    assert save_upload(cfg, "Travel", "2026/sunshine coast", "plan.md", b"# Plan v2\n")["replaced"] is True
    save_upload(cfg, "Travel", "", "root.txt", b"plain text")
    with pytest.raises(ProjectError):
        save_upload(cfg, "Travel", "", "empty.md", b"   \n")
    with pytest.raises(ProjectError):
        save_upload(cfg, "Travel", "", "huge.md", b"x" * (10 * 1024 * 1024 + 1))

    [p] = list_projects(cfg)
    assert p["name"] == "Travel" and p["files"] == 2 and p["folders"] == ["2026", "2026/sunshine coast"]

    # the project is now a source, picked up on the next config load
    cfg2 = load()
    [src] = cfg2.project_sources()
    assert src.name == "Travel" and src.kind == "project" and src.types == ("md", "txt", "pdf", "xlsx", "docx") and src.collection_for("any/file.md") == "docs"


# ---- Word documents (M7 Word, P1-12) -------------------------------------------------------------------------------

import os  # noqa: E402

from docx_fixtures import CFB_ENCRYPTED, NOT_A_ZIP, heading_styles, make_docx, p, styles_xml  # noqa: E402


def _good_docx():
    return make_docx(p("Plan", "Heading1") + p("ferry at nine"), styles_xml=styles_xml(heading_styles()))


def test_a_good_docx_is_saved_and_an_11_mb_one_is_accepted_over_the_text_cap(tmp_cfg):
    _, load = tmp_cfg
    cfg = load()
    create_project(cfg, "Travel")
    saved = save_upload(cfg, "Travel", "", "plan.docx", _good_docx())
    assert saved["warnings"] == [] and (cfg.sources_dir / "Travel" / "plan.docx").exists()
    big = make_docx(p("ferry at nine"), extra_parts={"word/media/image1.bin": os.urandom(11 * 1024 * 1024)})
    assert len(big) > 10 * 1024 * 1024  # a text file this size would be refused
    assert save_upload(cfg, "Travel", "", "big.docx", big)["bytes"] == len(big)


def test_a_refused_docx_writes_nothing(tmp_cfg, monkeypatch):
    from memdex import extract_docx

    _, load = tmp_cfg
    cfg = load()
    create_project(cfg, "Travel")
    for name, data, code, status in (("locked.docx", CFB_ENCRYPTED, "docx_encrypted", 422), ("junk.docx", NOT_A_ZIP, "docx_corrupt", 422)):
        with pytest.raises(ProjectError) as err:
            save_upload(cfg, "Travel", "", name, data)
        assert (err.value.code, err.value.status) == (code, status)
    monkeypatch.setattr(extract_docx, "MAX_DOCX_BYTES", 100)
    with pytest.raises(ProjectError) as err:
        save_upload(cfg, "Travel", "", "big.docx", _good_docx())
    assert (err.value.code, err.value.status) == ("docx_too_large", 413)
    assert list((cfg.sources_dir / "Travel").glob("*.docx")) == []


def test_tracked_changes_in_an_upload_come_back_as_a_warning_on_the_saved_file(tmp_cfg):
    _, load = tmp_cfg
    cfg = load()
    create_project(cfg, "Travel")
    body = p('<w:ins w:id="1"><w:r><w:t>added</w:t></w:r></w:ins>')
    saved = save_upload(cfg, "Travel", "", "edited.docx", make_docx(body))
    assert saved["warnings"][0]["code"] == "docx_tracked_changes"
