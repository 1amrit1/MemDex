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
    for bad in ("doc.docx",):
        with pytest.raises(ProjectError) as err:
            validate_filename(bad)
        assert err.value.status == 415 and err.value.code == "unsupported_type"
        assert f"{bad}: MemDex reads .md, .txt, .pdf and .xlsx files." in str(err.value) and "Word support is planned" in str(err.value)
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
    assert src.name == "Travel" and src.kind == "project" and src.types == ("md", "txt", "pdf", "xlsx") and src.collection_for("any/file.md") == "docs"
