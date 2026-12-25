"""P2-04: the `code:` list, `code_index_dir` and their errors. Error strings are literals on purpose: a wording drift must fail."""

from pathlib import Path

import pytest

from memdex import config as config_mod
from memdex.config import (
    CODE_EXCLUDES, CODE_LANGUAGES, CODE_TYPES, ConfigError, check_code_sources, load_config,
)
from memdex.env import SETTING_KEYS, env_overrides


def _cfg(tmp: Path, body: str) -> Path:
    (tmp / "docs").mkdir(exist_ok=True)
    (tmp / "repo").mkdir(exist_ok=True)
    p = tmp / "memdex.yaml"
    p.write_text(body, encoding="utf-8")
    return p


DOCS = "sources:\n  - path: docs\n"


def test_c1_no_code_key_defaults(tmp_path):
    cfg = load_config(_cfg(tmp_path, DOCS))
    assert cfg.code_sources == () and cfg.has_code is False
    assert cfg.code_index_dir == cfg.index_dir.parent / ".index_code"
    assert not cfg.code_index_dir.exists()


def test_c2_docs_sources_unchanged_by_code_block(tmp_path):
    without = load_config(_cfg(tmp_path, DOCS))
    with_code = load_config(_cfg(tmp_path, DOCS + "code:\n  - path: repo\n"))
    assert with_code.sources == without.sources
    assert len(with_code.code_sources) == 1


def test_c3_full_code_entry(tmp_path):
    cfg = load_config(_cfg(tmp_path, "code:\n  - path: repo\n    types: [.PY, Cs]\n    exclude: ['x/**']\n"))
    (s,) = cfg.code_sources
    assert s.path == (tmp_path / "repo").resolve() and s.name == "repo"
    assert s.types == ("py", "cs") and s.include == ("**",)
    assert s.exclude == ("x/**",) + CODE_EXCLUDES
    assert s.kind == "code" and s.collections == () and s.collection_for("a/b.py") == "code"
    assert cfg.has_code is True
    assert load_config(_cfg(tmp_path, "code:\n  - path: repo\n")).code_sources[0].types == ("py",)


def test_c4_builtin_excludes_at_any_depth(tmp_path):
    (s,) = load_config(_cfg(tmp_path, "code:\n  - path: repo\n    types: [py, cs, js]\n")).code_sources
    for rel in ("venv/a.py", "a/venv/b.py", "pkg/__pycache__/x.py", ".index_backup_1/x.py", ".index_code/x.py",
                "node_modules/x.js", "Proj/bin/x.cs"):
        assert s.wants(rel) is False, rel
    for rel in ("memdex/env.py", "tests/test_x.py"):
        assert s.wants(rel) is True, rel


def test_c5_code_entry_with_other_types(tmp_path):
    with pytest.raises(ConfigError) as e:
        load_config(_cfg(tmp_path, "code:\n  - path: repo\n    types: [md]\n"))
    assert str(e.value) == (
        "code source #1 lists type(s) .md that MemDex does not index as code "
        "(code types: .py, .cs, .js, .ts, .ps1, .sql, .sh, .m). Documents (.md) go under `sources:`, not `code:`."
    )
    with pytest.raises(ConfigError) as e:
        load_config(_cfg(tmp_path, "code:\n  - path: repo\n    types: [rb]\n"))
    assert str(e.value) == (
        "code source #1 lists type(s) .rb that MemDex does not index as code "
        "(code types: .py, .cs, .js, .ts, .ps1, .sql, .sh, .m)."
    )


def test_c6_docs_source_with_code_type(tmp_path):
    base = (
        "source #1 lists type(s) {t} that MemDex cannot read (supported: .md, .txt, .pdf, .xlsx, .docx). "
        "Save .xls, .xlsm and .xlsb workbooks as .xlsx, and .doc and .docm documents as .docx."
    )
    with pytest.raises(ConfigError) as e:
        load_config(_cfg(tmp_path, "sources:\n  - path: docs\n    types: [py]\n"))
    assert str(e.value) == base.format(t=".py") + " Code files (.py) go under `code:`, not `sources:`."
    with pytest.raises(ConfigError) as e:
        load_config(_cfg(tmp_path, "sources:\n  - path: docs\n    types: [xls]\n"))
    assert str(e.value) == base.format(t=".xls")


def test_c7_names(tmp_path):
    with pytest.raises(ConfigError) as e:
        load_config(_cfg(tmp_path, "code:\n  - {path: repo, name: MemDex}\n  - {path: repo, name: memdex}\n"))
    assert str(e.value) == (
        "code source #2 name 'memdex' is already used by code source #1; each code source needs its own name, "
        "because the name prefixes its cited paths."
    )
    for bad in ("a/b", "a\\b"):
        with pytest.raises(ConfigError) as e:
            load_config(_cfg(tmp_path, f"code:\n  - {{path: repo, name: '{bad}'}}\n"))
        assert str(e.value) == (
            f"code source #1 name '{bad}' contains a slash; the name prefixes cited paths "
            "(name/path/to/file.py), so it must be one word."
        )


def test_c8_collections_refused(tmp_path):
    with pytest.raises(ConfigError) as e:
        load_config(_cfg(tmp_path, "code:\n  - path: repo\n    collections: []\n"))
    assert str(e.value) == (
        "code source #1 has 'collections', but code is not routed: every code chunk is in collection 'code'. "
        "Remove the 'collections' key."
    )


def test_c9_missing_folder_fails_late(tmp_path):
    cfg = load_config(_cfg(tmp_path, "code:\n  - path: gone\n"))
    with pytest.raises(ConfigError) as e:
        check_code_sources(cfg)
    assert str(e.value) == f"code source #1 path is not a folder: {(tmp_path / 'gone').resolve()}"
    check_code_sources(load_config(_cfg(tmp_path, "code:\n  - path: repo\n")))


def test_c10_code_index_dir_precedence(tmp_path, monkeypatch):
    assert load_config(_cfg(tmp_path, DOCS)).code_index_dir == (tmp_path / ".index_code").resolve()
    assert load_config(_cfg(tmp_path, DOCS + "code_index_dir: ci\n")).code_index_dir == (tmp_path / "ci").resolve()
    monkeypatch.setenv("MEMDEX_CODE_INDEX_DIR", "fromenv")
    assert load_config(_cfg(tmp_path, DOCS + "code_index_dir: ci\n")).code_index_dir == (tmp_path / "fromenv").resolve()
    monkeypatch.delenv("MEMDEX_CODE_INDEX_DIR")
    monkeypatch.setenv("MEMDEX_INDEX_DIR", "idx")
    assert load_config(_cfg(tmp_path, DOCS)).code_index_dir == (tmp_path / "idx_code").resolve()
    # F3: an empty or null value is "unset", for yaml and for env (an empty env falls through to the yaml value)
    monkeypatch.delenv("MEMDEX_INDEX_DIR")
    for empty in ('code_index_dir: ""\n', "code_index_dir:\n"):
        assert load_config(_cfg(tmp_path, DOCS + empty)).code_index_dir == (tmp_path / ".index_code").resolve()
    monkeypatch.setenv("MEMDEX_CODE_INDEX_DIR", "")
    assert load_config(_cfg(tmp_path, DOCS + "code_index_dir: ci\n")).code_index_dir == (tmp_path / "ci").resolve()
    assert load_config(_cfg(tmp_path, DOCS)).code_index_dir == (tmp_path / ".index_code").resolve()


def test_c10b_docs_only_root_index_dir_still_loads(tmp_path, monkeypatch):
    """F1: an index folder at a drive root derives `E:\\_code`, inside itself. A docs-only config must load as at HEAD."""
    root = tmp_path.anchor
    monkeypatch.setenv("MEMDEX_INDEX_DIR", root)
    cfg = load_config(_cfg(tmp_path, DOCS))
    assert cfg.index_dir == Path(root) and cfg.has_code is False
    # the real setup is unchanged, and an explicit overlap is still refused (C11) even without a `code:` list
    monkeypatch.setenv("MEMDEX_INDEX_DIR", ".index")
    assert load_config(_cfg(tmp_path, DOCS)).code_index_dir == (tmp_path / ".index_code").resolve()
    monkeypatch.setenv("MEMDEX_INDEX_DIR", root)
    monkeypatch.setenv("MEMDEX_CODE_INDEX_DIR", str(Path(root) / "sub"))
    with pytest.raises(ConfigError, match="must be a separate folder"):
        load_config(_cfg(tmp_path, DOCS))
    # a code list on a root index folder is refused, naming the derived path: code is configured, so it matters
    monkeypatch.delenv("MEMDEX_CODE_INDEX_DIR")
    with pytest.raises(ConfigError) as e:
        load_config(_cfg(tmp_path, DOCS + "code:\n  - path: repo\n"))
    # F6 (review r2): code_index_dir was derived, not set, so the message must say what to do (D9-style sentence)
    assert str(e.value) == (
        f"code_index_dir ({Path(root) / '_code'}) must be a separate folder from index_dir ({Path(root)}): "
        "the code store never shares the docs index's folder. "
        "code_index_dir was not set, and its default sits inside an index folder at a drive or share root; "
        "set code_index_dir to a folder outside the index folder."
    )


@pytest.mark.parametrize("extra", ["code_index_dir: .index", "code_index_dir: .index/sub", "code_index_dir: .",
                                   "code_index_dir: .INDEX"])
def test_c11_overlap_refused(tmp_path, extra):
    p = _cfg(tmp_path, f"index_dir: .index\n{extra}\n")
    idx = (tmp_path / ".index").resolve()
    code = (tmp_path / extra.split(": ")[1]).resolve()
    with pytest.raises(ConfigError) as e:
        load_config(p)
    assert str(e.value) == (
        f"code_index_dir ({code}) must be a separate folder from index_dir ({idx}): "
        "the code store never shares the docs index's folder."
    )


def test_c12_code_shapes(tmp_path):
    with pytest.raises(ConfigError, match=r"^'code' must be a list$"):
        load_config(_cfg(tmp_path, "code: 5\n"))
    assert load_config(_cfg(tmp_path, "code:\n")).code_sources == ()
    assert load_config(_cfg(tmp_path, "code: []\n")).code_sources == ()
    # F2: an empty or non-string path is a ConfigError, never a TypeError
    for body in ("code:\n  - 5\n", "code:\n  - name: x\n", "code:\n  - path:\n", 'code:\n  - path: ""\n',
                 "code:\n  - path: 5\n", "code:\n  - path: [a]\n"):
        with pytest.raises(ConfigError) as e:
            load_config(_cfg(tmp_path, body))
        assert str(e.value) == "code source #1 has no 'path'"


def test_c13_env_setting_key(tmp_path):
    assert "MEMDEX_CODE_INDEX_DIR" in SETTING_KEYS
    assert env_overrides(tmp_path, None, environ={})["settings"] == {}
    got = env_overrides(tmp_path, None, environ={"MEMDEX_CODE_INDEX_DIR": "x"})["settings"]
    assert got == {"MEMDEX_CODE_INDEX_DIR": {"value": "x", "source": "environment"}}


def test_c14_languages():
    assert set(CODE_LANGUAGES) == set(CODE_TYPES)
    assert CODE_LANGUAGES["py"] == "python"
    assert config_mod.CODE_LABEL == "code"
