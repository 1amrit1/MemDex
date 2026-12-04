"""memdex.claude_settings: the merge of the MemDex hook into a Claude Code settings file (runbook 10.8, P1-06).

Everything happens inside tmp_path. The files under `.claude` are created from Python on purpose: they are the
protected kind of path, and a test is the one place that may build one. Nothing here touches a real settings file.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import pytest

from memdex import claude_settings as cs
from memdex.config import load_config

EXE = "C:/Projects/MemDex/venv/Scripts/memdex.exe"
CFG = "C:/Projects/MemDex/memdex.yaml"
ALLOW = ["Bash(python3:*)", "Bash(pip install:*)", "WebSearch", "mcp__claude_ai_Claude_Docs__batch", "mcp__claude_ai_Claude_Docs__update"]
WIRED = {"hooks": [{"type": "command", "command": f"{EXE} rules --hook --config {CFG}"}]}
ASOH_SHAPE = {
    "permissions": {"allow": ALLOW},
    "hooks": {
        "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "echo pre"}]}],
        "Stop": [{"hooks": [{"type": "command", "command": "echo stop"}]}],
        "UserPromptSubmit": [{"hooks": [{"type": "command", "command": "echo other"}]}],
    },
    "model": "opus",
    "env": {"X": "1"},
}


@pytest.fixture(autouse=True)
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    return home


@pytest.fixture
def entry():
    return cs.hook_entry(EXE, CFG)


@pytest.fixture
def backups(tmp_path):
    return tmp_path / "data" / "settings_backups"


@pytest.fixture
def proj(tmp_path):
    p = tmp_path / "proj"
    p.mkdir()
    return p


def put(folder: Path, obj, name="settings.local.json", newline="\n") -> Path:
    d = folder / ".claude"
    d.mkdir(exist_ok=True)
    f = d / name
    raw = obj if isinstance(obj, bytes) else (json.dumps(obj, indent=2).replace("\n", newline) + newline).encode()
    f.write_bytes(raw)
    return f


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def temps(folder: Path):
    return list((folder / ".claude").glob("*.memdex-tmp"))


def other_hook(cfg="D:/other/memdex.yaml"):
    return {"hooks": {"UserPromptSubmit": [{"hooks": [{"type": "command", "command": f"{EXE} rules --hook --config {cfg}"}]}]}}


def test_new_file_is_created_with_one_group_and_no_matcher(proj, entry, backups):
    r = cs.merge(proj, "settings.local.json", entry, backups)
    assert r["action"] == "created" and r["created_dir"] is True and r["backup"] is None and r["changed"] is True
    text = (proj / ".claude" / "settings.local.json").read_text("utf-8")
    assert json.loads(text) == {"hooks": {"UserPromptSubmit": [{"hooks": [entry]}]}}
    assert "matcher" not in text
    lines = (backups / "log.jsonl").read_text("utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["existed"] is False


def test_merge_keeps_every_other_key_and_hook(proj, entry, backups):
    f = put(proj, ASOH_SHAPE)
    r = cs.merge(proj, "settings.local.json", entry, backups)
    assert r["action"] == "added"
    new = json.loads(f.read_text("utf-8"))
    for k in ASOH_SHAPE:
        if k != "hooks":
            assert new[k] == ASOH_SHAPE[k]
    assert new["hooks"]["PreToolUse"] == ASOH_SHAPE["hooks"]["PreToolUse"]
    assert new["hooks"]["Stop"] == ASOH_SHAPE["hooks"]["Stop"]
    assert new["hooks"]["UserPromptSubmit"] == ASOH_SHAPE["hooks"]["UserPromptSubmit"] + [cs.hook_group(entry)]
    assert list(new) == list(ASOH_SHAPE)
    assert list(new["hooks"]) == list(ASOH_SHAPE["hooks"])
    assert new["permissions"]["allow"] == ALLOW


def test_second_press_changes_nothing(proj, entry, backups):
    f = put(proj, ASOH_SHAPE)
    cs.merge(proj, "settings.local.json", entry, backups)
    before, mt = f.read_bytes(), f.stat().st_mtime_ns
    nb, nl = len(list(backups.glob("*_settings.local.json"))), len((backups / "log.jsonl").read_text().splitlines())
    r = cs.merge(proj, "settings.local.json", entry, backups)
    assert r["action"] == "already_present" and r["changed"] is False and r["backup"] is None
    assert f.read_bytes() == before and f.stat().st_mtime_ns == mt
    assert len(list(backups.glob("*_settings.local.json"))) == nb
    assert len((backups / "log.jsonl").read_text().splitlines()) == nl


def test_asoh_wired_entry_counts_as_present(proj, entry, backups):
    f = put(proj, {"hooks": {"UserPromptSubmit": [WIRED]}})
    before = f.read_bytes()
    assert cs.merge(proj, "settings.local.json", entry, backups)["action"] == "already_present"
    assert f.read_bytes() == before
    shouty = (EXE + " rules --hook --config " + CFG).replace("/", "\\").upper()
    f = put(proj, {"hooks": {"UserPromptSubmit": [{"hooks": [{"type": "command", "command": shouty}]}]}})
    before = f.read_bytes()
    assert cs.merge(proj, "settings.local.json", entry, backups)["action"] == "already_present"
    assert f.read_bytes() == before


def test_different_memdex_hook_is_409_and_untouched(proj, entry, backups):
    f = put(proj, other_hook())
    before = f.read_bytes()
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    assert ei.value.status == 409 and ei.value.code == "conflict" and ei.value.extra["existing_command"]
    assert f.read_bytes() == before and not backups.exists() and not temps(proj)


BAD = [
    b'{"a": 1',
    b'{"a": 1,}',
    b'// note\n{}',
    b"",
    b"  \n\t ",
    b'\xef\xbb\xbf{}',
    b'{"a":1,"a":2}',
    b'{"a": NaN}',
    b"[]",
    b'{"hooks": []}',
    b'{"hooks": {"UserPromptSubmit": {}}}',
    b'{"a": "\xff"}',
    b'{"a": 1e400}',
    b'{"a": -1e999}',
    b'{"a": [1E400]}',
    b'{"a": 1.00000000000000000001}',
    b'{"a": ' + b"9" * 5000 + b"}",
]


@pytest.mark.parametrize("raw", BAD, ids=range(len(BAD)))
def test_unparseable_files_are_refused_untouched(proj, entry, backups, raw):
    f = put(proj, raw)
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    assert ei.value.status == 422 and ei.value.code in ("unparseable", "bad_shape")
    assert "changed nothing" in str(ei.value) and str(f) in str(ei.value)
    assert f.read_bytes() == raw and not backups.exists() and not temps(proj)


def test_oversize_file_is_422(proj, entry, backups, monkeypatch):
    monkeypatch.setattr(cs, "MAX_BYTES", 10)
    f = put(proj, ASOH_SHAPE)
    before = f.read_bytes()
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    assert ei.value.status == 422 and f.read_bytes() == before


def test_settings_json_needs_explicit_opt_in(proj, entry, backups):
    with pytest.raises(cs.SettingsError) as ei:
        cs.validate_file("settings.json", False)
    assert ei.value.status == 400 and ei.value.code == "shared_not_confirmed"
    assert cs.validate_file("settings.json", True) == "settings.json"
    assert cs.validate_file("settings.local.json", False) == "settings.local.json"
    cs.merge(proj, "settings.json", entry, backups)
    assert (proj / ".claude" / "settings.json").is_file()
    assert not (proj / ".claude" / "settings.local.json").exists()


@pytest.mark.parametrize("name", ["../x.json", "settings.yaml", None, "Settings.json ", 5])
def test_bad_file_names_are_400(name):
    with pytest.raises(cs.SettingsError) as ei:
        cs.validate_file(name, True)
    assert ei.value.status == 400 and ei.value.code == "bad_file"


def test_backup_is_byte_identical_and_logged(proj, entry, backups):
    orig = json.dumps(ASOH_SHAPE, indent=2).replace("\n", "\r\n").encode() + b"\r\n"
    f = put(proj, orig)
    r = cs.merge(proj, "settings.local.json", entry, backups)
    b = Path(r["backup"])
    assert b.parent == backups and re.match(r"^\d{8}-\d{6}-\d{6}_[A-Za-z0-9._-]+-[0-9a-f]{8}_settings\.local\.json$", b.name)
    assert b.read_bytes() == orig
    log = json.loads((backups / "log.jsonl").read_text("utf-8").splitlines()[-1])
    assert log["sha256_before"] == sha(orig) and log["sha256_after"] == sha(f.read_bytes()) and log["existed"] is True
    assert str(b) in r["rollback"] and str(f) in r["rollback"]


def test_line_endings_are_kept(proj, entry, backups, tmp_path):
    f = put(proj, ASOH_SHAPE, newline="\r\n")
    cs.merge(proj, "settings.local.json", entry, backups)
    raw = f.read_bytes()
    assert raw.endswith(b"\r\n") and raw.count(b"\n") == raw.count(b"\r\n")
    p2 = tmp_path / "proj2"
    p2.mkdir()
    f2 = put(p2, ASOH_SHAPE, newline="\n")
    cs.merge(p2, "settings.local.json", entry, backups)
    raw2 = f2.read_bytes()
    assert raw2.endswith(b"\n") and b"\r" not in raw2


def test_replace_failure_leaves_the_file_and_no_temp(proj, entry, backups, monkeypatch):
    f = put(proj, ASOH_SHAPE)
    before = f.read_bytes()

    def boom(src, dst):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(cs.os, "replace", boom)
    monkeypatch.setattr(cs.time, "sleep", lambda s: None)
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    assert ei.value.status == 500 and ei.value.code == "write_failed"
    assert str(list(backups.glob("*_settings.local.json"))[0]) in str(ei.value)
    assert f.read_bytes() == before and not temps(proj)


def test_backup_failure_changes_nothing(proj, entry, tmp_path):
    f = put(proj, ASOH_SHAPE)
    before = f.read_bytes()
    blocker = tmp_path / "blocker"
    blocker.write_text("i am a file")
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, blocker / "settings_backups")
    assert ei.value.status == 500 and ei.value.code == "backup_failed"
    assert f.read_bytes() == before and not temps(proj)


def test_file_changed_meanwhile_is_409(proj, entry, backups, monkeypatch):
    f = put(proj, ASOH_SHAPE)
    original = f.read_bytes()
    real = cs._write_temp

    def racing(directory, data, prefix):
        p = real(directory, data, prefix)
        with open(f, "ab") as fh:
            fh.write(b" ")
        return p

    monkeypatch.setattr(cs, "_write_temp", racing)
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    assert ei.value.status == 409 and ei.value.code == "changed_meanwhile"
    assert f.read_bytes() == original + b" "
    assert not temps(proj)


def test_sibling_already_has_it(proj, entry, backups):
    put(proj, {"hooks": {"UserPromptSubmit": [cs.hook_group(entry)]}}, name="settings.json")
    r = cs.merge(proj, "settings.local.json", entry, backups)
    assert r["action"] == "present_in_other_file" and r["changed"] is False
    assert not (proj / ".claude" / "settings.local.json").exists()


def test_sibling_with_a_different_hook_is_409(proj, entry, backups):
    put(proj, other_hook(), name="settings.json")
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    assert ei.value.status == 409 and ei.value.code == "conflict"
    assert not (proj / ".claude" / "settings.local.json").exists()


def test_unparseable_sibling_is_a_warning_not_a_stop(proj, entry, backups):
    put(proj, b'{"a": 1,}', name="settings.json")
    r = cs.merge(proj, "settings.local.json", entry, backups)
    assert r["action"] == "created" and len(r["warnings"]) == 1


def test_folder_validation(tmp_path, tmp_cfg, fake_home):
    _, load = tmp_cfg
    cfg = load()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    sub = cfg.index_dir / "sub"
    sub.mkdir(parents=True)
    a_file = tmp_path / "a_file.txt"
    a_file.write_text("x")
    dot = tmp_path / "p" / ".claude"
    dot.mkdir(parents=True)
    for raw in ["proj", str(tmp_path / "missing"), str(a_file), str(dot), str(fake_home), str(cfg.data_dir), str(sub),
                str(Path(tmp_path.anchor)), "", None, 5]:
        with pytest.raises(cs.SettingsError) as ei:
            cs.validate_folder(raw, cfg)
        assert ei.value.status == 400 and ei.value.code == "bad_folder", raw
    assert cs.validate_folder(str(tmp_path / "p"), cfg) == (tmp_path / "p").resolve()


def test_claude_dir_that_is_a_file_is_bad_target(proj, entry, backups):
    (proj / ".claude").write_text("not a folder")
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    assert ei.value.status == 400 and ei.value.code == "bad_target"


def test_symlink_target_is_refused(proj, entry, backups, tmp_path):
    real = tmp_path / "real.json"
    real.write_text("{}")
    (proj / ".claude").mkdir()
    try:
        os.symlink(real, proj / ".claude" / "settings.local.json")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks need privileges on this Windows account")
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    assert ei.value.status == 400 and ei.value.code == "bad_target"
    assert real.read_text() == "{}"


def test_paths_with_spaces_are_quoted_and_still_match():
    q = cs.hook_command("C:/Program Files/m/memdex.exe", "C:/My Docs/memdex.yaml")
    assert q == '"C:/Program Files/m/memdex.exe" rules --hook --config "C:/My Docs/memdex.yaml"'
    assert cs.normalize_command(q) == cs.normalize_command("C:/Program Files/m/memdex.exe rules --hook --config C:/My Docs/memdex.yaml")


def test_is_memdex_hook():
    assert cs.is_memdex_hook(f"{EXE} rules --hook --config {CFG}")
    assert cs.is_memdex_hook("python -m memdex rules --hook")
    assert cs.is_memdex_hook(r"C:\Projects\MemDex\venv\Scripts\memdex.exe rules --hook --config C:\x\memdex.yaml")
    assert not cs.is_memdex_hook(f"{EXE} search x")
    assert not cs.is_memdex_hook(f"{EXE} rules x")
    assert not cs.is_memdex_hook(f"{EXE} rules --hookish")


def test_inspect_is_read_only(proj, entry, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    r = cs.inspect(empty, "settings.local.json", entry["command"])
    assert r["state"] == "absent" and r["exists"] is False and not (empty / ".claude").exists()
    f = put(proj, ASOH_SHAPE)
    before, mt = f.read_bytes(), f.stat().st_mtime_ns
    assert cs.inspect(proj, "settings.local.json", entry["command"])["state"] == "absent"
    assert f.read_bytes() == before and f.stat().st_mtime_ns == mt
    put(proj, {"hooks": {"UserPromptSubmit": [cs.hook_group(entry)]}})
    assert cs.inspect(proj, "settings.local.json", entry["command"])["state"] == "present"
    put(proj, other_hook("D:/o.yaml"))
    r = cs.inspect(proj, "settings.local.json", entry["command"])
    assert r["state"] == "conflict" and "D:/o.yaml" in r["existing_command"]


def test_settings_targets(tmp_path, fake_home):
    src = tmp_path / "src1"
    src.mkdir()
    (tmp_path / "memdex.yaml").write_text(
        f"index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n  - path: {src.as_posix()}\n  - path: {fake_home.as_posix()}\n",
        encoding="utf-8",
    )
    (tmp_path / "data" / "sources" / "uiproj").mkdir(parents=True)
    cfg = load_config(tmp_path / "memdex.yaml")
    paths = [t["path"] for t in cs.settings_targets(cfg)]
    assert paths == [str(cfg.base), str(src.resolve())]


# ---- review round 1 (F1-F8) ---------------------------------------------------------------------------------
def test_floats_that_round_trip_are_kept(proj, entry, backups):
    f = put(proj, b'{"a": 0.1, "b": 1.5, "c": 3.14159, "d": 2.50, "e": -0.0}')
    cs.merge(proj, "settings.local.json", entry, backups)
    out = json.loads(f.read_text("utf-8"))
    assert (out["a"], out["b"], out["c"], out["d"], out["e"]) == (0.1, 1.5, 3.14159, 2.5, 0.0)


def test_render_never_writes_a_non_json_number():
    with pytest.raises(ValueError):
        cs.render({"a": float("inf")}, "\n")


def test_lone_surrogate_is_422_and_untouched(proj, entry, backups):
    raw = b'{"a": "\\ud800"}'
    f = put(proj, raw)
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    assert ei.value.status == 422 and "UTF-8" in str(ei.value) and "changed nothing" in str(ei.value)
    assert f.read_bytes() == raw and not backups.exists() and not temps(proj)


def test_created_claude_dir_is_removed_after_a_failed_replace(proj, entry, backups, monkeypatch):
    def boom(src, dst):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(cs.os, "replace", boom)
    monkeypatch.setattr(cs.time, "sleep", lambda s: None)
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    assert ei.value.code == "write_failed"
    assert not (proj / ".claude").exists()


def _fail_verify(monkeypatch):
    """Of the strict parses that see the merged text, the first is the self-check and the second is the read-back
    after the write: make the second one lie."""
    real = cs._loads_strict
    calls = []

    def fake(text):
        if "rules --hook" in text:
            calls.append(1)
            if len(calls) == 2:
                return {}
        return real(text)

    monkeypatch.setattr(cs, "_loads_strict", fake)


def test_verify_failure_restores_and_says_so(proj, entry, backups, monkeypatch):
    f = put(proj, ASOH_SHAPE)
    before = f.read_bytes()
    _fail_verify(monkeypatch)
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    assert ei.value.status == 500 and ei.value.code == "verify_failed"
    assert "put the old content back" in str(ei.value) and "could not" not in str(ei.value)
    assert f.read_bytes() == before and not temps(proj)


def test_verify_failure_on_a_new_file_removes_file_and_folder(proj, entry, backups, monkeypatch):
    _fail_verify(monkeypatch)
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    assert ei.value.code == "verify_failed" and not (proj / ".claude").exists()


def test_verify_failure_with_failed_restore_tells_the_truth(proj, entry, backups, monkeypatch):
    f = put(proj, ASOH_SHAPE)
    _fail_verify(monkeypatch)
    real, n = cs._replace, []

    def flaky(src, dst, *a, **k):
        n.append(1)
        if len(n) == 2:
            raise PermissionError(13, "in use")
        return real(src, dst, *a, **k)

    monkeypatch.setattr(cs, "_replace", flaky)
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    msg = str(ei.value)
    assert ei.value.code == "verify_failed" and "so it put the old content back" not in msg and ei.value.extra["restored"] is False
    assert "could not put the old content back" in msg
    bk = str(list(backups.glob("*_settings.local.json"))[0])
    assert bk in msg and f'copy /y "{bk}" "{f}"' in msg
    assert not temps(proj)


def test_change_during_replace_retries_is_409(proj, entry, backups, monkeypatch):
    f = put(proj, ASOH_SHAPE)
    calls = []

    def busy(src, dst):
        calls.append(1)
        raise PermissionError(13, "in use")

    def other_writer(seconds):
        with open(f, "ab") as fh:
            fh.write(b" ")

    monkeypatch.setattr(cs.os, "replace", busy)
    monkeypatch.setattr(cs.time, "sleep", other_writer)
    original = f.read_bytes()
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    assert ei.value.status == 409 and ei.value.code == "changed_meanwhile"
    assert len(calls) == 1 and f.read_bytes() == original + b" " and not temps(proj)


def test_read_only_file_gets_its_own_advice(proj, entry, backups, monkeypatch):
    import stat

    f = put(proj, ASOH_SHAPE)
    os.chmod(f, stat.S_IREAD)

    def boom(src, dst):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(cs.os, "replace", boom)
    monkeypatch.setattr(cs.time, "sleep", lambda s: None)
    try:
        with pytest.raises(cs.SettingsError) as ei:
            cs.merge(proj, "settings.local.json", entry, backups)
    finally:
        os.chmod(f, stat.S_IWRITE | stat.S_IREAD)
    assert ei.value.status == 409 and ei.value.code == "read_only"
    assert "Read-only" in str(ei.value) and str(f) in str(ei.value) and "hold it open" not in str(ei.value)
    assert not temps(proj)


def test_unreadable_settings_file_is_a_named_read_failure(proj, entry, backups, monkeypatch):
    f = put(proj, ASOH_SHAPE)
    real = Path.read_bytes

    def locked(self):
        if self == f:
            raise PermissionError(13, "Access is denied")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", locked)
    with pytest.raises(cs.SettingsError) as ei:
        cs.merge(proj, "settings.local.json", entry, backups)
    assert ei.value.status == 500 and ei.value.code == "read_failed"
    assert str(f) in str(ei.value) and "changed nothing" in str(ei.value)
    assert not backups.exists() and not temps(proj)


def test_log_line_says_it_was_written_before_the_write(proj, entry, backups):
    put(proj, ASOH_SHAPE)
    cs.merge(proj, "settings.local.json", entry, backups)
    line = json.loads((backups / cs.LOG_NAME).read_text("utf-8").splitlines()[-1])
    assert line["stage"] == "before_write"
