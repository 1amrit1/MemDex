"""POST/GET /api/settings/hook through the real HTTP server (P1-06). Everything lives in tmp_path."""

import json
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pytest

from memdex import claude_settings as cs
from memdex.config import load_config
from memdex.ui.server import AppState, make_server

ALLOW = ["Bash(python3:*)", "Bash(pip install:*)", "WebSearch", "mcp__claude_ai_Claude_Docs__batch", "mcp__claude_ai_Claude_Docs__update"]
ASOH_SHAPE = {
    "permissions": {"allow": ALLOW},
    "hooks": {
        "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "echo pre"}]}],
        "UserPromptSubmit": [{"hooks": [{"type": "command", "command": "echo other"}]}],
    },
    "model": "opus",
}


@pytest.fixture(autouse=True)
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    return home


def _start(load, fake_embedder, exe):
    state = AppState(load, embedder_factory=lambda cfg: fake_embedder, memdex_exe=exe)
    srv = make_server(state, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, state


@pytest.fixture
def exe(tmp_path):
    p = tmp_path.resolve() / "bin" / "memdex.exe"
    p.parent.mkdir()
    p.write_bytes(b"")
    return p


@pytest.fixture
def server(tmp_cfg, fake_embedder, exe):
    _, load = tmp_cfg
    srv, state = _start(load, fake_embedder, exe)
    try:
        yield f"http://127.0.0.1:{state.port}", state
    finally:
        srv.shutdown()
        srv.server_close()


def _call(base, path, method="GET", body=None, ctype="application/json", headers=None):
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
    h = dict(headers or {})
    if data is not None:
        h["Content-Type"] = ctype
    req = Request(base + path, data=data, method=method, headers=h)
    try:
        with urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode())
    except HTTPError as e:
        return e.code, json.loads(e.read().decode())


def put(folder: Path, obj, name="settings.local.json") -> Path:
    d = folder / ".claude"
    d.mkdir(exist_ok=True)
    f = d / name
    f.write_bytes(obj if isinstance(obj, bytes) else (json.dumps(obj, indent=2) + "\n").encode())
    return f


def proj(tmp_path, name="proj"):
    p = tmp_path.resolve() / name
    p.mkdir(exist_ok=True)
    return p


def post(base, folder, **extra):
    return _call(base, "/api/settings/hook", "POST", {"folder": str(folder), **extra})


def test_post_new_file_is_201(server, tmp_path, exe):
    base, _ = server
    p = proj(tmp_path)
    code, body = post(base, p)
    assert code == 201 and body["action"] == "created" and body["backup"] is None
    assert body["rollback"].startswith('del "')
    written = json.loads((p / ".claude" / "settings.local.json").read_text("utf-8"))
    cmd = written["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
    assert (tmp_path.resolve() / "memdex.yaml").as_posix() in cmd and exe.as_posix() in cmd


def test_post_existing_is_200_with_backup(server, tmp_path):
    base, _ = server
    p = proj(tmp_path)
    f = put(p, ASOH_SHAPE)
    orig = f.read_bytes()
    code, body = post(base, p)
    assert code == 200 and body["action"] == "added"
    assert Path(body["backup"]).read_bytes() == orig


def test_post_twice_is_idempotent(server, tmp_path):
    base, _ = server
    p = proj(tmp_path)
    f = put(p, ASOH_SHAPE)
    post(base, p)
    before = f.read_bytes()
    code, body = post(base, p)
    assert code == 200 and body["changed"] is False and f.read_bytes() == before


def test_post_unparseable_is_422_with_a_readable_message(server, tmp_path):
    base, _ = server
    p = proj(tmp_path)
    f = put(p, b'{"a": 1,}')
    code, body = post(base, p)
    assert code == 422 and str(f) in body["error"] and "changed nothing" in body["error"]
    assert f.read_bytes() == b'{"a": 1,}'


def test_post_conflict_is_409(server, tmp_path):
    base, _ = server
    p = proj(tmp_path)
    put(p, {"hooks": {"UserPromptSubmit": [{"hooks": [{"type": "command", "command": "C:/x/memdex.exe rules --hook --config D:/o.yaml"}]}]}})
    code, body = post(base, p)
    assert code == 409 and body["code"] == "conflict" and "D:/o.yaml" in body["existing_command"]


def test_post_settings_json_opt_in(server, tmp_path):
    base, _ = server
    p = proj(tmp_path)
    code, body = post(base, p, file="settings.json")
    assert code == 400 and body["code"] == "shared_not_confirmed" and not (p / ".claude").exists()
    code, body = post(base, p, file="settings.json", confirm_shared=True)
    assert code == 201 and (p / ".claude" / "settings.json").is_file()
    assert not (p / ".claude" / "settings.local.json").exists()


def test_post_refuses_cross_site_callers(server, tmp_path):
    base, state = server
    p = proj(tmp_path)
    body = {"folder": str(p)}
    assert _call(base, "/api/settings/hook", "POST", body, headers={"Origin": "http://evil.example"})[0] == 403
    assert _call(base, "/api/settings/hook", "POST", body, headers={"Host": f"evil.example:{state.port}"})[0] == 403
    assert _call(base, "/api/settings/hook", "POST", body, ctype="text/plain")[0] == 415
    assert not (p / ".claude").exists()


def test_post_accepts_the_origin_a_real_browser_sends(server, tmp_path):
    base, state = server
    p = proj(tmp_path)
    code, body = _call(base, "/api/settings/hook", "POST", {"folder": str(p)}, headers={"Origin": f"http://127.0.0.1:{state.port}"})
    assert code == 201, body
    p2 = proj(tmp_path, "proj2")
    h = {"Origin": f"http://localhost:{state.port}", "Host": f"localhost:{state.port}"}
    code, body = _call(base, "/api/settings/hook", "POST", {"folder": str(p2)}, headers=h)
    assert code == 201, body


def test_post_bad_requests_are_400(server, tmp_path):
    base, _ = server
    code, body = _call(base, "/api/settings/hook", "POST", {})
    assert code == 400 and body["code"] == "bad_folder" and "Choose the folder" in body["error"]
    code, body = post(base, "relative/dir")
    assert code == 400 and body["code"] == "bad_folder" and "relative/dir" in body["error"]
    assert _call(base, "/api/settings/hook", "POST", b"{not json")[0] == 400


def test_post_replace_failure_is_500_not_400(server, tmp_path, monkeypatch):
    base, _ = server
    p = proj(tmp_path)
    put(p, ASOH_SHAPE)

    def boom(src, dst):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(cs.os, "replace", boom)
    monkeypatch.setattr(cs.time, "sleep", lambda s: None)
    code, body = post(base, p)
    assert code == 500 and "unchanged" in body["error"] and "PermissionError" not in body["error"]


def test_post_without_config_is_409(tmp_path, fake_embedder, exe, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    srv, state = _start(lambda: load_config(None), fake_embedder, exe)
    try:
        code, body = post(f"http://127.0.0.1:{state.port}", proj(tmp_path))
        assert code == 409 and body["code"] == "no_config"
    finally:
        srv.shutdown()
        srv.server_close()


def test_post_exe_missing_is_500(tmp_cfg, tmp_path, fake_embedder):
    _, load = tmp_cfg
    srv, state = _start(load, fake_embedder, tmp_path / "nope" / "memdex.exe")
    try:
        code, body = post(f"http://127.0.0.1:{state.port}", proj(tmp_path))
        assert code == 500 and body["code"] == "exe_missing"
    finally:
        srv.shutdown()
        srv.server_close()


def test_get_lists_targets_and_checks_a_folder(server, tmp_path):
    base, _ = server
    code, t = _call(base, "/api/settings/hook")
    assert code == 200 and t["targets"][0]["path"] == str(tmp_path.resolve()) and t["default_file"] == "settings.local.json"
    p = proj(tmp_path)
    q = "/api/settings/hook?folder=" + quote(str(p))
    code, r = _call(base, q)
    assert code == 200 and r["state"] == "absent" and not (p / ".claude").exists()
    post(base, p)
    assert _call(base, q)[1]["state"] == "present"


def test_health_setup_has_targets_and_no_planned_text(server):
    base, _ = server
    code, h = _call(base, "/api/health")
    assert code == 200 and h["setup"]["settings_targets"] and "planned" not in h["setup"]["settings_button"]
    assert h["setup"]["hook_json"]


def test_index_page_has_the_hook_control(server):
    base, _ = server
    with urlopen(base + "/", timeout=10) as r:
        page = r.read().decode("utf-8")
    for needle in ['id="h-hook-folder"', 'id="h-hook-write"', 'value="settings.local.json" checked', 'id="h-hook-shared-ok"', "/api/settings/hook"]:
        assert needle in page
    assert "Milestone 4 finishes" not in page
