"""memdex.llm against tests/fake_llama_server.py: no real binary, no model, no network beyond loopback.

What only the real llama-server can prove (flag acceptance, /health semantics, response shape, the job object
killing the real exe) is listed in the P3A-05 plan and left to P3A-04.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from memdex import llm
from memdex.llm import (
    ALLOWED_ENV, MODELS, RUNTIME, LlamaServer, LlmBadResponse, LlmError, LlmHashMismatch, LlmModelMissing,
    LlmRuntimeMissing, LlmServerExited, LlmStartFailed, LlmStartTimeout, LlmTimeout, LlmUnknownModel, ModelSpec,
    build_argv, build_env, free_port, get_model, open_server, sha256_file, verify_file, verify_model, verify_runtime,
)

WIN = sys.platform == "win32"
win_only = pytest.mark.skipif(not WIN, reason="Windows job object")
REPO = Path(__file__).resolve().parent.parent
FAKE = Path(__file__).resolve().parent / "fake_llama_server.py"
FAKE_CMD = [sys.executable, "-I", str(FAKE)]
HOSTILE = {"LLAMA_ARG_TOOLS": "all", "LLAMA_ARG_HF_REPO": "evil/repo", "HF_TOKEN": "secret",
           "HUGGING_FACE_HUB_TOKEN": "secret", "HTTPS_PROXY": "http://proxy.invalid:1",
           "GGML_VK_VISIBLE_DEVICES": "0", "PYTHONPATH": "C:/nowhere"}
USER_MSG = [{"role": "user", "content": "hello world"}]


# ---------------------------------------------------------------- helpers

def _alive(pid: int) -> bool:
    if WIN:
        import ctypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.restype = ctypes.c_void_p
        h = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            k.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code))
            return code.value == 259  # STILL_ACTIVE
        finally:
            k.CloseHandle(ctypes.c_void_p(h))
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _wait_dead(pid: int, seconds: float = 5.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return not _alive(pid)


def _port_closed(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return False
    except OSError:
        return True


def fake_model(tmp_path: Path, name: str = "fake.gguf", **behaviour):
    """The 'gguf' is the fake's behaviour JSON; the spec carries its real size and sha256."""
    path = tmp_path / name
    path.write_text(json.dumps(behaviour), encoding="utf-8")
    spec = ModelSpec(name="fake", file=name, size=path.stat().st_size, sha256=sha256_file(path), repo="x/y",
                     revision="r", url="u", licence="Apache-2.0", template_family="granite")
    return path, spec


def make_server(tmp_path: Path, name: str = "fake.gguf", **kw) -> tuple[LlamaServer, Path]:
    behaviour = {k: kw.pop(k) for k in ("mode", "load_s", "reply", "chat_delay_s", "exit_code", "stderr_line",
                                         "grandchild") if k in kw}
    path, _ = fake_model(tmp_path, name, **behaviour)
    kw.setdefault("log_path", tmp_path / "server.log")
    kw.setdefault("model_name", "fake")
    return LlamaServer(FAKE_CMD, path, **kw), path


def record_of(model: Path) -> dict:
    return json.loads(Path(str(model) + ".record.json").read_text(encoding="utf-8"))


def fake_pid_of(model: Path, seconds: float = 5.0) -> int:
    """The fake's own pid. Under a venv, srv.pid is the launcher and not the fake, so death is asserted on this."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            return record_of(model)["pid"]
        except (OSError, ValueError):
            time.sleep(0.05)
    raise AssertionError("the fake never wrote its record")


def requests_of(model: Path) -> list[dict]:
    p = Path(str(model) + ".requests.jsonl")
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(autouse=True)
def leak_guard(tmp_path):
    """After every test no fake child or grandchild may still be alive: a leak fails the test that caused it."""
    yield
    leaked = []
    for rec in tmp_path.rglob("*.record.json"):
        try:
            data = json.loads(rec.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for key in ("pid", "grandchild_pid"):
            pid = data.get(key)
            if pid and not _wait_dead(pid, 5.0):
                leaked.append(pid)
                if WIN:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
                else:
                    os.kill(pid, 9)
    assert not leaked, f"orphan process(es) left behind: {leaked}"


@pytest.fixture
def cfg(tmp_cfg):
    return tmp_cfg[1]()


# ---------------------------------------------------------------- registry and errors

def test_registry_pins_p3a01_values():  # L01
    assert (RUNTIME.zip_name, RUNTIME.zip_size, RUNTIME.build, RUNTIME.commit, RUNTIME.version, RUNTIME.licence) == (
        "llama-b12977-bin-win-vulkan-x64.zip", 38599391, "b12977", "1579b02545274244eb159d204218d8dfab37baf0",
        "v1.1.1", "MIT")
    assert RUNTIME.zip_sha256 == "7eb25d19b6279242eadcd6bca45a1ffb2660b7de7fe074014ae6e2dc739c511f"
    assert RUNTIME.zip_url == ("https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
                               "llama-b12977-bin-win-vulkan-x64.zip")
    assert RUNTIME.exe_sha256 is None
    expected = {
        "granite-4.2-8b": ("ibm-granite/granite-4.2-8b-GGUF", "granite-4.2-8b-Q4_K_M.gguf", 5347917952,
                           "16a9369d0805f80b7377d25d87f937a90c05dc04ad79173a52001e42c9aab311",
                           "40810e10af3567962da08f06a982d795f4238bd5", "granite"),
        "gemma-4-12b": ("google/gemma-4-12B-it-qat-q4_0-gguf", "gemma-4-12b-it-qat-q4_0.gguf", 6975879296,
                        "93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b",
                        "29d097773436b69ff9feafd636ab4cf873786537", "gemma"),
        "granite-4.2-3b": ("ibm-granite/granite-4.2-3b-GGUF", "granite-4.2-3b-Q4_K_M.gguf", 2244011552,
                           "e0406663965846ae22a403456eb826ccce5f450840491f71952f18a7cb78e7d5",
                           "c40945d71cd90f249a56985e8155551a9188dc30", "granite"),
    }
    assert set(MODELS) == set(expected)
    for name, (repo, file, size, sha, rev, family) in expected.items():
        m = MODELS[name]
        assert (m.name, m.repo, m.file, m.size, m.sha256, m.revision, m.template_family, m.licence) == (
            name, repo, file, size, sha, rev, family, "Apache-2.0")
        assert rev in m.url and file in m.url and m.url.startswith("https://huggingface.co/" + repo)


def test_default_model_is_registered():  # L02
    assert llm.DEFAULT_MODEL in MODELS
    assert get_model() is MODELS[llm.DEFAULT_MODEL]
    assert get_model(None) is get_model("granite-4.2-8b")


def test_unknown_model_is_a_usage_error():  # L03
    with pytest.raises(LlmUnknownModel) as e:
        get_model("nope")
    assert e.value.exit_code == 2 and e.value.status == 400
    for name in MODELS:
        assert name in str(e.value)


def test_paths_derive_from_model_dir_and_data_dir(cfg):  # L04
    spec = MODELS["granite-4.2-8b"]
    assert llm.llm_dir(cfg) == cfg.model_dir / "llm"
    assert llm.model_file(cfg, spec) == cfg.model_dir / "llm" / spec.file
    assert llm.runtime_exe(cfg) == cfg.model_dir / "llm" / "llama.cpp-b12977" / "llama-server.exe"
    assert llm.runtime_command(cfg) == [str(llm.runtime_exe(cfg))]
    assert llm.verified_cache_path(cfg) == cfg.data_dir / "llm" / "verified.json"
    assert llm.server_log_path(cfg) == cfg.data_dir / "logs" / "llm_server.log"


def test_error_classes_match_d12():  # L05
    table = [
        (llm.LlmError, "llm_error", 500, 1), (LlmUnknownModel, "llm_unknown_model", 400, 2),
        (LlmRuntimeMissing, "llm_runtime_missing", 503, 1), (LlmModelMissing, "llm_model_missing", 503, 1),
        (LlmHashMismatch, "llm_hash_mismatch", 503, 1), (LlmStartFailed, "llm_start_failed", 500, 1),
        (LlmStartTimeout, "llm_start_timeout", 504, 1), (LlmTimeout, "llm_timeout", 504, 1),
        (LlmBadResponse, "llm_bad_response", 500, 1), (LlmServerExited, "llm_server_exited", 500, 1),
    ]
    for cls, code, status, exit_code in table:
        assert (cls.code, cls.status, cls.exit_code) == (code, status, exit_code)
        assert issubclass(cls, LlmError)


# ---------------------------------------------------------------- verify once

def test_model_missing(cfg):  # L06
    spec = MODELS["granite-4.2-3b"]
    with pytest.raises(LlmModelMissing) as e:
        verify_model(cfg, spec)
    assert str(llm.model_file(cfg, spec)) in str(e.value)
    assert (e.value.exit_code, e.value.status) == (1, 503)


def test_runtime_missing(cfg):  # L07
    with pytest.raises(LlmRuntimeMissing) as e:
        verify_runtime(cfg)
    assert str(llm.runtime_exe(cfg)) in str(e.value)
    assert (e.value.exit_code, e.value.status) == (1, 503)


def test_size_mismatch_refused_without_hashing(tmp_path, monkeypatch):  # L08
    f = tmp_path / "m.gguf"
    f.write_bytes(b"abc")

    def boom(*a, **k):
        raise AssertionError("hashed a file whose size already mismatched")

    monkeypatch.setattr(llm, "sha256_file", boom)
    with pytest.raises(LlmHashMismatch):
        verify_file(f, 4, "0" * 64, tmp_path / "c.json", LlmModelMissing)


def test_hash_mismatch_refused_file_kept_not_cached(tmp_path):  # L09
    f = tmp_path / "m.gguf"
    f.write_bytes(b"abcd")
    expected = "1" * 64
    cache = tmp_path / "c.json"
    with pytest.raises(LlmHashMismatch) as e:
        verify_file(f, 4, expected, cache, LlmModelMissing)
    assert expected in str(e.value) and sha256_file(f) in str(e.value)
    assert f.exists()
    assert not cache.exists() or not json.loads(cache.read_text())["files"]


def test_second_verify_is_a_cache_hit(tmp_path, monkeypatch):  # L10
    f = tmp_path / "m.gguf"
    f.write_bytes(b"abcd")
    sha = sha256_file(f)
    calls = []
    real = llm.sha256_file
    monkeypatch.setattr(llm, "sha256_file", lambda p, *a, **k: calls.append(p) or real(p, *a, **k))
    cache = tmp_path / "data" / "llm" / "verified.json"
    assert verify_file(f, 4, sha, cache, LlmModelMissing) is True
    assert verify_file(f, 4, sha, cache, LlmModelMissing) is False
    assert len(calls) == 1


def test_mtime_change_forces_rehash(tmp_path, monkeypatch):  # L11
    f = tmp_path / "m.gguf"
    f.write_bytes(b"abcd")
    sha = sha256_file(f)
    calls = []
    real = llm.sha256_file
    monkeypatch.setattr(llm, "sha256_file", lambda p, *a, **k: calls.append(p) or real(p, *a, **k))
    cache = tmp_path / "c.json"
    verify_file(f, 4, sha, cache, LlmModelMissing)
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert verify_file(f, 4, sha, cache, LlmModelMissing) is True
    assert len(calls) == 2
    f.write_bytes(b"abce")  # same size, other content
    with pytest.raises(LlmHashMismatch):
        verify_file(f, 4, sha, cache, LlmModelMissing)


def test_corrupt_cache_ignored_and_rewritten(tmp_path):  # L12
    f = tmp_path / "m.gguf"
    f.write_bytes(b"abcd")
    sha = sha256_file(f)
    cache = tmp_path / "c.json"
    cache.write_text("{not json", encoding="utf-8")
    assert verify_file(f, 4, sha, cache, LlmModelMissing) is True
    data = json.loads(cache.read_text(encoding="utf-8"))
    assert data["version"] == 1 and len(data["files"]) == 1
    assert verify_file(f, 4, sha, cache, LlmModelMissing) is False


def test_cache_entry_for_another_pin_not_trusted(tmp_path):  # L13
    f = tmp_path / "m.gguf"
    f.write_bytes(b"abcd")
    sha = sha256_file(f)
    st = f.stat()
    cache = tmp_path / "c.json"
    cache.write_text(json.dumps({"version": 1, "files": {
        llm._cache_key(f): {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": "2" * 64}}}), encoding="utf-8")
    assert verify_file(f, 4, sha, cache, LlmModelMissing) is True


def test_runtime_hash_checked_only_when_pinned(cfg):  # L14
    exe = llm.runtime_exe(cfg)
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"not a real exe")
    assert verify_runtime(cfg) is False  # presence only
    wrong = dataclasses.replace(RUNTIME, exe_sha256="0" * 64)
    with pytest.raises(LlmHashMismatch):
        verify_runtime(cfg, wrong)
    right = dataclasses.replace(RUNTIME, exe_sha256=sha256_file(exe))
    assert verify_runtime(cfg, right) is True and verify_runtime(cfg, right) is False


# ---------------------------------------------------------------- argv and env

def test_build_argv_exact():  # L15
    argv = build_argv(["C:/x/llama-server.exe"], Path("C:/m/model.gguf"), 12345, "KEY")
    assert argv == ["C:/x/llama-server.exe", "-m", str(Path("C:/m/model.gguf")), "--host", "127.0.0.1", "--port",
                    "12345", "--api-key", "KEY", "--offline", "--no-webui", "--no-slots", "-c", "8192", "-np", "1",
                    "-ngl", "all", "-s", "42", "--reasoning", "off"]
    assert build_argv(["x"], Path("m"), 1, "k", device="Vulkan0")[-2:] == ["-dev", "Vulkan0"]


def test_build_argv_never_opens_network_or_tools():  # L16
    for kw in ({}, {"gpu_layers": "0"}, {"device": "Vulkan0"}):
        argv = build_argv(["llama-server"], Path("m.gguf"), 1, "k", **kw)
        for bad in ("-hf", "--hf-repo", "--tools", "--agent", "--webui", "--log-file", "0.0.0.0"):
            assert bad not in argv
        assert argv.count("--host") == 1 and argv[argv.index("--host") + 1] == "127.0.0.1"
        assert "--offline" in argv


def test_build_env_is_an_allowlist(monkeypatch):  # L17
    for k, v in HOSTILE.items():
        monkeypatch.setenv(k, v)
    env = build_env([FAKE_CMD[0]])
    assert {k.upper() for k in env} <= set(ALLOWED_ENV) | {"PATH"}
    assert env["PATH"].split(os.pathsep)[0] == str(Path(FAKE_CMD[0]).parent)
    if WIN:
        assert "system32" in env["PATH"].lower()
    assert not any(k.upper().startswith(("LLAMA", "HF_", "HUGGING", "GGML", "PYTHON")) or "PROXY" in k.upper()
                   for k in env)


def test_child_receives_exact_argv_and_scrubbed_env(tmp_path, monkeypatch):  # L18
    for k, v in HOSTILE.items():
        monkeypatch.setenv(k, v)
    srv, model = make_server(tmp_path)
    with srv:
        rec = record_of(model)
        assert rec["argv"] == build_argv(FAKE_CMD, model, srv.port, srv._key)[len(FAKE_CMD):]
        keys = {k.upper() for k in rec["env"]}
        bad = [k for k in keys if k.startswith(("LLAMA", "HF_", "HUGGING", "GGML", "PYTHON")) or "PROXY" in k]
        assert not bad, bad
        assert keys - {"PATH", *ALLOWED_ENV} <= {"__PYVENV_LAUNCHER__"}


def test_child_bound_to_loopback_only(tmp_path):  # L19
    srv, model = make_server(tmp_path)
    with srv:
        assert record_of(model)["bound"] == ["127.0.0.1", srv.port]
    params = inspect.signature(LlamaServer.__init__).parameters
    assert not any("host" in p for p in params)


def test_api_key_random_per_start_and_sent(tmp_path):  # L20
    keys = []
    for i in range(2):
        srv, model = make_server(tmp_path, f"m{i}.gguf", log_path=tmp_path / f"s{i}.log")
        with srv:
            keys.append(srv._key)
            srv.chat(USER_MSG)
        posts = [r for r in requests_of(model) if r["method"] == "POST"]
        assert posts and all(r["auth_ok"] for r in posts)
    assert keys[0] != keys[1] and all(len(k) >= 40 for k in keys)


# ---------------------------------------------------------------- start, chat, timeouts

def test_start_waits_through_loading_503(tmp_path):  # L21
    srv, model = make_server(tmp_path, load_s=1.0)
    t0 = time.monotonic()
    with srv:
        assert time.monotonic() - t0 >= 0.95
        assert srv.start_ms is not None and srv.start_ms >= 950
        health = [r for r in requests_of(model) if r["path"] == "/health"]
        assert len(health) >= 3


def test_chat_sends_the_d10_fields(tmp_path):  # L22
    srv, model = make_server(tmp_path)
    with srv:
        res = srv.chat(USER_MSG)
        assert srv.last_used is not None
    assert res.text == "ECHO: hello world" and res.finish_reason == "stop"
    assert (res.prompt_tokens, res.completion_tokens) == (2, 3) and res.ms >= 0
    body = [r for r in requests_of(model) if r["method"] == "POST"][0]["body"]
    assert body["temperature"] == 0 and body["seed"] == 42 and body["max_tokens"] == 600
    assert body["stream"] is False and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"] == USER_MSG and body["model"] == "fake"


def test_chat_works_with_network_blocked(tmp_path):  # L23
    from memdex.offline import block_network
    block_network()
    srv, _ = make_server(tmp_path)
    with srv:
        assert srv.chat(USER_MSG).text == "ECHO: hello world"


def test_chat_calls_are_serialised(tmp_path):  # L24
    srv, model = make_server(tmp_path, mode="slow_chat", chat_delay_s=0.5)
    results = []
    with srv:
        threads = [threading.Thread(target=lambda: results.append(srv.chat(USER_MSG).text)) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
    assert len(results) == 2
    chats = [r for r in requests_of(model) if r["method"] == "POST"]
    assert len(chats) == 2 and max(r["active"] for r in chats) == 1


def test_start_timeout_raises_504_and_kills_child(tmp_path):  # L25
    srv, model = make_server(tmp_path, mode="never_healthy", start_timeout=2)
    with pytest.raises(LlmStartTimeout) as e:
        srv.start()
    assert e.value.status == 504
    assert str(tmp_path / "server.log") in str(e.value) and "try again" in str(e.value)
    assert not _alive(srv.pid) and not _alive(fake_pid_of(model)) and _port_closed(srv.port)


def test_early_exit_raises_start_failed_fast_with_log_tail(tmp_path):  # L26
    srv, _ = make_server(tmp_path, mode="exit_early", exit_code=7, start_timeout=30)
    t0 = time.monotonic()
    with pytest.raises(LlmStartFailed) as e:
        srv.start()
    assert time.monotonic() - t0 < 3
    assert "code 7" in str(e.value) and "error loading model: fake" in str(e.value)
    assert str(tmp_path / "server.log") in str(e.value) and "try again" in str(e.value)


def test_generation_timeout_stops_child_before_raising(tmp_path):  # L27
    srv, model = make_server(tmp_path, mode="slow_chat", chat_delay_s=5, gen_timeout=1)
    with srv:
        pid, fpid = srv.pid, fake_pid_of(model)
        t0 = time.monotonic()
        with pytest.raises(LlmTimeout) as e:
            srv.chat(USER_MSG)
        assert time.monotonic() - t0 < 3
        assert str(tmp_path / "server.log") in str(e.value) and "retry" in str(e.value)
        assert not _alive(pid) and _wait_dead(fpid, 2.0)  # already dead here, not only after the `with`


def test_http_error_is_bad_response(tmp_path):  # L28
    srv, _ = make_server(tmp_path, mode="http_500")
    with srv, pytest.raises(LlmBadResponse) as e:
        srv.chat(USER_MSG)
    assert "fake failure" in str(e.value) and str(tmp_path / "server.log") in str(e.value)
    assert "check the log" in str(e.value)


def test_unparsable_reply_is_bad_response(tmp_path):  # L29
    srv, _ = make_server(tmp_path, mode="bad_json")
    with srv, pytest.raises(LlmBadResponse) as e:
        srv.chat(USER_MSG)
    assert str(tmp_path / "server.log") in str(e.value) and "check that the runtime" in str(e.value)


def test_chat_after_child_died_is_server_exited(tmp_path):  # L30
    srv, _ = make_server(tmp_path)
    with srv:
        srv._proc.kill()
        srv._proc.wait(10)
        with pytest.raises(LlmServerExited) as e:
            srv.chat(USER_MSG)
        assert str(tmp_path / "server.log") in str(e.value) and "start it again" in str(e.value)


# ---------------------------------------------------------------- stop and orphans

def test_stop_idempotent_and_never_raises(tmp_path):  # L31
    srv, _ = make_server(tmp_path)
    assert srv.stop() is None  # never started
    srv.start()
    first = srv.stop()
    assert first is not None and srv.stop() == first
    assert not srv.running


def test_exception_inside_with_kills_child_and_propagates(tmp_path):  # L32
    srv, model = make_server(tmp_path)
    with pytest.raises(ValueError, match="boom"):
        with srv:
            pid, fpid = srv.pid, fake_pid_of(model)
            raise ValueError("boom")
    assert not _alive(pid) and _wait_dead(fpid, 2.0)


def test_keyboard_interrupt_inside_with_kills_child(tmp_path):  # L33
    srv, model = make_server(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        with srv:
            pid, fpid = srv.pid, fake_pid_of(model)
            raise KeyboardInterrupt
    assert not _alive(pid) and _wait_dead(fpid, 2.0)


def test_interrupt_during_start_kills_child(tmp_path, monkeypatch):  # L34
    calls = []
    holder = {}

    def probe(port):
        calls.append(port)
        if len(calls) >= 2:
            holder["fpid"] = fake_pid_of(holder["model"])  # the fake has written its record before the interrupt
            raise KeyboardInterrupt
        return False

    monkeypatch.setattr(llm, "_health_ok", probe)
    srv, model = make_server(tmp_path, mode="never_healthy")
    holder["model"] = model
    with pytest.raises(KeyboardInterrupt):
        srv.start()
    assert not _alive(srv.pid) and _wait_dead(holder["fpid"], 2.0)
    assert srv._log is None
    os.remove(tmp_path / "server.log")  # no handle left open


@win_only
def test_grandchild_dies_with_child(tmp_path):  # L35
    srv, model = make_server(tmp_path, grandchild=True)
    with srv:
        gc = record_of(model)["grandchild_pid"]
        assert gc and _alive(gc)
    assert _wait_dead(gc) and not _alive(srv.pid)


HELPER_HARD_KILL = """
import sys, time, json
sys.path.insert(0, sys.argv[1])
from memdex import llm
cmd = [sys.executable, "-I", sys.argv[2]]
srv = llm.LlamaServer(cmd, sys.argv[3], log_path=sys.argv[4])
srv.start()
print(json.dumps({"pid": srv.pid, "port": srv.port}), flush=True)
time.sleep(120)
"""


@win_only
def test_hard_killed_parent_leaves_no_orphan(tmp_path):  # L36
    model, _ = fake_model(tmp_path)
    helper = subprocess.Popen([sys.executable, "-c", HELPER_HARD_KILL, str(REPO), str(FAKE), str(model),
                               str(tmp_path / "h.log")], stdout=subprocess.PIPE, text=True)
    try:
        info = json.loads(helper.stdout.readline())
        assert _alive(info["pid"])
        helper.kill()  # TerminateProcess: no finally, no atexit - only the job object can stop the child
        helper.wait(10)
        assert _wait_dead(info["pid"], 5.0)
        assert _port_closed(info["port"])
    finally:
        if helper.poll() is None:
            helper.kill()
        helper.stdout.close()


HELPER_CTRL_C = """
import sys, time, json, threading, _thread
sys.path.insert(0, sys.argv[1])
from memdex import llm
cmd = [sys.executable, "-I", sys.argv[2]]
srv = llm.LlamaServer(cmd, sys.argv[3], log_path=sys.argv[4], gen_timeout=60)
interrupted, elapsed = False, None
try:
    with srv:
        pid = srv.pid
        threading.Timer(1.0, _thread.interrupt_main).start()
        t0 = time.monotonic()
        try:
            srv.chat([{"role": "user", "content": "hi"}])
        finally:
            elapsed = time.monotonic() - t0
except KeyboardInterrupt:
    interrupted = True
print(json.dumps({"interrupted": interrupted, "elapsed": elapsed, "child_pid": pid, "stop_code": srv.stop()}), flush=True)
"""


@win_only
def test_ctrl_c_mid_generation_returns_fast_and_stops(tmp_path):  # L37
    model, _ = fake_model(tmp_path, mode="slow_chat", chat_delay_s=30)
    out = subprocess.run([sys.executable, "-c", HELPER_CTRL_C, str(REPO), str(FAKE), str(model),
                          str(tmp_path / "h.log")], capture_output=True, text=True, timeout=60)
    info = json.loads(out.stdout.strip().splitlines()[-1])
    assert info["interrupted"] is True and info["elapsed"] < 3
    assert _wait_dead(info["child_pid"], 5.0)


def test_log_holds_last_run_and_handle_released(tmp_path):  # L38
    log = tmp_path / "server.log"
    ports = []
    for _ in range(2):
        srv, _m = make_server(tmp_path, log_path=log)
        with srv:
            ports.append(srv.port)
    text = log.read_text(encoding="utf-8", errors="replace")
    assert text.count("listening") == 1 and f":{ports[1]}" in text
    os.remove(log)  # Windows refuses while any handle is open


# ---------------------------------------------------------------- open_server and module hygiene

# ---------------------------------------------------------------- review r1 regressions (F1, F2, F4, F6)

def test_failed_job_assignment_still_stops_fast(tmp_path, monkeypatch):  # L46 (F1)
    monkeypatch.setattr(llm._Job, "assign", lambda self, pid: False)
    srv, model = make_server(tmp_path)
    srv.start()
    fpid = fake_pid_of(model)
    t0 = time.monotonic()
    srv.stop()
    assert time.monotonic() - t0 < 3, "stop() waited out STOP_WAIT on an empty job object"
    assert not _alive(srv.pid) and _wait_dead(fpid, 2.0)


def test_failed_popen_releases_the_log_handle(tmp_path):  # L47 (F2)
    srv = LlamaServer([str(tmp_path / "no-such-llama-server.exe")], tmp_path / "m.gguf",
                      log_path=tmp_path / "server.log")
    with pytest.raises(LlmStartFailed) as e:
        srv.start()
    assert srv._log is None
    assert str(tmp_path / "server.log") in str(e.value) and "reinstall" in str(e.value)
    os.remove(tmp_path / "server.log")  # Windows refuses while any handle is open


def test_unusable_log_location_is_start_failed(tmp_path):  # L48 (F4)
    blocker = tmp_path / "afile"
    blocker.write_text("x", encoding="utf-8")
    srv, _ = make_server(tmp_path, log_path=blocker / "sub" / "server.log")
    with pytest.raises(LlmStartFailed) as e:
        srv.start()
    assert e.value.status == 500 and str(blocker / "sub" / "server.log") in str(e.value)
    assert "writable" in str(e.value) and srv.pid is None


def test_free_port_failure_is_start_failed(tmp_path, monkeypatch):  # L49 (F4)
    def no_port():
        raise OSError("no sockets")

    monkeypatch.setattr(llm, "free_port", no_port)
    srv, _ = make_server(tmp_path)
    with pytest.raises(LlmStartFailed) as e:
        srv.start()
    assert "no sockets" in str(e.value) and "try again" in str(e.value)


def test_dropped_connection_with_live_child_is_server_exited(tmp_path):  # L50 (F6)
    srv, model = make_server(tmp_path, mode="drop")
    with srv:
        with pytest.raises(LlmServerExited) as e:
            srv.chat(USER_MSG)
        assert srv.running and str(tmp_path / "server.log") in str(e.value)


def test_socket_timeout_stops_child_and_names_log(tmp_path, monkeypatch):  # L51 (F6)
    srv, model = make_server(tmp_path)
    with srv:
        fpid = fake_pid_of(model)

        def timed_out(self):
            raise socket.timeout("timed out")

        monkeypatch.setattr(llm.http.client.HTTPConnection, "getresponse", timed_out)
        with pytest.raises(LlmTimeout) as e:
            srv.chat(USER_MSG)
        assert str(tmp_path / "server.log") in str(e.value) and "retry" in str(e.value)
        assert _wait_dead(fpid, 2.0)


def test_generic_request_failure_is_bad_response(tmp_path, monkeypatch):  # L52 (F6)
    import http.client
    srv, _ = make_server(tmp_path)
    with srv:
        def broken(self):
            raise http.client.BadStatusLine("junk")

        monkeypatch.setattr(llm.http.client.HTTPConnection, "getresponse", broken)
        with pytest.raises(LlmBadResponse) as e:
            srv.chat(USER_MSG)
        assert "chat request failed" in str(e.value) and str(tmp_path / "server.log") in str(e.value)
        assert srv.running


def test_interrupt_in_bare_chat_stops_child_before_any_stop(tmp_path, monkeypatch):  # L53 (F6, dev 4)
    srv, model = make_server(tmp_path, mode="slow_chat", chat_delay_s=30)
    srv.start()
    try:
        fpid = fake_pid_of(model)
        real_join = threading.Thread.join

        def join(self, timeout=None):
            if self.name == "memdex-llm-chat":
                raise KeyboardInterrupt
            return real_join(self, timeout)

        monkeypatch.setattr(threading.Thread, "join", join)
        with pytest.raises(KeyboardInterrupt):
            srv.chat(USER_MSG)
        monkeypatch.undo()
        assert srv._proc.poll() is not None and _wait_dead(fpid, 3.0)  # dead before the explicit stop() below
    finally:
        srv.stop()


def test_relative_model_path_is_made_absolute(tmp_path, monkeypatch):  # L54 (F8)
    monkeypatch.chdir(tmp_path)
    srv = LlamaServer(FAKE_CMD, Path("rel.gguf"), log_path=tmp_path / "server.log")
    assert srv._model.is_absolute() and srv._model == tmp_path / "rel.gguf"


def test_open_server_verifies_before_spawning(cfg, monkeypatch):  # L39
    exe = llm.runtime_exe(cfg)
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"x")
    spec = dataclasses.replace(MODELS["granite-4.2-3b"], size=4, sha256="3" * 64)
    mf = llm.model_file(cfg, spec)
    mf.write_bytes(b"abcd")  # right size, wrong bytes

    def boom(*a, **k):
        raise AssertionError("spawned a process before verification finished")

    monkeypatch.setattr(subprocess, "Popen", boom)
    with pytest.raises(LlmHashMismatch):
        open_server(cfg, spec)


def test_open_server_end_to_end(cfg, monkeypatch):  # L40
    monkeypatch.setattr(llm, "runtime_command", lambda c: FAKE_CMD)
    exe = llm.runtime_exe(cfg)
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"placeholder")
    mf = llm.llm_dir(cfg) / "fake.gguf"
    mf.write_text(json.dumps({}), encoding="utf-8")
    spec = ModelSpec(name="fake", file="fake.gguf", size=mf.stat().st_size, sha256=sha256_file(mf), repo="x/y",
                     revision="r", url="u", licence="Apache-2.0", template_family="granite")
    with open_server(cfg, spec) as srv:
        assert srv.chat(USER_MSG).text == "ECHO: hello world"
    assert llm.verified_cache_path(cfg).is_file()
    assert llm.server_log_path(cfg).is_file() and "listening" in llm.server_log_path(cfg).read_text(errors="replace")


IMPORT_PROBE = """
import sys, os, json, threading, subprocess
sys.path.insert(0, sys.argv[1])
def boom(*a, **k):
    raise AssertionError("Popen called at import")
subprocess.Popen = boom
before_mods, before_threads, before_files = set(sys.modules), threading.active_count(), set(os.listdir("."))
import memdex.llm
new = set(sys.modules) - before_mods
print(json.dumps({"new": sorted(new), "threads": threading.active_count() - before_threads,
                  "files": sorted(set(os.listdir(".")) - before_files),
                  "ctypes_new": "ctypes" in new}))
"""


def test_import_has_no_side_effects(tmp_path):  # L41
    out = subprocess.run([sys.executable, "-I", "-c", IMPORT_PROBE, str(REPO)], cwd=tmp_path, capture_output=True,
                         text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    info = json.loads(out.stdout.strip().splitlines()[-1])
    assert info["threads"] == 0 and info["files"] == [] and info["ctypes_new"] is False
    foreign = [m for m in info["new"] if m.split(".")[0] not in sys.stdlib_module_names
               and m.split(".")[0] != "memdex"]
    assert not foreign, foreign


def _imported_top_levels(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_llm_and_fake_import_only_stdlib():  # L42
    for path in (REPO / "memdex" / "llm.py", FAKE):
        names = _imported_top_levels(path)
        assert names <= set(sys.stdlib_module_names) | {"memdex"}, (path.name, names)
        assert not names & {"urllib", "ssl", "ftplib", "smtplib"}, (path.name, names)


def test_free_port_is_loopback_and_bindable():  # L43
    port = free_port()
    assert 0 < port < 65536
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))


def test_second_start_refused(tmp_path):  # L44
    srv, _ = make_server(tmp_path)
    with srv:
        pid = srv.pid
        with pytest.raises(LlmError):
            srv.start()
        assert srv.running and srv.pid == pid
        assert srv.chat(USER_MSG).text == "ECHO: hello world"


def test_api_key_never_starts_with_a_dash(monkeypatch):  # L45 (added in BUILD: a "-..." key is read as a flag)
    drawn = iter(["-" + "a" * 42, "--" + "b" * 41, "c" * 43])
    monkeypatch.setattr(llm.secrets, "token_urlsafe", lambda n: next(drawn))
    assert llm._new_key() == "c" * 43
