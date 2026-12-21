"""Local model behind `memdex answer`: the pinned llama.cpp runtime + GGUF registry, verify-once sha256,
and a loopback-only llama-server child that always stops. Stdlib only; nothing happens at import
(the hook must never pay for this module - P3A-07 tests that it is never imported there)."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Sequence

if TYPE_CHECKING:  # Config is only a type here: importing it would drag the config machinery into every importer
    from .config import Config

# The one and only host. A module constant, not a parameter anywhere: nothing can ask for a wider bind.
HOST = "127.0.0.1"

# The child's whole environment is built from this list (plus a rebuilt PATH), never copied wholesale, so
# LLAMA_ARG_* (tools, downloads), HF_* tokens, proxies and PYTHON* cannot reach it by accident. The profile
# folders are here so the GPU driver can keep its shader cache between starts (P3A-04 measures that).
ALLOWED_ENV = ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA",
               "APPDATA", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")

DEFAULT_CTX = 8192
DEFAULT_SEED = 42
DEFAULT_MAX_TOKENS = 600
START_TIMEOUT = 90.0
GEN_TIMEOUT = 120.0
HEALTH_POLL = 0.25
STOP_WAIT = 10.0


# ---------------------------------------------------------------- registry (values are P3A-01's pins)

@dataclass(frozen=True)
class RuntimeSpec:
    name: str
    version: str
    build: str
    commit: str
    licence: str
    folder: str              # under <model_dir>/llm/
    exe: str
    exe_sha256: str | None   # None until P3A-04 reads the extracted exe; then only presence is checked
    zip_name: str
    zip_size: int
    zip_sha256: str
    zip_url: str


@dataclass(frozen=True)
class ModelSpec:
    name: str
    file: str
    size: int
    sha256: str
    repo: str
    revision: str
    url: str                 # https://huggingface.co/<repo>/resolve/<revision>/<file>
    licence: str
    template_family: str     # "granite" | "gemma"


RUNTIME = RuntimeSpec(
    name="llama.cpp",
    version="v1.1.1",
    build="b12977",
    commit="1579b02545274244eb159d204218d8dfab37baf0",
    licence="MIT",
    folder="llama.cpp-b12977",
    exe="llama-server.exe",
    exe_sha256=None,
    zip_name="llama-b12977-bin-win-vulkan-x64.zip",
    zip_size=38599391,
    zip_sha256="7eb25d19b6279242eadcd6bca45a1ffb2660b7de7fe074014ae6e2dc739c511f",
    zip_url="https://github.com/ggml-org/llama.cpp/releases/download/b12977/llama-b12977-bin-win-vulkan-x64.zip",
)


def _model(name: str, repo: str, file: str, size: int, sha256: str, revision: str, family: str) -> ModelSpec:
    return ModelSpec(name=name, file=file, size=size, sha256=sha256, repo=repo, revision=revision,
                     url=f"https://huggingface.co/{repo}/resolve/{revision}/{file}",
                     licence="Apache-2.0", template_family=family)


MODELS: dict[str, ModelSpec] = {
    "granite-4.2-8b": _model(
        "granite-4.2-8b", "ibm-granite/granite-4.2-8b-GGUF", "granite-4.2-8b-Q4_K_M.gguf", 5347917952,
        "16a9369d0805f80b7377d25d87f937a90c05dc04ad79173a52001e42c9aab311",
        "40810e10af3567962da08f06a982d795f4238bd5", "granite"),
    "gemma-4-12b": _model(
        "gemma-4-12b", "google/gemma-4-12B-it-qat-q4_0-gguf", "gemma-4-12b-it-qat-q4_0.gguf", 6975879296,
        "93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b",
        "29d097773436b69ff9feafd636ab4cf873786537", "gemma"),
    "granite-4.2-3b": _model(
        "granite-4.2-3b", "ibm-granite/granite-4.2-3b-GGUF", "granite-4.2-3b-Q4_K_M.gguf", 2244011552,
        "e0406663965846ae22a403456eb826ccce5f450840491f71952f18a7cb78e7d5",
        "c40945d71cd90f249a56985e8155551a9188dc30", "granite"),
}

# Provisional: P3A-09 sets it from the held-out answer eval.
DEFAULT_MODEL = "granite-4.2-8b"


# ---------------------------------------------------------------- errors (P3A-01 D12 as code)

class LlmError(RuntimeError):
    """Base of every local-model failure. `status` is for the UI, `exit_code` for the CLI."""
    code = "llm_error"
    status = 500
    exit_code = 1


class LlmUnknownModel(LlmError):
    code = "llm_unknown_model"
    status = 400
    exit_code = 2


class LlmRuntimeMissing(LlmError):
    code = "llm_runtime_missing"
    status = 503


class LlmModelMissing(LlmError):
    code = "llm_model_missing"
    status = 503


class LlmHashMismatch(LlmError):
    # 503 with "missing": the service is unavailable until the user replaces the file.
    code = "llm_hash_mismatch"
    status = 503


class LlmStartFailed(LlmError):
    code = "llm_start_failed"
    status = 500


class LlmStartTimeout(LlmError):
    code = "llm_start_timeout"
    status = 504


class LlmTimeout(LlmError):
    code = "llm_timeout"
    status = 504


class LlmBadResponse(LlmError):
    code = "llm_bad_response"
    status = 500


class LlmServerExited(LlmError):
    code = "llm_server_exited"
    status = 500


# ---------------------------------------------------------------- paths

def llm_dir(cfg: "Config") -> Path:
    return cfg.model_dir / "llm"


def runtime_exe(cfg: "Config", runtime: RuntimeSpec = RUNTIME) -> Path:
    return llm_dir(cfg) / runtime.folder / runtime.exe


def runtime_command(cfg: "Config") -> list[str]:
    # The test seam: tests (and P3A-07's child-script tests) replace this attribute with the fake server.
    # There is deliberately no environment variable for it - that would be a code-execution switch.
    return [str(runtime_exe(cfg))]


def model_file(cfg: "Config", spec: ModelSpec) -> Path:
    return llm_dir(cfg) / spec.file


def get_model(name: str | None = None) -> ModelSpec:
    key = name or DEFAULT_MODEL
    try:
        return MODELS[key]
    except KeyError:
        raise LlmUnknownModel(f"unknown model {key!r}; choose one of: {', '.join(MODELS)}") from None


def verified_cache_path(cfg: "Config") -> Path:
    return cfg.data_dir / "llm" / "verified.json"


def server_log_path(cfg: "Config") -> Path:
    return cfg.data_dir / "logs" / "llm_server.log"


# ---------------------------------------------------------------- verify once

def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _cache_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(path))


def _read_cache(cache: Path) -> dict:
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
        files = data.get("files") if isinstance(data, dict) and data.get("version") == 1 else None
        return files if isinstance(files, dict) else {}
    except (OSError, ValueError):
        return {}  # unreadable or foreign cache: ignored, rewritten on the next success


def _write_cache(cache: Path, files: dict) -> None:
    # Atomic, and best effort: a read-only data dir must not turn a verified model into a failure.
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.name + ".tmp")
        tmp.write_text(json.dumps({"version": 1, "files": files}, indent=1), encoding="utf-8")
        os.replace(tmp, cache)
    except OSError:
        pass


def verify_file(path: Path, size: int | None, sha256: str, cache: Path, missing: type[LlmError]) -> bool:
    """True = hashed now, False = cache hit. Raises `missing` or LlmHashMismatch; never deletes the file.

    A multi-GB model is hashed once, not per question: the cache entry counts only while size, mtime and the
    pinned sha256 all still match. `size` is None for a file whose size is not pinned (the runtime exe).
    """
    path = Path(path)
    if not path.is_file():
        raise missing(f"file not found: {path} - install it as described in the Phase 3a notes")
    st = path.stat()
    if size is not None and st.st_size != size:
        # Cheap check first: a truncated download is refused without reading gigabytes.
        raise LlmHashMismatch(f"{path} is {st.st_size} bytes, expected {size} - the file is incomplete or the wrong one; "
                              "replace it (MemDex never deletes your files)")
    files = _read_cache(cache)
    key = _cache_key(path)
    entry = files.get(key)
    if (isinstance(entry, dict) and entry.get("size") == st.st_size and entry.get("mtime_ns") == st.st_mtime_ns
            and entry.get("sha256") == sha256):
        return False
    actual = sha256_file(path)
    if actual != sha256:
        if key in files:
            del files[key]
            _write_cache(cache, files)
        raise LlmHashMismatch(f"{path} has sha256 {actual}, expected {sha256} - the file is corrupt or the wrong one; "
                              "replace it (MemDex never deletes your files)")
    files[key] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": actual}
    _write_cache(cache, files)
    return True


def verify_model(cfg: "Config", spec: ModelSpec) -> bool:
    return verify_file(model_file(cfg, spec), spec.size, spec.sha256, verified_cache_path(cfg), LlmModelMissing)


def verify_runtime(cfg: "Config", runtime: RuntimeSpec = RUNTIME) -> bool:
    exe = runtime_exe(cfg, runtime)
    if runtime.exe_sha256 is None:
        # The extracted exe's hash is unknown until P3A-04 reads it; until then presence is all that can be checked.
        if not exe.is_file():
            raise LlmRuntimeMissing(f"llama-server not found: {exe} - install the pinned runtime ({runtime.zip_name})")
        return False
    return verify_file(exe, None, runtime.exe_sha256, verified_cache_path(cfg), LlmRuntimeMissing)


# ---------------------------------------------------------------- argv, env, port

def free_port() -> int:
    # Bind, read, close. No retry loop: a lost race shows up as LlmStartFailed with the bind error in the log tail.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


def _new_key() -> str:
    # token_urlsafe's alphabet includes "-": a key that starts with one reads as a flag to the child's argument
    # parser (seen as a ~1-in-64 start failure in the full suite), so such a key is drawn again.
    while True:
        key = secrets.token_urlsafe(32)
        if not key.startswith("-"):
            return key


def build_argv(command: Sequence[str], model: Path, port: int, api_key: str, *, ctx: int = DEFAULT_CTX,
               gpu_layers: str = "all", seed: int = DEFAULT_SEED, device: str | None = None) -> list[str]:
    # Never -hf, --tools, --agent, --webui or another host. The key stays on argv, not in LLAMA_ARG_API_KEY,
    # so "no LLAMA_ARG_* in the child's environment" can stay absolute. No --log-file: MemDex owns the log.
    argv = [*command, "-m", str(model), "--host", HOST, "--port", str(port), "--api-key", api_key,
            "--offline", "--no-webui", "--no-slots", "-c", str(ctx), "-np", "1", "-ngl", str(gpu_layers),
            "-s", str(seed), "--reasoning", "off"]
    if device:
        argv += ["-dev", device]
    return argv


def build_env(command: Sequence[str], environ: Mapping[str, str] | None = None) -> dict[str, str]:
    src = os.environ if environ is None else environ
    upper = {k.upper(): v for k, v in src.items()}
    env = {k: upper[k] for k in ALLOWED_ENV if k in upper}
    root = upper.get("SYSTEMROOT") or r"C:\Windows"
    folder = str(Path(command[0]).parent) if command else ""
    parts = [p for p in (folder, os.path.join(root, "System32") if sys.platform == "win32" else "") if p]
    env["PATH"] = os.pathsep.join(parts)
    return env


# ---------------------------------------------------------------- the Windows job object

class _Job:
    """A job with KILL_ON_JOB_CLOSE: the child (and anything it spawns) dies when MemDex's handle closes,
    including when MemDex is hard-killed or its console is closed. ctypes loads lazily, so importing this
    module never touches it. Off Windows, or if the job cannot be made, every method is a harmless no-op."""

    def __init__(self) -> None:
        self._k = None
        self._h = None
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import wintypes

            class BASIC(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                            ("SchedulingClass", wintypes.DWORD)]

            class IO(ctypes.Structure):
                _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOps", "WriteOps", "OtherOps",
                                                           "ReadBytes", "WriteBytes", "OtherBytes")]

            class EXT(ctypes.Structure):
                _fields_ = [("Basic", BASIC), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                            ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                            ("PeakJobMemoryUsed", ctypes.c_size_t)]

            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.CreateJobObjectW.restype = wintypes.HANDLE
            k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            k.OpenProcess.restype = wintypes.HANDLE
            k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            k.CloseHandle.argtypes = [wintypes.HANDLE]
            h = k.CreateJobObjectW(None, None)
            if not h:
                return
            info = EXT()
            info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k.SetInformationJobObject(h, 9, ctypes.byref(info), ctypes.sizeof(info)):
                k.CloseHandle(h)
                return
            self._k, self._h = k, h
        except Exception:
            self._k = self._h = None

    @property
    def active(self) -> bool:
        return self._h is not None

    def assign(self, pid: int) -> bool:
        if not self._h:
            return False
        proc = self._k.OpenProcess(0x0100 | 0x0001, False, pid)  # PROCESS_SET_QUOTA | PROCESS_TERMINATE
        if not proc:
            return False
        try:
            return bool(self._k.AssignProcessToJobObject(self._h, proc))
        finally:
            self._k.CloseHandle(proc)

    def terminate(self, code: int = 1) -> None:
        if self._h:
            self._k.TerminateJobObject(self._h, code)

    def close(self) -> None:
        if self._h:
            h, self._h = self._h, None
            self._k.CloseHandle(h)


# ---------------------------------------------------------------- the server child

@dataclass(frozen=True)
class ChatResult:
    text: str
    finish_reason: str
    prompt_tokens: int | None
    completion_tokens: int | None
    ms: float
    raw: dict


def _health_ok(port: int) -> bool:
    """One /health probe. 200 = ready; 503 (loading), refused or timed out = not yet."""
    conn = http.client.HTTPConnection(HOST, port, timeout=1.0)
    try:
        conn.request("GET", "/health")
        resp = conn.getresponse()
        resp.read()
        return resp.status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def _log_tail(path: Path, lines: int = 20) -> str:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


class LlamaServer:
    """One llama-server child on a free loopback port with a random per-start API key.

    Use as a context manager; `stop()` runs on any exit (exception, Ctrl+C) and the job object covers the
    rest (hard kill). One lock serialises `chat` calls: the child runs a single slot (-np 1).
    There is no host parameter, ever.
    """

    def __init__(self, command: Sequence[str], model: Path, *, log_path: Path, cwd: Path | None = None,
                 start_timeout: float = START_TIMEOUT, gen_timeout: float = GEN_TIMEOUT, ctx: int = DEFAULT_CTX,
                 gpu_layers: str = "all", seed: int = DEFAULT_SEED, device: str | None = None,
                 model_name: str = "local") -> None:
        self._command = list(command)
        # Absolute, because the child runs with cwd = the exe folder and a relative path would resolve there.
        self._model = Path(model).absolute()
        self._log_path = Path(log_path)
        self._cwd = Path(cwd) if cwd else None
        self._start_timeout = start_timeout
        self._gen_timeout = gen_timeout
        self._ctx, self._gpu_layers, self._seed, self._device = ctx, gpu_layers, seed, device
        self._model_name = model_name
        self._proc: subprocess.Popen | None = None
        self._job: _Job | None = None
        self._log = None
        self._key = ""
        self._port: int | None = None
        self._exit_code: int | None = None
        self._chat_lock = threading.Lock()
        self._start_ms: float | None = None
        self._last_used: float | None = None

    # -- read-only state
    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc else None

    @property
    def port(self) -> int | None:
        return self._port

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def start_ms(self) -> float | None:
        return self._start_ms

    @property
    def last_used(self) -> float | None:
        return self._last_used

    # -- lifecycle
    def start(self) -> "LlamaServer":
        if self.running:
            raise LlmError("llama-server is already running for this object; stop it first")
        self._exit_code = None
        t0 = time.monotonic()
        try:
            self._spawn()
            deadline = t0 + self._start_timeout
            while True:
                if self._proc.poll() is not None:
                    raise LlmStartFailed(
                        f"llama-server exited with code {self._proc.returncode} before it was ready; "
                        f"last log lines ({self._log_path}):\n{_log_tail(self._log_path)}\n"
                        "fix the cause shown in the log, then try again")
                if _health_ok(self._port):
                    if self._proc.poll() is not None:  # makes a foreign listener on a reused port unlikely to pass (a small local race, accepted in D12)
                        continue
                    break
                if time.monotonic() >= deadline:
                    raise LlmStartTimeout(
                        f"llama-server was not ready within {self._start_timeout:g} s; stopped it. "
                        f"Log: {self._log_path}\n{_log_tail(self._log_path)}\n"
                        "check the log for the cause and try again")
                time.sleep(HEALTH_POLL)
            self._start_ms = (time.monotonic() - t0) * 1000.0
            return self
        except BaseException:
            self.stop()
            raise

    def _spawn(self) -> None:
        try:
            self._port = free_port()
        except OSError as e:
            raise LlmStartFailed(f"could not find a free local port for llama-server: {e}; "
                                 "close other programs using the network stack, then try again") from e
        self._key = _new_key()
        argv = build_argv(self._command, self._model, self._port, self._key, ctx=self._ctx,
                          gpu_layers=self._gpu_layers, seed=self._seed, device=self._device)
        env = build_env(self._command)
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self._log_path, "wb")  # one writer, truncated per start: holds exactly the last run
        except OSError as e:
            raise LlmStartFailed(f"could not open the llama-server log {self._log_path}: {e}; check that the "
                                 "folder exists, is writable and the disk is not full, then try again") from e
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        cwd = self._cwd if self._cwd and self._cwd.is_dir() else None
        try:
            self._proc = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=self._log,
                                          stderr=subprocess.STDOUT, creationflags=flags)
        except OSError as e:
            # stop() returns early with no process, so the handle opened above is released here.
            self._log.close()
            self._log = None
            raise LlmStartFailed(f"could not start {self._command[0]}: {e}; log: {self._log_path}; "
                                 "reinstall the llama.cpp runtime, or check that antivirus is not blocking it") from e
        self._job = _Job()
        if not self._job.assign(self._proc.pid):
            # Not fatal, but a hard kill of MemDex would orphan the child. The job is dropped so stop() uses
            # proc.kill() at once: terminating an empty job kills nothing and then waits the full STOP_WAIT.
            self._job.close()
            self._job = None
            if sys.platform == "win32":
                print("memdex: warning - llama-server is not in a job object; it may outlive a hard kill",
                      file=sys.stderr)

    def stop(self) -> int | None:
        """Idempotent and never raises: __exit__ must not mask the exception that is already propagating."""
        proc = self._proc
        if proc is None:
            return None
        try:
            if proc.poll() is None:
                try:
                    if self._job is not None and self._job.active:
                        self._job.terminate(1)
                    else:
                        proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(STOP_WAIT)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(STOP_WAIT)
                    except Exception:
                        print(f"memdex: warning - llama-server pid {proc.pid} did not stop within {STOP_WAIT:g} s",
                              file=sys.stderr)
            code = proc.poll()
            if code is not None:
                self._exit_code = code
        except Exception:
            pass
        finally:
            try:
                if self._job is not None:
                    self._job.close()
                    self._job = None
            except Exception:
                pass
            try:
                if self._log is not None:
                    self._log.close()
                    self._log = None
            except Exception:
                pass
        return self._exit_code

    def __enter__(self) -> "LlamaServer":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.stop()
        return False

    # -- chat
    def chat(self, messages: list[dict], *, max_tokens: int = DEFAULT_MAX_TOKENS, temperature: float = 0.0,
             seed: int = DEFAULT_SEED, extra: dict | None = None) -> ChatResult:
        if self._proc is None or self._port is None:
            raise LlmError("llama-server is not started")
        body: dict = {"model": self._model_name, "messages": messages, "temperature": temperature, "seed": seed,
                      "max_tokens": max_tokens, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
        if extra:
            body.update(extra)
        payload = json.dumps(body).encode("utf-8")
        with self._chat_lock:
            if self._proc.poll() is not None:
                raise LlmServerExited(f"llama-server has exited (code {self._proc.returncode}); log: {self._log_path}; "
                                       "start it again to retry")
            t0 = time.monotonic()
            box: dict = {}

            def work() -> None:
                conn = http.client.HTTPConnection(HOST, self._port, timeout=self._gen_timeout + 5.0)
                try:
                    conn.request("POST", "/v1/chat/completions", body=payload, headers={
                        "Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
                    resp = conn.getresponse()
                    box["status"], box["data"] = resp.status, resp.read()
                except BaseException as e:  # reported to the waiting thread, never lost in the worker
                    box["error"] = e
                finally:
                    conn.close()

            worker = threading.Thread(target=work, name="memdex-llm-chat", daemon=True)
            worker.start()
            deadline = t0 + self._gen_timeout
            try:
                # Short join slices on a wall-clock deadline: exact timeout, and Ctrl+C lands within ~0.1 s.
                while worker.is_alive():
                    worker.join(0.1)
                    if time.monotonic() >= deadline and worker.is_alive():
                        # The single slot would still be generating, so the child goes before the error does.
                        self.stop()
                        raise LlmTimeout(f"no answer from the local model within {self._gen_timeout:g} s; "
                                         f"stopped llama-server (log: {self._log_path}); try a shorter prompt "
                                         "or a smaller model, then retry")
            except KeyboardInterrupt:
                self.stop()
                raise
            self._last_used = time.monotonic()
            if "error" in box:
                err = box["error"]
                if self._proc.poll() is not None or isinstance(err, (ConnectionError, http.client.RemoteDisconnected)):
                    # A child that dropped the connection is no longer trusted: stopping it makes the class name and
                    # the "start it again" advice true, since start() refuses an object that is still running.
                    self.stop()
                    raise LlmServerExited(f"llama-server is not answering ({err}); log: {self._log_path}; "
                                       "start it again to retry") from None
                if isinstance(err, socket.timeout):
                    self.stop()
                    raise LlmTimeout(f"the local model did not answer in time; stopped llama-server (log: {self._log_path}); "
                                     "try a shorter prompt or a smaller model, then retry") from None
                raise LlmBadResponse(f"chat request failed: {err}; log: {self._log_path}; retry, and if it repeats "
                                     "check the log") from None
            return self._parse(box["status"], box["data"], (time.monotonic() - t0) * 1000.0)

    def _parse(self, status: int, data: bytes, ms: float) -> ChatResult:
        try:
            raw = json.loads(data.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raw = None
        if status != 200:
            msg = ""
            if isinstance(raw, dict) and isinstance(raw.get("error"), dict):
                msg = str(raw["error"].get("message", ""))
            raise LlmBadResponse(f"llama-server answered HTTP {status}: {msg or data[:200].decode('utf-8', 'replace')}; "
                                 f"log: {self._log_path}; retry, and if it repeats check the log")
        try:
            choice = raw["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str):
                raise TypeError("content is not text")
        except (TypeError, KeyError, IndexError):
            raise LlmBadResponse("llama-server reply is not an OpenAI chat completion (no choices[0].message.content); "
                                 f"log: {self._log_path}; check that the runtime and model versions match") from None
        usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
        return ChatResult(text=text, finish_reason=str(choice.get("finish_reason") or ""),
                          prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                          ms=ms, raw=raw)


def open_server(cfg: "Config", model: "str | ModelSpec | None" = None, *, verify: bool = True, **kw) -> LlamaServer:
    """Resolve runtime + model and verify BOTH before anything is spawned. Returns an UNSTARTED server:
    `with open_server(cfg) as srv: srv.chat([...])`."""
    spec = model if isinstance(model, ModelSpec) else get_model(model)
    if verify:
        verify_runtime(cfg)
        verify_model(cfg, spec)
    exe_dir = runtime_exe(cfg).parent
    kw.setdefault("model_name", spec.name)
    kw.setdefault("cwd", exe_dir if exe_dir.is_dir() else None)
    return LlamaServer(runtime_command(cfg), model_file(cfg, spec), log_path=server_log_path(cfg), **kw)
