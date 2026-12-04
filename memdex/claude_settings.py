"""Merge the MemDex `UserPromptSubmit` hook into a Claude Code settings file (runbook 10.8, R3, P1-06).

Pure standard library and no HTTP, so the whole thing is testable on tmp paths. The file this writes is
executable configuration: it wires a command into every Claude Code session that opens the folder. So every
rule below errs toward doing nothing:

- a file that cannot be parsed exactly is refused and left untouched (rewriting it could drop something);
- the merged result is checked against the original plus the hook before anything is written;
- the old file is copied byte for byte to MemDex's own git-ignored `data/settings_backups/` first
  (ASOH's decision, G-007: a backup beside settings.local.json is not git-ignored and could be published);
- the write is a temp file in the same folder and one `os.replace`, then read back and verified.

Every failure is a `SettingsError` carrying the HTTP status and a message a person can act on (runbook 10.9).
"""

from __future__ import annotations

import copy
import hashlib
import math
import json
import os
import re
import sys
import tempfile
import threading
import time
from datetime import datetime
from decimal import Decimal
from pathlib import Path

ALLOWED_FILES = ("settings.local.json", "settings.json")
DEFAULT_FILE = "settings.local.json"
HOOK_EVENT = "UserPromptSubmit"
HOOK_TIMEOUT = 15
MAX_BYTES = 1_000_000
BACKUP_DIRNAME = "settings_backups"
LOG_NAME = "log.jsonl"

# One merge at a time. Not AppState.lock: an ingest holds that for minutes and a settings press must not wait.
_LOCK = threading.Lock()


class SettingsError(Exception):
    """A refusal or failure with its HTTP status and machine code; `extra` is merged into the error body."""

    def __init__(self, message: str, status: int, code: str, **extra) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.extra = extra


class _Refuse(Exception):
    """Raised inside the JSON hooks; turned into a SettingsError naming the file."""


class _Changed(Exception):
    """The settings file changed under a merge that was about to replace it."""


# ---- the command --------------------------------------------------------------------------------------------
def quote(p: str) -> str:
    return f'"{p}"' if " " in p else p


def hook_command(exe: str, config: str | None) -> str:
    cmd = f"{quote(exe)} rules --hook"
    if config:
        cmd += f" --config {quote(config)}"
    return cmd


def hook_entry(exe: str, config: str | None) -> dict:
    return {"type": "command", "command": hook_command(exe, config), "timeout": HOOK_TIMEOUT}


def hook_group(entry: dict) -> dict:
    # No `matcher` key: UserPromptSubmit has no tool to match, and ASOH's wired hooks have none (runbook 10.8).
    return {"hooks": [entry]}


def normalize_command(cmd: str) -> str:
    """Quotes dropped, backslashes to slashes, whitespace collapsed, case folded on Windows: so a hook ASOH wired
    by hand (no timeout, different spelling) still counts as the same command."""
    out = cmd.replace('"', "").replace("'", "").replace("\\", "/")
    out = " ".join(out.split())
    return out.casefold() if sys.platform == "win32" else out


_MEMDEX_HOOK = re.compile(r"(?:^|[/\s])memdex(?:\.exe)?\s+rules\b.*\s--hook(?:\s|$)", re.IGNORECASE)


def is_memdex_hook(cmd: str) -> bool:
    return _MEMDEX_HOOK.search(normalize_command(cmd)) is not None


# ---- validation ---------------------------------------------------------------------------------------------
def validate_file(file: object, confirm_shared: object) -> str:
    if not isinstance(file, str) or file not in ALLOWED_FILES:
        raise SettingsError(f"file must be settings.local.json or settings.json, got {file}.", 400, "bad_file")
    if file == "settings.json" and confirm_shared is not True:
        raise SettingsError(
            "settings.json is the shared settings file (usually committed to git). "
            "Tick 'I want the shared settings.json', or use settings.local.json.",
            400,
            "shared_not_confirmed",
        )
    return file


def _norm_path(p: Path) -> str:
    return os.path.normcase(str(p))


def _same_or_under(p: Path, root: Path) -> bool:
    a, b = _norm_path(p), _norm_path(root.resolve())
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)


def validate_folder(raw: object, cfg) -> Path:
    def bad(msg: str) -> SettingsError:
        return SettingsError(msg, 400, "bad_folder")

    if not isinstance(raw, str) or not raw.strip():
        raise bad("Choose the folder whose Claude Code settings should get the MemDex hook.")
    if not Path(raw).is_absolute():
        raise bad(f"{raw} is not a full path. Give the whole path, such as C:\\Projects\\MyApp.")
    p = Path(raw).resolve()
    if not p.exists():
        raise bad(f"{p} does not exist.")
    if not p.is_dir():
        raise bad(f"{p} is a file, not a folder.")
    if p.name.casefold() == ".claude":
        raise bad(f"{p} is a .claude folder. Choose the project folder that contains it.")
    if p.parent == p:
        raise bad(f"{p} is a drive root. Choose a project folder.")
    if _norm_path(p) == _norm_path(Path.home().resolve()):
        raise bad(f"{p} is your home folder; a hook there would run in every project. MemDex writes project settings only.")
    if any(_same_or_under(p, d) for d in (cfg.data_dir, cfg.index_dir, cfg.model_dir)):
        raise bad(f"{p} is one of MemDex's own folders; choose the project you open in Claude Code.")
    return p


def settings_targets(cfg) -> list[dict]:
    """The folders the UI offers: the memdex.yaml folder first, then every folder listed under `sources:`.
    Folders created through the UI (kind 'project') hold uploads, not code, so they are not offered."""
    cands: list[tuple[Path, str]] = []
    if cfg.path:
        cands.append((cfg.base, "MemDex folder (memdex.yaml)"))
    cands += [(s.path, f"Source folder: {s.name}") for s in cfg.sources if s.kind == "config"]
    out, seen = [], set()
    for path, label in cands:
        key = _norm_path(path)
        if key in seen:
            continue
        seen.add(key)
        try:
            validate_folder(str(path), cfg)
        except SettingsError:
            continue
        out.append({"path": str(path), "label": label})
    return out


# ---- reading ------------------------------------------------------------------------------------------------
def _unparseable(path: Path, what: str, code: str = "unparseable") -> SettingsError:
    return SettingsError(
        f"{path} {what}. MemDex changed nothing. Fix the file by hand (or move it aside) and press again.", 422, code
    )


def _no_duplicates(pairs):
    seen = set()
    for k, _ in pairs:
        if k in seen:
            raise _Refuse(f"repeats the key {k}; rewriting it would drop one")
        seen.add(k)
    return dict(pairs)


def _no_constants(name):
    raise _Refuse("holds NaN or Infinity, which is not JSON")


def _strict_float(text: str) -> float:
    # A number Python cannot hold exactly would be rewritten as something else (1e400 as Infinity, which is not
    # JSON; 1.00000000000000000001 as 1.0), so such a file is refused rather than altered (F1, review r1).
    value = float(text)
    if not math.isfinite(value) or Decimal(text) != Decimal(repr(value)):
        raise _Refuse(f"holds the number {text}, which cannot be rewritten exactly")
    return value


def _loads_strict(text: str):
    return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constants, parse_float=_strict_float)


def parse_settings(raw: bytes, path: Path) -> dict:
    if raw.startswith(b"\xef\xbb\xbf"):
        raise _unparseable(path, "starts with a byte-order mark")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _unparseable(path, "is not UTF-8 text") from None
    if not raw.strip():
        raise _unparseable(path, "is empty")
    try:
        data = _loads_strict(text)
    except _Refuse as e:
        raise _unparseable(path, str(e)) from None
    except json.JSONDecodeError as e:
        raise _unparseable(path, f"is not valid JSON (line {e.lineno}, column {e.colno}: {e.msg})") from None
    except (ValueError, RecursionError):
        raise _unparseable(path, "holds a number or nesting too large to rewrite exactly") from None
    if not isinstance(data, dict):
        raise _unparseable(path, "must hold a JSON object", "bad_shape")
    hooks = data.get("hooks")
    if "hooks" in data and not isinstance(hooks, dict):
        raise _unparseable(path, "has a 'hooks' value that is not an object", "bad_shape")
    if isinstance(hooks, dict) and HOOK_EVENT in hooks and not isinstance(hooks[HOOK_EVENT], list):
        raise _unparseable(path, f"has a 'hooks.{HOOK_EVENT}' value that is not a list", "bad_shape")
    return data


def read_settings(path: Path) -> tuple[bytes | None, dict]:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise SettingsError(f"{path} is a link or not a regular file; MemDex will not replace it.", 400, "bad_target")
    if not path.exists():
        return None, {}
    try:
        if path.stat().st_size > MAX_BYTES:
            raise _unparseable(path, "is over 1 MB")
        raw = path.read_bytes()
    except OSError as e:
        raise SettingsError(
            f"MemDex could not read {path} ({e.strerror or e}). MemDex changed nothing. "
            "Check that no other program has it locked and that your account may read it, then press again.",
            500, "read_failed") from None
    return raw, parse_settings(raw, path)


def find_state(data: dict, command: str) -> tuple[str, str | None]:
    """'present' (same command), 'conflict' (a different MemDex hook) or 'absent'. Only well-formed parts are
    looked at: a group or hook of another shape is someone else's and is left alone."""
    want = normalize_command(command)
    first_other = None
    groups = (data.get("hooks") or {}).get(HOOK_EVENT) or []
    for g in groups:
        if not isinstance(g, dict) or not isinstance(g.get("hooks"), list):
            continue
        for h in g["hooks"]:
            if not isinstance(h, dict) or h.get("type") != "command" or not isinstance(h.get("command"), str):
                continue
            if normalize_command(h["command"]) == want:
                return "present", h["command"]
            if first_other is None and is_memdex_hook(h["command"]):
                first_other = h["command"]
    return ("conflict", first_other) if first_other is not None else ("absent", None)


def _claude_dir(folder: Path) -> Path:
    d = folder / ".claude"
    if d.exists() and not d.is_dir():
        raise SettingsError(f"{d} is a file, not a folder.", 400, "bad_target")
    return d


def _other_name(file: str) -> str:
    return next(n for n in ALLOWED_FILES if n != file)


def inspect(folder: Path, file: str, command: str) -> dict:
    """Read-only: what a press of the button would find. Creates and writes nothing."""
    claude_dir = _claude_dir(folder)
    path, other = claude_dir / file, claude_dir / _other_name(file)
    raw, data = read_settings(path)
    state, existing = find_state(data, command)
    warnings: list[str] = []
    other_state = "missing"
    if other.exists():
        try:
            other_state = find_state(read_settings(other)[1], command)[0]
        except SettingsError as e:
            other_state = "unparseable"
            warnings.append(f"{other} could not be read ({e}); it was not checked.")
    return {"path": str(path), "exists": raw is not None, "state": state, "existing_command": existing,
            "other_file": str(other), "other_state": other_state, "warnings": warnings}


# ---- writing ------------------------------------------------------------------------------------------------
def render(data: dict, newline: str) -> str:
    # allow_nan=False: a value that is not JSON must stop the write, never reach the file.
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False).replace("\n", newline) + newline


def _write_temp(directory: Path, data: bytes, prefix: str) -> Path:
    # Module level so a test can wrap it to simulate a second writer arriving mid-merge.
    with tempfile.NamedTemporaryFile(dir=directory, prefix=prefix, suffix=".memdex-tmp", delete=False) as fh:
        name = Path(fh.name)
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    return name


def _replace(src: Path, dst: Path, unchanged=None) -> None:
    """os.replace, retried a few times on PermissionError: on Windows an editor, a virus scanner or Claude Code
    itself can hold the file open for a moment. `unchanged`, when given, is asked before every attempt, so the
    wait cannot stretch the window in which another program's write would be overwritten (F5)."""
    for attempt in range(5):
        if unchanged is not None and not unchanged():
            raise _Changed()
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.2)


def _unlink(p: Path | None) -> None:
    try:
        if p is not None:
            p.unlink()
    except OSError:
        pass


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _result(path: Path, folder: Path, file: str, entry: dict, action: str, message: str, warnings: list[str], **more) -> dict:
    out = {"path": str(path), "folder": str(folder), "file": file, "action": action, "changed": False,
           "created_dir": False, "backup": None, "log": None, "command": entry["command"], "entry": entry,
           "warnings": warnings, "rollback": None, "message": message}
    out.update(more)
    return out


def merge(folder: Path, file: str, entry: dict, backup_dir: Path, now: datetime | None = None) -> dict:
    with _LOCK:
        return _merge_locked(folder, file, entry, backup_dir, now)


def _merge_locked(folder: Path, file: str, entry: dict, backup_dir: Path, now: datetime | None) -> dict:
    claude_dir = _claude_dir(folder)
    path = claude_dir / file
    warnings: list[str] = []
    command = entry["command"]

    # The other settings file of the same .claude: Claude Code reads both, so a hook already there is enough,
    # and a different MemDex hook there would fire alongside ours.
    other = claude_dir / _other_name(file)
    if other.exists():
        try:
            o_state, o_cmd = find_state(read_settings(other)[1], command)
        except SettingsError as e:
            o_state, o_cmd = "absent", None
            warnings.append(f"{other} could not be read ({e}); it was not checked.")
        if o_state == "present":
            return _result(path, folder, file, entry, "present_in_other_file",
                           f"The MemDex hook is already in {other}; nothing was changed.", warnings)
        if o_state == "conflict":
            raise SettingsError(
                f"{other} already has a MemDex hook with a different command: {o_cmd}. MemDex does not replace it. "
                "Edit or remove it by hand, then press again.", 409, "conflict", existing_command=o_cmd, path=str(other))

    raw, data = read_settings(path)
    existed = raw is not None
    newline = "\r\n" if existed and b"\r\n" in raw else "\n"

    state, cmd = find_state(data, command)
    if state == "present":
        return _result(path, folder, file, entry, "already_present",
                       f"The MemDex hook is already in {path}; nothing was changed.", warnings)
    if state == "conflict":
        raise SettingsError(
            f"{path} already has a MemDex hook with a different command: {cmd}. MemDex does not replace it. "
            "Edit or remove it by hand, then press again.", 409, "conflict", existing_command=cmd, path=str(path))

    expected = copy.deepcopy(data)
    expected.setdefault("hooks", {}).setdefault(HOOK_EVENT, []).append(hook_group(entry))
    try:
        text = render(expected, newline)
    except ValueError:
        raise _unparseable(path, "holds a value that is not valid JSON") from None
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError:
        raise _unparseable(path, "holds text that cannot be saved as UTF-8") from None

    # Self-check: undo the merge on a re-parsed copy of the output and require the original back. A bug in the
    # merge or in the serialiser then costs one refused press, not a damaged settings file.
    internal = SettingsError(
        "MemDex built a merged file that did not match the original plus the hook, so it wrote nothing. Report this.",
        500, "internal")
    try:
        check = _loads_strict(text)
    except (_Refuse, ValueError):
        raise internal from None
    if check != expected:
        raise internal
    groups = check["hooks"][HOOK_EVENT]
    if not groups or groups.pop() != hook_group(entry):
        raise internal
    if not groups and HOOK_EVENT not in (data.get("hooks") or {}):
        del check["hooks"][HOOK_EVENT]
    if not check["hooks"] and "hooks" not in data:
        del check["hooks"]
    if check != data:
        raise internal

    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S-%f")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", folder.name)[:40] + "-" + hashlib.sha1(str(folder).casefold().encode()).hexdigest()[:8]

    # CAPTURE: the old file, byte for byte, before anything is changed.
    bpath: Path | None = None
    if existed:
        bpath = backup_dir / f"{stamp}_{slug}_{file}"
        try:
            backup_dir.mkdir(parents=True, exist_ok=True)
            with open(bpath, "xb") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
            if bpath.read_bytes() != raw:
                raise OSError("the copy does not match the original")
        except OSError as e:
            raise SettingsError(
                f"MemDex could not copy {path} to {bpath} before changing it ({e.strerror or e}), so it changed nothing. "
                f"Check that {backup_dir} is writable.", 500, "backup_failed") from None

    created_dir = not claude_dir.exists()
    log_path = backup_dir / LOG_NAME
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "when": (now or datetime.now()).isoformat(timespec="seconds"), "target": str(path), "existed": existed,
                "backup": str(bpath) if bpath else None, "sha256_before": _sha(raw) if existed else None,
                "sha256_after": _sha(encoded), "created_dir": created_dir, "command": command,
                # Written before the write: a failed press leaves this line, so it must not read as a done one.
                "stage": "before_write",
            }) + "\n")
    except OSError as e:
        raise SettingsError(
            f"MemDex could not write its capture log {log_path} ({e.strerror or e}), so it changed nothing. "
            f"Check that {backup_dir} is writable.", 500, "backup_failed") from None

    def undo_dir() -> None:
        if created_dir:
            try:
                claude_dir.rmdir()
            except OSError:
                pass

    tmp: Path | None = None
    try:
        claude_dir.mkdir(exist_ok=True)
        tmp = _write_temp(claude_dir, encoded, prefix=f".{file}.")
    except OSError as e:
        _unlink(tmp)
        undo_dir()
        raise SettingsError(f"MemDex could not write a temporary file in {claude_dir} ({e.strerror or e}). {path} is unchanged.",
                            500, "write_failed") from None

    def unchanged() -> bool:
        try:
            return (path.read_bytes() if path.exists() else None) == raw
        except OSError:
            return False

    if existed:
        rollback = f'copy /y "{bpath}" "{path}"'
    else:
        rollback = f'del "{path}"' + (f' && rmdir "{claude_dir}"' if created_dir else "")

    try:
        _replace(tmp, path, unchanged)
    except _Changed:
        _unlink(tmp)
        undo_dir()
        raise SettingsError(f"{path} changed while MemDex was merging, so nothing was written. Press again.", 409, "changed_meanwhile") from None
    except OSError as e:
        _unlink(tmp)
        undo_dir()
        if isinstance(e, PermissionError) and path.exists() and not os.access(path, os.W_OK):
            raise SettingsError(
                f"{path} is marked Read-only, so MemDex could not replace it and changed nothing. "
                "Right-click the file, open Properties, clear Read-only, then press again.", 409, "read_only") from None
        raise SettingsError(
            f"MemDex could not replace {path} ({e.strerror or e}). The file is unchanged"
            + (f"; its backup is {bpath}" if bpath else "")
            + ". Close programs that may hold it open and press again.", 500, "write_failed") from None

    try:
        ok = _loads_strict(path.read_text("utf-8")) == expected
    except (OSError, ValueError, _Refuse):
        ok = False
    if not ok:
        restored, rtmp = False, None
        try:
            if existed:
                rtmp = _write_temp(claude_dir, raw, prefix=f".{file}.")
                _replace(rtmp, path)
            else:
                path.unlink()
            restored = True
        except OSError:
            pass
        _unlink(rtmp)
        if restored:
            undo_dir()
            raise SettingsError(
                f"MemDex wrote {path} but the re-read did not match, so it put the old content back"
                + (f" (the backup is {bpath})" if bpath else "") + ". Report this.", 500, "verify_failed", restored=True)
        raise SettingsError(
            f"MemDex wrote {path} but the re-read did not match, and it could not put the old content back, so the file "
            f"may hold the merged content. Undo it by hand: {rollback} . Report this.", 500, "verify_failed", restored=False)

    return _result(path, folder, file, entry, "added" if existed else "created", f"Added the MemDex hook to {path}.", warnings,
                   changed=True, created_dir=created_dir, backup=str(bpath) if bpath else None, log=str(log_path), rollback=rollback)
