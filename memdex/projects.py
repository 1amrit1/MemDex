"""Projects = folders under data_dir/sources, created and filled through the web UI.

The UI never edits anything outside data_dir/sources. Sub-folders are plain folders; nesting is allowed.
md, txt, pdf, xlsx and docx are accepted.
"""

from __future__ import annotations

import re
import sys
import traceback
from pathlib import Path

from memdex.config import PROJECT_TYPES, Config
from memdex.extract import ExtractError, ExtractorMissing, extract_pdf, internal_message, kind_of

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,62}$")
FILENAME = re.compile(r"^[^\\/:*?\"<>|\x00-\x1f]{1,150}$")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
OLD_EXCEL = {"xls": ".xls", "xlsm": "macro-enabled .xlsm", "xlsb": "binary .xlsb"}
OLD_WORD = {"doc": "Word 97-2003 .doc", "docm": "macro-enabled .docm"}


class ProjectError(ValueError):
    """A refused request. `status` is the HTTP status the UI reports (4xx: the user can fix it)."""

    def __init__(self, message: str, status: int = 400, code: str = "") -> None:
        super().__init__(message)
        self.message, self.status, self.code = message, status, code


def validate_name(name: str, what: str = "project") -> str:
    name = (name or "").strip()
    if not NAME.match(name) or name.endswith(".") or ".." in name:
        raise ProjectError(f"{what} name must be 1-63 characters: letters, digits, space, _ . - (no leading dot)")
    return name


def validate_folder(folder: str) -> str:
    """'' = project root; 'a/b' = nested. Each part is validated like a project name."""
    folder = (folder or "").strip().replace("\\", "/").strip("/")
    if not folder:
        return ""
    return "/".join(validate_name(part, "folder") for part in folder.split("/"))


def validate_filename(filename: str) -> str:
    name = Path((filename or "").replace("\\", "/")).name.strip()
    if not FILENAME.match(name) or name.startswith(".") or name.endswith("."):
        raise ProjectError(f"invalid file name: {filename!r}")
    ext = Path(name).suffix.lower().lstrip(".")
    if ext not in PROJECT_TYPES:
        if ext in OLD_EXCEL:  # a specific text: the user has the fix one menu away in Excel
            raise ProjectError(
                f"{name}: MemDex reads Excel workbooks saved as .xlsx, not {OLD_EXCEL[ext]}. "
                "Open it in Excel, use Save As > Excel Workbook (.xlsx), and add that.",
                415, "unsupported_type",
            )
        if ext in OLD_WORD:
            raise ProjectError(
                f"{name}: MemDex reads Word documents saved as .docx, not {OLD_WORD[ext]}. "
                "Open it in Word, use Save As > Word Document (.docx), and add that.",
                415, "unsupported_type",
            )
        exts = ["." + t for t in PROJECT_TYPES]
        accepted = ", ".join(exts[:-1]) + f" and {exts[-1]}"
        raise ProjectError(
            f"{name}: MemDex reads {accepted} files. Save it as PDF, Word (.docx) or plain text and add that.",
            415, "unsupported_type",
        )
    return name


def project_dir(cfg: Config, name: str) -> Path:
    return cfg.sources_dir / validate_name(name)


def list_projects(cfg: Config) -> list[dict]:
    root = cfg.sources_dir
    if not root.is_dir():
        return []
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        folders = sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_dir())
        files = sum(1 for p in d.rglob("*") if p.is_file() and p.suffix.lower().lstrip(".") in PROJECT_TYPES)
        out.append({"name": d.name, "path": str(d), "folders": folders, "files": files})
    return out


def create_project(cfg: Config, name: str) -> tuple[Path, bool]:
    path = project_dir(cfg, name)
    created = not path.exists()
    path.mkdir(parents=True, exist_ok=True)
    return path, created


def create_folder(cfg: Config, project: str, folder: str) -> tuple[Path, bool]:
    base = project_dir(cfg, project)
    if not base.is_dir():
        raise ProjectError(f"project not found: {project}")
    rel = validate_folder(folder)
    if not rel:
        raise ProjectError("folder name is empty")
    path = base / rel
    created = not path.exists()
    path.mkdir(parents=True, exist_ok=True)
    return path, created


def save_upload(cfg: Config, project: str, folder: str, filename: str, data: bytes) -> dict:
    base = project_dir(cfg, project)
    if not base.is_dir():
        raise ProjectError(f"project not found: {project}")
    rel_folder = validate_folder(folder)
    name = validate_filename(filename)
    kind = kind_of(name)
    if kind == "text" and len(data) > MAX_UPLOAD_BYTES:  # a PDF, a workbook and a Word document have limits of their own
        raise ProjectError(f"{name} is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB", 413, "too_large")
    if not data.strip():
        raise ProjectError(f"{name} is empty")
    warnings: list[dict] = []
    if kind != "text":
        # Checked BEFORE anything is written: a PDF or workbook that would only be skipped at ingest must not land in the project.
        try:
            if kind == "pdf":
                warnings = list(extract_pdf(data, name).warnings)
            elif kind == "docx":
                from memdex.extract_docx import extract_docx  # lazy, like the workbook reader below

                warnings = list(extract_docx(data, name).warnings)
            else:
                from memdex.extract_xlsx import extract_xlsx  # lazy: keeps openpyxl out of every import of this module

                warnings = list(extract_xlsx(data, name).warnings)
        except ExtractError as exc:
            raise ProjectError(exc.message, exc.status, exc.code) from None
        except ExtractorMissing:
            raise  # server side (503) for the whole request; the server checks this before writing anything
        except Exception as exc:  # noqa: BLE001 - an unexpected reader fault is this file's 500, not the whole request's
            traceback.print_exc(file=sys.stderr)
            raise ProjectError(internal_message(name, exc), 500, f"{kind}_internal") from None
    target = (base / rel_folder / name) if rel_folder else (base / name)
    target.parent.mkdir(parents=True, exist_ok=True)
    replaced = target.exists()
    target.write_bytes(data)
    return {
        "project": base.name,
        "folder": rel_folder,
        "name": name,
        "rel_path": target.relative_to(base).as_posix(),
        "path": str(target),
        "bytes": len(data),
        "replaced": replaced,
        "warnings": warnings,
    }
