"""Load settings and sources.

Three inputs, merged into one `Config`:
- `memdex.yaml`  - configured source folders + collection routing (power users; optional); a separate `code:` list
  holds source-code folders (Phase 2, G-028), kept apart from `sources` so every docs consumer stays untouched
- `.env` / env   - scalar settings (index/model/data folders, chunk size)
- `data_dir/sources/<project>/` - projects created through the web UI (uploads); discovered automatically
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_CONFIG = "memdex.yaml"
FALLBACK_COLLECTION = "references"
ARCHIVE_COLLECTION = "archive"  # hidden from search unless named or opted into (runbook 3.3)
PROJECT_COLLECTION = "docs"  # collection for files uploaded through the UI
# File types the ingester can read: md and txt as text, pdf, xlsx and docx through memdex/extract.py,
# memdex/extract_xlsx.py and memdex/extract_docx.py (Milestone 7). Anything outside this tuple is refused when
# memdex.yaml loads, because ingest would otherwise read a .doc's bytes as UTF-8 text and index garbage.
SUPPORTED_TYPES = ("md", "txt", "pdf", "xlsx", "docx")
PROJECT_TYPES = SUPPORTED_TYPES  # what the UI accepts - the same set until a type is UI-only
# all-MiniLM-L6-v2 reads 256 tokens; on ASOH's Markdown corpus 700 chars truncated 0.4% of chunks vs 14% at 1000
DEFAULT_MAX_CHARS = 700
# Phase 2 (G-028): source code is a second source type with its own store. Code never joins `Config.sources`: every
# docs consumer (ingest, the session hook, Health) reads that tuple, so a code folder there would leak into docs search.
CODE_TYPES = ("py", "cs", "js", "ts", "ps1", "sql", "sh", "m")
DEFAULT_CODE_TYPES = ("py",)
# suffix -> the label codechunk.chunk_code takes; only "python" gets the ast path, the rest are line windows
CODE_LANGUAGES = {
    "py": "python", "cs": "csharp", "js": "javascript", "ts": "typescript",
    "ps1": "powershell", "sql": "sql", "sh": "shell", "m": "octave",
}
CODE_LABEL = "code"  # metadata `collection` of every code chunk, and the `-C code` value
# Written as `**/name/**` because glob_match anchors at the root: a bare `bin/**` would miss a nested C# Project/bin.
CODE_EXCLUDES = (
    "**/venv/**", "**/.venv/**", "**/env/**", "**/__pycache__/**", "**/.git/**", "**/node_modules/**",
    "**/build/**", "**/dist/**", "**/bin/**", "**/obj/**", "**/.index*/**", "**/site-packages/**",
)
MAX_CODE_BYTES = 1024 * 1024  # ingest skips a larger code file with a 413 warning


class ConfigError(ValueError):
    pass


@lru_cache(maxsize=None)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    """Translate a path glob to a regex. `**/` = any number of folders, `**` = anything, `*` = within one folder."""
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z", re.IGNORECASE)


def glob_match(rel_path: str, pattern: str) -> bool:
    """Case-insensitive match of a forward-slash relative path against a glob."""
    return _glob_regex(pattern.replace("\\", "/")).match(rel_path) is not None


@dataclass(frozen=True)
class CollectionRule:
    match: str
    collection: str


@dataclass(frozen=True)
class Source:
    path: Path
    name: str  # "project" name shown in the UI and stored on every chunk
    types: tuple[str, ...]
    include: tuple[str, ...]
    exclude: tuple[str, ...]
    collections: tuple[CollectionRule, ...]
    default_collection: str = FALLBACK_COLLECTION
    kind: str = "config"  # "config" = from memdex.yaml · "project" = created in the UI under data_dir/sources

    def wants(self, rel_path: str) -> bool:
        if Path(rel_path).suffix.lower().lstrip(".") not in self.types:
            return False
        if not any(glob_match(rel_path, p) for p in self.include):
            return False
        return not any(glob_match(rel_path, p) for p in self.exclude)

    def collection_for(self, rel_path: str) -> str:
        for rule in self.collections:
            if glob_match(rel_path, rule.match):
                return rule.collection
        return self.default_collection


@dataclass(frozen=True)
class Config:
    path: Path | None  # the YAML file, or None when running on defaults + UI projects only
    base: Path  # folder relative paths resolve against
    index_dir: Path
    model_dir: Path
    data_dir: Path
    max_chars: int
    sources: tuple[Source, ...]
    code_index_dir: Path  # where the code store lives; load_config computes it but never creates it
    code_sources: tuple[Source, ...] = ()  # kind="code"; never mixed into `sources`

    @property
    def has_code(self) -> bool:
        return bool(self.code_sources)

    @property
    def sources_dir(self) -> Path:
        return self.data_dir / "sources"

    @property
    def log_path(self) -> Path:
        return self.data_dir / "logs" / "queries.jsonl"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"

    @property
    def last_ingest_path(self) -> Path:
        return self.index_dir / "last_ingest.json"

    def project_sources(self) -> tuple[Source, ...]:
        return tuple(s for s in self.sources if s.kind == "project")


def project_sources(sources_dir: Path) -> tuple[Source, ...]:
    """Every folder directly under data_dir/sources is a project (md + txt, everything included)."""
    if not sources_dir.is_dir():
        return ()
    return tuple(
        Source(
            path=d.resolve(),
            name=d.name,
            types=PROJECT_TYPES,
            include=("**",),
            exclude=(),
            collections=(),
            default_collection=PROJECT_COLLECTION,
            kind="project",
        )
        for d in sorted(sources_dir.iterdir())
        if d.is_dir() and not d.name.startswith(".")
    )


def _resolve(base: Path, value: str) -> Path:
    p = Path(os.path.expandvars(os.path.expanduser(value)))
    return p if p.is_absolute() else (base / p).resolve()


def _str_list(raw: object, field: str, default: list[str]) -> tuple[str, ...]:
    if raw is None:
        return tuple(default)
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise ConfigError(f"'{field}' must be a list of strings")
    return tuple(raw)


def _source_types(raw: object, n: int) -> tuple[str, ...]:
    """A source's `types`, normalised ("MD", ".md" -> "md"), refusing any type ingest cannot read yet."""
    types = tuple(t.lower().lstrip(".") for t in _str_list(raw, "types", ["md"]))
    unsupported = [t for t in types if t not in SUPPORTED_TYPES]
    if unsupported:
        raise ConfigError(
            f"source #{n} lists type(s) {', '.join('.' + t for t in unsupported)} that MemDex cannot read "
            f"(supported: {', '.join('.' + t for t in SUPPORTED_TYPES)}). "
            "Save .xls, .xlsm and .xlsb workbooks as .xlsx, and .doc and .docm documents as .docx."
            + _code_pointer(unsupported)
        )
    return types


def _code_pointer(types: list[str]) -> str:
    """The one sentence a docs source gains when it lists a code type; empty otherwise, so old messages stay identical."""
    code = [t for t in types if t in CODE_TYPES]
    if not code:
        return ""
    return f" Code files ({', '.join('.' + t for t in code)}) go under `code:`, not `sources:`."


def _code_types(raw: object, n: int) -> tuple[str, ...]:
    """A code source's `types`, normalised; a document type here is a misplaced entry, so say where it belongs."""
    types = tuple(t.lower().lstrip(".") for t in _str_list(raw, "types", list(DEFAULT_CODE_TYPES)))
    bad = [t for t in types if t not in CODE_TYPES]
    if bad:
        msg = (
            f"code source #{n} lists type(s) {', '.join('.' + t for t in bad)} that MemDex does not index as code "
            f"(code types: {', '.join('.' + t for t in CODE_TYPES)})."
        )
        docs = [t for t in bad if t in SUPPORTED_TYPES]
        if docs:
            msg += f" Documents ({', '.join('.' + t for t in docs)}) go under `sources:`, not `code:`."
        raise ConfigError(msg)
    return types


def _code_sources(raw: object, base: Path) -> tuple[Source, ...]:
    """Parse `code:`. Shape errors fail at load, where the editor sees them; a missing folder does not (check_code_sources)."""
    raw = raw or []
    if not isinstance(raw, list):
        raise ConfigError("'code' must be a list")
    out: list[Source] = []
    for n, s in enumerate(raw, 1):
        # A blank or non-string path would otherwise reach Path() as a TypeError traceback (F2, review r1).
        if not isinstance(s, dict) or not isinstance(s.get("path"), str) or not s["path"].strip():
            raise ConfigError(f"code source #{n} has no 'path'")
        if "collections" in s:
            raise ConfigError(
                f"code source #{n} has 'collections', but code is not routed: every code chunk is in collection "
                f"'{CODE_LABEL}'. Remove the 'collections' key."
            )
        src_path = _resolve(base, s["path"])
        types = _code_types(s.get("types"), n)
        name = str(s.get("name") or src_path.name)
        if "/" in name or "\\" in name:
            raise ConfigError(
                f"code source #{n} name '{name}' contains a slash; the name prefixes cited paths "
                "(name/path/to/file.py), so it must be one word."
            )
        for m, other in enumerate(out, 1):
            if other.name.lower() == name.lower():
                raise ConfigError(
                    f"code source #{n} name '{name}' is already used by code source #{m}; each code source needs "
                    "its own name, because the name prefixes its cited paths."
                )
        out.append(
            Source(
                path=src_path,
                name=name,
                types=types,
                include=_str_list(s.get("include"), "include", ["**"]),
                exclude=_str_list(s.get("exclude"), "exclude", []) + CODE_EXCLUDES,
                collections=(),
                default_collection=CODE_LABEL,
                kind="code",
            )
        )
    return tuple(out)


def check_code_sources(cfg: Config) -> None:
    """Raise for the first code folder that is missing. Load does not, so a moved repo cannot break docs search or the hook."""
    for n, s in enumerate(cfg.code_sources, 1):
        if not s.path.is_dir():
            raise ConfigError(f"code source #{n} path is not a folder: {s.path}")


def _overlaps(a: Path, b: Path) -> bool:
    """Same folder, or one inside the other, compared the way Windows does (case-insensitive)."""
    pa, pb = Path(os.path.normcase(str(a))), Path(os.path.normcase(str(b)))
    return pa == pb or pa in pb.parents or pb in pa.parents


def load_config(path: str | Path | None = None) -> Config:
    """Precedence for scalar settings: process env > .env (loaded by the CLI) > memdex.yaml > defaults.

    A config file named explicitly (argument or MEMDEX_CONFIG) must exist. With nothing named and no
    ./memdex.yaml, MemDex runs on defaults with UI-created projects as its only sources.
    """
    explicit = path or os.environ.get("MEMDEX_CONFIG")
    cfg_path = Path(explicit or DEFAULT_CONFIG).resolve()
    if cfg_path.is_file():
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        cfg_file: Path | None = cfg_path
        base = cfg_path.parent
    elif explicit:
        raise ConfigError(f"config not found: {cfg_path} (copy memdex.example.yaml to memdex.yaml)")
    else:
        data, cfg_file, base = {}, None, Path.cwd().resolve()

    raw_sources = data.get("sources") or []
    if not isinstance(raw_sources, list):
        raise ConfigError("'sources' must be a list")

    sources = []
    for n, s in enumerate(raw_sources, 1):
        if not isinstance(s, dict) or "path" not in s:
            raise ConfigError(f"source #{n} has no 'path'")
        src_path = _resolve(base, s["path"])
        if not src_path.is_dir():
            raise ConfigError(f"source #{n} path is not a folder: {src_path}")
        rules = tuple(
            CollectionRule(match=r["match"], collection=r["collection"]) for r in (s.get("collections") or [])
        )
        sources.append(
            Source(
                path=src_path,
                name=str(s.get("name") or src_path.name),
                types=_source_types(s.get("types"), n),
                include=_str_list(s.get("include"), "include", ["**"]),
                exclude=_str_list(s.get("exclude"), "exclude", []),
                collections=rules,
            )
        )

    code_sources = _code_sources(data.get("code"), base)

    max_chars = _setting("MEMDEX_MAX_CHARS", data, "max_chars", DEFAULT_MAX_CHARS)
    try:
        max_chars = int(max_chars)
    except ValueError:
        raise ConfigError(f"max_chars must be a whole number, got {max_chars!r}") from None
    if max_chars < 200:
        raise ConfigError(f"max_chars must be at least 200, got {max_chars}")

    data_dir = _resolve(base, str(_setting("MEMDEX_DATA_DIR", data, "data_dir", "data")))
    index_dir = _resolve(base, str(_setting("MEMDEX_INDEX_DIR", data, "index_dir", ".index")))
    # Default: the index folder's sibling with _code added (.index -> .index_code), so a scratch MEMDEX_INDEX_DIR
    # moves the code store to scratch with it.
    code_value = _setting("MEMDEX_CODE_INDEX_DIR", data, "code_index_dir", None)
    if code_value in (None, ""):
        code_index_dir = index_dir.parent / f"{index_dir.name}_code"
    else:
        code_index_dir = _resolve(base, str(code_value))
    # F1 (review r1): the derived default can overlap only when index_dir is a drive or share root (its name is ""),
    # and a docs-only config must never gain an error HEAD did not raise. So the check runs when code is configured
    # or the user named code_index_dir; the real setup (.index -> .index_code) is unaffected.
    if (code_sources or code_value not in (None, "")) and _overlaps(code_index_dir, index_dir):
        msg = (
            f"code_index_dir ({code_index_dir}) must be a separate folder from index_dir ({index_dir}): "
            "the code store never shares the docs index's folder."
        )
        if code_value in (None, ""):
            # F6 (review r2): the user never set code_index_dir, so name the remedy (D9-style); the explicit case stays as C11 pins it.
            msg += (
                " code_index_dir was not set, and its default sits inside an index folder at a drive or share root; "
                "set code_index_dir to a folder outside the index folder."
            )
        raise ConfigError(msg)
    return Config(
        path=cfg_file,
        base=base,
        index_dir=index_dir,
        model_dir=_resolve(base, str(_setting("MEMDEX_MODEL_DIR", data, "model_dir", "models"))),
        data_dir=data_dir,
        max_chars=max_chars,
        sources=tuple(sources) + project_sources(data_dir / "sources"),
        code_index_dir=code_index_dir,
        code_sources=code_sources,
    )


def _setting(env_key: str, data: dict, yaml_key: str, default: object) -> object:
    """Scalar settings: environment / .env first, then memdex.yaml, then the built-in default."""
    value = os.environ.get(env_key)
    if value not in (None, ""):
        return value
    return data.get(yaml_key, default)
