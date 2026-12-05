"""`memdex mcp`: MemDex as MCP tools over stdio, for Claude Code and Claude Desktop (runbook M6, P1-10).

Why a hand-written server rather than the `mcp` SDK (ASOH, G-009: stdlib route accepted): the SDK adds about
ten packages, among them cryptography and pywin32 and an HTTP stack stdio never uses, and the web UI is
deliberately standard library for the same reason (runbook 10.1). The protocol surface this needs is five methods.

It speaks the initialize-era MCP revisions (2025-11-25 and earlier). The newer stateless revision probes with
`server/discover` and is specified to fall back to `initialize` on an ordinary error, so every unknown method,
that probe included, is answered -32601 and never -32022.

Read-only by construction: nothing here writes the index. A missing index is reported, never created, because
`store.open_client` would mkdir an empty one.

stdout carries the protocol and nothing else. A stray print from chromadb or onnxruntime, even one written by C
code straight to fd 1, would corrupt the stream, so `run_stdio` keeps a private copy of fd 1 for the protocol
and points fd 1 itself at stderr.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
import traceback
from typing import Callable, Iterable

import yaml

from memdex import __version__
from memdex import regions
from memdex.config import ConfigError, load_config
from memdex.offline import NetworkBlocked
from memdex.querylog import log_query
from memdex.search import Hit

SERVER_NAME = "memdex"
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
LATEST = PROTOCOL_VERSIONS[0]
STRUCTURED_FROM = "2025-06-18"  # outputSchema, structuredContent and title arrived in this revision

INSTRUCTIONS = (
    "MemDex searches the documents this user indexed on this machine, offline. Use search for a question, rules "
    "for the rules that apply to a task (quote them, do not paraphrase), list_files and outline to see what a "
    "file contains, and show to read one whole section. Always cite the file and heading path given with each "
    "result. Error messages may name a memdex CLI command; the tool of the same name does the same thing."
)

# Every tool only reads. destructiveHint is spelled out because its default is true.
ANNOTATIONS = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}

_STR, _INT, _NUM, _BOOL = {"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}

_HIT = {
    "type": "object",
    "properties": {
        "score": _NUM, "rel_path": _STR, "path": _STR, "heading_path": _STR, "start_line": _INT, "end_line": _INT,
        "page": _INT, "sheet": _INT, "row_start": _INT, "row_end": _INT, "collection": _STR, "project": _STR, "text": _STR, "doc_date": _STR, "superseded": _BOOL, "id": _STR,
    },
    "required": ["score", "rel_path", "path", "heading_path", "start_line", "end_line", "page", "collection",
                 "project", "text", "doc_date", "superseded", "id"],
}
_HITS_OUT = {
    "type": "object",
    "properties": {"query": _STR, "k": _INT, "ms": _NUM, "hits": {"type": "array", "items": _HIT}},
    "required": ["query", "k", "ms", "hits"],
}
_SECTION = {
    "type": "object",
    "properties": {
        "heading_path": _STR, "start_line": _INT, "end_line": _INT, "chunks": _INT, "chars": _INT,
        "first_chunk": _INT, "page_start": _INT, "page_end": _INT,
    },
}
_NEXT = {
    "type": ["object", "null"],
    "properties": {"file": _STR, "start_line": _INT, "end_line": _INT, "max_chars": _INT},
}


def _tool(name: str, title: str, description: str, properties: dict, required: list[str], output: dict) -> dict:
    schema = {"type": "object", "properties": properties, "additionalProperties": False}
    if required:
        schema["required"] = required
    return {
        "name": name,
        "title": title,
        "description": description,
        "inputSchema": schema,
        "outputSchema": output,
        "annotations": dict(ANNOTATIONS),
    }


TOOLS: list[dict] = [
    _tool(
        "search", "Search MemDex",
        "Semantic search over the indexed documents; returns the k closest passages, each with file, heading path, "
        "line range or page, and score. Does what `memdex search` does.",
        {
            "query": {**_STR, "minLength": 1, "description": "The question, in plain words"},
            "k": {**_INT, "minimum": 1, "maximum": 20, "default": 5, "description": "How many passages"},
            "collection": {**_STR, "description": "rules, status, projects, references, archive, docs ...; omit for all"},
            "project": {**_STR, "description": "Limit to one project / source name"},
            "include_superseded": {**_BOOL, "default": False, "description": "Also return the archive and files marked SUPERSEDED"},
        },
        ["query"], _HITS_OUT,
    ),
    _tool(
        "rules", "Rules for a task",
        "The rules that apply to a task, as stored in the index. Does what `memdex rules` does: the rules "
        "collection only, weaker matches dropped.",
        {
            "query": {**_STR, "minLength": 1, "description": "The task in one line"},
            "k": {**_INT, "minimum": 1, "maximum": 20, "default": 5, "description": "How many rules at most"},
            # Do not raise this default. See the long comment on `--min-score` in cli.py: 0.35 dropped the correct
            # rule for a delete prompt (it scores 0.327), and useful and useless hits overlap between 0.31 and 0.33.
            "min_score": {**_NUM, "minimum": 0, "maximum": 1, "default": 0.25, "description": "Drop weaker matches (0..1)"},
        },
        ["query"], _HITS_OUT,
    ),
    _tool(
        "list_files", "List indexed files",
        "Every indexed file, optionally narrowed by a case-insensitive substring of its path. Does what "
        "`memdex outline --list` does.",
        {"filter": {**_STR, "description": "Case-insensitive substring of the path"}},
        [], {"type": "object", "properties": {"files": {"type": "array", "items": _STR}}, "required": ["files"]},
    ),
    _tool(
        "outline", "Outline of a file",
        "The sections of one indexed file with line ranges (or pages) and sizes. Does what `memdex outline` does.",
        {"file": {**_STR, "minLength": 1, "description": "File name or part of its path, e.g. CLAUDE.md"}},
        ["file"],
        {"type": "object", "properties": {"file": _STR, "sections": {"type": "array", "items": _SECTION}},
         "required": ["file", "sections"]},
    ),
    _tool(
        "show", "Read part of a file",
        "One named region of an indexed file, read from the file on disk: a whole section, a line range or one "
        "chunk. Give at most one of heading, start_line, chunk; with none, the file from its start. "
        "end_line defaults to start_line. Does what `memdex show` does.",
        {
            "file": {**_STR, "minLength": 1, "description": "File name or part of its path"},
            "heading": {**_STR, "minLength": 1, "description": "Substring of the section heading"},
            "start_line": {**_INT, "minimum": 1, "description": "First line of a line range"},
            "end_line": {**_INT, "minimum": 1, "description": "Last line of the range (needs start_line)"},
            "chunk": {**_INT, "minimum": 0, "description": "Chunk ordinal within the file"},
            # The ceiling keeps one answer under 40,000 characters of text. The header, the continuation line and the
            # stale note are added on top of max_chars, so the ceiling sits 1,000 below the bar (review r1 F4).
            "max_chars": {**_INT, "minimum": 500, "maximum": 39000, "default": 4000, "description": "Size budget; a cut answer says how to continue"},
        },
        ["file"],
        {"type": "object",
         "properties": {
             "rel_path": _STR, "path": _STR, "heading_path": _STR, "start_line": _INT, "end_line": _INT, "text": _STR,
             "chars": _INT, "truncated": _BOOL, "stale": _BOOL, "page_start": _INT, "page_end": _INT, "next": _NEXT},
         "required": ["rel_path", "path", "heading_path", "start_line", "end_line", "text", "chars", "truncated", "stale",
                      "page_start", "page_end", "next"]},
    ),
]
_BY_NAME = {t["name"]: t for t in TOOLS}


class ToolFailure(Exception):
    """A tool-level failure, shaped like runbook 10.9: HTTP-style status, a stable code and a readable message."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def _fail_text(f: ToolFailure) -> str:
    return f"MemDex error {f.status} ({f.code}): {f.message}"


def _bad(message: str) -> ToolFailure:
    return ToolFailure(400, "bad_argument", message)


def validate(schema: dict, args: dict) -> dict:
    """Check `args` against one tool's inputSchema and return them with defaults applied.

    Only the few JSON Schema keywords the tools use. Failures are 400s the model can correct from, never an
    exception that escapes: a wrong `k` must not look like a MemDex fault.
    """
    props = schema["properties"]
    unknown = sorted(set(args) - set(props))
    if unknown:
        raise _bad(f"unknown argument(s): {', '.join(unknown)} (allowed: {', '.join(props)})")
    for name in schema.get("required", []):
        if name not in args:
            raise _bad(f"{name} is required")
    out: dict = {}
    for name, spec in props.items():
        if name not in args:
            if "default" in spec:
                out[name] = spec["default"]
            continue
        val = args[name]
        kind = spec["type"]
        if kind == "string":
            ok = isinstance(val, str)
        elif kind == "integer":
            ok = isinstance(val, int) and not isinstance(val, bool)  # bool is an int in Python, not in JSON
        elif kind == "number":
            ok = isinstance(val, (int, float)) and not isinstance(val, bool)
        else:
            ok = isinstance(val, bool)
        if not ok:
            raise _bad(f"{name} must be {'an' if kind == 'integer' else 'a'} {kind}, got {val!r}")
        if kind == "string" and len(val.strip()) < spec.get("minLength", 0):
            raise _bad(f"{name} must not be empty, got {val!r}")
        if kind in ("integer", "number"):
            if "minimum" in spec and val < spec["minimum"]:
                raise _bad(f"{name} must be at least {spec['minimum']}, got {val!r}")
            if "maximum" in spec and val > spec["maximum"]:
                raise _bad(f"{name} must be at most {spec['maximum']}, got {val!r}")
        out[name] = val
    return out


# ---- formatting --------------------------------------------------------------------------------------------------
# Kept here, not in search.py, so the retrieval module stays untouched by M6. Every hit is cited in its own header
# (file and heading path, line range or page, score, collection): the model reading this must be able to say where
# a passage came from. Same shape of guarantee as as_context in search.py, after the 4.5a defects.

def _hit_block(n: int, h: Hit) -> str:
    # An xlsx hit is cited by sheet and rows, as the CLI and the UI do (P1-11 F5).
    place = (f"sheet {h.sheet}, rows {h.row_start}-{h.row_end}" if h.sheet
             else f"page {h.page}" if h.page else f"lines {h.start_line}-{h.end_line}")
    head = f"{place} · score {h.score:.3f} · {h.collection}"
    if h.project:
        head += f" · project {h.project}"
    if h.superseded:
        head += " · SUPERSEDED"
    # The body usually opens with the heading path (ingest stores f"{heading_path}\n\n{body}"), so repeating it in
    # the header would cite every hit twice. When it does not, the header must carry the citation instead. This is
    # the predicate as_rules_text uses, with the same regression test (as_rules_text 2026-10-20).
    if not h.text.lstrip().startswith(h.heading_path):
        head = f"{h.rel_path} § {h.heading_path} · {head}"
    return f"\n[{n}] {head}\n{h.text}"


def format_hits(title: str, hits: list[Hit], query: str, k: int, ms: float) -> str:
    if not hits:
        return f"MemDex {title}: no hits for: {query} (k={k}). Try other words, a larger k, or list_files."
    out = [f"MemDex {title} for: {query} - {len(hits)} hit(s) (k={k}, {ms:.0f} ms)"]
    if title.startswith("rules"):
        out.append("Quote these as stored; do not paraphrase.")
    out += [_hit_block(n, h) for n, h in enumerate(hits, 1)]
    out.append("\nDig deeper: outline(file=...) lists the sections of a file; show(file=..., heading=...) returns one section read from disk.")
    return "\n".join(out)


def format_outline(rel: str, sections: list[regions.Section]) -> str:
    text = regions.as_outline_text(rel, sections)
    head, sep, _ = text.partition("\n\nfetch one with:")
    if not sep:
        return text
    biggest = max(sections, key=lambda s: s.chars)
    return f'{head}\n\nfetch one with: show(file="{rel}", heading="{biggest.title}")'


def format_region(region: regions.Region, max_chars: int | None = None) -> tuple[str, dict | None]:
    """(text, next): `next` is the arguments of the call that continues a cut answer, or None."""
    text = regions.as_region_text(dataclasses.replace(region, truncated=False))
    nxt = None
    if region.truncated:
        # Resume AT the line the cut fell in, not after it: repeating a partly shown line is better than skipping
        # one. S counts the newlines in what was returned.
        resume = region.start_line + region.text.count("\n")
        if resume > region.start_line:
            nxt = {"file": region.rel_path, "start_line": resume, "end_line": region.end_line}
            size = ""
            if max_chars is not None:  # carried on, so following `next` keeps the caller's page size (F9)
                nxt["max_chars"] = max_chars
                size = f", max_chars={max_chars}"
            text += (f'\n\n[truncated at {region.chars:,} chars - continue with: '
                     f'show(file="{region.rel_path}", start_line={resume}, end_line={region.end_line}{size})]')
        else:  # one line longer than the budget: continuing by line number would return the same text
            text += (f"\n\n[truncated at {region.chars:,} chars inside a single line - "
                     "call show again with a larger max_chars]")
    if region.stale:
        # In the text itself: an MCP client may never show stderr, which is where the CLI puts this.
        text = (f"Note: {region.rel_path} has changed on disk since the last ingest; line numbers may be off - "
                f"run: memdex ingest\n{text}")
    return text, nxt


# ---- the tools' backend ------------------------------------------------------------------------------------------

class Backend:
    """What the five tools do. `embedder_factory(cfg)` exists so tests can hand in the fake embedder."""

    def __init__(self, config_path: str | None, embedder_factory: Callable | None = None) -> None:
        self.config_path = config_path
        self._embedder_factory = embedder_factory
        self._emb = None
        self._emb_dir = None

    def _cfg(self):
        # Reloaded on every call (a yaml read, as the web UI does) so an edited memdex.yaml is picked up.
        if not (self.config_path or os.environ.get("MEMDEX_CONFIG")):
            raise ToolFailure(500, "config_missing", "MemDex was started without --config. Add --config <full path to "
                              "memdex.yaml> to the MCP registration and restart the client.")
        try:
            return load_config(self.config_path)
        except ConfigError as exc:
            raise ToolFailure(500, "config_error", f"memdex.yaml could not be used: {exc}") from None
        except (OSError, ValueError, yaml.YAMLError) as exc:
            # YAMLError is not a ValueError: a file that does not parse is the user's to fix, not a MemDex fault (F3).
            raise ToolFailure(500, "config_error", f"memdex.yaml could not be used: {exc}") from None

    def _embedder(self, cfg):
        from memdex.embedder import ModelMissing

        try:
            if self._emb is None or self._emb_dir != cfg.model_dir:
                if self._embedder_factory is not None:
                    self._emb = self._embedder_factory(cfg)
                else:
                    from memdex.embedder import Embedder

                    self._emb = Embedder(cfg.model_dir)
                self._emb_dir = cfg.model_dir
            present = self._emb.is_present()
        except ModelMissing as exc:
            raise ToolFailure(503, "model_missing", str(exc)) from None
        if not present:
            raise ToolFailure(503, "model_missing",
                              f"embedding model not found in {self._emb.model_path} - run: memdex fetch-model")
        return self._emb

    def _session(self):
        return _Session(self)

    # -- tools: each returns (text, structuredContent) ------------------------------------------------------------
    def search(self, args: dict) -> tuple[str, dict]:
        with self._session() as (cfg, coll, s):
            self._check_filters(coll, args.get("collection"), args.get("project"))
            hits, ms = s.run_search(self._embedder(cfg), coll, args["query"], args["k"], args.get("collection"),
                                    args.get("project"), args["include_superseded"])
            q, k = args["query"].strip(), args["k"]
            log_query(cfg, "mcp", q, hits, ms, k, collection=args.get("collection"),
                      project=args.get("project"), superseded=args["include_superseded"])
            return format_hits("results", hits, q, k, ms), _hits_out(q, k, ms, hits)

    def rules(self, args: dict) -> tuple[str, dict]:
        with self._session() as (cfg, coll, s):
            q, k, floor = args["query"].strip(), args["k"], args["min_score"]
            hits, ms = s.run_search(self._embedder(cfg), coll, q, k, "rules", None, False)
            log_query(cfg, "mcp", q, hits, ms, k, collection="rules")  # logged unfiltered, as cli.py does
            hits = [h for h in hits if h.score >= floor]
            return format_hits(f"rules (score >= {floor})", hits, q, k, ms), _hits_out(q, k, ms, hits)

    def list_files(self, args: dict) -> tuple[str, dict]:
        with self._session() as (cfg, coll, _):
            needle = args.get("filter", "")
            t0 = time.perf_counter()
            names = regions.list_files(coll, needle)
            ms = (time.perf_counter() - t0) * 1000
            log_query(cfg, "mcp", f"list_files {needle}".strip(), [], ms, 0, n_hits=len(names), kind="outline")
            if names:
                text = "\n".join(names) + f"\n({len(names)} files)"
            else:
                text = "no indexed file matches" if needle else "index is empty"
            return text, {"files": names}

    def outline(self, args: dict) -> tuple[str, dict]:
        with self._session() as (cfg, coll, _):
            t0 = time.perf_counter()
            rel = regions.resolve_file(coll, args["file"])
            sections = regions.outline(coll, rel)
            ms = (time.perf_counter() - t0) * 1000
            log_query(cfg, "mcp", f"outline {rel}", [], ms, 0, n_hits=len(sections), kind="outline", file=rel)
            return format_outline(rel, sections), {"file": rel, "sections": [x.as_dict() for x in sections]}

    def show(self, args: dict) -> tuple[str, dict]:
        picked = [n for n in ("heading", "start_line", "chunk") if n in args]
        if len(picked) > 1:
            raise _bad(f"use one selector at a time, not {' and '.join(picked)}")
        if "end_line" in args and "start_line" not in args:
            raise _bad("end_line needs start_line")
        span = None
        if "start_line" in args:
            span = (args["start_line"], args.get("end_line", args["start_line"]))
            if span[1] < span[0]:
                raise _bad(f"end_line {span[1]} is before start_line {span[0]}")
        with self._session() as (cfg, coll, _):
            t0 = time.perf_counter()
            rel = regions.resolve_file(coll, args["file"])
            region = regions.show(coll, rel, heading=args.get("heading"), lines=span, chunk=args.get("chunk"),
                                  max_chars=args["max_chars"])
            ms = (time.perf_counter() - t0) * 1000
            log_query(cfg, "mcp", f"show {rel}", [], ms, 0, n_hits=1, kind="show", file=rel, heading=args.get("heading"),
                      lines=f"{span[0]}-{span[1]}" if span else None, chunk=args.get("chunk"))
            text, nxt = format_region(region, args["max_chars"])
            return text, {**region.as_dict(), "next": nxt}

    @staticmethod
    def _check_filters(coll, collection, project) -> None:
        """An unknown collection or project is a 400 that names the valid ones, never a silent zero-hit result."""
        for field, value in (("collection", collection), ("project", project)):
            if value and not coll.get(where={field: value}, limit=1, include=["metadatas"])["ids"]:
                from memdex import store

                valid = sorted(k for k in store.summarize(coll)[f"by_{field}"] if k)
                raise _bad(f"no {field} named {value!r} in the index; valid {field}s: {', '.join(valid) or '(none)'}")


class _Session:
    """One tool call's view of the index: open, hand out the collection, always release.

    The client is opened per call and released after it (D10). That costs about 72 ms against 30 ms for a held
    client (LIVE READ P1-10 plan I10), still far under the CLI's 1.1 s, and an ingest running in another process
    is seen on the next call, with no HNSW folder held open that its orphan prune would then have to skip.
    """

    def __init__(self, backend: Backend) -> None:
        self.backend = backend
        self._opened = False

    def __enter__(self):
        cfg = self.backend._cfg()
        # Look before opening: store.open_client would mkdir an empty index and every later call would then
        # "work" against nothing (the runbook 10.8 trap). A read-only server must not create the thing it reads.
        no_index = ToolFailure(409, "no_index", f"index is empty - run: memdex ingest --config {cfg.path}")
        if not (cfg.index_dir / "chroma.sqlite3").is_file():
            raise no_index
        from memdex import store

        self._opened = True
        try:
            coll = store.get_collection(store.open_client(cfg.index_dir))
            if coll is None:
                raise no_index
        except BaseException:
            store.release_clients()  # __exit__ does not run when __enter__ raises
            raise
        return cfg, coll, self

    def run_search(self, emb, coll, query, k, collection, project, superseded):
        from memdex.embedder import ModelMissing
        from memdex.search import search

        t0 = time.perf_counter()
        try:
            hits = search(emb, coll, query, k=k, collection=collection, project=project, include_superseded=superseded)
        except ModelMissing as exc:
            raise ToolFailure(503, "model_missing", str(exc)) from None
        return hits, (time.perf_counter() - t0) * 1000

    def __exit__(self, exc_type, exc, tb):
        if self._opened:
            from memdex import store

            store.release_clients()
        if isinstance(exc, regions.RegionError):
            raise ToolFailure(exc.status, exc.code, str(exc)) from None
        return False


def _hits_out(query: str, k: int, ms: float, hits: list[Hit]) -> dict:
    return {"query": query, "k": k, "ms": round(ms, 1), "hits": [h.as_dict() for h in hits]}


# ---- JSON-RPC ----------------------------------------------------------------------------------------------------

def _error(id_, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def _ok(id_, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class McpServer:
    def __init__(self, backend: Backend) -> None:
        self.backend = backend
        self.version = LATEST
        self._first_logged = False

    def _modern(self) -> bool:
        return self.version >= STRUCTURED_FROM

    def handle(self, msg) -> dict | None:
        """One decoded message in, the response out (None for a notification)."""
        if not isinstance(msg, dict):  # a JSON array is a batch, which MCP dropped in 2025-06-18
            return _error(None, -32600, "Invalid Request: expected one JSON object per line")
        id_ = msg.get("id")
        method = msg.get("method")
        if not isinstance(method, str):
            if "result" in msg or "error" in msg:  # a reply to something; MemDex never asks the client anything
                return None
            return _error(id_, -32600, "Invalid Request: method must be a string")
        if not self._first_logged:  # how ASOH reads which protocol era a client speaks, from its own stderr log
            self._first_logged = True
            _log(f"memdex mcp: first method: {method}")
        if "id" not in msg:
            return None  # notifications/initialized, notifications/cancelled, ...
        try:
            if method == "initialize":
                return _ok(id_, self._initialize(msg.get("params")))
            if method == "ping":
                return _ok(id_, {})
            if method == "tools/list":
                return _ok(id_, {"tools": [self._shape(t) for t in TOOLS]})
            if method == "tools/call":
                return self._call(id_, msg.get("params"))
            return _error(id_, -32601, f"Method not found: {method} (MemDex serves MCP revisions {LATEST} and earlier, through initialize)")
        except Exception as exc:  # noqa: BLE001 - a bug here must still answer, or the client waits forever
            traceback.print_exc()
            return _error(id_, -32603, f"Internal error: {type(exc).__name__}: {exc}")

    def _initialize(self, params) -> dict:
        wanted = params.get("protocolVersion") if isinstance(params, dict) else None
        self.version = wanted if wanted in PROTOCOL_VERSIONS else LATEST
        info = {"name": SERVER_NAME, "version": __version__}
        if self._modern():
            info["title"] = "MemDex"
        return {
            "protocolVersion": self.version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": info,
            "instructions": INSTRUCTIONS,
        }

    def _shape(self, tool: dict) -> dict:
        if self._modern():
            return tool
        return {k: v for k, v in tool.items() if k not in ("outputSchema", "title")}

    def _call(self, id_, params) -> dict:
        if not isinstance(params, dict) or not isinstance(params.get("name"), str):
            return _error(id_, -32602, "Invalid params: tools/call needs a string name")
        args = params.get("arguments", {})
        if not isinstance(args, dict):
            return _error(id_, -32602, "Invalid params: arguments must be an object")
        tool = _BY_NAME.get(params["name"])
        if tool is None:
            return _error(id_, -32602, f"Unknown tool: {params['name']}")
        reply = self._run_tool(id_, tool, args)
        # Released HERE, after the tool method's frame is gone: while it ran, its local `coll` kept the Chroma system
        # alive, so a release inside the call freed nothing and a full rebuild in another process left an orphan HNSW
        # folder (P1-10 review r1 F1). No traceback is in flight either: the except blocks below have ended.
        from memdex import store

        store.release_clients()
        return reply

    def _run_tool(self, id_, tool: dict, args: dict) -> dict:
        try:
            clean = validate(tool["inputSchema"], args)
            text, structured = getattr(self.backend, tool["name"])(clean)
        except ToolFailure as f:
            return _ok(id_, {"content": [{"type": "text", "text": _fail_text(f)}], "isError": True})
        except NetworkBlocked as exc:
            return _ok(id_, {"content": [{"type": "text", "text": _fail_text(ToolFailure(500, "network_blocked", str(exc)))}], "isError": True})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            msg = (f"MemDex hit an internal error ({type(exc).__name__}: {exc}). "
                   "This is a MemDex fault, not a problem with your request.")
            return _ok(id_, {"content": [{"type": "text", "text": _fail_text(ToolFailure(500, "internal", msg))}], "isError": True})
        result = {"content": [{"type": "text", "text": text}], "isError": False}
        if self._modern():
            result["structuredContent"] = structured
        return _ok(id_, result)


def serve(lines_in: Iterable[bytes], write: Callable[[bytes], None], server: McpServer) -> int:
    """Newline-delimited JSON-RPC over bytes. Returns 0 at EOF, which is how a client says goodbye."""
    for raw in lines_in:
        line = raw.strip()  # also drops the CR of a CRLF line
        if not line:
            continue
        try:
            msg = json.loads(line.decode("utf-8"))
        except ValueError:  # UnicodeDecodeError and JSONDecodeError are both ValueErrors
            reply = _error(None, -32700, "Parse error: each line must be one UTF-8 JSON object")
        else:
            reply = server.handle(msg)
        if reply is not None:
            # ensure_ascii=False plus an explicit encode: the console codepage plays no part (the cp1252 bug of 4.4b).
            write(json.dumps(reply, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
    return 0


def run_stdio(config_path: str | None) -> int:
    from memdex.offline import is_blocked

    # A private copy of fd 1 carries the protocol; fd 1 itself goes to stderr so nothing else can reach the client.
    out_fd = os.dup(1)
    if sys.platform == "win32":
        import msvcrt

        msvcrt.setmode(out_fd, os.O_BINARY)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def write(data: bytes) -> None:
        view = memoryview(data)
        while view:
            view = view[os.write(out_fd, view):]

    try:
        cfg = load_config(config_path) if (config_path or os.environ.get("MEMDEX_CONFIG")) else None
        where = f"config {cfg.path} · index_dir {cfg.index_dir} ({'exists' if cfg.index_dir.is_dir() else 'missing'})" if cfg else "no config"
    except Exception as exc:  # noqa: BLE001 - reported per tool call; the banner only says so
        where = f"config unusable ({exc})"
    _log(f"memdex mcp {__version__} · {where} · offline guard {'on' if is_blocked() else 'OFF'} · revisions {', '.join(PROTOCOL_VERSIONS)}")
    try:
        return serve(iter(sys.stdin.buffer.readline, b""), write, McpServer(Backend(config_path)))
    except BrokenPipeError:  # the client went away mid-answer
        return 0
