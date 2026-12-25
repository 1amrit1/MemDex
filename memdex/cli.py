"""MemDex command line. Every command runs with the network blocked (loopback allowed) except `fetch-model`."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Optional

# Windows opens a REDIRECTED stdout in the locale codepage (cp1252), which cannot encode the characters the
# docs actually contain: the box-drawing rules in ASOH's code blocks, the arrow in the EXECUTION ORDER line,
# the tick and cross marks in CLAUDE.md 2.4a. LIVE READ 2026-10-20 on ASOH's index: 285 of 1,793 chunks
# (48 of 70 files; 11 of 154 rules chunks) could not be written, so `search --json` exited 1 with no output
# and `rules --hook` exited 0 having injected NOTHING - silently dropping the rule the prompt was breaking.
# This must run before anything writes to a stream. The web UI was never affected: it encodes UTF-8 itself.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # a stream that cannot be reconfigured is left as it is
        pass

import typer

from memdex import __version__
from memdex.config import ConfigError, load_config
from memdex.env import load_env
from memdex.offline import block_network

app = typer.Typer(add_completion=False, no_args_is_help=True, help="MemDex - local, offline index over your docs.")

ConfigOpt = typer.Option(None, "--config", "-c", help="Path to memdex.yaml (default: ./memdex.yaml or $MEMDEX_CONFIG)")


def _config(path: Optional[str]):
    load_env()  # ./.env fills settings not already set in the environment
    try:
        return load_config(path)
    except ConfigError as exc:
        typer.secho(f"config error: {exc}", fg="red", err=True)
        raise typer.Exit(2)


def _open(cfg):
    """(embedder, chroma collection) for read commands; exits with a clear message when either is missing."""
    from memdex import store
    from memdex.embedder import Embedder

    coll = store.get_collection(store.open_client(cfg.index_dir))
    if coll is None:
        typer.secho("index is empty - run: memdex ingest", fg="red", err=True)
        raise typer.Exit(1)
    emb = Embedder(cfg.model_dir)
    if not emb.is_present():
        typer.secho(f"embedding model not found in {emb.model_path} - run: memdex fetch-model", fg="red", err=True)
        raise typer.Exit(1)
    return emb, coll


def _search(cfg, caller: str, q: str, k: int, collection: Optional[str], project: Optional[str], superseded: bool):
    from memdex.querylog import log_query
    from memdex.search import search

    emb, coll = _open(cfg)
    t0 = time.perf_counter()
    hits = search(emb, coll, q, k=k, collection=collection, project=project, include_superseded=superseded)
    ms = (time.perf_counter() - t0) * 1000
    log_query(cfg, caller, q, hits, ms, k, collection=collection, project=project, superseded=superseded)
    return hits, ms


@app.command()
def version() -> None:
    """Print the MemDex version."""
    typer.echo(__version__)


@app.command("fetch-model")
def fetch_model(config: Optional[str] = ConfigOpt) -> None:
    """Download the embedding model once (the ONLY command that uses the network)."""
    from memdex.embedder import Embedder

    cfg = _config(config)
    emb = Embedder(cfg.model_dir)
    if emb.is_present():
        typer.echo(f"model already present: {emb.model_path}")
        return
    typer.echo(f"downloading model to {emb.model_path} ...")
    emb.fetch()
    typer.echo("OK - model present" if emb.is_present() else "FAILED - model files missing after download")


def _post_prune(cfg, index_dir, report, path) -> None:
    """A rebuild leaves its old HNSW folder behind, and on Windows this process still holds it open (LIVE READ
    P1-07 I19: PermissionError WinError 32). Closing every Chroma client in the process lets it go (I20),
    so prune again now. The caller keeps no reference to the client or collection, by design."""
    from memdex import store
    from memdex.ingest import save_report

    store.release_clients()
    post = store.prune_orphan_segments(index_dir)
    pre = report.orphans or {}
    report.orphans = {
        "removed": list(pre.get("removed", [])) + post.get("removed", []),
        "left": post.get("left", []),
        "bytes": pre.get("bytes", 0) + post.get("bytes", 0),
        "skipped": post.get("skipped", ""),  # ASOH's rule: a skipped prune says why, never silently
    }
    save_report(cfg, report, path)


def _print_ingest(index_dir, report, max_chars, store_label: str = "") -> None:
    # Warnings go to stderr so stdout stays the report. Exit stays 0: the run completed, the file was skipped.
    for w in report.warnings:
        typer.secho(f"warning: {w['message']}", fg="yellow", err=True)
    typer.echo(f"index:     {index_dir}")
    if store_label:
        typer.echo(f"store:     {store_label}")
    typer.echo("mode:      " + ("incremental" if report.mode == "incremental" else f"full - {report.reason}"))
    typer.echo(
        f"files:     {report.files}  (new {report.files_new} · changed {report.files_changed} · "
        f"unchanged {report.files_unchanged} · purged {report.files_purged})"
    )
    typer.echo(
        f"chunks:    {report.chunks}  (max_chars {max_chars}; embedded {report.chunks_embedded} · "
        f"metadata only {report.chunks_updated} · deleted {report.chunks_deleted}; "
        f"truncated at 256 tokens: {report.truncated} of those embedded)"
    )
    for name, n in sorted(report.by_collection.items()):
        typer.echo(f"  {name:<12}{n}")
    typer.echo("projects:")
    for name, n in sorted(report.by_project.items()):
        typer.echo(f"  {name:<24}{n}")
    for p in report.purged:
        typer.echo(f"purged:    {p['rel_path']} - {p['why']}")
    for path, reason in report.skipped:
        typer.echo(f"skipped:   {path} - {reason}")
    o = report.orphans
    if o.get("removed") or o.get("left"):
        typer.echo(f"orphans:   removed {len(o.get('removed', []))} HNSW folders ({o.get('bytes', 0) / 1e6:.1f} MB); left {len(o.get('left', []))}")
    if o.get("skipped"):
        typer.echo(f"orphans:   not pruned - {o['skipped']}")
    if report.mode == "incremental" and not (report.chunks_embedded or report.chunks_updated or report.chunks_deleted):
        typer.echo("up to date: nothing re-embedded")
    typer.echo(f"time:      {report.seconds:.1f}s")


@app.command()
def ingest(
    full: bool = typer.Option(False, "--full", help="Re-embed everything (also clears HNSW tombstones)"),
    code: bool = typer.Option(False, "--code", help="Update the code index (the config's code: list) instead of the docs"),
    all_: bool = typer.Option(False, "--all", help="Update the docs index, then the code index"),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Update the index from all configured sources and UI projects: only changed files are re-embedded (offline). `--code` updates the code index instead; `--all` does both."""
    block_network()
    if code and all_:
        typer.secho("use --code or --all, not both", fg="red", err=True)
        raise typer.Exit(2)
    from memdex import store
    from memdex.config import check_code_sources
    from memdex.embedder import Embedder, ModelMissing
    from memdex.extract import ExtractorMissing
    from memdex.ingest import NothingToIngest, code_last_ingest_path, run_code_ingest, run_ingest
    from memdex.codechunk import CODE_MAX_CHARS

    cfg = _config(config)
    if not code:  # plain ingest and --all: the docs store, exactly as before
        try:
            report = run_ingest(cfg, Embedder(cfg.model_dir), store.open_client(cfg.index_dir), full=full)
        except (ModelMissing, NothingToIngest, ExtractorMissing, store.StoreMixError) as exc:
            typer.secho(str(exc), fg="red", err=True)
            raise typer.Exit(1)
        _post_prune(cfg, cfg.index_dir, report, cfg.last_ingest_path)
        _print_ingest(cfg.index_dir, report, cfg.max_chars)
    if code or all_:
        if not cfg.has_code:  # checked BEFORE open_client, which would create the folder (P2-05 I11)
            if code:
                typer.secho("no code sources: add a code: list to memdex.yaml", fg="red", err=True)
                raise typer.Exit(1)
            typer.echo("code:      no code: list in the config - code index not updated")
            return
        try:  # before open_client and before any plan: a moved repo must never purge the code store (P2-04 D8)
            check_code_sources(cfg)
        except ConfigError as exc:
            typer.secho(f"config error: {exc}", fg="red", err=True)
            raise typer.Exit(2)
        if all_:
            typer.echo("")
        try:
            report = run_code_ingest(cfg, Embedder(cfg.model_dir), store.open_client(cfg.code_index_dir), full=full)
        except (ModelMissing, NothingToIngest, store.StoreMixError) as exc:
            typer.secho(str(exc), fg="red", err=True)
            raise typer.Exit(1)
        _post_prune(cfg, cfg.code_index_dir, report, code_last_ingest_path(cfg))
        _print_ingest(cfg.code_index_dir, report, CODE_MAX_CHARS, store_label="code")


def _code_coll(cfg):
    """The code collection, or None when no code store exists. `open_client` creates its folder, so a read path
    checks `store_exists` first (P2-05 I11)."""
    from memdex import store

    if not store.store_exists(cfg.code_index_dir):
        return None
    return store.get_collection(store.open_client(cfg.code_index_dir), name=store.CODE_COLLECTION)


def _print_docs_stats(cfg, s) -> None:
    typer.echo(f"index:     {cfg.index_dir}")
    typer.echo(f"files:     {s['files']}  (superseded: {s['superseded_files']})")
    typer.echo(f"chunks:    {s['chunks']}")
    for name, n in s["by_collection"].items():
        typer.echo(f"  {name:<12}{n}")
    typer.echo("projects:")
    for name, n in s["by_project"].items():
        typer.echo(f"  {name or '(none - re-ingest)':<24}{n}")
    if s["chunks_without_project"]:
        typer.secho(f"note: {s['chunks_without_project']} chunks predate projects - run: memdex ingest", fg="yellow")


@app.command()
def stats(config: Optional[str] = ConfigOpt) -> None:
    """Show what is in the index, read from the store itself (offline). With a code: list, the code index too."""
    block_network()
    from memdex import store

    cfg = _config(config)
    coll = store.get_collection(store.open_client(cfg.index_dir))
    if not cfg.has_code:
        if coll is None:
            typer.echo("index is empty - run: memdex ingest")
            raise typer.Exit(1)
        _print_docs_stats(cfg, store.summarize(coll))
        return

    from memdex.config import check_code_sources
    from memdex.ingest import code_summary

    if coll is None:
        typer.echo("index is empty - run: memdex ingest")
    else:
        _print_docs_stats(cfg, store.summarize(coll))
    typer.echo("")
    try:
        check_code_sources(cfg)
    except ConfigError as exc:
        typer.secho(f"code index:  config error - {exc}", fg="red", err=True)
        raise typer.Exit(2)
    ccoll = _code_coll(cfg)
    if ccoll is None:
        typer.echo("code index is empty - run: memdex ingest --code")
        if coll is None:
            raise typer.Exit(1)
        return
    c = code_summary(ccoll)
    typer.echo(f"code index: {cfg.code_index_dir}")
    typer.echo(f"files:     {c['files']}")
    typer.echo(f"chunks:    {c['chunks']}")
    typer.echo("languages:")
    for name, n in c["by_language"].items():
        typer.echo(f"  {name:<12}{n}")
    typer.echo("units:")
    for name, n in c["by_unit"].items():
        typer.echo(f"  {name:<12}{n}")
    typer.echo("projects:")
    for name, n in c["by_project"].items():
        typer.echo(f"  {name:<24}{n}")


def _capped(label: str, rels: list[str]) -> None:
    for rel in rels[:20]:
        typer.echo(f"  {label:<10} {rel}")
    if len(rels) > 20:
        typer.echo(f"  {label:<10} ... and {len(rels) - 20} more (--json lists all)")


def _print_status(st, head: str = "index:       ", hint: str = " - run: memdex ingest --full", prune_cmd: str = "an ingest") -> None:
    f = st["files"]
    typer.echo(f"{head}{st['index_dir']}")
    typer.echo("next ingest: " + ("incremental" if st["mode"] == "incremental" else f"FULL REBUILD - {st['full_reason']}"))
    if st["mode"] == "incremental":
        typer.echo(
            f"files:       {f['indexed']} indexed · unchanged {f['unchanged']} · changed {len(f['changed'])} · new {len(f['new'])} · "
            f"to purge {len(f['deleted']) + len(f['excluded']) + len(f['unreadable'])} "
            f"(deleted {len(f['deleted'])}, no longer included {len(f['excluded'])}, unreadable {len(f['unreadable'])})"
        )
        _capped("changed", f["changed"])
        _capped("new", f["new"])
        _capped("deleted", f["deleted"])
        _capped("excluded", f["excluded"])
        _capped("unreadable", f["unreadable"])
    else:
        typer.echo(f"files:       {f['indexed']} indexed now · {f['to_index']} would be indexed")
    o = st["orphans"]
    # Same rule as the prune: a folder holding other files is kept, and one still open in a running UI is
    # kept until it is released, so promise only what the prune does.
    held = "unless a running process still holds one open"
    if not o["count"]:
        note = ""
    elif o["foreign"]:
        note = (f" - {prune_cmd} removes {o['count'] - len(o['foreign'])} ({held}); "
                f"{len(o['foreign'])} hold other files and are left")
    else:
        note = f" - {prune_cmd} removes them ({held})"  # only `ingest --code` prunes the code folder
    if not o.get("known", True):
        typer.echo("orphans:     unknown - the catalogue lists no vector segment, so none is called an orphan")
    else:
        typer.echo(f"orphans:     {o['count']} HNSW folders ({o['bytes'] / 1e6:.1f} MB)" + note)
    wanted = st["search"]["wanted"] or "Chroma default"
    typer.echo(f"search:      ef_search {st['search']['ef_search']} (wanted: {wanted})")
    pct = 100 * st["deletes_since_full"] / max(st["chunks"], 1)
    hint = hint if st["compact_recommended"] else ""
    typer.echo(f"tombstones:  {st['deletes_since_full']} deleted since the last full rebuild ({pct:.0f}% of {st['chunks']}){hint}")
    li = st["last_ingest"]
    typer.echo("last ingest: " + (f"{li.get('finished_at')} ({li.get('mode', 'full')}, {li.get('seconds')}s)" if li else "no record yet"))


@app.command()
def status(json_out: bool = typer.Option(False, "--json", help="Machine-readable output"), config: Optional[str] = ConfigOpt) -> None:
    """What the next ingest would change, orphan folders and ef_search. Read-only: writes nothing (offline). With a code: list, the code index too."""
    block_network()
    from memdex import store
    from memdex.extract import ExtractorMissing
    from memdex.ingest import code_index_status, index_status

    cfg = _config(config)
    coll = store.get_collection(store.open_client(cfg.index_dir))
    if not cfg.has_code:  # no code list: today's command, untouched
        if coll is None:
            typer.echo("index is empty - run: memdex ingest")
            raise typer.Exit(1)
        try:
            st = index_status(cfg, coll)
        except ExtractorMissing as exc:
            typer.secho(str(exc), fg="red", err=True)
            raise typer.Exit(1)
        if json_out:
            typer.echo(json.dumps(st, ensure_ascii=True, indent=2))
            return
        _print_status(st)
        return

    from memdex.config import check_code_sources

    st = None
    if coll is not None:
        try:
            st = index_status(cfg, coll)
        except ExtractorMissing as exc:
            typer.secho(str(exc), fg="red", err=True)
            raise typer.Exit(1)
    code_st, code_err, ccoll = None, "", None
    try:
        check_code_sources(cfg)  # before the plan: a moved repo would otherwise read as "every file deleted"
        ccoll = _code_coll(cfg)
        if ccoll is not None:
            code_st = code_index_status(cfg, ccoll)
    except ConfigError as exc:
        code_err = str(exc)
    if json_out:
        out = dict(st) if st is not None else {"index_dir": str(cfg.index_dir), "empty": True}
        if code_err:
            out["code"] = {"index_dir": str(cfg.code_index_dir), "error": code_err}
        else:
            out["code"] = code_st if code_st is not None else {"index_dir": str(cfg.code_index_dir), "empty": True}
        typer.echo(json.dumps(out, ensure_ascii=True, indent=2))
    else:
        if st is None:
            typer.echo("index is empty - run: memdex ingest")
        else:
            _print_status(st)
        typer.echo("")
        if code_err:
            typer.secho(f"code index:  config error - {code_err}", fg="red", err=True)
        elif code_st is None:
            typer.echo("code index is empty - run: memdex ingest --code")
        else:
            _print_status(code_st, head="code index:  ", hint=" - the next memdex ingest --code rebuilds in full", prune_cmd="memdex ingest --code")
    if code_err:
        raise typer.Exit(2)
    if st is None and code_st is None:
        raise typer.Exit(1)


@app.command()
def search(
    query: list[str] = typer.Argument(..., help="The question (quotes optional)"),
    k: int = typer.Option(5, "-k", "--k", help="How many chunks"),
    collection: Optional[str] = typer.Option(None, "--collection", "-C", help="rules, status, projects, references, archive, docs ..."),
    project: Optional[str] = typer.Option(None, "--project", "-p", help="Limit to one project / source name"),
    superseded: bool = typer.Option(False, "--superseded", "--archive", help="Include the archive collection and files marked SUPERSEDED"),
    json_out: bool = typer.Option(False, "--json", help="Machine-readable output (for Claude Code)"),
    context: bool = typer.Option(False, "--context", help="Markdown block ready to paste into an assistant"),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Semantic search over the index; prints file, heading path, line range and score per chunk (offline)."""
    block_network()
    from memdex.search import as_context, as_table

    cfg = _config(config)
    q = " ".join(query).strip()
    hits, ms = _search(cfg, "cli", q, k, collection, project, superseded)
    if json_out:
        typer.echo(json.dumps({"query": q, "k": k, "ms": round(ms, 1), "hits": [h.as_dict() for h in hits]}, ensure_ascii=True, indent=2))
    elif context:
        typer.echo(as_context(hits, q))
    else:
        typer.echo(as_table(hits))
        typer.echo(f"({len(hits)} hits in {ms:.0f} ms)")


@app.command()
def rules(
    query: Optional[list[str]] = typer.Argument(None, help="The task or prompt (omit with --hook)"),
    k: int = typer.Option(5, "-k", "--k"),
    min_score: float = typer.Option(
        0.25,
        "--min-score",
        # Do not raise this. 0.35 was tried on 2026-10-20 and injected ZERO bytes for "delete an old
        # policy rule from the server config" - whose correct answer, 1.4 CAPTURE-BEFORE-CHANGE, scores
        # 0.327. That is the silent-nothing failure of 4.4b, reintroduced by a flag.
        #
        # Measured over 20 real hook calls in the query log, useful and useless overlap completely:
        #   0.620 list doc creation rules          -> Doc_Creation_Rules      USEFUL
        #   0.562 task list with steps as a row    -> 2.4a never a table      USEFUL
        #   0.419 rename a runbook and its pointer -> 4.3 one file/workstream USEFUL
        #   0.369 rename a config on a remote      -> 1.1a LOCAL vs REMOTE    USEFUL
        #   0.329 create a pdf with a diagram      -> doc rules               USEFUL
        #   0.327 delete an old policy rule        -> 1.4 capture-before      USEFUL  <- the best one
        #   0.325 "i see that now..."              -> 2.5 one-line            noise
        #   0.314 "ok lets proceed..."             -> Planning Rules title    noise
        #   0.252 "do i have to load memdex?"      -> 1.2 execution priority  noise
        # The median top-hit is 0.349, so 0.35 drops half of ALL prompts. A score floor cannot separate
        # these; deciding whether a conversational prompt should fire a rules lookup at all is a design
        # question, not a threshold. 0.25 keeps every useful hit and is the conservative default.
        help="Drop weaker matches (0..1)",
    ),
    json_out: bool = typer.Option(False, "--json"),
    hook: bool = typer.Option(False, "--hook", help="Claude Code UserPromptSubmit mode: read the hook JSON on stdin, print matching rules, never fail"),
    config: Optional[str] = ConfigOpt,
) -> None:
    """The rules that apply to a task: `search` restricted to the rules collection (offline)."""
    block_network()
    from memdex.search import as_rules_text, as_table

    if hook:
        # A hook must never block the user's prompt: any problem -> print nothing, exit 0, note on stderr.
        try:
            payload = json.load(sys.stdin) if not sys.stdin.isatty() else {}
            q = str(payload.get("prompt") or "").strip()
            if len(q) < 8:
                raise typer.Exit(0)
            cfg = _config(config)
            hits, _ = _search(cfg, "hook", q, k, "rules", None, False)
            hits = [h for h in hits if h.score >= min_score]
            if hits:
                typer.echo(as_rules_text(hits, q))
        except typer.Exit:
            raise
        except Exception as exc:  # noqa: BLE001
            typer.secho(f"memdex hook: {type(exc).__name__}: {exc}", fg="yellow", err=True)
        raise typer.Exit(0)

    q = " ".join(query or []).strip()
    if not q:
        typer.secho("give the task as an argument, e.g.: memdex rules \"rename a config file\"", fg="red", err=True)
        raise typer.Exit(2)
    cfg = _config(config)
    hits, ms = _search(cfg, "cli", q, k, "rules", None, False)
    hits = [h for h in hits if h.score >= min_score]
    if json_out:
        typer.echo(json.dumps({"query": q, "k": k, "ms": round(ms, 1), "hits": [h.as_dict() for h in hits]}, ensure_ascii=True, indent=2))
    else:
        typer.echo(as_table(hits))
        typer.echo(f"({len(hits)} rules >= {min_score} in {ms:.0f} ms)")


@app.command()
def outline(
    file: Optional[str] = typer.Argument(None, help="File name or part of its path, e.g. CLAUDE.md"),
    list_files_: bool = typer.Option(False, "--list", help="List every indexed file instead"),
    json_out: bool = typer.Option(False, "--json"),
    config: Optional[str] = ConfigOpt,
) -> None:
    """The sections of one file, with line ranges and a ready-to-run `show` (offline)."""
    block_network()
    from memdex.querylog import log_query
    from memdex.regions import RegionError, as_outline_text, list_files, outline as build_outline, resolve_file

    cfg = _config(config)
    _, coll = _open(cfg)
    t0 = time.perf_counter()
    try:
        if list_files_:
            names = list_files(coll, file or "")
            ms = (time.perf_counter() - t0) * 1000
            log_query(cfg, "cli", f"outline --list {file or ''}".strip(), [], ms, 0, n_hits=len(names), kind="outline")
            if json_out:
                typer.echo(json.dumps({"files": names}, ensure_ascii=True, indent=2))
            else:
                typer.echo("\n".join(names) or "index is empty")
                typer.echo(f"({len(names)} files)")
            return
        rel = resolve_file(coll, file or "")
        sections = build_outline(coll, rel)
    except RegionError as exc:
        typer.secho(str(exc), fg="red", err=True)
        raise typer.Exit(2)
    ms = (time.perf_counter() - t0) * 1000
    log_query(cfg, "cli", f"outline {rel}", [], ms, 0, n_hits=len(sections), kind="outline", file=rel)
    if json_out:
        typer.echo(json.dumps({"file": rel, "sections": [x.as_dict() for x in sections]}, ensure_ascii=True, indent=2))
    else:
        typer.echo(as_outline_text(rel, sections))


@app.command()
def show(
    file: str = typer.Argument(..., help="File name or part of its path"),
    heading: Optional[str] = typer.Option(None, "--heading", "-H", help="Substring of the section heading"),
    lines: Optional[str] = typer.Option(None, "--lines", "-L", help="Line range, e.g. 120-180"),
    chunk: Optional[int] = typer.Option(None, "--chunk", help="Chunk ordinal within the file"),
    max_chars: int = typer.Option(4000, "--max-chars", help="Budget; 0 means no limit"),
    json_out: bool = typer.Option(False, "--json"),
    config: Optional[str] = ConfigOpt,
) -> None:
    """One named region of a file, read from disk - what top-k retrieval cannot give you (offline)."""
    block_network()
    from memdex.querylog import log_query
    from memdex.regions import RegionError, as_region_text, resolve_file, show as fetch_region

    picked = [name for name, value in (("--heading", heading), ("--lines", lines), ("--chunk", chunk)) if value is not None]
    if len(picked) > 1:
        typer.secho(f"use one selector at a time, not {' and '.join(picked)}", fg="red", err=True)
        raise typer.Exit(2)

    span = None
    if lines:
        try:
            lo, _, hi = lines.partition("-")
            span = (int(lo), int(hi or lo))
        except ValueError:
            typer.secho(f"--lines wants a range like 120-180, got {lines!r}", fg="red", err=True)
            raise typer.Exit(2)

    cfg = _config(config)
    _, coll = _open(cfg)
    t0 = time.perf_counter()
    try:
        rel = resolve_file(coll, file)
        region = fetch_region(coll, rel, heading=heading, lines=span, chunk=chunk, max_chars=max_chars)
    except RegionError as exc:
        typer.secho(str(exc), fg="red", err=True)
        raise typer.Exit(2)
    ms = (time.perf_counter() - t0) * 1000
    log_query(cfg, "cli", f"show {rel}", [], ms, 0, n_hits=1, kind="show", file=rel, heading=heading, lines=lines, chunk=chunk)

    # Staleness goes to stderr so it is visible to a human but never corrupts piped or --json output.
    if region.stale:
        typer.secho(f"stale: {rel} has changed on disk since the last ingest - run: memdex ingest", fg="yellow", err=True)
    if json_out:
        typer.echo(json.dumps(region.as_dict(), ensure_ascii=True, indent=2))
    else:
        typer.echo(as_region_text(region))


@app.command()
def eval(
    file: Optional[Path] = typer.Option(None, "--file", "-f", help="Questions YAML (default: <data_dir>/eval/questions.yaml)"),
    baseline: Optional[Path] = typer.Option(None, "--baseline", "-b", help="A saved result to judge against: the exact recall@k must not fall below it (G-003)"),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Run the retrieval eval set: exact recall@k and MRR (the judged score) beside the search's own (offline)."""
    block_network()
    from memdex.eval import EvalError, compare_to_baseline, load_questions, run_paired_eval, save_result, validate_baseline
    from memdex.querylog import log_query

    cfg = _config(config)
    path = file or (cfg.eval_dir / "questions.yaml")
    try:
        k, questions = load_questions(path)
    except EvalError as exc:
        typer.secho(str(exc), fg="red", err=True)
        raise typer.Exit(2)
    base = None
    if baseline is not None:  # read before the run, so a typo costs nothing
        try:
            base = validate_baseline(json.loads(Path(baseline).read_text(encoding="utf-8")), str(baseline))
        except EvalError as exc:
            typer.secho(str(exc), fg="red", err=True)
            raise typer.Exit(2)
        except (OSError, ValueError) as exc:
            typer.secho(f"cannot read baseline {baseline}: {exc} - pass a data\\eval\\last_result*.json file written by memdex eval", fg="red", err=True)
            raise typer.Exit(2)

    emb, coll = _open(cfg)
    result = run_paired_eval(
        questions, k, emb, coll, source=str(path),
        on_search=lambda q, hits, ms, kk, c, p: log_query(cfg, "eval", q, hits, ms, kk, collection=c, project=p, superseded=False),
    )
    info, ag, hn = result.search_info, result.agreement, result.hnsw
    if info["ef_search"] != info["wanted_ef_search"]:
        typer.secho(
            f"warning: this index stores ef_search {info['ef_search']}; MemDex wants {info['wanted_ef_search']} - run: memdex ingest "
            "(the search score below is from the narrower search)",
            fg="yellow", err=True,
        )
    for n, row in enumerate(result.rows, 1):
        mark = "HIT " if row["hit"] else "MISS"
        top = row["top"][0] if row["top"] else None
        top_s = f"{top['score']:.2f} {top['rel_path']} > {top['heading_path'].split(' > ')[-1]}" if top else "-"
        typer.echo(f"{mark} #{n:<3} rank {row['rank'] or '-':<3} {row['q'][:60]:<60} | top: {top_s}")
    for d in ag["detail"]:
        missing = ", ".join(f"{m['id']} ({m['score']:.3f})" for m in d["missing"]) or "-"
        typer.echo(
            f"DIFF #{d['n']}  exact rank {d['rank_exact'] or '-'} · search rank {d['rank_hnsw'] or '-'} · "
            f"search found {d['found']}/{d['of']} of the exact top {k} · missing {missing}"
        )
    differ = ", ".join(f"#{n}" for n in ag["questions_differ"]) or "none"
    typer.echo(f"\nrecall@{k} exact (judged): {result.recall:.0%} ({result.hits}/{result.n})   MRR {result.mrr:.4f}")
    typer.echo(f"recall@{k} search:{'':<7}{hn.recall:.0%} ({hn.hits}/{hn.n})   MRR {hn.mrr:.4f}   (HNSW, ef_search {info['ef_search']})")
    typer.echo(f"agreement: {ag['slots_agree']}/{ag['slots']} top-{k} slots · questions that differ: {differ}")
    typer.echo(f"exact:     {info['vectors']} vectors · load {info['exact_load_s']:.2f} s · search {info['exact_search_s']:.2f} s")
    saved_path = save_result(cfg, result)  # saved first, so a bad comparison cannot lose this run
    if base is not None:
        cmp = compare_to_baseline(result.as_dict(), base, str(baseline))
        result.baseline = cmp
        saved_path = save_result(cfg, result)  # again, now carrying the comparison
        if cmp["verdict"] == "NOT COMPARABLE":
            reasons = []
            if "reason" in cmp:
                reasons.append(f"{cmp['reason']}: its score is the search's, not exact")
            if "k_differs" in cmp:
                reasons.append(f"k {cmp['k_differs'][0]} vs {cmp['k_differs'][1]}")
            if cmp.get("added") or cmp.get("removed"):
                reasons.append(f"{cmp['added']} question(s) added, {cmp['removed']} removed")
            why = "; ".join(reasons) or "the questions or k differ"
            typer.echo(f"baseline:  {baseline} - NOT COMPARABLE ({why})")
        else:
            typer.echo(f"baseline:  {baseline} - {cmp['hits']}/{result.n}, MRR {cmp['mrr']:.4f} (exact)  ->  now {result.hits}/{result.n}, MRR {result.mrr:.4f}: {cmp['verdict']}")
        if "added" not in cmp:  # the question set and k matched, so every rank change is meaningful
            changes = ", ".join(f"#{c['n']} rank {c['rank_before'] or '-'} -> {c['rank_now'] or '-'}" for c in cmp["changes"]) or "none"
            typer.echo(f"           rank changes: {changes}")
    typer.echo(f"saved: {saved_path}")


@app.command()
def log(
    n: int = typer.Option(5, "-n", help="How many entries (newest first)"),
    caller: Optional[str] = typer.Option(None, "--caller", help="cli, hook, mcp, ui, eval"),
    grep: Optional[str] = typer.Option(None, "--grep", help="Only queries containing this text"),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Show the query log: who asked what, and which chunks came back."""
    from memdex.querylog import count_log, read_log

    cfg = _config(config)
    entries = read_log(cfg, n=n, caller=caller, contains=grep)
    if not entries:
        typer.echo(f"no entries ({count_log(cfg)} logged in total) - {cfg.log_path}")
        return
    for e in entries:
        top = e["hits"][0] if e["hits"] else None
        top_s = f"{top['score']:.2f} {top['rel_path']} > {top['heading_path'].split(' > ')[-1]}" if top else "no hits"
        typer.echo(f"{e['ts'][:19]}  {e['caller']:<5} {e['ms']:>6.0f}ms  {e['query'][:60]:<60} | {top_s}")
    typer.echo(f"({len(entries)} shown of {count_log(cfg)} logged)")


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", "--host", help="Loopback only; MemDex is not meant to be exposed"),
    port: int = typer.Option(8765, "--port"),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not open the browser automatically"),
    config: Optional[str] = ConfigOpt,
) -> None:
    """Start the local web UI (search, upload, health, query log, eval, ingest) on http://127.0.0.1:8765."""
    block_network()
    from memdex.offline import is_loopback
    from memdex.ui.server import serve

    if not is_loopback(host):
        typer.secho("MemDex serves on loopback only (127.0.0.1). Remote access is a later milestone with auth.", fg="red", err=True)
        raise typer.Exit(2)
    _config(config)  # fail early with a clear message; the server re-reads the config per request
    serve(lambda: load_config(config), host=host, port=port, open_browser=not no_browser)


@app.command()
def mcp(config: Optional[str] = ConfigOpt) -> None:
    """MCP server on stdio for Claude Code / Claude Desktop: search, rules, list_files, outline, show (offline, read-only)."""
    block_network()  # first, before anything else is imported (runbook 3.7 offline guarantee)
    from memdex.mcpserver import run_stdio

    # Deliberately no load_env(): the client chooses the working folder, and a ./.env there once beat --config
    # (env.py, ASOH's live test). Config errors are reported per tool call, never by refusing to start.
    raise typer.Exit(run_stdio(config))
