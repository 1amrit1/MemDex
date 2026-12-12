# MemDex

A local, offline index over your own docs — and, later, your code — so an AI assistant (Claude Code today, a local model later) can **search** them and pull the **rules** that apply to a task, instead of loading every file into context.

- **Fully local.** Embeddings are computed on your machine; the index is a file on your disk.
- **Offline by construction.** Every command except `fetch-model` runs with Python networking blocked (loopback stays open for the local web UI) — an accidental network call fails loudly instead of happening quietly.
- **Config-driven.** Point it at any folders; route files into collections (`rules`, `status`, `projects`, `references`, `archive`) by path pattern.
- **Or no config at all.** Create a **project** in the web UI and drop files into it; MemDex indexes it without a YAML file.
- **Bring your own assistant.** MemDex only retrieves. It never calls a cloud model, so it costs nothing to run and needs no API key.

## Status

Milestone 2 — `search`, `rules`, `eval`, `log`, the local web **UI** with uploads, and a measured retrieval baseline.

| Phase | Scope |
|---|---|
| 1 | Docs: Markdown → txt → PDF → Excel (.xlsx) → Word (.docx); search + rules retrieval; Claude Code integration; MCP server |
| 2 | Code as a second source type (AST-aware chunking) |
| 3 | Local LLM over the index; later, fine-tuning |

## Setup (Windows / PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -e ".[dev]"

Copy-Item .env.example .env                 # settings: index/model/data folders, chunk size
Copy-Item memdex.example.yaml memdex.yaml   # OPTIONAL: source folders to index. Skip it and use UI projects
memdex fetch-model                          # one-time download (~90 MB), the only network step
memdex ui                                   # the web UI on http://127.0.0.1:8765 - upload, search, health
```

Or stay on the command line:

```powershell
memdex ingest                                       # update the index: only changed files re-embed (offline); --full rebuilds
memdex status                                       # what the next ingest would change, orphan folders, ef_search (read-only)
memdex stats                                        # what is in the index
memdex search "which embedding model is used" -k 5  # semantic search with citations (archive and superseded files are hidden unless -C archive, or --archive / --superseded)
memdex rules "rename a config file"                 # just the rules that apply to a task
memdex eval                                         # recall@k over your own question set
memdex log -n 20                                    # who queried what, and what came back
```

## The web UI

`memdex ui` serves a single page on `127.0.0.1` (loopback only — there is no auth, and remote access is deliberately not supported yet). Tabs:

| Tab | What it does |
|---|---|
| **Search** (default) | Query box with collection / project / top-k filters and a *Copy as context* button that yields a Markdown block to paste into Claude (each hit's path appears once, in its heading) |
| **Upload** | Create a **project**, create nested **folders**, upload `.md` / `.txt` / `.pdf` / `.xlsx` / `.docx` files, optionally re-index straight away |
| **Health / connection** | Index path, whether it opens, file/chunk counts per collection and project, chunk size, size on disk, orphan HNSW folders, last ingest, plus **copy-paste snippets to connect Claude Code** |
| **Query log** | The last N queries (default 5) with the caller — `cli`, `hook`, `mcp`, `ui`, `eval` — latency and top hits. This is where you watch Claude Code pull from the index |
| **Eval** | exact recall@k and MRR (the judged score) beside the search's own, the questions where they differ, and the top 3 results per question |
| **Ingest** | Update the index and read the report |

The server is Python's standard-library `ThreadingHTTPServer` — no framework, no extra dependency, nothing to install or keep running. One user, one machine, loopback only; a framework would buy nothing until MemDex serves remotely.

## Connecting Claude Code

Three ways (the Health tab prints them, filled in with your own paths):

1. **A line in your `CLAUDE.md`** — Claude Code runs the CLI through its shell when a task needs the rules:
   `memdex rules "<the task>"` / `memdex search "<question>" --json`
2. **A `UserPromptSubmit` hook** — `memdex rules --hook` reads Claude Code's JSON on stdin and prints the matching rules, which Claude Code injects into context on every prompt. It never blocks a prompt: on any error it prints nothing and exits 0.

The Health tab's **Add the hook** button writes the hook for you into `<project>\.claude\settings.local.json` (or, if you tick it, the shared `settings.json`): it keeps every other setting, adds nothing if the hook is already there, refuses a file it cannot parse, and copies the old file to `data\settings_backups\` first.

### MCP server (`memdex mcp`)

A third way: Claude Code or Claude Desktop calls MemDex as tools instead of running a shell command. `memdex mcp` speaks MCP over stdio and serves five read-only tools, each doing what the CLI command of the same name does:

| Tool | Does |
|---|---|
| `search` | k nearest passages, with file, heading path, line range or page, score; filters `collection`, `project`, `include_superseded` |
| `rules` | `search` over the rules collection, weaker matches (below `min_score`, default 0.25) dropped |
| `list_files` | every indexed file, optionally narrowed by a substring |
| `outline` | the sections of one file |
| `show` | one section, line range or chunk, read from the file on disk (`max_chars` default 4,000, at most 39,000; a cut answer says how to continue) |

It is offline (the network guard is on) and read-only against the index: it never creates or writes one. Over stdio it opens no port. Each call is logged, so `memdex log --caller mcp` shows what Claude pulled. Reload is automatic: an `ingest` run elsewhere is seen by the next call.

Claude Code (run in the folder you work in; the Health tab prints this with your own paths):

```
claude mcp add --transport stdio --scope local memdex -- C:/Projects/MemDex/venv/Scripts/memdex.exe mcp --config C:/Projects/MemDex/memdex.yaml
```

Claude Desktop (Settings > Developer > Edit Config, merge into `mcpServers`, then quit and restart Desktop):

```json
{
  "mcpServers": {
    "memdex": {
      "command": "C:\\Projects\\MemDex\\venv\\Scripts\\memdex.exe",
      "args": ["mcp", "--config", "C:\\Projects\\MemDex\\memdex.yaml"]
    }
  }
}
```

MemDex writes neither file. Always pass `--config`: without it every tool call answers `config_missing`. Protocol note: it implements the `initialize` handshake of MCP revisions 2025-11-25 and earlier, with no SDK and nothing extra to install; a client that probes with `server/discover` first falls back to `initialize`.

## Configuration

| File | Holds | In git |
|---|---|---|
| `.env` (from `.env.example`) | `MEMDEX_CONFIG`, `MEMDEX_INDEX_DIR`, `MEMDEX_MODEL_DIR`, `MEMDEX_DATA_DIR`, `MEMDEX_MAX_CHARS` | No |
| `memdex.yaml` (from `memdex.example.yaml`) | Optional sources: folders, file types, include/exclude, collection routing | No |
| `data/sources/<project>/` | Files uploaded through the UI — one folder per project, nested folders allowed | No |
| `data/logs/queries.jsonl` | The query log | No |
| `data/eval/questions.yaml` | Your eval set (template: `eval.example.yaml`) | No |

Precedence for settings: real environment variables > `.env` > `memdex.yaml` > built-in defaults.

> **`.env` is read from the folder you run `memdex` in.** From elsewhere, pass `--config` and set what you need explicitly — a stray `.env` in the current folder overrides the config file you named.

## How it works

1. **Discover** — walk each source folder (and every UI project); keep files matching `types` / `include` / `exclude`.
2. **Chunk** — split Markdown at H1–H3 headings (a PDF is chunked one page at a time, never across a page, and its sections are named `page N of M`; a Word document is split at its Word headings (Heading 1–3) exactly like Markdown and cited the same way: `notes.docx > Heading`, lines); pack each section into chunks of at most `max_chars`, cutting only between paragraphs, tables and code blocks. Every chunk carries its heading path (`file > Part 1 > 1.3`), source line range, project and collection.
3. **Embed** — `all-MiniLM-L6-v2` (ONNX, 384 dims) runs locally. Chunks longer than the model's 256-token window are counted and reported; the default `max_chars` of 700 keeps that near zero for Markdown.
4. **Store** — one embedded Chroma collection (cosine); MemDex's collection and project are metadata fields, so scores stay comparable and any filter is a `where` clause.
5. **Retrieve** — the question is embedded the same way; the nearest chunks come back with file, heading path and line range as the citation. Files marked `SUPERSEDED` are excluded unless asked for.

## PDFs

Add `pdf` to a source's `types` (projects created in the UI accept PDFs already). MemDex reads the PDF's **text layer** with PyMuPDF; it has **no OCR**.

| PDF | What happens |
|---|---|
| Normal text PDF | Indexed, one section per page (`file.pdf > page 3 of 40`); `memdex show file.pdf -H "page 3 of 40"` reads that page back |
| Half or fewer of its pages are unreadable (scanned images, or a text layer MemDex cannot decode, "garbled", counted together) | The readable pages are indexed; a warning for each kind of skipped page (scanned, garbled) names those pages |
| More than half of its pages are unreadable (scanned and garbled pages added together), or no readable text layer at all | Refused (upload: HTTP 422; folder ingest: skipped with a warning) |
| Password-protected, damaged, no pages, or no readable text | Refused the same way, with the reason |
| Damaged but repairable | Indexed, with a warning |
| Over 50 MB or 500 pages | Refused (upload: HTTP 413) |

During `memdex ingest` each skipped file prints `warning: ...` on stderr and the run still exits 0; the UI's Ingest tab lists the same warnings. If PyMuPDF is missing the run fails before the old index is touched (`pip install -r requirements.txt`).

`pdf` is not switched on in any config by default: enable it, then run `memdex eval` to check retrieval before relying on it.

## Excel workbooks

Add `xlsx` to a source's `types` (projects created in the UI accept `.xlsx` already). MemDex reads the **saved cell values** with openpyxl; `.xls`, `.xlsm` and `.xlsb` are refused with a "Save As .xlsx" message.

| Workbook | What happens |
|---|---|
| Normal workbook | Indexed, one section per sheet (`book.xlsx > sheet 2 of 3: Budget`); a hit shows `sheet 2, rows 12-30` (CLI `book.xlsx:s2:12-30`); `memdex show book.xlsx -H "sheet 2 of 3"` reads the sheet back |
| Each row | Written as `row 12 \| Item: Rent \| Jan: 1200`: the header row (first row in the top 10 with 2+ text cells) paired with every value, so a chunk far below the header still says what its numbers mean |
| Hidden and very-hidden sheets | Skipped, with a warning naming them (so MemDex does not surface what the author hid); chart sheets and empty sheets are skipped silently |
| Formulas | The **saved result** is indexed, never the formula. Formula cells with no saved result (a file written by a program, never saved in Excel) are counted in a warning; a workbook with only those is refused (422) |
| Password-protected, damaged, not really `.xlsx`, or no cell text | Refused (upload: HTTP 422; folder ingest: skipped with a warning) |
| Over 20 MB, over 200 MB unpacked, or over 100,000 rows or 1,000,000 characters of written row text (about 1,500 search results for ordinary sheets: 1,503 to 1,681 chunks measured across five row shapes; up to about 2,800 when every row fills about half a chunk, which is arithmetic from the cap, not a measurement) | Refused (upload: HTTP 413) |
| Sheet or structure protection (no password to open) | Indexed normally |

**Short table rows can currently rank low.** A short row (a contact line, say) can rank far down among a large prose corpus, because the embedding model handles tabular text poorly. Measured on this corpus (about 5,700 chunks): a plumber's contact row ranked 41st even as a one-row chunk, and smaller chunk budgets (700 down to 200 characters) did not bring it into the top 5. The paired row format ranked better than plain rows (88 against 329). Finding a table row is a requirement, not an accepted limit; how to fix it has not been chosen yet. A dense numeric chunk can also exceed the model's 256-token window: ingesting two just-under-cap numeric workbooks and a small control (3,279 chunks), 1,589 of those chunks (48 %) were truncated, so the tail of such a chunk is not searchable.

Not read: images, shapes, charts, comments, data-validation lists, defined names, and hidden rows or columns (those ARE indexed). A merged cell is read once, at its top-left cell. Number formats are not applied (a cell showing `25%` is indexed as `0.25`). A workbook's cells are never read as a document date or a `SUPERSEDED` marker. If openpyxl is missing, ingest fails before the old index is touched (`pip install -r requirements.txt`).

## Word documents

Add `docx` to a source's `types` (projects created in the UI accept `.docx` already). MemDex reads the document with the Python standard library (a `.docx` is a zip of XML), so nothing extra is installed. `.doc` and `.docm` are refused with a "Save As .docx" message.

A Word hit is cited like a Markdown hit: `notes.docx > Heading 1 > Heading 2`, with `lines a-b` (CLI `notes.docx:a-b`). There are no page numbers: a `.docx` does not store pages, Word works them out when it opens the file. The lines are lines of the extracted text, which `memdex show notes.docx` prints. A document with no headings is cited as `notes.docx` alone.

| Document | What happens |
|---|---|
| Headings | A paragraph is a heading when it has a Word outline level, or uses a style named `Heading 1`-`Heading 9` (or one based on such a style). Levels 1-3 open a section; level 4 and deeper stay inside their section. Title and Subtitle are body text. Word text is never read as Markdown, so a heading `Learn C#` keeps its `#` |
| Lists and tables | A list item is `- text` or `1. text`, two spaces of indent per level; a table row is one line `\| a \| b \|` |
| Text boxes, footnotes, endnotes | Read; footnotes and endnotes come at the end under `Footnotes` / `Endnotes` |
| Comments, headers, footers, images, charts | Not indexed, with no warning |
| Tracked changes | Indexed as if all were accepted (deleted text left out), with a warning |
| Password-protected, damaged, a Word 97-2003 file renamed `.docx`, or no text | Refused (upload: HTTP 422; folder ingest: skipped with a warning); a document of only images is refused too, since there is no OCR |
| Over 50 MB, or over 800,000 characters of text | Refused (upload: HTTP 413) |
| Word's `~$name.docx` lock file | Skipped by ingest, with no warning |

**Known limit of the embedding model.** The question "what does Vivienne answer when asked for her advice to young women" does not bring the `.docx`'s own answer chunk into the top 5 (it ranks 10th and 11th), although the same answer reaches the top 5 through the Cheat Sheet PDF. The file is read exactly as a `.md` copy of it would be.

`docx` is not switched on in any config by default: enable it, exclude the documents you do not want indexed (for example a folder of resumes), then run `memdex eval` to check retrieval before relying on it.

## Measuring retrieval

Retrieval quality is the thing worth measuring, so it ships with an eval set rather than a claim:

```powershell
Copy-Item eval.example.yaml data\eval\questions.yaml   # then write questions about YOUR docs
memdex eval
memdex eval --baseline data\eval\last_result_<date>.json   # BELOW / HELD / ABOVE against a saved result (copy last_result.json to that name first)
```

Each question names the file (and optionally a heading) where a good answer lives. `memdex eval` scores every question twice: by **exact** search (brute force over the stored vectors) and by the approximate HNSW search that `search`, `rules` and the hook actually use. The **exact** recall@k and MRR are the judged numbers, and a change must not make the exact recall fall below the baseline. Every question where the two searches disagree is listed as `DIFF`. A `DIFF` can appear after an incremental ingest that re-embeds edited sections: that is a damaged search graph, not a search that is too narrow, and `memdex ingest --full` rebuilds it. Exact eval adds well under a second on a few thousand chunks. Changing the chunk size or the embedding model is then a measurement, not a guess.

`--baseline FILE` compares the exact recall with a saved result and prints `BELOW`, `HELD`, `ABOVE` or `NOT COMPARABLE` (a different question set or `k`, or a baseline saved before exact scoring existed, whose score was the search's own), with every question whose rank changed.

MemDex widens Chroma's search to `ef_search 1000` (Chroma's default, 100, missed true top-5 hits). An existing index picks it up at its next `memdex ingest`, with no re-embed. A `memdex ui` left running across that ingest keeps the old width until it is restarted; `memdex mcp` re-opens the index on every call and needs no restart.

## Tests

```powershell
pytest     # 522 tests plus 1 that skips itself (the symlink test's guard), no network, no model download (a fake embedder stands in; PDFs, workbooks and Word documents are built in the tests)
```

## Licence

MemDex is licensed under the GNU Affero General Public License, version 3 or (at your option) any later version (`AGPL-3.0-or-later`). The full text is in [`LICENSE`](LICENSE). PDF support uses PyMuPDF (`pymupdf==1.28.2`), which is itself AGPL-3.0 (or a commercial Artifex licence), and that is why MemDex takes this licence. Excel support uses openpyxl (`openpyxl==3.1.5`) and its one dependency et-xmlfile (`et-xmlfile==2.0.0`), both MIT, which is compatible.
