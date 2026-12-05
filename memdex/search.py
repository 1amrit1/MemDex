"""Retrieval: embed the question with the same local model, ask Chroma for the nearest chunks, return hits
with their citation (file, heading path, line range). `rules` is `search` restricted to the rules collection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from memdex.config import ARCHIVE_COLLECTION


@dataclass(frozen=True)
class Hit:
    score: float  # 1 - cosine distance; higher is closer
    rel_path: str
    path: str
    heading_path: str
    start_line: int
    end_line: int
    collection: str
    project: str
    text: str
    doc_date: str
    superseded: bool
    id: str
    page: int = 0  # PDF page; 0 for Markdown and text
    sheet: int = 0  # workbook sheet (tab order) and its first and last row; 0 for everything but .xlsx
    row_start: int = 0
    row_end: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def build_where(collection: str | None = None, project: str | None = None, include_superseded: bool = False) -> dict | None:
    """One flag lifts both hidden sets (SUPERSEDED files and the archive collection); naming a collection
    lifts the archive filter only, so `-C archive` works without the flag (runbook 3.3)."""
    conds: list[dict] = []
    if collection:
        conds.append({"collection": collection})
    if project:
        conds.append({"project": project})
    if not include_superseded:
        conds.append({"superseded": False})
        if not collection:
            conds.append({"collection": {"$ne": ARCHIVE_COLLECTION}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def hit_from_record(id_, doc, meta, score: float) -> Hit:
    """The one place a stored record becomes a Hit, shared by HNSW `search` and the exact eval pass, so the two
    cannot drift apart in a field (the way `page`, then `sheet`/`row_*`, were each added to one path first)."""
    return Hit(
        score=score,
        rel_path=str(meta.get("rel_path", "")),
        path=str(meta.get("path", "")),
        heading_path=str(meta.get("heading_path", "")),
        start_line=int(meta.get("start_line", 0)),
        end_line=int(meta.get("end_line", 0)),
        collection=str(meta.get("collection", "")),
        project=str(meta.get("project", "")),
        text=doc or "",
        doc_date=str(meta.get("doc_date", "")),
        superseded=bool(meta.get("superseded", False)),
        id=str(id_),
        page=int(meta.get("page", 0) or 0),
        sheet=int(meta.get("sheet", 0) or 0),
        row_start=int(meta.get("row_start", 0) or 0),
        row_end=int(meta.get("row_end", 0) or 0),
    )


def search(
    embedder,
    chroma_collection,
    query: str,
    k: int = 5,
    collection: str | None = None,
    project: str | None = None,
    include_superseded: bool = False,
) -> list[Hit]:
    q = (query or "").strip()
    if not q:
        return []
    res = chroma_collection.query(
        query_embeddings=embedder.embed([q]),
        n_results=max(1, int(k)),
        where=build_where(collection, project, include_superseded),
        include=["documents", "metadatas", "distances"],
    )
    return [
        hit_from_record(id_, doc, meta, round(1.0 - float(dist), 4))
        for id_, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def _body_without_citation(h: Hit) -> str:
    """The chunk text minus its leading heading-path line, when that line is exactly this hit's path.

    Ingest stores every chunk as f"{heading_path}\n\n{body}" (chunker._make_chunk), and as_context prints the
    path in the `### n.` header itself, so printing the text verbatim cited every hit twice - LIVE READ
    2026-11-29, 735 of 3,859 bytes (19.0%) on "capture before change rollback". Only a WHOLE first line equal
    to the path is dropped: a prefix match would cut a longer line from a stale index and lose body text.
    """
    first, _, rest = h.text.lstrip().partition("\n")
    if first.rstrip() == h.heading_path:
        return rest.lstrip("\r\n")
    return h.text


def as_context(hits: list[Hit], query: str) -> str:
    """Markdown block meant to be pasted into an assistant's context (the UI's 'copy as context').

    `heading_path` already begins with the file's rel_path, because ingest passes it to the chunker as the
    title, so it is printed alone. Until 2026-10-20 both were printed and ASOH's injected citations read
    `CLAUDE.md > CLAUDE.md > PART 1 > ...`, which is wasted tokens on every hook-injected prompt.

    The `### n.` header always carries `heading_path`, and the body's identical first line is dropped, so each
    hit is cited once and the citation is this function's own guarantee, unlike `as_rules_text`, which relies
    on the body carrying it. A body that does not open with the path is printed whole.
    """
    if not hits:
        return f"MemDex: no results for: {query}"
    out = [f"## MemDex results for: {query}", ""]
    for n, h in enumerate(hits, 1):
        flag = " (SUPERSEDED)" if h.superseded else ""
        place = (f"sheet {h.sheet}, rows {h.row_start}-{h.row_end}" if h.sheet
                 else f"page {h.page}" if h.page else f"lines {h.start_line}-{h.end_line}")
        where = f"score {h.score:.3f} · {place} · {h.collection}"
        if h.project:
            where += f" · project {h.project}"
        out += [f"### {n}. {h.heading_path}{flag}", where, "", _body_without_citation(h), ""]
    return "\n".join(out)


def as_rules_text(hits: list[Hit], query: str) -> str:
    """Compact text for the Claude Code hook: injected into context on every prompt.

    The header carries the score alone WHEN the body already opens with the heading path, which it does
    for every chunk ingest produces: it passes `rel_path` to the chunker as the title and stores
    `ch.text` verbatim. Printing both repeated the citation twice per hit - LIVE READ 2026-10-20 on
    ASOH's hook, 490 of 3,274 injected bytes, 15.0%, about 122 tokens, paid on every single prompt.

    When the body does NOT carry it, the header prints the full path. Dropping it unconditionally was
    the first attempt and the suite caught it: such a hit would have been injected with no citation at
    all, silently, which is the same shape of defect as the two found on 2026-10-20.
    """
    out = [f"Rules from MemDex that may apply to this prompt (top {len(hits)}):"]
    for h in hits:
        # Print the path only when the body does not already open with it, so the citation is a
        # guarantee of this function rather than an inherited side effect of how ingest titles chunks.
        carried = h.text.lstrip().startswith(h.heading_path)
        head = f"score {h.score:.2f}" if carried else f"{h.heading_path} (score {h.score:.2f})"
        out.append(f"\n--- {head} ---\n{h.text}")
    return "\n".join(out)


def as_table(hits: list[Hit]) -> str:
    if not hits:
        return "no results"
    lines = []
    for n, h in enumerate(hits, 1):
        tail = h.heading_path.split(" > ")[-1]
        flag = " [SUPERSEDED]" if h.superseded else ""
        proj = f" ({h.project})" if h.project else ""
        lines.append(f"{n}. {h.score:.3f}  {h.collection:<11}{h.rel_path}:{f's{h.sheet}:{h.row_start}-{h.row_end}' if h.sheet else f'p{h.page}' if h.page else f'{h.start_line}-{h.end_line}'}  | {tail}{proj}{flag}")
    return "\n".join(lines)
