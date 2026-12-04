from memdex import store
from memdex.search import Hit, as_context, as_rules_text, as_table, build_where, search


def test_build_where():
    assert build_where() == {"$and": [{"superseded": False}, {"collection": {"$ne": "archive"}}]}
    assert build_where(project="P1") == {"$and": [{"project": "P1"}, {"superseded": False}, {"collection": {"$ne": "archive"}}]}
    assert build_where(collection="archive") == {"$and": [{"collection": "archive"}, {"superseded": False}]}
    assert build_where(include_superseded=True) is None
    assert build_where(collection="rules", include_superseded=True) == {"collection": "rules"}
    assert build_where(collection="rules", project="P1") == {"$and": [{"collection": "rules"}, {"project": "P1"}, {"superseded": False}]}


def _seed(tmp_path, emb):
    client = store.open_client(tmp_path / ".index")
    coll = store.reset_collection(client)
    docs = {
        "a": ("alpha beta gamma rollback capture", {"collection": "rules", "project": "P1", "superseded": False, "rel_path": "CLAUDE.md", "heading_path": "CLAUDE.md > 1.3", "start_line": 1, "end_line": 3, "path": "x/CLAUDE.md"}),
        "b": ("delta epsilon zeta budget travel", {"collection": "references", "project": "P2", "superseded": False, "rel_path": "trip.md", "heading_path": "trip.md > plan", "start_line": 5, "end_line": 9, "path": "x/trip.md"}),
        "c": ("alpha beta old superseded text", {"collection": "rules", "project": "P1", "superseded": True, "rel_path": "OLD.md", "heading_path": "OLD.md > x", "start_line": 1, "end_line": 1, "path": "x/OLD.md"}),
    }
    coll.add(ids=list(docs), documents=[d for d, _ in docs.values()], metadatas=[m for _, m in docs.values()], embeddings=emb.embed([d for d, _ in docs.values()]))
    return coll


def test_search_ranks_filters_and_hides_superseded(tmp_path, fake_embedder):
    coll = _seed(tmp_path, fake_embedder)
    hits = search(fake_embedder, coll, "alpha beta gamma rollback capture", k=5)
    assert hits[0].rel_path == "CLAUDE.md" and hits[0].score > 0.99
    assert all(not h.superseded for h in hits)  # "c" hidden by default

    with_old = search(fake_embedder, coll, "alpha beta", k=5, include_superseded=True)
    assert {h.rel_path for h in with_old} == {"CLAUDE.md", "trip.md", "OLD.md"}

    only_p2 = search(fake_embedder, coll, "alpha beta", k=5, project="P2")
    assert [h.rel_path for h in only_p2] == ["trip.md"]

    only_rules = search(fake_embedder, coll, "budget travel", k=5, collection="rules")
    assert [h.rel_path for h in only_rules] == ["CLAUDE.md"]
    assert search(fake_embedder, coll, "   ", k=5) == []


def test_formatters():
    h = Hit(0.4321, "CLAUDE.md", "x/CLAUDE.md", "CLAUDE.md > PART 1 > 1.3", 10, 20, "rules", "P1", "CLAUDE.md > PART 1 > 1.3\n\nbody", "2026-08-11", False, "0:CLAUDE.md#0")
    ctx = as_context([h], "q?")
    # heading_path already begins with rel_path, so the file name is printed once, not twice (2026-10-20)
    assert "## MemDex results for: q?" in ctx and "### 1. CLAUDE.md > PART 1 > 1.3" in ctx and "lines 10-20" in ctx and "project P1" in ctx
    assert "CLAUDE.md > CLAUDE.md" not in ctx
    assert "no results" in as_context([], "q?")
    # h.text opens with the heading path (as every ingested chunk does), so the header is the score alone
    rules_text = as_rules_text([h], "q?")
    assert "Rules from MemDex" in rules_text and "--- score 0.43 ---" in rules_text
    assert rules_text.count("CLAUDE.md > PART 1 > 1.3") == 1  # cited once, not twice
    # a hit whose body does NOT carry the path still gets a citation, printed in full
    bare = Hit(0.4321, "CLAUDE.md", "x/CLAUDE.md", "CLAUDE.md > PART 1 > 1.3", 10, 20, "rules", "P1", "body", "2026-08-11", False, "0:CLAUDE.md#0")
    assert "--- CLAUDE.md > PART 1 > 1.3 (score 0.43) ---" in as_rules_text([bare], "q?")
    assert as_table([h]).startswith("1. 0.432  rules      CLAUDE.md:10-20  | 1.3 (P1)")


def test_pdf_hits_carry_the_page_and_print_it():
    pdf = Hit(0.5, "REF/x.pdf", "x/REF/x.pdf", "REF/x.pdf > page 2 of 3", 5, 9, "references", "", "REF/x.pdf > page 2 of 3\n\nbody", "", False, "0:REF/x.pdf#1", page=2)
    md = Hit(0.5, "a.md", "x/a.md", "a.md > H", 5, 9, "references", "", "body", "", False, "0:a.md#0")
    assert pdf.page == 2 and md.page == 0 and pdf.as_dict()["page"] == 2
    assert "REF/x.pdf:p2  |" in as_table([pdf]) and "a.md:5-9  |" in as_table([md])
    assert "page 2" in as_context([pdf], "q") and "lines 5-9" not in as_context([pdf], "q")
    assert "lines 5-9" in as_context([md], "q") and "page" not in as_context([md], "q").split("\n")[3]


def test_search_reads_page_from_metadata_and_defaults_to_zero(tmp_path, fake_embedder):
    client = store.open_client(tmp_path / ".index")
    coll = store.reset_collection(client)
    base = {"collection": "references", "project": "", "superseded": False, "start_line": 1, "end_line": 2}
    coll.add(
        ids=["p", "m"],
        documents=["tide tables posted by the dock", "ferry leaves at nine"],
        metadatas=[{**base, "rel_path": "x.pdf", "heading_path": "x.pdf > page 3 of 4", "path": "x.pdf", "page": 3},
                   {**base, "rel_path": "n.md", "heading_path": "n.md > H", "path": "n.md"}],
        embeddings=fake_embedder.embed(["tide tables posted by the dock", "ferry leaves at nine"]),
    )
    hits = {h.rel_path: h for h in search(fake_embedder, coll, "tide tables posted by the dock", k=5)}
    assert hits["x.pdf"].page == 3 and hits["n.md"].page == 0


def test_archive_hidden_by_default_shown_by_flag_or_by_name(tmp_path, fake_embedder):
    """Runbook 3.3: the archive collection is excluded by default and opted into with a flag (or by naming it)."""
    client = store.open_client(tmp_path / ".index")
    coll = store.reset_collection(client)
    meta = {"project": "P", "superseded": False, "heading_path": "h", "start_line": 1, "end_line": 2}
    text = "weekly task list for the old week"
    coll.add(
        ids=["r", "a"], documents=[text, text], embeddings=fake_embedder.embed([text, text]),
        metadatas=[{**meta, "collection": "references", "rel_path": "ref.md", "path": "x/ref.md"},
                   {**meta, "collection": "archive", "rel_path": "ARCHIVED/w1.md", "path": "x/ARCHIVED/w1.md"}],
    )
    assert [h.rel_path for h in search(fake_embedder, coll, text, k=5)] == ["ref.md"]
    assert {h.rel_path for h in search(fake_embedder, coll, text, k=5, include_superseded=True)} == {"ref.md", "ARCHIVED/w1.md"}
    assert [h.rel_path for h in search(fake_embedder, coll, text, k=5, collection="archive")] == ["ARCHIVED/w1.md"]



def test_context_cites_each_hit_once():
    path = "CLAUDE.md > PART 1 > 1.3"
    h = Hit(0.4, "CLAUDE.md", "x/CLAUDE.md", path, 10, 20, "rules", "P1", path + "\n\nbody", "", False, "a")
    ctx = as_context([h], "q")
    assert ctx.count(path) == 1 and f"### 1. {path}\n" in ctx and "\n\nbody\n" in ctx


def test_context_keeps_the_citation_when_the_body_does_not_carry_it():
    path = "n.md > H"
    h = Hit(0.4, "n.md", "x/n.md", path, 1, 2, "rules", "", "body", "", False, "a")
    ctx = as_context([h], "q")
    assert f"### 1. {path}" in ctx and ctx.count(path) == 1 and "body" in ctx


def test_context_only_strips_a_whole_matching_first_line():
    # a stored path that is a PREFIX of a longer first line (stale index) must keep its body verbatim
    h = Hit(0.4, "a.md", "x/a.md", "a.md > H", 1, 2, "rules", "", "a.md > H2\n\nbody", "", False, "a")
    assert "a.md > H2\n\nbody" in as_context([h], "q")


def test_context_superseded_pdf_hit_is_cited_once():
    path = "REF/x.pdf > page 2 of 3"
    h = Hit(0.5, "REF/x.pdf", "x/REF/x.pdf", path, 5, 9, "references", "", path + "\n\nbody", "", True, "a", page=2)
    ctx = as_context([h], "q")
    assert f"### 1. {path} (SUPERSEDED)" in ctx and "page 2" in ctx and ctx.count(path) == 1


def test_rules_text_hook_format_is_pinned():
    # the hook's exact output, frozen when as_context stopped repeating the path (P1-05): it must not move with it
    a = Hit(0.4321, "CLAUDE.md", "x/CLAUDE.md", "CLAUDE.md > PART 1 > 1.3", 10, 20, "rules", "P1", "CLAUDE.md > PART 1 > 1.3\n\nbody one", "", False, "a")
    b = Hit(0.31, "n.md", "x/n.md", "n.md > H", 1, 2, "rules", "", "body two", "", False, "b")
    assert as_rules_text([a, b], "q") == "Rules from MemDex that may apply to this prompt (top 2):\n\n--- score 0.43 ---\nCLAUDE.md > PART 1 > 1.3\n\nbody one\n\n--- n.md > H (score 0.31) ---\nbody two"
