"""Incremental ingest (Milestone 3). The oracle throughout: an incrementally updated index must equal a
FULL rebuild of the same tree, compared by content (ids, text, metadata, embeddings) - never by eval numbers,
which are noisy (P1-04).

Fake embedder and tmp_path only: nothing here touches the real index, the model or the network.
"""

from __future__ import annotations

import sqlite3
import sys

import pytest

from fake_embedder import FakeEmbedder
from memdex import store
from memdex.config import load_config
from memdex.extract import PdfSupportMissing
from memdex import ingest as ingest_module
from memdex.ingest import run_ingest
from pdf_fixtures import good, locked_pdf, text_pdf


class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        super().__init__()
        self.texts: list[str] = []

    def embed(self, texts):
        self.texts.extend(texts)
        return super().embed(texts)


A = "# A\n\nIntro of a.\n\n## One\n\nalpha one body text.\n\n## Two\n\nalpha two body text.\n"
B = "# B\n\nIntro of b.\n\n## First\n\nbravo first body text.\n\n## Second\n\nbravo second body text.\n"
C = "# C\n\nIntro of c.\n\n## Only\n\ncharlie only body text.\n\n## Other\n\ncharlie other body text.\n"


def _corpus(tmp_path):
    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True, exist_ok=True)
    (docs / "a.md").write_text(A, encoding="utf-8")
    (docs / "b.md").write_text(B, encoding="utf-8")
    (docs / "sub" / "c.md").write_text(C, encoding="utf-8")
    return docs


def _cfg(tmp_path, docs, index="ix", source_extra="", types="[md]", max_chars=None, sources_yaml=None):
    """Absolute docs path, so two indexes of one tree have equal `path` and `source` metadata."""
    body = sources_yaml or f"  - path: {docs.as_posix()}\n    name: d\n    types: {types}\n{source_extra}"
    mc = f"max_chars: {max_chars}\n" if max_chars else ""
    p = tmp_path / f"{index}.yaml"
    p.write_text(f"index_dir: {index}\nmodel_dir: models\ndata_dir: data_{index}\n{mc}sources:\n{body}", encoding="utf-8")
    return load_config(p)


def _content(cfg):
    coll = store.get_collection(store.open_client(cfg.index_dir))
    got = coll.get(include=["documents", "metadatas", "embeddings"])
    return {
        i: (d, dict(m), tuple(round(float(x), 6) for x in e))
        for i, d, m, e in zip(got["ids"], got["documents"], got["metadatas"], got["embeddings"])
    }


def _build(cfg, emb=None, **kw):
    emb = emb or CountingEmbedder()
    return run_ingest(cfg, emb, store.open_client(cfg.index_dir), **kw), emb


def _fresh(tmp_path, docs, name, **kw):
    cfg = _cfg(tmp_path, docs, index=name, **kw)
    _build(cfg, full=True)
    return _content(cfg)


def test_second_ingest_with_nothing_changed_embeds_nothing(tmp_path):
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    report, emb = _build(cfg)
    assert report.mode == "incremental"
    assert report.chunks_embedded == 0 and emb.texts == []
    assert report.files_unchanged == 3 and report.files == 3


def test_editing_one_section_reembeds_only_that_chunk(tmp_path):
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    before = _content(cfg)
    (docs / "b.md").write_text(B.replace("bravo second body text.", "bravo second body CHANGED."), encoding="utf-8")
    report, emb = _build(cfg)
    assert len(emb.texts) == 1 and "CHANGED" in emb.texts[0]
    after = _content(cfg)
    other = {i for i in before if not i.startswith("0:b.md#")}
    assert {i: after[i] for i in other} == {i: before[i] for i in other}


def test_incremental_equals_full_rebuild_after_each_edit(tmp_path):
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)

    def check(n, **kw):
        report, emb = _build(cfg)
        assert _content(cfg) == _fresh(tmp_path, docs, f"fresh{n}", **kw), f"step {n} diverged from a full rebuild"
        return report

    (docs / "a.md").write_text(A.replace("alpha one body text.", "alpha one EDITED."), encoding="utf-8")
    check(1)
    (docs / "a.md").write_text("## Zero\n\nnew section on top.\n\n" + A, encoding="utf-8")  # shifts every ordinal
    check(2)
    (docs / "b.md").write_text("# B\n\nIntro of b only.\n", encoding="utf-8")  # fewer chunks
    check(3)
    (docs / "sub" / "c.md").unlink()
    check(4)
    (docs / "d.md").write_text("# D\n\ndelta text.\n", encoding="utf-8")
    check(5)
    (docs / "sub" / "c.md").write_text(C, encoding="utf-8")
    _build(cfg)
    exc = '    exclude: ["sub/**"]\n'
    cfg = _cfg(tmp_path, docs, source_extra=exc)
    _build(cfg)
    assert _content(cfg) == _fresh(tmp_path, docs, "fresh6", source_extra=exc)
    (docs / "a.md").rename(docs / "a2.md")
    _build(cfg)
    assert _content(cfg) == _fresh(tmp_path, docs, "fresh7", source_extra=exc)
    rule = exc + '    collections:\n      - { match: "b.md", collection: rules }\n'
    cfg = _cfg(tmp_path, docs, source_extra=rule)
    report, emb = _build(cfg)
    assert report.mode == "incremental" and report.chunks_embedded == 0 and emb.texts == []  # metadata only
    assert report.chunks_updated > 0
    assert _content(cfg) == _fresh(tmp_path, docs, "fresh8", source_extra=rule)


def test_deleted_file_is_purged(tmp_path):
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    (docs / "sub" / "c.md").unlink()
    report, _ = _build(cfg)
    assert {r["rel_path"]: r["why"] for r in report.purged} == {"sub/c.md": "deleted"}
    assert not [i for i in _content(cfg) if "sub/c.md" in i]


def test_newly_excluded_file_is_purged(tmp_path):
    docs = _corpus(tmp_path)
    (docs / "AgentLoops").mkdir()
    (docs / "AgentLoops" / "log.md").write_text("# Log\n\nloop noise.\n", encoding="utf-8")
    _build(_cfg(tmp_path, docs))
    cfg = _cfg(tmp_path, docs, source_extra='    exclude: ["AgentLoops/**"]\n')
    report, _ = _build(cfg)
    assert {r["rel_path"]: r["why"] for r in report.purged} == {"AgentLoops/log.md": "excluded"}
    assert not [i for i in _content(cfg) if "AgentLoops" in i]


def test_settings_change_forces_full_rebuild(tmp_path):
    docs = _corpus(tmp_path)
    _build(_cfg(tmp_path, docs, max_chars=700))
    report, emb = _build(_cfg(tmp_path, docs, max_chars=400))
    assert report.mode == "full" and "max_chars" in report.reason


def test_index_without_manifest_is_rebuilt_in_full(tmp_path):
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    coll = store.get_collection(store.open_client(cfg.index_dir))
    coll.modify(metadata={store.MANIFEST_KEY: ""})
    report, _ = _build(cfg)
    assert report.mode == "full" and "no manifest" in report.reason


def test_full_flag_rebuilds_and_resets_tombstone_count(tmp_path):
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    (docs / "sub" / "c.md").unlink()
    report, _ = _build(cfg)
    coll = store.get_collection(store.open_client(cfg.index_dir))
    assert store.read_manifest(coll)["deletes_since_full"] == report.chunks_deleted > 0
    report, _ = _build(cfg, full=True)
    assert report.mode == "full" and report.reason == "--full"
    coll = store.get_collection(store.open_client(cfg.index_dir))
    assert store.read_manifest(coll)["deletes_since_full"] == 0


def test_incremental_never_recreates_the_collection(tmp_path):
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    before = store.get_collection(store.open_client(cfg.index_dir)).id
    (docs / "a.md").write_text(A.replace("alpha one", "alpha uno"), encoding="utf-8")
    _build(cfg)
    assert store.get_collection(store.open_client(cfg.index_dir)).id == before


def test_source_shift_keeps_every_chunk(tmp_path):
    docs = _corpus(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / "z.md").write_text("# Z\n\nzulu text.\n", encoding="utf-8")
    one = f"  - path: {docs.as_posix()}\n    name: d\n    types: [md]\n"
    two = f"  - path: {other.as_posix()}\n    name: o\n    types: [md]\n" + one
    cfg = _cfg(tmp_path, docs, sources_yaml=one)
    _build(cfg)
    cfg = _cfg(tmp_path, docs, sources_yaml=two)
    _build(cfg)
    fresh = _cfg(tmp_path, docs, index="freshshift", sources_yaml=two)
    _build(fresh, full=True)
    assert _content(cfg) == _content(fresh)


def test_crash_mid_write_self_heals(tmp_path, monkeypatch):
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    client = store.open_client(cfg.index_dir)
    calls = {"n": 0}

    class Boom:
        def __init__(self, coll):
            self._c = coll

        def __getattr__(self, name):
            return getattr(self._c, name)

        def upsert(self, **kw):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("disk full")
            return self._c.upsert(**kw)

        def add(self, **kw):  # the pre-M3 writer; keeps this test meaningful on the old tree
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("disk full")
            return self._c.add(**kw)

    real_reset = store.reset_collection
    monkeypatch.setattr(store, "reset_collection", lambda c: Boom(real_reset(c)))
    monkeypatch.setattr("memdex.ingest.BATCH", 2)
    with pytest.raises(RuntimeError):
        run_ingest(cfg, CountingEmbedder(), client)
    monkeypatch.undo()
    report, _ = _build(cfg)
    assert report.mode == "full"  # the manifest is written last, so a crashed build is rebuilt
    assert _content(cfg) == _fresh(tmp_path, docs, "freshcrash")


def test_unreadable_file_is_purged_like_a_full_rebuild(tmp_path):
    docs = _corpus(tmp_path)
    (docs / "p.pdf").write_bytes(text_pdf([good("alpha")]))
    cfg = _cfg(tmp_path, docs, types="[md, pdf]")
    _build(cfg)
    assert [i for i in _content(cfg) if "p.pdf" in i]
    (docs / "p.pdf").write_bytes(locked_pdf("pw"))
    report, _ = _build(cfg)
    assert {r["rel_path"]: r["why"] for r in report.purged} == {"p.pdf": "unreadable"}
    assert not [i for i in _content(cfg) if "p.pdf" in i]
    assert _content(cfg) == _fresh(tmp_path, docs, "freshpdf", types="[md, pdf]")


def test_missing_pymupdf_fails_before_any_purge(tmp_path, monkeypatch):
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    before = _content(cfg)
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    with pytest.raises(PdfSupportMissing):
        _build(_cfg(tmp_path, docs, types="[md, pdf]"))
    assert _content(cfg) == before


def test_report_totals_match_the_store(tmp_path):
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    (docs / "b.md").write_text(B.replace("bravo first", "bravo 1st"), encoding="utf-8")
    report, _ = _build(cfg)
    s = store.summarize(store.get_collection(store.open_client(cfg.index_dir)))
    assert (report.files, report.chunks) == (s["files"], s["chunks"])
    assert dict(report.by_collection) == s["by_collection"] and dict(report.by_project) == s["by_project"]


def test_turning_pdf_on_does_not_force_a_full_rebuild(tmp_path):
    docs = _corpus(tmp_path)
    _build(_cfg(tmp_path, docs))
    (docs / "p.pdf").write_bytes(text_pdf([good("alpha")]))
    report, emb = _build(_cfg(tmp_path, docs, types="[md, pdf]"))
    assert report.mode == "incremental"
    assert report.files_new == 1 and report.chunks_embedded == len(emb.texts) > 0


def _snapshot(cfg):
    con = sqlite3.connect(f"file:{(cfg.index_dir / 'chroma.sqlite3').as_posix()}?mode=ro", uri=True)
    n = (con.execute("select count(*) from embeddings").fetchone()[0], con.execute("select count(*) from embedding_metadata").fetchone()[0])
    con.close()
    coll = store.get_collection(store.open_client(cfg.index_dir))
    return n, store.vector_segment_folders(cfg.index_dir), store.read_manifest(coll)


def test_status_predicts_what_ingest_then_does(tmp_path, monkeypatch):
    monkeypatch.setattr("memdex.embedder.Embedder", FakeEmbedder)  # status reads Embedder.MODEL_ID at call time
    docs = _corpus(tmp_path)
    (docs / "AgentLoops").mkdir()
    (docs / "AgentLoops" / "log.md").write_text("# Log\n\nnoise.\n", encoding="utf-8")
    _build(_cfg(tmp_path, docs))
    cfg = _cfg(tmp_path, docs, source_extra='    exclude: ["AgentLoops/**"]\n')
    (docs / "a.md").write_text(A.replace("alpha one", "alpha uno"), encoding="utf-8")
    (docs / "sub" / "c.md").unlink()
    (docs / "n.md").write_text("# N\n\nnew file.\n", encoding="utf-8")
    coll = store.get_collection(store.open_client(cfg.index_dir))
    st = ingest_module.index_status(cfg, coll)
    report, _ = _build(cfg)
    assert st["mode"] == "incremental"
    assert st["files"]["changed"] == ["a.md"] and st["files"]["new"] == ["n.md"]
    assert st["files"]["deleted"] == ["sub/c.md"] and st["files"]["excluded"] == ["AgentLoops/log.md"]
    assert sorted(r["rel_path"] for r in report.purged) == sorted(st["files"]["deleted"] + st["files"]["excluded"])
    assert (report.files_new, report.files_changed) == (1, 1)


def test_status_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr("memdex.embedder.Embedder", FakeEmbedder)
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    (docs / "a.md").write_text(A.replace("alpha one", "alpha uno"), encoding="utf-8")
    before = _snapshot(cfg)
    ingest_module.index_status(cfg, store.get_collection(store.open_client(cfg.index_dir)))
    assert _snapshot(cfg) == before


class _OtherEmbedder(CountingEmbedder):
    MODEL_ID = "some-other-model/16"


def _use(monkeypatch, key):
    """Make exactly one manifest input differ from what the index was built with; return the embedder to use."""
    if key == "code":
        monkeypatch.setattr(ingest_module, "_code_hash", lambda: "0" * 16)
    elif key == "schema":
        monkeypatch.setattr(ingest_module, "INDEX_SCHEMA", ingest_module.INDEX_SCHEMA + 1)
    return _OtherEmbedder if key == "embedder" else CountingEmbedder


@pytest.mark.parametrize("key", ["embedder", "code", "schema"])
def test_every_manifest_key_forces_a_full_rebuild_and_status_says_so(tmp_path, monkeypatch, key):
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    emb_cls = _use(monkeypatch, key)
    monkeypatch.setattr("memdex.embedder.Embedder", emb_cls)  # status reads Embedder.MODEL_ID; run_ingest reads the instance's
    coll = store.get_collection(store.open_client(cfg.index_dir))
    st = ingest_module.index_status(cfg, coll)
    assert st["mode"] == "full" and key in st["full_reason"]
    report, _ = _build(cfg, emb_cls())
    assert report.mode == "full" and key in report.reason


def test_code_hash_ignores_line_endings(tmp_path, monkeypatch):
    """ASOH's tree flips between LF and CRLF; a flip with no code change must not cause a full rebuild."""
    import types

    from memdex import chunker, extract

    def copy(mod, crlf):
        raw = open(mod.__file__, "rb").read().replace(b"\r\n", b"\n")
        out = tmp_path / ("crlf" if crlf else "lf") / (mod.__name__.split(".")[-1] + ".py")
        out.parent.mkdir(exist_ok=True)
        out.write_bytes(raw.replace(b"\n", b"\r\n") if crlf else raw)
        return types.SimpleNamespace(__file__=str(out))

    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    monkeypatch.setattr(ingest_module, "chunker", copy(chunker, False))
    monkeypatch.setattr(ingest_module, "extract", copy(extract, False))
    lf_hash = ingest_module._code_hash()
    _build(cfg)
    monkeypatch.setattr(ingest_module, "chunker", copy(chunker, True))
    monkeypatch.setattr(ingest_module, "extract", copy(extract, True))
    assert ingest_module._code_hash() == lf_hash
    report, emb = _build(cfg)
    assert report.mode == "incremental" and emb.texts == []
    changed = tmp_path / "lf" / "chunker.py"
    changed.write_bytes(changed.read_bytes() + b"# real change\n")
    monkeypatch.setattr(ingest_module, "chunker", types.SimpleNamespace(__file__=str(changed)))
    assert ingest_module._code_hash() != lf_hash


def test_a_change_to_the_word_reader_changes_the_code_hash_and_forces_a_full_rebuild(tmp_path, monkeypatch):
    """Word chunks carry no extractor stamp (ASOH's D12), so the code hash is the only thing that re-reads a .docx."""
    import types

    from memdex import extract_docx

    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    before = ingest_module._code_hash()
    changed = tmp_path / "extract_docx.py"
    changed.write_bytes(open(extract_docx.__file__, "rb").read() + b"# real change\n")
    monkeypatch.setattr(ingest_module, "extract_docx", types.SimpleNamespace(__file__=str(changed)))
    assert ingest_module._code_hash() != before
    coll = store.get_collection(store.open_client(cfg.index_dir))
    st = ingest_module.index_status(cfg, coll)
    assert st["mode"] == "full" and "code" in st["full_reason"]


def test_crash_mid_incremental_update_self_heals(tmp_path, monkeypatch):
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    # a longer intro: its text changes, and the later chunks keep their text but move lines (metadata-only updates)
    (docs / "a.md").write_text(A.replace("Intro of a.", "Intro of a.\n\nA second intro paragraph.\n\nAnd a third."), encoding="utf-8")
    seen = {"update": 0}

    class Boom:
        def __init__(self, coll):
            self._c = coll

        def __getattr__(self, name):
            return getattr(self._c, name)

        def update(self, **kw):
            seen["update"] += 1
            raise RuntimeError("disk full")

    real_get = store.get_collection
    monkeypatch.setattr(store, "get_collection", lambda c: Boom(real_get(c)))
    with pytest.raises(RuntimeError):
        run_ingest(cfg, CountingEmbedder(), store.open_client(cfg.index_dir))
    monkeypatch.undo()
    assert seen["update"] == 1  # the fault really fired, after the upserts and before the manifest
    report, _ = _build(cfg)
    assert report.mode == "incremental" and report.files_changed == 1
    assert _content(cfg) == _fresh(tmp_path, docs, "freshcrashinc")


def test_embedder_id_names_the_chromadb_version():
    """N3: chromadb computes the vectors, so a pin upgrade must change the manifest's embedder key (a full rebuild)."""
    from importlib.metadata import version

    from memdex import embedder as embedder_module

    assert embedder_module.Embedder.MODEL_ID.endswith("/chromadb-" + version("chromadb")), embedder_module.Embedder.MODEL_ID
    assert embedder_module.MODEL_ID.startswith(embedder_module.MODEL_NAME + "/" + str(embedder_module.DIMENSIONS))


# ---- P1-16: a re-embedded chunk is written delete-then-upsert, never upserted onto an existing id ------------
# Chroma 1.5.9 applies an upsert of an existing id as an in-place HNSW update that rewires the neighbours' links;
# the unpersisted tail is replayed in a random order on every open, so chunks become unreachable at any ef
# (P1-04 DEBUG r4, 45_debug_r4.md). Content tests cannot see it: the stored content is right, the graph is not.
# So these tests pin the WRITE ORDER, which is what decides the graph (G-023 item 1, ASOH 2026-12-07).

PREPEND = "## Zero\n\nnew section on top.\n\n"  # every later ordinal of a.md gets new text under its old id


def _make_edit(cfg, docs, how):
    if how == "edit_one":  # one section's text changes, nothing moves
        (docs / "b.md").write_text(B.replace("bravo second body text.", "bravo second body CHANGED."), encoding="utf-8")
    elif how == "prepend":
        (docs / "a.md").write_text(PREPEND + A, encoding="utf-8")
    elif how == "stale_keys":  # same text, but the stored row has a key the new metadata lacks (update() would keep it)
        coll = store.get_collection(store.open_client(cfg.index_dir))
        meta = coll.get(ids=["0:a.md#2"], include=["metadatas"])["metadatas"][0]
        coll.update(ids=["0:a.md#2"], metadatas=[{**meta, "legacy": 1}])
        (docs / "a.md").write_text(A.replace("Intro of a.", "Intro of a, edited."), encoding="utf-8")


class _Recorder:
    """Wraps the collection `run_ingest` gets, logging every write in order; `hooks` may run before a call."""

    def __init__(self, coll, trace, hooks=None):
        self._c, self._trace, self._hooks = coll, trace, hooks or {}

    def __getattr__(self, name):
        return getattr(self._c, name)

    def _call(self, op, **kw):
        if op in self._hooks:
            self._hooks[op](kw)
        self._trace.append((op, tuple(kw.get("ids") or ())))
        return getattr(self._c, op)(**kw)

    def delete(self, **kw):
        return self._call("delete", **kw)

    def upsert(self, **kw):
        return self._call("upsert", **kw)

    def update(self, **kw):
        return self._call("update", **kw)

    def add(self, **kw):
        return self._call("add", **kw)


@pytest.mark.parametrize("how", ["edit_one", "prepend", "stale_keys"])
def test_incremental_ingest_never_upserts_a_vector_onto_an_existing_id(tmp_path, monkeypatch, how):
    """The regression test for P1-04 DEBUG r4 section 9, on this file's corpus: it fails on the in-place writer."""
    from chromadb.api.models.Collection import Collection

    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    _make_edit(cfg, docs, how)
    in_place: list[str] = []

    def spy(orig):
        def write(self, *args, **kw):
            ids = kw["ids"] if "ids" in kw else args[0]
            if kw.get("embeddings") is not None or len(args) > 1:
                in_place.extend(self.get(ids=list(ids), include=[])["ids"])  # ids that exist BEFORE this write
            return orig(self, *args, **kw)
        return write

    for name in ("upsert", "add", "update"):  # update() with embeddings would be the same in-place write
        monkeypatch.setattr(Collection, name, spy(getattr(Collection, name)))
    report, _ = _build(cfg)
    assert report.mode == "incremental" and report.chunks_embedded >= 1, "the edit must re-embed, or this proves nothing"
    assert in_place == [], f"vector written onto existing ids (in-place HNSW update): {in_place}"
    monkeypatch.undo()
    assert _content(cfg) == _fresh(tmp_path, docs, f"fresh_{how}")


def test_a_stale_key_chunk_is_deleted_once_in_its_batch_delete_just_before_the_upsert(tmp_path, monkeypatch):
    """P1-16 F1: the stale-key chunk is re-embedded like any other, not deleted early (a wider gap, counted twice)."""
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    _make_edit(cfg, docs, "stale_keys")
    trace: list[tuple] = []
    real_get = store.get_collection
    monkeypatch.setattr(store, "get_collection", lambda c: _Recorder(real_get(c), trace))
    report = run_ingest(cfg, CountingEmbedder(), store.open_client(cfg.index_dir))
    sid = "0:a.md#2"
    deletes = [k for k, (op, ids) in enumerate(trace) if op == "delete" and sid in ids]
    ups = [k for k, (op, ids) in enumerate(trace) if op == "upsert" and sid in ids]
    assert len(deletes) == 1 and len(ups) == 1, trace
    assert deletes[0] == ups[0] - 1, trace  # the delete is the call right before the upsert that carries it
    assert report.chunks_deleted == 0 and report.chunks_replaced == 2, report  # #0 (text) and #2 (stale key)


def test_each_batch_is_embedded_then_its_existing_ids_deleted_then_upserted(tmp_path, monkeypatch):
    """The delete->upsert gap is exactly one call: embed first, delete only the batch's existing ids, upsert at once."""
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    stored = set(_content(cfg))
    (docs / "a.md").write_text(PREPEND + A, encoding="utf-8")
    trace: list[tuple] = []

    class Traced(CountingEmbedder):
        def embed(self, texts):
            trace.append(("embed", ()))
            return super().embed(texts)

    real_get = store.get_collection
    monkeypatch.setattr(store, "get_collection", lambda c: _Recorder(real_get(c), trace))
    monkeypatch.setattr(ingest_module, "BATCH", 2)
    report = run_ingest(cfg, Traced(), store.open_client(cfg.index_dir))
    ups = [k for k, (op, _) in enumerate(trace) if op == "upsert"]
    assert len(ups) >= 2
    for k in ups:
        existing = tuple(i for i in trace[k][1] if i in stored)
        if existing:
            assert trace[k - 1] == ("delete", existing), trace
            assert trace[k - 2][0] == "embed", trace
        else:
            assert trace[k - 1][0] == "embed", trace
    assert not [op for op, _ in trace if op == "add"]
    assert report.chunks_replaced == 3  # a.md's three old ordinals, in two batches


def test_a_search_inside_the_delete_upsert_gap_misses_only_that_batch(tmp_path, monkeypatch):
    """ASOH's point 1 (G-023): a search that runs between a batch's delete and its upsert misses that batch's
    re-embedded chunks and nothing else; once the upsert lands, every chunk is found again under the same id."""
    from memdex.search import search

    monkeypatch.setattr("memdex.embedder.Embedder", FakeEmbedder)
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    before = set(_content(cfg))
    (docs / "a.md").write_text(PREPEND + A, encoding="utf-8")
    gaps: list[tuple] = []

    def look(kw):  # runs after this batch's delete and before its upsert, from a handle of its own
        coll = real_get(store.open_client(cfg.index_dir))
        visible = set(coll.get(include=[])["ids"])
        b_top = [h.rel_path for h in search(FakeEmbedder(), coll, "bravo first body text.", k=1)]
        gaps.append((set(kw["ids"]), before - visible, b_top))

    real_get = store.get_collection
    monkeypatch.setattr(store, "get_collection", lambda c: _Recorder(real_get(c), [], {"upsert": look}))
    monkeypatch.setattr(ingest_module, "BATCH", 2)
    run_ingest(cfg, CountingEmbedder(), store.open_client(cfg.index_dir))
    assert len(gaps) == 2
    for batch, missing, b_top in gaps:
        assert missing <= batch and len(missing) <= 2, (batch, missing)  # only this batch, at most BATCH chunks
        assert b_top == ["b.md"], "a search in the gap still answers from the other files"
    assert any(missing for _, missing, _ in gaps), "the gap must really have been observed"
    monkeypatch.undo()
    after = _content(cfg)
    assert before <= set(after)
    coll = store.get_collection(store.open_client(cfg.index_dir))
    for cid, (text, _, _) in after.items():
        if cid.startswith("0:a.md#"):
            got = coll.query(query_embeddings=FakeEmbedder().embed([text]), n_results=1, include=[])["ids"][0]
            assert got == [cid], (cid, got)


@pytest.mark.parametrize("crash_at", [1, 2])
def test_crash_between_delete_and_upsert_leaves_the_file_to_be_reingested(tmp_path, monkeypatch, crash_at):
    """ASOH's point 2 (G-023): a crash after a batch's delete and before its upsert must not leave the file marked
    done. There is no separate "file done" record: `_intact` needs every id key#0..n-1 with the new fingerprint,
    and a missing id fails it, so `status` lists the file and the next ingest re-ingests it."""
    monkeypatch.setattr("memdex.embedder.Embedder", FakeEmbedder)
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    (docs / "a.md").write_text(PREPEND + A, encoding="utf-8")
    trace: list[tuple] = []
    n = {"upsert": 0}

    def boom(kw):
        n["upsert"] += 1
        if n["upsert"] == crash_at:
            raise RuntimeError("killed between the delete and the upsert")

    real_get = store.get_collection
    with monkeypatch.context() as m:
        m.setattr(store, "get_collection", lambda c: _Recorder(real_get(c), trace, {"upsert": boom}))
        m.setattr(ingest_module, "BATCH", 2)
        with pytest.raises(RuntimeError, match="killed"):
            run_ingest(cfg, CountingEmbedder(), store.open_client(cfg.index_dir))
    assert trace and trace[-1][0] == "delete" and trace[-1][1], f"the crash must land inside the gap: {trace}"
    deleted = trace[-1][1]
    assert not set(deleted) & set(_content(cfg)), "the deleted ids are really gone"
    st = ingest_module.index_status(cfg, store.get_collection(store.open_client(cfg.index_dir)))
    assert st["mode"] == "incremental"
    assert "a.md" in st["files"]["changed"] + st["files"]["new"], st["files"]
    report, _ = _build(cfg)
    assert report.mode == "incremental" and report.files_changed + report.files_new == 1 and report.files_unchanged == 2
    assert _content(cfg) == _fresh(tmp_path, docs, f"freshgap{crash_at}")


def test_an_embedding_error_deletes_nothing(tmp_path, monkeypatch):
    """Embed before delete: if the model fails, no chunk has been taken out of the index."""
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    _build(cfg)
    before = _content(cfg)
    (docs / "a.md").write_text(PREPEND + A, encoding="utf-8")

    class Fails(CountingEmbedder):
        def embed(self, texts):
            raise RuntimeError("model crashed")

    monkeypatch.setattr(ingest_module, "BATCH", 2)
    with pytest.raises(RuntimeError, match="model crashed"):
        run_ingest(cfg, Fails(), store.open_client(cfg.index_dir))
    assert _content(cfg) == before


def test_replaced_chunks_count_as_tombstones_and_a_full_build_deletes_nothing(tmp_path, monkeypatch):
    from chromadb.api.models.Collection import Collection

    deletes: list = []
    orig = Collection.delete

    def spy(self, *args, **kw):
        deletes.append(kw.get("ids"))
        return orig(self, *args, **kw)

    monkeypatch.setattr(Collection, "delete", spy)
    docs = _corpus(tmp_path)
    cfg = _cfg(tmp_path, docs)
    report, _ = _build(cfg)
    assert report.mode == "full" and report.chunks_replaced == 0 and deletes == []
    (docs / "a.md").write_text(PREPEND + A, encoding="utf-8")  # 3 old ordinals get new text, 1 new id
    (docs / "b.md").write_text("# B\n\nIntro of b only.\n", encoding="utf-8")  # #0 new text, #1 and #2 leave
    report, _ = _build(cfg)
    assert (report.chunks_replaced, report.chunks_deleted, report.chunks_embedded) == (4, 2, 5)
    coll = store.get_collection(store.open_client(cfg.index_dir))
    assert store.read_manifest(coll)["deletes_since_full"] == 6
