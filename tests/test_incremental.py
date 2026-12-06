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
