"""P2-05: `ingest --code`. The oracle is the docs one: after any change, an incrementally updated code store equals
a FULL build of the same tree, by content (ids, text, metadata, vectors). On top of it the P1-16 write rule
(delete-then-upsert, never an upsert onto an existing id) and the automatic full rebuild past 25% tombstones.

Fake embedder and tmp_path only: nothing here touches the real index, the model or the network.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from fake_embedder import FakeEmbedder
from memdex import ingest as ingest_module
from memdex import store
from memdex.codechunk import UNIT_KINDS
from memdex.config import MAX_CODE_BYTES, ConfigError, load_config
from memdex.ingest import (
    NothingToIngest,
    code_index_status,
    code_manifest_for,
    plan_code_ingest,
    plan_ingest,
    run_code_ingest,
    run_ingest,
)


@pytest.fixture(autouse=True)
def _fake_model(monkeypatch):
    monkeypatch.setattr("memdex.embedder.Embedder", FakeEmbedder)  # code_index_status reads Embedder.MODEL_ID


class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        super().__init__()
        self.texts: list[str] = []

    def embed(self, texts):
        self.texts.extend(texts)
        return super().embed(texts)


MOD = ('"""Module doc."""\nimport os\n\nLIMIT = 3\n\n\ndef alpha(x):\n    """Alpha doc."""\n    return x + 1\n\n\n'
       'class Box:\n    """A box."""\n\n    size = 2\n\n    def open(self):\n        return "open"\n\n'
       '    def close(self):\n        return "closed"\n\n\ndef beta(y):\n    total = 0\n'
       + "".join(f"    total += y * {i}  # step {i} of the long loop body\n" for i in range(40))
       + "    return total\n")  # beta is about 1,900 chars, so it spans several chunks: insert-above shifts ordinals
UTIL = "def util():\n    return 1\n"
MAIN = "from mod import alpha\n\n\ndef main():\n    return alpha(1)\n"


def _repo(root, name):
    r = root / name
    r.mkdir(parents=True, exist_ok=True)
    (r / "mod.py").write_text(MOD, encoding="utf-8")
    (r / "util.py").write_text(UTIL, encoding="utf-8")
    (r / "main.py").write_text(MAIN, encoding="utf-8")
    return r


def _ccfg(tmp_path, repos, index="c", with_code=True):
    """Absolute repo paths, so two stores of one tree have equal `path` and `source` metadata."""
    code = "".join(f"  - path: {r.as_posix()}\n    name: {r.name}\n    types: [py]\n" for r in repos)
    body = f"code:\n{code}" if with_code else ""
    p = tmp_path / f"{index}.yaml"
    p.write_text(f"index_dir: ix_{index}\ncode_index_dir: cix_{index}\nmodel_dir: models\ndata_dir: data_{index}\nsources: []\n{body}",
                 encoding="utf-8")
    return load_config(p)


def _coll(cfg):
    return store.get_collection(store.open_client(cfg.code_index_dir), name=store.CODE_COLLECTION)


def _ccontent(cfg):
    got = _coll(cfg).get(include=["documents", "metadatas", "embeddings"])
    return {
        i: (d, dict(m), tuple(round(float(x), 6) for x in e))
        for i, d, m, e in zip(got["ids"], got["documents"], got["metadatas"], got["embeddings"])
    }


def _cbuild(cfg, emb=None, **kw):
    emb = emb or CountingEmbedder()
    return run_code_ingest(cfg, emb, store.open_client(cfg.code_index_dir), **kw), emb


def _cfresh(tmp_path, repos, name):
    cfg = _ccfg(tmp_path, repos, index=name)
    _cbuild(cfg, full=True)
    return _ccontent(cfg)


def _one_repo(tmp_path, name="r1"):
    repo = _repo(tmp_path, name)
    return repo, _ccfg(tmp_path, [repo])


def _edit(repo, how):
    if how == "edit_body":
        (repo / "mod.py").write_text(MOD.replace("return x + 1", "return x + 2"), encoding="utf-8")
    elif how == "insert_above":
        (repo / "mod.py").write_text(MOD.replace("def alpha(x):", "def gamma():\n    return 0\n\n\ndef alpha(x):"), encoding="utf-8")
    elif how == "delete_function":
        (repo / "mod.py").write_text(MOD.replace('def alpha(x):\n    """Alpha doc."""\n    return x + 1\n\n\n', ""), encoding="utf-8")
    elif how == "rename_function":
        (repo / "mod.py").write_text(MOD.replace("def beta(", "def bravo("), encoding="utf-8")
    elif how == "rename_file":
        (repo / "mod.py").rename(repo / "mod2.py")
    elif how == "delete_file":
        (repo / "util.py").unlink()
    elif how == "add_file":
        (repo / "new.py").write_text("def fresh():\n    return 'new'\n", encoding="utf-8")
    elif how == "syntax_error":
        (repo / "util.py").write_text("def broken(:\n", encoding="utf-8")
    else:
        raise AssertionError(how)


HOWS = ["edit_body", "insert_above", "delete_function", "rename_function", "rename_file", "delete_file", "add_file", "syntax_error"]


@pytest.mark.parametrize("how", HOWS)
def test_code_incremental_equals_full_rebuild(tmp_path, how):
    """The backlog's done criterion: after each kind of change the incremental store equals a fresh full build."""
    repo, cfg = _one_repo(tmp_path)
    _cbuild(cfg)
    _edit(repo, how)
    report, _ = _cbuild(cfg)
    assert report.mode == "incremental"
    assert _ccontent(cfg) == _cfresh(tmp_path, [repo], f"fresh_{how}")


def test_code_edit_body_reembeds_exactly_one_chunk(tmp_path):
    repo, cfg = _one_repo(tmp_path)
    _cbuild(cfg)
    _edit(repo, "edit_body")
    report, emb = _cbuild(cfg)
    assert report.chunks_embedded == 1 and report.chunks_replaced == 1 and report.chunks_deleted == 0, report
    assert len(emb.texts) == 1


def test_code_second_ingest_embeds_nothing(tmp_path):
    repo, cfg = _one_repo(tmp_path)
    _cbuild(cfg)
    report, emb = _cbuild(cfg)
    assert report.mode == "incremental" and report.chunks_embedded == 0 and report.chunks_updated == 0 and emb.texts == []
    assert report.files_unchanged == 3 and report.files == 3


def test_code_crlf_flip_alone_is_unchanged(tmp_path):
    """The file is read as text (universal newlines), so its content_hash is the one `show` will compute."""
    repo, cfg = _one_repo(tmp_path)
    _cbuild(cfg)
    (repo / "mod.py").write_bytes(MOD.replace("\n", "\r\n").encode("utf-8"))
    report, emb = _cbuild(cfg)
    assert report.chunks_embedded == 0 and report.chunks_updated == 0 and report.files_unchanged == 3, report
    assert emb.texts == []


@pytest.mark.parametrize("how", ["edit_body", "insert_above"])
def test_code_ingest_never_upserts_a_vector_onto_an_existing_id(tmp_path, monkeypatch, how):
    """P1-16 for code: a vector is never written onto an id that exists (Chroma applies that as an in-place HNSW update)."""
    from chromadb.api.models.Collection import Collection

    repo, cfg = _one_repo(tmp_path)
    _cbuild(cfg)
    _edit(repo, how)
    in_place: list[str] = []

    def spy(orig):
        def write(self, *args, **kw):
            ids = kw["ids"] if "ids" in kw else args[0]
            if kw.get("embeddings") is not None or len(args) > 1:
                in_place.extend(self.get(ids=list(ids), include=[])["ids"])
            return orig(self, *args, **kw)
        return write

    for name in ("upsert", "add", "update"):
        monkeypatch.setattr(Collection, name, spy(getattr(Collection, name)))
    report, _ = _cbuild(cfg)
    assert report.mode == "incremental" and report.chunks_embedded >= 1, "the edit must re-embed, or this proves nothing"
    assert in_place == [], f"vector written onto existing ids: {in_place}"
    monkeypatch.undo()
    assert _ccontent(cfg) == _cfresh(tmp_path, [repo], f"fresh_{how}")


class _Recorder:
    """Wraps the collection the ingest gets, logging every write in order; `hooks` may run before a call."""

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


def _record(monkeypatch, trace, hooks=None):
    real_get, real_reset = store.get_collection, store.reset_collection

    def wrap(coll):
        return None if coll is None else _Recorder(coll, trace, hooks)

    monkeypatch.setattr(store, "get_collection", lambda c, name=store.COLLECTION: wrap(real_get(c, name=name)))
    monkeypatch.setattr(store, "reset_collection", lambda c, name=store.COLLECTION: wrap(real_reset(c, name=name)))


def test_code_batches_are_embedded_then_deleted_then_upserted(tmp_path, monkeypatch):
    repo, cfg = _one_repo(tmp_path)
    _cbuild(cfg)
    stored = set(_ccontent(cfg))
    _edit(repo, "insert_above")
    trace: list[tuple] = []

    class Traced(CountingEmbedder):
        def embed(self, texts):
            trace.append(("embed", ()))
            return super().embed(texts)

    _record(monkeypatch, trace)
    monkeypatch.setattr(ingest_module, "BATCH", 2)
    report = run_code_ingest(cfg, Traced(), store.open_client(cfg.code_index_dir))
    ups = [k for k, (op, _) in enumerate(trace) if op == "upsert"]
    assert len(ups) >= 2
    replaced = 0
    for k in ups:
        existing = tuple(i for i in trace[k][1] if i in stored)
        replaced += len(existing)
        if existing:
            assert trace[k - 1] == ("delete", existing), trace
            assert trace[k - 2][0] == "embed", trace
        else:
            assert trace[k - 1][0] == "embed", trace
    assert not [op for op, _ in trace if op == "add"]
    assert replaced >= 1 and report.chunks_replaced == replaced


@pytest.mark.parametrize("crash_at", [1, 2])
def test_code_crash_between_delete_and_upsert_reingests_the_file(tmp_path, monkeypatch, crash_at):
    """A crash after a batch's delete and before its upsert leaves the file's ids incomplete: it reads as changed, then heals."""
    repo, cfg = _one_repo(tmp_path)
    _cbuild(cfg)
    _edit(repo, "insert_above")
    trace: list[tuple] = []
    n = {"upsert": 0}

    def boom(kw):
        n["upsert"] += 1
        if n["upsert"] == crash_at:
            raise RuntimeError("killed between the delete and the upsert")

    with monkeypatch.context() as m:
        real_get = store.get_collection
        m.setattr(store, "get_collection", lambda c, name=store.COLLECTION: _Recorder(real_get(c, name=name), trace, {"upsert": boom}))
        m.setattr(ingest_module, "BATCH", 2)
        with pytest.raises(RuntimeError, match="killed"):
            run_code_ingest(cfg, CountingEmbedder(), store.open_client(cfg.code_index_dir))
    assert trace and trace[-1][0] == "delete" and trace[-1][1], f"the crash must land inside the gap: {trace}"
    assert not set(trace[-1][1]) & set(_ccontent(cfg)), "the deleted ids are really gone"
    st = code_index_status(cfg, _coll(cfg))
    assert st["mode"] == "incremental"
    assert "mod.py" in "".join(st["files"]["changed"] + st["files"]["new"]), st["files"]
    report, _ = _cbuild(cfg)
    assert report.mode == "incremental" and report.files_changed + report.files_new == 1
    assert _ccontent(cfg) == _cfresh(tmp_path, [repo], f"freshgap{crash_at}")


def test_code_embedding_error_deletes_nothing(tmp_path):
    repo, cfg = _one_repo(tmp_path)
    _cbuild(cfg)
    before = _ccontent(cfg)
    _edit(repo, "insert_above")

    class Fails(CountingEmbedder):
        def embed(self, texts):
            raise RuntimeError("model crashed")

    with pytest.raises(RuntimeError, match="model crashed"):
        run_code_ingest(cfg, Fails(), store.open_client(cfg.code_index_dir))
    assert _ccontent(cfg).keys() == before.keys()
    assert {i: v[0] for i, v in _ccontent(cfg).items()} == {i: v[0] for i, v in before.items()}


def test_code_tombstones_counted_and_full_build_deletes_nothing(tmp_path, monkeypatch):
    repo, cfg = _one_repo(tmp_path)
    trace: list[tuple] = []
    _record(monkeypatch, trace)
    run_code_ingest(cfg, CountingEmbedder(), store.open_client(cfg.code_index_dir))
    assert not [op for op, _ in trace if op == "delete"], "a full build writes into a fresh collection: nothing to delete"
    assert store.read_manifest(_coll(cfg))["deletes_since_full"] == 0
    monkeypatch.undo()
    _edit(repo, "insert_above")
    report, _ = _cbuild(cfg)
    assert report.chunks_replaced >= 1
    assert store.read_manifest(_coll(cfg))["deletes_since_full"] == report.chunks_deleted + report.chunks_replaced


def _set_deletes(cfg, d):
    coll = _coll(cfg)
    store.write_manifest(coll, {**store.read_manifest(coll), "deletes_since_full": d})


def test_code_store_rebuilds_in_full_past_25_percent(tmp_path):
    """Exactly 25% stays incremental; one more is a full rebuild, predicted by `status` and then performed."""
    repo, cfg = _one_repo(tmp_path)
    _cbuild(cfg)
    n = _coll(cfg).count()
    _set_deletes(cfg, n // 4)
    assert plan_code_ingest(cfg, _coll(cfg), FakeEmbedder.MODEL_ID).full_reason == ""
    _set_deletes(cfg, n // 4 + 1)
    plan = plan_code_ingest(cfg, _coll(cfg), FakeEmbedder.MODEL_ID)
    assert plan.full_reason.startswith("tombstones: "), plan.full_reason
    st = code_index_status(cfg, _coll(cfg))
    assert st["mode"] == "full" and st["full_reason"].startswith("tombstones: ")
    report, _ = _cbuild(cfg)
    assert report.mode == "full" and report.reason.startswith("tombstones: ")
    assert store.read_manifest(_coll(cfg))["deletes_since_full"] == 0
    assert _ccontent(cfg) == _cfresh(tmp_path, [repo], "fresh_tomb")


def test_code_tombstones_accumulate_to_an_auto_rebuild(tmp_path):
    """The organic path: a function added at the top of every file shifts every ordinal, so one incremental run pushes
    the counter over 25% and the next run rebuilds by itself."""
    repo, cfg = _one_repo(tmp_path)
    _cbuild(cfg)
    for f in ("mod.py", "util.py", "main.py"):
        text = (repo / f).read_text(encoding="utf-8")
        (repo / f).write_text("def zz():\n    return 0\n\n\n" + text, encoding="utf-8")
    first, _ = _cbuild(cfg)
    assert first.mode == "incremental"
    n = _coll(cfg).count()
    assert store.read_manifest(_coll(cfg))["deletes_since_full"] > n / 4
    second, _ = _cbuild(cfg)
    assert second.mode == "full" and second.reason.startswith("tombstones: ")
    assert _ccontent(cfg) == _cfresh(tmp_path, [repo], "fresh_org")


def test_docs_store_never_auto_rebuilds(tmp_path):
    """D11: the docs index only gets the hint; a rebuild stays ASOH's `--full`."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nIntro of a.\n\n## One\n\nalpha one body text.\n", encoding="utf-8")
    (tmp_path / "d.yaml").write_text(f"index_dir: ixd\nmodel_dir: models\ndata_dir: dd\nsources:\n  - path: {docs.as_posix()}\n    name: d\n    types: [md]\n", encoding="utf-8")
    cfg = load_config(tmp_path / "d.yaml")
    run_ingest(cfg, CountingEmbedder(), store.open_client(cfg.index_dir))
    coll = store.get_collection(store.open_client(cfg.index_dir))
    store.write_manifest(coll, {**store.read_manifest(coll), "deletes_since_full": 10_000})
    assert plan_ingest(cfg, coll, FakeEmbedder.MODEL_ID).full_reason == ""
    assert ingest_module.index_status(cfg, coll)["compact_recommended"] is True


def test_code_manifest_keys_and_settings_change(tmp_path, monkeypatch):
    repo, cfg = _one_repo(tmp_path)
    _cbuild(cfg)
    manifest = store.read_manifest(_coll(cfg))
    assert set(manifest) == {"schema", "store", "max_chars", "embedder", "code", "deletes_since_full"}
    assert manifest["store"] == "code" and manifest["schema"] == ingest_module.CODE_INDEX_SCHEMA
    assert set(code_manifest_for("x")) == set(manifest) - {"deletes_since_full"}
    monkeypatch.setattr(ingest_module, "_code_chunk_hash", lambda: "0" * 16)
    assert plan_code_ingest(cfg, _coll(cfg), FakeEmbedder.MODEL_ID).full_reason == "settings changed: code"
    monkeypatch.undo()
    monkeypatch.setattr(ingest_module, "CODE_INDEX_SCHEMA", ingest_module.CODE_INDEX_SCHEMA + 1)
    assert plan_code_ingest(cfg, _coll(cfg), FakeEmbedder.MODEL_ID).full_reason == "settings changed: schema"


def test_docs_manifest_and_report_shape_unchanged(tmp_path):
    """D3: the docs path writes the same manifest keys and the same report fields as before P2-05."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nbody text here.\n", encoding="utf-8")
    (tmp_path / "d.yaml").write_text(f"index_dir: ixd\nmodel_dir: models\ndata_dir: dd\nsources:\n  - path: {docs.as_posix()}\n    name: d\n    types: [md]\n", encoding="utf-8")
    cfg = load_config(tmp_path / "d.yaml")
    run_ingest(cfg, CountingEmbedder(), store.open_client(cfg.index_dir))
    assert set(store.read_manifest(store.get_collection(store.open_client(cfg.index_dir)))) == {
        "schema", "max_chars", "embedder", "code", "deletes_since_full"}
    assert list(ingest_module.IngestReport().as_dict()) == [
        "files", "chunks", "truncated", "by_collection", "by_project", "skipped", "warnings", "seconds", "max_chars",
        "finished_at", "mode", "reason", "files_new", "files_changed", "files_unchanged", "files_purged", "purged",
        "chunks_embedded", "chunks_updated", "chunks_deleted", "chunks_replaced", "search_config", "orphans"]
    assert not (tmp_path / "cix_c").exists() and not cfg.code_index_dir.exists(), "a docs ingest never creates the code folder"


def test_code_chunk_metadata_shape(tmp_path):
    repo, cfg = _one_repo(tmp_path)
    _cbuild(cfg)
    content = _ccontent(cfg)
    assert "r1/mod.py#0" in content
    expected = {"path", "rel_path", "source", "project", "collection", "doc_date", "superseded", "content_hash",
                "heading_path", "start_line", "end_line", "chunk", "n_chunks", "symbol", "unit", "language"}
    for cid, (_, meta, _) in content.items():
        assert set(meta) == expected, cid
        assert meta["collection"] == "code" and meta["superseded"] is False and meta["doc_date"] == ""
        assert meta["language"] == "python" and meta["unit"] in UNIT_KINDS
        assert meta["rel_path"] == cid.rsplit("#", 1)[0] and meta["project"] == "r1"
    alpha = [m for _, m, _ in content.values() if m["rel_path"] == "r1/mod.py" and m["symbol"] == "alpha"]
    assert len(alpha) == 1 and alpha[0]["heading_path"] == "r1/mod.py > alpha"


def test_code_syntax_error_warns_every_run_and_heals(tmp_path):
    repo, cfg = _one_repo(tmp_path)
    (repo / "util.py").write_text("def broken(:\n", encoding="utf-8")
    first, _ = _cbuild(cfg)
    second, _ = _cbuild(cfg)
    for report in (first, second):
        w = [x for x in report.warnings if x["code"] == "code_syntax_error"]
        assert len(w) == 1 and w[0]["status"] == 200 and w[0]["rel_path"] == "r1/util.py", report.warnings
    (repo / "util.py").write_text(UTIL, encoding="utf-8")
    third, _ = _cbuild(cfg)
    assert not [x for x in third.warnings if x["code"] == "code_syntax_error"]
    assert _ccontent(cfg) == _cfresh(tmp_path, [repo], "fresh_heal")


def test_code_file_over_1mib_is_skipped_and_purged(tmp_path):
    repo, cfg = _one_repo(tmp_path)
    (repo / "big.py").write_text("x = 1\n", encoding="utf-8")
    _cbuild(cfg)
    assert any(i.startswith("r1/big.py#") for i in _ccontent(cfg))
    (repo / "big.py").write_text("#" * (MAX_CODE_BYTES + 1), encoding="utf-8")
    report, _ = _cbuild(cfg)
    w = [x for x in report.warnings if x["code"] == "code_too_large"]
    assert len(w) == 1 and w[0]["status"] == 413
    assert "r1/big.py" in w[0]["message"] and "Exclude it in the code: list" in w[0]["message"], w[0]  # 10.9: names the file and the fix
    assert {"rel_path": "r1/big.py", "why": "unreadable"} in report.purged
    assert not any(i.startswith("r1/big.py#") for i in _ccontent(cfg))


def test_code_empty_file_is_skipped(tmp_path):
    repo, cfg = _one_repo(tmp_path)
    (repo / "empty.py").write_text("", encoding="utf-8")
    (repo / "blank.py").write_text("\n\n   \n", encoding="utf-8")
    report, _ = _cbuild(cfg)
    reasons = {p.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]: why for p, why in report.skipped}
    assert reasons == {"empty.py": "no content", "blank.py": "no content"}, report.skipped
    assert not any(i.startswith(("r1/empty.py", "r1/blank.py")) for i in _ccontent(cfg))


def test_two_repos_with_the_same_rel_path_do_not_collide(tmp_path):
    r1, r2 = _repo(tmp_path, "r1"), _repo(tmp_path, "r2")
    (r2 / "main.py").write_text("def other():\n    return 2\n", encoding="utf-8")
    cfg = _ccfg(tmp_path, [r1, r2])
    _cbuild(cfg)
    ids = set(_ccontent(cfg))
    assert "r1/main.py#0" in ids and "r2/main.py#0" in ids
    reorder = _ccfg(tmp_path, [r2, r1], index="c2")
    report, _ = _cbuild(reorder, full=True)
    assert set(_ccontent(reorder)) == ids, "the ids carry the source name, not its position in the list"


def test_duplicate_code_keys_raise_before_any_write(tmp_path):
    repo, cfg = _one_repo(tmp_path)
    s = cfg.code_sources[0]
    dup = dataclasses.replace(cfg, code_sources=(s, s))  # load refuses duplicate names; this is the planner's own guard
    with pytest.raises(RuntimeError, match="unique name"):
        run_code_ingest(dup, CountingEmbedder(), store.open_client(dup.code_index_dir))
    assert _coll(cfg) is None


def test_code_ingest_leaves_the_docs_index_untouched(tmp_path):
    repo, cfg = _one_repo(tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nbody text here.\n", encoding="utf-8")
    cfg = dataclasses.replace(cfg, sources=load_config(_docs_yaml(tmp_path, docs, cfg)).sources)
    run_ingest(cfg, CountingEmbedder(), store.open_client(cfg.index_dir))
    docs_before = _docs_content(cfg)
    store.release_clients()
    snap = _snapshot(cfg.index_dir)
    _cbuild(cfg)
    _edit(repo, "insert_above")
    _cbuild(cfg)
    _cbuild(cfg, full=True)
    for f in ("mod.py", "util.py", "main.py"):  # then a forced auto-rebuild
        (repo / f).write_text("def zz():\n    return 0\n\n\n" + (repo / f).read_text(encoding="utf-8"), encoding="utf-8")
    _cbuild(cfg)
    _cbuild(cfg)
    store.release_clients()
    assert _snapshot(cfg.index_dir) == snap
    assert _docs_content(cfg) == docs_before


def test_docs_ingest_leaves_the_code_index_untouched(tmp_path):
    repo, cfg = _one_repo(tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nbody text here.\n", encoding="utf-8")
    cfg = dataclasses.replace(cfg, sources=load_config(_docs_yaml(tmp_path, docs, cfg)).sources)
    _cbuild(cfg)
    code_before = _ccontent(cfg)
    store.release_clients()
    snap = _snapshot(cfg.code_index_dir)
    run_ingest(cfg, CountingEmbedder(), store.open_client(cfg.index_dir))
    (docs / "a.md").write_text("# A\n\nchanged body.\n", encoding="utf-8")
    run_ingest(cfg, CountingEmbedder(), store.open_client(cfg.index_dir), full=True)
    store.release_clients()
    assert _snapshot(cfg.code_index_dir) == snap
    assert _ccontent(cfg) == code_before


def test_run_code_ingest_without_code_sources_raises(tmp_path):
    cfg = _ccfg(tmp_path, [], with_code=False)
    with pytest.raises(NothingToIngest, match="no code sources: add a code: list to memdex.yaml"):
        run_code_ingest(cfg, CountingEmbedder(), store.open_client(cfg.code_index_dir))


def test_code_ingest_with_a_missing_code_folder_writes_nothing(tmp_path):
    """AL4: a moved repo would plan every file as deleted and purge the store; `check_code_sources` stops it first."""
    repo, cfg = _one_repo(tmp_path)
    _cbuild(cfg)
    before_ids, before_manifest = set(_ccontent(cfg)), store.read_manifest(_coll(cfg))
    repo.rename(tmp_path / "moved")
    with pytest.raises(ConfigError, match="code source #1 path is not a folder"):
        _cbuild(cfg)
    with pytest.raises(ConfigError, match="code source #1 path is not a folder"):
        code_index_status(cfg, _coll(cfg))
    assert set(_ccontent(cfg)) == before_ids and store.read_manifest(_coll(cfg)) == before_manifest


def test_code_last_ingest_goes_in_the_code_folder(tmp_path):
    repo, cfg = _one_repo(tmp_path)
    _cbuild(cfg)
    path = ingest_module.code_last_ingest_path(cfg)
    assert path.parent == cfg.code_index_dir and json.loads(path.read_text(encoding="utf-8"))["mode"] == "full"
    assert not cfg.last_ingest_path.exists()


# ---- helpers used by the isolation tests ---------------------------------------------------------------------

def _docs_yaml(tmp_path, docs, cfg):
    p = tmp_path / "docs_cfg.yaml"
    p.write_text(f"index_dir: {cfg.index_dir.as_posix()}\nmodel_dir: models\ndata_dir: {cfg.data_dir.as_posix()}\nsources:\n"
                 f"  - path: {docs.as_posix()}\n    name: d\n    types: [md]\n", encoding="utf-8")
    return p


def _docs_content(cfg):
    got = store.get_collection(store.open_client(cfg.index_dir)).get(include=["documents", "metadatas"])
    return sorted(zip(got["ids"], got["documents"], (sorted(m.items()) for m in got["metadatas"])))


def _snapshot(folder):
    return sorted((p.relative_to(folder).as_posix(), p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file())
