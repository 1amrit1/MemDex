"""`memdex eval`: the exact score beside the search's own, the ef warning and `--baseline`, through the real entry point.

A child process, the fake embedder and a tmp config; never the real index.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from memdex import store

CHILD = """
import sys
sys.path.insert(0, {tests_dir!r})
import memdex.embedder as embedder_module
from fake_embedder import FakeEmbedder
embedder_module.Embedder = FakeEmbedder
from memdex.cli import app
app()
"""

QUESTIONS = (
    "k: 3\nquestions:\n"
    "  - q: the ferry leaves at nine\n    expect: [notes.md]\n"
    "  - q: Another file\n    expect: [more.md]\n"
    "  - q: nothing like this exists anywhere\n    expect: [absent.md]\n"
)


@pytest.fixture
def cfg_path(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "notes.md").write_text("# Notes\n\nThe ferry leaves at nine.\n\n## Tides\n\nBig flood tide.\n", encoding="utf-8")
    (docs / "more.md").write_text("# More\n\nAnother file.\n", encoding="utf-8")
    (tmp_path / "data" / "eval").mkdir(parents=True)
    (tmp_path / "data" / "eval" / "questions.yaml").write_text(QUESTIONS, encoding="utf-8")
    path = tmp_path / "memdex.yaml"
    path.write_text("index_dir: .index\nmodel_dir: models\ndata_dir: data\nsources:\n  - path: docs\n    name: d\n    types: [md]\n", encoding="utf-8")
    assert _run(path, ["ingest"]).returncode == 0
    return path


def _run(cfg_path: Path, args: list[str]) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMDEX_")}
    env["PYTHONIOENCODING"] = "utf-8"
    script = CHILD.format(tests_dir=str(Path(__file__).parent))
    return subprocess.run([sys.executable, "-c", script, *args, "--config", str(cfg_path)],
                          capture_output=True, env=env, cwd=str(cfg_path.parent), timeout=180)


def _saved(cfg_path):
    return json.loads((cfg_path.parent / "data" / "eval" / "last_result.json").read_text(encoding="utf-8"))


def test_cli_eval_prints_exact_beside_search_and_saves_schema_2(cfg_path):
    p = _run(cfg_path, ["eval"])
    out, err = p.stdout.decode("utf-8"), p.stderr.decode("utf-8")
    assert p.returncode == 0, err
    assert "recall@3 exact (judged):" in out and "recall@3 search:" in out and "DIFF" not in out
    saved = _saved(cfg_path)
    assert saved["schema"] == 2 and saved["judged_on"] == "exact" and saved["agreement"]["questions_differ"] == []
    s = saved["agreement"]["slots"]
    assert f"agreement: {s}/{s} top-3 slots" in out
    assert "warning" not in err  # a fresh index stores the ef MemDex wants
    log = [json.loads(line) for line in (cfg_path.parent / "data" / "logs" / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["caller"] for e in log].count("eval") == 3  # the exact pass is not logged


def test_cli_eval_warns_when_the_index_has_a_narrower_search(cfg_path):
    coll = store.get_collection(store.open_client(cfg_path.parent / ".index"))
    coll.modify(configuration={"hnsw": {"ef_search": 100}})
    del coll
    store.release_clients()
    p = _run(cfg_path, ["eval"])
    assert p.returncode == 0
    assert "stores ef_search 100; MemDex wants 1000" in p.stderr.decode("utf-8")


def test_cli_eval_baseline_verdict(cfg_path, tmp_path):
    assert _run(cfg_path, ["eval"]).returncode == 0
    first = _saved(cfg_path)
    same = tmp_path / "same.json"
    same.write_text(json.dumps(first), encoding="utf-8")
    p = _run(cfg_path, ["eval", "--baseline", str(same)])
    out = p.stdout.decode("utf-8")
    assert p.returncode == 0 and "HELD" in out and "rank changes: none" in out and "(exact)" in out

    better = {**first, "hits": first["hits"] + 1}
    f2 = tmp_path / "better.json"
    f2.write_text(json.dumps(better), encoding="utf-8")
    out = _run(cfg_path, ["eval", "--baseline", str(f2)]).stdout.decode("utf-8")
    assert "BELOW" in out

    old = {k: v for k, v in first.items() if k not in ("schema", "judged_on")}
    f3 = tmp_path / "old.json"
    f3.write_text(json.dumps(old), encoding="utf-8")
    p3 = _run(cfg_path, ["eval", "--baseline", str(f3)])
    out3 = p3.stdout.decode("utf-8")
    assert "NOT COMPARABLE (search-scored baseline" in out3 and "rank changes:" in out3
    assert "P1-0" not in out3 and "exact-verified" not in out3 and p3.returncode == 0

    p = _run(cfg_path, ["eval", "--baseline", str(tmp_path / "missing.json")])
    assert p.returncode == 2


def test_cli_eval_baseline_not_comparable_for_other_questions_or_k(cfg_path, tmp_path):
    assert _run(cfg_path, ["eval"]).returncode == 0
    first = _saved(cfg_path)
    renamed = {**first, "rows": [{**first["rows"][0], "q": "a question that is no longer asked"}] + first["rows"][1:]}
    f1 = tmp_path / "renamed.json"
    f1.write_text(json.dumps(renamed), encoding="utf-8")
    out = _run(cfg_path, ["eval", "--baseline", str(f1)]).stdout.decode("utf-8")
    assert "NOT COMPARABLE (1 question(s) added, 1 removed)" in out
    f2 = tmp_path / "k.json"
    f2.write_text(json.dumps({**first, "k": 7}), encoding="utf-8")
    out = _run(cfg_path, ["eval", "--baseline", str(f2)]).stdout.decode("utf-8")
    assert "NOT COMPARABLE (k 7 vs 3)" in out


def test_cli_eval_baseline_bad_shape_exits_2_before_the_run(cfg_path, tmp_path):
    for name, body, word in (("nomrr.json", {"k": 3, "hits": 1, "rows": []}, "mrr"), ("nulrows.json", {"k": 3, "hits": 1, "mrr": 0.5, "rows": None}, "rows"),
                             ("noq.json", {"k": 3, "hits": 1, "mrr": 0.5, "rows": [{"rank": 1}]}, "rows")):
        f = tmp_path / name
        f.write_text(json.dumps(body), encoding="utf-8")
        p = _run(cfg_path, ["eval", "--baseline", str(f)])
        err = p.stderr.decode("utf-8")
        assert p.returncode == 2 and name in err and word in err and "last_result" in err and "Traceback" not in err
    p = _run(cfg_path, ["eval", "--baseline", str(tmp_path / "missing.json")])
    assert p.returncode == 2 and "last_result" in p.stderr.decode("utf-8")


def test_cli_eval_saves_the_run_before_comparing(cfg_path, tmp_path):
    assert _run(cfg_path, ["eval"]).returncode == 0
    first = _saved(cfg_path)
    (cfg_path.parent / "data" / "eval" / "last_result.json").unlink()
    f = tmp_path / "b.json"
    f.write_text(json.dumps({**first, "mrr": None}), encoding="utf-8")  # rejected at read time, run never starts
    assert _run(cfg_path, ["eval", "--baseline", str(f)]).returncode == 2
    f.write_text(json.dumps(first), encoding="utf-8")
    assert _run(cfg_path, ["eval", "--baseline", str(f)]).returncode == 0
    assert _saved(cfg_path)["baseline"]["verdict"] == "HELD"


def _fake_paired(monkeypatch, tmp_path):
    """In-process `memdex eval` with a stubbed run (no index, no model): exact and search disagree on question 1."""
    from memdex import cli, eval as ev

    def rows(ids, rank, last=.7):
        return [{"q": "q1", "collection": None, "project": None, "expect": ["e.md"], "hit": True, "rank": rank,
                 "top": [], "note": "", "ids": ids, "scores": [.9, .8, last]}]

    def fake_run(questions, k, emb, coll, source="", on_search=None):
        res = ev.EvalResult(k=3, rows=rows(["a", "b", "c"], 1), source=source)
        res.hnsw = ev.EvalResult(k=3, rows=rows(["a", "b", "z"], 1, last=.2), source=source)  # .2 is no tie with c at .7
        res.agreement = ev.agreement(res, res.hnsw)
        res.search_info = {"ef_search": 1000, "wanted_ef_search": 1000, "vectors": 3, "exact_load_s": 0.0, "exact_search_s": 0.0}
        return res

    monkeypatch.setattr(cli, "block_network", lambda: None)
    monkeypatch.setattr(cli, "_open", lambda cfg: (None, None))
    monkeypatch.setattr(ev, "run_paired_eval", fake_run)
    return cli, ev


def test_cli_eval_prints_the_diff_line(cfg_path, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    cli, _ = _fake_paired(monkeypatch, tmp_path)
    r = CliRunner().invoke(cli.app, ["eval", "--config", str(cfg_path)])
    assert r.exit_code == 0, r.output
    assert "DIFF #1  exact rank 1 · search rank 1 · search found 2/3 of the exact top 3 · missing c (0.700)" in r.output
    assert "agreement: 2/3 top-3 slots · questions that differ: #1" in r.output


def test_cli_eval_saves_the_run_before_the_comparison_runs(cfg_path, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    cli, ev = _fake_paired(monkeypatch, tmp_path)
    out = cfg_path.parent / "data" / "eval" / "last_result.json"
    assert not out.exists()

    def boom(*a, **kw):
        raise RuntimeError("comparison failed")

    monkeypatch.setattr(ev, "compare_to_baseline", boom)
    base = tmp_path / "b.json"
    base.write_text(json.dumps({"k": 3, "hits": 1, "mrr": 1.0, "rows": [{"q": "q1", "rank": 1}]}), encoding="utf-8")
    r = CliRunner().invoke(cli.app, ["eval", "--baseline", str(base), "--config", str(cfg_path)])
    assert r.exit_code != 0 and isinstance(r.exception, RuntimeError)
    saved = json.loads(out.read_text(encoding="utf-8"))  # ASOH's rule: a bad comparison must not lose the run
    assert saved["hits"] == 1 and "baseline" not in saved


def test_cli_eval_not_comparable_prints_every_reason(cfg_path, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    cli, _ = _fake_paired(monkeypatch, tmp_path)
    base = tmp_path / "old.json"  # no judged_on (search-scored), k 5 not 3, and a different question
    base.write_text(json.dumps({"k": 5, "hits": 1, "mrr": 1.0, "rows": [{"q": "other", "rank": 1}]}), encoding="utf-8")
    r = CliRunner().invoke(cli.app, ["eval", "--baseline", str(base), "--config", str(cfg_path)])
    assert r.exit_code == 0, r.output
    assert "search-scored baseline: its score is the search's, not exact; k 5 vs 3; 1 question(s) added, 1 removed" in r.output


def test_readme_does_not_promise_no_diff():
    text = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    assert "there should be none" not in text and "ingest --full" in text


def test_numpy_is_declared_where_it_is_imported():
    root = Path(__file__).resolve().parent.parent
    assert "numpy==2.4.6" in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "numpy==2.4.6" in (root / "requirements.txt").read_text(encoding="utf-8")


def test_readme_lists_every_not_comparable_case():
    text = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    line = next(ln for ln in text.splitlines() if ln.startswith("`--baseline FILE`"))
    assert "before exact scoring" in line and "different question set" in line and "marked as such" not in line
    assert "baseline.json" not in text and "last_result_" in text
