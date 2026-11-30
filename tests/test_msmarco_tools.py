"""The MS MARCO staging and run tools, on a fake collection with no network."""

from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
from collections import namedtuple
from pathlib import Path
from types import ModuleType

import pytest

from lilbee.app.search import clean_result
from lilbee.data.store.types import SearchChunk

_TOOLS = Path(__file__).resolve().parents[1] / "tools"
Doc = namedtuple("Doc", "doc_id text")
Query = namedtuple("Query", "query_id text")
Qrel = namedtuple("Qrel", "query_id doc_id relevance iteration")


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stage_tool = _load("msmarco_stage")
run_tool = _load("msmarco_run")

DOCS = [Doc("7", "seven"), Doc("999", "nine"), Doc("1000", "thousand"), Doc("6949140", "big")]


class TestStage:
    def test_bucket_and_name_rule(self, tmp_path: Path) -> None:
        count = stage_tool.stage(DOCS, tmp_path)
        assert count == 4
        written = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.txt"))
        assert written == [
            "00000/7.txt",
            "00000/999.txt",
            "00001/1000.txt",
            "06949/6949140.txt",
        ]
        assert (tmp_path / "06949/6949140.txt").read_text(encoding="utf-8") == "big"

    def test_empty_collection_writes_nothing(self, tmp_path: Path) -> None:
        assert stage_tool.stage([], tmp_path) == 0
        assert list(tmp_path.iterdir()) == []

    def test_main_prints_the_file_count(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:

        class FakeCollection:
            def docs_iter(self):
                return iter(DOCS)

        monkeypatch.setattr(stage_tool, "load_dataset", lambda name: FakeCollection())
        assert stage_tool.main([str(tmp_path)]) == 0
        assert "4 files written" in capsys.readouterr().out


def _row(source: str, **fields: float) -> dict:
    """A search result as ``lilbee --json search`` prints it: the product's own row cleaning."""
    chunk = SearchChunk(
        source=source,
        content_type="text",
        page_start=0,
        page_end=0,
        line_start=0,
        line_end=0,
        chunk="x",
        chunk_index=0,
        vector=[0.0],
        **fields,
    )
    return clean_result(chunk)


VEC = run_tool.ARMS[0]
RERANK = run_tool.ARMS[1]


class TestRunLines:
    def test_row_shape_has_no_legacy_relevance_score(self) -> None:
        row = _row("00000/7.txt", distance=0.2, score=0.8, rerank_score=0.9)
        assert "relevance_score" not in row
        assert {"score", "rerank_score", "distance"} <= row.keys()

    def test_source_to_passage_id_join(self) -> None:
        assert run_tool.passage_id("06949/6949140.txt") == "6949140"
        assert run_tool.passage_id("00001/1000.txt") == "1000"

    def test_rerank_arm_scores_by_rerank_score_in_reranked_order(self) -> None:
        results = [
            _row("00000/1.txt", distance=0.1, score=0.8, rerank_score=0.2),
            _row("00000/2.txt", distance=0.5, score=0.6, rerank_score=0.9),
        ]
        assert run_tool.run_lines("42", results, RERANK) == [
            "42 Q0 2 1 0.900000 rerank",
            "42 Q0 1 2 0.200000 rerank",
        ]

    def test_vec_arm_scores_by_score_not_rerank_score(self) -> None:
        results = [_row("00000/7.txt", distance=0.2, score=0.8, rerank_score=0.1)]
        assert run_tool.run_lines("1", results, VEC) == ["1 Q0 7 1 0.800000 vec"]

    def test_row_without_distance_or_rerank_score_uses_score(self) -> None:
        results = [_row("00000/3.txt", bm25_score=3.0, score=0.7)]
        assert run_tool.run_lines("1", results, RERANK) == ["1 Q0 3 1 0.700000 rerank"]

    def test_zero_score_is_kept(self) -> None:
        results = [_row("00000/3.txt", score=0.5, rerank_score=0.0)]
        assert run_tool.run_lines("1", results, RERANK) == ["1 Q0 3 1 0.000000 rerank"]

    @pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
    def test_dedupe_keeps_best_chunk_whatever_the_row_order(self, order: tuple[int, ...]) -> None:
        rows = [
            _row("00000/7.txt", score=0.3, rerank_score=0.3),
            _row("00000/7.txt", score=0.9, rerank_score=0.9),
            _row("00000/999.txt", score=0.5, rerank_score=0.5),
        ]
        lines = run_tool.run_lines("1", [rows[i] for i in order], RERANK)
        assert lines == ["1 Q0 7 1 0.900000 rerank", "1 Q0 999 2 0.500000 rerank"]


class TestWriteRun:
    def test_file_names_prefixes_and_content(self, tmp_path: Path) -> None:
        sent: list[str] = []

        def searcher(query: str) -> list[dict]:
            sent.append(query)
            return [_row("00000/7.txt", score=1.0, rerank_score=1.0)]

        queries = [Query("1", "a b"), Query("2", "c")]
        paths = [run_tool.write_run(queries, arm, searcher, tmp_path) for arm in run_tool.ARMS]
        assert [p.name for p in paths] == ["run.vec.trec.gz", "run.rerank.trec.gz"]
        assert sent == ["vec: a b", "vec: c", "a b", "c"]
        with gzip.open(paths[0], "rt", encoding="utf-8") as fh:
            assert fh.read().splitlines() == ["1 Q0 7 1 1.000000 vec", "2 Q0 7 1 1.000000 vec"]

    def test_lilbee_search_command_and_parse(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            seen.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"results": [{"a": 1}]}), "")

        monkeypatch.setattr(run_tool.subprocess, "run", fake_run)
        assert run_tool.lilbee_search("q") == [{"a": 1}]
        assert seen == [["lilbee", "--json", "search", "q", "--top-k", "100"]]


class TestScore:
    def test_mrr10_by_ir_measures(self, tmp_path: Path) -> None:
        pytest.importorskip("ir_measures")
        queries = [Query("1", "a"), Query("2", "b")]
        # Query 1 finds its passage at rank 1; query 2 at rank 2: MRR@10 is 0.75.
        ranked = {"a": ["7", "999"], "b": ["999", "1000"]}
        arm = VEC

        def searcher(query: str) -> list[dict]:
            return [
                _row(f"00000/{pid}.txt", score=1.0 - i / 10)
                for i, pid in enumerate(ranked[query.removeprefix(VEC.prefix)])
            ]

        path = run_tool.write_run(queries, arm, searcher, tmp_path)
        qrels = [Qrel("1", "7", 1, "0"), Qrel("2", "1000", 1, "0")]
        assert run_tool.score_mrr10(path, qrels) == pytest.approx(0.75)

    def test_main_runs_both_arms_and_passes_only_the_run_queries_to_the_scorer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        scored: list[tuple[str, list[str]]] = []

        def fake_score(path: Path, qrels: list) -> float:
            scored.append((path.name, [q.query_id for q in qrels]))
            return 0.5

        monkeypatch.setattr(run_tool, "score_mrr10", fake_score)

        class FakeDataset:
            def queries_iter(self):
                return iter([Query("1", "a"), Query("2", "b")])

            def qrels_iter(self):
                return iter([Qrel("1", "7", 1, "0"), Qrel("9", "7", 1, "0")])

        monkeypatch.setattr(run_tool, "load_dataset", lambda name: FakeDataset())
        monkeypatch.setattr(
            run_tool,
            "lilbee_search",
            lambda q: [_row("00000/7.txt", score=1.0, rerank_score=1.0)],
        )
        out = tmp_path / "runs"
        assert run_tool.main([str(out), "--limit", "1", "--score"]) == 0
        assert sorted(p.name for p in out.iterdir()) == ["run.rerank.trec.gz", "run.vec.trec.gz"]
        printed = capsys.readouterr().out
        assert "vec MRR@10 0.5000" in printed
        assert "rerank MRR@10 0.5000" in printed
        assert scored == [("run.vec.trec.gz", ["1"]), ("run.rerank.trec.gz", ["1"])]
