"""The MS MARCO staging and run tools, on a fake collection with no network."""

from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
from collections import namedtuple
from pathlib import Path
from types import ModuleType
from typing import Any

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


class TestRunLines:
    def test_row_shape_has_no_legacy_relevance_score(self) -> None:
        row = _row("00000/7.txt", distance=0.2, score=0.8, rerank_score=0.9)
        assert "relevance_score" not in row
        assert {"score", "rerank_score", "distance"} <= row.keys()

    def test_source_to_passage_id_join(self) -> None:
        assert run_tool.passage_id("06949/6949140.txt") == "6949140"
        assert run_tool.passage_id("00001/1000.txt") == "1000"

    def test_rows_keep_search_order_with_a_strictly_decreasing_score(self) -> None:
        results = [
            _row("00000/2.txt", distance=0.5, score=0.6, rerank_score=0.9),
            _row("00000/1.txt", distance=0.1, score=0.8, rerank_score=0.2),
        ]
        assert run_tool.run_lines("42", results, "rerank") == [
            "42 Q0 2 1 1.000000 rerank",
            "42 Q0 1 2 0.500000 rerank",
        ]

    def test_rows_past_the_rerank_pool_stay_after_reranked_rows(self) -> None:
        results = [
            _row("00000/1.txt", score=0.5, rerank_score=0.9),
            _row("00000/2.txt", score=0.4, rerank_score=0.8),
            _row("00000/3.txt", score=0.99),
        ]
        lines = run_tool.run_lines("1", results, "rerank")
        by_score = sorted(lines, key=lambda line: float(line.split()[4]), reverse=True)
        assert [line.split()[2] for line in by_score] == ["1", "2", "3"]

    def test_row_without_distance_or_rerank_score_is_listed(self) -> None:
        results = [_row("00000/3.txt", bm25_score=3.0, score=0.7)]
        assert run_tool.run_lines("1", results, "rerank") == ["1 Q0 3 1 1.000000 rerank"]

    def test_dedupe_keeps_the_first_row_of_a_passage(self) -> None:
        rows = [
            _row("00000/7.txt", score=0.9, rerank_score=0.9),
            _row("00000/999.txt", score=0.5, rerank_score=0.5),
            _row("00000/7.txt", score=0.3, rerank_score=0.3),
        ]
        lines = run_tool.run_lines("1", rows, "rerank")
        assert [line.split()[2:4] for line in lines] == [["7", "1"], ["999", "2"]]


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


class TestCustomQueries:
    def test_path_id_keeps_the_folder_and_the_extension(self) -> None:
        assert run_tool.path_id("pkg/mod.py") == "pkg/mod.py"
        assert run_tool.passage_id("pkg/mod.py") == "mod"

    def test_run_lines_use_the_given_id_rule(self) -> None:
        rows = [_row("a/x.py", score=0.9), _row("a/x.pyi", score=0.8)]
        lines = run_tool.run_lines("q", rows, "rerank", run_tool.path_id)
        assert [line.split()[2] for line in lines] == ["a/x.py", "a/x.pyi"]
        stems = run_tool.run_lines("q", rows, "rerank")
        assert [line.split()[2] for line in stems] == ["x"]

    def test_read_queries(self, tmp_path: Path) -> None:
        path = tmp_path / "queries.tsv"
        path.write_text("a\tfirst query\n\nb\tsecond\tquery\n", encoding="utf-8")
        assert run_tool.read_queries(path) == [
            run_tool.Query("a", "first query"),
            run_tool.Query("b", "second\tquery"),
        ]

    @pytest.mark.parametrize(
        ("content", "message"),
        [
            ("a first query\n", r"queries.tsv:1: expected 'id<TAB>text'"),
            ("a\tx\na\ty\n", r"queries.tsv:2: query id 'a' appears twice"),
            ("a\t \n", r"queries.tsv:1: expected 'id<TAB>text'"),
        ],
    )
    def test_read_queries_refuses_a_bad_line(
        self, tmp_path: Path, content: str, message: str
    ) -> None:
        path = tmp_path / "queries.tsv"
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            run_tool.read_queries(path)

    def test_main_with_query_and_qrels_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        queries = tmp_path / "queries.tsv"
        queries.write_text("q1\tfind it\nq2\tother\n", encoding="utf-8")
        qrels = tmp_path / "qrels.tsv"
        qrels.write_text("q1 0 pkg/a.py 1\nq2 0 pkg/b.py 1\n", encoding="utf-8")
        monkeypatch.setattr(
            run_tool, "load_dataset", lambda name: pytest.fail("the dataset is not used")
        )
        seen: list[str] = []

        def searcher(query: str) -> list[dict]:
            seen.append(query)
            return [_row("pkg/a.py", score=1.0), _row("pkg/b.py", score=0.5)]

        monkeypatch.setattr(run_tool, "lilbee_search", searcher)
        out = tmp_path / "runs"
        argv = [str(out), "--queries", str(queries), "--qrels", str(qrels), "--limit", "1"]
        assert run_tool.main([*argv, "--score"]) == 0
        assert seen == ["vec: find it", "find it"]
        with gzip.open(out / "run.rerank.trec.gz", "rt", encoding="utf-8") as fh:
            assert fh.read().splitlines() == [
                "q1 Q0 pkg/a.py 1 1.000000 rerank",
                "q1 Q0 pkg/b.py 2 0.500000 rerank",
            ]
        assert "rerank MRR@10 1.0000" in capsys.readouterr().out

    @pytest.mark.parametrize("flag", ["--queries", "--qrels"])
    def test_main_refuses_one_file_without_the_other(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        flag: str,
    ) -> None:
        present = tmp_path / "present.tsv"
        present.write_text("q1\tfind it\n", encoding="utf-8")

        def not_reached(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("a run started with only one of the two files")

        monkeypatch.setattr(run_tool, "load_dataset", not_reached)
        monkeypatch.setattr(run_tool, "lilbee_search", not_reached)
        with pytest.raises(SystemExit) as excinfo:
            run_tool.main([str(tmp_path / "runs"), flag, str(present)])
        assert excinfo.value.code == 2
        assert "--queries and --qrels go together" in capsys.readouterr().err
        assert not (tmp_path / "runs").exists()

    def test_check_join_passes_when_one_judged_document_is_found(self, tmp_path: Path) -> None:
        path = run_tool.write_run(
            [Query("1", "a")],
            VEC,
            lambda q: [_row("pkg/a.py", score=1.0), _row("pkg/b.py", score=0.5)],
            tmp_path,
            run_tool.path_id,
        )
        run_tool.check_join(path, [Qrel("1", "pkg/b.py", 1, "0"), Qrel("1", "gone.py", 1, "0")])

    def test_main_refuses_a_run_where_no_judged_document_is_found(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        queries = tmp_path / "queries.tsv"
        queries.write_text("q1\tfind it\n", encoding="utf-8")
        qrels = tmp_path / "qrels.tsv"
        qrels.write_text("q1 0 pkg/a.py 1\n", encoding="utf-8")
        # `lilbee add` of the staged folder prefixes every source with the folder name.
        monkeypatch.setattr(
            run_tool, "lilbee_search", lambda q: [_row("staged/pkg/a.py", score=1.0)]
        )
        argv = [str(tmp_path / "runs"), "--queries", str(queries), "--qrels", str(qrels)]
        with pytest.raises(SystemExit) as excinfo:
            run_tool.main(argv)
        assert excinfo.value.code == 1
        error = capsys.readouterr().err
        assert "none of the 1 judged documents is among the search results" in error
        assert "`lilbee sync`" in error
