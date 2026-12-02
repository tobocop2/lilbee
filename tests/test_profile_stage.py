"""The profile validation stager, on small local fixtures with no network."""

from __future__ import annotations

import importlib.util
import io
import os
import random
import subprocess
import tarfile
from collections import namedtuple
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pil_image = pytest.importorskip("PIL.Image")
pytest.importorskip("reportlab")

_TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _load("profile_stage")
Rel = namedtuple("Rel", "query_id doc_id relevance iteration")
Topic = namedtuple("Topic", "query_id text")
Doc = namedtuple("Doc", "doc_id url title body")


def _options(**fields: Any) -> Any:
    return tool.Options(pause_s=0.0, **fields)


def _png(width: int = 40, height: int = 60) -> bytes:
    out = io.BytesIO()
    pil_image.new("RGB", (width, height), "white").save(out, "PNG")
    return out.getvalue()


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> Path:
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def _lines(root: Path, name: str) -> list[str]:
    return (root / name).read_text(encoding="utf-8").splitlines()


class TestStage:
    def _fake(self, monkeypatch: pytest.MonkeyPatch, judgments: Any) -> None:
        def loader(ctx: Any) -> Any:
            ctx.write("a/one.md", b"1")
            ctx.write("two.md", b"2")
            return judgments

        monkeypatch.setitem(tool.LOADERS, tool.Corpus.NOTES, loader)

    def test_writes_files_and_query_files_for_staged_documents_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        judgments = tool.Judgments(
            [
                tool.Query("q1", "has one"),
                tool.Query("q2", "no document"),
                tool.Query("q3", "zero"),
            ],
            [
                tool.Qrel("q1", "a/one.md", 2),
                tool.Qrel("q1", "gone.md", 1),
                tool.Qrel("q2", "gone.md", 1),
                tool.Qrel("q3", "two.md", 0),
            ],
            {"q1": "x", "q2": "y", "q3": "z"},
        )
        self._fake(monkeypatch, judgments)
        tool.stage(tool.Corpus.NOTES, tmp_path, _options())
        assert (tmp_path / "staged/a/one.md").read_bytes() == b"1"
        assert (tmp_path / "staged/two.md").read_bytes() == b"2"
        assert _lines(tmp_path, "queries.tsv") == ["q1\thas one"]
        assert _lines(tmp_path, "qrels.tsv") == ["q1 0 a/one.md 2"]
        assert _lines(tmp_path, "strata.tsv") == ["q1\tx"]

    def test_a_name_that_appears_twice_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def loader(ctx: Any) -> Any:
            ctx.write("x.py", b"1")
            ctx.write("x.py", b"2")

        monkeypatch.setitem(tool.LOADERS, tool.Corpus.NOTES, loader)
        with pytest.raises(ValueError, match=r"appears twice: 'x\.py'"):
            tool.stage(tool.Corpus.NOTES, tmp_path, _options())

    @pytest.mark.parametrize("name", ["has space.md", "../out.md", "/abs.md", ""])
    def test_an_unusable_name_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        def loader(ctx: Any) -> Any:
            ctx.write(name, b"1")

        monkeypatch.setitem(tool.LOADERS, tool.Corpus.NOTES, loader)
        with pytest.raises(ValueError, match="not a usable document name"):
            tool.stage(tool.Corpus.NOTES, tmp_path, _options())

    def test_a_query_id_with_whitespace_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        judgments = tool.Judgments([tool.Query("q 1", "t")], [tool.Qrel("q 1", "two.md", 1)], {})
        self._fake(monkeypatch, judgments)
        with pytest.raises(ValueError, match="holds whitespace or is empty"):
            tool.stage(tool.Corpus.NOTES, tmp_path, _options())

    def test_every_corpus_has_a_loader(self) -> None:
        assert set(tool.LOADERS) == set(tool.Corpus)
        assert len(tool.Corpus) == 5

    def test_query_text_is_one_line(self) -> None:
        assert tool.collapse("a\tb\n c  ") == "a b c"


class TestImagePdf:
    def test_scan_has_no_text_layer(self) -> None:
        data = tool.image_pdf(_png(), None)
        assert data.startswith(b"%PDF")
        assert b"3 Tr" not in data

    def test_hidden_text_is_an_invisible_layer(self) -> None:
        data = tool.image_pdf(_png(300, 400), "hello hidden words")
        assert b"3 Tr" in data
        assert b"hello hidden words" in data

    def test_same_input_gives_the_same_bytes(self) -> None:
        assert tool.image_pdf(_png(), "x y") == tool.image_pdf(_png(), "x y")

    def test_garble_keeps_length_and_non_alphanumerics(self) -> None:
        text = "Page 12: the quick, brown fox."
        first = tool.garble(text, random.Random("1:7"))
        assert first == tool.garble(text, random.Random("1:7"))
        assert len(first) == len(text)
        assert first != text
        assert [c for c in first if not c.isalnum()] == [c for c in text if not c.isalnum()]

    def test_hidden_lines_wrap_and_encode(self) -> None:
        lines = tool.hidden_lines("word " * 60 + "\n\nsnowman ☃")
        assert max(len(line) for line in lines) <= tool.HIDDEN_LINE_CHARS
        assert lines[-1] == "snowman ?"
        assert "" in lines


def _git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    done = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return done.stdout.strip()


class TestCode:
    def test_checkouts_queries_and_gold_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        remote = tmp_path / "remote" / "owner" / "name.git"
        remote.mkdir(parents=True)
        _git(remote, "init", "--quiet")
        (remote / "pkg").mkdir()
        (remote / "pkg/mod.py").write_text("x = 1\n", encoding="utf-8")
        (remote / "pkg/mod.pyi").write_text("x: int\n", encoding="utf-8")
        (remote / "read me.rst").write_text("docs\n", encoding="utf-8")
        _git(remote, "add", "pkg/mod.py", "pkg/mod.pyi", "read me.rst")
        _git(remote, "commit", "--quiet", "-m", "first")
        commit = _git(remote, "rev-parse", "HEAD")

        def row(instance: str, repo: str, patch_file: str) -> dict[str, str]:
            return {
                "instance_id": instance,
                "repo": repo,
                "version": "1.0",
                "environment_setup_commit": commit,
                "problem_statement": "The bug\n\treport  text",
                "patch": f"diff --git a/{patch_file} b/{patch_file}\n--- a/{patch_file}\n",
            }

        table = _write_parquet(
            tmp_path / "lite.parquet",
            [
                row("i1", "owner/name", "pkg/mod.py"),
                row("i2", "owner/name", "pkg/missing.py"),
                row("i3", "other/repo", "pkg/mod.py"),
                {**row("i4", "owner/name", "read me.rst"), "patch": "no diff header"},
            ],
        )
        monkeypatch.setattr(tool, "CODE_REPOS", ("owner/name",))
        monkeypatch.setattr(tool, "hf_download", lambda repo, path, cache: table)
        opts = _options(clone_base=f"{tmp_path}/remote/")
        tool.stage(tool.Corpus.CODE, tmp_path / "out", opts)
        staged = sorted(
            p.relative_to(tmp_path / "out/staged").as_posix()
            for p in (tmp_path / "out/staged").rglob("*")
            if p.is_file()
        )
        assert staged == [
            "owner__name-1.0/pkg/mod.py",
            "owner__name-1.0/pkg/mod.pyi",
            "owner__name-1.0/read_me.rst",
        ]
        assert _lines(tmp_path / "out", "queries.tsv") == ["i1\tThe bug report text"]
        assert _lines(tmp_path / "out", "qrels.tsv") == ["i1 0 owner__name-1.0/pkg/mod.py 1"]
        assert _lines(tmp_path / "out", "strata.tsv") == ["i1\towner/name"]

    def test_a_commit_that_is_not_a_full_id_is_refused_before_git_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_git(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("git ran with an unchecked commit")

        monkeypatch.setattr(tool.subprocess, "run", no_git)
        with pytest.raises(ValueError, match="not a full commit id: '--output=x'"):
            list(tool.archive_files(tmp_path, "--output=x"))

    def test_gold_files_in_order_without_repeats(self) -> None:
        patch = "".join(f"diff --git a/{n} b/{n}\n+x\n" for n in ("b.py", "a.py", "b.py"))
        assert tool.gold_files(patch) == ["b.py", "a.py"]


def _paper(*questions: tuple[str, str, list[str], bool]) -> dict[str, Any]:
    return {
        "qas": [
            {
                "question_id": qid,
                "question": text,
                "answers": [
                    {"answer": {"unanswerable": unanswerable, "evidence": evidence}},
                ],
            }
            for qid, text, evidence, unanswerable in questions
        ]
    }


PAPERS = {
    "1.1": _paper(
        ("qa", "what is it?", ["a sentence"], False),
        ("qb", "unanswerable one", ["a sentence"], True),
        ("qc", "no evidence", [" "], False),
    ),
    "2.2": _paper(
        ("qd", "which table?", ["FLOAT SELECTED: Table 1: scores"], False),
        ("qe", "which figure?", ["FLOAT SELECTED: Figure 2: plot"], False),
        ("qf", "both?", ["text", "FLOAT SELECTED: Table 3: more"], False),
    ),
    "3.3": _paper(("qg", "lost paper", ["a sentence"], False)),
}


class TestPapers:
    def _patch(self, monkeypatch: pytest.MonkeyPatch, missing: set[str]) -> None:
        monkeypatch.setattr(tool, "qasper_papers", lambda cache: PAPERS)
        monkeypatch.setattr(
            tool,
            "fetch_arxiv_pdf",
            lambda paper_id: None if paper_id in missing else b"%PDF-" + paper_id.encode(),
        )

    def test_questions_with_evidence_point_at_their_own_paper(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._patch(monkeypatch, {"3.3"})
        tool.stage(tool.Corpus.PAPERS, tmp_path, _options())
        assert sorted(p.name for p in (tmp_path / "staged").iterdir()) == ["1.1.pdf", "2.2.pdf"]
        assert _lines(tmp_path, "qrels.tsv") == [
            "qa 0 1.1.pdf 1",
            "qd 0 2.2.pdf 1",
            "qe 0 2.2.pdf 1",
            "qf 0 2.2.pdf 1",
        ]
        assert sorted(_lines(tmp_path, "strata.tsv")) == [
            "qa\ttext",
            "qd\ttable",
            "qe\tfigure",
            "qf\tmixed",
        ]
        assert "qg" not in (tmp_path / "queries.tsv").read_text(encoding="utf-8")

    def test_the_paper_limit_counts_fetched_pdfs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._patch(monkeypatch, {"1.1"})
        tool.stage(tool.Corpus.PAPERS, tmp_path, _options(max_papers=1))
        assert len(list((tmp_path / "staged").iterdir())) == 1

    def test_evidence_kinds(self) -> None:
        assert tool.evidence_kind("plain") == "text"
        assert tool.evidence_kind("FLOAT SELECTED: Table 4: x") == "table"
        assert tool.evidence_kind("FLOAT SELECTED: Figure 4: x") == "figure"

    def test_qasper_papers_read_every_json_file_of_both_archives(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name, member, body in (
            ("train.tgz", "qasper-train-v0.3.json", b'{"1.1": {"qas": []}}'),
            ("test.tgz", "qasper-test-v0.3.json", b'{"2.2": {"qas": []}}'),
        ):
            with tarfile.open(tmp_path / name, "w:gz") as tar:
                info = tarfile.TarInfo(member)
                info.size = len(body)
                tar.addfile(info, io.BytesIO(body))
                other = tarfile.TarInfo("evaluator.py")
                other.size = 2
                tar.addfile(other, io.BytesIO(b"x\n"))
        urls = {"u1/train.tgz": "train.tgz", "u2/test.tgz": "test.tgz"}
        monkeypatch.setattr(tool, "QASPER_URLS", tuple(urls))
        monkeypatch.setattr(tool, "cached_download", lambda url, cache: tmp_path / urls[url])
        assert sorted(tool.qasper_papers(tmp_path)) == ["1.1", "2.2"]


def _v3_fixture(tmp_path: Path) -> dict[tuple[str, str], Path]:
    def page(corpus_id: int) -> dict[str, Any]:
        return {
            "corpus_id": corpus_id,
            "image": {"bytes": _png(), "path": None},
            "doc_id": "book",
            "markdown": f"text of page {corpus_id}",
            "page_number_in_doc": corpus_id + 1,
        }

    def query(query_id: int, generator: str, language: str) -> dict[str, Any]:
        return {
            "query_id": query_id,
            "query": f"question {query_id}\twith tab",
            "language": language,
            "query_generator": generator,
            "content_type": ["Text", "Table"],
        }

    repo = tool.V3_REPO.format(subset="computer_science")
    return {
        (repo, "queries/test-00000-of-00001.parquet"): _write_parquet(
            tmp_path / "q.parquet",
            [
                query(0, "human", "english"),
                query(1, "sdg", "english"),
                query(2, "human", "french"),
                query(3, "human", "english"),
            ],
        ),
        (repo, "qrels/test-00000-of-00001.parquet"): _write_parquet(
            tmp_path / "r.parquet",
            [
                {"query_id": 0, "corpus_id": 1, "score": 2},
                {"query_id": 1, "corpus_id": 2, "score": 2},
                {"query_id": 2, "corpus_id": 2, "score": 2},
                {"query_id": 3, "corpus_id": 3, "score": 1},
            ],
        ),
        (repo, "corpus/test-00000-of-00002.parquet"): _write_parquet(
            tmp_path / "c0.parquet", [page(0), page(1)]
        ),
        (repo, "corpus/test-00001-of-00002.parquet"): _write_parquet(
            tmp_path / "c1.parquet", [page(2), page(3)]
        ),
        (tool.UCSF_REPO, tool.UCSF_FILE): _write_parquet(
            tmp_path / "u.parquet",
            [
                {"image_filename": "abcd0001", "page": "3", "image": {"bytes": _png()}},
                {"image_filename": "abcd0001", "page": "3", "image": {"bytes": _png()}},
                {"image_filename": "efgh0002", "page": "1", "image": {"bytes": _png()}},
            ],
        ),
    }


class TestScanned:
    def _patch(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        files = _v3_fixture(tmp_path)
        monkeypatch.setattr(tool, "hf_files", lambda name: [p for r, p in files if r == name])
        monkeypatch.setattr(tool, "hf_download", lambda repo, path, cache: files[(repo, path)])

    def test_pages_ucsf_scans_and_human_english_queries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._patch(monkeypatch, tmp_path)
        out = tmp_path / "out"
        tool.stage(tool.Corpus.SCANNED, out, _options(max_pages=3))
        staged = sorted(
            p.relative_to(out / "staged").as_posix()
            for p in (out / "staged").rglob("*")
            if p.is_file()
        )
        assert staged == [
            "book/p0001.pdf",
            "book/p0002.pdf",
            "book/p0004.pdf",
            "ucsf/abcd0001-p3.pdf",
            "ucsf/efgh0002-p1.pdf",
        ]
        assert _lines(out, "queries.tsv") == ["0\tquestion 0 with tab", "3\tquestion 3 with tab"]
        assert _lines(out, "qrels.tsv") == ["0 0 book/p0002.pdf 2", "3 0 book/p0004.pdf 1"]
        assert _lines(out, "strata.tsv") == ["0\tTable+Text", "3\tTable+Text"]
        assert b"3 Tr" not in (out / "staged/book/p0002.pdf").read_bytes()

    def test_the_bad_text_variant_adds_a_wrong_hidden_layer_to_v3_pages_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._patch(monkeypatch, tmp_path)
        out = tmp_path / "out"
        tool.stage(tool.Corpus.SCANNED_BADTEXT, out, _options(max_pages=3))
        page = (out / "staged/book/p0002.pdf").read_bytes()
        assert b"3 Tr" in page
        assert b"text of page 1" not in page
        assert b"3 Tr" not in (out / "staged/ucsf/abcd0001-p3.pdf").read_bytes()
        assert _lines(out, "qrels.tsv") == ["0 0 book/p0002.pdf 2", "3 0 book/p0004.pdf 1"]

    def test_relevant_pages_stay_when_they_exceed_the_page_limit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._patch(monkeypatch, tmp_path)
        out = tmp_path / "out"
        tool.stage(tool.Corpus.SCANNED, out, _options(max_pages=1))
        assert sorted(p.name for p in (out / "staged/book").iterdir()) == [
            "p0002.pdf",
            "p0004.pdf",
        ]

    def test_a_dataset_without_one_queries_file_is_refused(self) -> None:
        with pytest.raises(ValueError, match="expected one file under queries/"):
            tool.only_file(["qrels/a", "corpus/b"], "queries/")


class FakeSet:
    def __init__(self, topics: list[Any], rels: list[Any], docs: list[Any] | None = None) -> None:
        self._topics, self._rels, self._docs = topics, rels, docs or []

    def queries_iter(self) -> Any:
        return iter(self._topics)

    def qrels_iter(self) -> Any:
        return iter(self._rels)

    def docs_iter(self) -> Any:
        return iter(self._docs)


def _fake_msmarco() -> dict[str, FakeSet]:
    docs = [Doc(f"D{i}", "u", f"Title {i}" if i != 2 else " ", f"body {i}") for i in range(1, 10)]
    return {
        "msmarco-document": FakeSet([], [], docs),
        "msmarco-document/trec-dl-2019/judged": FakeSet(
            [Topic("1", "first\nquery"), Topic("9", "unjudged")],
            [Rel("1", "D1", 2, "0"), Rel("1", "D2", 0, "0")],
        ),
        "msmarco-document/trec-dl-2020/judged": FakeSet(
            [Topic("2", "second")], [Rel("2", "D3", 1, "0")]
        ),
        "msmarco-document/dev": FakeSet(
            [Topic("3", "dev a"), Topic("4", "dev b")],
            [Rel("3", "D4", 1, "0"), Rel("4", "D5", 1, "0")],
        ),
    }


class TestNotes:
    def test_documents_queries_and_graded_judgments(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        sets = _fake_msmarco()
        monkeypatch.setattr(tool, "load_dataset", lambda name: sets[name])
        assert tool.main(["notes", str(tmp_path), "--dev-queries", "1", "--distractors", "2"]) == 0
        staged = sorted(p.name for p in (tmp_path / "staged").iterdir())
        assert {"D1.md", "D2.md", "D3.md", "D4.md"} <= set(staged)
        assert len(staged) == 6
        assert (tmp_path / "staged/D1.md").read_text(encoding="utf-8") == "# Title 1\n\nbody 1\n"
        assert (tmp_path / "staged/D2.md").read_text(encoding="utf-8") == "body 2\n"
        assert _lines(tmp_path, "queries.tsv") == ["1\tfirst query", "2\tsecond", "3\tdev a"]
        assert _lines(tmp_path, "qrels.tsv") == [
            "1 0 D1.md 2",
            "1 0 D2.md 0",
            "2 0 D3.md 1",
            "3 0 D4.md 1",
        ]
        assert _lines(tmp_path, "strata.tsv") == ["1\tdl2019", "2\tdl2020", "3\tdev"]
        printed = capsys.readouterr().out
        assert f"notes: 6 files, 3 queries, 4 qrels in {tmp_path}" in printed
        assert f"Copy the contents of {tmp_path / 'staged'}/ into the documents folder" in printed
        assert "then run `lilbee sync`" in printed

    def test_a_query_id_in_two_sets_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sets = _fake_msmarco()
        sets["msmarco-document/dev"] = FakeSet([Topic("1", "again")], [Rel("1", "D4", 1, "0")])
        monkeypatch.setattr(tool, "load_dataset", lambda name: sets[name])
        with pytest.raises(ValueError, match="query id 1 is in two sets"):
            tool.stage(tool.Corpus.NOTES, tmp_path, _options())

    def test_select_docs_keeps_judged_and_samples_the_rest_by_seed(self) -> None:
        docs = [Doc(f"D{i}", "", "", "") for i in range(50)]
        picked = tool.select_docs(docs, {"D3", "D40"}, 5, seed=7)
        ids = [d.doc_id for d in picked]
        assert ids[:2] == ["D3", "D40"]
        assert len(ids) == 7 and len(set(ids)) == 7
        assert [d.doc_id for d in tool.select_docs(docs, {"D3", "D40"}, 5, seed=7)] == ids
        assert [d.doc_id for d in tool.select_docs(docs, {"D3", "D40"}, 5, seed=8)] != ids

    def test_select_docs_with_fewer_docs_than_the_sample(self) -> None:
        docs = [Doc("D1", "", "", ""), Doc("D2", "", "", "")]
        assert len(tool.select_docs(docs, set(), 10, seed=0)) == 2
