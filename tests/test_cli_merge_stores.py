"""Tests for the `lilbee merge-stores` CLI command."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from lilbee.cli import app
from lilbee.data.store import Store
from tests.test_store_merge import _config, _slice

runner = CliRunner()


@pytest.fixture(autouse=True)
def data_root(tmp_path, monkeypatch):
    """A data root of this test alone, so the merge target is under tmp_path."""
    root = tmp_path / "library"
    monkeypatch.setenv("LILBEE_DATA", str(root))
    return root


def _target(root: Path) -> Path:
    return root / "data" / "lancedb"


class TestMergeStoresCommand:
    def test_merges_the_slices_into_this_data_folder(self, tmp_path, data_root):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        second = _slice(tmp_path, "b", {"z.md": "gamma"})

        result = runner.invoke(app, ["--json", "merge-stores", str(first.store), str(second.store)])

        assert result.exit_code == 0, result.output
        report = json.loads(result.output)
        assert report == {
            "partitions": 2,
            "sources": 2,
            "chunks": 2,
            "pages": 2,
            "absent": ["x.md", "z.md"],
            "target": str(_target(data_root)),
        }
        merged = Store(
            _config(tmp_path, "library").model_copy(update={"lancedb_dir": _target(data_root)})
        )
        assert merged.count_chunks() == 2

    def test_prints_a_line_in_text_mode(self, tmp_path, data_root):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})

        result = runner.invoke(app, ["merge-stores", str(first.store)])

        assert result.exit_code == 0, result.output
        assert "Merged 1 store(s): 1 source(s), 1 chunks" in " ".join(result.output.split())

    def test_a_conflict_exits_one_and_leaves_no_library(self, tmp_path, data_root):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        second = _slice(tmp_path, "b", {"x.md": "changed"})

        result = runner.invoke(app, ["--json", "merge-stores", str(first.store), str(second.store)])

        assert result.exit_code == 1
        assert "x.md has different content" in json.loads(result.output)["error"]
        assert not _target(data_root).exists()

    def test_the_corpus_option_refuses_a_file_in_no_slice(self, tmp_path, data_root):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "x.md").write_text("alpha", encoding="utf-8")
        (corpus / "y.md").write_text("beta", encoding="utf-8")

        result = runner.invoke(
            app, ["--json", "merge-stores", str(first.store), "--corpus", str(corpus)]
        )

        assert result.exit_code == 1
        assert "first: y.md" in json.loads(result.output)["error"]

    def test_an_unreadable_store_is_an_error_not_a_traceback(self, tmp_path, monkeypatch):
        def unreadable(*_args, **_kwargs):
            raise PermissionError("store is unreadable")

        monkeypatch.setattr("lilbee.cli.commands.merge.merge_stores", unreadable)

        result = runner.invoke(app, ["--json", "merge-stores", str(tmp_path)])

        assert result.exit_code == 1
        assert json.loads(result.output) == {"error": "store is unreadable"}

    def test_the_slices_are_read_against_this_hosts_documents_folder(self, tmp_path, data_root):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        documents = data_root / "documents"
        documents.mkdir(parents=True)
        (documents / "x.md").write_text("alpha, edited", encoding="utf-8")

        result = runner.invoke(app, ["--json", "merge-stores", str(first.store)])

        assert result.exit_code == 1
        assert "x.md changed on disk" in json.loads(result.output)["error"]
        assert not _target(data_root).exists()

    def test_data_dir_picks_the_folder_the_library_is_written_to(self, tmp_path, data_root):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        chosen = tmp_path / "chosen"

        result = runner.invoke(
            app, ["--json", "merge-stores", str(first.store), "--data-dir", str(chosen)]
        )

        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["target"] == str(_target(chosen))
        assert _target(chosen).is_dir()
        assert not _target(data_root).exists()

    def test_global_picks_the_global_folder_the_library_is_written_to(
        self, tmp_path, data_root, monkeypatch
    ):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        global_root = tmp_path / "global"
        monkeypatch.setattr("lilbee.core.system.default_data_dir", lambda: global_root)

        result = runner.invoke(app, ["--json", "merge-stores", str(first.store), "--global"])

        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["target"] == str(_target(global_root))
        assert not _target(data_root).exists()

    def test_global_and_data_dir_together_are_refused(self, tmp_path, data_root):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})

        result = runner.invoke(
            app,
            ["merge-stores", str(first.store), "--global", "--data-dir", str(tmp_path / "chosen")],
        )

        assert result.exit_code != 0
        assert not _target(data_root).exists()

    def test_a_source_with_no_file_here_is_named_in_text_mode(self, tmp_path, data_root):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})

        result = runner.invoke(app, ["merge-stores", str(first.store)])

        assert result.exit_code == 0, result.output
        text = " ".join(result.output.split())
        assert "1 source file(s) are not under" in text
        assert "first: x.md" in text

    def test_the_absent_names_are_listed_up_to_five_and_separated_by_commas(
        self, tmp_path, data_root
    ):
        names = [f"n{number}.md" for number in range(1, 7)]
        first = _slice(tmp_path, "a", dict.fromkeys(names, "alpha"))

        result = runner.invoke(app, ["merge-stores", str(first.store)])

        assert result.exit_code == 0, result.output
        text = " ".join(result.output.split())
        assert "6 source file(s) are not under" in text
        assert "first: n1.md, n2.md, n3.md, n4.md, n5.md" in text
        assert "n6.md" not in text

    def test_a_merge_with_every_file_here_prints_no_absent_line(self, tmp_path, data_root):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        documents = data_root / "documents"
        documents.mkdir(parents=True)
        (documents / "x.md").write_text("alpha", encoding="utf-8")

        result = runner.invoke(app, ["merge-stores", str(first.store)])

        assert result.exit_code == 0, result.output
        assert "not under" not in result.output
