"""The merge of stores built from slices of one corpus."""

from __future__ import annotations

import hashlib
from pathlib import Path

import lancedb
import pytest

from lilbee.core.config import CHUNKS_TABLE, META_TABLE, PAGE_TEXTS_TABLE, SOURCES_TABLE, cfg
from lilbee.data.store import ChunkWrite, SourceType, Store
from lilbee.data.store.lance_helpers import open_committed
from lilbee.data.store.merge import (
    MergeError,
    MergeRefused,
    MergeSummary,
    Partition,
    _kept_batches,
    merge_stores,
)

DIM = cfg.embedding_dim
NO_CORPUS_ROOT = Path("/nowhere")


def _config(tmp_path: Path, name: str):
    root = tmp_path / name
    return cfg.model_copy(
        update={
            "data_root": root,
            "data_dir": root,
            "lancedb_dir": root / "lancedb",
            "linked_roots": {},
        }
    )


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _write(store: Store, files: dict[str, str], source_type: SourceType = SourceType.DOCUMENT):
    items = [
        ChunkWrite(
            name,
            _digest(text),
            [
                {
                    "source": name,
                    "content_type": "text",
                    "chunk_type": "raw",
                    "page_start": 0,
                    "page_end": 0,
                    "line_start": 0,
                    "line_end": 0,
                    "chunk": text,
                    "chunk_index": 0,
                    "vector": [0.1] * DIM,
                }
            ],
            needs_cleanup=False,
            page_texts=[{"source": name, "page": 1, "text": text, "content_type": "text"}],
            source_type=source_type,
        )
        for name, text in files.items()
    ]
    store.write_chunks_batch(items)


def _slice(tmp_path: Path, name: str, files: dict[str, str]) -> Partition:
    """A finished store holding *files*, one chunk and one page each."""
    config = _config(tmp_path, name)
    _write(Store(config), files)
    return Partition(config.lancedb_dir, tmp_path / name / "documents")


def _table(partition: Partition, name: str):
    return lancedb.connect(str(partition.store)).open_table(name)


def _merge(tmp_path: Path, *parts: Partition, corpus: Path | None = None) -> MergeSummary:
    return merge_stores(
        list(parts), tmp_path / "merged" / "lancedb", corpus_root=tmp_path / "docs", corpus=corpus
    )


def _merged(tmp_path: Path) -> Partition:
    return Partition(tmp_path / "merged" / "lancedb", NO_CORPUS_ROOT)


def _tree(path: Path) -> dict[str, str]:
    return {
        p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }


class TestMerge:
    def test_every_row_of_every_slice_is_in_the_merged_store(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha", "y.md": "beta"})
        second = _slice(tmp_path, "b", {"z.md": "gamma"})

        summary = _merge(tmp_path, first, second)

        assert summary == MergeSummary(
            partitions=2, sources=3, chunks=3, pages=3, absent=("x.md", "y.md", "z.md")
        )
        merged = _merged(tmp_path)
        paths = sorted(row["path"] for row in _table(merged, SOURCES_TABLE).search().to_list())
        assert paths == ["x.md", "y.md", "z.md"]
        texts = sorted(row["chunk"] for row in _table(merged, CHUNKS_TABLE).search().to_list())
        assert texts == ["alpha", "beta", "gamma"]

    def test_the_merged_store_has_one_identity_row_and_current_indexes(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        second = _slice(tmp_path, "b", {"z.md": "gamma"})

        _merge(tmp_path, first, second)

        merged = _merged(tmp_path)
        assert _table(merged, META_TABLE).count_rows() == 1
        store = Store(_config(tmp_path, "merged").model_copy(update={"lancedb_dir": merged.store}))
        assert store.indexes_current() is True
        found = store.search([0.1] * DIM, top_k=5, query_text="alpha")
        assert {chunk.source for chunk in found} == {"x.md", "z.md"}

    def test_a_path_with_one_content_in_two_slices_is_kept_once(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha", "y.md": "beta"})
        second = _slice(tmp_path, "b", {"y.md": "beta", "z.md": "gamma"})

        summary = _merge(tmp_path, first, second)

        assert (summary.sources, summary.chunks, summary.pages) == (3, 3, 3)
        merged = _merged(tmp_path)
        assert _table(merged, SOURCES_TABLE).count_rows() == 3

    def test_a_path_with_two_contents_is_refused_and_named(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        second = _slice(tmp_path, "b", {"x.md": "changed"})

        with pytest.raises(MergeRefused, match=r"x\.md has different content"):
            _merge(tmp_path, first, second)

        assert not (tmp_path / "merged" / "lancedb").exists()

    def test_the_slices_are_not_changed(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        second = _slice(tmp_path, "b", {"z.md": "gamma"})
        before = [_tree(first.store), _tree(second.store)]

        _merge(tmp_path, first, second)

        assert [_tree(first.store), _tree(second.store)] == before

    def test_a_slice_with_no_pages_merges_with_one_that_has_them(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        second = _slice(tmp_path, "b", {"z.md": "gamma"})
        lancedb.connect(str(first.store)).drop_table(PAGE_TEXTS_TABLE)

        summary = _merge(tmp_path, first, second)

        assert (summary.chunks, summary.pages) == (2, 1)

    def test_slices_with_no_pages_make_no_page_table(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        lancedb.connect(str(first.store)).drop_table(PAGE_TEXTS_TABLE)

        summary = _merge(tmp_path, first)

        assert summary.pages == 0
        assert (
            open_committed(lancedb.connect(str(_merged(tmp_path).store)), PAGE_TEXTS_TABLE) is None
        )

    def test_a_wiki_page_row_and_its_chunks_are_left_out(self, tmp_path):
        config = _config(tmp_path, "a")
        store = Store(config)
        _write(store, {"x.md": "alpha"})
        _write(store, {"wiki/p.md": "page"}, SourceType.WIKI)
        part = Partition(config.lancedb_dir, NO_CORPUS_ROOT)

        summary = _merge(tmp_path, part)

        assert (summary.sources, summary.chunks) == (1, 1)

    def test_an_absolute_path_under_a_root_is_stored_relative(self, tmp_path):
        first = _slice(tmp_path, "a", {f"{tmp_path}/a/documents/x.md": "alpha"})
        second = _slice(tmp_path, "b", {f"{tmp_path}/docs/y.md": "beta"})
        elsewhere = _slice(tmp_path, "c", {"/opt/linked/z.md": "gamma"})

        _merge(tmp_path, first, second, elsewhere)

        paths = _table(_merged(tmp_path), SOURCES_TABLE).search().to_list()
        assert sorted(row["path"] for row in paths) == ["/opt/linked/z.md", "x.md", "y.md"]

    def test_a_root_name_inside_a_longer_folder_name_is_not_stripped(self, tmp_path):
        first = _slice(tmp_path, "a", {f"{tmp_path}/a/documents-more/x.md": "alpha"})

        _merge(tmp_path, first)

        paths = _table(_merged(tmp_path), SOURCES_TABLE).search().to_list()
        assert [row["path"] for row in paths] == [f"{tmp_path}/a/documents-more/x.md"]


class TestRefusals:
    @pytest.mark.parametrize("reverse", [False, True])
    def test_a_conflict_is_refused_whichever_slice_comes_first(self, tmp_path, reverse):
        first = _slice(tmp_path, "a", {"x.md": "alpha", "y.md": "beta"})
        second = _slice(tmp_path, "b", {"y.md": "other", "x.md": "alpha"})
        parts = [second, first] if reverse else [first, second]

        with pytest.raises(MergeRefused, match=r"y\.md has different content"):
            _merge(tmp_path, *parts)

    def test_a_conflict_in_the_third_slice_is_refused(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        second = _slice(tmp_path, "b", {"y.md": "beta"})
        third = _slice(tmp_path, "c", {"x.md": "other", "y.md": "beta"})

        with pytest.raises(MergeRefused, match=r"x\.md has different content"):
            _merge(tmp_path, first, second, third)

    def test_no_slice_is_refused(self, tmp_path):
        with pytest.raises(MergeRefused, match="no partition"):
            _merge(tmp_path)

    def test_a_missing_store_is_refused(self, tmp_path):
        with pytest.raises(MergeRefused, match="no store at"):
            _merge(tmp_path, Partition(tmp_path / "gone", NO_CORPUS_ROOT))

    def test_a_folder_that_is_no_store_is_refused(self, tmp_path):
        (tmp_path / "empty").mkdir()

        with pytest.raises(MergeRefused, match="not a finished store"):
            _merge(tmp_path, Partition(tmp_path / "empty", NO_CORPUS_ROOT))

    @pytest.mark.parametrize(
        ("field", "other", "named"),
        [
            ("embedding_model", {"embedding_model": "other/model"}, "other/model"),
            ("embedding_dim", {"embedding_dim": 24}, "24"),
            ("chunk_settings", {"chunk_settings": {"chunk_size": 256}}, "256"),
        ],
    )
    def test_another_identity_is_refused_with_both_values(self, tmp_path, field, other, named):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        second = _slice(tmp_path, "b", {"z.md": "gamma"})
        config = _config(tmp_path, "b").model_copy(
            update={k: v for k, v in other.items() if k != "chunk_settings"}
        )
        Store(config).restamp_meta(other.get("chunk_settings"))

        with pytest.raises(MergeRefused, match=field) as refused:
            _merge(tmp_path, first, second)

        assert named in str(refused.value)
        assert str(first.store) in str(refused.value)
        assert not (tmp_path / "merged" / "lancedb").exists()

    def test_another_schema_version_is_refused_with_both_values(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        second = _slice(tmp_path, "b", {"z.md": "gamma"})
        current = _table(first, META_TABLE).to_arrow().to_pylist()[0]["schema_version"]
        _table(second, META_TABLE).update(values={"schema_version": current + 1})

        with pytest.raises(
            MergeRefused, match=rf"schema_version differs: {current} .*{current + 1}"
        ):
            _merge(tmp_path, first, second)

        assert not (tmp_path / "merged" / "lancedb").exists()

    def test_chunk_settings_in_another_key_order_are_the_same_settings(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        second = _slice(tmp_path, "b", {"z.md": "gamma"})
        Store(_config(tmp_path, "a")).restamp_meta({"chunk_size": 512, "overlap": 100})
        Store(_config(tmp_path, "b")).restamp_meta({"overlap": 100, "chunk_size": 512})

        assert _merge(tmp_path, first, second).sources == 2

    def test_the_identity_row_records_chunk_settings_in_name_order(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        Store(_config(tmp_path, "a")).restamp_meta({"b": 1, "a": 2})
        assert _table(first, META_TABLE).to_arrow().to_pylist()[0]["chunk_settings"] == (
            '{"a": 2, "b": 1}'
        )
        _table(first, META_TABLE).update(values={"chunk_settings": '{"b": 1, "a": 2}'})

        _merge(tmp_path, first)

        merged = _table(_merged(tmp_path), META_TABLE).to_arrow().to_pylist()
        assert [row["chunk_settings"] for row in merged] == ['{"a": 2, "b": 1}']

    def test_a_source_with_no_hash_is_a_slice_that_died(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        _table(first, SOURCES_TABLE).update(where="path = 'x.md'", values={"file_hash": ""})

        with pytest.raises(MergeRefused, match=r"a[/\\]lancedb did not finish x\.md"):
            _merge(tmp_path, first)

    def test_a_source_whose_chunk_count_disagrees_is_a_slice_that_died(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        _table(first, SOURCES_TABLE).update(where="path = 'x.md'", values={"chunk_count": 4})

        with pytest.raises(MergeRefused, match=r"did not finish x\.md"):
            _merge(tmp_path, first)

    def test_chunks_of_a_source_never_recorded_are_a_slice_that_died(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha", "y.md": "beta"})
        _table(first, SOURCES_TABLE).delete("path = 'y.md'")

        with pytest.raises(MergeRefused, match="never recorded"):
            _merge(tmp_path, first)

    def test_a_file_changed_on_disk_since_the_slice_read_it_is_refused(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        (first.corpus_root).mkdir()
        (first.corpus_root / "x.md").write_text("alpha, edited", encoding="utf-8")

        with pytest.raises(MergeRefused, match=r"x\.md changed on disk since"):
            _merge(tmp_path, first)

        assert not (tmp_path / "merged" / "lancedb").exists()

    def test_a_file_as_the_slice_read_it_merges(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha", "y.md": "beta"})
        first.corpus_root.mkdir()
        (first.corpus_root / "x.md").write_text("alpha", encoding="utf-8")

        assert _merge(tmp_path, first).sources == 2

    def test_a_held_out_source_with_a_hash_is_not_a_slice_that_died(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        _table(first, SOURCES_TABLE).update(
            where="path = 'x.md'", values={"chunk_count": 0, "held_out": "removed"}
        )

        assert _merge(tmp_path, first).sources == 1

    def test_a_held_out_source_with_no_hash_is_a_slice_that_died(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        _table(first, SOURCES_TABLE).update(
            where="path = 'x.md'", values={"file_hash": "", "held_out": "removed"}
        )

        with pytest.raises(MergeRefused, match=r"did not finish x\.md"):
            _merge(tmp_path, first)

    @pytest.mark.parametrize("kind", ["failed", "removed"])
    def test_a_source_held_out_with_no_hash_is_carried_as_it_is(self, tmp_path, kind):
        first = _slice(tmp_path, "a", {"x.md": "alpha", "y.md": "beta"})
        ids = {
            row["path"]: row["source_id"] for row in _table(first, SOURCES_TABLE).search().to_list()
        }
        _table(first, SOURCES_TABLE).update(
            where="path = 'x.md'", values={"file_hash": None, "chunk_count": 0, "held_out": kind}
        )
        _table(first, CHUNKS_TABLE).delete(f"source_id = '{ids['x.md']}'")
        first.corpus_root.mkdir()
        (first.corpus_root / "x.md").write_text("alpha", encoding="utf-8")

        summary = _merge(tmp_path, first)

        assert (summary.sources, summary.chunks) == (2, 1)
        carried = {
            row["path"]: row for row in _table(_merged(tmp_path), SOURCES_TABLE).search().to_list()
        }
        assert (carried["x.md"]["file_hash"], carried["x.md"]["held_out"]) == (None, kind)
        assert summary.absent == ("y.md",)

    def test_a_file_that_cannot_be_read_is_refused_and_named(self, tmp_path, monkeypatch):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        first.corpus_root.mkdir()
        (first.corpus_root / "x.md").write_text("alpha", encoding="utf-8")

        def denied(_file):
            raise PermissionError("permission denied")

        monkeypatch.setattr("lilbee.data.store.merge.file_hash", denied)

        with pytest.raises(MergeRefused, match=r"x\.md cannot be read to check it.*denied"):
            _merge(tmp_path, first)

        assert not (tmp_path / "merged" / "lancedb").exists()

    def test_a_file_under_a_directory_that_cannot_be_searched_is_refused_and_named(
        self, tmp_path, monkeypatch
    ):
        first = _slice(tmp_path, "a", {"sub/x.md": "alpha"})
        (first.corpus_root / "sub").mkdir(parents=True)
        (first.corpus_root / "sub" / "x.md").write_text("alpha", encoding="utf-8")
        is_file = Path.is_file

        def searched(path):
            if path.name == "x.md":
                raise PermissionError("permission denied")
            return is_file(path)

        monkeypatch.setattr(Path, "is_file", searched)

        with pytest.raises(MergeRefused, match=r"sub/x\.md cannot be read to check it.*denied"):
            _merge(tmp_path, first)

        assert not (tmp_path / "merged" / "lancedb").exists()

    def test_a_source_with_no_hash_does_not_end_the_check_of_the_rows_after_it(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha", "y.md": "beta", "z.md": "gamma"})
        _table(first, SOURCES_TABLE).update(
            where="path = 'x.md'",
            values={"file_hash": None, "chunk_count": 0, "held_out": "failed"},
        )
        _table(first, SOURCES_TABLE).update(where="path = 'z.md'", values={"chunk_count": 1})
        first.corpus_root.mkdir()
        (first.corpus_root / "z.md").write_text("gamma, edited", encoding="utf-8")

        with pytest.raises(MergeRefused, match=r"z\.md changed on disk since"):
            _merge(tmp_path, first)

    def test_a_wiki_source_does_not_end_the_check_for_a_died_source_after_it(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha", "y.md": "beta"})
        _table(first, SOURCES_TABLE).update(where="path = 'x.md'", values={"source_type": "wiki"})
        _table(first, SOURCES_TABLE).update(where="path = 'y.md'", values={"file_hash": ""})

        with pytest.raises(MergeRefused, match=r"did not finish y\.md"):
            _merge(tmp_path, first)

    def test_sources_whose_file_is_not_on_this_host_are_listed(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha", "y.md": "beta"})
        second = _slice(tmp_path, "b", {"y.md": "beta", "z.md": "gamma"})
        first.corpus_root.mkdir()
        (first.corpus_root / "x.md").write_text("alpha", encoding="utf-8")

        summary = _merge(tmp_path, first, second)

        assert summary.absent == ("y.md", "z.md")

    def test_a_slice_with_no_chunk_table_has_no_counts(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        lancedb.connect(str(first.store)).drop_table(CHUNKS_TABLE)
        _table(first, SOURCES_TABLE).update(where="path = 'x.md'", values={"chunk_count": 0})

        summary = _merge(tmp_path, first)

        assert summary.chunks == 0

    def test_a_target_that_holds_anything_is_refused_and_left_as_it_was(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        target = tmp_path / "merged" / "lancedb"
        target.mkdir(parents=True)
        (target / "keep.txt").write_text("mine", encoding="utf-8")

        with pytest.raises(MergeRefused, match="already exists and is not empty"):
            _merge(tmp_path, first)

        assert _tree(target) == {"keep.txt": _digest("mine")}

    def test_a_target_that_is_a_file_is_refused(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        target = tmp_path / "merged" / "lancedb"
        target.parent.mkdir()
        target.write_text("file", encoding="utf-8")

        with pytest.raises(MergeRefused, match="not empty"):
            _merge(tmp_path, first)

    def test_an_empty_target_folder_is_filled(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        (tmp_path / "merged" / "lancedb").mkdir(parents=True)

        assert _merge(tmp_path, first).sources == 1

    def test_a_merge_into_the_finished_target_is_refused(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        _merge(tmp_path, first)
        before = _tree(tmp_path / "merged" / "lancedb")

        with pytest.raises(MergeRefused, match="not empty"):
            _merge(tmp_path, first)

        assert _tree(tmp_path / "merged" / "lancedb") == before

    def test_slices_with_another_chunk_table_layout_are_refused(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        second = _slice(tmp_path, "b", {"z.md": "gamma"})
        _table(second, CHUNKS_TABLE).add_columns({"extra": "'x'"})

        with pytest.raises(
            MergeRefused, match=r"chunks table of .*b[/\\]lancedb has another schema"
        ):
            _merge(tmp_path, first, second)

        assert not (tmp_path / "merged" / "lancedb").exists()
        assert not any((tmp_path / "merged").iterdir())

    def test_slices_with_another_source_table_layout_are_refused(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        second = _slice(tmp_path, "b", {"z.md": "gamma"})
        _table(second, SOURCES_TABLE).add_columns({"extra": "'x'"})

        with pytest.raises(MergeRefused, match=r"_sources table of .*b[/\\]lancedb differs"):
            _merge(tmp_path, first, second)

    def test_rows_of_the_sources_left_out_are_not_read_on(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha", "y.md": "beta"})
        ids = {
            row["path"]: row["source_id"] for row in _table(first, SOURCES_TABLE).search().to_list()
        }

        kept = [
            batch.column("chunk").to_pylist()
            for batch in _kept_batches(_table(first, CHUNKS_TABLE), {ids["x.md"]})
        ]

        assert kept == [["beta"]]

    def test_indexes_that_are_not_current_leave_no_target(self, tmp_path, monkeypatch):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        monkeypatch.setattr(Store, "indexes_current", lambda self: False)

        with pytest.raises(MergeError, match="indexes of the merged store"):
            _merge(tmp_path, first)

        assert not (tmp_path / "merged" / "lancedb").exists()

    def test_a_refusal_is_a_merge_error(self):
        assert issubclass(MergeRefused, MergeError)


class TestCorpus:
    def _corpus(self, tmp_path: Path, names: list[str]) -> Path:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        for name in names:
            (corpus / name).write_text(f"body of {name}", encoding="utf-8")
        return corpus

    def test_a_file_in_no_slice_is_refused_and_named(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        corpus = self._corpus(tmp_path, ["x.md", "y.md", "z.md"])

        with pytest.raises(MergeRefused, match=r"2 file\(s\).*first: y\.md, z\.md"):
            _merge(tmp_path, first, corpus=corpus)

        assert not (tmp_path / "merged" / "lancedb").exists()

    def test_a_corpus_every_file_of_which_is_in_a_slice_merges(self, tmp_path):
        first = _slice(tmp_path, "a", {"x.md": "alpha"})
        second = _slice(tmp_path, "b", {"y.md": "beta"})
        corpus = self._corpus(tmp_path, ["x.md", "y.md"])

        assert _merge(tmp_path, first, second, corpus=corpus).sources == 2
