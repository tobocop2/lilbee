"""Tests for the per-page text dataset export/import (lilbee.data.export)."""

import io
import stat
import sys
from pathlib import Path

import pyarrow as pa
import pytest

from lilbee.app import services as svc_mod
from lilbee.core import file_replace
from lilbee.core.config import cfg
from lilbee.core.security import sibling_temp_path
from lilbee.data import export as export_mod
from lilbee.data.export import (
    DatasetFormat,
    _source_meta_from_rows,
    build_page_dataset,
    import_dataset,
    load_page_dataset,
    resolve_format,
    serialize_dataset,
    write_dataset,
)
from lilbee.data.store import EmbeddingModelMismatchError, SourceMeta, SourceType, Store
from tests.conftest import make_mock_services


@pytest.fixture()
def test_config(tmp_path):
    """A Config pointed at a temp LanceDB directory (mutable by tests)."""
    return cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb"})


@pytest.fixture()
def store(test_config):
    """A real Store on a temp LanceDB directory."""
    return Store(test_config)


@pytest.fixture()
def services(store):
    """Install a services container with the real store and a stub embedder."""
    embedder = _StubEmbedder()
    svc_mod.set_services(make_mock_services(store=store, embedder=embedder))
    yield store
    svc_mod.set_services(None)


class _StubEmbedder:
    """Deterministic embedder: every chunk maps to a fixed-dim vector."""

    def embed_batch(self, texts, **_kwargs):
        return [[0.1] * cfg.embedding_dim for _ in texts]


def _reader(table):
    """*table* as a one-pass batch reader, the shape the writers take."""
    return pa.RecordBatchReader.from_batches(
        table.schema, table.to_batches(max_chunksize=export_mod._WRITE_BATCH_ROWS)
    )


def _dataset(store, source=None):
    """The whole export of *store* read into one table."""
    stream = build_page_dataset(store, source)
    return pa.Table.from_batches(list(stream.reader()), stream.schema)


def _chunk(source, page, chunk_index, text):
    return {
        "source": source,
        "content_type": "pdf",
        "chunk_type": "raw",
        "page_start": page,
        "page_end": page,
        "line_start": 0,
        "line_end": 0,
        "chunk": text,
        "chunk_index": chunk_index,
        "vector": [0.1] * cfg.embedding_dim,
    }


def _page(source, page, text, content_type="pdf"):
    return {"source": source, "page": page, "text": text, "content_type": content_type}


class TestResolveFormat:
    def test_explicit_value_wins(self):
        assert resolve_format("jsonl", Path("x.parquet")) == DatasetFormat.JSONL

    def test_suffix_parquet(self):
        assert resolve_format("", Path("data.parquet")) == DatasetFormat.PARQUET

    def test_suffix_jsonl(self):
        assert resolve_format("", Path("data.jsonl")) == DatasetFormat.JSONL

    def test_bad_explicit_value(self):
        with pytest.raises(ValueError, match="Unsupported format"):
            resolve_format("csv", Path("data.parquet"))

    def test_unknown_suffix(self):
        with pytest.raises(ValueError, match="Could not infer format"):
            resolve_format("", Path("data.txt"))


class TestWriteRoundTrip:
    @pytest.mark.parametrize("fmt", [DatasetFormat.PARQUET, DatasetFormat.JSONL])
    def test_round_trip(self, tmp_path, fmt):
        table = pa.Table.from_pylist([_page("a.pdf", 1, "hello"), _page("a.pdf", 2, "world")])
        path = tmp_path / f"pages.{fmt}"
        write_dataset(_reader(table), path, fmt)
        loaded = load_page_dataset(path, fmt)
        assert [(r["source"], r["page"], r["text"]) for r in loaded] == [
            ("a.pdf", 1, "hello"),
            ("a.pdf", 2, "world"),
        ]

    @pytest.mark.parametrize("fmt", [DatasetFormat.PARQUET, DatasetFormat.JSONL])
    def test_round_trip_preserves_source_metadata(self, tmp_path, fmt):
        # The export denormalizes title/authors/created_at onto every page row;
        # the file round trip must carry them back so import restores the source.
        table = pa.Table.from_pylist(
            [
                {
                    **_page("a.pdf", 1, "hello"),
                    "title": "Alpha Paper",
                    "authors": "Ada, Bob",
                    "created_at": "2020-01-01",
                }
            ]
        )
        path = tmp_path / f"pages.{fmt}"
        write_dataset(_reader(table), path, fmt)
        loaded = load_page_dataset(path, fmt)
        meta = _source_meta_from_rows(loaded, "a.pdf")
        assert (meta.title, meta.authors, meta.created_at) == (
            "Alpha Paper",
            "Ada, Bob",
            "2020-01-01",
        )

    @pytest.mark.parametrize("folder_at_the_name", [False, True], ids=["no-folder", "a-folder"])
    def test_an_unwritable_output_names_the_output_path(self, tmp_path, folder_at_the_name):
        # The user gave the output path; the error must not name the temporary file.
        if folder_at_the_name:
            path = tmp_path / "pages.jsonl"
            path.mkdir()
        else:
            path = tmp_path / "no-such-folder" / "pages.jsonl"
        table = pa.Table.from_pylist([_page("a.pdf", 1, "hello")])
        with pytest.raises(OSError) as caught:
            write_dataset(_reader(table), path, DatasetFormat.JSONL)
        assert caught.value.filename == str(path)
        assert caught.value.filename2 is None
        assert f".{path.name}." not in str(caught.value)
        # A folder at the name fails the rename, not the write: the error says so.
        said_rename = "Could not put the finished export there" in str(caught.value)
        assert said_rename is folder_at_the_name
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
            [path.name] if folder_at_the_name else []
        )

    def test_load_missing_file(self, tmp_path):
        with pytest.raises(ValueError, match="Dataset not found"):
            load_page_dataset(tmp_path / "nope.parquet", DatasetFormat.PARQUET)

    def test_jsonl_skips_blank_lines(self, tmp_path):
        path = tmp_path / "pages.jsonl"
        path.write_text('{"source":"a.pdf","page":1,"text":"x","content_type":"pdf"}\n\n')
        assert len(load_page_dataset(path, DatasetFormat.JSONL)) == 1

    def test_bad_row_raises(self, tmp_path):
        path = tmp_path / "pages.jsonl"
        path.write_text('{"source":"a.pdf"}\n')
        with pytest.raises(ValueError, match="missing required"):
            load_page_dataset(path, DatasetFormat.JSONL)


class TestBuildPageDataset:
    def test_clean_path_uses_captured_text(self, store):
        store.add_page_texts([_page("a.pdf", 1, "clean one"), _page("a.pdf", 2, "clean two")])
        store.upsert_source("a.pdf", "h", 2)
        rows = _dataset(store).to_pylist()
        assert [(r["page"], r["text"]) for r in rows] == [(1, "clean one"), (2, "clean two")]

    def test_fallback_reconstructs_from_chunks(self, store):
        # No page texts captured; reconstruct from chunks, ordered by chunk_index.
        store.add_chunks([_chunk("b.pdf", 1, 1, "second"), _chunk("b.pdf", 1, 0, "first")])
        store.upsert_source("b.pdf", "h", 2)
        rows = _dataset(store).to_pylist()
        assert len(rows) == 1
        assert rows[0]["page"] == 1
        assert rows[0]["text"] == "first\nsecond"

    def test_source_filter(self, store):
        store.add_page_texts([_page("a.pdf", 1, "a-text")])
        store.add_page_texts([_page("b.pdf", 1, "b-text")])
        store.upsert_source("a.pdf", "h", 1)
        store.upsert_source("b.pdf", "h", 1)
        rows = _dataset(store, source="b.pdf").to_pylist()
        assert {r["source"] for r in rows} == {"b.pdf"}

    def test_single_source_reconstructs_when_not_captured(self, store):
        # Exporting one source that has chunks but no captured page text
        # reconstructs just that source from its chunks.
        store.add_chunks([_chunk("only-chunks.pdf", 1, 0, "rebuilt body")])
        store.upsert_source("only-chunks.pdf", "h", 1)
        rows = _dataset(store, source="only-chunks.pdf").to_pylist()
        assert [(r["source"], r["text"]) for r in rows] == [("only-chunks.pdf", "rebuilt body")]

    def test_all_sources_scans_page_texts_once(self, store, monkeypatch):
        # Regression (bb-bqg): the all-sources export must read the page-text
        # table in a single Arrow scan, not one filtered query per source. The
        # per-source loop was O(sources) and hung for >25 min on a 346k-source
        # store; the fixed-per-query overhead, not data size, dominated.
        for i in range(5):
            store.add_page_texts([_page(f"s{i}.pdf", 1, f"t{i}")])
            store.upsert_source(f"s{i}.pdf", "h", 1)
        calls: list[str | None] = []
        real = store.page_texts_batches

        def spy(source=None, batch_size=10_000):
            calls.append(source)
            return real(source, batch_size)

        monkeypatch.setattr(store, "page_texts_batches", spy)
        table = _dataset(store)
        assert table.num_rows == 5
        # Exactly one full-table scan (source=None); never a per-source query.
        assert calls == [None]

    def test_orphaned_page_text_without_source_is_excluded(self, store):
        # A page-text row whose source has no tracking record (e.g. the source was
        # removed) is left out: the scan is restricted to get_sources(), matching
        # the universe the old per-source loop walked.
        store.add_page_texts([_page("real.pdf", 1, "kept")])
        store.upsert_source("real.pdf", "h", 1)
        store.add_page_texts([_page("orphan.pdf", 1, "dropped")])  # no upsert_source
        rows = _dataset(store).to_pylist()
        assert {r["source"] for r in rows} == {"real.pdf"}

    def test_mixed_captured_and_reconstructed_sources(self, store):
        # Captured sources come from the single scan; only sources with no
        # captured text fall back to per-source chunk reconstruction.
        store.add_page_texts([_page("cap.pdf", 1, "captured")])
        store.upsert_source("cap.pdf", "h", 1)
        store.add_chunks([_chunk("recon.pdf", 1, 0, "rebuilt")])
        store.upsert_source("recon.pdf", "h", 1)
        rows = _dataset(store).to_pylist()
        assert [(r["source"], r["text"]) for r in rows] == [
            ("cap.pdf", "captured"),
            ("recon.pdf", "rebuilt"),
        ]

    def test_rows_come_in_storage_order(self, store):
        store.add_page_texts(
            [_page("b.pdf", 1, "b1"), _page("a.pdf", 2, "a2"), _page("a.pdf", 1, "a1")]
        )
        store.upsert_source("a.pdf", "h", 2)
        store.upsert_source("b.pdf", "h", 1)
        rows = _dataset(store).to_pylist()
        assert [(r["source"], r["page"]) for r in rows] == [
            ("b.pdf", 1),
            ("a.pdf", 2),
            ("a.pdf", 1),
        ]


class TestStreamedBuild:
    """The page dataset is read and written one batch at a time, never as one table."""

    @pytest.fixture()
    def many(self, store):
        for i in range(6):
            store.add_page_texts([_page(f"s{i}.pdf", p, f"s{i} p{p}") for p in (1, 2)])
            store.upsert_source(f"s{i}.pdf", "h", 2, meta=SourceMeta(f"T{i}", "Ada", "2020"))
        return store

    def test_the_whole_page_table_is_never_scanned_into_one_table(self, many, monkeypatch):
        def boom(*_args, **_kwargs):
            raise AssertionError("the export must stream batches, not scan the whole table")

        monkeypatch.setattr(many, "page_texts_arrow", boom)
        assert _dataset(many).num_rows == 12

    def test_no_batch_exceeds_the_batch_size(self, many, monkeypatch):
        monkeypatch.setattr(export_mod, "_WRITE_BATCH_ROWS", 5)
        sizes = [batch.num_rows for batch in build_page_dataset(many).reader()]
        assert sum(sizes) == 12
        assert max(sizes) <= 5

    def test_rows_are_read_as_the_writer_asks_for_them(self, many, monkeypatch):
        monkeypatch.setattr(export_mod, "_WRITE_BATCH_ROWS", 2)
        stream = build_page_dataset(many)
        reader = stream.reader()
        next(reader)
        # One batch out; the rest is still unread, so the stream holds no more than it handed on.
        assert stream.pages < 12
        assert len(list(reader)) > 0
        assert stream.pages == 12

    def test_totals_count_rows_and_distinct_sources_across_batches(self, many, monkeypatch):
        monkeypatch.setattr(export_mod, "_WRITE_BATCH_ROWS", 3)
        stream = build_page_dataset(many)
        assert sum(batch.num_rows for batch in stream.reader()) == 12
        assert (stream.pages, stream.sources) == (12, 6)

    @staticmethod
    def _rebuilt_store(store, sources, pages):
        """*store* holding *sources* sources of *pages* chunk-only pages each."""
        for i in range(sources):
            name = f"r{i}.pdf"
            store.add_chunks([_chunk(name, p, 0, f"{name} p{p}") for p in range(1, pages + 1)])
            store.upsert_source(name, "h", pages)
        return store

    def test_a_rebuild_flushes_a_table_once_it_holds_a_batch(self, store, monkeypatch):
        monkeypatch.setattr(export_mod, "_WRITE_BATCH_ROWS", 2)
        stream = build_page_dataset(self._rebuilt_store(store, sources=3, pages=2))
        assert not stream.is_empty
        # The first table is out as soon as it holds a batch, not after every source is rebuilt.
        assert stream.pages == 2
        assert sum(batch.num_rows for batch in stream.reader()) == 6

    def test_a_source_with_page_text_and_chunks_is_exported_from_its_page_text(self, store):
        store.add_page_texts([_page("both.pdf", 1, "captured text")])
        store.add_chunks([_chunk("both.pdf", 1, 0, "chunk text")])
        store.upsert_source("both.pdf", "h", 1)
        rows = _dataset(store).to_pylist()
        assert [(r["source"], r["page"], r["text"]) for r in rows] == [
            ("both.pdf", 1, "captured text")
        ]

    def test_a_rebuilt_source_larger_than_a_batch_is_cut_to_the_batch_size(
        self, store, monkeypatch
    ):
        monkeypatch.setattr(export_mod, "_WRITE_BATCH_ROWS", 3)
        stream = build_page_dataset(self._rebuilt_store(store, sources=1, pages=7))
        sizes = [batch.num_rows for batch in stream.reader()]
        assert sum(sizes) == 7
        assert max(sizes) <= 3

    def test_a_second_reader_call_raises_instead_of_returning_stale_rows(self, many):
        stream = build_page_dataset(many)
        assert sum(batch.num_rows for batch in stream.reader()) == 12
        with pytest.raises(RuntimeError, match="already read"):
            stream.reader()

    def test_an_empty_store_is_an_empty_stream(self, store):
        stream = build_page_dataset(store)
        assert stream.is_empty
        assert list(stream.reader()) == []

    def test_a_populated_store_is_not_an_empty_stream(self, many):
        assert not build_page_dataset(many).is_empty

    @pytest.mark.parametrize("fmt", [DatasetFormat.PARQUET, DatasetFormat.JSONL])
    def test_the_written_file_holds_every_row_with_its_metadata(self, tmp_path, many, fmt):
        # Captured sources and a chunk-rebuilt one, across several batches.
        many.add_chunks([_chunk("recon.pdf", 1, 0, "rebuilt a"), _chunk("recon.pdf", 2, 0, "b")])
        many.upsert_source("recon.pdf", "h", 2, meta=SourceMeta("R", "Bo", "2021"))
        many.add_page_texts([_page("orphan.pdf", 1, "dropped")])
        path = tmp_path / f"pages.{fmt}"
        stream = build_page_dataset(many)
        write_dataset(stream.reader(), path, fmt)
        rows = sorted(load_page_dataset(path, fmt), key=lambda r: (r["source"], r["page"]))
        captured = [
            (f"s{i}.pdf", p, f"s{i} p{p}", f"T{i}", "Ada") for i in range(6) for p in (1, 2)
        ]
        recon = [("recon.pdf", 1, "rebuilt a", "R", "Bo"), ("recon.pdf", 2, "b", "R", "Bo")]
        assert [(r["source"], r["page"], r["text"], r["title"], r["authors"]) for r in rows] == (
            sorted(captured + recon, key=lambda t: (t[0], t[1]))
        )
        assert (stream.pages, stream.sources) == (14, 7)

    def test_rebuilt_sources_flush_in_bounded_batches(self, store, monkeypatch):
        monkeypatch.setattr(export_mod, "_WRITE_BATCH_ROWS", 2)
        for i in range(5):
            store.add_chunks([_chunk(f"r{i}.pdf", 1, 0, f"t{i}"), _chunk(f"r{i}.pdf", 2, 0, "x")])
            store.upsert_source(f"r{i}.pdf", "h", 2)
        sizes = [batch.num_rows for batch in build_page_dataset(store).reader()]
        assert (sum(sizes), max(sizes)) == (10, 2)

    def test_a_named_source_reads_only_its_pages(self, many):
        rows = _dataset(many, source="s3.pdf").to_pylist()
        assert [(r["source"], r["page"], r["title"]) for r in rows] == [
            ("s3.pdf", 1, "T3"),
            ("s3.pdf", 2, "T3"),
        ]


class TestSixtyFourBitOffsets:
    """Every string column of an export carries 64-bit offsets.

    A 32-bit `string` column holds at most 2GB, and the concat, metadata append
    and sort in `build_page_dataset` all materialize one array per column, so a
    corpus past that ceiling fails the export outright. A fixture that actually
    crosses 2GB costs the RAM and minutes CI does not have, so what is asserted
    is the type that removes the ceiling, on a table that has been through the
    whole pipeline.
    """

    # Named rather than derived from the table: comparing the schema against
    # itself would pass on a table that had lost its text columns entirely.
    TEXT_COLUMNS = ("source", "text", "content_type", "title", "authors", "created_at")

    def _text_types(self, table):
        return {
            field.name: field.type for field in table.schema if not pa.types.is_integer(field.type)
        }

    def test_captured_scan_is_large_string_through_sort_and_metadata(self, store):
        store.add_page_texts([_page("a.pdf", 1, "one"), _page("a.pdf", 2, "two")])
        store.upsert_source("a.pdf", "h", 2)
        types = self._text_types(_dataset(store))
        assert types == dict.fromkeys(self.TEXT_COLUMNS, pa.large_string())

    def test_reconstructed_rows_are_large_string(self, store):
        # The chunk-reconstructed table is concatenated onto the scanned one, so a
        # 32-bit column here would overflow the concat regardless of the scan.
        store.add_page_texts([_page("cap.pdf", 1, "captured")])
        store.upsert_source("cap.pdf", "h", 1)
        store.add_chunks([_chunk("recon.pdf", 1, 0, "rebuilt")])
        store.upsert_source("recon.pdf", "h", 1)
        types = self._text_types(_dataset(store))
        assert types == dict.fromkeys(self.TEXT_COLUMNS, pa.large_string())

    def test_single_source_export_is_large_string(self, store):
        store.add_page_texts([_page("a.pdf", 1, "one")])
        store.upsert_source("a.pdf", "h", 1)
        types = self._text_types(_dataset(store, source="a.pdf"))
        assert types == dict.fromkeys(self.TEXT_COLUMNS, pa.large_string())

    @pytest.mark.parametrize("fmt", [DatasetFormat.PARQUET, DatasetFormat.JSONL])
    def test_large_string_round_trips_back_to_rows(self, tmp_path, store, fmt):
        # Both writers have to accept the wider type, and the import path has to
        # read back what the export wrote: a table export cannot be fixed by
        # breaking the pair.
        store.add_page_texts([_page("a.pdf", 1, "body text")])
        store.upsert_source("a.pdf", "h", 1)
        path = tmp_path / f"pages.{fmt}"
        write_dataset(build_page_dataset(store).reader(), path, fmt)
        loaded = load_page_dataset(path, fmt)
        assert [(r["source"], r["page"], r["text"]) for r in loaded] == [("a.pdf", 1, "body text")]


class TestColumnarSourceMetadata:
    """The export reads tracked sources columnar, never as Python rows.

    get_sources() returns a dict per source and the old metadata denormalization
    built another dict per source plus a Python list per column. On a corpus of
    8.8M single-page sources that is its own multi-GB cost, independent of the
    encoded output, so it has to come out of the Python heap entirely.
    """

    def test_build_page_dataset_never_reads_sources_as_python_rows(self, store, monkeypatch):
        store.add_page_texts([_page("a.pdf", 1, "one"), _page("a.pdf", 2, "two")])
        store.upsert_source("a.pdf", "h", 2)

        def boom(*_args, **_kwargs):
            raise AssertionError("the export must read sources columnar, not row by row")

        monkeypatch.setattr(store, "get_sources", boom)
        assert _dataset(store).num_rows == 2

    def test_metadata_lands_on_every_page_of_its_source(self, store):
        store.add_page_texts([_page("a.pdf", 1, "one"), _page("a.pdf", 2, "two")])
        store.upsert_source("a.pdf", "h", 2, meta=SourceMeta("Alpha", "Ada", "2020-01-01"))
        rows = _dataset(store).to_pylist()
        assert [(r["page"], r["title"], r["authors"]) for r in rows] == [
            (1, "Alpha", "Ada"),
            (2, "Alpha", "Ada"),
        ]

    def test_a_duplicate_source_row_does_not_multiply_its_pages(self, store):
        # A join fans out on duplicate keys where the dict it replaced took the
        # last one, so a doubled source row (a re-merged shard) would silently
        # export every one of its pages twice.
        from lilbee.data.store import SourceMeta

        store.upsert_source("a.pdf", "h1", 1, meta=SourceMeta("First", "x", "2020"))
        store.add_page_texts([_page("a.pdf", 1, "one")])
        sources = store.open_table("_sources")
        (row,) = sources.to_arrow().to_pylist()
        sources.add([{**row, "file_hash": "h2", "title": "Second", "authors": "y"}])
        rows = _dataset(store).to_pylist()
        assert len(rows) == 1
        # Last wins, as the dict did, and the metadata comes from one row.
        assert (rows[0]["title"], rows[0]["authors"]) == ("Second", "y")

    def test_a_source_without_metadata_joins_to_nulls(self, store):
        # Left outer, not inner: a source row with no captured title must keep its
        # pages rather than drop them out of the export.
        store.add_page_texts([_page("bare.pdf", 1, "text")])
        store.upsert_source("bare.pdf", "h", 1)
        rows = _dataset(store).to_pylist()
        assert len(rows) == 1
        assert rows[0]["title"] in (None, "")


class _CountingSink:
    """A binary sink that keeps each write separate, rather than one buffer.

    Not a BytesIO subclass: subclassing would mean overriding ``write`` against a
    wider signature than it accepts. Good enough for the jsonl writer, which uses
    nothing else; the parquet writer needs a real file object (pyarrow reaches
    for ``closed``), so its test writes into a BytesIO.
    """

    def __init__(self) -> None:
        self.chunks: list[bytes] = []

    @property
    def writes(self) -> int:
        return len(self.chunks)

    def write(self, data: bytes) -> int:
        self.chunks.append(data)
        return len(data)

    def getvalue(self) -> bytes:
        return b"".join(self.chunks)


class TestStreamingWrites:
    """An export is written batch by batch, never assembled whole in memory.

    A full-corpus jsonl export measured ~77GB of peak memory for a 4.15GB file,
    because the old path built a dict per row, joined them into one string and
    then encoded that: three copies of the corpus alive at once. The writers take
    a sink and feed it one batch at a time, so peak memory is a batch, not a
    corpus.
    """

    def _table(self, rows):
        return pa.table(
            {
                "source": pa.array([f"s{i}.pdf" for i in range(rows)], pa.large_string()),
                "page": pa.array(list(range(rows)), pa.int32()),
                "text": pa.array([f"body {i}" for i in range(rows)], pa.large_string()),
                "content_type": pa.array(["pdf"] * rows, pa.large_string()),
            }
        )

    def test_jsonl_writes_once_per_batch_not_once_per_export(self, monkeypatch):
        monkeypatch.setattr(export_mod, "_WRITE_BATCH_ROWS", 2)
        sink = _CountingSink()
        export_mod._write_jsonl(_reader(self._table(5)), sink, None)
        # 5 rows in batches of 2 is three batches; a single write means the whole
        # corpus was assembled before anything reached the sink.
        assert sink.writes == 3
        assert len(sink.getvalue().decode().strip().splitlines()) == 5

    def test_parquet_writes_one_row_group_per_batch(self, monkeypatch):
        import pyarrow.parquet as pq

        monkeypatch.setattr(export_mod, "_WRITE_BATCH_ROWS", 2)
        sink = io.BytesIO()
        export_mod._write_parquet(_reader(self._table(5)), sink, None)
        parquet = pq.ParquetFile(io.BytesIO(sink.getvalue()))
        assert parquet.num_row_groups == 3
        assert parquet.metadata.num_rows == 5

    @pytest.mark.parametrize("fmt", [DatasetFormat.PARQUET, DatasetFormat.JSONL])
    def test_write_dataset_does_not_encode_to_bytes_first(self, tmp_path, monkeypatch, fmt):
        # The file export is the one that handles a full corpus, so it must go
        # straight to the file. Routing it through the byte-returning API is the
        # regression: that is what held a whole encoded corpus in memory.
        def boom(*_args, **_kwargs):
            raise AssertionError("write_dataset must stream to the file, not encode to bytes")

        monkeypatch.setattr(export_mod, "serialize_dataset", boom)
        path = tmp_path / f"pages.{fmt}"
        write_dataset(_reader(self._table(5)), path, fmt)
        assert len(load_page_dataset(path, fmt)) == 5

    @pytest.mark.parametrize("fmt", [DatasetFormat.PARQUET, DatasetFormat.JSONL])
    def test_serialize_and_write_agree(self, tmp_path, fmt):
        # The HTTP download encodes to bytes and the CLI writes a file; both go
        # through the same writer, so the two must not drift.
        table = self._table(5)
        path = tmp_path / f"pages.{fmt}"
        write_dataset(_reader(table), path, fmt)
        assert path.read_bytes() == serialize_dataset(_reader(table), fmt)


class TestImportDataset:
    async def test_round_trip_into_fresh_store(self, services):
        store = services
        rows = [_page("doc.pdf", 1, "page one body"), _page("doc.pdf", 2, "page two body")]
        result = await import_dataset(store, rows)

        assert result.sources == ["doc.pdf"]
        assert result.pages == 2
        assert result.chunks > 0
        # Page texts are preserved with their page numbers.
        assert {r["page"] for r in store.get_page_texts("doc.pdf")} == {1, 2}
        # Source is recorded as detached/imported.
        sources = store.get_sources()
        assert sources[0]["source_type"] == SourceType.IMPORTED
        # Chunks landed and carry the page number.
        chunks = store.get_chunks_by_source("doc.pdf", SourceType.DOCUMENT)
        assert chunks and all(c.page_start in {1, 2} for c in chunks)

    async def test_reimport_replaces(self, services):
        store = services
        await import_dataset(store, [_page("doc.pdf", 1, "first version")])
        await import_dataset(store, [_page("doc.pdf", 1, "second version")])
        assert len(store.get_page_texts("doc.pdf")) == 1

    async def test_dim_mismatch_raises(self, services, test_config):
        store = services
        # Seed a different embedding identity so the gate refuses the import.
        store.add_chunks([_chunk("seed.pdf", 1, 0, "seed")])
        test_config.embedding_model = "ollama/other-model:v1"
        with pytest.raises(EmbeddingModelMismatchError):
            await import_dataset(store, [_page("doc.pdf", 1, "body")])

    async def test_import_uses_single_atomic_batch_write(self, services, monkeypatch):
        # Each source must be written via one locked write_chunks_batch
        # (cleanup + chunks + page texts + source row), not four separate unlocked
        # writes that could destroy the source if one fails mid-way.
        store = services
        batch_calls = 0
        real_batch = store.write_chunks_batch

        def counting_batch(items):
            nonlocal batch_calls
            batch_calls += 1
            return real_batch(items)

        legacy: list[str] = []
        monkeypatch.setattr(store, "write_chunks_batch", counting_batch)
        monkeypatch.setattr(store, "delete_by_source", lambda *a, **k: legacy.append("delete"))
        monkeypatch.setattr(store, "add_chunks", lambda *a, **k: legacy.append("add_chunks"))
        monkeypatch.setattr(store, "add_page_texts", lambda *a, **k: legacy.append("page_texts"))
        monkeypatch.setattr(store, "upsert_source", lambda *a, **k: legacy.append("upsert"))

        await import_dataset(store, [_page("doc.pdf", 1, "body")])

        assert batch_calls == 1
        assert legacy == []  # none of the old per-op unlocked writes were used
        # The atomic write still landed the source as IMPORTED.
        assert store.get_sources()[0]["source_type"] == SourceType.IMPORTED

    async def test_import_stamps_stem_title(self, services):
        # A dataset exported before the metadata columns existed carries none, so
        # the stem-derived title keeps imported chunks visible to the title arm.
        store = services
        await import_dataset(store, [_page("field_notes.pdf", 1, "page body")])
        chunks = store.get_chunks_by_source("field_notes.pdf", SourceType.DOCUMENT)
        assert chunks and all(c.title == "field notes" for c in chunks)
        assert store.get_sources()[0]["title"] == "field notes"

    async def test_import_restores_extraction_metadata_from_the_dataset(self, services):
        """A dataset carrying the metadata columns restores the real extracted
        title/authors/created_at instead of downgrading to the filename stem."""
        store = services
        row = {
            **_page("report_2021.pdf", 1, "page body"),
            "title": "Annual Report",
            "authors": "Ada, Grace",
            "created_at": "2021-05-01",
        }
        await import_dataset(store, [row])
        chunks = store.get_chunks_by_source("report_2021.pdf", SourceType.DOCUMENT)
        assert chunks and all(c.title == "Annual Report" for c in chunks)
        source = store.get_sources()[0]
        assert source["title"] == "Annual Report"
        assert source["authors"] == "Ada, Grace"
        assert source["created_at"] == "2021-05-01"

    async def test_export_round_trips_the_metadata_back_out(self, services):
        """The exported dataset carries each source's metadata on its page rows,
        so an export/import cycle preserves it instead of losing it."""
        store = services
        row = {
            **_page("report_2021.pdf", 1, "page body"),
            "title": "Annual Report",
            "authors": "Ada, Grace",
            "created_at": "2021-05-01",
        }
        await import_dataset(store, [row])
        exported = _dataset(store).to_pylist()
        assert exported
        assert all(r["title"] == "Annual Report" for r in exported)
        assert all(r["authors"] == "Ada, Grace" for r in exported)
        assert all(r["created_at"] == "2021-05-01" for r in exported)


class TestWriteCancellation:
    """A cancelled export must not leave a file that reads as a complete one."""

    @staticmethod
    def _big_table(rows: int = 60_000) -> pa.Table:
        """Wider than one row group, so there is a boundary to stop on."""
        return pa.Table.from_pylist([_page("a.pdf", i, f"text {i}") for i in range(rows)])

    @pytest.mark.parametrize("fmt", [DatasetFormat.PARQUET, DatasetFormat.JSONL])
    def test_a_cancelled_write_removes_the_partial_file(self, tmp_path, fmt):
        import threading

        from lilbee.runtime.cancellation import TaskCancelledError

        path = tmp_path / f"pages.{fmt}"
        cancel = threading.Event()
        cancel.set()  # already cancelled: stop on the first boundary

        with pytest.raises(TaskCancelledError):
            write_dataset(_reader(self._big_table()), path, fmt, cancel)

        assert not path.exists(), "a cancelled export left a partial file behind"

    @staticmethod
    def _interrupt_after(batches: int):
        """A token whose poll raises KeyboardInterrupt, as a second Ctrl-C does, after *batches*."""

        class _SecondCtrlC:
            polls = 0

            def is_set(self) -> bool:
                self.polls += 1
                if self.polls > batches:
                    raise KeyboardInterrupt
                return False

        return _SecondCtrlC()

    @pytest.mark.parametrize("fmt", [DatasetFormat.PARQUET, DatasetFormat.JSONL])
    def test_an_interrupt_mid_write_leaves_nothing_under_the_final_name(self, tmp_path, fmt):
        path = tmp_path / f"pages.{fmt}"

        with pytest.raises(KeyboardInterrupt):
            write_dataset(_reader(self._big_table()), path, fmt, self._interrupt_after(2))

        assert not path.exists(), "an interrupted export left a partial file under its name"
        assert list(tmp_path.iterdir()) == [], "an interrupted export left its temporary file"

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot delete an open file")
    @pytest.mark.parametrize("fmt", [DatasetFormat.PARQUET, DatasetFormat.JSONL])
    def test_a_force_quit_mid_write_removes_the_temporary_file(self, tmp_path, fmt):
        from lilbee.runtime.exit_removals import exit_removals

        path = tmp_path / f"pages.{fmt}"
        seen: dict[str, list[str]] = {}

        def batches():
            table = self._big_table(10)
            yield from table.to_batches()
            seen["before"] = [p.name for p in tmp_path.iterdir()]
            exit_removals.remove_all()  # what the force quit runs before os._exit
            seen["after"] = [p.name for p in tmp_path.iterdir()]
            raise KeyboardInterrupt

        reader = pa.RecordBatchReader.from_batches(self._big_table(1).schema, batches())
        with pytest.raises(KeyboardInterrupt):
            write_dataset(reader, path, fmt)

        assert len(seen["before"]) == 1 and seen["before"][0].endswith(".tmp")
        assert seen["after"] == []

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot delete an open file")
    @pytest.mark.parametrize("fmt", [DatasetFormat.PARQUET, DatasetFormat.JSONL])
    def test_a_force_quit_mid_write_leaves_an_existing_output_alone(self, tmp_path, fmt):
        from lilbee.runtime.exit_removals import exit_removals

        path = tmp_path / f"pages.{fmt}"
        path.write_text("the earlier export", encoding="utf-8")

        def batches():
            yield from self._big_table(10).to_batches()
            exit_removals.remove_all()  # what the force quit runs before os._exit
            raise KeyboardInterrupt

        reader = pa.RecordBatchReader.from_batches(self._big_table(1).schema, batches())
        with pytest.raises(KeyboardInterrupt):
            write_dataset(reader, path, fmt)

        assert path.read_text(encoding="utf-8") == "the earlier export"

    @pytest.mark.parametrize("fmt", [DatasetFormat.PARQUET, DatasetFormat.JSONL])
    def test_two_concurrent_exports_to_one_path_leave_one_whole_export(self, tmp_path, fmt):
        # The MCP server runs sync tools in threads, so two exports can target one
        # path at once. The barrier holds both after their first batch, so both
        # temporary files are open and half written before either finishes.
        import threading
        from concurrent.futures import ThreadPoolExecutor

        barrier = threading.Barrier(2, timeout=30)

        class _MeetAfterBatchOne:
            polls = 0

            def is_set(self) -> bool:
                self.polls += 1
                if self.polls == 2:
                    barrier.wait()
                return False

        rows = 30_000
        tables = {
            tag: pa.Table.from_pylist([_page(f"{tag}.pdf", i, f"{tag} {i}") for i in range(rows)])
            for tag in ("a", "b")
        }
        path = tmp_path / f"pages.{fmt}"
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(write_dataset, _reader(table), path, fmt, _MeetAfterBatchOne())
                for table in tables.values()
            ]
            for future in futures:
                future.result()

        sources = {r["source"] for r in load_page_dataset(path, fmt)}
        assert len(load_page_dataset(path, fmt)) == rows
        assert sources in ({"a.pdf"}, {"b.pdf"})
        assert list(tmp_path.iterdir()) == [path]

    def _refuse_renames(self, monkeypatch, platform: str, refusals: int) -> tuple[list, list]:
        """Make the first *refusals* renames fail as Windows fails one onto a held file."""
        real_replace = file_replace.os.replace
        attempts: list[str] = []
        waits: list[float] = []

        def _replace(src, dst):
            attempts.append(str(src))
            if len(attempts) <= refusals:
                raise PermissionError(13, "Access is denied", src, 5, dst)
            real_replace(src, dst)

        monkeypatch.setattr(file_replace.sys, "platform", platform)
        monkeypatch.setattr(export_mod.os, "replace", _replace)
        monkeypatch.setattr(file_replace.time, "sleep", waits.append)
        return attempts, waits

    def test_a_rename_another_handle_blocks_on_windows_is_tried_again(self, tmp_path, monkeypatch):
        attempts, waits = self._refuse_renames(monkeypatch, "win32", refusals=2)
        path = tmp_path / "pages.jsonl"
        write_dataset(_reader(self._big_table(3)), path, DatasetFormat.JSONL, None)
        assert len(attempts) == 3
        assert waits == [0.2, 0.2], "the export rename wait must stay 0.2 s between attempts"
        assert len(load_page_dataset(path, DatasetFormat.JSONL)) == 3
        assert list(tmp_path.iterdir()) == [path]

    def test_a_rename_blocked_past_the_bound_names_the_export(self, tmp_path, monkeypatch):
        attempts, waits = self._refuse_renames(monkeypatch, "win32", refusals=99)
        path = tmp_path / "pages.jsonl"
        with pytest.raises(PermissionError, match="Could not put the finished export there"):
            write_dataset(_reader(self._big_table(3)), path, DatasetFormat.JSONL, None)
        assert len(attempts) == file_replace._REPLACE_ATTEMPTS
        assert len(waits) == file_replace._REPLACE_ATTEMPTS - 1
        assert list(tmp_path.iterdir()) == []

    def test_a_refused_rename_off_windows_fails_at_once(self, tmp_path, monkeypatch):
        attempts, waits = self._refuse_renames(monkeypatch, "linux", refusals=99)
        path = tmp_path / "pages.jsonl"
        with pytest.raises(PermissionError, match="Could not put the finished export there"):
            write_dataset(_reader(self._big_table(3)), path, DatasetFormat.JSONL, None)
        assert len(attempts) == 1
        assert waits == []
        assert list(tmp_path.iterdir()) == []

    def test_each_retry_waits_before_the_next_attempt(self, tmp_path, monkeypatch):
        attempts, waits = self._refuse_renames(monkeypatch, "win32", refusals=2)
        write_dataset(
            _reader(self._big_table(3)), tmp_path / "pages.jsonl", DatasetFormat.JSONL, None
        )
        assert len(attempts) == 3
        assert len(waits) == 2
        assert all(wait > 0 for wait in waits)

    def test_a_rename_that_fails_for_another_reason_on_windows_is_not_tried_again(
        self, tmp_path, monkeypatch
    ):
        attempts: list[str] = []

        def _replace(src, dst):
            attempts.append(str(src))
            raise OSError(28, "No space left on device", src, None, dst)

        monkeypatch.setattr(file_replace.sys, "platform", "win32")
        monkeypatch.setattr(export_mod.os, "replace", _replace)
        monkeypatch.setattr(file_replace.time, "sleep", lambda _s: None)
        with pytest.raises(OSError, match="No space left"):
            write_dataset(
                _reader(self._big_table(3)), tmp_path / "pages.jsonl", DatasetFormat.JSONL, None
            )
        assert len(attempts) == 1

    @pytest.mark.skipif(sys.platform == "win32", reason="symlinks need a privilege on Windows")
    def test_the_partial_file_is_written_beside_the_real_target_of_a_symlink(
        self, tmp_path, monkeypatch
    ):
        target = tmp_path / "real" / "pages.jsonl"
        target.parent.mkdir()
        link_dir = tmp_path / "links"
        link_dir.mkdir()
        link = link_dir / "pages.jsonl"
        link.symlink_to(target)
        real_replace = file_replace.os.replace
        partial_dirs: list[Path] = []

        def _replace(src, dst):
            partial_dirs.append(Path(src).parent)
            real_replace(src, dst)

        monkeypatch.setattr(export_mod.os, "replace", _replace)
        write_dataset(_reader(self._big_table(3)), link, DatasetFormat.JSONL, None)
        assert partial_dirs == [target.parent.resolve()]

    def test_a_re_export_replaces_the_file_at_the_name(self, tmp_path):
        # Runs on every platform: the mode test below skips Windows, and this is
        # the run that reaches the copy of the old file's mode there.
        path = tmp_path / "pages.jsonl"
        write_dataset(_reader(self._big_table(3)), path, DatasetFormat.JSONL, None)
        write_dataset(_reader(self._big_table(5)), path, DatasetFormat.JSONL, None)
        assert len(load_page_dataset(path, DatasetFormat.JSONL)) == 5
        assert list(tmp_path.iterdir()) == [path]

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits")
    def test_a_re_export_keeps_the_mode_of_the_file_it_replaces(self, tmp_path):
        path = tmp_path / "pages.jsonl"
        write_dataset(_reader(self._big_table(3)), path, DatasetFormat.JSONL, None)
        path.chmod(0o600)
        write_dataset(_reader(self._big_table(5)), path, DatasetFormat.JSONL, None)
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert len(load_page_dataset(path, DatasetFormat.JSONL)) == 5

    @pytest.mark.skipif(sys.platform == "win32", reason="symlinks need a privilege on Windows")
    @pytest.mark.parametrize("target_exists", [True, False], ids=["link", "dangling-link"])
    def test_an_export_over_a_symlink_writes_through_it(self, tmp_path, target_exists):
        # Opening the path followed the link, also a dangling one, and created or
        # replaced its target; the link must stay a link.
        target = tmp_path / "real" / "pages.jsonl"
        target.parent.mkdir()
        if target_exists:
            write_dataset(_reader(self._big_table(3)), target, DatasetFormat.JSONL, None)
        link = tmp_path / "pages.jsonl"
        link.symlink_to(target)
        write_dataset(_reader(self._big_table(5)), link, DatasetFormat.JSONL, None)
        assert link.is_symlink()
        assert link.resolve() == target.resolve()
        assert len(load_page_dataset(target, DatasetFormat.JSONL)) == 5
        assert sorted(p.name for p in target.parent.iterdir()) == ["pages.jsonl"]

    def test_an_export_over_a_symlink_loop_fails_with_eloop(self, tmp_path):
        # Opening the path failed with ELOOP; the export must too, not crash or
        # replace a link in the loop. Windows makes a link only with the right to.
        import errno

        path, other = tmp_path / "pages.jsonl", tmp_path / "other.jsonl"
        try:
            path.symlink_to(other)
            other.symlink_to(path)
        except OSError:
            pytest.skip("this host grants no right to make a symlink")
        with pytest.raises(OSError) as caught:
            write_dataset(_reader(self._big_table(3)), path, DatasetFormat.JSONL, None)
        assert (caught.value.errno, caught.value.filename) == (errno.ELOOP, str(path))
        assert path.is_symlink() and other.is_symlink()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["other.jsonl", "pages.jsonl"]

    def test_the_temporary_file_is_opened_exclusive(self, tmp_path, monkeypatch):
        # Pin the random name, then put another writer's file there first: the
        # export must refuse it, not truncate it, and must not remove it.
        monkeypatch.setattr("lilbee.core.security.secrets.token_hex", lambda n: "ab" * n)
        path = tmp_path / "pages.jsonl"
        theirs = sibling_temp_path(path)
        theirs.write_text("another writer's file", encoding="utf-8")
        with pytest.raises(FileExistsError) as caught:
            write_dataset(_reader(self._big_table(3)), path, DatasetFormat.JSONL, None)
        assert caught.value.filename == str(path)
        assert theirs.read_text(encoding="utf-8") == "another writer's file"
        assert not path.exists()

    @pytest.mark.parametrize("fmt", [DatasetFormat.PARQUET, DatasetFormat.JSONL])
    def test_an_interrupt_mid_write_keeps_the_previous_export(self, tmp_path, fmt):
        path = tmp_path / f"pages.{fmt}"
        write_dataset(_reader(self._big_table(3)), path, fmt, None)
        previous = path.read_bytes()

        with pytest.raises(KeyboardInterrupt):
            write_dataset(_reader(self._big_table()), path, fmt, self._interrupt_after(2))

        assert path.read_bytes() == previous
        assert list(tmp_path.iterdir()) == [path]

    @pytest.mark.parametrize("fmt", [DatasetFormat.PARQUET, DatasetFormat.JSONL])
    def test_an_unset_token_writes_the_whole_dataset(self, tmp_path, fmt):
        import threading

        path = tmp_path / f"pages.{fmt}"
        write_dataset(_reader(self._big_table()), path, fmt, threading.Event())
        assert path.exists()
        assert len(load_page_dataset(path, fmt)) == 60_000

    def test_an_empty_table_still_writes_a_readable_file(self, tmp_path):
        """The row-group loop does not run with no rows, so the footer differs
        from write_table. The export path cannot reach this (the build refuses
        an empty dataset first), but the file must still be valid."""
        empty = pa.Table.from_pylist([], schema=self._big_table(1).schema)
        path = tmp_path / "empty.parquet"
        write_dataset(_reader(empty), path, DatasetFormat.PARQUET, None)
        assert path.exists()
        assert len(load_page_dataset(path, DatasetFormat.PARQUET)) == 0

    def test_the_parquet_writer_output_is_unchanged_by_the_batching(self, tmp_path):
        """The stop boundary comes from driving ParquetWriter per row group
        rather than calling write_table; the bytes must not move."""
        import pyarrow.parquet as pq

        table = self._big_table(30_000)
        ours = tmp_path / "ours.parquet"
        write_dataset(_reader(table), ours, DatasetFormat.PARQUET, None)

        reference = io.BytesIO()
        pq.write_table(table, reference, row_group_size=export_mod._WRITE_BATCH_ROWS)
        assert ours.read_bytes() == reference.getvalue()
