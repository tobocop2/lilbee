"""A library this version opened stays writable by 0.6.90, which does not know the newer columns."""

from __future__ import annotations

import pyarrow as pa
import pytest
from lancedb.db import LanceDBConnection

from lilbee.core.config import CHUNKS_TABLE, SOURCES_TABLE, cfg
from lilbee.data.store import (
    ChunkWrite,
    FailedPage,
    HeldOut,
    HeldRecord,
    SourceType,
    Store,
)

# The ``_sources`` columns 0.6.90 does not know, so its rows leave them NULL.
_NEWER_COLUMNS = ["held_inputs", "held_client_reason", "ocr_page_failures", "partly_read"]
_STAT_COLUMNS = ["size_bytes", "mtime_ns", "stat_captured_ns"]
_KINDS_OF_0690 = {None, "failed", "removed"}
_PAGE = FailedPage.ocr(2, recovered=False)
_RETRY = HeldRecord(HeldOut.RETRY, "new", "the engine is down", client_reason="no engine")
_FAILED = HeldRecord(HeldOut.FAILED, "new", "no text extracted (0 chunks)")


@pytest.fixture()
def config(tmp_path):
    """A Config whose data root and index are both under *tmp_path*."""
    return cfg.model_copy(update={"data_root": tmp_path, "lancedb_dir": tmp_path / "lancedb"})


def _index(store: Store, name: str, pages: list[FailedPage] | None = None) -> None:
    record = {
        "source": name,
        "content_type": "text",
        "chunk_type": "raw",
        "page_start": 0,
        "page_end": 0,
        "line_start": 0,
        "line_end": 0,
        "chunk": f"{name} text",
        "chunk_index": 0,
        "vector": [0.1] * cfg.embedding_dim,
    }
    write = ChunkWrite(name, "h1", [record], needs_cleanup=True, ocr_page_failures=pages or [])
    store.write_chunks_batch([write])


def _table(config, name: str = SOURCES_TABLE):
    """A table of the library at *config*, opened without a Store, so nothing upgrades it."""
    return LanceDBConnection(str(config.lancedb_dir)).open_table(name)


def _library_of_0690(config, *names: str) -> None:
    """Make a library that holds *names* and has the ``_sources`` columns of 0.6.90."""
    store = Store(config)
    for name in names:
        _index(store, name)
    _table(config).drop_columns(_NEWER_COLUMNS)


def _library_a_candidate_upgraded(config) -> None:
    """Make a library with the ``partly_read`` column as 0.6.900rc1 and rc2 added it."""
    store = Store(config)
    _index(store, "scan.pdf", [_PAGE])
    _index(store, "clean.pdf")
    sources = _table(config)
    sources.drop_columns(["partly_read"])
    sources.add_columns({"partly_read": "ocr_page_failures IS NOT NULL"})
    sources.create_scalar_index("partly_read", index_type="BITMAP")
    assert _required(config) == ["partly_read"]


def _write_as_0690(config, name: str) -> None:
    """Put a source row as 0.6.90 does: a merge on the id, without the newer columns."""
    sources = _table(config)
    row = {
        "source_id": f"id-of-{name}",
        "path": name,
        "file_hash": "h1",
        "ingested_at": "2026-12-01T00:00:00+00:00",
        "chunk_count": 1,
        "source_type": SourceType.DOCUMENT.value,
        **dict.fromkeys(_STAT_COLUMNS, 1),
    }
    merge = sources.merge_insert("source_id").when_matched_update_all()
    rows = pa.Table.from_pylist([row], schema=sources.schema)
    merge.when_not_matched_insert_all().execute(rows)


def _required(config) -> list[str]:
    return [field.name for field in _table(config).schema if not field.nullable]


def _definitions(config) -> dict[str, tuple[pa.DataType, bool]]:
    return {field.name: (field.type, field.nullable) for field in _table(config).schema}


def _stored_kinds(config) -> set[str | None]:
    return {row["held_out"] for row in _table(config).search().limit(None).to_list()}


def _names(store: Store) -> list[str]:
    return sorted(source["filename"] for source in store.get_sources())


class TestColumns:
    def test_an_upgraded_library_takes_a_row_of_the_older_version(self, config):
        _library_of_0690(config, "one.txt")
        assert _names(Store(config)) == ["one.txt"]

        _write_as_0690(config, "three.txt")

        assert _names(Store(config)) == ["one.txt", "three.txt"]

    def test_a_library_a_candidate_upgraded_is_repaired_when_opened(self, config):
        _library_a_candidate_upgraded(config)
        sources = _table(config).search().limit(None).to_list()
        chunks = _table(config, CHUNKS_TABLE).version

        store = Store(config)
        assert store.partly_read_sources(5) == ({"scan.pdf": [_PAGE]}, 1)

        assert _required(config) == []
        assert _table(config).search().limit(None).to_list() == sources
        assert _table(config, CHUNKS_TABLE).version == chunks
        indexed = [i for i in _table(config).list_indices() if i.columns == ["partly_read"]]
        assert [i.index_type for i in indexed] == ["Bitmap"]
        _write_as_0690(config, "three.txt")
        assert _names(Store(config)) == ["clean.pdf", "scan.pdf", "three.txt"]

    def test_a_row_of_the_older_version_counts_as_read_in_full(self, config):
        _library_a_candidate_upgraded(config)
        Store(config).get_sources()

        _write_as_0690(config, "three.txt")

        store = Store(config)
        assert store.partly_read_sources(5) == ({"scan.pdf": [_PAGE]}, 1)
        assert store.source_summary(5).partly_read == 1
        [row] = [row for row in store.get_sources() if row["filename"] == "three.txt"]
        assert row["partly_read"] is None

    @pytest.mark.parametrize("missing", [_NEWER_COLUMNS, _STAT_COLUMNS], ids=["0.6.90", "older"])
    def test_an_upgraded_library_has_the_columns_of_a_new_one(self, config, tmp_path, missing):
        _index(Store(config), "one.txt")
        new = _definitions(config)
        _table(config).drop_columns(missing)

        assert _names(Store(config)) == ["one.txt"]

        assert _definitions(config) == new

    def test_an_open_of_a_repaired_library_writes_nothing(self, config):
        _library_a_candidate_upgraded(config)
        Store(config).get_sources()
        version = _table(config).version

        Store(config).get_sources()

        assert _table(config).version == version


class TestRetryRecords:
    def test_a_retry_is_stored_as_a_kind_the_older_version_reads(self, config):
        store = Store(config)
        store.hold_failed({"a.txt": _RETRY, "b.txt": _FAILED})

        assert _stored_kinds(config) <= _KINDS_OF_0690
        assert store.held_records() == {"a.txt": _RETRY, "b.txt": _FAILED}

    def test_a_stored_retry_of_a_candidate_is_converted_when_opened(self, config):
        store = Store(config)
        _index(store, "a.txt")
        store.hold_failed({"a.txt": _FAILED, "b.txt": _FAILED})
        _table(config).update(where="path LIKE '%a.txt'", values={"held_out": "retry"})

        store = Store(config)

        assert store.held_records()["a.txt"].kind is HeldOut.RETRY
        assert store.held_records()["b.txt"] == _FAILED
        assert _stored_kinds(config) == {"failed"}
        assert _names(store) == ["a.txt"]

    def test_a_removal_by_the_older_version_drops_the_retry(self, config):
        """0.6.90 keeps the value of a column it does not know when it rewrites a row."""
        store = Store(config)
        store.hold_failed({"a.txt": _RETRY})
        _table(config).update(where="true", values={"held_out": "removed"})

        assert store.held_records() == {"a.txt": HeldRecord(HeldOut.REMOVED, "new", _RETRY.reason)}

    def test_a_removal_keeps_a_client_reason_that_is_its_reason(self, config):
        store = Store(config)
        removal = HeldRecord(HeldOut.REMOVED, "new", "removed", client_reason="removed")
        store.hold_failed({"a.txt": removal})

        assert store.held_records() == {"a.txt": removal}

    def test_a_retry_does_not_count_as_a_file_that_failed_at_its_hash(self, config):
        store = Store(config)
        store.hold_failed({"a.txt": _RETRY, "b.txt": _FAILED})
        version = store.sources_version()

        assert store.sources_by_hash(["new"], version=version) == {"new": ["b.txt"]}
