"""A library this version opened stays writable by 0.6.90, which does not know the newer columns."""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import contextmanager
from unittest import mock

import pyarrow as pa
import pytest
from lancedb.db import LanceDBConnection
from lancedb.table import LanceTable

from lilbee.core.config import CHUNKS_TABLE, SOURCES_TABLE, cfg
from lilbee.data.store import (
    ChunkWrite,
    FailedPage,
    HeldOut,
    HeldRecord,
    SourceType,
    Store,
)
from lilbee.data.store import core as core_mod
from lilbee.runtime.lock import LibraryUnlockableError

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


def _library_a_candidate_upgraded(config, held: dict[str, HeldRecord] | None = None) -> None:
    """Make a library with the ``partly_read`` column as 0.6.900rc1 and rc2 added it."""
    store = Store(config)
    _index(store, "scan.pdf", [_PAGE])
    _index(store, "clean.pdf")
    store.hold_failed(held or {})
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


# What a folder without write permission and a disk without free space raise.
_REFUSALS = [
    PermissionError(13, "Permission denied"),
    RuntimeError("lance error: No space left on device"),
]


@pytest.fixture(params=_REFUSALS, ids=["read-only", "full-disk"])
def refused(request):
    """Refuse one kind of change to a table while the block runs."""

    @contextmanager
    def refusing(method: str = "alter_columns"):
        with mock.patch.object(LanceTable, method, side_effect=request.param):
            yield

    return refusing


# Holds the write lock of a library until its input closes, or until its time is over.
_WRITER = """
import os, sys, threading
from pathlib import Path
from lilbee.runtime.lock import write_lock
with write_lock(Path(sys.argv[1])):
    threading.Timer(float(sys.argv[2]), os._exit, [0]).start()
    print("held", flush=True)
    sys.stdin.read()
    os._exit(0)
"""
_WRITER_HOLDS_S = 20


@contextmanager
def _writer_in_another_process(config):
    """A process that holds the write lock of the library at *config* while the block runs."""
    command = [sys.executable, "-c", _WRITER, str(config.lancedb_dir), str(_WRITER_HOLDS_S)]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8"
    ) as writer:
        assert writer.stdout.readline().strip() == "held"
        yield writer
        writer.stdin.close()


def _versions(config) -> tuple[int, int]:
    return _table(config).version, _table(config, CHUNKS_TABLE).version


class TestALibraryThatCannotBeWritten:
    def test_it_opens_for_reading_and_says_that_the_repair_waits(self, config, refused, caplog):
        _library_a_candidate_upgraded(config)
        events = []
        store = Store(config, on_upgrade=lambda kind, event: events.append(event))

        with refused(), caplog.at_level("WARNING"):
            assert _names(store) == ["clean.pdf", "scan.pdf"]
            hits = store.search([0.1] * cfg.embedding_dim, top_k=5, query_text="clean.pdf text")
            assert {hit.source for hit in hits} == {"clean.pdf", "scan.pdf"}

        assert _required(config) == ["partly_read"]
        assert "is open for reading" in caplog.text
        assert events == []

    @pytest.mark.parametrize("build", ["ensure_fts_index", "ensure_title_fts_index"])
    def test_an_index_build_of_a_query_is_skipped(self, config, refused, build):
        _library_a_candidate_upgraded(config)
        store = Store(config)

        with refused():
            getattr(store, build)(blocking=False)
            with pytest.raises(LibraryUnlockableError):
                getattr(store, build)(blocking=True)

    def test_a_write_is_refused_with_the_reason_and_changes_nothing(self, config, refused):
        _library_a_candidate_upgraded(config)
        store = Store(config)
        with refused():
            before = store.get_sources(), _versions(config)

            with pytest.raises(LibraryUnlockableError, match="disk has free space") as refusal:
                _index(store, "new.txt")

            assert str(config.lancedb_dir) in str(refusal.value)
            assert (store.get_sources(), _versions(config)) == before

    def test_a_refused_write_says_why_the_repair_failed(self, config):
        _library_a_candidate_upgraded(config)
        denied = PermissionError(13, "Permission denied")
        with mock.patch.object(LanceTable, "alter_columns", side_effect=denied):
            store = Store(config)

            with pytest.raises(LibraryUnlockableError, match=r"\[Errno 13\] Permission denied\. "):
                _index(store, "new.txt")

    def test_the_next_write_repairs_it_first(self, config, refused):
        _library_a_candidate_upgraded(config)
        store = Store(config)
        with refused():
            store.get_sources()

        store.delete_source("clean.pdf")

        assert _required(config) == []
        _write_as_0690(config, "three.txt")
        assert _names(Store(config)) == ["scan.pdf", "three.txt"]

    def test_the_next_open_that_can_write_repairs_it(self, config, refused):
        _library_a_candidate_upgraded(config)
        with refused():
            Store(config).get_sources()

        assert _names(Store(config)) == ["clean.pdf", "scan.pdf"]

        assert _required(config) == []

    @pytest.mark.parametrize("same_store", [True, False], ids=["next-write", "next-open"])
    def test_a_repair_that_stopped_half_way_is_finished(self, config, refused, same_store):
        """The columns are done and the retry record is not, so the repair is still owed."""
        _library_a_candidate_upgraded(config, held={"scan.pdf": _FAILED})
        _table(config).update(where="path LIKE '%scan.pdf'", values={"held_out": "retry"})
        store = Store(config)
        with refused("update"):
            assert store.held_records()["scan.pdf"].kind is HeldOut.RETRY
            with pytest.raises(LibraryUnlockableError):
                store.hold_failed({"b.txt": _FAILED})
        assert _required(config) == []
        assert "retry" in _stored_kinds(config)

        store = store if same_store else Store(config)
        store.hold_failed({"b.txt": _FAILED})

        assert _stored_kinds(config) <= _KINDS_OF_0690
        assert store.held_records()["scan.pdf"].kind is HeldOut.RETRY
        assert store.held_records()["b.txt"] == _FAILED

    def test_the_chunk_settings_wait_for_a_read_that_can_store_them(self, config, refused):
        _library_a_candidate_upgraded(config)
        store = Store(config)

        with refused():
            assert store.chunk_drift({"chunk_size": 512}) == []
        assert store.chunk_stamp() is None

        assert store.chunk_drift({"chunk_size": 512}) == []
        assert store.chunk_stamp() == {"chunk_size": 512}

    def test_a_writer_in_another_process_does_not_hold_up_the_open(self, config, monkeypatch):
        _library_a_candidate_upgraded(config)
        monkeypatch.setattr(core_mod, "_READ_LOCK_TIMEOUT", 0.05)
        store = Store(config)

        with _writer_in_another_process(config) as writer:
            assert _names(store) == ["clean.pdf", "scan.pdf"]
            assert _required(config) == ["partly_read"]
            assert writer.poll() is None

        store.delete_source("clean.pdf")
        assert _required(config) == []

    def test_a_repair_runs_one_time(self, config, refused):
        _library_a_candidate_upgraded(config)
        store = Store(config)
        with refused():
            store.get_sources()
        repair = mock.Mock(wraps=core_mod._admit_older_version)

        with mock.patch.object(core_mod, "_admit_older_version", repair):
            store.delete_source("clean.pdf")
            store.delete_source("scan.pdf")

        assert repair.call_count == 1

    @pytest.mark.skipif(
        sys.platform == "win32" or os.geteuid() == 0, reason="folder modes do not bind this user"
    )
    def test_a_folder_without_write_permission_opens_and_answers(self, config):
        _library_a_candidate_upgraded(config)
        modes = {p: p.stat().st_mode for p in [config.lancedb_dir, *config.lancedb_dir.rglob("*")]}
        for path, mode in modes.items():
            path.chmod(mode & ~0o222)
        try:
            store = Store(config)
            assert _names(store) == ["clean.pdf", "scan.pdf"]
            assert store.search([0.1] * cfg.embedding_dim, top_k=5)
            with pytest.raises((OSError, RuntimeError)):
                _index(store, "new.txt")
        finally:
            for path, mode in modes.items():
                path.chmod(mode)
        assert _names(Store(config)) == ["clean.pdf", "scan.pdf"]
        assert _required(config) == []
