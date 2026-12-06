"""The index pass optimizes a table once it gathered 10 small fragments, read from the table."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import pytest
from lancedb.table import LanceTable

from lilbee.core.config import CHUNKS_TABLE, SOURCES_TABLE, cfg
from lilbee.data.store import Store
from lilbee.data.store import core as store_core
from tests.test_store import _make_indexable_records, _make_records

_DUE = store_core._OPTIMIZE_MIN_SMALL_FRAGMENTS


@pytest.fixture()
def store(tmp_path):
    return Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb_test"}))


def _small_fragments(store: Store, name: str) -> int:
    table = store.open_table(name)
    assert table is not None
    stats = cast("dict[str, Any]", table.stats())
    return int(stats["fragment_stats"]["num_small_fragments"])


def _grow_to(store: Store, name: str, target: int, write: Callable[[int], None]) -> None:
    """Write one batch at a time until *name* holds exactly *target* small fragments."""
    step = 0
    write(step)
    while _small_fragments(store, name) < target:
        step += 1
        write(step)
    assert _small_fragments(store, name) == target


def _add_chunks(store: Store) -> Callable[[int], None]:
    return lambda step: store.add_chunks(_make_records(1))


def _upsert_source(store: Store) -> Callable[[int], None]:
    return lambda step: store.upsert_source(f"doc{step}.md", f"hash{step}", 1)


_UNINDEXED_DUE = store_core._OPTIMIZE_MIN_UNINDEXED_ROWS


def _unindexed(store: Store) -> set[int]:
    """The rows each chunks index misses, one entry per distinct count."""
    table = store.open_table(CHUNKS_TABLE)
    assert table is not None
    counts = {table.index_stats(i.name).num_unindexed_rows for i in table.list_indices()}
    assert counts
    return counts


class _FakeTable:
    """A table that answers the two stats calls the optimize trigger reads."""

    def __init__(self, *, fragments: int, small: int, unindexed: dict[str, int]) -> None:
        self._stats = {"fragment_stats": {"num_fragments": fragments, "num_small_fragments": small}}
        self._unindexed = unindexed

    def stats(self) -> dict[str, Any]:
        return self._stats

    def list_indices(self) -> list[Any]:
        return [SimpleNamespace(name=name) for name in self._unindexed]

    def index_stats(self, name: str) -> Any:
        return SimpleNamespace(num_unindexed_rows=self._unindexed[name])


class TestUnindexedRows:
    def test_the_due_count_of_unindexed_rows_is_one_thousand(self):
        assert _UNINDEXED_DUE == 1000

    def test_one_large_write_optimizes_the_index_pass(self, store):
        store.add_chunks(_make_records())
        store.ensure_fts_index()
        store.add_chunks(_make_records(_UNINDEXED_DUE))
        assert _small_fragments(store, CHUNKS_TABLE) < _DUE
        store.ensure_fts_index()
        assert _unindexed(store) == {0}

    def test_one_write_just_below_the_unindexed_count_is_skipped(self, store):
        store.add_chunks(_make_records())
        store.ensure_fts_index()
        store.add_chunks(_make_records(_UNINDEXED_DUE - 1))
        with mock.patch.object(LanceTable, "optimize", autospec=True) as optimize:
            store.ensure_fts_index()
        optimize.assert_not_called()
        assert _unindexed(store) == {_UNINDEXED_DUE - 1}

    def test_a_table_with_no_index_is_not_due_by_unindexed_rows(self):
        table = _FakeTable(fragments=1, small=1, unindexed={})
        assert store_core._optimize_is_due(cast("LanceTable", table)) is False

    def test_the_small_fragment_stat_decides_not_the_fragment_total(self):
        table = _FakeTable(fragments=_DUE * 5, small=_DUE - 1, unindexed={"a": 0})
        assert store_core._optimize_is_due(cast("LanceTable", table)) is False
        table = _FakeTable(fragments=_DUE, small=_DUE, unindexed={"a": 0})
        assert store_core._optimize_is_due(cast("LanceTable", table)) is True

    def test_one_index_behind_makes_the_table_due(self):
        table = _FakeTable(fragments=1, small=1, unindexed={"a": 0, "b": _UNINDEXED_DUE})
        assert store_core._optimize_is_due(cast("LanceTable", table)) is True


class TestForcedFtsPass:
    def test_force_folds_rows_into_an_index_with_no_vector_index(self, store):
        store.add_chunks(_make_records())
        store.ensure_fts_index()
        for _ in range(3):
            store.add_chunks(_make_records(2))
        assert _unindexed(store) == {6}
        store.ensure_fts_index(force=True)
        assert _unindexed(store) == {0}


class TestChunksFts:
    def test_the_due_count_is_ten(self):
        assert _DUE == 10

    def test_the_index_pass_skips_below_the_due_count_and_runs_at_it(self, store):
        store.add_chunks(_make_records())
        store.ensure_fts_index()
        _grow_to(store, CHUNKS_TABLE, _DUE - 1, _add_chunks(store))
        with mock.patch.object(LanceTable, "optimize", autospec=True) as optimize:
            store.ensure_fts_index()
        optimize.assert_not_called()

        store.add_chunks(_make_records(1))
        assert _small_fragments(store, CHUNKS_TABLE) == _DUE
        real = LanceTable.optimize
        with mock.patch.object(LanceTable, "optimize", autospec=True, side_effect=real) as optimize:
            store.ensure_fts_index()
        optimize.assert_called_once()
        assert _small_fragments(store, CHUNKS_TABLE) < _DUE

    def test_a_new_process_reads_the_count_from_the_table(self, store):
        store.add_chunks(_make_records())
        store.ensure_fts_index()
        _grow_to(store, CHUNKS_TABLE, _DUE, _add_chunks(store))
        fresh = Store(store._config)
        with mock.patch.object(LanceTable, "optimize", autospec=True) as optimize:
            fresh.ensure_fts_index()
        optimize.assert_called_once()

    def test_a_skipped_pass_leaves_the_new_rows_outside_the_index(self, store):
        store.add_chunks(_make_records())
        store.ensure_fts_index()
        store.add_chunks(_make_records(1))
        store.ensure_fts_index()
        table = store.open_table(CHUNKS_TABLE)
        assert table is not None
        unindexed = [table.index_stats(i.name).num_unindexed_rows for i in table.list_indices()]
        assert unindexed
        assert set(unindexed) == {1}


class TestChunksVector:
    def _indexed(self, store: Store) -> None:
        cfg_ = store._config
        cfg_.ann_index_threshold = 50
        store.add_chunks(_make_indexable_records(256, cfg_.embedding_dim))
        store.ensure_fts_index()
        assert store.ensure_vector_index() is True

    def test_the_pass_skips_below_the_due_count_and_says_so(self, store):
        self._indexed(store)
        with mock.patch.object(LanceTable, "optimize", autospec=True) as optimize:
            assert store.ensure_vector_index() is False
        optimize.assert_not_called()

    def test_the_pass_runs_at_the_due_count(self, store):
        self._indexed(store)
        _grow_to(store, CHUNKS_TABLE, _DUE, _add_chunks(store))
        with mock.patch.object(LanceTable, "optimize", autospec=True) as optimize:
            assert store.ensure_vector_index() is True
        optimize.assert_called_once()

    def test_force_optimizes_below_the_due_count(self, store):
        self._indexed(store)
        with mock.patch.object(LanceTable, "optimize", autospec=True) as optimize:
            assert store.ensure_vector_index(force=True) is True
        optimize.assert_called_once()


class TestSources:
    def test_the_pass_skips_below_the_due_count_and_runs_at_it(self, store):
        _grow_to(store, SOURCES_TABLE, _DUE - 1, _upsert_source(store))
        with mock.patch.object(store_core, "prune_old_versions") as prune:
            store.optimize_sources()
        prune.assert_not_called()

        store.upsert_source("one-more.md", "hash", 1)
        assert _small_fragments(store, SOURCES_TABLE) == _DUE
        with mock.patch.object(store_core, "prune_old_versions") as prune:
            store.optimize_sources()
        prune.assert_called_once()
