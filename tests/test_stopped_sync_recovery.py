"""A sync that resumes after a stop finishes the passes and removals the stop left."""

from __future__ import annotations

from unittest import mock

import pytest

from lilbee.core.config import CHUNKS_TABLE, PAGE_TEXTS_TABLE, SOURCES_TABLE, cfg
from lilbee.data.ingest import pipeline
from lilbee.data.store import HeldOut, HeldRecord, SourceType, Store, core
from lilbee.runtime.progress import noop_callback
from tests.conftest import make_citation


@pytest.fixture()
def store(tmp_path):
    return Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb_test"}))


def _chunks(source: str) -> list[dict]:
    return [
        {
            "source": source,
            "content_type": "text",
            "chunk_type": "raw",
            "page_start": 0,
            "page_end": 0,
            "line_start": 0,
            "line_end": 0,
            "chunk": "some text",
            "chunk_index": 0,
            "vector": [0.1] * cfg.embedding_dim,
        }
    ]


def _index(store: Store, source: str) -> None:
    store.add_chunks(_chunks(source))
    store.upsert_source(source, f"hash-{source}", 1)


async def _pass(store: Store, *, indexed_anything: bool) -> None:
    with (
        mock.patch.object(pipeline, "_update_concept_graph", new=mock.AsyncMock()),
        mock.patch.object(pipeline, "_update_wiki", new=mock.AsyncMock()),
        mock.patch.object(pipeline, "_show_current_paths_in_wiki"),
        mock.patch("lilbee.retrieval.entities.lifecycle.ensure_entities"),
    ):
        await pipeline._run_post_ingest_passes(
            store,
            indexed_anything=indexed_anything,
            cluster_added=[],
            cluster_updated=[],
            cluster_removed=[],
            touched=set(),
            cancel=None,
            on_progress=noop_callback,
        )


async def test_the_next_sync_builds_the_indexes_for_files_a_stopped_sync_indexed(store):
    _index(store, "a.md")
    assert not store.indexes_current()

    await _pass(store, indexed_anything=False)

    assert store.indexes_current()


async def test_a_sync_with_nothing_new_builds_no_index(store):
    _index(store, "a.md")
    await _pass(store, indexed_anything=True)
    with mock.patch.object(store, "ensure_fts_index") as build:
        await _pass(store, indexed_anything=False)
    assert build.call_count == 0


@pytest.mark.usefixtures("optimize_due")
async def test_a_file_indexed_after_the_pass_owes_the_indexes_again(store):
    _index(store, "a.md")
    await _pass(store, indexed_anything=True)
    _index(store, "b.md")
    assert not store.indexes_current()

    await _pass(store, indexed_anything=False)

    assert store.indexes_current()


async def test_a_pass_that_stops_in_the_index_build_leaves_the_indexes_owed(store):
    _index(store, "a.md")
    await _pass(store, indexed_anything=True)
    _index(store, "b.md")
    with (
        mock.patch.object(store, "ensure_fts_index", side_effect=RuntimeError("stopped")),
        pytest.raises(RuntimeError, match="stopped"),
    ):
        await _pass(store, indexed_anything=False)
    assert not store.indexes_current()


async def test_a_search_that_refreshes_the_text_index_leaves_no_index_owed(store):
    _index(store, "a.md")
    await _pass(store, indexed_anything=True)

    store.ensure_fts_index(blocking=False)

    assert store.indexes_current()


async def test_a_corpus_past_the_vector_threshold_owes_the_vector_index_it_lacks(tmp_path):
    config = cfg.model_copy(
        update={"lancedb_dir": tmp_path / "lancedb_test", "ann_index_threshold": 1}
    )
    store = Store(config)
    _index(store, "a.md")
    with mock.patch.object(store, "_build_vector_index", return_value=False) as build:
        await _pass(store, indexed_anything=False)
    assert build.call_count == 1
    assert not store.indexes_current()


async def test_an_unusable_index_registry_owes_the_indexes(store):
    _index(store, "a.md")
    await _pass(store, indexed_anything=True)
    with mock.patch.object(core, "_index_registry", return_value=None):
        assert not store.indexes_current()


def test_a_chunk_table_with_no_rows_owes_no_index(store):
    _index(store, "a.md")
    store.remove_documents(["a.md"])
    assert store.open_table(CHUNKS_TABLE) is not None
    assert store.indexes_current()


def test_an_index_without_statistics_leaves_no_row_unindexed():
    table = mock.MagicMock()
    table.index_stats.return_value = None
    assert core._unindexed_rows(table, "chunk_idx") == 0


def _listed(store: Store) -> list[str]:
    return [record["filename"] for record in store.get_sources()]


def _stop_removal(store: Store, names: list[str], held=None) -> None:
    with (
        mock.patch.object(store, "_delete_rows_of_unlocked", side_effect=RuntimeError("stopped")),
        pytest.raises(RuntimeError, match="stopped"),
    ):
        store.remove_documents(names, held)


def test_a_removal_that_stopped_before_its_rows_went_is_not_listed(store):
    _index(store, "a.md")
    _stop_removal(store, ["a.md"])
    assert _listed(store) == []


def test_the_next_sync_finishes_a_removal_that_stopped(store):
    _index(store, "a.md")
    _stop_removal(store, ["a.md"])
    assert store.count_chunks() == 1

    store.finish_removals()

    assert store.count_chunks() == 0
    assert store.source_ids(["a.md"], SourceType.DOCUMENT) == {}


def test_a_removal_that_holds_a_file_out_is_finished_and_keeps_its_hold(store):
    _index(store, "a.md")
    held = {"a.md": HeldRecord(HeldOut.REMOVED, "hash-a.md", "removed")}
    _stop_removal(store, ["a.md"], held)
    assert _listed(store) == []

    store.finish_removals()

    assert store.count_chunks() == 0
    assert store.held_records()["a.md"].kind is HeldOut.REMOVED


def test_finishing_removals_leaves_listed_sources_alone(store):
    _index(store, "a.md")
    _index(store, "b.md")
    _stop_removal(store, ["a.md"])

    store.finish_removals()

    assert _listed(store) == ["b.md"]
    assert store.count_chunks() == 1


async def test_a_sync_scan_finishes_a_stopped_removal(store):
    _index(store, "a.md")
    _stop_removal(store, ["a.md"])
    with (
        mock.patch.object(pipeline, "discover_corpus", side_effect=RuntimeError("scanned")),
        pytest.raises(RuntimeError, match="scanned"),
    ):
        pipeline._scan_corpus(
            store, None, mock.MagicMock(), force_rebuild=False, prune_ignored=False
        )
    assert store.count_chunks() == 0


async def test_a_fan_out_sync_finishes_a_stopped_removal_before_its_workers_start(store):
    _index(store, "a.md")
    _stop_removal(store, ["a.md"])
    with (
        mock.patch.object(pipeline, "run_workers", side_effect=RuntimeError("workers")),
        mock.patch.object(pipeline, "_forget_missing_in_wiki"),
        pytest.raises(RuntimeError, match="workers"),
    ):
        await pipeline._sync_across_workers(
            [],
            store,
            options=mock.MagicMock(),
            quiet=True,
            on_progress=lambda *args: None,
            cancel=None,
        )
    assert store.count_chunks() == 0


def test_a_store_with_no_tables_owes_nothing_and_finishes_nothing(store):
    store.finish_removals()
    assert store.indexes_current()
    assert store.open_table(SOURCES_TABLE) is None


def test_finishing_a_removal_that_already_finished_changes_nothing(store):
    _index(store, "a.md")
    held = {"a.md": HeldRecord(HeldOut.REMOVED, "hash-a.md", "removed")}
    store.remove_documents(["a.md"], held)
    version = store.sources_version()

    store.finish_removals()

    assert store.sources_version() == version
    assert store.held_records()["a.md"].kind is HeldOut.REMOVED


def _cite(store: Store, source: str) -> None:
    store.add_citations([make_citation(source_filename=source)])


def _cited(store: Store, source: str) -> int:
    return len(store.get_citations_for_source(source))


def test_finishing_a_stopped_removal_keeps_the_row_a_citation_names(store):
    _index(store, "a.md")
    _cite(store, "a.md")
    _stop_removal(store, ["a.md"])

    store.finish_removals()

    assert store.count_chunks() == 0
    assert _cited(store, "a.md") == 1


def test_every_later_sync_keeps_the_row_of_a_cited_removal(store):
    _index(store, "a.md")
    _cite(store, "a.md")
    store.remove_documents(["a.md"])

    store.finish_removals()
    store.finish_removals()

    assert _listed(store) == []
    assert _cited(store, "a.md") == 1


def test_a_removal_that_stopped_between_its_two_unlistings_is_finished(store):
    _index(store, "a.md")
    _index(store, "b.md")
    held = {"a.md": HeldRecord(HeldOut.REMOVED, "hash-a.md", "removed")}
    with (
        mock.patch.object(store, "_unlist_unlocked", side_effect=RuntimeError("stopped")),
        pytest.raises(RuntimeError, match="stopped"),
    ):
        store.remove_documents(["a.md", "b.md"], held)
    assert _listed(store) == ["b.md"]
    assert store.count_chunks() == 2

    store.finish_removals()

    assert _listed(store) == ["b.md"]
    assert store.count_chunks() == 1
    assert store.held_records()["a.md"].kind is HeldOut.REMOVED


def test_a_removal_that_stopped_between_tables_is_finished_in_every_table(store):
    _index(store, "a.md")
    store.add_page_texts([{"source": "a.md", "page": 1, "text": "t", "content_type": "text"}])
    with (
        mock.patch.object(core, "_PER_SOURCE_TABLES", (CHUNKS_TABLE,)),
        mock.patch.object(store, "_drop_source_rows_unlocked", side_effect=RuntimeError("stopped")),
        pytest.raises(RuntimeError, match="stopped"),
    ):
        store.remove_documents(["a.md"])
    assert store.count_chunks() == 0
    assert store.open_table(PAGE_TEXTS_TABLE).count_rows() == 1

    store.finish_removals()

    assert store.open_table(PAGE_TEXTS_TABLE).count_rows() == 0


def test_a_removal_that_stopped_before_its_source_row_went_drops_it_next(store):
    _index(store, "a.md")
    with (
        mock.patch.object(store, "_drop_source_rows_unlocked", side_effect=RuntimeError("stopped")),
        pytest.raises(RuntimeError, match="stopped"),
    ):
        store.remove_documents(["a.md"])
    assert store.count_chunks() == 0
    assert store.source_ids(["a.md"], SourceType.DOCUMENT) != {}

    store.finish_removals()

    assert store.source_ids(["a.md"], SourceType.DOCUMENT) == {}
