"""The keyword probe's row count, lazy index build, score scale and failure log."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from lilbee.core.config import cfg
from lilbee.data.store import Store, core

_QUERY = "pump seal"
_STORE_LOGGER = "lilbee.data.store.core"
_TEXTS = [
    "pump seal pump seal pump seal wear log",
    "the pump seal needs a new gasket",
    "pump seal kit lists",
    "replace the pump seal yearly",
    "check the pump seal visually",
    "pump seal torque values",
    "pump seal supplier details",
    "pump seal storage notes",
]


def _record(index: int, text: str) -> dict[str, Any]:
    return {
        "source": "manual.md",
        "content_type": "text",
        "chunk_type": "raw",
        "page_start": 0,
        "page_end": 0,
        "line_start": 0,
        "line_end": 0,
        "chunk": text,
        "chunk_index": index,
        "vector": [0.5] * cfg.embedding_dim,
        "title": "Manual",
    }


def _indexed_store(tmp_path: Path) -> Store:
    store = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb"}))
    store.add_chunks([_record(index, text) for index, text in enumerate(_TEXTS)])
    store.ensure_fts_index()
    return store


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return _indexed_store(tmp_path)


def test_the_probe_returns_five_rows_by_default(store: Store) -> None:
    assert len(store.bm25_probe(_QUERY)) == 5


def test_the_probe_returns_as_many_rows_as_asked(store: Store) -> None:
    assert len(store.bm25_probe(_QUERY, top_k=8)) == len(_TEXTS)
    assert len(store.bm25_probe(_QUERY, top_k=2)) == 2


def test_the_top_row_scores_one_and_the_rest_scale_against_it(store: Store) -> None:
    rows = store.bm25_probe(_QUERY, top_k=8)
    raw_top = rows[0].bm25_score
    assert raw_top is not None
    assert rows[0].score == pytest.approx(1.0)
    assert rows[0].chunk == _TEXTS[0]
    scaled = [(row.score, (row.bm25_score or 0.0) / raw_top) for row in rows]
    assert all(score == pytest.approx(want) for score, want in scaled)
    assert len({round(score, 6) for score, _ in scaled}) > 1
    assert all(0.0 < score <= 1.0 for score, _ in scaled)


def test_the_probe_asks_for_the_index_without_waiting_for_a_lock(tmp_path: Path) -> None:
    fresh = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb"}))
    fresh.add_chunks([_record(index, text) for index, text in enumerate(_TEXTS)])
    with mock.patch.object(fresh, "ensure_fts_index", wraps=fresh.ensure_fts_index) as ensure:
        rows = fresh.bm25_probe(_QUERY)
    assert ensure.call_args_list == [mock.call(blocking=False)]
    assert rows


def test_a_ready_index_is_not_ensured_again(store: Store) -> None:
    assert store.bm25_probe(_QUERY)
    with mock.patch.object(store, "ensure_fts_index") as ensure:
        store.bm25_probe(_QUERY)
    ensure.assert_not_called()


def test_an_index_that_cannot_be_made_ready_returns_no_rows(tmp_path: Path) -> None:
    fresh = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb"}))
    fresh.add_chunks([_record(index, text) for index, text in enumerate(_TEXTS)])
    with mock.patch.object(fresh, "ensure_fts_index") as ensure:
        assert fresh.bm25_probe(_QUERY) == []
    ensure.assert_called_once_with(blocking=False)


def test_a_store_with_no_chunks_table_returns_no_rows_and_builds_nothing(tmp_path: Path) -> None:
    empty = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb"}))
    with mock.patch.object(empty, "ensure_fts_index") as ensure:
        assert empty.bm25_probe(_QUERY) == []
    ensure.assert_not_called()


def test_the_probe_passes_its_query_limit_and_scope_to_the_exact_search(store: Store) -> None:
    with mock.patch.object(core, "_exact_rows", wraps=core._exact_rows) as exact:
        store.bm25_probe(_QUERY, top_k=3)
    (call,) = exact.call_args_list
    assert call.args[1:] == (_QUERY, 3, None)
    assert call.kwargs == {"demote": store._mark_fts_ready}


def test_a_failed_search_returns_no_rows_and_logs_the_failure(
    store: Store, caplog: pytest.LogCaptureFixture
) -> None:
    with (
        mock.patch.object(core, "_exact_rows", side_effect=RuntimeError("index unreadable")),
        caplog.at_level(logging.DEBUG, logger=_STORE_LOGGER),
    ):
        assert store.bm25_probe(_QUERY) == []
    (record,) = [r for r in caplog.records if r.getMessage() == "BM25 probe failed"]
    assert record.name == _STORE_LOGGER
    assert record.levelno == logging.DEBUG
    assert record.exc_info is not None
    assert str(record.exc_info[1]) == "index unreadable"
