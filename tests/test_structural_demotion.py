"""A chunk that lists page references is marked at write and demoted, never dropped."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from lilbee.core.config import CHUNKS_TABLE, cfg
from lilbee.data.store import Store, core
from lilbee.data.store.lance_helpers import _has_fts_index
from lilbee.data.store.types import ChunkType

_TOC = "Contents\nPump seal ........ 4\nValve gasket ........ 9\nFlange bolts ........ 14"
_BODY = (
    "Replace the pump seal every four hundred hours of service. Inspect the housing for "
    "wear before refitting the cover, and record the reading in the log."
)
_GASKET_BODY = (
    "Fit a new valve gasket whenever the cover comes off. Tighten the flange bolts in a "
    "cross pattern, and check the torque again after the first hour of running."
)
_FILLER = (
    "Wooden cart wheels need grease twice a year, and the hubs should turn freely by hand. "
    "Soft soap works well on leather straps."
)
_QUERY = "pump seal"


def _record(source: str, index: int, text: str, title: str = "Manual") -> dict[str, Any]:
    return {
        "source": source,
        "content_type": "text",
        "chunk_type": "raw",
        "page_start": 0,
        "page_end": 0,
        "line_start": 0,
        "line_end": 0,
        "chunk": text,
        "chunk_index": index,
        "vector": [0.5] * cfg.embedding_dim,
        "title": title,
    }


def _records(toc: str = _TOC) -> list[dict[str, Any]]:
    texts = [toc, _BODY, _GASKET_BODY, *([_FILLER] * 5)]
    return [_record("manual.md", index, text) for index, text in enumerate(texts)]


def _store(tmp_path: Path, **changes: Any) -> Store:
    config = cfg.model_copy(
        update={"lancedb_dir": tmp_path / "lancedb", "title_search": True, **changes}
    )
    store = Store(config)
    store.add_chunks(_records())
    store.ensure_fts_index()
    store.ensure_title_fts_index()
    return store


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return _store(tmp_path)


def _chunk_texts(rows: list[Any]) -> list[str]:
    return [row.chunk for row in rows]


def test_a_chunk_that_lists_page_references_is_marked_at_write(store: Store) -> None:
    rows = store.open_table(CHUNKS_TABLE).search().limit(None).to_list()
    marks = {row["chunk"]: row[core._STRUCTURE_COLUMN] for row in rows}
    assert marks[_TOC] == core._STRUCTURAL_MARK
    assert marks[_BODY] is None
    assert len(rows) == 8


def test_a_table_of_numbers_is_written_unmarked_and_keeps_its_rank(tmp_path: Path) -> None:
    prices = (
        "Pump seal ....... 1299\nValve gasket ....... 45\nFlange bolts ....... 310\n"
        "Shipping ....... 12"
    )
    parts = "Pump seal qty 18\nValve gasket qty 36\nFlange bolts qty 240\nCart wheel qty 500"
    plain = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb"}))
    plain.add_chunks([_record("a.md", i, t) for i, t in enumerate([prices, parts, _GASKET_BODY])])
    plain.ensure_fts_index()
    rows = plain.open_table(CHUNKS_TABLE).search().limit(None).to_list()
    assert {row[core._STRUCTURE_COLUMN] for row in rows} == {None}
    assert len(rows) == 3
    assert {prices, parts} == set(_chunk_texts(plain.bm25_probe(_QUERY)))


def test_the_exact_probe_ranks_content_above_the_contents_that_matches_better_alone(
    store: Store,
) -> None:
    with mock.patch.object(core, "_demoting_marked", side_effect=lambda _t, query: query):
        assert _chunk_texts(store.bm25_probe(_QUERY))[0] == _TOC
    assert _chunk_texts(store.bm25_probe(_QUERY))[0] == _BODY


def test_the_hybrid_full_text_arm_ranks_content_above_the_contents(store: Store) -> None:
    table = store.open_table(CHUNKS_TABLE)
    rows = store._fts_arm(table, _QUERY, 5, None)
    assert _chunk_texts(rows)[0] == _BODY
    assert _TOC in _chunk_texts(rows)


def test_the_fuzzy_fallback_ranks_content_above_the_contents(store: Store) -> None:
    table = store.open_table(CHUNKS_TABLE)
    assert core._exact_rows(table, "gaskit", 5, None) == []
    rows = core._lexical_rows(table, "gaskit", 5, None)
    assert next(row["chunk"] for row in rows) == _GASKET_BODY
    assert _TOC in [row["chunk"] for row in rows]


def test_the_title_arm_search_goes_through_the_demoting_query(store: Store) -> None:
    table = store.open_table(CHUNKS_TABLE)
    with mock.patch.object(core, "_demoting_marked", wraps=core._demoting_marked) as demoting:
        core._lexical_rows(table, "manual", 5, None, column=core._TITLE_COLUMN)
    assert demoting.call_count == 1


def test_a_word_only_the_contents_holds_still_finds_it(store: Store) -> None:
    rows = store.bm25_probe("flange")
    assert _TOC in _chunk_texts(rows)
    hybrid = store.search([0.5] * cfg.embedding_dim, top_k=5, query_text="contents")
    assert _TOC in _chunk_texts(hybrid)


def test_a_content_chunk_keeps_its_library_score(store: Store) -> None:
    from lancedb.query import MatchQuery

    table = store.open_table(CHUNKS_TABLE)
    library = {
        row["chunk"]: row["_score"]
        for row in table.search(MatchQuery(_QUERY, "chunk"), query_type="fts").limit(8).to_list()
    }
    got = {row.chunk: row.bm25_score for row in store.bm25_probe(_QUERY, top_k=8)}
    assert library[_BODY] == pytest.approx(got[_BODY])
    assert got[_TOC] < library[_TOC]


def test_a_library_with_no_marked_chunk_ranks_as_the_library_does(tmp_path: Path) -> None:
    from lancedb.query import MatchQuery

    plain = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb"}))
    plain.add_chunks([_record("a.md", i, t) for i, t in enumerate([_BODY, _GASKET_BODY, _FILLER])])
    plain.ensure_fts_index()
    table = plain.open_table(CHUNKS_TABLE)
    assert _has_fts_index(table.list_indices(), core._STRUCTURE_COLUMN)
    want = [
        (row["chunk"], row["_score"])
        for row in table.search(MatchQuery(_QUERY, "chunk"), query_type="fts").limit(3).to_list()
    ]
    got = [(row.chunk, row.bm25_score) for row in plain.bm25_probe(_QUERY, top_k=3)]
    assert got == [(chunk, pytest.approx(score)) for chunk, score in want]
    assert want


def test_the_chunk_type_scope_holds_with_the_demotion(store: Store) -> None:
    store.add_chunks([{**_record("wiki.md", 0, _BODY), "chunk_type": "wiki"}])
    store.ensure_fts_index()
    raw = store.bm25_probe(_QUERY, chunk_type=ChunkType.RAW)
    wiki = store.bm25_probe(_QUERY, chunk_type=ChunkType.WIKI)
    assert raw
    assert all(row.source.endswith("manual.md") for row in raw)
    assert [row.source for row in wiki] == ["wiki.md"]


def test_a_table_without_a_mark_index_is_searched_undemoted(store: Store) -> None:
    table = store.open_table(CHUNKS_TABLE)
    query = core._match_clause(_QUERY, core._CHUNK_COLUMN)
    with mock.patch.object(core, "_listed_indices", return_value=[]):
        assert core._demoting_marked(table, query) is query
    assert core._demoting_marked(table, query) is not query


def _without_the_mark(store: Store) -> Store:
    """A store whose chunks table predates the mark: no column, no index."""
    table = store.open_table(CHUNKS_TABLE)
    table.drop_index(f"{core._STRUCTURE_COLUMN}_idx")
    table.drop_columns([core._STRUCTURE_COLUMN])
    return Store(store._config)


def test_a_table_built_before_the_mark_gets_the_column_and_the_marks(store: Store) -> None:
    older = _without_the_mark(store)
    assert core._STRUCTURE_COLUMN not in older.open_table(CHUNKS_TABLE).schema.names
    older.ensure_fts_index()
    rows = older.open_table(CHUNKS_TABLE).search().limit(None).to_list()
    marks = {row["chunk"]: row[core._STRUCTURE_COLUMN] for row in rows}
    assert marks[_TOC] == core._STRUCTURAL_MARK
    assert marks[_BODY] is None
    assert _chunk_texts(older.bm25_probe(_QUERY))[0] == _BODY


def test_a_failed_marking_leaves_the_rows_unmarked_and_searchable(
    store: Store, caplog: pytest.LogCaptureFixture
) -> None:
    older = _without_the_mark(store)
    with mock.patch.object(core, "is_structural_chunk", side_effect=RuntimeError("boom")):
        older.ensure_fts_index()
    assert "Structure marking failed" in caplog.text
    rows = older.open_table(CHUNKS_TABLE).search().limit(None).to_list()
    assert {row[core._STRUCTURE_COLUMN] for row in rows} == {None}
    assert _TOC in _chunk_texts(older.bm25_probe(_QUERY))


def test_a_failed_mark_index_leaves_marked_chunks_ranked_by_the_library(
    store: Store, caplog: pytest.LogCaptureFixture
) -> None:
    table = store.open_table(CHUNKS_TABLE)
    table.drop_index(f"{core._STRUCTURE_COLUMN}_idx")
    with (
        mock.patch.object(core, "_mark_fts_config", side_effect=RuntimeError("boom")),
        store._write_lock(),
    ):
        store._ensure_mark_fts_unlocked(table)
    assert "Structure FTS index creation failed" in caplog.text
    assert _chunk_texts(store.bm25_probe(_QUERY))[0] == _TOC


def test_a_mark_index_that_exists_is_not_built_twice(store: Store) -> None:
    table = store.open_table(CHUNKS_TABLE)
    with mock.patch.object(table, "create_index") as create_index:
        store._ensure_mark_fts_unlocked(table)
    assert create_index.call_count == 0


def test_an_unlistable_table_builds_no_mark_index(store: Store) -> None:
    table = store.open_table(CHUNKS_TABLE)
    with (
        mock.patch.object(core, "_listed_indices", return_value=None),
        mock.patch.object(table, "create_index") as create_index,
    ):
        store._ensure_mark_fts_unlocked(table)
    assert create_index.call_count == 0


def test_a_rebuild_of_the_fts_indexes_rebuilds_the_mark_index(store: Store) -> None:
    table = store.open_table(CHUNKS_TABLE)
    with mock.patch.object(table, "create_index", wraps=table.create_index) as create_index:
        store._rebuild_fts(table, "a test")
    columns = [call.args[0] for call in create_index.call_args_list]
    assert core._STRUCTURE_COLUMN in columns
    assert _chunk_texts(store.bm25_probe(_QUERY))[0] == _BODY


def test_a_repair_of_the_fts_registry_rebuilds_the_mark_index(store: Store) -> None:
    table = store.open_table(CHUNKS_TABLE)
    with mock.patch.object(table, "create_index", wraps=table.create_index) as create_index:
        store._repair_fts_registry(table)
    columns = [call.args[0] for call in create_index.call_args_list]
    assert core._STRUCTURE_COLUMN in columns
    assert store._fts_ready
    assert _chunk_texts(store.bm25_probe(_QUERY))[0] == _BODY


def test_a_repair_of_a_table_without_the_mark_column_rebuilds_only_the_text_index(
    store: Store,
) -> None:
    table = mock.MagicMock()
    table.name = CHUNKS_TABLE
    table.schema.names = [core._CHUNK_COLUMN]
    with mock.patch.object(core, "_index_registry", return_value=[]):
        store._repair_fts_registry(table)
    columns = [call.args[0] for call in table.create_index.call_args_list]
    assert columns == [core._CHUNK_COLUMN]
