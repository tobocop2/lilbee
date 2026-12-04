"""A full-text query with no exact row falls back to one fuzzy clause per word the index keeps."""

from __future__ import annotations

from typing import Any
from unittest import mock

import lancedb
import pyarrow as pa
import pytest
from lancedb.index import FTS

from lilbee.core.config import CHUNKS_TABLE, cfg
from lilbee.data.store import Store, core
from lilbee.data.store.types import ChunkType

_HYDRAULIC = "hydraulic manifold assembly notes"


def _record(source: str, index: int, text: str, title: str) -> dict[str, Any]:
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


@pytest.fixture()
def store(tmp_path) -> Store:
    built = Store(
        cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb", "title_search": True})
    )
    built.add_chunks(
        [
            _record("valves.md", 0, _HYDRAULIC, "Hydraulic Manifold"),
            _record("pumps.md", 0, "centrifugal pump impeller notes", "Centrifugal Pumps"),
            _record("seals.md", 0, "thin gasket seal notes", "Gas Seals"),
            _record("carts.md", 0, "wooden cart wheels", "Ox Carts"),
        ]
    )
    built.ensure_fts_index()
    built.ensure_title_fts_index()
    return built


def _rows(store: Store, query: str, column: str = core._CHUNK_COLUMN) -> list[str]:
    table = store.open_table(CHUNKS_TABLE)
    rows = core._lexical_rows(table, query, 5, None, column=column)
    return [row[column] for row in rows]


def test_a_misspelt_word_finds_its_chunk_through_the_fuzzy_fallback(store: Store) -> None:
    table = store.open_table(CHUNKS_TABLE)
    assert core._exact_rows(table, "manifld", 5, None) == []
    assert _rows(store, "manifld") == [_HYDRAULIC]


def test_a_misspelt_word_finds_its_title_through_the_fuzzy_fallback(store: Store) -> None:
    assert _rows(store, "manifld", core._TITLE_COLUMN) == ["Hydraulic Manifold"]


def test_a_query_with_an_exact_row_runs_no_fuzzy_query(store: Store) -> None:
    with mock.patch.object(core, "_fuzzy_rows", wraps=core._fuzzy_rows) as fuzzy_rows:
        assert _rows(store, "manifold") == [_HYDRAULIC]
    assert fuzzy_rows.call_count == 0


def test_a_query_with_no_exact_row_runs_the_fuzzy_query_once(store: Store) -> None:
    with mock.patch.object(core, "_fuzzy_rows", wraps=core._fuzzy_rows) as fuzzy_rows:
        assert _rows(store, "manifld") == [_HYDRAULIC]
    assert fuzzy_rows.call_count == 1


def test_a_capitalised_misspelt_word_is_lower_cased_before_the_fuzzy_query(store: Store) -> None:
    assert _rows(store, "MANIFLD") == [_HYDRAULIC]


def test_punctuation_around_a_misspelt_word_is_dropped(store: Store) -> None:
    assert _rows(store, '"manifld!"') == [_HYDRAULIC]


def test_a_stop_word_of_four_letters_matches_nothing_beside_a_near_word(store: Store) -> None:
    assert core._exact_rows(store.open_table(CHUNKS_TABLE), "then", 5, None) == []
    assert _rows(store, "then") == []


def test_the_index_analyzer_drops_stop_words_and_keeps_content_words(store: Store) -> None:
    analyzer = core._index_analyzer(store.open_table(CHUNKS_TABLE), core._CHUNK_COLUMN)
    assert core._words_the_index_keeps(["then", "manifld", "is"], analyzer) == ["manifld"]


def test_the_analyzer_is_read_from_the_index_of_the_queried_column(tmp_path) -> None:
    german = Store(
        cfg.model_copy(update={"lancedb_dir": tmp_path / "de", "fts_language": "German"})
    )
    german.add_chunks([_record("a.md", 0, "Verbindung zwischen Pumpen", "Pumpen")])
    german.ensure_fts_index()
    table = german.open_table(CHUNKS_TABLE)
    analyzer = core._index_analyzer(table, core._CHUNK_COLUMN)
    assert analyzer.language == "German"
    assert core._words_the_index_keeps(["und", "verbindung"], analyzer) == ["verbindung"]
    assert core._words_the_index_keeps(["und"], FTS()) == ["und"]
    rows = core._lexical_rows(table, "und verbindng", 5, None)
    assert [row["chunk"] for row in rows] == ["Verbindung zwischen Pumpen"]


def test_every_word_must_have_a_neighbour_in_the_index(store: Store) -> None:
    assert _rows(store, "manifld impellr") == []
    assert _rows(store, "manifld zzzzzzzz") == []


def test_two_words_that_each_have_a_neighbour_in_one_chunk_match_it(store: Store) -> None:
    assert _rows(store, "manifld assembli") == [_HYDRAULIC]


def test_the_order_of_the_words_does_not_change_the_rows(store: Store) -> None:
    assert _rows(store, "assembli manifld") == [_HYDRAULIC]


def test_a_repeated_word_counts_once(store: Store) -> None:
    assert _rows(store, "manifld manifld") == [_HYDRAULIC]


def test_a_word_split_by_a_hyphen_is_two_words(store: Store) -> None:
    assert _rows(store, "manif-old") == []


@pytest.mark.parametrize(
    ("word", "edits"),
    [("a", 0), ("go", 0), ("gas", 1), ("pumps", 1), ("manifld", 2), ("hydraulics", 2)],
)
def test_the_edit_limit_grows_with_the_word_length(word: str, edits: int) -> None:
    assert core._fuzzy_edits(word) == edits


def test_a_two_letter_word_is_matched_exactly_on_the_title_column(store: Store) -> None:
    assert _rows(store, "go", core._TITLE_COLUMN) == []


def test_the_edit_limit_counts_the_letters_of_the_word_not_the_query_text(store: Store) -> None:
    assert _rows(store, "oz!!!", core._TITLE_COLUMN) == []
    assert _rows(store, "ox", core._TITLE_COLUMN) == ["Ox Carts"]


def test_a_word_with_a_different_first_letter_is_not_a_neighbour(store: Store) -> None:
    assert _rows(store, "xanifold") == []


def test_a_term_that_misses_even_with_two_edits_returns_no_row(store: Store) -> None:
    assert _rows(store, "zzzzzzzz") == []


def test_a_query_with_no_word_returns_no_row(store: Store) -> None:
    assert _rows(store, "") == []
    assert _rows(store, "!!! ???") == []


def test_a_query_of_stop_words_returns_no_row_instead_of_fuzzy_noise(store: Store) -> None:
    assert _rows(store, "is a to") == []
    assert _rows(store, "what is it?") == []


def test_stop_words_beside_a_misspelt_word_are_left_out_of_the_fuzzy_query(store: Store) -> None:
    assert _rows(store, "is manifld") == [_HYDRAULIC]


def test_the_hybrid_text_arm_applies_the_fuzzy_fallback(store: Store) -> None:
    table = store.open_table(CHUNKS_TABLE)
    chunks = store._fts_arm(table, "manifld", 5, None)
    assert [c.chunk for c in chunks] == [_HYDRAULIC]


def test_the_title_arm_applies_the_fuzzy_fallback(store: Store) -> None:
    table = store.open_table(CHUNKS_TABLE)
    registry = core._index_registry(table, store._config.lancedb_dir)
    chunks = store._title_arm(table, "manifld", 5, None, registry)
    assert [c.chunk for c in chunks] == [_HYDRAULIC]


def test_the_bm25_probe_stays_exact(store: Store) -> None:
    assert store.bm25_probe("manifld") == []
    assert [c.chunk for c in store.bm25_probe("manifold")] == [_HYDRAULIC]


_MERINGUE = "whisk egg whites into a glossy meringue"
_MERINGUE_WIKI = "meringue peaks summary page"


@pytest.fixture()
def kitchen(tmp_path) -> Store:
    built = Store(
        cfg.model_copy(update={"lancedb_dir": tmp_path / "kitchen", "title_search": True})
    )
    wiki = {**_record("desserts.md", 0, _MERINGUE_WIKI, "Dessert Wiki"), "chunk_type": "wiki"}
    built.add_chunks([_record("pavlova.md", 0, _MERINGUE, "Pavlova Notes"), wiki])
    built.ensure_fts_index()
    built.ensure_title_fts_index()
    return built


def test_a_capitalised_word_beside_a_stop_word_finds_the_kitchen_chunks(kitchen: Store) -> None:
    assert sorted(_rows(kitchen, "The MERENGUE")) == sorted([_MERINGUE, _MERINGUE_WIKI])


@pytest.mark.parametrize(
    ("scope", "expected"),
    [(ChunkType.RAW, [_MERINGUE]), (ChunkType.WIKI, [_MERINGUE_WIKI])],
)
def test_the_fuzzy_query_keeps_the_chunk_type_scope(
    kitchen: Store, scope: ChunkType, expected: list[str]
) -> None:
    table = kitchen.open_table(CHUNKS_TABLE)
    rows = core._lexical_rows(table, "merengue", 5, scope)
    assert [row["chunk"] for row in rows] == expected


def test_the_fuzzy_clause_names_the_column_it_searches(kitchen: Store) -> None:
    assert _rows(kitchen, "pavlva", core._TITLE_COLUMN) == ["Pavlova Notes"]
    assert _rows(kitchen, "pavlva") == []


def test_each_column_takes_the_analyzer_of_its_own_index(tmp_path) -> None:
    texts = pa.table({"chunk": ["Verbindung zwischen Pumpen"], "title": ["Pumpen"]})
    table = lancedb.connect(tmp_path / "mixed").create_table("docs", texts)
    table.create_index("chunk", config=FTS(language="English"))
    table.create_index("title", config=FTS(language="German"))
    assert core._index_analyzer(table, core._CHUNK_COLUMN).language == "English"
    assert core._index_analyzer(table, core._TITLE_COLUMN).language == "German"
