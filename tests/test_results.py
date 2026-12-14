from __future__ import annotations

import json

from lilbee.data.store import SearchChunk
from lilbee.server.results import DocumentResult
from lilbee.server.results import group as _group


def group(chunks: list[SearchChunk]) -> list[DocumentResult]:
    """Group with a vault resolver that finds nothing, as an unset vault does."""
    return _group(chunks, lambda source: None)


def _chunk(
    source: str = "doc.md",
    content_type: str = "text/markdown",
    chunk: str = "hello world",
    distance: float | None = 0.5,
    relevance_score: float | None = None,
    score: float | None = None,
    page_start: int = 0,
    page_end: int = 0,
    line_start: int = 0,
    line_end: int = 0,
    chunk_index: int = 0,
) -> SearchChunk:
    return SearchChunk(
        source=source,
        content_type=content_type,
        chunk=chunk,
        distance=distance,
        relevance_score=relevance_score,
        score=score,
        page_start=page_start,
        page_end=page_end,
        line_start=line_start,
        line_end=line_end,
        chunk_index=chunk_index,
        vector=[0.1, 0.2, 0.3],
    )


def test_empty_input() -> None:
    assert group([]) == []


def test_single_chunk() -> None:
    results = group([_chunk(distance=1.0, chunk="text", line_start=5, line_end=10)])
    assert len(results) == 1
    doc = results[0]
    assert doc.source == "doc.md"
    assert doc.content_type == "text/markdown"
    assert len(doc.excerpts) == 1
    ex = doc.excerpts[0]
    assert ex.content == "text"
    assert ex.relevance == 0.5
    assert ex.line_start == 5
    assert ex.line_end == 10


def test_multiple_chunks_same_source() -> None:
    chunks = [
        _chunk(source="a.md", distance=0.5, chunk="first"),
        _chunk(source="a.md", distance=0.2, chunk="second"),
    ]
    results = group(chunks)
    assert len(results) == 1
    assert len(results[0].excerpts) == 2


def test_multiple_sources_sorted_by_best_relevance() -> None:
    chunks = [
        _chunk(source="low.md", distance=1.0, chunk="low"),
        _chunk(source="high.md", distance=0.0, chunk="high"),
    ]
    results = group(chunks)
    assert len(results) == 2
    assert results[0].source == "high.md"
    assert results[1].source == "low.md"
    assert results[0].best_relevance > results[1].best_relevance


def test_distance_zero_gives_relevance_one() -> None:
    results = group([_chunk(distance=0.0)])
    assert results[0].excerpts[0].relevance == 1.0


def test_distance_one_gives_relevance_half() -> None:
    results = group([_chunk(distance=1.0)])
    assert results[0].excerpts[0].relevance == 0.5


def test_zero_page_line_values_become_none() -> None:
    results = group([_chunk(page_start=0, page_end=0, line_start=0, line_end=0)])
    ex = results[0].excerpts[0]
    assert ex.page_start is None
    assert ex.page_end is None
    assert ex.line_start is None
    assert ex.line_end is None


def test_nonzero_page_line_values_preserved() -> None:
    results = group([_chunk(page_start=1, page_end=3, line_start=10, line_end=20)])
    ex = results[0].excerpts[0]
    assert ex.page_start == 1
    assert ex.page_end == 3
    assert ex.line_start == 10
    assert ex.line_end == 20


def test_vector_field_stripped() -> None:
    results = group([_chunk()])
    doc_dict = results[0].model_dump()
    for excerpt in doc_dict["excerpts"]:
        assert "vector" not in excerpt


def test_dumped_results_are_json_serializable() -> None:
    results = group([_chunk(distance=0.3, page_start=1, line_start=5)])
    dicts = [result.model_dump() for result in results]
    serialized = json.dumps(dicts)
    assert isinstance(serialized, str)
    parsed = json.loads(serialized)
    assert len(parsed) == 1
    assert parsed[0]["source"] == "doc.md"


def test_excerpts_sorted_by_relevance_descending() -> None:
    chunks = [
        _chunk(source="a.md", distance=1.0, chunk="worst"),
        _chunk(source="a.md", distance=0.0, chunk="best"),
        _chunk(source="a.md", distance=0.5, chunk="middle"),
    ]
    results = group(chunks)
    excerpts = results[0].excerpts
    assert excerpts[0].content == "best"
    assert excerpts[1].content == "middle"
    assert excerpts[2].content == "worst"


def test_best_relevance_matches_top_excerpt() -> None:
    chunks = [
        _chunk(source="a.md", distance=1.0, chunk="low"),
        _chunk(source="a.md", distance=0.2, chunk="high"),
    ]
    results = group(chunks)
    assert results[0].best_relevance == results[0].excerpts[0].relevance


def test_canonical_score_used_directly() -> None:
    results = group([_chunk(distance=None, score=0.75)])
    assert results[0].excerpts[0].relevance == 0.75


def test_keyword_only_row_is_not_a_perfect_hit() -> None:
    """A BM25-only row (no distance) must report its canonical score, not the
    1.0 the old distance fallback produced for every keyword-only match."""
    results = group([_chunk(distance=None, score=0.5)])
    assert results[0].excerpts[0].relevance == 0.5


def test_hybrid_results_sorted_by_canonical_score() -> None:
    chunks = [
        _chunk(source="a.md", distance=None, score=0.3, chunk="low"),
        _chunk(source="a.md", distance=None, score=0.9, chunk="high"),
    ]
    results = group(chunks)
    assert results[0].excerpts[0].content == "high"
    assert results[0].excerpts[1].content == "low"


def test_group_stamps_the_path_the_given_resolver_returns() -> None:
    results = _group([_chunk(source="a.md"), _chunk(source="b.md")], lambda s: f"vault/{s}")
    assert {r.source: r.vault_path for r in results} == {"a.md": "vault/a.md", "b.md": "vault/b.md"}
