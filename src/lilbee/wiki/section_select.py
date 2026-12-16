"""Chunk selection and call grouping for wiki sections of a source larger than one prompt."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from lilbee.core.vectors import Vector
from lilbee.data.store import SearchChunk
from lilbee.wiki.entity_extractor import ExtractedEntity
from lilbee.wiki.page import chunks_fit_budget

NEIGHBOUR_REACH = 1
NEAREST_EXTRA_CHUNKS = 2

BudgetFor = Callable[[list[ExtractedEntity]], int]


@dataclass(frozen=True)
class SectionGroup:
    """Sections written by one call, with the chunks that call carries in source order."""

    entities: list[ExtractedEntity]
    chunks: list[SearchChunk]


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    """Rows scaled to length 1; a zero row stays zero."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0.0, 1.0, norms)


def chunk_similarities(
    chunks: Sequence[SearchChunk], queries: Sequence[Vector]
) -> list[dict[int, float]]:
    """Per query, the cosine to each chunk keyed by chunk index; 0.0 for a chunk with no vector."""
    rows = [dict.fromkeys((chunk.chunk_index for chunk in chunks), 0.0) for _ in queries]
    vectored = [chunk for chunk in chunks if chunk.vector]
    if not vectored or not queries:
        return rows
    chunk_rows = _unit_rows(np.asarray([chunk.vector for chunk in vectored], dtype=np.float64))
    query_rows = _unit_rows(np.asarray(queries, dtype=np.float64))
    for row, scores in zip(rows, query_rows @ chunk_rows.T, strict=True):
        row.update(zip((chunk.chunk_index for chunk in vectored), scores.tolist(), strict=True))
    return rows


def _rank_chunks(
    entity: ExtractedEntity,
    similarity: Mapping[int, float],
    source: str,
    chunks_by_index: dict[int, SearchChunk],
) -> list[int]:
    """Chunk indexes in priority order: the entity's refs, their neighbours, the nearest others.

    Each tier is ordered by *similarity*. Only the first ``NEAREST_EXTRA_CHUNKS``
    of the last tier are kept. Refs into other sources are ignored.
    """
    ref_indexes = (ref.chunk_index for ref in entity.chunk_refs if ref.source == source)
    refs = [index for index in dict.fromkeys(ref_indexes) if index in chunks_by_index]
    taken = set(refs)
    neighbours = [
        index + offset
        for index in refs
        for offset in range(-NEIGHBOUR_REACH, NEIGHBOUR_REACH + 1)
        if (index + offset) in chunks_by_index
    ]
    neighbours = [i for i in dict.fromkeys(neighbours) if i not in taken]
    taken.update(neighbours)
    others = [i for i in chunks_by_index if i not in taken]

    def by_similarity(indexes: list[int]) -> list[int]:
        return sorted(indexes, key=lambda i: -similarity[i])

    return (
        by_similarity(refs)
        + by_similarity(neighbours)
        + by_similarity(others)[:NEAREST_EXTRA_CHUNKS]
    )


def _in_source_order(
    indexes: set[int], chunks_by_index: dict[int, SearchChunk]
) -> list[SearchChunk]:
    return [chunks_by_index[i] for i in sorted(indexes)]


def select_section_chunks(
    entity: ExtractedEntity,
    similarity: Mapping[int, float],
    source: str,
    chunks_by_index: dict[int, SearchChunk],
    budget_tokens: int,
) -> set[int]:
    """Choose the chunk indexes for one section, best first, while they fit *budget_tokens*."""
    chosen: set[int] = set()
    for index in _rank_chunks(entity, similarity, source, chunks_by_index):
        candidate = _in_source_order(chosen | {index}, chunks_by_index)
        if not chunks_fit_budget(candidate, budget_tokens):
            break
        chosen.add(index)
    return chosen


def plan_section_groups(
    source: str,
    entities: list[ExtractedEntity],
    chunks: Sequence[SearchChunk],
    queries: list[Vector],
    budget_for: BudgetFor,
) -> list[SectionGroup]:
    """Group consecutive sections while the union of their chunks fits one call.

    ``queries[i]`` is the vector of ``entities[i]``'s label, and one query per entity is
    required. ``budget_for`` gives the chunk budget of a call that writes the given entities.
    """
    chunks_by_index = {chunk.chunk_index: chunk for chunk in chunks}
    members: list[list[ExtractedEntity]] = []
    unions: list[set[int]] = []
    for entity, similarity in zip(entities, chunk_similarities(chunks, queries), strict=True):
        picked = select_section_chunks(
            entity, similarity, source, chunks_by_index, budget_for([entity])
        )
        if members:
            merged = _in_source_order(unions[-1] | picked, chunks_by_index)
            if chunks_fit_budget(merged, budget_for([*members[-1], entity])):
                members[-1].append(entity)
                unions[-1].update(picked)
                continue
        members.append([entity])
        unions.append(set(picked))
    return [
        SectionGroup(group, _in_source_order(union, chunks_by_index))
        for group, union in zip(members, unions, strict=True)
    ]
