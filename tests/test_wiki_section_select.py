"""Tests for per-section chunk selection and call grouping in ``lilbee.wiki.section_select``."""

from __future__ import annotations

from lilbee.data.store import SearchChunk
from lilbee.wiki.entity_extractor import ChunkRef, EntityKind, ExtractedEntity
from lilbee.wiki.page import chunk_prompt_chars
from lilbee.wiki.section_select import (
    NEAREST_EXTRA_CHUNKS,
    plan_section_groups,
    select_section_chunks,
)

SOURCE = "notes.txt"
AXES = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
CHUNK_TEXT = "x" * 100


def _chunks(count: int, *, with_vectors: bool = True) -> dict[int, SearchChunk]:
    """Chunk i points along axis i % 3, so cosine to an axis query is 1.0 or 0.0."""
    return {
        i: SearchChunk(
            source=SOURCE,
            content_type="text/plain",
            chunk_type="raw",
            page_start=0,
            page_end=0,
            line_start=0,
            line_end=0,
            chunk=CHUNK_TEXT,
            chunk_index=i,
            vector=AXES[i % 3] if with_vectors else [],
        )
        for i in range(count)
    }


def _entity(label: str, refs: list[int], source: str = SOURCE) -> ExtractedEntity:
    return ExtractedEntity(
        slug=label.lower(),
        kind=EntityKind.ENTITY,
        label=label,
        type_hint="MISC",
        chunk_refs=tuple(ChunkRef(source, i) for i in refs),
    )


def _budget(chunk_count: int) -> int:
    """Characters that hold exactly *chunk_count* of the test chunks."""
    return chunk_count * chunk_prompt_chars(_chunks(1)[0], 0)


class TestSelectSectionChunks:
    def test_refs_then_neighbours_then_nearest_by_vector(self) -> None:
        picked = select_section_chunks(
            _entity("A", [5]), AXES[0], SOURCE, _chunks(12), _budget(100)
        )
        # ref 5; neighbours 4 and 6; the two nearest others on axis 0 are 0 and 3
        assert picked == {5, 4, 6, 0, 3}
        assert NEAREST_EXTRA_CHUNKS == 2

    def test_budget_keeps_the_best_ranked_first(self) -> None:
        picked = select_section_chunks(_entity("A", [5]), AXES[0], SOURCE, _chunks(12), _budget(3))
        # ref 5, then the neighbour that points along the query (6), then the other (4)
        assert picked == {5, 6, 4}

    def test_one_chunk_budget_keeps_the_ref(self) -> None:
        picked = select_section_chunks(_entity("A", [9]), AXES[1], SOURCE, _chunks(12), _budget(1))
        assert picked == {9}

    def test_more_refs_than_budget_keeps_the_nearest_refs(self) -> None:
        picked = select_section_chunks(
            _entity("A", [1, 2, 3, 4]), AXES[2], SOURCE, _chunks(12), _budget(2)
        )
        # chunk 2 is the only ref along axis 2; the tie among the rest keeps source order
        assert picked == {2, 1}

    def test_zero_refs_selects_only_the_nearest_chunks(self) -> None:
        picked = select_section_chunks(_entity("A", []), AXES[1], SOURCE, _chunks(12), _budget(10))
        assert picked == {1, 4}

    def test_refs_into_other_sources_and_outside_the_chunks_are_ignored(self) -> None:
        entity = ExtractedEntity(
            slug="a",
            kind=EntityKind.ENTITY,
            label="A",
            type_hint="MISC",
            chunk_refs=(ChunkRef("other.txt", 7), ChunkRef(SOURCE, 99)),
        )
        picked = select_section_chunks(entity, AXES[0], SOURCE, _chunks(12), _budget(10))
        assert picked == {0, 3}

    def test_chunks_without_vectors_still_select_refs_and_neighbours(self) -> None:
        chunks = _chunks(12, with_vectors=False)
        picked = select_section_chunks(_entity("A", [5]), AXES[0], SOURCE, chunks, _budget(10))
        assert {4, 5, 6} <= picked
        assert len(picked) == 5

    def test_no_chunks_selects_nothing(self) -> None:
        assert select_section_chunks(_entity("A", [1]), AXES[0], SOURCE, {}, _budget(10)) == set()


class TestPlanSectionGroups:
    def _plan(self, entities, queries, chunk_count: int, budget_chunks: int):
        chunks = list(_chunks(chunk_count).values())
        return plan_section_groups(
            SOURCE, entities, chunks, queries, lambda batch: _budget(budget_chunks)
        )

    def test_no_sections_make_no_groups(self) -> None:
        assert self._plan([], [], 12, 6) == []

    def test_one_section_makes_one_group_in_source_order(self) -> None:
        groups = self._plan([_entity("A", [8])], [AXES[0]], 12, 6)
        assert [g.entities[0].label for g in groups] == ["A"]
        indexes = [c.chunk_index for c in groups[0].chunks]
        assert indexes == sorted(indexes)
        assert 8 in indexes

    def test_sections_that_share_a_budget_make_one_group(self) -> None:
        entities = [_entity("A", [5]), _entity("B", [5])]
        groups = self._plan(entities, [AXES[0], AXES[0]], 12, 6)
        assert len(groups) == 1
        assert [e.label for e in groups[0].entities] == ["A", "B"]

    def test_sections_that_do_not_fit_together_make_separate_groups(self) -> None:
        entities = [_entity("A", [1]), _entity("B", [10])]
        groups = self._plan(entities, [AXES[0], AXES[0]], 12, 4)
        assert [[e.label for e in g.entities] for g in groups] == [["A"], ["B"]]
        assert {1} <= {c.chunk_index for c in groups[0].chunks}
        assert {10} <= {c.chunk_index for c in groups[1].chunks}

    def test_each_group_fits_its_budget(self) -> None:
        entities = [_entity(f"E{i}", [i * 3]) for i in range(4)]
        groups = self._plan(entities, [AXES[0]] * 4, 12, 5)
        assert len(groups) >= 2
        assert all(len(g.chunks) <= 5 for g in groups)
        assert sum(len(g.entities) for g in groups) == 4
