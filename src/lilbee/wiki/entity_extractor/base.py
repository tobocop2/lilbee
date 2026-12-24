"""Protocol and record types for entity/concept extractors."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from lilbee.data.store import SearchChunk


class EntityKind(StrEnum):
    """Whether an ``ExtractedEntity`` is a concept or a proper-noun entity."""

    CONCEPT = "concept"
    ENTITY = "entity"


@dataclass(frozen=True)
class ChunkRef:
    """Stable identifier for a chunk inside the store."""

    source: str
    chunk_index: int


@dataclass(frozen=True)
class ExtractedEntity:
    """One concept or entity discovered in the corpus.

    All fields are populated by the extractor regardless of strategy, so
    downstream page generation, [[link]] rewriting, and index building
    never branch on which extractor ran.
    """

    slug: str
    kind: EntityKind
    label: str
    type_hint: str
    chunk_refs: tuple[ChunkRef, ...]


def mention_rows_by_source(
    entities: list[ExtractedEntity], cap: int
) -> dict[str, list[dict[str, Any]]]:
    """Split extracted entities into per-(subject, source) store rows.

    One extraction pass yields entities whose refs span every source; the store
    keeps them per source so a later sync can replace one source's evidence
    without re-reading the rest. ``mention_count`` is the true per-source count;
    the indices are capped, since the aggregate re-caps across sources anyway.
    """
    by_source: dict[str, list[dict[str, Any]]] = {}
    for entity in entities:
        per_source: dict[str, list[int]] = {}
        for ref in entity.chunk_refs:
            per_source.setdefault(ref.source, []).append(ref.chunk_index)
        for source, indices in per_source.items():
            unique = sorted(set(indices))
            by_source.setdefault(source, []).append(
                {
                    "slug": entity.slug,
                    "label": entity.label,
                    "kind": entity.kind.value,
                    "type_hint": entity.type_hint,
                    "source": source,
                    "mention_count": len(unique),
                    "chunk_indices": unique[:cap],
                }
            )
    return by_source


@runtime_checkable
class EntityExtractor(Protocol):
    """Strategy that turns a chunk corpus into ``ExtractedEntity`` records."""

    def available(self, *, quiet: bool = False) -> bool:
        """Whether the backend can run.

        A backend that cannot run says why at warning level, unless *quiet*:
        a caller with no work for the backend asks quietly.

        ``extract`` returns an empty list both when the corpus names nothing
        and when the backend (e.g. the spaCy model) is not installed. A writer
        that persists over an existing index must tell the two apart: an empty
        result from an unavailable backend must not overwrite a good index.
        """
        ...

    def extract(
        self, chunks: list[SearchChunk], *, changed: set[str] | None = None
    ) -> list[ExtractedEntity]:
        """Return the deduplicated set of concepts and entities in *chunks*.

        With *changed*, a backend may leave out the entities no source in it names.
        """
        ...
