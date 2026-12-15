"""Entity extractor over the subjects the per-source wiki call declared."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from typing import TYPE_CHECKING

from lilbee.app.services import get_services
from lilbee.core.text import collapse_whitespace, is_valid_label, make_slug
from lilbee.wiki.entity_extractor.base import ChunkRef, EntityKind, ExtractedEntity

if TYPE_CHECKING:
    from lilbee.core.config import Config
    from lilbee.data.store import SearchChunk
    from lilbee.providers.base import LLMProvider

LLM_SUBJECT_TYPE = "SUBJECT"


def _fold(text: str) -> str:
    """*text* in NFC and case-folded, the form two occurrences are compared in."""
    return unicodedata.normalize("NFC", text).casefold()


def ground_subjects(labels: Iterable[str], chunks: list[SearchChunk]) -> list[ExtractedEntity]:
    """The *labels* that occur in *chunks*, as entities naming the chunks they occur in.

    A label the text does not contain, one that fails the label sanity gate and a
    repeat of an earlier slug are dropped, so a declared subject is never a
    page the source cannot back.
    """
    folded = [(chunk, _fold(chunk.chunk)) for chunk in chunks]
    grounded: dict[str, ExtractedEntity] = {}
    for raw in labels:
        label = collapse_whitespace(raw)
        slug = make_slug(label)
        if not slug or slug in grounded or not is_valid_label(label):
            continue
        needle = _fold(label)
        refs = tuple(ChunkRef(c.source, c.chunk_index) for c, text in folded if needle in text)
        if refs:
            grounded[slug] = ExtractedEntity(
                slug=slug,
                kind=EntityKind.ENTITY,
                label=label,
                type_hint=LLM_SUBJECT_TYPE,
                chunk_refs=refs,
            )
    return list(grounded.values())


def _merge_across_sources(per_source: list[ExtractedEntity]) -> list[ExtractedEntity]:
    """One entity for each slug, its refs summed over every source that names it."""
    merged: dict[str, ExtractedEntity] = {}
    for entity in per_source:
        known = merged.get(entity.slug)
        refs = entity.chunk_refs if known is None else known.chunk_refs + entity.chunk_refs
        merged[entity.slug] = ExtractedEntity(
            slug=entity.slug,
            kind=entity.kind,
            label=entity.label if known is None else known.label,
            type_hint=entity.type_hint,
            chunk_refs=refs,
        )
    return list(merged.values())


class LlmTaggedExtractor:
    """Entities from the subjects the per-source wiki call declared and the store kept.

    ``extract`` makes no LLM call: it re-checks each kept subject against the chunks
    it is given, so the subjects a sync lists never name text a document dropped.
    """

    def __init__(self, provider: LLMProvider, config: Config) -> None:
        self._provider = provider
        self._config = config

    def available(self, *, quiet: bool = False) -> bool:
        return True

    def extract(self, chunks: list[SearchChunk]) -> list[ExtractedEntity]:
        if not chunks:
            return []
        labels_by_source: dict[str, list[str]] = {}
        for row in get_services().store.wiki_mention_rows():
            labels_by_source.setdefault(row["source"], []).append(row["label"])
        chunks_by_source: dict[str, list[SearchChunk]] = {}
        for chunk in chunks:
            chunks_by_source.setdefault(chunk.source, []).append(chunk)
        per_source = [
            entity
            for source, source_chunks in chunks_by_source.items()
            for entity in ground_subjects(labels_by_source.get(source, []), source_chunks)
        ]
        floor = self._config.wiki_entity_min_mentions
        kept = [e for e in _merge_across_sources(per_source) if len(e.chunk_refs) >= floor]
        return sorted(kept, key=lambda e: (e.kind.value, e.slug))
