"""Typed entity extraction: the schema model and the entities table.

The extraction taxonomy is induced from the corpus, not fixed: a general NER
tag set has no notion of the identifier types a specific corpus carries.
Sync induces a schema from a corpus sample and applies it automatically; the
schema is machine state, persisted inside the LanceDB index so it travels
with the data and needs no management. There is nothing to review or edit:
if induction quality needs improving, the fix belongs in induction itself.
"""

from __future__ import annotations

import json
import logging
from enum import Enum
from typing import TYPE_CHECKING

import pyarrow as pa
from pydantic import BaseModel, Field, field_validator

from lilbee.retrieval.language import noun_variants

if TYPE_CHECKING:
    from lilbee.data.store import Store
    from lilbee.data.store.types import EntitySchemaState

log = logging.getLogger(__name__)


class ExtractorKind(Enum):
    """How a type's mentions are found, cheapest first."""

    REGEX = "regex"
    SPACY = "spacy"
    LLM = "llm"


class EntityType(BaseModel):
    """One induced type: how to find it and what to call it in questions."""

    name: str = Field(min_length=1, max_length=64)
    kind: ExtractorKind
    # REGEX kinds compile this; SPACY kinds name a spaCy label (PERSON, ORG,
    # DATE, ...); LLM kinds carry a one-line description for the prompt.
    pattern: str = ""
    description: str = ""
    # Question nouns that mean this type ("part number", "part numbers").
    synonyms: list[str] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _slugify(cls, v: str) -> str:
        slug = "_".join(v.strip().lower().split())
        if not slug.replace("_", "").isalnum():
            raise ValueError(f"type name must be alphanumeric words: {v!r}")
        return slug


class EntitySchema(BaseModel):
    """The induced extraction contract for one corpus."""

    types: list[EntityType]

    def type_for_noun(self, noun: str) -> EntityType | None:
        """Resolve a question noun (singular or plural) to a type, if any."""
        candidates = noun_variants(noun)
        for entity_type in self.types:
            names = {entity_type.name, entity_type.name.replace("_", " ")}
            names.update(entity_type.synonyms)
            expanded: set[str] = set()
            for name in names:
                expanded |= noun_variants(name)
            if candidates & expanded:
                return entity_type
        return None

    def type_in_phrase(self, phrase: str) -> EntityType | None:
        """Resolve the longest run of words anywhere in *phrase* that names a type.

        Hyphens count as spaces in the phrase and in the type names. Only runs as
        long as the longest type name are tried, so the cost is linear in the phrase.
        """
        by_name: dict[str, EntityType] = {}
        for entity_type in self.types:
            for name in {entity_type.name, *entity_type.synonyms}:
                for variant in noun_variants(_words(name)):
                    by_name.setdefault(_words(variant), entity_type)
        words = _words(phrase).split()
        longest = max((len(name.split()) for name in by_name), default=0)
        for size in range(min(longest, len(words)), 0, -1):
            for start in range(len(words) - size + 1):
                for variant in noun_variants(" ".join(words[start : start + size])):
                    found = by_name.get(variant)
                    if found is not None:
                        return found
        return None


def _words(text: str) -> str:
    """*text* with every hyphen and underscore read as one space."""
    return " ".join(text.replace("-", " ").replace("_", " ").split())


def extractor_key(entity_type: EntityType) -> tuple[ExtractorKind, str]:
    """What a type actually extracts, ignoring the name it was given.

    Two types with the same kind and the same pattern (or, for LLM kinds,
    the same description) find the same mentions, so they are the same type
    wearing different names. Induction dedupes by this, and schema evolution
    uses it to tell a genuinely new type from a rename of a known one.
    """
    signature = entity_type.pattern.strip() or entity_type.description.strip()
    return entity_type.kind, signature.casefold()


def merge_schemas(existing: EntitySchema, induced: EntitySchema) -> EntitySchema:
    """Existing types plus any genuinely new ones from *induced*.

    Union, not replace: existing types keep their names and positions so
    answers stay stable across a re-induction, and a type the fresh sample
    happens not to cover is never silently dropped (the documents it was
    induced from are still in the index). Only extractors the schema has
    never seen are appended.
    """
    known = {extractor_key(t) for t in existing.types}
    known_names = {t.name for t in existing.types}
    additions = [
        t for t in induced.types if extractor_key(t) not in known and t.name not in known_names
    ]
    if not additions:
        return existing
    return EntitySchema(types=[*existing.types, *additions])


def parse_schema(state: EntitySchemaState) -> EntitySchema | None:
    """The schema carried by a persisted row, or ``None`` when unreadable.

    Unreadable is logged, not raised: a corrupt row is machine state gone
    wrong, so the lifecycle re-induces automatically instead of failing sync.
    """
    try:
        return EntitySchema.model_validate_json(state["schema_json"])
    except Exception:
        log.warning("Persisted entity schema is unreadable; re-inducing", exc_info=True)
        return None


def load_schema(store: Store) -> EntitySchema | None:
    """Read the persisted schema from the index, or ``None`` when never induced."""
    state = store.entity_schema_state()
    return parse_schema(state) if state is not None else None


def save_schema(schema: EntitySchema, store: Store, *, applied: bool, source_count: int) -> None:
    """Persist the schema into the index (stable key order).

    ``source_count`` is the document count the schema was induced from, and
    is the baseline the next sync compares against to decide the corpus has
    drifted; it is required so a save can never silently record a baseline
    of zero, which would read as a tiny corpus and re-induce every sync.
    """
    payload = json.dumps(schema.model_dump(mode="json"), sort_keys=True)
    store.save_entity_schema(payload, applied=applied, source_count=source_count)


def _entities_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("entity", pa.utf8()),
            pa.field("type", pa.utf8()),
            pa.field("normalized_value", pa.utf8()),
            pa.field("source_id", pa.utf8()),
            pa.field("page", pa.int32()),
            pa.field("chunk_index", pa.int32()),
            pa.field("confidence", pa.float32()),
        ]
    )
