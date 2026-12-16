"""Tests for the entity-extractor package scaffolding.

Covers the protocol, record shapes, factory dispatch and fallback, and the config and
settings_map plumbing. The per-strategy logic (NER, concepts, LLM) is exercised in the
strategy-specific test modules.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from lilbee.app.settings_map import SETTINGS_MAP
from lilbee.core.config import WikiEntityMode, cfg
from lilbee.wiki.entity_extractor import (
    ChunkRef,
    EntityExtractor,
    EntityKind,
    ExtractedEntity,
    get_entity_extractor,
)
from lilbee.wiki.entity_extractor.factory import effective_entity_mode
from lilbee.wiki.entity_extractor.llm_tagged import LlmTaggedExtractor
from lilbee.wiki.entity_extractor.ner_concepts import NerConceptsExtractor

CHAT_MODEL_REF = "test/Test-Model-GGUF/test-Q4_K_M.gguf"


class TestExtractedEntityRecord:
    def test_has_expected_fields_and_is_frozen(self) -> None:
        entity = ExtractedEntity(
            slug="tire-pressure",
            kind=EntityKind.CONCEPT,
            label="Tire pressure",
            type_hint="noun_phrase",
            chunk_refs=(ChunkRef(source="manual.pdf", chunk_index=12),),
        )
        assert entity.slug == "tire-pressure"
        assert entity.kind is EntityKind.CONCEPT
        assert entity.label == "Tire pressure"
        assert entity.type_hint == "noun_phrase"
        assert entity.chunk_refs == (ChunkRef(source="manual.pdf", chunk_index=12),)
        # frozen=True: assignment must fail to keep records hashable.
        with pytest.raises(AttributeError):
            entity.slug = "other"  # type: ignore[misc]

    def test_kind_enum_covers_both_variants(self) -> None:
        assert EntityKind.CONCEPT.value == "concept"
        assert EntityKind.ENTITY.value == "entity"


class TestFactoryDispatch:
    """Each mode routes to the matching extractor class."""

    @pytest.mark.no_mutation_copy
    def test_implemented_mode_returns_its_class(self) -> None:
        provider = MagicMock()
        extractor = get_entity_extractor(WikiEntityMode.NER_ENTITIES, provider, cfg, MagicMock())
        assert isinstance(extractor, NerConceptsExtractor)
        # Implementations must satisfy the runtime-checkable protocol.
        assert isinstance(extractor, EntityExtractor)


class TestLlmTaggedMode:
    """``llm_tagged`` runs on a chat model and falls back to NER_ENTITIES without one."""

    @pytest.mark.no_mutation_copy
    def test_a_chat_model_gets_the_llm_tagged_extractor_with_no_log_line(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        config = cfg.model_copy(update={"chat_model": CHAT_MODEL_REF})
        with caplog.at_level("DEBUG"):
            extractor = get_entity_extractor(
                WikiEntityMode.LLM_TAGGED, MagicMock(), config, MagicMock()
            )
        assert isinstance(extractor, LlmTaggedExtractor)
        assert isinstance(extractor, EntityExtractor)
        assert caplog.records == []

    def test_the_llm_tagged_extractor_reads_the_store_it_was_given(self) -> None:
        config = cfg.model_copy(update={"chat_model": CHAT_MODEL_REF})
        store = MagicMock()
        store.wiki_mention_rows.return_value = []
        extractor = get_entity_extractor(WikiEntityMode.LLM_TAGGED, MagicMock(), config, store)
        chunk = MagicMock(source="doc.txt", chunk_index=0, chunk="text")
        assert extractor.extract([chunk]) == []
        store.wiki_mention_rows.assert_called_once_with()

    def test_no_chat_model_falls_back_to_ner_entities_with_a_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        config = cfg.model_copy(update={"chat_model": ""})
        with caplog.at_level("WARNING"):
            extractor = get_entity_extractor(
                WikiEntityMode.LLM_TAGGED, MagicMock(), config, MagicMock()
            )
        assert isinstance(extractor, NerConceptsExtractor)
        assert any("needs a chat model" in r.message for r in caplog.records)

    @pytest.mark.parametrize(
        ("mode", "chat_model", "expected"),
        [
            (WikiEntityMode.LLM_TAGGED, CHAT_MODEL_REF, WikiEntityMode.LLM_TAGGED),
            (WikiEntityMode.LLM_TAGGED, "", WikiEntityMode.NER_ENTITIES),
            (WikiEntityMode.NER_ENTITIES, CHAT_MODEL_REF, WikiEntityMode.NER_ENTITIES),
            (WikiEntityMode.NER_ENTITIES, "", WikiEntityMode.NER_ENTITIES),
        ],
    )
    def test_the_effective_mode_names_the_extractor_that_runs(
        self, mode: WikiEntityMode, chat_model: str, expected: WikiEntityMode
    ) -> None:
        config = cfg.model_copy(update={"chat_model": chat_model})
        assert effective_entity_mode(mode, config) is expected

    def test_the_removed_schema_mode_is_not_accepted(self) -> None:
        assert "NER_CONCEPTS_PLUS_LLM_TYPES" not in WikiEntityMode.__members__
        assert {m.value for m in WikiEntityMode} == {"ner_entities", "llm_tagged"}


class TestConfigPlumbing:
    def test_default_mode_is_ner_entities(self) -> None:
        # Late-bound: read from cfg so a test that mutates the field restores
        # visibility via the fixture snapshot.
        assert cfg.wiki_entity_mode is WikiEntityMode.NER_ENTITIES

    def test_settings_map_entry_lists_all_modes(self) -> None:
        entry = SETTINGS_MAP["wiki_entity_mode"]
        assert entry.type is str
        assert entry.group == "Wiki"
        assert entry.choices is not None
        assert set(entry.choices) == {m.value for m in WikiEntityMode}

    def test_wiki_entity_mode_renamed_to_ner_entities(self) -> None:
        """The default mode is NER_ENTITIES; NER_CONCEPTS is not accepted.

        No alias shim: an old env var value `ner_concepts` raises a
        ValidationError at assignment. Acceptable because the enum
        value never shipped on main.
        """
        assert "NER_ENTITIES" in WikiEntityMode.__members__
        assert "NER_CONCEPTS" not in WikiEntityMode.__members__
