"""Runtime selector for the entity-extraction strategy."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from lilbee.core.config import WikiEntityMode
from lilbee.wiki.entity_extractor.base import EntityExtractor
from lilbee.wiki.entity_extractor.llm_tagged import LlmTaggedExtractor
from lilbee.wiki.entity_extractor.ner_concepts import NerConceptsExtractor

if TYPE_CHECKING:
    from lilbee.core.config import Config
    from lilbee.data.store import Store
    from lilbee.providers.base import LLMProvider

log = logging.getLogger(__name__)


def _build_ner_entities(provider: LLMProvider, config: Config, store: Store) -> EntityExtractor:
    return NerConceptsExtractor(provider, config)


def _build_llm_tagged(provider: LLMProvider, config: Config, store: Store) -> EntityExtractor:
    return LlmTaggedExtractor(provider, config, store)


_EXTRACTOR_BY_MODE: dict[
    WikiEntityMode,
    Callable[[LLMProvider, Config, Store], EntityExtractor],
] = {
    WikiEntityMode.NER_ENTITIES: _build_ner_entities,
    WikiEntityMode.LLM_TAGGED: _build_llm_tagged,
}


def effective_entity_mode(mode: WikiEntityMode, config: Config) -> WikiEntityMode:
    """The mode that will actually run for *mode*.

    ``LLM_TAGGED`` needs a chat model and resolves to ``NER_ENTITIES`` without one;
    provenance records this so the audit reflects the extractor that ran.
    """
    if mode is WikiEntityMode.LLM_TAGGED and not config.chat_model:
        return WikiEntityMode.NER_ENTITIES
    return mode


def get_entity_extractor(
    mode: WikiEntityMode, provider: LLMProvider, config: Config, store: Store
) -> EntityExtractor:
    """Return an ``EntityExtractor`` implementation for *mode*.

    A mode with no chat model to run on falls back to ``NER_ENTITIES`` with a
    warning, so a build or sync never fails mid-flight on it.
    """
    effective = effective_entity_mode(mode, config)
    if effective is not mode:
        log.warning(
            "Entity-extraction mode %r needs a chat model; falling back to %r",
            mode.value,
            effective.value,
        )
    return _EXTRACTOR_BY_MODE[effective](provider, config, store)
