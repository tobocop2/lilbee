"""Every call lilbee makes for itself tells the provider so, with an explicit keyword."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lilbee.core.config import cfg
from lilbee.retrieval.entities.extractor import _extract_llm_batch, induce_schema
from lilbee.retrieval.entities.schema import EntityType, ExtractorKind
from lilbee.retrieval.query import Searcher


def _provider(text: str = "x") -> MagicMock:
    provider = MagicMock()
    provider.chat.return_value = SimpleNamespace(text=text)
    return provider


def _searcher(provider: MagicMock) -> Searcher:
    return Searcher(cfg, provider, MagicMock(), MagicMock(), MagicMock(), MagicMock())


def _was_internal(provider: MagicMock) -> bool:
    provider.chat.assert_called_once()
    return provider.chat.call_args.kwargs.get("internal") is True


def test_query_expansion_is_internal() -> None:
    provider = _provider()
    _searcher(provider)._llm_expand("what is a lease", 2)
    assert _was_internal(provider)


def test_hyde_is_internal() -> None:
    provider = _provider()
    _searcher(provider)._hyde_search("what is a lease", 3)
    assert _was_internal(provider)


def test_condensing_a_follow_up_is_internal() -> None:
    provider = _provider()
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    _searcher(provider)._condense_question("and then?", history)
    assert _was_internal(provider)


def test_summarizing_history_is_internal() -> None:
    provider = _provider()
    _searcher(provider)._summarize_batch([{"role": "user", "content": "a"}])
    assert _was_internal(provider)


def test_intent_classification_is_internal() -> None:
    provider = _provider()
    _searcher(provider)._llm_classify_aggregate("how many files")
    assert _was_internal(provider)


def test_memory_extraction_is_internal(monkeypatch) -> None:
    from lilbee.app import memory

    provider = _provider("[]")
    monkeypatch.setattr(memory, "auto_extract_enabled", lambda: True)
    monkeypatch.setattr(memory, "get_services", lambda: SimpleNamespace(provider=provider))
    memory.auto_extract("q", "a")
    assert _was_internal(provider)


def test_schema_induction_is_internal() -> None:
    provider = _provider("{}")
    induce_schema(["some text"], provider)
    assert _was_internal(provider)


def test_llm_entity_extraction_is_internal() -> None:
    provider = _provider("{}")
    _extract_llm_batch(
        [EntityType(name="person", kind=ExtractorKind.LLM, description="a person")],
        ["text"],
        provider,
    )
    assert _was_internal(provider)


def test_contextual_enrichment_is_internal(monkeypatch) -> None:
    from lilbee.data.extract import document

    provider = _provider("a sentence")
    monkeypatch.setattr(
        document, "active_config", lambda: SimpleNamespace(contextual_enrichment=True)
    )
    monkeypatch.setattr(document, "get_services", lambda: SimpleNamespace(provider=provider))
    document._enrich_texts(["a chunk"], "head", "doc.md")
    assert _was_internal(provider)


@pytest.mark.parametrize("flag", [True, False])
def test_the_routing_provider_hands_the_keyword_to_its_backend(monkeypatch, flag) -> None:
    from lilbee.providers.base import ChatToolResult
    from lilbee.providers.routing_provider import RoutingProvider

    backend = MagicMock()
    backend.chat_with_tools.return_value = ChatToolResult(content="", tool_calls=[])
    rp = RoutingProvider()
    monkeypatch.setattr(rp, "_pick_backend", lambda _ref: backend)
    cfg.chat_model = "org/repo/model.gguf"
    tools = [{"type": "function", "function": {"name": "f"}}]
    rp.chat([{"role": "user", "content": "x"}], internal=flag)
    rp.chat([{"role": "user", "content": "x"}], stream=True, internal=flag)
    rp.chat_with_tools([{"role": "user", "content": "x"}], tools=tools, internal=flag)
    seen = [c.kwargs["internal"] for c in backend.chat.call_args_list]
    seen.append(backend.chat_with_tools.call_args.kwargs["internal"])
    assert seen == [flag, flag, flag]


def test_the_routing_provider_marks_no_call_internal_by_default(monkeypatch) -> None:
    from lilbee.providers.base import ChatToolResult
    from lilbee.providers.routing_provider import RoutingProvider

    backend = MagicMock()
    backend.chat_with_tools.return_value = ChatToolResult(content="", tool_calls=[])
    rp = RoutingProvider()
    monkeypatch.setattr(rp, "_pick_backend", lambda _ref: backend)
    cfg.chat_model = "org/repo/model.gguf"
    tools = [{"type": "function", "function": {"name": "f"}}]
    rp.chat([{"role": "user", "content": "x"}])
    rp.chat_with_tools([{"role": "user", "content": "x"}], tools=tools)
    assert backend.chat.call_args.kwargs["internal"] is False
    assert backend.chat_with_tools.call_args.kwargs["internal"] is False


def test_the_hosted_provider_hands_the_keyword_to_its_chat(monkeypatch) -> None:
    from lilbee.providers.sdk_llm_provider import SdkLLMProvider

    sdk = SdkLLMProvider.__new__(SdkLLMProvider)
    chat = MagicMock(return_value=SimpleNamespace(text="a", tool_calls=()))
    monkeypatch.setattr(sdk, "chat", chat)
    sdk.chat_with_tools([], tools=[{"type": "function"}], internal=True)
    assert chat.call_args.kwargs["internal"] is True
