"""Tests for the canonical chat-dispatch layer."""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from itertools import pairwise
from typing import Any
from unittest.mock import MagicMock, call

import pytest
from litestar.response.streaming import ASGIStreamingResponse

from lilbee.app.services import set_services
from lilbee.catalog.types import ModelTask
from lilbee.providers.base import (
    IMAGE_TOKEN_ESTIMATE,
    ChatResult,
    FinishReason,
    ReasoningDelta,
    StreamFinish,
    TokenUsage,
    ToolCall,
    ToolCallDelta,
    byte_token_estimate,
)
from lilbee.server.chat_dispatch.canonical import (
    IMAGES_DROPPED_REASON,
    CanonicalChatRequest,
    CanonicalMessage,
    CanonicalTool,
    CanonicalToolChoice,
    CanonicalUsage,
    ContentBlockDelta,
    ContentBlockStart,
    ContentBlockStop,
    ImageBlock,
    ImageMediaType,
    MessageDelta,
    MessageStart,
    MessageStop,
    PromptTokenCount,
    StopReason,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    TokenCountAccuracy,
    ToolResultBlock,
    ToolUseBlock,
    ToolUseDelta,
)
from lilbee.server.chat_dispatch.dispatch import (
    _TEMPLATE_MESSAGE_TOKENS,
    _TEMPLATE_PREAMBLE_TOKENS,
    ModelDoesNotSupportToolsError,
    ModelNotFoundError,
    _provider_chat_kwargs,
    _provider_messages,
    admit_images,
    count_request_tokens,
    dispatch_chat,
    dispatch_chat_stream,
    preflight_chat_request,
    resolve_counted_model,
    resolve_served_model,
)


@pytest.fixture
def services_with_model(monkeypatch):
    """Install a mock services container with one installed model."""
    from lilbee.core.config import cfg
    from tests.conftest import make_mock_services

    monkeypatch.setattr(cfg, "chat_model", "vendor/model::Q4")
    provider = MagicMock()
    provider.chat.return_value = ChatResult(
        text="hello", tool_calls=(), finish_reason=FinishReason.STOP
    )
    provider.supports_tools.return_value = False
    provider.estimate_chat_tokens.side_effect = lambda text, *, model=None: byte_token_estimate(
        text
    )

    services = make_mock_services(provider=provider)
    installed = MagicMock()
    installed.ref = "vendor/model::Q4"
    services.registry.list_installed = MagicMock(return_value=[installed])

    # KnownModelCache normally walks the registry + Ollama tags + frontier
    # APIs; here we hand it a fixed set so dispatch tests don't run real
    # discovery. The resolve() helper mirrors the production semantics:
    # canonical match wins, then the ``ollama/<bare:tag>`` probe.
    known = {"vendor/model::Q4", "ollama/gemma4:26b"}
    services.known_models.refs = MagicMock(return_value=known)

    def _resolve(model: str) -> str | None:
        if model in known:
            return model
        if "/" not in model and ":" in model:
            prefixed = f"ollama/{model}"
            if prefixed in known:
                return prefixed
        return None

    services.known_models.resolve = MagicMock(side_effect=_resolve)

    set_services(services)
    yield services
    set_services(None)


def _req(**overrides: Any) -> CanonicalChatRequest:
    base = {
        "model": "vendor/model::Q4",
        "messages": [CanonicalMessage(role="user", content=[TextBlock(text="hi")])],
    }
    base.update(overrides)
    return CanonicalChatRequest(**base)


class TestDispatchChat:
    def test_text_only_response(self, services_with_model) -> None:
        services_with_model.provider.chat.return_value = ChatResult(
            text="hello", tool_calls=(), finish_reason=FinishReason.STOP
        )
        resp = dispatch_chat(_req())
        assert resp.model == "vendor/model::Q4"
        assert resp.content == [TextBlock(text="hello")]
        assert resp.stop_reason == StopReason.END_TURN
        assert resp.id.startswith("msg_")

    def test_reasoning_parts_become_thinking_blocks_ahead_of_the_text(
        self, services_with_model
    ) -> None:
        services_with_model.provider.chat.return_value = ChatResult(
            text="hello",
            tool_calls=(),
            finish_reason=FinishReason.STOP,
            reasoning=("first", "", "second"),
        )
        resp = dispatch_chat(_req())
        assert resp.content == [
            ThinkingBlock(thinking="first"),
            ThinkingBlock(thinking="second"),
            TextBlock(text="hello"),
        ]

    def test_usage_carries_the_reasoning_token_count(self, services_with_model) -> None:
        services_with_model.provider.chat.return_value = ChatResult(
            text="hello",
            tool_calls=(),
            finish_reason=FinishReason.STOP,
            usage=TokenUsage(prompt_tokens=8, completion_tokens=20, reasoning_tokens=12),
        )
        resp = dispatch_chat(_req())
        assert resp.usage.reasoning_tokens == 12
        assert resp.usage.output_tokens == 20

    def test_tool_calls_force_tool_use_even_when_the_provider_says_stop(
        self, services_with_model
    ) -> None:
        """A provider that returns tool calls without saying so still means tool_use.

        FinishReason.coerce falls back to STOP for a missing or unknown value,
        so the response carried tool_use content under end_turn and a client
        reading stop_reason would not run the tools. The streaming path already
        refuses the same downgrade.
        """
        from lilbee.providers.base import ToolCall

        services_with_model.provider.chat.return_value = ChatResult(
            text="",
            tool_calls=(ToolCall(id="call_1", name="search", arguments='{"q": "x"}'),),
            finish_reason=FinishReason.STOP,
        )
        resp = dispatch_chat(_req())
        assert resp.stop_reason == StopReason.TOOL_USE
        assert any(getattr(block, "name", None) == "search" for block in resp.content)

    def test_empty_text_returns_empty_content(self, services_with_model) -> None:
        services_with_model.provider.chat.return_value = ChatResult(
            text="", tool_calls=(), finish_reason=FinishReason.STOP
        )
        resp = dispatch_chat(_req())
        assert resp.content == []

    def test_usage_threaded_from_result(self, services_with_model) -> None:
        """ChatResult.usage flows into the canonical response usage. (F4)"""
        services_with_model.provider.chat.return_value = ChatResult(
            text="hello",
            tool_calls=(),
            finish_reason=FinishReason.STOP,
            usage=TokenUsage(prompt_tokens=11, completion_tokens=4),
        )
        resp = dispatch_chat(_req())
        assert resp.usage == CanonicalUsage(input_tokens=11, output_tokens=4)

    def test_cached_prompt_tokens_threaded_from_result(self, services_with_model) -> None:
        """A provider's cache-reuse count reaches the canonical usage."""
        services_with_model.provider.chat.return_value = ChatResult(
            text="hello",
            tool_calls=(),
            finish_reason=FinishReason.STOP,
            usage=TokenUsage(prompt_tokens=423, completion_tokens=8, cached_prompt_tokens=404),
        )
        resp = dispatch_chat(_req())
        assert resp.usage == CanonicalUsage(
            input_tokens=423, output_tokens=8, cached_input_tokens=404
        )

    def test_cached_count_is_clamped_to_the_prompt_size(self, services_with_model) -> None:
        """A backend reporting more reuse than prompt cannot make a wire count negative."""
        services_with_model.provider.chat.return_value = ChatResult(
            text="hello",
            tool_calls=(),
            finish_reason=FinishReason.STOP,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=8, cached_prompt_tokens=99),
        )
        resp = dispatch_chat(_req())
        assert resp.usage.cached_input_tokens == 10
        assert resp.usage.uncached_input_tokens == 0

    def test_max_tokens_finish_reason_maps_to_max_tokens(self, services_with_model) -> None:
        services_with_model.provider.chat.return_value = ChatResult(
            text="cut", tool_calls=(), finish_reason=FinishReason.LENGTH
        )
        resp = dispatch_chat(_req())
        assert resp.stop_reason == StopReason.MAX_TOKENS

    def test_content_filter_finish_reason_maps_to_end_turn(self, services_with_model) -> None:
        services_with_model.provider.chat.return_value = ChatResult(
            text="", tool_calls=(), finish_reason=FinishReason.CONTENT_FILTER
        )
        resp = dispatch_chat(_req())
        assert resp.stop_reason == StopReason.END_TURN

    @pytest.mark.parametrize(
        "wire", ["max_tokens", "model_length", "model_context_window_exceeded"]
    )
    def test_another_engines_token_limit_string_maps_to_max_tokens(
        self, services_with_model, wire: str
    ) -> None:
        services_with_model.provider.chat.return_value = ChatResult(
            text="cut", tool_calls=(), finish_reason=FinishReason.coerce(wire)
        )
        resp = dispatch_chat(_req())
        assert resp.stop_reason == StopReason.MAX_TOKENS

    def test_unknown_finish_reason_maps_to_end_turn(self, services_with_model) -> None:
        services_with_model.provider.chat.return_value = ChatResult(
            text="answer", tool_calls=(), finish_reason=FinishReason.coerce("eos_token")
        )
        resp = dispatch_chat(_req())
        assert resp.stop_reason == StopReason.END_TURN

    def test_tool_call_becomes_tool_use_block(self, services_with_model) -> None:
        services_with_model.provider.supports_tools.return_value = True
        services_with_model.provider.chat.return_value = ChatResult(
            text="",
            tool_calls=(ToolCall(id="c1", name="search", arguments='{"q": "foo"}'),),
            finish_reason=FinishReason.TOOL_CALLS,
        )
        req = _req(
            tools=[
                CanonicalTool(
                    name="search",
                    description="Search",
                    input_schema={"type": "object"},
                )
            ],
        )
        resp = dispatch_chat(req)
        assert resp.stop_reason == StopReason.TOOL_USE
        tool_blocks = [b for b in resp.content if isinstance(b, ToolUseBlock)]
        assert len(tool_blocks) == 1
        assert tool_blocks[0].id == "c1"
        assert tool_blocks[0].name == "search"
        assert tool_blocks[0].input == {"q": "foo"}

    def test_tool_call_with_blank_id_gets_generated_id(self, services_with_model) -> None:
        services_with_model.provider.supports_tools.return_value = True
        services_with_model.provider.chat.return_value = ChatResult(
            text="",
            tool_calls=(ToolCall(id="", name="search", arguments="{}"),),
            finish_reason=FinishReason.TOOL_CALLS,
        )
        resp = dispatch_chat(
            _req(tools=[CanonicalTool(name="search", description="", input_schema={})])
        )
        tool_blocks = [b for b in resp.content if isinstance(b, ToolUseBlock)]
        assert tool_blocks[0].id.startswith("call_")

    def test_malformed_tool_arguments_fall_back_to_raw(self, services_with_model) -> None:
        services_with_model.provider.supports_tools.return_value = True
        services_with_model.provider.chat.return_value = ChatResult(
            text="",
            tool_calls=(ToolCall(id="c1", name="search", arguments="not json{"),),
            finish_reason=FinishReason.TOOL_CALLS,
        )
        resp = dispatch_chat(
            _req(tools=[CanonicalTool(name="search", description="", input_schema={})])
        )
        tool_blocks = [b for b in resp.content if isinstance(b, ToolUseBlock)]
        assert tool_blocks[0].input == {"_raw": "not json{"}

    def test_empty_tool_arguments_parse_to_empty_dict(self, services_with_model) -> None:
        services_with_model.provider.supports_tools.return_value = True
        services_with_model.provider.chat.return_value = ChatResult(
            text="",
            tool_calls=(ToolCall(id="c1", name="search", arguments=""),),
            finish_reason=FinishReason.TOOL_CALLS,
        )
        resp = dispatch_chat(
            _req(tools=[CanonicalTool(name="search", description="", input_schema={})])
        )
        tool_blocks = [b for b in resp.content if isinstance(b, ToolUseBlock)]
        assert tool_blocks[0].input == {}

    def test_unknown_model_raises_model_not_found(self, services_with_model) -> None:
        with pytest.raises(ModelNotFoundError) as exc_info:
            dispatch_chat(_req(model="missing/model::Q4"))
        assert exc_info.value.model == "missing/model::Q4"

    def test_a_request_that_names_no_model_passes_none_and_keeps_its_options(
        self, services_with_model
    ) -> None:
        resp = dispatch_chat(_req(names_model=False, temperature=0.25))
        sent = services_with_model.provider.chat.call_args.kwargs
        assert sent["model"] is None
        assert sent["options"]["temperature"] == 0.25
        assert resp.model == "vendor/model::Q4"

    def test_a_request_that_names_no_model_still_checks_the_configured_model(
        self, services_with_model
    ) -> None:
        with pytest.raises(ModelNotFoundError) as exc_info:
            dispatch_chat(_req(model="missing/model::Q4", names_model=False))
        assert exc_info.value.model == "missing/model::Q4"
        services_with_model.provider.chat.assert_not_called()

    def test_remote_prefixed_ref_resolves_via_cache(self, services_with_model) -> None:
        """A canonical ``ollama/...`` ref lands directly in the discovered set;
        the route hands it to the provider verbatim (bb-zsnf).
        """
        services_with_model.provider.chat.return_value = ChatResult(
            text="ok", tool_calls=(), finish_reason=FinishReason.STOP
        )
        resp = dispatch_chat(_req(model="ollama/gemma4:26b"))
        assert resp.model == "ollama/gemma4:26b"
        # Provider sees the canonical form, matching the cached ref.
        assert services_with_model.provider.chat.call_args.kwargs["model"] == "ollama/gemma4:26b"

    def test_bare_ollama_name_canonicalizes_via_cache(self, services_with_model) -> None:
        """A bare ``name:tag`` resolves to the cache's ``ollama/<name:tag>`` entry
        and the canonical form is what reaches the provider (bb-zsnf).
        """
        services_with_model.provider.chat.return_value = ChatResult(
            text="ok", tool_calls=(), finish_reason=FinishReason.STOP
        )
        resp = dispatch_chat(_req(model="gemma4:26b"))
        assert resp.model == "ollama/gemma4:26b"
        assert services_with_model.provider.chat.call_args.kwargs["model"] == "ollama/gemma4:26b"

    def test_bare_name_without_cache_entry_raises(self, services_with_model) -> None:
        """A bare ``name:tag`` with no matching ``ollama/<name:tag>`` in the
        discovered set surfaces ``ModelNotFoundError`` instead of silently
        forwarding a guess to Ollama.
        """
        with pytest.raises(ModelNotFoundError) as exc_info:
            dispatch_chat(_req(model="nonexistent:99b"))
        assert exc_info.value.model == "nonexistent:99b"

    def test_tools_against_unsupported_model_raises(self, services_with_model) -> None:
        services_with_model.provider.supports_tools.return_value = False
        with pytest.raises(ModelDoesNotSupportToolsError) as exc_info:
            dispatch_chat(_req(tools=[CanonicalTool(name="x", description="", input_schema={})]))
        assert exc_info.value.model == "vendor/model::Q4"

    def test_system_prompt_is_forwarded_as_system_message(self, services_with_model) -> None:
        dispatch_chat(_req(system="be terse"))
        sent_messages = services_with_model.provider.chat.call_args.kwargs["messages"]
        assert sent_messages[0] == {"role": "system", "content": "be terse"}

    def test_options_passed_to_provider(self, services_with_model) -> None:
        dispatch_chat(
            _req(
                temperature=0.2,
                top_p=0.8,
                top_k=20,
                max_tokens=64,
                stop=["</s>"],
            )
        )
        opts = services_with_model.provider.chat.call_args.kwargs["options"]
        assert opts == {
            "temperature": 0.2,
            "top_p": 0.8,
            "top_k": 20,
            "num_predict": 64,
            "stop": ["</s>"],
        }

    def test_min_p_passed_to_provider(self, services_with_model) -> None:
        dispatch_chat(_req(min_p=0.5))
        opts = services_with_model.provider.chat.call_args.kwargs["options"]
        assert opts == {"min_p": 0.5}

    def test_min_p_of_zero_passed_to_provider(self, services_with_model) -> None:
        dispatch_chat(_req(min_p=0.0))
        opts = services_with_model.provider.chat.call_args.kwargs["options"]
        assert opts == {"min_p": 0.0}

    def test_request_repeat_penalty_beats_the_user_setting(
        self, services_with_model, monkeypatch
    ) -> None:
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "repeat_penalty", 1.3)
        monkeypatch.setattr(cfg, "top_p", 0.9)
        dispatch_chat(_req(repeat_penalty=1.7))
        opts = services_with_model.provider.chat.call_args.kwargs["options"]
        assert opts == {"repeat_penalty": 1.7, "top_p": 0.9}

    def test_user_repeat_penalty_is_sent_when_the_request_has_none(
        self, services_with_model, monkeypatch
    ) -> None:
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "repeat_penalty", 1.3)
        dispatch_chat(_req())
        opts = services_with_model.provider.chat.call_args.kwargs["options"]
        assert opts == {"repeat_penalty": 1.3}

    def test_seed_and_penalties_passed_to_provider(self, services_with_model) -> None:
        dispatch_chat(
            _req(seed=7, frequency_penalty=0.5, presence_penalty=-0.5),
        )
        opts = services_with_model.provider.chat.call_args.kwargs["options"]
        assert opts == {
            "seed": 7,
            "frequency_penalty": 0.5,
            "presence_penalty": -0.5,
        }

    def test_seed_and_penalties_omitted_when_absent(self, services_with_model) -> None:
        """Unset sampler fields never reach the provider options."""
        dispatch_chat(_req(temperature=0.2))
        opts = services_with_model.provider.chat.call_args.kwargs["options"]
        assert opts == {"temperature": 0.2}

    def test_think_false_passed_to_provider(self, services_with_model) -> None:
        dispatch_chat(_req(think=False))
        opts = services_with_model.provider.chat.call_args.kwargs["options"]
        assert opts == {"think": False}

    @pytest.mark.parametrize(
        "response_format",
        [
            {"type": "text"},
            {"type": "json_object"},
            {"type": "json_schema", "json_schema": {"name": "city", "schema": {"type": "object"}}},
            {"type": "bogus"},
        ],
    )
    def test_response_format_passed_verbatim_to_provider(
        self, services_with_model, response_format
    ) -> None:
        dispatch_chat(_req(response_format=response_format))
        opts = services_with_model.provider.chat.call_args.kwargs["options"]
        assert opts == {"response_format": response_format}

    def test_response_format_omitted_when_unset(self, services_with_model) -> None:
        dispatch_chat(_req(temperature=0.2))
        opts = services_with_model.provider.chat.call_args.kwargs["options"]
        assert "response_format" not in opts

    def test_think_omitted_when_unset(self, services_with_model) -> None:
        dispatch_chat(_req(temperature=0.2))
        opts = services_with_model.provider.chat.call_args.kwargs["options"]
        assert "think" not in opts

    def test_tool_use_message_round_trips_as_assistant_tool_calls(
        self, services_with_model
    ) -> None:
        history = [
            CanonicalMessage(role="user", content=[TextBlock(text="search foo")]),
            CanonicalMessage(
                role="assistant",
                content=[
                    TextBlock(text="ok"),
                    ToolUseBlock(id="c1", name="search", input={"q": "foo"}),
                ],
            ),
            CanonicalMessage(
                role="tool",
                content=[ToolResultBlock(tool_use_id="c1", content=[TextBlock(text="42")])],
            ),
        ]
        dispatch_chat(_req(messages=history))
        sent = services_with_model.provider.chat.call_args.kwargs["messages"]
        # First message: plain user text
        assert sent[0] == {"role": "user", "content": "search foo"}
        # Second: assistant with tool_calls
        assert sent[1]["role"] == "assistant"
        assert sent[1]["content"] == "ok"
        assert sent[1]["tool_calls"][0]["id"] == "c1"
        assert sent[1]["tool_calls"][0]["type"] == "function"
        assert sent[1]["tool_calls"][0]["function"]["name"] == "search"
        assert sent[1]["tool_calls"][0]["function"]["arguments"] == '{"q": "foo"}'
        # Third: tool role with tool_call_id
        assert sent[2] == {"role": "tool", "tool_call_id": "c1", "content": "42"}

    def test_provider_tools_translation(self, services_with_model) -> None:
        services_with_model.provider.supports_tools.return_value = True
        dispatch_chat(
            _req(
                tools=[
                    CanonicalTool(
                        name="search",
                        description="Find docs",
                        input_schema={"type": "object", "properties": {}},
                    )
                ],
            )
        )
        tools = services_with_model.provider.chat.call_args.kwargs["tools"]
        assert tools == [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Find docs",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

    @pytest.mark.parametrize(
        "choice,expected",
        [
            (CanonicalToolChoice(mode="auto"), "auto"),
            (CanonicalToolChoice(mode="any"), "required"),
            (CanonicalToolChoice(mode="none"), "none"),
            (
                CanonicalToolChoice(mode="tool", tool_name="search"),
                {"type": "function", "function": {"name": "search"}},
            ),
        ],
    )
    def test_provider_tool_choice_translation(self, services_with_model, choice, expected) -> None:
        services_with_model.provider.supports_tools.return_value = True
        dispatch_chat(
            _req(
                tools=[CanonicalTool(name="search", description="", input_schema={})],
                tool_choice=choice,
            )
        )
        sent = services_with_model.provider.chat.call_args.kwargs["tool_choice"]
        assert sent == expected

    def test_assistant_text_only_message_translates_to_plain_content(
        self, services_with_model
    ) -> None:
        history = [
            CanonicalMessage(role="assistant", content=[TextBlock(text="prior")]),
            CanonicalMessage(role="user", content=[TextBlock(text="next")]),
        ]
        dispatch_chat(_req(messages=history))
        sent = services_with_model.provider.chat.call_args.kwargs["messages"]
        assert sent[0] == {"role": "assistant", "content": "prior"}

    def test_tool_role_with_multiple_results_emits_one_per_block(self, services_with_model) -> None:
        history = [
            CanonicalMessage(
                role="tool",
                content=[
                    ToolResultBlock(tool_use_id="a", content=[TextBlock(text="A")]),
                    ToolResultBlock(tool_use_id="b", content=[TextBlock(text="B")]),
                ],
            )
        ]
        dispatch_chat(_req(messages=history))
        sent = services_with_model.provider.chat.call_args.kwargs["messages"]
        # Two tool entries, one per result block
        assert sent == [
            {"role": "tool", "tool_call_id": "a", "content": "A"},
            {"role": "tool", "tool_call_id": "b", "content": "B"},
        ]

    def test_tool_results_with_text_keep_the_text_message(self, services_with_model) -> None:
        """A message carrying tool results AND text emits both, results first."""
        history = [
            CanonicalMessage(
                role="user",
                content=[
                    ToolResultBlock(tool_use_id="a", content=[TextBlock(text="result A")]),
                    TextBlock(text="and here is my follow-up"),
                ],
            )
        ]
        dispatch_chat(_req(messages=history))
        sent = services_with_model.provider.chat.call_args.kwargs["messages"]
        assert sent == [
            {"role": "tool", "tool_call_id": "a", "content": "result A"},
            {"role": "user", "content": "and here is my follow-up"},
        ]

    def test_tool_results_without_text_emit_no_empty_text_message(
        self, services_with_model
    ) -> None:
        history = [
            CanonicalMessage(
                role="tool",
                content=[ToolResultBlock(tool_use_id="a", content=[TextBlock(text="A")])],
            )
        ]
        dispatch_chat(_req(messages=history))
        sent = services_with_model.provider.chat.call_args.kwargs["messages"]
        assert sent == [{"role": "tool", "tool_call_id": "a", "content": "A"}]


class _FakeStream:
    """Test-only ``ClosableIterator[ChatStreamItem]``.

    This used to be an *async* iterator, despite the docstring, so every
    streaming test drove the async-native branch of the dispatch iterator
    rather than the sync path every real provider returns.
    """

    def __init__(self, frames):
        self._frames = list(frames)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if not self._frames:
            raise StopIteration
        return self._frames.pop(0)

    def close(self) -> None:
        self.closed = True


def _installed_manifest(task: ModelTask) -> MagicMock:
    manifest = MagicMock()
    manifest.task = task
    return manifest


class TestServedModelPreflight:
    """Any installed chat model passes the preflight; another task's model is refused."""

    def test_a_request_naming_another_installed_chat_model_is_served(
        self, services_with_model, monkeypatch
    ) -> None:
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "chat_model", "vendor/other::Q4")
        services_with_model.registry.get_manifest.return_value = _installed_manifest(ModelTask.CHAT)
        assert dispatch_chat(_req()).content == [TextBlock(text="hello")]
        services_with_model.registry.get_manifest.assert_called_once_with("vendor/model::Q4")
        assert services_with_model.provider.chat.call_args.kwargs["model"] == "vendor/model::Q4"

    def test_a_request_naming_an_installed_embedding_model_is_refused_as_not_a_chat_model(
        self, services_with_model, monkeypatch
    ) -> None:
        from lilbee.core.config import cfg
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        monkeypatch.setattr(cfg, "chat_model", "vendor/other::Q4")
        services_with_model.registry.get_manifest.return_value = _installed_manifest(
            ModelTask.EMBEDDING
        )
        with pytest.raises(ProviderError, match="is not a chat model") as exc_info:
            dispatch_chat(_req())
        assert exc_info.value.kind is ProviderErrorKind.BAD_REQUEST
        assert "'vendor/model::Q4'" in str(exc_info.value)
        assert "set it as the chat model" not in str(exc_info.value)
        services_with_model.provider.chat.assert_not_called()

    def test_a_local_model_with_no_manifest_goes_to_the_provider(
        self, services_with_model, monkeypatch
    ) -> None:
        """A model the registry does not list, such as a GGUF path, is the fleet's to load."""
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "chat_model", "vendor/other::Q4")
        services_with_model.registry.get_manifest.return_value = None
        assert preflight_chat_request(_req()) == "vendor/model::Q4"

    def test_an_uninstalled_model_is_still_not_found(self, services_with_model) -> None:
        with pytest.raises(ModelNotFoundError):
            preflight_chat_request(_req(model="vendor/missing::Q4"))
        services_with_model.registry.get_manifest.assert_not_called()

    def test_configured_local_model_passes_preflight(self, services_with_model) -> None:
        assert preflight_chat_request(_req()) == "vendor/model::Q4"
        services_with_model.registry.get_manifest.assert_not_called()

    def test_remote_ref_differing_from_configured_passes_preflight(
        self, services_with_model
    ) -> None:
        assert preflight_chat_request(_req(model="ollama/gemma4:26b")) == "ollama/gemma4:26b"
        services_with_model.registry.get_manifest.assert_not_called()

    async def test_stream_refuses_an_embedding_model_before_yielding(
        self, services_with_model, monkeypatch
    ) -> None:
        from lilbee.core.config import cfg
        from lilbee.providers.base import ProviderError

        monkeypatch.setattr(cfg, "chat_model", "vendor/other::Q4")
        services_with_model.registry.get_manifest.return_value = _installed_manifest(
            ModelTask.EMBEDDING
        )
        gen = dispatch_chat_stream(_req())
        with pytest.raises(ProviderError, match="is not a chat model"):
            await gen.__anext__()
        services_with_model.provider.chat.assert_not_called()


class TestDispatchChatStream:
    async def _drain(self, gen):
        return [event async for event in gen]

    async def test_text_only_stream_emits_open_delta_close_terminator(
        self, services_with_model
    ) -> None:
        stream = _FakeStream(["he", "llo"])
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(dispatch_chat_stream(_req()))

        assert isinstance(events[0], MessageStart)
        assert isinstance(events[1], ContentBlockStart)
        assert events[1].index == 0
        assert isinstance(events[1].block, TextBlock)
        assert isinstance(events[2], ContentBlockDelta)
        assert events[2].delta == TextDelta(text="he")
        assert isinstance(events[3], ContentBlockDelta)
        assert events[3].delta == TextDelta(text="llo")
        assert isinstance(events[4], ContentBlockStop)
        assert events[4].index == 0
        assert isinstance(events[5], MessageDelta)
        assert events[5].stop_reason == StopReason.END_TURN
        assert isinstance(events[-1], MessageStop)
        assert stream.closed is True

    async def test_reasoning_deltas_open_a_thinking_block_before_the_text_block(
        self, services_with_model
    ) -> None:
        stream = _FakeStream([ReasoningDelta("pl"), ReasoningDelta("an"), "answer"])
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(dispatch_chat_stream(_req()))
        starts = [e for e in events if isinstance(e, ContentBlockStart)]
        assert [(e.index, type(e.block)) for e in starts] == [(0, ThinkingBlock), (1, TextBlock)]
        deltas = [e for e in events if isinstance(e, ContentBlockDelta)]
        assert [(e.index, e.delta) for e in deltas] == [
            (0, ThinkingDelta(text="pl")),
            (0, ThinkingDelta(text="an")),
            (1, TextDelta(text="answer")),
        ]
        stops = [e.index for e in events if isinstance(e, ContentBlockStop)]
        assert stops == [0, 1]

    async def test_a_thinking_block_opens_with_empty_thinking(self, services_with_model) -> None:
        services_with_model.provider.chat.return_value = _FakeStream([ReasoningDelta("r")])
        events = await self._drain(dispatch_chat_stream(_req()))
        starts = [e for e in events if isinstance(e, ContentBlockStart)]
        assert starts[0] == ContentBlockStart(index=0, block=ThinkingBlock(thinking=""))

    async def test_text_then_reasoning_then_text_opens_three_blocks(
        self, services_with_model
    ) -> None:
        stream = _FakeStream(["a", ReasoningDelta("b"), "c"])
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(dispatch_chat_stream(_req()))
        starts = [e for e in events if isinstance(e, ContentBlockStart)]
        assert [(e.index, type(e.block)) for e in starts] == [
            (0, TextBlock),
            (1, ThinkingBlock),
            (2, TextBlock),
        ]

    async def test_stream_usage_frame_carries_reasoning_tokens(self, services_with_model) -> None:
        stream = _FakeStream(
            ["hi", TokenUsage(prompt_tokens=8, completion_tokens=20, reasoning_tokens=12)]
        )
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(dispatch_chat_stream(_req()))
        msg_delta = next(e for e in events if isinstance(e, MessageDelta))
        assert msg_delta.usage == CanonicalUsage(
            input_tokens=8, output_tokens=20, reasoning_tokens=12
        )

    async def test_stream_usage_frame_attaches_to_message_delta(self, services_with_model) -> None:
        """A trailing TokenUsage frame becomes the closing MessageDelta usage. (F4)"""
        stream = _FakeStream(["hi", TokenUsage(prompt_tokens=8, completion_tokens=2)])
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(dispatch_chat_stream(_req()))
        msg_delta = next(e for e in events if isinstance(e, MessageDelta))
        assert msg_delta.usage == CanonicalUsage(input_tokens=8, output_tokens=2)

    async def test_stream_usage_frame_carries_cached_prompt_tokens(
        self, services_with_model
    ) -> None:
        """The streamed usage frame reports cache reuse like the non-streamed one."""
        stream = _FakeStream(
            ["hi", TokenUsage(prompt_tokens=423, completion_tokens=8, cached_prompt_tokens=404)]
        )
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(dispatch_chat_stream(_req()))
        msg_delta = next(e for e in events if isinstance(e, MessageDelta))
        assert msg_delta.usage == CanonicalUsage(
            input_tokens=423, output_tokens=8, cached_input_tokens=404
        )

    async def test_stream_without_usage_frame_has_no_usage(self, services_with_model) -> None:
        stream = _FakeStream(["hi"])
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(dispatch_chat_stream(_req()))
        msg_delta = next(e for e in events if isinstance(e, MessageDelta))
        assert msg_delta.usage is None

    async def test_stream_length_finish_maps_to_max_tokens(self, services_with_model) -> None:
        """A StreamFinish(LENGTH) terminator closes the stream as MAX_TOKENS. (bb-ziks.46)"""
        stream = _FakeStream(["hi", StreamFinish(reason=FinishReason.LENGTH)])
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(dispatch_chat_stream(_req()))
        msg_delta = next(e for e in events if isinstance(e, MessageDelta))
        assert msg_delta.stop_reason == StopReason.MAX_TOKENS

    async def test_stream_unknown_finish_is_an_ordinary_end_of_turn(
        self, services_with_model
    ) -> None:
        stream = _FakeStream(["hi", StreamFinish(reason=FinishReason.coerce("eos_token"))])
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(dispatch_chat_stream(_req()))
        msg_delta = next(e for e in events if isinstance(e, MessageDelta))
        assert msg_delta.stop_reason == StopReason.END_TURN

    @pytest.mark.parametrize("wire", ["max_tokens", "model_length", "MAX_TOKENS"])
    async def test_stream_another_engines_token_limit_string_maps_to_max_tokens(
        self, services_with_model, wire: str
    ) -> None:
        stream = _FakeStream(["hi", StreamFinish(reason=FinishReason.coerce(wire))])
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(dispatch_chat_stream(_req()))
        msg_delta = next(e for e in events if isinstance(e, MessageDelta))
        assert msg_delta.stop_reason == StopReason.MAX_TOKENS

    async def test_stream_stop_finish_keeps_end_turn(self, services_with_model) -> None:
        stream = _FakeStream(["hi", StreamFinish(reason=FinishReason.STOP)])
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(dispatch_chat_stream(_req()))
        msg_delta = next(e for e in events if isinstance(e, MessageDelta))
        assert msg_delta.stop_reason == StopReason.END_TURN

    async def test_stream_finish_does_not_downgrade_tool_use(self, services_with_model) -> None:
        """A trailing finish frame must not override the TOOL_USE a tool stream set."""
        services_with_model.provider.supports_tools.return_value = True
        stream = _FakeStream(
            [
                ToolCallDelta(index=0, id="c1", name="search", arguments_delta='{"q":"x"}'),
                StreamFinish(reason=FinishReason.STOP),
            ]
        )
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(dispatch_chat_stream(_req()))
        msg_delta = next(e for e in events if isinstance(e, MessageDelta))
        assert msg_delta.stop_reason == StopReason.TOOL_USE

    async def test_empty_stream_yields_message_envelope_only(self, services_with_model) -> None:
        stream = _FakeStream([])
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(dispatch_chat_stream(_req()))
        kinds = [type(e).__name__ for e in events]
        # No content blocks were ever opened; just MessageStart + MessageDelta + MessageStop.
        assert kinds == ["MessageStart", "MessageDelta", "MessageStop"]

    async def test_stream_runs_preflight_off_the_event_loop(
        self, services_with_model, monkeypatch
    ) -> None:
        """The preflight can do blocking model discovery; it must not run on the loop."""
        import threading

        from lilbee.server.chat_dispatch import dispatch as dispatch_mod

        loop_thread = threading.current_thread()
        seen_threads: list[threading.Thread] = []
        real_preflight = dispatch_mod.preflight_chat_request

        def _recording_preflight(req):
            seen_threads.append(threading.current_thread())
            return real_preflight(req)

        monkeypatch.setattr(dispatch_mod, "preflight_chat_request", _recording_preflight)
        services_with_model.provider.chat.return_value = _FakeStream(["hi"])
        await self._drain(dispatch_chat_stream(_req()))
        assert seen_threads and seen_threads[0] is not loop_thread

    async def test_tool_call_stream_opens_and_closes_tool_use_block(
        self, services_with_model
    ) -> None:
        services_with_model.provider.supports_tools.return_value = True
        frames = [
            ToolCallDelta(index=0, id="c1", name="search", arguments_delta=None),
            ToolCallDelta(index=0, id=None, name=None, arguments_delta='{"q":'),
            ToolCallDelta(index=0, id=None, name=None, arguments_delta='"foo"}'),
        ]
        stream = _FakeStream(frames)
        services_with_model.provider.chat.return_value = stream

        events = await self._drain(
            dispatch_chat_stream(
                _req(tools=[CanonicalTool(name="search", description="", input_schema={})])
            )
        )

        starts = [e for e in events if isinstance(e, ContentBlockStart)]
        deltas = [e for e in events if isinstance(e, ContentBlockDelta)]
        stops = [e for e in events if isinstance(e, ContentBlockStop)]
        assert len(starts) == 1
        assert isinstance(starts[0].block, ToolUseBlock)
        assert starts[0].block.id == "c1"
        assert starts[0].block.name == "search"
        # Two argument-fragment deltas
        assert [d.delta for d in deltas] == [
            ToolUseDelta(partial_json='{"q":'),
            ToolUseDelta(partial_json='"foo"}'),
        ]
        assert len(stops) == 1
        msg_delta = next(e for e in events if isinstance(e, MessageDelta))
        assert msg_delta.stop_reason == StopReason.TOOL_USE

    async def test_text_then_tool_call_closes_text_block_first(self, services_with_model) -> None:
        services_with_model.provider.supports_tools.return_value = True
        frames = [
            "thinking",
            ToolCallDelta(index=0, id="c1", name="search", arguments_delta=None),
            ToolCallDelta(index=0, id=None, name=None, arguments_delta="{}"),
        ]
        stream = _FakeStream(frames)
        services_with_model.provider.chat.return_value = stream

        events = await self._drain(
            dispatch_chat_stream(
                _req(tools=[CanonicalTool(name="search", description="", input_schema={})])
            )
        )

        # Sequence: MessageStart, BlockStart(text), Delta(text), BlockStop(0),
        # BlockStart(tool@1), Delta(args), BlockStop(1), MessageDelta(TOOL_USE), MessageStop
        kinds = [type(e).__name__ for e in events]
        assert kinds == [
            "MessageStart",
            "ContentBlockStart",
            "ContentBlockDelta",
            "ContentBlockStop",
            "ContentBlockStart",
            "ContentBlockDelta",
            "ContentBlockStop",
            "MessageDelta",
            "MessageStop",
        ]
        block_starts = [e for e in events if isinstance(e, ContentBlockStart)]
        assert isinstance(block_starts[0].block, TextBlock)
        assert isinstance(block_starts[1].block, ToolUseBlock)
        assert block_starts[1].index == 1

    async def test_tool_then_text_opens_new_text_block(self, services_with_model) -> None:
        services_with_model.provider.supports_tools.return_value = True
        frames = [
            ToolCallDelta(index=0, id="c1", name="search", arguments_delta=None),
            ToolCallDelta(index=0, id=None, name=None, arguments_delta="{}"),
            "after",
        ]
        stream = _FakeStream(frames)
        services_with_model.provider.chat.return_value = stream

        events = await self._drain(
            dispatch_chat_stream(
                _req(tools=[CanonicalTool(name="search", description="", input_schema={})])
            )
        )
        block_starts = [e for e in events if isinstance(e, ContentBlockStart)]
        assert len(block_starts) == 2
        assert isinstance(block_starts[0].block, ToolUseBlock)
        assert isinstance(block_starts[1].block, TextBlock)

    async def test_stream_closes_iterator_on_generator_exit(self, services_with_model) -> None:
        stream = _FakeStream(["a", "b", "c", "d"])
        services_with_model.provider.chat.return_value = stream

        gen = dispatch_chat_stream(_req())
        # Pull two events then close early.
        first = await gen.__anext__()
        assert isinstance(first, MessageStart)
        await gen.aclose()
        assert stream.closed is True

    async def test_stream_unknown_model_raises_before_yielding(self, services_with_model) -> None:
        gen = dispatch_chat_stream(_req(model="missing/x"))
        with pytest.raises(ModelNotFoundError):
            await gen.__anext__()

    async def test_stream_tools_without_capability_raises_before_yielding(
        self, services_with_model
    ) -> None:
        services_with_model.provider.supports_tools.return_value = False
        gen = dispatch_chat_stream(
            _req(tools=[CanonicalTool(name="x", description="", input_schema={})])
        )
        with pytest.raises(ModelDoesNotSupportToolsError):
            await gen.__anext__()

    async def test_tool_call_with_blank_id_gets_generated_call_id(
        self, services_with_model
    ) -> None:
        services_with_model.provider.supports_tools.return_value = True
        frames = [
            ToolCallDelta(index=0, id=None, name="search", arguments_delta="{}"),
        ]
        stream = _FakeStream(frames)
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(
            dispatch_chat_stream(
                _req(tools=[CanonicalTool(name="search", description="", input_schema={})])
            )
        )
        starts = [e for e in events if isinstance(e, ContentBlockStart)]
        assert isinstance(starts[0].block, ToolUseBlock)
        assert starts[0].block.id.startswith("call_")
        assert starts[0].block.name == "search"

    async def test_new_tool_call_index_closes_prior_tool_block(self, services_with_model) -> None:
        services_with_model.provider.supports_tools.return_value = True
        frames = [
            ToolCallDelta(index=0, id="c1", name="search", arguments_delta="{}"),
            ToolCallDelta(index=1, id="c2", name="open", arguments_delta="{}"),
        ]
        stream = _FakeStream(frames)
        services_with_model.provider.chat.return_value = stream
        events = await self._drain(
            dispatch_chat_stream(
                _req(
                    tools=[
                        CanonicalTool(name="search", description="", input_schema={}),
                        CanonicalTool(name="open", description="", input_schema={}),
                    ]
                )
            )
        )
        starts = [e for e in events if isinstance(e, ContentBlockStart)]
        stops = [e for e in events if isinstance(e, ContentBlockStop)]
        assert len(starts) == 2
        assert all(isinstance(s.block, ToolUseBlock) for s in starts)
        # Two content blocks opened, two closed.
        assert len(stops) == 2

    async def test_text_between_argument_deltas_keeps_one_call_identity(
        self, services_with_model
    ) -> None:
        """A text frame closes the open tool block, so the next delta for the
        same call opens a second one. Continuation deltas carry no id or name,
        so it used to get a synthetic id and an empty name, splitting one call
        across two blocks."""
        services_with_model.provider.supports_tools.return_value = True
        frames = [
            ToolCallDelta(index=0, id="c1", name="search", arguments_delta='{"q":'),
            "thinking out loud",
            ToolCallDelta(index=0, id=None, name=None, arguments_delta='"x"}'),
        ]
        services_with_model.provider.chat.return_value = _FakeStream(frames)
        events = await self._drain(
            dispatch_chat_stream(
                _req(tools=[CanonicalTool(name="search", description="", input_schema={})])
            )
        )
        tool_starts = [
            e
            for e in events
            if isinstance(e, ContentBlockStart) and isinstance(e.block, ToolUseBlock)
        ]
        assert len(tool_starts) == 2
        assert {s.block.id for s in tool_starts} == {"c1"}
        assert {s.block.name for s in tool_starts} == {"search"}


class _SyncFakeStream:
    """Sync-only iterator that mimics the SDK provider's chat-stream return.

    The SDK path (``providers/sdk_llm_provider.py::_chat_stream``) is a plain
    sync generator with no ``__aiter__``. Used to verify ``dispatch_chat_stream``
    can drive a non-async-iterable provider stream without raising
    ``TypeError: object is not an async iterator``.
    """

    def __init__(self, frames):
        self._frames = list(frames)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if not self._frames:
            raise StopIteration
        return self._frames.pop(0)

    def close(self) -> None:
        self.closed = True


_CLOSE_WAIT_S = 10.0


class _BlockingStream:
    """A provider generator whose first read blocks until released; records its reads and close."""

    def __init__(self, close_requested: asyncio.Event) -> None:
        self.read_entered = threading.Event()
        self.release = threading.Event()
        self.closed = threading.Event()
        self.events: list[str] = []
        self.read_thread: int | None = None
        self.close_thread: int | None = None
        self._close_requested = close_requested
        self._frames = self._generate()

    def _generate(self) -> Iterator[str]:
        self.events.append("read-start")
        self.read_entered.set()
        self.release.wait()
        self.events.append("read-end")
        yield "late"

    def __iter__(self) -> _BlockingStream:
        return self

    def __next__(self) -> str:
        self.read_thread = threading.get_ident()
        return next(self._frames)

    @property
    def close(self) -> Callable[[], None]:
        # Read on the event loop when the dispatch hands the close to a thread.
        self._close_requested.set()
        return self._close

    def _close(self) -> None:
        self.close_thread = threading.get_ident()
        self.events.append("close")
        self._frames.close()
        self.closed.set()


_CALLER = contextvars.ContextVar("caller", default="unset")


class _ContextStream:
    """A provider stream that records the context variable it sees in each read and in close."""

    def __init__(self) -> None:
        self.seen: dict[str, list[str]] = {"next": [], "close": []}
        self._sent = False

    def __iter__(self) -> _ContextStream:
        return self

    def __next__(self) -> str:
        self.seen["next"].append(_CALLER.get())
        if self._sent:
            raise StopIteration
        self._sent = True
        return "hi"

    def close(self) -> None:
        self.seen["close"].append(_CALLER.get())


class _FailingCloseStream(_BlockingStream):
    """A blocking stream whose close raises after recording itself."""

    def _close(self) -> None:
        super()._close()
        raise RuntimeError("close boom")


class _SlowCloseStream:
    """A provider stream that ends normally and whose close blocks until released."""

    def __init__(self, close_requested: asyncio.Event) -> None:
        self.release_close = threading.Event()
        self.closed = threading.Event()
        self._close_requested = close_requested
        self._frames = iter(["hi"])

    def __iter__(self) -> _SlowCloseStream:
        return self

    def __next__(self) -> str:
        return next(self._frames)

    @property
    def close(self) -> Callable[[], None]:
        # Read on the event loop when the dispatch hands the close to the reader.
        self._close_requested.set()
        return self._close

    def _close(self) -> None:
        self.release_close.wait()
        self.closed.set()


class _CloseFailureLog(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.seen = threading.Event()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        self.seen.set()


class TestDispatchChatStreamSyncProvider:
    """``dispatch_chat_stream`` must work for providers whose stream is sync-only."""

    async def test_a_cancel_mid_read_closes_the_stream_after_the_read_returns(
        self, services_with_model
    ) -> None:
        close_requested = asyncio.Event()
        stream = _BlockingStream(close_requested)
        services_with_model.provider.chat.return_value = stream

        async def consume() -> None:
            async for _event in dispatch_chat_stream(_req()):
                pass

        consumer = asyncio.create_task(consume())
        await asyncio.to_thread(stream.read_entered.wait)
        consumer.cancel()
        await close_requested.wait()
        stream.release.set()

        with pytest.raises(asyncio.CancelledError):
            await consumer
        assert stream.events == ["read-start", "read-end", "close"]
        assert stream.close_thread == stream.read_thread

    async def test_a_cancel_during_the_close_after_a_normal_end_cancels_the_consumer(
        self, services_with_model
    ) -> None:
        close_requested = asyncio.Event()
        stream = _SlowCloseStream(close_requested)
        services_with_model.provider.chat.return_value = stream
        after_loop: list[str] = []

        async def consume() -> None:
            async for _event in dispatch_chat_stream(_req()):
                pass
            after_loop.append("consumer-continued")

        consumer = asyncio.create_task(consume())
        await close_requested.wait()
        consumer.cancel()
        stream.release_close.set()

        with pytest.raises(asyncio.CancelledError):
            await consumer
        assert after_loop == []
        assert await asyncio.to_thread(stream.closed.wait, _CLOSE_WAIT_S)

    async def test_a_client_disconnect_mid_read_closes_the_stream_after_the_read_returns(
        self, services_with_model
    ) -> None:
        stream = _BlockingStream(asyncio.Event())
        services_with_model.provider.chat.return_value = stream

        async def body() -> AsyncIterator[bytes]:
            async for _event in dispatch_chat_stream(_req()):
                yield b"event"

        async def receive() -> Any:
            await asyncio.to_thread(stream.read_entered.wait)
            return {"type": "http.disconnect"}

        async def send(_message: Any) -> None:
            return None

        response = ASGIStreamingResponse(iterator=body())
        await response.send_body(send, receive)
        stream.release.set()

        assert await asyncio.to_thread(stream.closed.wait, _CLOSE_WAIT_S)
        assert stream.events == ["read-start", "read-end", "close"]
        assert stream.close_thread == stream.read_thread

    async def test_frame_reads_and_the_close_run_in_the_callers_context(
        self, services_with_model
    ) -> None:
        stream = _ContextStream()
        services_with_model.provider.chat.return_value = stream

        async def consume() -> None:
            _CALLER.set("request-1")
            async for _event in dispatch_chat_stream(_req()):
                pass

        await asyncio.create_task(consume())

        assert stream.seen == {"next": ["request-1", "request-1"], "close": ["request-1"]}

    async def test_a_close_that_raises_after_a_cancel_is_logged_as_a_warning(
        self, services_with_model
    ) -> None:
        close_requested = asyncio.Event()
        stream = _FailingCloseStream(close_requested)
        services_with_model.provider.chat.return_value = stream
        handler = _CloseFailureLog()
        dispatch_log = logging.getLogger("lilbee.server.chat_dispatch.dispatch")
        dispatch_log.addHandler(handler)

        async def consume() -> None:
            async for _event in dispatch_chat_stream(_req()):
                pass

        try:
            consumer = asyncio.create_task(consume())
            await asyncio.to_thread(stream.read_entered.wait)
            consumer.cancel()
            await close_requested.wait()
            consumer.cancel()  # the second cancel, as an anyio scope re-cancels each wait
            stream.release.set()
            with pytest.raises(asyncio.CancelledError):
                await consumer
            assert await asyncio.to_thread(handler.seen.wait, _CLOSE_WAIT_S)
        finally:
            dispatch_log.removeHandler(handler)

        assert [r.levelno for r in handler.records] == [logging.WARNING]
        assert "close failed after a cancel" in handler.records[0].getMessage()
        assert handler.records[0].exc_info is not None
        assert str(handler.records[0].exc_info[1]) == "close boom"

    async def _drain(self, gen):
        return [event async for event in gen]

    async def test_drains_sync_iterator_without_blocking_event_loop(
        self, services_with_model
    ) -> None:
        stream = _SyncFakeStream(["hi", " there"])
        services_with_model.provider.chat.return_value = stream

        events = await self._drain(dispatch_chat_stream(_req()))

        text_deltas = [e.delta.text for e in events if isinstance(e, ContentBlockDelta)]
        assert text_deltas == ["hi", " there"]
        assert isinstance(events[0], MessageStart)
        assert isinstance(events[-1], MessageStop)
        # Stream must be closed in dispatch_chat_stream's finally block.
        assert stream.closed is True

    async def test_drains_empty_sync_iterator(self, services_with_model) -> None:
        stream = _SyncFakeStream([])
        services_with_model.provider.chat.return_value = stream

        events = await self._drain(dispatch_chat_stream(_req()))

        kinds = [type(e).__name__ for e in events]
        assert kinds == ["MessageStart", "MessageDelta", "MessageStop"]
        assert stream.closed is True


# One turn of a Claude Code conversation: a system prompt, three messages, two
# tool schemas. Each arm's number is llama-server's own ``usage.prompt_tokens``
# for the rendered prompt, measured on Qwen3-0.6B-Q8_0, and pins the direction
# of the estimate rather than its value.
_ENGINE_SYSTEM = (
    "You are Claude Code, Anthropic's official CLI for Claude.\n\n"
    "You are an interactive CLI tool that helps users with software engineering tasks.\n"
    "Use the instructions below and the tools available to you.\n\n"
    "IMPORTANT: Refuse to write code that may be used maliciously.\n"
)
_ENGINE_MESSAGES = [
    CanonicalMessage(
        role="user",
        content=[
            TextBlock(
                text="Read the config file and tell me what the chunk size is.\nThen explain why."
            )
        ],
    ),
    CanonicalMessage(role="assistant", content=[TextBlock(text="I'll read the file.")]),
    CanonicalMessage(role="user", content=[TextBlock(text="go ahead")]),
]
_ENGINE_TOOLS = [
    CanonicalTool(
        name="Read",
        description="Reads a file from the local filesystem.",
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The absolute path to the file"},
                "limit": {"type": "integer", "description": "The number of lines to read"},
            },
            "required": ["file_path"],
        },
    ),
    CanonicalTool(
        name="Bash",
        description="Executes a bash command and returns its output.",
        input_schema={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The command to execute"},
                "timeout": {"type": "number", "description": "Timeout in ms"},
            },
            "required": ["command"],
        },
    ),
]
_MEASURED_PROMPT_TOKENS = [
    ({}, 43),
    ({"system": _ENGINE_SYSTEM}, 100),
    ({"tools": _ENGINE_TOOLS}, 302),
    ({"system": _ENGINE_SYSTEM, "tools": _ENGINE_TOOLS}, 354),
]
_ONE_TURN = [CanonicalMessage(role="user", content=[TextBlock(text="hi")])]
# The same measurement for the cases the template's fixed tool preamble
# dominates: one short turn and one schema, with and without a forced call.
_SMALL_TOOL = CanonicalTool(
    name="Read",
    description="Reads a file.",
    input_schema={"type": "object", "properties": {"p": {"type": "string"}}, "required": ["p"]},
)
_MEASURED_TOOL_TOKENS = [
    pytest.param(_ENGINE_TOOLS[0], None, 182, id="one-schema"),
    pytest.param(_SMALL_TOOL, CanonicalToolChoice(mode="tool", tool_name="Read"), 145, id="forced"),
]
# Input that tokenizes at roughly one token per character or per UTF-8 byte. A
# chars-per-token average reads these short by up to three times, so they pin
# the direction of the fallback against any return to a ratio. Same instrument.
_DENSE_DIGITS = " ".join("0123456789" * 40)
_DENSE_IDS = "aG3kZpQ9xVb2Lm7TyRc0" * 40
_DENSE_CODE = "\n".join(f"    x{i} = {i}" for i in range(200))
_DENSE_JSON = '{ "a" : 1 , "b" : 2 , "c" : 3 }\n' * 40
_DENSE_CJK = "𠀀𠀁𠀂𠀃𠀄" * 40
_DENSE_EMOJI = "😀🧑‍🔬🚀🦄🌍" * 40
_MEASURED_DENSE_TOKENS = [
    pytest.param(_DENSE_DIGITS, 807, id="spaced-digits"),
    pytest.param(_DENSE_IDS, 768, id="random-ids"),
    pytest.param(_DENSE_CODE, 1987, id="newline-dense-code"),
    pytest.param(_DENSE_JSON, 888, id="pretty-printed-json"),
    pytest.param(_DENSE_CJK, 608, id="rare-cjk"),
    pytest.param(_DENSE_EMOJI, 328, id="emoji"),
]
# The same measurement on SmolLM3-3B-Q4_K_M, whose template substitutes a fixed
# system block of about 215 tokens when the request carries none. Every arm here
# holds the request text near empty, so the template rather than the input
# decides the count, which is the case a byte count of the request cannot see.
_MINIMAL_TOOL = CanonicalTool(name="a", description="", input_schema={})
_BIG_TOOLS = [
    CanonicalTool(
        name=f"Tool{i}",
        description="Reads a file from the local filesystem and returns its text.",
        input_schema={
            "type": "object",
            "properties": {
                f"field_{n}": {
                    "type": "string",
                    "description": (
                        "A parameter documented at the length a real tool documents one."
                    ),
                }
                for n in range(8)
            },
            "required": ["field_0"],
        },
    )
    for i in range(4)
]
_MANY_TURNS = [
    CanonicalMessage(role="user" if i % 2 == 0 else "assistant", content=[TextBlock(text=str(i))])
    for i in range(32)
]
_MEASURED_TEMPLATE_TOKENS = [
    pytest.param({"messages": [CanonicalMessage(role="user", content=[])]}, 248, id="empty-turn"),
    pytest.param({"messages": _ONE_TURN}, 249, id="one-short-turn"),
    pytest.param({"messages": _ONE_TURN, "tools": [_MINIMAL_TOOL]}, 354, id="minimal-tool"),
    pytest.param({"messages": _ONE_TURN, "tools": [_MINIMAL_TOOL] * 8}, 529, id="eight-tools"),
    pytest.param({"messages": _ONE_TURN, "tools": _BIG_TOOLS}, 1445, id="four-big-schemas"),
    pytest.param({"messages": _MANY_TURNS}, 432, id="thirty-two-turns"),
]
# Ordinary prose, where the estimate is at its loosest: one UTF-8 byte per token
# is the safe direction but English runs four to five bytes to the token. Same
# instrument, Qwen3-0.6B-Q8_0.
_PROSE_PARAGRAPH = (
    "The quick brown fox jumps over the lazy dog. Retrieval augmented generation "
    "systems combine a vector index with a language model so answers can cite the "
    "documents they came from. This paragraph exists to measure how an estimate "
    "behaves on ordinary English prose rather than on dense identifiers. "
) * 4
_MEASURED_PROSE_TOKENS = 217
_MEASURED_PROSE_CEILING = 7.0
# One tool call and the log it returned, measured at 2656 tokens on Qwen3-0.6B-Q8_0.
# The call arguments and the result body are most of the prompt here, so the arm
# fails if either stops being counted.
_TOOL_LOG = (
    "2026-09-18T10:00:00Z INFO indexed chunk 41 of 900 from survey_report.pdf\n"
    "2026-09-18T10:00:01Z INFO indexed chunk 42 of 900 from survey_report.pdf\n"
) * 30
_TOOL_EXCHANGE = [
    CanonicalMessage(role="user", content=[TextBlock(text="read it")]),
    CanonicalMessage(
        role="assistant",
        content=[
            ToolUseBlock(
                id="t1",
                name="Read",
                input={"file_path": "/var/log/lilbee/sync.log", "pattern": "indexed chunk " * 40},
            )
        ],
    ),
    CanonicalMessage(
        role="user",
        content=[ToolResultBlock(tool_use_id="t1", content=[TextBlock(text=_TOOL_LOG)])],
    ),
]
_MEASURED_TOOL_EXCHANGE_TOKENS = 2656


def _parallel_tool_results(count: int) -> list[CanonicalMessage]:
    """One canonical message returning *count* tool results at once."""
    return [
        CanonicalMessage(role="user", content=[TextBlock(text="go")]),
        CanonicalMessage(
            role="user",
            content=[
                ToolResultBlock(tool_use_id=f"t{i}", content=[TextBlock(text="")])
                for i in range(count)
            ],
        ),
    ]


# Claude Code returns parallel tool calls as several results inside ONE user
# message, and the translation gives each result its own wire message the
# template wraps in role markers. The bodies are empty here, so the count is
# template text alone. Measured on SmolLM3-3B-Q4_K_M, which counts higher at
# every arm than Qwen3-0.6B-Q8_0 does (17, 77, 269, 1037), so this list is the
# binding floor for both templates.
_MEASURED_PARALLEL_RESULT_TOKENS = [
    pytest.param(1, 254, id="one-result"),
    pytest.param(16, 329, id="sixteen-results"),
    pytest.param(64, 569, id="sixty-four-results"),
    pytest.param(256, 1529, id="two-hundred-fifty-six-results"),
]


class TestCountRequestTokens:
    """``count_request_tokens`` asks the engine for the prompt a chat call sends."""

    def test_counts_the_arguments_the_chat_call_would_send(self, services_with_model) -> None:
        services_with_model.provider.count_chat_prompt_tokens.return_value = 4242
        req = _req(tools=[_ENGINE_TOOLS[0]], system="be brief", think=False)

        assert count_request_tokens(req, canonical_model="vendor/model::Q4") == PromptTokenCount(
            tokens=4242, accuracy=TokenCountAccuracy.EXACT
        )
        assert services_with_model.provider.count_chat_prompt_tokens.call_args.kwargs == (
            _provider_chat_kwargs(req, "vendor/model::Q4")
        )

    def test_a_model_without_tool_support_is_still_counted(self, services_with_model) -> None:
        """Counting runs no tool, so the chat call's capability gate does not apply."""
        req = _req(tools=[_ENGINE_TOOLS[0]])
        services_with_model.provider.supports_tools.return_value = False

        assert resolve_served_model(req) == "vendor/model::Q4"
        with pytest.raises(ModelDoesNotSupportToolsError):
            preflight_chat_request(req)

    def test_an_unknown_model_is_still_rejected(self, services_with_model) -> None:
        with pytest.raises(ModelNotFoundError):
            resolve_served_model(_req(model="nope/missing"))

    def test_a_count_for_another_installed_chat_model_is_refused(
        self, services_with_model, monkeypatch
    ) -> None:
        """A count never switches the chat model, so it keeps the configured-model 400."""
        from lilbee.core.config import cfg
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        monkeypatch.setattr(cfg, "chat_model", "vendor/other::Q4")
        services_with_model.registry.get_manifest.return_value = _installed_manifest(ModelTask.CHAT)
        with pytest.raises(ProviderError, match=r"serves the configured chat model") as exc_info:
            resolve_counted_model(_req())
        assert exc_info.value.kind is ProviderErrorKind.BAD_REQUEST
        assert "(vendor/other::Q4)" in str(exc_info.value)
        assert "'vendor/model::Q4'" in str(exc_info.value)

    def test_a_count_for_the_served_or_a_remote_model_resolves(self, services_with_model) -> None:
        assert resolve_counted_model(_req()) == "vendor/model::Q4"
        assert resolve_counted_model(_req(model="ollama/gemma4:26b")) == "ollama/gemma4:26b"

    def test_a_count_for_an_embedding_model_says_it_is_not_a_chat_model(
        self, services_with_model, monkeypatch
    ) -> None:
        from lilbee.core.config import cfg
        from lilbee.providers.base import ProviderError

        monkeypatch.setattr(cfg, "chat_model", "vendor/other::Q4")
        services_with_model.registry.get_manifest.return_value = _installed_manifest(
            ModelTask.EMBEDDING
        )
        with pytest.raises(ProviderError, match="is not a chat model"):
            resolve_counted_model(_req())

    def test_a_backend_without_a_tokenizer_is_estimated(self, services_with_model) -> None:
        services_with_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        count = count_request_tokens(_req(), canonical_model="vendor/model::Q4")

        assert count.tokens > 0
        assert count.accuracy is TokenCountAccuracy.ESTIMATED

    def test_a_failed_count_is_estimated(self, services_with_model) -> None:
        from lilbee.providers.base import CountUnavailableError

        services_with_model.provider.count_chat_prompt_tokens.side_effect = CountUnavailableError(
            "did not count"
        )
        count = count_request_tokens(_req(), canonical_model="vendor/model::Q4")

        assert count.tokens > 0
        assert count.accuracy is TokenCountAccuracy.ESTIMATED

    @pytest.mark.parametrize(("extra", "measured"), _MEASURED_PROMPT_TOKENS)
    def test_the_estimate_never_falls_below_the_engines_own_count(
        self, services_with_model, extra: dict[str, Any], measured: int
    ) -> None:
        """Under-counting makes a client overflow its window, so the estimate stays above."""
        services_with_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        req = _req(messages=_ENGINE_MESSAGES, **extra)

        assert count_request_tokens(req, canonical_model="vendor/model::Q4").tokens >= measured

    @pytest.mark.parametrize(("tool", "tool_choice", "measured"), _MEASURED_TOOL_TOKENS)
    def test_the_estimate_covers_the_templates_tool_preamble(
        self,
        services_with_model,
        tool: CanonicalTool,
        tool_choice: CanonicalToolChoice | None,
        measured: int,
    ) -> None:
        """One short turn with one schema is almost entirely template preamble."""
        services_with_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        req = _req(messages=_ONE_TURN, tools=[tool], tool_choice=tool_choice)

        assert count_request_tokens(req, canonical_model="vendor/model::Q4").tokens >= measured

    @pytest.mark.parametrize(("text", "measured"), _MEASURED_DENSE_TOKENS)
    def test_the_estimate_holds_on_input_that_tokenizes_densely(
        self, services_with_model, text: str, measured: int
    ) -> None:
        """Input a chars-per-token average reads short, so a ratio fails this arm."""
        services_with_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        req = _req(messages=[CanonicalMessage(role="user", content=[TextBlock(text=text)])])

        assert count_request_tokens(req, canonical_model="vendor/model::Q4").tokens >= measured

    @pytest.mark.parametrize(("extra", "measured"), _MEASURED_TEMPLATE_TOKENS)
    def test_the_estimate_covers_a_template_that_supplies_its_own_system_block(
        self, services_with_model, extra: dict[str, Any], measured: int
    ) -> None:
        """A near-empty request whose cost is almost all template, not input."""
        services_with_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        req = _req(**extra)

        assert count_request_tokens(req, canonical_model="vendor/model::Q4").tokens >= measured

    def test_one_more_tool_costs_more_than_that_tools_own_text(self, services_with_model) -> None:
        """The template wraps each schema, so the allowance grows with the tool count."""
        services_with_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        one = count_request_tokens(
            _req(tools=[_MINIMAL_TOOL]), canonical_model="vendor/model::Q4"
        ).tokens
        two = count_request_tokens(
            _req(tools=[_MINIMAL_TOOL] * 2), canonical_model="vendor/model::Q4"
        ).tokens

        own_text = _MINIMAL_TOOL.name + _MINIMAL_TOOL.description
        own_text += json.dumps(_MINIMAL_TOOL.input_schema)
        assert two - one > len(own_text.encode("utf-8"))

    def test_the_estimate_stays_within_seven_times_the_count_on_prose(
        self, services_with_model
    ) -> None:
        """Prose is where a byte count is loosest, so the arm pins how loose."""
        services_with_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        req = _req(
            messages=[CanonicalMessage(role="user", content=[TextBlock(text=_PROSE_PARAGRAPH)])]
        )

        estimate = count_request_tokens(req, canonical_model="vendor/model::Q4").tokens
        assert (
            _MEASURED_PROSE_TOKENS <= estimate <= _MEASURED_PROSE_TOKENS * _MEASURED_PROSE_CEILING
        )

    def test_the_estimate_counts_a_tool_call_and_its_result(self, services_with_model) -> None:
        """Tool arguments and tool output reach the prompt, so they are counted."""
        services_with_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        req = _req(messages=_TOOL_EXCHANGE, tools=[_BIG_TOOLS[0]])

        estimate = count_request_tokens(req, canonical_model="vendor/model::Q4").tokens
        assert estimate >= _MEASURED_TOOL_EXCHANGE_TOKENS

    @pytest.mark.parametrize(("results", "measured"), _MEASURED_PARALLEL_RESULT_TOKENS)
    def test_the_estimate_covers_results_returned_in_parallel(
        self, services_with_model, results: int, measured: int
    ) -> None:
        """One message returning many results renders as many turns, not as one."""
        services_with_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        req = _req(messages=_parallel_tool_results(results))

        assert count_request_tokens(req, canonical_model="vendor/model::Q4").tokens >= measured

    def test_each_parallel_result_costs_another_turns_allowance(self, services_with_model) -> None:
        """The results are empty, so only the per-message allowance can grow with them."""
        services_with_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        counts = [
            count_request_tokens(
                _req(messages=_parallel_tool_results(k)), canonical_model="vendor/model::Q4"
            ).tokens
            for k in (1, 2, 4, 8)
        ]

        steps = [later - earlier for earlier, later in pairwise(counts)]
        assert steps[0] > 0
        assert steps == [steps[0], steps[0] * 2, steps[0] * 4]

    def test_the_estimate_counts_the_text_with_the_providers_counter(
        self, services_with_model
    ) -> None:
        """A counter that reads fewer tokens than bytes lowers the count; the allowances stay."""
        provider = services_with_model.provider
        provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        provider.estimate_chat_tokens.side_effect = None
        provider.estimate_chat_tokens.return_value = 3
        req = _req(
            system="be brief",
            messages=[CanonicalMessage(role="user", content=[TextBlock(text="hello there")])],
        )

        count = count_request_tokens(req, canonical_model="vendor/model::Q4")

        assert provider.estimate_chat_tokens.call_args == call(
            "be brief\nhello there", model="vendor/model::Q4"
        )
        assert count == PromptTokenCount(
            tokens=3 + _TEMPLATE_PREAMBLE_TOKENS + 2 * _TEMPLATE_MESSAGE_TOKENS,
            accuracy=TokenCountAccuracy.ESTIMATED,
        )

    def test_the_counter_reads_tool_schemas_tool_calls_and_tool_results(
        self, services_with_model
    ) -> None:
        """Every piece of text the request puts into the prompt reaches the counter in one call."""
        provider = services_with_model.provider
        provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        req = _req(messages=_TOOL_EXCHANGE, tools=[_BIG_TOOLS[0]])

        count_request_tokens(req, canonical_model="vendor/model::Q4")

        assert provider.estimate_chat_tokens.call_count == 1
        counted = provider.estimate_chat_tokens.call_args.args[0]
        tool_use = _TOOL_EXCHANGE[1].content[0]
        assert isinstance(tool_use, ToolUseBlock)
        for piece in (
            _BIG_TOOLS[0].name,
            _BIG_TOOLS[0].description,
            json.dumps(_BIG_TOOLS[0].input_schema),
            tool_use.name,
            json.dumps(tool_use.input),
            _TOOL_LOG,
            "read it",
        ):
            assert piece in counted


_PNG = ImageBlock(media_type=ImageMediaType.PNG, data="aGVsbG8=")
_PNG_PART = {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}


def _image_req(**overrides: Any) -> CanonicalChatRequest:
    messages = [CanonicalMessage(role="user", content=[TextBlock(text="look"), _PNG])]
    return _req(messages=messages, **overrides)


class TestAdmitImages:
    """A vision model keeps the images; any other model loses them, counted and logged."""

    def test_a_vision_model_keeps_the_images(self, services_with_model, caplog) -> None:
        services_with_model.provider.get_capabilities.return_value = ["completion", "vision"]
        req = _image_req()
        with caplog.at_level("WARNING"):
            assert admit_images(req, "vendor/model::Q4") is req
        assert "image" not in caplog.text

    def test_the_capability_check_asks_about_the_served_model(self, services_with_model) -> None:
        admit_images(_image_req(), "vendor/model::Q4")
        services_with_model.provider.get_capabilities.assert_called_once_with("vendor/model::Q4")

    def test_a_text_model_loses_the_images_and_logs_once(self, services_with_model, caplog) -> None:
        services_with_model.provider.get_capabilities.return_value = ["completion"]
        with caplog.at_level("WARNING"):
            admitted = admit_images(_image_req(), "vendor/model::Q4")
        assert admitted.dropped_images == 1
        assert admitted.messages[0].content == [TextBlock(text="look")]
        assert [r.getMessage() for r in caplog.records if "image" in r.getMessage()] == [
            f"Dropped 1 image part(s) from a chat request to vendor/model::Q4: "
            f"{IMAGES_DROPPED_REASON}"
        ]

    def test_the_log_names_the_projector(self, services_with_model, caplog) -> None:
        with caplog.at_level("WARNING"):
            admit_images(_image_req(), "vendor/model::Q4")
        assert "projector" in caplog.text

    def test_a_request_with_no_image_asks_nothing_of_the_provider(
        self, services_with_model
    ) -> None:
        req = _req()
        assert admit_images(req, "vendor/model::Q4") is req
        services_with_model.provider.get_capabilities.assert_not_called()

    def test_images_dropped_by_the_translator_are_logged_for_a_vision_model(
        self, services_with_model, caplog
    ) -> None:
        services_with_model.provider.get_capabilities.return_value = ["completion", "vision"]
        with caplog.at_level("WARNING"):
            admit_images(_req(dropped_images=1), "vendor/model::Q4")
        assert "Dropped 1 image part(s)" in caplog.text

    def test_an_image_only_request_to_a_text_model_is_a_bad_request(
        self, services_with_model
    ) -> None:
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        req = _req(messages=[CanonicalMessage(role="user", content=[_PNG])])
        with pytest.raises(ProviderError, match="holds only image content") as exc_info:
            admit_images(req, "vendor/model::Q4")
        assert exc_info.value.kind is ProviderErrorKind.BAD_REQUEST

    def test_an_image_beside_a_system_prompt_is_not_image_only(self, services_with_model) -> None:
        req = _req(system="be terse", messages=[CanonicalMessage(role="user", content=[_PNG])])
        admitted = admit_images(req, "vendor/model::Q4")
        assert admitted.dropped_images == 1
        assert admitted.messages == [CanonicalMessage(role="user", content=[])]

    def test_an_image_only_request_to_a_vision_model_is_admitted(self, services_with_model) -> None:
        services_with_model.provider.get_capabilities.return_value = ["completion", "vision"]
        req = _req(messages=[CanonicalMessage(role="user", content=[_PNG])])
        assert admit_images(req, "vendor/model::Q4") is req

    def test_dispatch_without_a_preflighted_model_admits_the_images(
        self, services_with_model
    ) -> None:
        dispatch_chat(_image_req())
        sent = services_with_model.provider.chat.call_args.kwargs["messages"]
        assert sent == [{"role": "user", "content": "look"}]

    async def test_stream_without_a_preflighted_model_admits_the_images(
        self, services_with_model
    ) -> None:
        services_with_model.provider.get_capabilities.return_value = ["completion", "vision"]
        services_with_model.provider.chat.return_value = _FakeStream(["hi"])
        gen = dispatch_chat_stream(_image_req())
        await gen.__anext__()
        sent = services_with_model.provider.chat.call_args.kwargs["messages"]
        assert sent[0]["content"] == [{"type": "text", "text": "look"}, _PNG_PART]
        await gen.aclose()

    async def test_stream_to_a_text_model_without_a_preflighted_model_drops_the_images(
        self, services_with_model
    ) -> None:
        services_with_model.provider.get_capabilities.return_value = ["completion"]
        services_with_model.provider.chat.return_value = _FakeStream(["hi"])
        gen = dispatch_chat_stream(_image_req())
        await gen.__anext__()
        sent = services_with_model.provider.chat.call_args.kwargs["messages"]
        assert sent == [{"role": "user", "content": "look"}]
        await gen.aclose()


class TestImageWire:
    """A turn with an image goes to the provider as a part list; every other turn as a string."""

    def test_a_turn_with_an_image_is_a_part_list_in_order(self) -> None:
        msg = CanonicalMessage(role="user", content=[_PNG, TextBlock(text="a"), _PNG])
        req = _req(messages=[msg])
        assert _provider_messages(req) == [
            {"role": "user", "content": [_PNG_PART, {"type": "text", "text": "a"}, _PNG_PART]}
        ]

    def test_a_text_turn_stays_a_string(self) -> None:
        assert _provider_messages(_req()) == [{"role": "user", "content": "hi"}]

    def test_an_image_turn_beside_a_tool_result_keeps_both(self) -> None:
        result = ToolResultBlock(tool_use_id="t1", content=[TextBlock(text="ok")])
        msg = CanonicalMessage(role="user", content=[result, _PNG])
        assert _provider_messages(_req(messages=[msg])) == [
            {"role": "tool", "tool_call_id": "t1", "content": "ok"},
            {"role": "user", "content": [_PNG_PART]},
        ]

    def test_an_image_on_a_tool_call_turn_rides_in_its_content(self) -> None:
        call = ToolUseBlock(id="t1", name="read", input={})
        msg = CanonicalMessage(role="assistant", content=[_PNG, call])
        wire = _provider_messages(_req(messages=[msg]))
        assert wire[0]["content"] == [_PNG_PART]
        assert wire[0]["tool_calls"][0]["id"] == "t1"


def _tool_msg(tool_use_id: str, *content: Any) -> CanonicalMessage:
    return CanonicalMessage(
        role="tool", content=[ToolResultBlock(tool_use_id=tool_use_id, content=list(content))]
    )


class TestToolResultImageWire:
    """Tool-result images ride in one labelled user message after the run of tool messages."""

    def test_the_images_follow_the_last_tool_message_with_a_label_each_result(self) -> None:
        messages = [
            _tool_msg("t1", TextBlock(text="seen"), _PNG),
            _tool_msg("t2", _PNG, _PNG),
            CanonicalMessage(role="user", content=[TextBlock(text="and?")]),
        ]
        wire = _provider_messages(_req(messages=messages))
        assert [m["role"] for m in wire] == ["tool", "tool", "user", "user"]
        assert [m["content"] for m in wire[:2]] == ["seen", ""]
        parts = wire[2]["content"]
        assert [p["type"] for p in parts] == ["text", "image_url", "text", "image_url", "image_url"]
        assert "t1" in parts[0]["text"]
        assert "t2" in parts[2]["text"]
        assert parts[1] == parts[3] == parts[4] == _PNG_PART
        assert wire[3] == {"role": "user", "content": "and?"}

    def test_images_keep_their_input_order_within_and_across_results(self) -> None:
        jpeg = ImageBlock(media_type=ImageMediaType.JPEG, data="d29ybGQ=")
        gif = ImageBlock(media_type=ImageMediaType.GIF, data="Zm9v")
        messages = [_tool_msg("t1", _PNG, jpeg), _tool_msg("t2", gif, _PNG)]
        parts = _provider_messages(_req(messages=messages))[2]["content"]
        urls = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
        assert urls == [
            "data:image/png;base64,aGVsbG8=",
            "data:image/jpeg;base64,d29ybGQ=",
            "data:image/gif;base64,Zm9v",
            "data:image/png;base64,aGVsbG8=",
        ]
        assert [p["type"] for p in parts] == ["text", "image_url", "image_url"] * 2
        assert "t1" in parts[0]["text"]
        assert "t2" in parts[3]["text"]

    def test_a_run_of_tool_results_ending_the_request_still_gets_its_image_message(self) -> None:
        wire = _provider_messages(_req(messages=[_tool_msg("t1", _PNG)]))
        assert [m["role"] for m in wire] == ["tool", "user"]
        assert wire[1]["content"][1] == _PNG_PART

    def test_a_result_without_images_adds_no_message_and_no_label(self) -> None:
        messages = [_tool_msg("t1", TextBlock(text="a")), _tool_msg("t2", _PNG)]
        wire = _provider_messages(_req(messages=messages))
        assert [m["role"] for m in wire] == ["tool", "tool", "user"]
        assert "t1" not in json.dumps(wire[2])

    def test_two_runs_of_tool_results_each_get_their_own_message(self) -> None:
        assistant = CanonicalMessage(role="assistant", content=[TextBlock(text="next")])
        messages = [_tool_msg("t1", _PNG), assistant, _tool_msg("t2", _PNG)]
        wire = _provider_messages(_req(messages=messages))
        assert [m["role"] for m in wire] == ["tool", "user", "assistant", "tool", "user"]
        assert "t1" in wire[1]["content"][0]["text"]
        assert "t2" in wire[4]["content"][0]["text"]


class TestToolResultImageAdmission:
    def test_a_text_model_loses_the_tool_result_images_and_counts_them(
        self, services_with_model
    ) -> None:
        req = _req(messages=[_tool_msg("t1", TextBlock(text="seen"), _PNG, _PNG)])
        admitted = admit_images(req, "vendor/model::Q4")
        assert admitted.dropped_images == 2
        assert [m["role"] for m in _provider_messages(admitted)] == ["tool"]

    def test_a_vision_model_keeps_the_tool_result_images(self, services_with_model) -> None:
        services_with_model.provider.get_capabilities.return_value = ["completion", "vision"]
        req = _req(messages=[_tool_msg("t1", _PNG)])
        assert admit_images(req, "vendor/model::Q4") is req

    def test_a_text_model_refuses_a_request_of_only_a_tool_result_image(
        self, services_with_model
    ) -> None:
        from lilbee.providers.base import ProviderError

        with pytest.raises(ProviderError, match="holds only image content"):
            admit_images(_req(messages=[_tool_msg("t1", _PNG)]), "vendor/model::Q4")


class TestImageTokenEstimate:
    """An image costs a fixed estimate; its bytes never reach the count."""

    def test_a_tool_result_image_adds_the_fixed_cost_and_is_an_estimate(
        self, services_with_model
    ) -> None:
        services_with_model.provider.count_chat_prompt_tokens.return_value = 100
        req = _req(messages=[_tool_msg("t1", TextBlock(text="x"), _PNG, _PNG)])
        count = count_request_tokens(req, canonical_model="vendor/model::Q4")
        assert count == PromptTokenCount(
            tokens=100 + 2 * IMAGE_TOKEN_ESTIMATE, accuracy=TokenCountAccuracy.ESTIMATED
        )

    def test_the_fallback_estimate_charges_a_tool_result_image(self, services_with_model) -> None:
        services_with_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        plain = _req(messages=[_tool_msg("t1", TextBlock(text="x"))])
        pictured = _req(messages=[_tool_msg("t1", TextBlock(text="x"), _PNG)])
        base = count_request_tokens(plain, canonical_model="vendor/model::Q4").tokens
        got = count_request_tokens(pictured, canonical_model="vendor/model::Q4").tokens
        assert got - base >= IMAGE_TOKEN_ESTIMATE

    def _estimate(self, services_with_model, *images: ImageBlock) -> int:
        services_with_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        msg = CanonicalMessage(role="user", content=[TextBlock(text="x"), *images])
        return count_request_tokens(_req(messages=[msg]), canonical_model="vendor/model::Q4").tokens

    def test_the_estimate_does_not_grow_with_the_image(self, services_with_model) -> None:
        small = self._estimate(services_with_model, _PNG)
        big = self._estimate(
            services_with_model, ImageBlock(media_type=ImageMediaType.PNG, data="A" * 400_000)
        )
        assert small == big

    def test_the_rendered_count_gains_the_image_cost_and_is_an_estimate(
        self, services_with_model
    ) -> None:
        services_with_model.provider.count_chat_prompt_tokens.return_value = 100
        msg = CanonicalMessage(role="user", content=[TextBlock(text="x"), _PNG, _PNG])
        count = count_request_tokens(_req(messages=[msg]), canonical_model="vendor/model::Q4")
        assert count == PromptTokenCount(
            tokens=100 + 2 * IMAGE_TOKEN_ESTIMATE, accuracy=TokenCountAccuracy.ESTIMATED
        )

    def test_an_image_costs_tokens(self) -> None:
        assert IMAGE_TOKEN_ESTIMATE > 0

    def test_each_image_adds_the_fixed_cost(self, services_with_model) -> None:
        none = self._estimate(services_with_model)
        one = self._estimate(services_with_model, _PNG)
        two = self._estimate(services_with_model, _PNG, _PNG)
        # The empty text of an image block adds one separator byte to the count.
        assert IMAGE_TOKEN_ESTIMATE <= one - none <= IMAGE_TOKEN_ESTIMATE + 1
        assert two - one == IMAGE_TOKEN_ESTIMATE + 1


def test_an_image_only_turn_to_a_text_model_keeps_the_turns_alternating(
    services_with_model,
) -> None:
    """Dropping the turn would put two assistant turns side by side."""
    messages = [
        CanonicalMessage(role="user", content=[TextBlock(text="hi")]),
        CanonicalMessage(role="assistant", content=[TextBlock(text="hello")]),
        CanonicalMessage(role="user", content=[_PNG]),
        CanonicalMessage(role="assistant", content=[TextBlock(text="a picture")]),
        CanonicalMessage(role="user", content=[TextBlock(text="and?")]),
    ]
    admitted = admit_images(_req(messages=messages), "vendor/model::Q4")
    roles = [m["role"] for m in _provider_messages(admitted)]
    assert roles == ["user", "assistant", "user", "assistant", "user"]
    assert _provider_messages(admitted)[2]["content"] == ""


def test_two_text_blocks_of_a_turn_join_with_no_separator(services_with_model) -> None:
    msg = CanonicalMessage(role="user", content=[TextBlock(text="ab"), TextBlock(text="cd")])
    assert _provider_messages(_req(messages=[msg])) == [{"role": "user", "content": "abcd"}]


class TestThinkingBlocksInTheEstimate:
    """A thinking block carries no text of its own into the counted prompt."""

    def test_a_thinking_block_adds_an_empty_piece_to_the_counted_text(
        self, services_with_model
    ) -> None:
        services_with_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        req = _req(
            messages=[
                CanonicalMessage(role="user", content=[TextBlock(text="hi")]),
                CanonicalMessage(
                    role="assistant",
                    content=[ThinkingBlock(thinking="secret " * 50), TextBlock(text="ok")],
                ),
            ]
        )

        count_request_tokens(req, canonical_model="vendor/model::Q4")

        counted = services_with_model.provider.estimate_chat_tokens.call_args.args[0]
        assert counted == "\nhi\n\nok"
