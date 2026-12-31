"""Tests for ``SdkLLMProvider``. The SDK-agnostic semantic layer.

These tests inject an inline ``FakeBackend`` satisfying the
``LlmSdkBackend`` Protocol, so they never touch the SDK or any
other third-party SDK. They verify message formatting, the API key each
request carries, option translation, error wrapping, streaming, and the
"optional method returns not-supported" paths.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any
from unittest import mock

import numpy as np
import pytest

from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.local_servers import LocalServerSpec
from lilbee.providers.model_ref import ProviderModelRef, parse_model_ref
from lilbee.providers.roles import WorkerRole
from lilbee.providers.sdk_backend import (
    CompletionRequest,
    CompletionResult,
    EmbeddingRequest,
    EmbeddingResult,
    StreamChunk,
)
from lilbee.providers.sdk_llm_provider import SdkLLMProvider


@dataclass
class FakeBackend:
    """Inline ``LlmSdkBackend`` implementation for tests."""

    complete_result: CompletionResult = field(
        default_factory=lambda: CompletionResult(content="hello", model="fake-model")
    )
    stream_chunks: list[StreamChunk] = field(default_factory=list)
    embed_result: EmbeddingResult = field(
        default_factory=lambda: EmbeddingResult(vectors=[[0.1, 0.2]])
    )
    list_models_result: list[str] = field(default_factory=list)
    show_model_result: dict[str, Any] | None = None
    raise_complete: Exception | None = None
    raise_embed: Exception | None = None
    raise_pull: Exception | None = None
    raise_configure_logging: Exception | None = None
    raise_mid_stream: Exception | None = None
    pull_not_supported: bool = False
    list_not_supported: bool = False
    show_not_supported: bool = False
    list_chat_models_not_supported: bool = False
    list_chat_models_result: list[str] = field(default_factory=list)
    supports_tools_result: bool = False
    complete_calls: list[CompletionRequest] = field(default_factory=list)
    embed_calls: list[EmbeddingRequest] = field(default_factory=list)
    logging_calls: list[bool] = field(default_factory=list)
    pull_calls: list[tuple[str, str]] = field(default_factory=list)
    list_models_calls: list[tuple[str, str, str]] = field(default_factory=list)
    list_chat_models_calls: list[str] = field(default_factory=list)
    supports_tools_calls: list[str] = field(default_factory=list)
    count_chat_tokens_result: int = 0
    raise_count: Exception | None = None
    count_chat_tokens_calls: list[tuple[ProviderModelRef, str]] = field(default_factory=list)

    def available(self) -> bool:
        return True

    def configure_logging(self, *, suppress_debug: bool) -> None:
        if self.raise_configure_logging is not None:
            raise self.raise_configure_logging
        self.logging_calls.append(suppress_debug)

    def complete(self, request: CompletionRequest) -> CompletionResult:
        self.complete_calls.append(request)
        if self.raise_complete is not None:
            raise self.raise_complete
        return self.complete_result

    def complete_stream(self, request: CompletionRequest) -> Iterator[StreamChunk]:
        self.complete_calls.append(request)
        if self.raise_complete is not None:
            raise self.raise_complete
        for idx, chunk in enumerate(self.stream_chunks):
            if self.raise_mid_stream is not None and idx > 0:
                raise self.raise_mid_stream
            yield chunk

    def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        self.embed_calls.append(request)
        if self.raise_embed is not None:
            raise self.raise_embed
        return self.embed_result

    def list_models(self, *, spec: LocalServerSpec, base_url: str, api_key: str) -> list[str]:
        self.list_models_calls.append((spec.key, base_url, api_key))
        if self.list_not_supported:
            raise NotImplementedError
        return self.list_models_result

    def list_chat_models(self, provider: str) -> list[str]:
        self.list_chat_models_calls.append(provider)
        if self.list_chat_models_not_supported:
            raise NotImplementedError
        return self.list_chat_models_result

    def pull_model(
        self,
        model: str,
        *,
        base_url: str,
        on_progress: Callable[..., Any] | None = None,
    ) -> None:
        self.pull_calls.append((model, base_url))
        if self.pull_not_supported:
            raise NotImplementedError
        if self.raise_pull is not None:
            raise self.raise_pull

    def show_model(self, model: str, *, base_url: str) -> dict[str, Any] | None:
        if self.show_not_supported:
            raise NotImplementedError
        return self.show_model_result

    def supports_tools(self, model_ref: str) -> bool:
        self.supports_tools_calls.append(model_ref)
        return self.supports_tools_result

    def count_chat_tokens(self, ref: ProviderModelRef, text: str) -> int:
        self.count_chat_tokens_calls.append((ref, text))
        if self.raise_count is not None:
            raise self.raise_count
        return self.count_chat_tokens_result


@pytest.fixture(autouse=True)
def _reset_chat_model() -> Iterator[None]:
    """Pin parseable model refs per test and restore the config after.

    The suite's subject is SDK dispatch, not model selection, so every test
    runs against explicit sample refs instead of the (unconfigured) defaults.
    """
    chat_snapshot = cfg.chat_model
    embed_snapshot = cfg.embedding_model
    json_snapshot = cfg.json_mode
    ollama_snapshot = cfg.ollama_base_url
    lm_studio_snapshot = cfg.lm_studio_base_url
    cfg.chat_model = "owner/chat-GGUF/chat.Q4_K_M.gguf"
    cfg.embedding_model = "owner/embed-GGUF/embed.Q8_0.gguf"
    yield
    cfg.chat_model = chat_snapshot
    cfg.embedding_model = embed_snapshot
    cfg.json_mode = json_snapshot
    cfg.ollama_base_url = ollama_snapshot
    cfg.lm_studio_base_url = lm_studio_snapshot


class TestChatNonStream:
    def test_returns_chat_result(self) -> None:
        from lilbee.providers.base import ChatResult, FinishReason

        backend = FakeBackend(complete_result=CompletionResult(content="hi", finish_reason="stop"))
        provider = SdkLLMProvider(backend)
        result = provider.chat([{"role": "user", "content": "hey"}])
        assert isinstance(result, ChatResult)
        assert result.text == "hi"
        assert result.finish_reason == FinishReason.STOP

    def test_chat_result_carries_the_reported_usage(self) -> None:
        from lilbee.providers.base import TokenUsage

        backend = FakeBackend(
            complete_result=CompletionResult(
                content="hi", usage=TokenUsage(prompt_tokens=11, completion_tokens=5)
            )
        )
        result = SdkLLMProvider(backend).chat([{"role": "user", "content": "hey"}])
        assert result.usage == TokenUsage(prompt_tokens=11, completion_tokens=5)

    def test_tool_calls_surface_in_chat_result(self) -> None:
        from lilbee.providers.base import ChatResult, FinishReason
        from lilbee.providers.sdk_backend import SdkToolCall

        backend = FakeBackend(
            supports_tools_result=True,
            complete_result=CompletionResult(
                content="",
                finish_reason="tool_calls",
                tool_calls=(SdkToolCall(id="c1", name="get_weather", arguments='{"city":"SF"}'),),
            ),
        )
        provider = SdkLLMProvider(backend)
        result = provider.chat(
            [{"role": "user", "content": "weather?"}],
            model="openai/gpt-4o",
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        )
        assert isinstance(result, ChatResult)
        assert result.finish_reason == FinishReason.TOOL_CALLS
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].id == "c1"
        assert result.tool_calls[0].name == "get_weather"
        assert result.tool_calls[0].arguments == '{"city":"SF"}'

    def test_chat_with_tools_returns_tool_calls(self) -> None:
        """Regression (bb-ziks.75): the SDK provider advertises tool support and its
        chat() handles tools, so chat_with_tools must route through it rather than
        inheriting the base stub that raises 'not supported'."""
        from lilbee.providers.base import ChatToolResult
        from lilbee.providers.sdk_backend import SdkToolCall

        backend = FakeBackend(
            supports_tools_result=True,
            complete_result=CompletionResult(
                content="ok",
                finish_reason="tool_calls",
                tool_calls=(SdkToolCall(id="c1", name="get_weather", arguments='{"city":"SF"}'),),
            ),
        )
        provider = SdkLLMProvider(backend)
        result = provider.chat_with_tools(
            [{"role": "user", "content": "weather?"}],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        )
        assert isinstance(result, ChatToolResult)
        assert result.content == "ok"
        assert [tc.name for tc in result.tool_calls] == ["get_weather"]

    def test_chat_with_tools_preserves_tool_linkage_fields(self) -> None:
        """A tool conversation's tool_calls/tool_call_id reach the backend intact.

        Stripping messages to role+content would sever the link between an
        assistant tool call and its result, breaking multi-turn tool use.
        """
        backend = FakeBackend(supports_tools_result=True)
        provider = SdkLLMProvider(backend)
        messages = [
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "w", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        ]
        provider.chat_with_tools(
            messages,  # type: ignore[arg-type]
            tools=[{"type": "function", "function": {"name": "w"}}],
        )
        sent = backend.complete_calls[-1].messages
        assert sent[1].get("tool_calls") == messages[1]["tool_calls"]
        assert sent[2].get("tool_call_id") == "c1"

    def test_tools_and_tool_choice_threaded_into_request_options(self) -> None:
        backend = FakeBackend(supports_tools_result=True)
        provider = SdkLLMProvider(backend)
        tools = [{"type": "function", "function": {"name": "get_weather"}}]
        provider.chat(
            [{"role": "user", "content": "x"}],
            model="openai/gpt-4o",
            tools=tools,
            tool_choice="required",
        )
        opts = backend.complete_calls[-1].options
        assert opts["tools"] == tools
        assert opts["tool_choice"] == "required"

    def test_tools_against_unsupported_model_raises_before_calling_backend(self) -> None:
        backend = FakeBackend(supports_tools_result=False)
        provider = SdkLLMProvider(backend)
        with pytest.raises(ProviderError, match="does not support tool calls"):
            provider.chat(
                [{"role": "user", "content": "x"}],
                model="openai/gpt-4o",
                tools=[{"type": "function", "function": {"name": "f"}}],
            )
        # Gating happens before the SDK call, so no request reaches the backend.
        assert backend.complete_calls == []

    def test_supports_tools_delegates_to_backend(self) -> None:
        backend = FakeBackend(supports_tools_result=True)
        provider = SdkLLMProvider(backend)
        assert provider.supports_tools("openai/gpt-4o") is True
        assert backend.supports_tools_calls == ["openai/gpt-4o"]

    def test_vision_slot_capacity_is_none(self) -> None:
        # Hosted backends have no local OCR slots; the ingest fan-out estimates.
        assert SdkLLMProvider(FakeBackend()).vision_slot_capacity() is None

    def test_builds_completion_request_with_parsed_ref(self) -> None:
        backend = FakeBackend()
        provider = SdkLLMProvider(backend)
        ref = "Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"
        provider.chat([{"role": "user", "content": "hey"}], model=ref)
        req = backend.complete_calls[-1]
        # Semantic layer passes the parsed ref; the adapter handles the
        # wire format when converting to SDK kwargs.
        assert req.ref.raw == ref
        assert req.ref.name == ref
        assert req.ref.provider == "local"
        # A local HF ref is not a local-server ref, so it carries no api_base.
        assert req.api_base is None

    def test_the_request_carries_the_role_of_the_call(self) -> None:
        backend = FakeBackend()
        provider = SdkLLMProvider(backend)
        provider.chat([{"role": "user", "content": "hi"}], model="openai/gpt-4o")
        provider.chat(
            [{"role": "user", "content": "hi"}], model="openai/gpt-4o", role=WorkerRole.VISION
        )
        assert [req.role for req in backend.complete_calls] == [WorkerRole.CHAT, WorkerRole.VISION]

    def test_api_model_omits_api_base(self) -> None:
        backend = FakeBackend()
        provider = SdkLLMProvider(backend)
        provider.chat([{"role": "user", "content": "hi"}], model="openai/gpt-4o")
        req = backend.complete_calls[-1]
        assert req.ref.provider == "openai"
        assert req.ref.name == "gpt-4o"
        assert req.api_base is None

    def test_passes_api_key_when_configured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        cfg.openai_api_key = "sk-x"
        backend = FakeBackend()
        provider = SdkLLMProvider(backend)
        provider.chat([{"role": "user", "content": "hi"}], model="openai/gpt-4o")
        assert backend.complete_calls[-1].api_key == "sk-x"

    def test_options_are_translated_per_ref(self) -> None:
        backend = FakeBackend()
        provider = SdkLLMProvider(backend)
        provider.chat(
            [{"role": "user", "content": "hi"}],
            model="openai/gpt-4o",
            options={"num_predict": 100, "top_k": 40, "temperature": 0.5},
        )
        req = backend.complete_calls[-1]
        assert req.options == {"max_tokens": 100, "temperature": 0.5}

    @pytest.mark.parametrize("stream", [False, True])
    def test_anthropic_seed_is_refused_before_any_request(self, stream: bool) -> None:
        backend = FakeBackend()
        provider = SdkLLMProvider(backend)
        with pytest.raises(ProviderError, match="seed") as caught:
            provider.chat(
                [{"role": "user", "content": "hi"}],
                model="anthropic/claude-sonnet-4-20250514",
                options={"seed": 1},
                stream=stream,
            )
        assert caught.value.kind is ProviderErrorKind.BAD_REQUEST
        assert backend.complete_calls == []

    @pytest.mark.parametrize("stream", [False, True])
    def test_anthropic_seed_with_response_format_is_refused_before_any_request(
        self, stream: bool
    ) -> None:
        backend = FakeBackend()
        provider = SdkLLMProvider(backend)
        with pytest.raises(ProviderError, match="seed") as caught:
            provider.chat(
                [{"role": "user", "content": "hi"}],
                model="anthropic/claude-sonnet-4-20250514",
                options={"seed": 0, "response_format": {"type": "json_object"}},
                stream=stream,
            )
        assert caught.value.kind is ProviderErrorKind.BAD_REQUEST
        assert backend.complete_calls == []

    def test_wraps_unexpected_errors_in_provider_error(self) -> None:
        backend = FakeBackend(raise_complete=RuntimeError("boom"))
        provider = SdkLLMProvider(backend)
        with pytest.raises(ProviderError, match="Chat failed: boom"):
            provider.chat([{"role": "user", "content": "hi"}])

    def test_passes_through_provider_error_unchanged(self) -> None:
        backend = FakeBackend(raise_complete=ProviderError("original"))
        provider = SdkLLMProvider(backend)
        with pytest.raises(ProviderError, match="original"):
            provider.chat([{"role": "user", "content": "hi"}])

    def test_configure_logging_called_with_false_when_json_mode_off(self) -> None:
        cfg.json_mode = False
        backend = FakeBackend()
        provider = SdkLLMProvider(backend)
        assert backend.logging_calls == []
        provider.chat([{"role": "user", "content": "hi"}])
        # Pin the VALUE, not just the length: cfg.json_mode=False must
        # propagate as suppress_debug=False so normal runs keep debug on.
        assert backend.logging_calls == [False]
        # Second call is a no-op (lazy one-shot initialization).
        provider.chat([{"role": "user", "content": "hi"}])
        assert backend.logging_calls == [False]

    def test_configure_logging_called_with_true_when_json_mode_on(self) -> None:
        cfg.json_mode = True
        backend = FakeBackend()
        provider = SdkLLMProvider(backend)
        provider.chat([{"role": "user", "content": "hi"}])
        # Pins cfg.json_mode=True -> backend.configure_logging(True).
        assert backend.logging_calls == [True]

    def test_configure_logging_error_is_swallowed(self) -> None:
        backend = FakeBackend(raise_configure_logging=ImportError("no sdk"))
        provider = SdkLLMProvider(backend)
        # Must not raise; the request should still reach complete().
        provider.chat([{"role": "user", "content": "hi"}])
        assert len(backend.complete_calls) == 1

    def test_initialization_shared_across_chat_and_embed(self) -> None:
        # Pins _ensure_initialized idempotence across methods on the same
        # instance: a chat followed by an embed must only invoke
        # configure_logging once.
        backend = FakeBackend()
        provider = SdkLLMProvider(backend)
        provider.chat([{"role": "user", "content": "hi"}])
        provider.embed(["text"])
        assert len(backend.logging_calls) == 1


class TestChatStream:
    def test_yields_content_tokens(self) -> None:
        backend = FakeBackend(stream_chunks=[StreamChunk(content="a"), StreamChunk(content="b")])
        provider = SdkLLMProvider(backend)
        result = provider.chat([{"role": "user", "content": "hi"}], stream=True)
        assert list(result) == ["a", "b"]

    def test_skips_empty_chunks(self) -> None:
        backend = FakeBackend(stream_chunks=[StreamChunk(content=""), StreamChunk(content="ok")])
        provider = SdkLLMProvider(backend)
        assert list(provider.chat([{"role": "user", "content": "hi"}], stream=True)) == ["ok"]

    def test_yields_tool_call_deltas_interleaved_with_text(self) -> None:
        from lilbee.providers.base import ToolCallDelta
        from lilbee.providers.sdk_backend import SdkToolCallDelta

        backend = FakeBackend(
            supports_tools_result=True,
            stream_chunks=[
                StreamChunk(content="He"),
                StreamChunk(
                    content="",
                    tool_call_deltas=(
                        SdkToolCallDelta(
                            index=0, id="c1", name="get_weather", arguments_delta=None
                        ),
                    ),
                ),
                StreamChunk(
                    content="",
                    tool_call_deltas=(
                        SdkToolCallDelta(
                            index=0, id=None, name=None, arguments_delta='{"city":"SF"}'
                        ),
                    ),
                ),
            ],
        )
        provider = SdkLLMProvider(backend)
        items = list(
            provider.chat(
                [{"role": "user", "content": "weather?"}],
                model="openai/gpt-4o",
                tools=[{"type": "function", "function": {"name": "get_weather"}}],
                stream=True,
            )
        )
        assert items[0] == "He"
        deltas = [i for i in items if isinstance(i, ToolCallDelta)]
        assert deltas[0].index == 0
        assert deltas[0].id == "c1"
        assert deltas[0].name == "get_weather"
        assert deltas[1].arguments_delta == '{"city":"SF"}'

    def test_emits_finish_frame_from_chunk_finish_reason(self) -> None:
        from lilbee.providers.base import FinishReason, StreamFinish

        backend = FakeBackend(
            stream_chunks=[
                StreamChunk(content="hi"),
                StreamChunk(content="", finish_reason="length"),
            ]
        )
        provider = SdkLLMProvider(backend)
        items = list(provider.chat([{"role": "user", "content": "hi"}], stream=True))
        assert items == ["hi", StreamFinish(reason=FinishReason.LENGTH)]

    def test_yields_the_usage_a_chunk_reports(self) -> None:
        from lilbee.providers.base import TokenUsage

        backend = FakeBackend(
            stream_chunks=[
                StreamChunk(content="hi"),
                StreamChunk(content="", usage=TokenUsage(prompt_tokens=7, completion_tokens=3)),
            ]
        )
        provider = SdkLLMProvider(backend)
        items = list(provider.chat([{"role": "user", "content": "hi"}], stream=True))
        assert items == ["hi", TokenUsage(prompt_tokens=7, completion_tokens=3)]

    def test_wraps_errors_when_opening_stream(self) -> None:
        backend = FakeBackend(raise_complete=RuntimeError("stream boom"))
        provider = SdkLLMProvider(backend)
        stream = provider.chat([{"role": "user", "content": "hi"}], stream=True)
        with pytest.raises(ProviderError, match="Chat failed: stream boom"):
            list(stream)

    def test_stream_propagates_provider_error(self) -> None:
        backend = FakeBackend(raise_complete=ProviderError("already wrapped"))
        provider = SdkLLMProvider(backend)
        stream = provider.chat([{"role": "user", "content": "hi"}], stream=True)
        with pytest.raises(ProviderError, match="already wrapped"):
            list(stream)

    def test_wraps_mid_iteration_errors(self) -> None:
        backend = FakeBackend(
            stream_chunks=[StreamChunk(content="a"), StreamChunk(content="b")],
            raise_mid_stream=RuntimeError("stream died"),
        )
        provider = SdkLLMProvider(backend)
        stream = provider.chat([{"role": "user", "content": "hi"}], stream=True)
        with pytest.raises(ProviderError, match="Chat failed: stream died"):
            list(stream)


@dataclass
class _ClosingBackend(FakeBackend):
    """A backend whose stream records that it was closed.

    It holds each stream, so only an explicit close ends it: dropping the last
    reference would close a generator on its own.
    """

    closes: int = 0
    opened: list[Iterator[StreamChunk]] = field(default_factory=list)

    def complete_stream(self, request: CompletionRequest) -> Iterator[StreamChunk]:
        stream = self._recorded(request)
        self.opened.append(stream)
        return stream

    def _recorded(self, request: CompletionRequest) -> Iterator[StreamChunk]:
        try:
            yield from super().complete_stream(request)
        finally:
            self.closes += 1


class TestChatStreamClosesBackendStream:
    def test_closes_after_the_last_item(self) -> None:
        backend = _ClosingBackend(stream_chunks=[StreamChunk(content="a")])
        provider = SdkLLMProvider(backend)
        assert list(provider.chat([{"role": "user", "content": "hi"}], stream=True)) == ["a"]
        assert backend.closes == 1

    def test_closes_when_the_consumer_stops_early(self) -> None:
        backend = _ClosingBackend(
            stream_chunks=[StreamChunk(content="a"), StreamChunk(content="b")]
        )
        provider = SdkLLMProvider(backend)
        stream = provider.chat([{"role": "user", "content": "hi"}], stream=True)
        assert next(stream) == "a"
        assert backend.closes == 0
        stream.close()
        assert backend.closes == 1

    def test_closes_and_raises_when_the_stream_fails(self) -> None:
        backend = _ClosingBackend(
            stream_chunks=[StreamChunk(content="a"), StreamChunk(content="b")],
            raise_mid_stream=RuntimeError("stream died"),
        )
        provider = SdkLLMProvider(backend)
        stream = provider.chat([{"role": "user", "content": "hi"}], stream=True)
        assert next(stream) == "a"
        with pytest.raises(ProviderError, match="Chat failed: stream died"):
            next(stream)
        assert backend.closes == 1


class TestEstimateChatTokens:
    def test_counts_with_the_backend_tokenizer_for_the_named_model(self) -> None:
        backend = FakeBackend(count_chat_tokens_result=7)
        provider = SdkLLMProvider(backend)
        assert provider.estimate_chat_tokens("hello there", model="openai/gpt-4o") == 7
        ref = parse_model_ref("openai/gpt-4o")
        assert backend.count_chat_tokens_calls == [(ref, "hello there")]

    def test_counts_for_the_configured_chat_model_when_none_is_named(self) -> None:
        backend = FakeBackend(count_chat_tokens_result=7)
        cfg.chat_model = "openai/o3-mini"
        provider = SdkLLMProvider(backend)
        assert provider.estimate_chat_tokens("hello there") == 7
        ref = parse_model_ref("openai/o3-mini")
        assert backend.count_chat_tokens_calls == [(ref, "hello there")]

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(NotImplementedError("no own tokenizer"), id="no-own-tokenizer"),
            pytest.param(ProviderError("tokenizer did not load"), id="tokenizer-failed"),
        ],
    )
    def test_falls_back_to_utf8_bytes_when_the_backend_cannot_count(self, error: Exception) -> None:
        """A failed or missing tokenizer must not fail the count route, nor read low."""
        backend = FakeBackend(raise_count=error)
        provider = SdkLLMProvider(backend)
        text = "héllo there"
        assert provider.estimate_chat_tokens(text, model="anthropic/claude-sonnet-4-5") == len(
            text.encode()
        )


class TestEmbed:
    def test_returns_vectors(self) -> None:
        backend = FakeBackend(embed_result=EmbeddingResult(vectors=[[0.0, 1.0]]))
        provider = SdkLLMProvider(backend)
        assert [v.tolist() for v in provider.embed(["hi"])] == [[0.0, 1.0]]

    def test_request_includes_api_base_for_ollama(self) -> None:
        backend = FakeBackend()
        cfg.embedding_model = "ollama/nomic-embed-text:latest"
        cfg.ollama_base_url = "http://localhost:11434"
        provider = SdkLLMProvider(backend)
        provider.embed(["hello"])
        assert backend.embed_calls[-1].api_base == "http://localhost:11434"

    def test_request_omits_api_base_for_api_model(self) -> None:
        backend = FakeBackend()
        cfg.embedding_model = "openai/text-embedding-3-small"
        provider = SdkLLMProvider(backend)
        provider.embed(["hello"])
        assert backend.embed_calls[-1].api_base is None

    def test_local_embed_model_omits_api_base(self) -> None:
        backend = FakeBackend()
        cfg.embedding_model = "org/Custom-Embed-GGUF/custom-Q4_K_M.gguf"
        provider = SdkLLMProvider(backend)
        provider.embed(["hello"])
        # Local HF refs keep their raw name; they are not local-server refs,
        # so api_base is resolved from the ref and stays None.
        req = backend.embed_calls[-1]
        assert req.ref.name == "org/Custom-Embed-GGUF/custom-Q4_K_M.gguf"
        assert req.ref.provider == "local"
        assert req.api_base is None

    def test_converts_sdk_float_lists_to_float32_arrays(self) -> None:
        # The SDK hands back JSON floats; the provider contract is float32 arrays.
        backend = FakeBackend(embed_result=EmbeddingResult(vectors=[[0.25, -0.5], [1.0, 0.0]]))
        vectors = SdkLLMProvider(backend).embed(["a", "b"])
        assert all(isinstance(v, np.ndarray) and v.dtype == np.float32 for v in vectors)
        assert [v.tolist() for v in vectors] == [[0.25, -0.5], [1.0, 0.0]]

    def test_embed_of_no_texts_returns_no_vectors(self) -> None:
        backend = FakeBackend(embed_result=EmbeddingResult(vectors=[]))
        assert SdkLLMProvider(backend).embed([]) == []

    def test_wraps_backend_errors(self) -> None:
        backend = FakeBackend(raise_embed=RuntimeError("oops"))
        provider = SdkLLMProvider(backend)
        with pytest.raises(ProviderError, match="Embedding failed: oops"):
            provider.embed(["hi"])

    def test_provider_error_passes_through(self) -> None:
        backend = FakeBackend(raise_embed=ProviderError("already"))
        provider = SdkLLMProvider(backend)
        with pytest.raises(ProviderError, match="already"):
            provider.embed(["hi"])

    def test_embed_sends_the_provider_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        cfg.openai_api_key = "sk-embed"
        cfg.embedding_model = "openai/text-embedding-3-small"
        backend = FakeBackend()
        provider = SdkLLMProvider(backend)
        provider.embed(["hi"])
        assert backend.embed_calls[-1].api_key == "sk-embed"


class TestListModels:
    def test_returns_backend_models(self) -> None:
        from lilbee.providers.local_servers import OLLAMA

        backend = FakeBackend(list_models_result=["a", "b"])
        provider = SdkLLMProvider(backend)
        # list_models merges across configured servers; pin one so the
        # backend's result passes through unduplicated.
        with mock.patch(
            "lilbee.providers.sdk_llm_provider.configured_local_servers",
            return_value=[(OLLAMA, "http://localhost:11434")],
        ):
            assert provider.list_models() == ["a", "b"]

    def test_each_server_is_listed_under_its_own_spec(self) -> None:
        from lilbee.providers.local_servers import LM_STUDIO, OLLAMA

        cfg.llm_api_key = "sk-lan"
        backend = FakeBackend(list_models_result=["m"])
        provider = SdkLLMProvider(backend)
        with mock.patch(
            "lilbee.providers.sdk_llm_provider.configured_local_servers",
            return_value=[(OLLAMA, "http://gpu-box:11434"), (LM_STUDIO, "http://gpu-box:1234")],
        ):
            provider.list_models()
        assert backend.list_models_calls == [
            ("ollama", "http://gpu-box:11434", "sk-lan"),
            ("lm_studio", "http://gpu-box:1234", "sk-lan"),
        ]

    def test_a_named_server_is_the_only_one_asked(self) -> None:
        from lilbee.providers.local_servers import LM_STUDIO, OLLAMA

        backend = FakeBackend(list_models_result=["m"])
        with mock.patch(
            "lilbee.providers.sdk_llm_provider.configured_local_servers",
            return_value=[(OLLAMA, "http://gpu-box:11434"), (LM_STUDIO, "http://gpu-box:1234")],
        ):
            assert SdkLLMProvider(backend).list_models(server=LM_STUDIO) == ["m"]
        assert [server for server, _url, _key in backend.list_models_calls] == ["lm_studio"]

    def test_returns_empty_when_backend_says_not_supported(self) -> None:
        backend = FakeBackend(list_not_supported=True)
        provider = SdkLLMProvider(backend)
        assert provider.list_models() == []

    def test_unreachable_server_is_skipped_not_raised(self) -> None:
        """An unexpected error from one server is swallowed (empty list), not raised."""

        class _FailingBackend(FakeBackend):
            def list_models(
                self, *, spec: LocalServerSpec, base_url: str, api_key: str
            ) -> list[str]:
                raise RuntimeError("boom")

        provider = SdkLLMProvider(_FailingBackend())
        assert provider.list_models() == []

    def test_provider_error_from_one_server_does_not_drop_others(self) -> None:
        """One unreachable server must not drop models served by another reachable one."""
        from lilbee.providers.local_servers import LM_STUDIO, OLLAMA

        down_url = "http://localhost:11434"
        up_url = "http://localhost:1234"

        class _PartlyDownBackend(FakeBackend):
            def list_models(
                self, *, spec: LocalServerSpec, base_url: str, api_key: str
            ) -> list[str]:
                if base_url == down_url:
                    raise ProviderError("ollama down")
                return ["lmstudio-model"]

        provider = SdkLLMProvider(_PartlyDownBackend())
        with mock.patch(
            "lilbee.providers.sdk_llm_provider.configured_local_servers",
            return_value=[(OLLAMA, down_url), (LM_STUDIO, up_url)],
        ):
            assert provider.list_models() == ["lmstudio-model"]


class TestListChatModels:
    def test_returns_backend_catalog(self) -> None:
        backend = FakeBackend(list_chat_models_result=["openai/gpt-4o"])
        provider = SdkLLMProvider(backend)
        assert provider.list_chat_models("openai") == ["openai/gpt-4o"]
        assert backend.list_chat_models_calls == ["openai"]

    def test_not_supported_returns_empty(self) -> None:
        backend = FakeBackend(list_chat_models_not_supported=True)
        provider = SdkLLMProvider(backend)
        assert provider.list_chat_models("openai") == []

    def test_initializes_backend_before_query(self) -> None:
        # The provider must apply cfg.json_mode suppression before the
        # catalog call, otherwise the SDK banner can leak.
        cfg.json_mode = True
        backend = FakeBackend(list_chat_models_result=["m"])
        provider = SdkLLMProvider(backend)
        provider.list_chat_models("openai")
        assert backend.logging_calls == [True]

    def test_wraps_unexpected_errors(self) -> None:
        class _FailingBackend(FakeBackend):
            def list_chat_models(self, provider: str) -> list[str]:
                raise RuntimeError("catalog boom")

        provider = SdkLLMProvider(_FailingBackend())
        with pytest.raises(ProviderError, match="Listing chat models failed"):
            provider.list_chat_models("openai")

    def test_propagates_provider_error_unchanged(self) -> None:
        class _WrappedError(FakeBackend):
            def list_chat_models(self, provider: str) -> list[str]:
                raise ProviderError("already-typed")

        provider = SdkLLMProvider(_WrappedError())
        with pytest.raises(ProviderError, match="already-typed"):
            provider.list_chat_models("openai")


class TestPullModel:
    def test_forwards_to_backend(self) -> None:
        backend = FakeBackend()
        cfg.ollama_base_url = "http://localhost:11434"
        provider = SdkLLMProvider(backend)
        provider.pull_model("ollama/m")
        assert backend.pull_calls[-1] == ("ollama/m", "http://localhost:11434")

    def test_not_supported_raises_provider_error(self) -> None:
        backend = FakeBackend(pull_not_supported=True)
        provider = SdkLLMProvider(backend)
        with pytest.raises(ProviderError, match="does not support pulling"):
            provider.pull_model("ollama/m")

    def test_wraps_unexpected_errors(self) -> None:
        class _FailingBackend(FakeBackend):
            def pull_model(
                self,
                model: str,
                *,
                base_url: str,
                on_progress: Any = None,
            ) -> None:
                raise RuntimeError("network boom")

        provider = SdkLLMProvider(_FailingBackend())
        with pytest.raises(ProviderError, match="Cannot pull model 'ollama/m': network boom"):
            provider.pull_model("ollama/m")

    def test_propagates_provider_error_unchanged(self) -> None:
        class _WrappedError(FakeBackend):
            def pull_model(
                self,
                model: str,
                *,
                base_url: str,
                on_progress: Any = None,
            ) -> None:
                raise ProviderError("already-typed")

        provider = SdkLLMProvider(_WrappedError())
        with pytest.raises(ProviderError, match="already-typed"):
            provider.pull_model("ollama/m")


class TestShowModel:
    def test_forwards_result(self) -> None:
        backend = FakeBackend(show_model_result={"parameters": "t 0.1"})
        provider = SdkLLMProvider(backend)
        assert provider.show_model("ollama/m") == {"parameters": "t 0.1"}

    def test_not_supported_returns_none(self) -> None:
        backend = FakeBackend(show_not_supported=True)
        provider = SdkLLMProvider(backend)
        assert provider.show_model("ollama/m") is None

    def test_wraps_unexpected_errors(self) -> None:
        class _FailingBackend(FakeBackend):
            def show_model(self, model: str, *, base_url: str) -> dict[str, Any] | None:
                raise RuntimeError("metadata boom")

        provider = SdkLLMProvider(_FailingBackend())
        with pytest.raises(ProviderError, match="Showing model 'ollama/m' failed: metadata boom"):
            provider.show_model("ollama/m")

    def test_propagates_provider_error_unchanged(self) -> None:
        class _WrappedError(FakeBackend):
            def show_model(self, model: str, *, base_url: str) -> dict[str, Any] | None:
                raise ProviderError("already-typed")

        provider = SdkLLMProvider(_WrappedError())
        with pytest.raises(ProviderError, match="already-typed"):
            provider.show_model("ollama/m")


class TestGetCapabilities:
    def test_returns_backend_capabilities_without_vision(self) -> None:
        backend = FakeBackend(show_model_result={"capabilities": ["completion", "vision", "tools"]})
        provider = SdkLLMProvider(backend)
        assert provider.get_capabilities("ollama/m") == ["completion", "tools"]

    def test_empty_when_show_model_returns_none(self) -> None:
        backend = FakeBackend(show_model_result=None)
        provider = SdkLLMProvider(backend)
        assert provider.get_capabilities("ollama/m") == []

    def test_empty_when_capabilities_not_a_list(self) -> None:
        backend = FakeBackend(show_model_result={"capabilities": "something"})
        provider = SdkLLMProvider(backend)
        assert provider.get_capabilities("ollama/m") == []

    def test_missing_capabilities_key_returns_empty(self) -> None:
        backend = FakeBackend(show_model_result={"parameters": "x"})
        provider = SdkLLMProvider(backend)
        assert provider.get_capabilities("ollama/m") == []


class TestShutdown:
    def test_idempotent_and_preserves_backend_state(self) -> None:
        backend = FakeBackend()
        provider = SdkLLMProvider(backend)
        # Calling shutdown twice must not raise and must not trigger any
        # backend calls (SDK providers hold no lilbee-side resources).
        provider.shutdown()
        provider.shutdown()
        assert backend.complete_calls == []
        assert backend.embed_calls == []
