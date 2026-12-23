"""Route tests for the Anthropic-shaped ``/v1/messages`` surface."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from litestar import Litestar
from litestar.testing import AsyncTestClient

from lilbee.app.services import get_services, set_services
from lilbee.providers.base import (
    ChatResult,
    FinishReason,
    ReasoningDelta,
    ToolCall,
    byte_token_estimate,
)
from lilbee.providers.roles import WorkerRole, configured_model_message
from lilbee.server import auth as _auth_mod
from lilbee.server.anthropic_api.routes import COUNT_ACCURACY_HEADER, anthropic_router
from lilbee.server.chat_dispatch.canonical import (
    IMAGES_DROPPED_HEADER,
    IMAGES_DROPPED_REASON,
    IMAGES_DROPPED_REASON_HEADER,
    IMAGES_ONLY_MESSAGE,
    TokenCountAccuracy,
)
from lilbee.server.chat_dispatch.concurrency import chat_gate
from lilbee.server.provider_status import UNAVAILABLE_RETRY_AFTER_SECONDS

INSTALLED_REF = "vendor/Model-GGUF/model-Q4.gguf"
_IMAGE = {
    "type": "image",
    "source": {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="},
}
_IMAGE_PART = {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}


def _h() -> dict[str, str]:
    """Auth header carrying the active session token (Claude Code's shape)."""
    return {"Authorization": f"Bearer {_auth_mod.session_manager.token}"}


def _build_app() -> Litestar:
    return Litestar(route_handlers=[anthropic_router], logging_config=None)


def _body(**overrides) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": INSTALLED_REF,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}],
    }
    body.update(overrides)
    return body


def _installed_chat_model(ref: str = INSTALLED_REF) -> MagicMock:
    manifest = MagicMock()
    manifest.ref = ref
    manifest.task = "chat"
    manifest.downloaded_at = "2026-05-15T00:00:00+00:00"
    return manifest


def _services_with(provider: MagicMock, installed: list[MagicMock]) -> Any:
    from tests.conftest import make_mock_services

    provider.max_concurrent_chats.return_value = 1
    provider.served_chat_ctx.return_value = None
    provider.estimate_chat_tokens.side_effect = lambda text, *, model=None: byte_token_estimate(
        text
    )
    services = make_mock_services(provider=provider)
    services.registry.list_installed = MagicMock(return_value=installed)
    refs = {m.ref for m in installed}
    services.known_models.refs = MagicMock(return_value=refs)
    services.known_models.resolve = MagicMock(
        side_effect=lambda model: model if model in refs else None
    )
    return services


@pytest.fixture
def services_with_chat_model(monkeypatch):
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "chat_model", INSTALLED_REF)
    provider = MagicMock()
    provider.chat.return_value = ChatResult(
        text="hello", tool_calls=(), finish_reason=FinishReason.STOP
    )
    provider.supports_tools.return_value = False
    services = _services_with(provider, [_installed_chat_model()])
    set_services(services)
    yield services
    set_services(None)


@pytest.fixture
def _auth_token():
    previous = _auth_mod.session_manager.token
    previous_init = _auth_mod.session_manager._initialized
    _auth_mod.session_manager.token = "test-token-" + "x" * 40
    _auth_mod.session_manager._initialized = True
    yield
    _auth_mod.session_manager.token = previous
    _auth_mod.session_manager._initialized = previous_init


@pytest.fixture(autouse=True)
def _clear_chat_lock():
    chat_gate.cache_clear()
    yield
    chat_gate.cache_clear()


class FakeProviderStream:
    """``ClosableIterator`` mimicking the provider streaming protocol."""

    def __init__(self, frames: list[Any]) -> None:
        self._frames = list(frames)
        self.closed = False

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        if not self._frames:
            raise StopIteration
        return self._frames.pop(0)

    def close(self) -> None:
        self.closed = True


def _sse_events(body: bytes) -> list[tuple[str, Any]]:
    """Parse an Anthropic SSE body into (event_type, payload) pairs."""
    out: list[tuple[str, Any]] = []
    for frame in body.decode().split("\n\n"):
        frame = frame.strip()
        if not frame:
            continue
        lines = frame.split("\n")
        assert lines[0].startswith("event: "), frame
        assert lines[1].startswith("data: "), frame
        out.append((lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: "))))
    return out


class TestAuth:
    async def test_missing_token_is_401_in_anthropic_envelope(
        self, services_with_chat_model, _auth_token
    ):
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body())
        assert resp.status_code == 401
        body = resp.json()
        assert body["type"] == "error"
        assert body["error"]["type"] == "authentication_error"

    async def test_auth_wins_over_body_validation(self, services_with_chat_model, _auth_token):
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json={"model": 5})
        assert resp.status_code == 401


class TestValidation:
    async def test_missing_max_tokens_is_400_envelope(self, services_with_chat_model, _auth_token):
        body = _body()
        del body["max_tokens"]
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"
        assert "max_tokens" in resp.json()["error"]["message"]

    async def test_image_beside_text_is_dropped_and_reported(
        self, services_with_chat_model, _auth_token
    ):
        body = _body(
            messages=[{"role": "user", "content": [_IMAGE, {"type": "text", "text": "q"}]}]
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 200
        assert resp.headers[IMAGES_DROPPED_HEADER] == "1"
        assert resp.headers[IMAGES_DROPPED_REASON_HEADER] == IMAGES_DROPPED_REASON
        assert resp.json()["content"] == [{"type": "text", "text": "hello"}]
        sent = services_with_chat_model.provider.chat.call_args.kwargs["messages"]
        assert [m["content"] for m in sent] == ["q"]

    async def test_image_block_with_null_source_is_a_400(
        self, services_with_chat_model, _auth_token
    ):
        malformed = {"type": "image", "source": None}
        body = _body(
            messages=[{"role": "user", "content": [malformed, {"type": "text", "text": "q"}]}]
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 400
        assert "source type None" in resp.json()["error"]["message"]
        services_with_chat_model.provider.chat.assert_not_called()

    async def test_image_url_source_is_a_400_and_never_fetched(
        self, services_with_chat_model, _auth_token
    ):
        url_image = {"type": "image", "source": {"type": "url", "url": "http://127.0.0.1:9/x.png"}}
        body = _body(messages=[{"role": "user", "content": [url_image]}])
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 400
        assert "URL" in resp.json()["error"]["message"]
        services_with_chat_model.provider.chat.assert_not_called()

    async def test_unknown_block_type_is_not_counted_as_an_image(
        self, services_with_chat_model, _auth_token
    ):
        unknown = {"type": "thinking", "thinking": "hm"}
        body = _body(
            messages=[{"role": "user", "content": [unknown, {"type": "text", "text": "q"}]}]
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 200
        assert IMAGES_DROPPED_HEADER.lower() not in resp.headers

    async def test_streamed_image_request_carries_the_dropped_header(
        self, services_with_chat_model, _auth_token
    ):
        services_with_chat_model.provider.chat.return_value = FakeProviderStream(["he", "llo"])
        body = _body(
            stream=True,
            messages=[{"role": "user", "content": [_IMAGE, _IMAGE, {"type": "text", "text": "q"}]}],
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 200
        assert resp.headers[IMAGES_DROPPED_HEADER] == "2"
        assert resp.headers[IMAGES_DROPPED_REASON_HEADER] == IMAGES_DROPPED_REASON

    async def test_text_only_request_has_no_dropped_header(
        self, services_with_chat_model, _auth_token
    ):
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(), headers=_h())
        assert resp.status_code == 200
        assert IMAGES_DROPPED_HEADER.lower() not in resp.headers
        assert IMAGES_DROPPED_REASON_HEADER.lower() not in resp.headers

    async def test_image_only_request_is_400_naming_the_cause(
        self, services_with_chat_model, _auth_token
    ):
        body = _body(messages=[{"role": "user", "content": [_IMAGE]}])
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 400
        message = resp.json()["error"]["message"]
        assert message == IMAGES_ONLY_MESSAGE
        assert "projector" in message
        assert "cannot pass images" not in message

    async def test_dropped_image_is_logged_once_by_the_route(
        self, services_with_chat_model, _auth_token
    ):
        body = _body(
            messages=[{"role": "user", "content": [_IMAGE, {"type": "text", "text": "q"}]}]
        )
        with patch("lilbee.server.chat_dispatch.dispatch.log") as log:
            async with AsyncTestClient(_build_app()) as client:
                resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 200
        log.warning.assert_called_once()
        assert log.warning.call_args.args[1:] == (1, INSTALLED_REF, IMAGES_DROPPED_REASON)

    @pytest.mark.parametrize("stream", [False, True])
    async def test_image_to_a_vision_model_reaches_it_with_no_dropped_header(
        self, services_with_chat_model, _auth_token, stream
    ):
        provider = services_with_chat_model.provider
        provider.get_capabilities.return_value = ["completion", "vision"]
        provider.chat.return_value = (
            FakeProviderStream(["he", "llo"]) if stream else provider.chat.return_value
        )
        body = _body(
            stream=stream,
            messages=[{"role": "user", "content": [_IMAGE, {"type": "text", "text": "q"}]}],
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 200
        assert IMAGES_DROPPED_HEADER.lower() not in resp.headers
        sent = provider.chat.call_args.kwargs["messages"]
        assert sent == [{"role": "user", "content": [_IMAGE_PART, {"type": "text", "text": "q"}]}]

    async def test_image_only_request_to_a_vision_model_is_answered(
        self, services_with_chat_model, _auth_token
    ):
        services_with_chat_model.provider.get_capabilities.return_value = ["completion", "vision"]
        body = _body(messages=[{"role": "user", "content": [_IMAGE]}])
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 200
        sent = services_with_chat_model.provider.chat.call_args.kwargs["messages"]
        assert sent == [{"role": "user", "content": [_IMAGE_PART]}]

    @staticmethod
    def _tool_result_body(*results, **overrides):
        calls = [{"type": "tool_use", "id": tid, "name": "look", "input": {}} for tid, _ in results]
        blocks = [
            {"type": "tool_result", "tool_use_id": tid, "content": content}
            for tid, content in results
        ]
        return _body(
            messages=[
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": calls},
                {"role": "user", "content": blocks},
            ],
            **overrides,
        )

    @pytest.mark.parametrize("stream", [False, True])
    async def test_tool_result_image_reaches_a_vision_model_after_the_tool_messages(
        self, services_with_chat_model, _auth_token, stream
    ):
        provider = services_with_chat_model.provider
        provider.get_capabilities.return_value = ["completion", "vision"]
        provider.chat.return_value = (
            FakeProviderStream(["he", "llo"]) if stream else provider.chat.return_value
        )
        body = self._tool_result_body(
            ("toolu_1", [{"type": "text", "text": "seen"}, _IMAGE]),
            ("toolu_2", [_IMAGE]),
            stream=stream,
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 200
        assert IMAGES_DROPPED_HEADER.lower() not in resp.headers
        sent = provider.chat.call_args.kwargs["messages"]
        assert [m["role"] for m in sent] == ["user", "assistant", "tool", "tool", "user"]
        assert [m["content"] for m in sent[2:4]] == ["seen", ""]
        parts = sent[4]["content"]
        assert [p["type"] for p in parts] == ["text", "image_url", "text", "image_url"]
        assert "toolu_1" in parts[0]["text"]
        assert "toolu_2" in parts[2]["text"]
        assert parts[1] == parts[3] == _IMAGE_PART

    async def test_tool_result_image_in_an_assistant_turn_is_dropped_and_reported_for_vision(
        self, services_with_chat_model, _auth_token
    ):
        provider = services_with_chat_model.provider
        provider.get_capabilities.return_value = ["completion", "vision"]
        result = {"type": "tool_result", "tool_use_id": "toolu_1", "content": [_IMAGE]}
        text = {"type": "text", "text": "hello"}
        body = _body(
            messages=[
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": [result, text]},
            ]
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 200
        assert resp.headers[IMAGES_DROPPED_HEADER] == "1"
        sent = provider.chat.call_args.kwargs["messages"]
        assert "aGVsbG8=" not in json.dumps(sent)

    async def test_tool_result_image_to_a_text_model_is_dropped_and_reported(
        self, services_with_chat_model, _auth_token
    ):
        body = self._tool_result_body(("toolu_1", [{"type": "text", "text": "seen"}, _IMAGE]))
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 200
        assert resp.headers[IMAGES_DROPPED_HEADER] == "1"
        sent = services_with_chat_model.provider.chat.call_args.kwargs["messages"]
        assert [m["role"] for m in sent] == ["user", "assistant", "tool"]

    async def test_tool_result_image_alone_is_answered_by_a_vision_model(
        self, services_with_chat_model, _auth_token
    ):
        services_with_chat_model.provider.get_capabilities.return_value = ["completion", "vision"]
        body = self._tool_result_body(("toolu_1", [_IMAGE]))
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 200

    async def test_tool_result_image_alone_is_a_400_for_a_text_model(
        self, services_with_chat_model, _auth_token
    ):
        result = {"type": "tool_result", "tool_use_id": "toolu_1", "content": [_IMAGE]}
        body = _body(messages=[{"role": "user", "content": [result]}])
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 400

    @pytest.mark.parametrize("vision", [False, True])
    async def test_unreadable_tool_result_image_is_a_400_for_any_model(
        self, services_with_chat_model, _auth_token, vision
    ):
        provider = services_with_chat_model.provider
        provider.get_capabilities.return_value = ["completion", "vision"] if vision else []
        url_image = {"type": "image", "source": {"type": "url", "url": "http://127.0.0.1:9/x.png"}}
        body = self._tool_result_body(("toolu_1", [{"type": "text", "text": "s"}, url_image]))
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 400
        provider.chat.assert_not_called()

    async def test_the_capability_check_asks_about_the_resolved_model(
        self, services_with_chat_model, _auth_token
    ):
        body = _body(
            messages=[{"role": "user", "content": [_IMAGE, {"type": "text", "text": "q"}]}]
        )
        async with AsyncTestClient(_build_app()) as client:
            await client.post("/v1/messages", json=body, headers=_h())
        services_with_chat_model.provider.get_capabilities.assert_called_once_with(INSTALLED_REF)

    async def test_a_classified_capability_failure_keeps_its_code_and_headers(
        self, services_with_chat_model, _auth_token
    ):
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        services_with_chat_model.provider.get_capabilities.side_effect = ProviderError(
            "starting", kind=ProviderErrorKind.STARTING
        )
        body = _body(
            messages=[{"role": "user", "content": [_IMAGE, {"type": "text", "text": "q"}]}]
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 503
        assert resp.headers["retry-after"] == str(UNAVAILABLE_RETRY_AFTER_SECONDS)
        assert resp.json()["error"]["type"] == "api_error"

    async def test_unknown_model_is_404_not_found_error(
        self, services_with_chat_model, _auth_token
    ):
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(model="nope/missing"), headers=_h())
        assert resp.status_code == 404
        assert resp.json()["error"]["type"] == "not_found_error"

    async def test_thinking_param_is_ignored_not_rejected(
        self, services_with_chat_model, _auth_token
    ):
        body = _body(thinking={"type": "adaptive"}, output_config={"effort": "high"})
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 200


class TestNonStreaming:
    async def test_happy_path_returns_message(self, services_with_chat_model, _auth_token):
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(), headers=_h())
        assert resp.status_code == 200
        body = resp.json()
        assert body["type"] == "message"
        assert body["role"] == "assistant"
        assert body["id"].startswith("msg_")
        assert body["model"] == INSTALLED_REF
        assert body["content"] == [{"type": "text", "text": "hello"}]
        assert body["stop_reason"] == "end_turn"
        assert body["stop_sequence"] is None
        assert set(body["usage"]) == {
            "input_tokens",
            "output_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
        }

    async def test_usage_body_splits_the_prompt_into_disjoint_counts(
        self, services_with_chat_model, _auth_token
    ):
        """The three prompt-side counts sum to the prompt, as Anthropic defines them."""
        from lilbee.providers.base import TokenUsage

        services_with_chat_model.provider.chat.return_value = ChatResult(
            text="hello",
            tool_calls=(),
            finish_reason=FinishReason.STOP,
            usage=TokenUsage(prompt_tokens=423, completion_tokens=8, cached_prompt_tokens=404),
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(), headers=_h())
        usage = resp.json()["usage"]
        assert usage == {
            "input_tokens": 19,
            "output_tokens": 8,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 404,
        }

    async def test_tool_call_response(self, services_with_chat_model, _auth_token):
        services_with_chat_model.provider.supports_tools.return_value = True
        services_with_chat_model.provider.chat.return_value = ChatResult(
            text="",
            tool_calls=(ToolCall(id="c1", name="search", arguments='{"q": "foo"}'),),
            finish_reason=FinishReason.TOOL_CALLS,
        )
        body = _body(
            tools=[{"name": "search", "description": "s", "input_schema": {"type": "object"}}]
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=body, headers=_h())
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["stop_reason"] == "tool_use"
        tool_blocks = [b for b in payload["content"] if b["type"] == "tool_use"]
        assert tool_blocks == [
            {"type": "tool_use", "id": "c1", "name": "search", "input": {"q": "foo"}}
        ]


class TestStreaming:
    async def test_stream_event_sequence(self, services_with_chat_model, _auth_token):
        services_with_chat_model.provider.chat.return_value = FakeProviderStream(["he", "llo"])
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages",
                json=_body(stream=True, thinking={"type": "enabled"}),
                headers=_h(),
            )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = _sse_events(resp.content)
        types = [t for t, _ in events]
        assert types[0] == "message_start"
        assert types[-1] == "message_stop"
        assert "content_block_start" in types
        assert "content_block_delta" in types
        assert "content_block_stop" in types
        assert "message_delta" in types
        text = "".join(
            p["delta"]["text"]
            for t, p in events
            if t == "content_block_delta" and p["delta"]["type"] == "text_delta"
        )
        assert text == "hello"
        start = next(p for t, p in events if t == "message_start")
        assert start["message"]["role"] == "assistant"
        assert start["message"]["model"] == INSTALLED_REF

    async def test_stream_usage_frames_carry_the_cache_counts(
        self, services_with_chat_model, _auth_token
    ):
        """The SSE payloads report the same disjoint counts as the body."""
        from lilbee.providers.base import TokenUsage

        services_with_chat_model.provider.chat.return_value = FakeProviderStream(
            [
                "he",
                "llo",
                TokenUsage(prompt_tokens=423, completion_tokens=8, cached_prompt_tokens=404),
            ]
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(stream=True), headers=_h())
        events = _sse_events(resp.content)
        start = next(p for t, p in events if t == "message_start")
        delta = next(p for t, p in events if t == "message_delta")
        # The engine reports usage only when the stream ends, so the opener
        # carries the same keys with zero counts.
        assert start["message"]["usage"] == {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }
        assert delta["usage"] == {
            "input_tokens": 19,
            "output_tokens": 8,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 404,
        }

    async def test_mid_stream_error_emits_error_event(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        def _raising_stream(*_args, **_kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(
            "lilbee.server.anthropic_api.routes.dispatch_chat_stream", _raising_stream
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages",
                json=_body(stream=True, thinking={"type": "enabled"}),
                headers=_h(),
            )
        assert resp.status_code == 200
        events = _sse_events(resp.content)
        error_events = [p for t, p in events if t == "error"]
        assert len(error_events) == 1
        assert error_events[0]["error"]["type"] == "api_error"


class TestErrorPaths:
    async def test_busy_backend_is_429_with_retry_after(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        from lilbee.server.chat_dispatch.concurrency import ChatBusyError

        async def _busy(_limit):
            raise ChatBusyError

        monkeypatch.setattr("lilbee.server.anthropic_api.routes.acquire_chat_slot_or_busy", _busy)
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(), headers=_h())
        assert resp.status_code == 429
        assert resp.headers["retry-after"] == "1"
        assert resp.json()["error"]["type"] == "rate_limit_error"

    async def test_a_refused_preflight_is_returned_before_a_chat_slot_is_taken(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        # The stub hands the refusal back as a value. The real preflight raises
        # inside a worker thread, and on Python 3.11 the coverage tracer loses
        # the route frame after that caught exception.
        from litestar import Response

        refusal = Response(content={"refused": "by preflight"}, status_code=409)

        async def _refuse(_req):
            return refusal

        async def _no_slot(_limit):
            raise AssertionError("a refused request took a chat slot")

        monkeypatch.setattr("lilbee.server.anthropic_api.routes._preflight_resolved_model", _refuse)
        monkeypatch.setattr(
            "lilbee.server.anthropic_api.routes.acquire_chat_slot_or_busy", _no_slot
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(), headers=_h())
        assert resp.status_code == 409
        assert resp.json() == {"refused": "by preflight"}

    async def test_unclassified_preflight_error_is_500_api_error(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        def _boom(_req):
            raise RuntimeError("boom")

        monkeypatch.setattr("lilbee.server.anthropic_api.routes.preflight_chat_request", _boom)
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(), headers=_h())
        assert resp.status_code == 500
        assert resp.json()["error"]["type"] == "api_error"

    async def test_classified_dispatch_error_maps_status_and_type(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        def _overflow(_req, canonical_model):
            raise ProviderError("context overflow", kind=ProviderErrorKind.CONTEXT_OVERFLOW)

        monkeypatch.setattr("lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat", _overflow)
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(), headers=_h())
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"

    async def test_planner_refusal_surfaces_as_400_with_its_message(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        """The fleet's own unusable-window refusal reaches the client verbatim in
        a 4xx body; the generic 500 hides a deterministic, actionable failure."""
        from lilbee.providers.base import ProviderError
        from lilbee.providers.fleet.provider import FleetProvider
        from lilbee.providers.roles import WorkerRole

        fleet = FleetProvider()
        reason = "backs only a 512-token context; use a smaller model or set num_ctx"
        monkeypatch.setattr(fleet, "_ensure_fleet", lambda *_a, **_k: True)
        fleet._refused_roles = {WorkerRole.CHAT: reason}
        with pytest.raises(ProviderError) as excinfo:
            fleet._require_clients(WorkerRole.CHAT)
        services_with_chat_model.provider.chat.side_effect = excinfo.value
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(), headers=_h())
        assert resp.status_code == 400
        assert "512-token context" in resp.json()["error"]["message"]

    async def test_unclassified_dispatch_error_is_500(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        def _boom(_req, canonical_model):
            raise RuntimeError("boom")

        monkeypatch.setattr("lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat", _boom)
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(), headers=_h())
        assert resp.status_code == 500
        assert resp.json()["error"]["type"] == "api_error"

    async def test_classified_mid_stream_error_maps_error_type(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        def _rate_limited(*_args, **_kwargs):
            raise ProviderError("slow down", kind=ProviderErrorKind.RATE_LIMIT)

        monkeypatch.setattr(
            "lilbee.server.anthropic_api.routes.dispatch_chat_stream", _rate_limited
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages",
                json=_body(stream=True, thinking={"type": "enabled"}),
                headers=_h(),
            )
        assert resp.status_code == 200
        events = _sse_events(resp.content)
        error_events = [p for t, p in events if t == "error"]
        assert len(error_events) == 1
        assert error_events[0]["error"]["type"] == "rate_limit_error"

    async def test_uninitialized_auth_fails_closed_as_401(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        from litestar.exceptions import NotAuthorizedException

        def _raise(_header):
            raise NotAuthorizedException

        monkeypatch.setattr(type(_auth_mod.session_manager), "validate", staticmethod(_raise))
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(), headers=_h())
        assert resp.status_code == 401
        assert resp.json()["error"]["type"] == "authentication_error"


class TestThinkingControlOnRoute:
    """The reasoning mode: the ``thinking`` parameter first, then the setting."""

    def _thinking_provider(self, services) -> None:
        services.provider.chat.return_value = ChatResult(
            text="Answer.",
            tool_calls=(),
            finish_reason=FinishReason.STOP,
            reasoning=("weighing",),
        )

    def _set_mode(self, monkeypatch, mode) -> None:
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "messages_reasoning", mode)

    async def test_a_request_that_asks_for_thinking_gets_its_own_block(
        self, services_with_chat_model, _auth_token
    ):
        self._thinking_provider(services_with_chat_model)
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages", json=_body(thinking={"type": "enabled"}), headers=_h()
            )
        assert resp.json()["content"] == [
            {"type": "thinking", "thinking": "weighing"},
            {"type": "text", "text": "Answer."},
        ]

    async def test_a_body_with_no_thinking_parameter_gets_none(
        self, services_with_chat_model, _auth_token
    ):
        """Anthropic's contract: thinking is opt-in, whatever the setting presents."""
        self._thinking_provider(services_with_chat_model)
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(), headers=_h())
        assert resp.json()["content"] == [{"type": "text", "text": "Answer."}]
        opts = services_with_chat_model.provider.chat.call_args.kwargs["options"]
        assert opts["think"] is False

    async def test_thinking_disabled_drops_the_block(self, services_with_chat_model, _auth_token):
        self._thinking_provider(services_with_chat_model)
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages", json=_body(thinking={"type": "disabled"}), headers=_h()
            )
        assert resp.json()["content"] == [{"type": "text", "text": "Answer."}]

    async def test_thinking_disabled_sends_think_false_to_the_provider(
        self, services_with_chat_model, _auth_token
    ):
        async with AsyncTestClient(_build_app()) as client:
            await client.post(
                "/v1/messages", json=_body(thinking={"type": "disabled"}), headers=_h()
            )
        opts = services_with_chat_model.provider.chat.call_args.kwargs["options"]
        assert opts["think"] is False

    async def test_thinking_enabled_with_budget_is_accepted(
        self, services_with_chat_model, _auth_token
    ):
        self._thinking_provider(services_with_chat_model)
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages",
                json=_body(thinking={"type": "enabled", "budget_tokens": 2048}),
                headers=_h(),
            )
        assert resp.status_code == 200
        assert resp.json()["content"][0] == {"type": "thinking", "thinking": "weighing"}

    async def test_setting_off_applies_without_the_request_parameter(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        from lilbee.core.config.enums import ReasoningMode

        self._set_mode(monkeypatch, ReasoningMode.OFF)
        self._thinking_provider(services_with_chat_model)
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(), headers=_h())
        assert resp.json()["content"] == [{"type": "text", "text": "Answer."}]

    async def test_an_off_setting_refuses_thinking_a_request_asked_for(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        """A request may tighten reasoning, never loosen it past the setting."""
        from lilbee.core.config.enums import ReasoningMode

        self._set_mode(monkeypatch, ReasoningMode.OFF)
        self._thinking_provider(services_with_chat_model)
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages", json=_body(thinking={"type": "enabled"}), headers=_h()
            )
        assert resp.json()["content"] == [{"type": "text", "text": "Answer."}]
        opts = services_with_chat_model.provider.chat.call_args.kwargs["options"]
        assert opts["think"] is False

    async def test_request_disabled_overrides_the_separate_setting(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        from lilbee.core.config.enums import ReasoningMode

        self._set_mode(monkeypatch, ReasoningMode.SEPARATE)
        self._thinking_provider(services_with_chat_model)
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages", json=_body(thinking={"type": "disabled"}), headers=_h()
            )
        assert resp.json()["content"] == [{"type": "text", "text": "Answer."}]

    async def test_disabled_streaming_emits_no_thinking_delta(
        self, services_with_chat_model, _auth_token
    ):
        services_with_chat_model.provider.chat.return_value = FakeProviderStream(
            [ReasoningDelta("why"), "hi"]
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages",
                json=_body(stream=True, thinking={"type": "disabled"}),
                headers=_h(),
            )
        events = _sse_events(resp.content)
        deltas = [p["delta"] for t, p in events if t == "content_block_delta"]
        assert deltas == [{"type": "text_delta", "text": "hi"}]
        starts = [p["content_block"]["type"] for t, p in events if t == "content_block_start"]
        assert starts == ["text"]

    async def test_unknown_thinking_shape_does_not_fail_the_request(
        self, services_with_chat_model, _auth_token
    ):
        """Claude Code must keep working when it sends a shape this surface
        does not know."""
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages", json=_body(thinking={"type": "adaptive"}), headers=_h()
            )
        assert resp.status_code == 200


class TestReasoningCapOnRoute:
    """The reasoning cap bounds thinking on /v1/messages, both paths."""

    def _cap(self, monkeypatch, chars: int) -> None:
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "max_reasoning_chars", chars)

    async def test_streaming_cap_stops_thinking_and_forces_an_answer(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        self._cap(monkeypatch, 10)
        services_with_chat_model.provider.chat.side_effect = [
            FakeProviderStream(
                [ReasoningDelta("x" * 40), ReasoningDelta("still thinking"), "ignored"]
            ),
            FakeProviderStream(["forced answer"]),
        ]
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages",
                json=_body(stream=True, thinking={"type": "enabled"}),
                headers=_h(),
            )
        events = _sse_events(resp.content)
        thinking = "".join(
            p["delta"]["thinking"]
            for t, p in events
            if t == "content_block_delta" and p["delta"]["type"] == "thinking_delta"
        )
        text = "".join(
            p["delta"]["text"]
            for t, p in events
            if t == "content_block_delta" and p["delta"]["type"] == "text_delta"
        )
        # The cap notice rides the thinking channel, and the answer is the
        # continuation's -- the capped stream's own answer never arrives.
        assert "reasoning capped at 10 chars" in thinking
        assert text == "forced answer"
        assert "ignored" not in text

    async def test_non_streaming_reasoning_only_turn_is_re_issued(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        self._cap(monkeypatch, 10)
        services_with_chat_model.provider.chat.side_effect = [
            ChatResult(
                text="",
                tool_calls=(),
                finish_reason=FinishReason.STOP,
                reasoning=("x" * 50,),
            ),
            ChatResult(text="forced answer", tool_calls=(), finish_reason=FinishReason.STOP),
        ]
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages", json=_body(thinking={"type": "enabled"}), headers=_h()
            )
        blocks = resp.json()["content"]
        assert {b["type"] for b in blocks} == {"thinking", "text"}
        assert next(b["text"] for b in blocks if b["type"] == "text") == "forced answer"
        assert services_with_chat_model.provider.chat.call_count == 2

    async def test_zero_budget_is_rejected_and_cannot_erase_the_cap(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        """0 chars reads as unlimited downstream, so the wire refuses it."""
        self._cap(monkeypatch, 10)
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages",
                json=_body(thinking={"type": "enabled", "budget_tokens": 0}),
                headers=_h(),
            )
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"
        services_with_chat_model.provider.chat.assert_not_called()

    async def test_budget_below_the_anthropic_floor_is_rejected(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        self._cap(monkeypatch, 64_000)
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages",
                json=_body(thinking={"type": "enabled", "budget_tokens": 1023}),
                headers=_h(),
            )
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"

    async def test_budget_at_the_floor_tightens_the_cap(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        """1024 tokens is 4096 chars, well under the configured 64000."""
        self._cap(monkeypatch, 64_000)
        services_with_chat_model.provider.chat.side_effect = [
            FakeProviderStream([ReasoningDelta("x" * 5000), "ignored"]),
            FakeProviderStream(["forced answer"]),
        ]
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages",
                json=_body(stream=True, thinking={"type": "enabled", "budget_tokens": 1024}),
                headers=_h(),
            )
        events = _sse_events(resp.content)
        text = "".join(
            p["delta"]["text"]
            for t, p in events
            if t == "content_block_delta" and p["delta"]["type"] == "text_delta"
        )
        assert text == "forced answer"
        assert services_with_chat_model.provider.chat.call_count == 2

    async def test_budget_at_the_floor_cuts_japanese_reasoning_by_tokens(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        """1500 Japanese characters cost 4500 tokens, over 1024, though under 4096 characters."""
        self._cap(monkeypatch, 64_000)
        services_with_chat_model.provider.chat.side_effect = [
            FakeProviderStream([ReasoningDelta("東京の人口は" * 250), "ignored"]),
            FakeProviderStream(["forced answer"]),
        ]
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages",
                json=_body(stream=True, thinking={"type": "enabled", "budget_tokens": 1024}),
                headers=_h(),
            )
        events = _sse_events(resp.content)
        text = "".join(
            p["delta"]["text"]
            for t, p in events
            if t == "content_block_delta" and p["delta"]["type"] == "text_delta"
        )
        assert text == "forced answer"
        assert services_with_chat_model.provider.chat.call_count == 2

    async def test_absent_budget_leaves_the_configured_cap(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        """With no budget the configured cap still fires, rather than going unlimited.

        Asserting the cap does *not* fire would pass just as well if the absent
        budget had resolved to 0, which the cap reads as unlimited.
        """
        self._cap(monkeypatch, 2_000)
        services_with_chat_model.provider.chat.side_effect = [
            FakeProviderStream([ReasoningDelta("x" * 5000)]),
            FakeProviderStream(["forced answer"]),
        ]
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages",
                json=_body(stream=True, thinking={"type": "enabled"}),
                headers=_h(),
            )
        events = _sse_events(resp.content)
        thinking = "".join(
            p["delta"]["thinking"]
            for t, p in events
            if t == "content_block_delta" and p["delta"]["type"] == "thinking_delta"
        )
        text = "".join(
            p["delta"]["text"]
            for t, p in events
            if t == "content_block_delta" and p["delta"]["type"] == "text_delta"
        )
        assert "reasoning capped at 2000 chars" in thinking
        assert text == "forced answer"
        assert services_with_chat_model.provider.chat.call_count == 2

    async def test_budget_tokens_cannot_loosen_the_configured_cap(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        """A huge budget must not buy more thinking than the operator allows."""
        self._cap(monkeypatch, 10)
        services_with_chat_model.provider.chat.side_effect = [
            FakeProviderStream([ReasoningDelta("x" * 40), "ignored"]),
            FakeProviderStream(["forced answer"]),
        ]
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages",
                json=_body(stream=True, thinking={"type": "enabled", "budget_tokens": 1_000_000}),
                headers=_h(),
            )
        events = _sse_events(resp.content)
        text = "".join(
            p["delta"]["text"]
            for t, p in events
            if t == "content_block_delta" and p["delta"]["type"] == "text_delta"
        )
        assert text == "forced answer"
        assert services_with_chat_model.provider.chat.call_count == 2

    async def test_uncapped_setting_leaves_long_reasoning_alone(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        self._cap(monkeypatch, 0)
        services_with_chat_model.provider.chat.side_effect = [
            FakeProviderStream([ReasoningDelta("x" * 400), "answer"]),
        ]
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                "/v1/messages",
                json=_body(stream=True, thinking={"type": "enabled"}),
                headers=_h(),
            )
        events = _sse_events(resp.content)
        text = "".join(
            p["delta"]["text"]
            for t, p in events
            if t == "content_block_delta" and p["delta"]["type"] == "text_delta"
        )
        assert text == "answer"
        assert services_with_chat_model.provider.chat.call_count == 1


COUNT_PATH = "/v1/messages/count_tokens"
_TOOLS = [
    {
        "name": "search",
        "description": "Search the corpus",
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
    }
]


def _count_body(**overrides) -> dict[str, Any]:
    """A count_tokens body: the Anthropic contract carries no ``max_tokens``."""
    body: dict[str, Any] = {
        "model": INSTALLED_REF,
        "messages": [{"role": "user", "content": "how many tokens is this"}],
    }
    body.update(overrides)
    return body


def _word_tokenizer(provider: MagicMock) -> None:
    """Stand in for the engine: count the words of the prompt parts it is handed."""

    def _count(messages, *, options=None, model=None, tools=None, tool_choice=None) -> int:
        return len(json.dumps([messages, tools]).split())

    provider.count_chat_prompt_tokens.side_effect = _count


async def _count(body: dict[str, Any]) -> int:
    async with AsyncTestClient(_build_app()) as client:
        resp = await client.post(COUNT_PATH, json=body, headers=_h())
    assert resp.status_code == 200, resp.text
    return int(resp.json()["input_tokens"])


class TestCountTokens:
    async def test_returns_the_count_the_engine_reported(
        self, services_with_chat_model, _auth_token
    ):
        """The body carries the engine's own number, not a count derived locally."""
        provider = services_with_chat_model.provider
        provider.count_chat_prompt_tokens.return_value = 4242
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(COUNT_PATH, json=_count_body(), headers=_h())
        assert resp.status_code == 200
        assert resp.json() == {"input_tokens": 4242}
        counted = provider.count_chat_prompt_tokens.call_args.kwargs
        assert "how many tokens is this" in json.dumps(counted["messages"])
        assert counted["model"] == INSTALLED_REF

    async def test_a_tool_request_is_counted_on_a_model_without_tool_support(
        self, services_with_chat_model, _auth_token
    ):
        """Claude Code sends tools every turn; counting them runs none of them."""
        _word_tokenizer(services_with_chat_model.provider)
        assert services_with_chat_model.provider.supports_tools.return_value is False

        without = await _count(_count_body())
        with_tools = await _count(_count_body(tools=_TOOLS))

        assert with_tools > without
        schemas = services_with_chat_model.provider.count_chat_prompt_tokens.call_args.kwargs
        assert schemas["tools"][0]["function"]["name"] == "search"

    async def test_system_prompt_is_counted(self, services_with_chat_model, _auth_token):
        _word_tokenizer(services_with_chat_model.provider)
        without = await _count(_count_body())
        with_system = await _count(_count_body(system="You are a careful assistant."))
        assert with_system > without

    async def test_a_bad_credential_is_rejected_exactly_as_on_messages(
        self, services_with_chat_model, _auth_token
    ):
        """Auth is the sibling's own answer, so the two routes cannot drift apart."""
        bad = {"Authorization": "Bearer not-the-session-token"}
        async with AsyncTestClient(_build_app()) as client:
            sibling = await client.post("/v1/messages", json=_body(), headers=bad)
            counted = await client.post(COUNT_PATH, json=_count_body(), headers=bad)
        assert counted.status_code == sibling.status_code
        assert counted.json() == sibling.json()

    async def test_unreachable_engine_returns_the_backend_envelope(
        self, services_with_chat_model, _auth_token
    ):
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        services_with_chat_model.provider.count_chat_prompt_tokens.side_effect = ProviderError(
            "connection refused to 127.0.0.1:41233", kind=ProviderErrorKind.CONNECTION
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(COUNT_PATH, json=_count_body(), headers=_h())
        assert resp.status_code == 503
        assert resp.json()["error"]["type"] == "api_error"
        assert "127.0.0.1" not in resp.json()["error"]["message"]

    async def test_a_remote_model_is_estimated_rather_than_rejected(
        self, services_with_chat_model, _auth_token
    ):
        """A remotely served model has no tokenizer, and an error would break /context."""
        services_with_chat_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        assert await _count(_count_body()) > 0

    async def test_a_measured_count_is_marked_exact(self, services_with_chat_model, _auth_token):
        """A client budgeting context has to tell a measured number from a guess."""
        services_with_chat_model.provider.count_chat_prompt_tokens.return_value = 4242
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(COUNT_PATH, json=_count_body(), headers=_h())
        assert resp.status_code == 200
        assert resp.headers[COUNT_ACCURACY_HEADER] == TokenCountAccuracy.EXACT

    async def test_an_estimated_count_is_marked_estimated(
        self, services_with_chat_model, _auth_token
    ):
        """The fallback number is a guess, and the answer says so rather than passing as exact."""
        services_with_chat_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(COUNT_PATH, json=_count_body(), headers=_h())
        assert resp.status_code == 200
        assert resp.headers[COUNT_ACCURACY_HEADER] == TokenCountAccuracy.ESTIMATED

    async def test_the_marking_leaves_the_response_body_alone(
        self, services_with_chat_model, _auth_token
    ):
        """Anthropic documents ``input_tokens``, so neither arm may add a sibling field."""
        provider = services_with_chat_model.provider
        async with AsyncTestClient(_build_app()) as client:
            provider.count_chat_prompt_tokens.return_value = 4242
            exact = await client.post(COUNT_PATH, json=_count_body(), headers=_h())
            provider.count_chat_prompt_tokens.side_effect = NotImplementedError
            estimated = await client.post(COUNT_PATH, json=_count_body(), headers=_h())

        assert exact.json()["input_tokens"] != estimated.json()["input_tokens"]
        assert exact.json().keys() == {"input_tokens"}
        digits = re.compile(rb"\d+")
        assert digits.sub(b"N", exact.content) == digits.sub(b"N", estimated.content)

    async def test_unclassified_engine_failure_is_500_api_error(
        self, services_with_chat_model, _auth_token
    ):
        services_with_chat_model.provider.count_chat_prompt_tokens.side_effect = RuntimeError(
            "boom"
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(COUNT_PATH, json=_count_body(), headers=_h())
        assert resp.status_code == 500
        assert resp.json()["error"]["type"] == "api_error"

    async def test_unknown_model_is_404_not_found_error(
        self, services_with_chat_model, _auth_token
    ):
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(
                COUNT_PATH, json=_count_body(model="nope/missing"), headers=_h()
            )
        assert resp.status_code == 404
        assert resp.json()["error"]["type"] == "not_found_error"

    async def test_image_only_request_is_400_naming_the_cause(
        self, services_with_chat_model, _auth_token
    ):
        body = _count_body(messages=[{"role": "user", "content": [_IMAGE]}])
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(COUNT_PATH, json=body, headers=_h())
        assert resp.status_code == 400
        assert resp.json()["error"]["message"] == IMAGES_ONLY_MESSAGE

    async def test_image_only_request_to_a_vision_model_is_counted(
        self, services_with_chat_model, _auth_token
    ):
        services_with_chat_model.provider.get_capabilities.return_value = ["completion", "vision"]
        services_with_chat_model.provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        body = _count_body(messages=[{"role": "user", "content": [_IMAGE]}])
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(COUNT_PATH, json=body, headers=_h())
        assert resp.status_code == 200

    async def test_an_image_given_as_a_url_is_a_400_and_is_never_fetched(
        self, services_with_chat_model, _auth_token
    ):
        image = {"type": "image", "source": {"type": "url", "url": "http://127.0.0.1:9/x.png"}}
        body = _count_body(messages=[{"role": "user", "content": [image]}])
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(COUNT_PATH, json=body, headers=_h())
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"
        assert "given as a URL" in resp.json()["error"]["message"]

    async def test_image_beside_text_counts_the_text(self, services_with_chat_model, _auth_token):
        body = _count_body(
            messages=[{"role": "user", "content": [_IMAGE, {"type": "text", "text": "q"}]}]
        )
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(COUNT_PATH, json=body, headers=_h())
        assert resp.status_code == 200

    async def test_missing_messages_is_400_envelope(self, services_with_chat_model, _auth_token):
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(COUNT_PATH, json={"model": INSTALLED_REF}, headers=_h())
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"
        assert "messages" in resp.json()["error"]["message"]

    async def test_thinking_off_reaches_the_count_as_it_reaches_the_chat_call(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        """The template renders an empty thinking block, so the count must ask for it too."""
        from lilbee.core.config import cfg
        from lilbee.core.config.enums import ReasoningMode

        monkeypatch.setattr(cfg, "messages_reasoning", ReasoningMode.OFF)
        services_with_chat_model.provider.count_chat_prompt_tokens.return_value = 7
        await _count(_count_body())

        options = services_with_chat_model.provider.count_chat_prompt_tokens.call_args.kwargs
        assert options["options"] == {"think": False}


def _path_body(model: str) -> dict[str, Any]:
    return _body(model=model)


class TestModelNamedByPath:
    """A chat model configured as the path of a GGUF file serves like a registry ref."""

    @pytest.fixture
    def loose_model(self, monkeypatch, tmp_path):
        from lilbee.core.config import cfg
        from lilbee.modelhub.model_manager import discovery
        from lilbee.modelhub.registry import ModelRegistry
        from tests.conftest import make_mock_services

        gguf = tmp_path / "loose" / "model-Q4.gguf"
        gguf.parent.mkdir()
        gguf.write_bytes(b"GGUF")
        other = tmp_path / "loose" / "other-Q4.gguf"
        other.write_bytes(b"GGUF")
        monkeypatch.setattr(cfg, "chat_model", str(gguf))
        monkeypatch.setattr(discovery, "classify_all_remote_models", lambda **_kw: [])
        monkeypatch.setattr(discovery, "discover_api_models", dict)
        provider = MagicMock()
        provider.max_concurrent_chats.return_value = 1
        provider.supports_tools.return_value = False
        provider.chat.return_value = ChatResult(
            text="hello", tool_calls=(), finish_reason=FinishReason.STOP
        )
        set_services(
            make_mock_services(
                provider=provider,
                registry=ModelRegistry(tmp_path / "models"),
                known_models=discovery.KnownModelCache(),
            )
        )
        yield gguf, other
        set_services(None)

    async def test_the_configured_path_is_served(self, loose_model, _auth_token):
        gguf, _ = loose_model
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_path_body(str(gguf)), headers=_h())
        assert resp.status_code == 200

    async def test_another_file_goes_to_the_provider_by_its_path(self, loose_model, _auth_token):
        _, other = loose_model
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_path_body(str(other)), headers=_h())
        provider = get_services().provider
        assert resp.status_code == 200
        assert provider.chat.call_args.kwargs["model"] == str(other)

    async def test_a_count_for_another_chat_model_is_400_and_never_reaches_the_provider(
        self, loose_model, _auth_token
    ):
        """A count measures the model in use; it never loads the model it names."""
        gguf, other = loose_model
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post(COUNT_PATH, json=_count_body(model=str(other)), headers=_h())
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"
        assert resp.json()["error"]["message"] == configured_model_message(
            WorkerRole.CHAT, str(gguf), str(other)
        )
        get_services().provider.count_chat_prompt_tokens.assert_not_called()

    async def test_a_count_for_the_served_model_is_counted(self, loose_model, _auth_token):
        gguf, _ = loose_model
        get_services().provider.count_chat_prompt_tokens.return_value = 9
        assert await _count(_count_body(model=str(gguf))) == 9

    async def test_a_missing_file_is_404(self, loose_model, _auth_token):
        gguf, _ = loose_model
        missing = str(gguf.with_name("absent.gguf"))
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_path_body(missing), headers=_h())
        assert resp.status_code == 404


_USER_SAMPLING = {
    "repeat_penalty": 1.3,
    "temperature": 0.4,
    "top_p": 0.9,
    "top_k_sampling": 30,
    "seed": 5,
}


class TestMessagesSendsSamplingSettings:
    """The user's sampling settings reach the engine; a request value wins."""

    async def _post(self, services, monkeypatch, **body_fields):
        from lilbee.core.config import cfg

        for name, value in _USER_SAMPLING.items():
            monkeypatch.setattr(cfg, name, value)
        async with AsyncTestClient(_build_app()) as client:
            resp = await client.post("/v1/messages", json=_body(**body_fields), headers=_h())
        assert resp.status_code == 200
        return services.provider.chat.call_args.kwargs["options"]

    async def test_user_settings_reach_the_engine(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        sent = await self._post(services_with_chat_model, monkeypatch)
        assert sent["repeat_penalty"] == 1.3
        assert sent["temperature"] == 0.4
        assert sent["top_p"] == 0.9
        assert sent["top_k"] == 30
        assert sent["seed"] == 5

    async def test_a_request_value_beats_the_user_setting(
        self, services_with_chat_model, _auth_token, monkeypatch
    ):
        sent = await self._post(
            services_with_chat_model, monkeypatch, temperature=0.9, top_k=7, max_tokens=33
        )
        assert sent["temperature"] == 0.9
        assert sent["top_k"] == 7
        assert sent["num_predict"] == 33
        assert sent["repeat_penalty"] == 1.3
        assert sent["top_p"] == 0.9
