"""Concurrent ``/v1/messages`` streams each carry exactly their own text."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Iterator
from typing import Any

import pytest
from litestar.testing import AsyncTestClient

from lilbee.app.services import set_services
from lilbee.core.config import cfg
from lilbee.providers.base import ChatResult, FinishReason
from tests.server.anthropic_api.test_routes import (
    INSTALLED_REF,
    _auth_token,  # noqa: F401  (fixture)
    _body,
    _build_app,
    _clear_chat_lock,  # noqa: F401  (fixture)
    _h,
    _installed_chat_model,
    _services_with,
    _sse_events,
)

_STREAM_COUNTS = (2, 8, 32)
_ROUNDS = 6
_TOKENS_PER_STREAM = 40


class _DelayedStream:
    """A provider stream that emits distinct, ordered tokens with random delays."""

    def __init__(self, tag: str, tokens: list[str], rng: random.Random) -> None:
        self._tag = tag
        self._tokens = list(tokens)
        self._rng = rng
        self.closed = False

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        if not self._tokens:
            raise StopIteration
        time.sleep(self._rng.random() * 0.004)
        return self._tokens.pop(0)

    def close(self) -> None:
        self.closed = True


def _tokens_for(tag: str, *, thinking: bool) -> list[str]:
    body = [f"[{tag}:{i}]" for i in range(_TOKENS_PER_STREAM)]
    if thinking:
        return ["<think>", f"(thought {tag})", "</think>", *body]
    return body


def _answer_text(events: list[tuple[str, Any]]) -> str:
    return "".join(
        p["delta"]["text"]
        for t, p in events
        if t == "content_block_delta" and p["delta"]["type"] == "text_delta"
    )


def _assert_valid_order(events: list[tuple[str, Any]]) -> None:
    """One message_start first, one message_stop last, each block opened once and closed once."""
    names = [t for t, _ in events]
    assert names[0] == "message_start"
    assert names[-2:] == ["message_delta", "message_stop"]
    assert names.count("message_start") == 1
    assert names.count("message_stop") == 1
    open_blocks: set[int] = set()
    seen: set[int] = set()
    for t, p in events:
        if t == "content_block_start":
            assert p["index"] not in seen
            seen.add(p["index"])
            open_blocks.add(p["index"])
        elif t == "content_block_delta":
            assert p["index"] in open_blocks
        elif t == "content_block_stop":
            open_blocks.remove(p["index"])
    assert seen
    assert not open_blocks


def _install_provider(*, capacity: int, thinking: bool) -> None:
    from unittest.mock import MagicMock

    rng = random.Random(1733)
    provider = MagicMock()
    provider.supports_tools.return_value = False

    def _chat(*, messages: list[dict[str, Any]], stream: bool = False, **_: Any) -> Any:
        tag = str(messages[-1]["content"])
        if not stream:
            return ChatResult(text="x", tool_calls=(), finish_reason=FinishReason.STOP)
        return _DelayedStream(tag, _tokens_for(tag, thinking=thinking), rng)

    provider.chat.side_effect = _chat
    services = _services_with(provider, [_installed_chat_model()])
    provider.max_concurrent_chats.return_value = capacity
    set_services(services)


@pytest.fixture
def _model(monkeypatch):
    monkeypatch.setattr(cfg, "chat_model", INSTALLED_REF)
    yield
    set_services(None)


async def _one_stream(client: AsyncTestClient, tag: str) -> str:
    resp = await client.post(
        "/v1/messages",
        json=_body(stream=True, messages=[{"role": "user", "content": tag}]),
        headers=_h(),
    )
    assert resp.status_code == 200, resp.text
    events = _sse_events(resp.content)
    _assert_valid_order(events)
    return _answer_text(events)


class TestConcurrentMessagesStreams:
    @pytest.mark.usefixtures("_model", "_auth_token", "_clear_chat_lock")
    @pytest.mark.parametrize("streams", _STREAM_COUNTS)
    @pytest.mark.parametrize("thinking", [False, True])
    async def test_each_stream_carries_exactly_its_own_text(self, thinking, streams):
        _install_provider(capacity=streams, thinking=thinking)
        async with AsyncTestClient(_build_app()) as client:
            for rnd in range(_ROUNDS):
                tags = [f"r{rnd}s{i}" for i in range(streams)]
                got = await asyncio.gather(*(_one_stream(client, t) for t in tags))
                for tag, text in zip(tags, got, strict=True):
                    expected = "".join(f"[{tag}:{i}]" for i in range(_TOKENS_PER_STREAM))
                    assert text == expected
        assert len(tags) == streams
