"""Concurrent ``/v1/messages`` streams each carry exactly their own text."""

from __future__ import annotations

import asyncio
import random
import threading
import time
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from lilbee.app.services import set_services
from lilbee.core.config import cfg
from lilbee.core.config.enums import ReasoningMode
from lilbee.providers.base import ChatResult, FinishReason
from lilbee.server.anthropic_api import translate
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
_BARRIER_WAIT_S = 30


class _Load:
    """Counts provider streams open at once, so a test can prove its streams overlapped."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = 0
        self.peak = 0

    def opened(self) -> None:
        with self._lock:
            self._active += 1
            self.peak = max(self.peak, self._active)

    def closed(self) -> None:
        with self._lock:
            self._active -= 1


class _DelayedStream:
    """A provider stream that emits distinct, ordered tokens with random delays.

    With a ``rendezvous`` barrier, the first token waits until the partner streams have
    also asked for theirs, so those streams are open together whatever the thread timing.
    """

    def __init__(
        self,
        tokens: list[str],
        rng: random.Random,
        load: _Load,
        rendezvous: threading.Barrier | None = None,
    ) -> None:
        self._tokens = list(tokens)
        self._rng = rng
        self._load = load
        self._rendezvous = rendezvous
        self.closed = False
        load.opened()

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        if self._rendezvous is not None:
            barrier, self._rendezvous = self._rendezvous, None
            barrier.wait(timeout=_BARRIER_WAIT_S)
        if not self._tokens:
            raise StopIteration
        time.sleep(self._rng.random() * 0.004)
        return self._tokens.pop(0)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._load.closed()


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


def _block_defects(events: list[tuple[str, Any]]) -> list[str]:
    """Name each way the content blocks break nesting: opened twice, closed unopened, left open."""
    defects: list[str] = []
    open_blocks: set[int] = set()
    seen: set[int] = set()
    for t, p in events:
        if t == "content_block_start":
            if p["index"] in seen:
                defects.append(f"block {p['index']} opened twice")
            seen.add(p["index"])
            open_blocks.add(p["index"])
        elif t == "content_block_delta" and p["index"] not in open_blocks:
            defects.append(f"delta for closed block {p['index']}")
        elif t == "content_block_stop":
            if p["index"] not in open_blocks:
                defects.append(f"block {p['index']} closed while not open")
            open_blocks.discard(p["index"])
    if not seen:
        defects.append("no content block")
    if open_blocks:
        defects.append("a block was never closed")
    return defects


def _order_defects(events: list[tuple[str, Any]]) -> list[str]:
    """Name each way the events break the Anthropic order: one start, one stop, blocks nested."""
    defects: list[str] = []
    names = [t for t, _ in events]
    if names[:1] != ["message_start"] or names.count("message_start") != 1:
        defects.append("message_start is not the single first event")
    if names[-2:] != ["message_delta", "message_stop"] or names.count("message_stop") != 1:
        defects.append("message_delta and message_stop are not the single last events")
    return defects + _block_defects(events)


def _install_provider(*, capacity: int, thinking: bool, rendezvous: int = 0) -> _Load:
    rng = random.Random(1733)
    load = _Load()
    barrier = threading.Barrier(rendezvous) if rendezvous > 1 else None
    provider = MagicMock()
    provider.supports_tools.return_value = False

    def _chat(*, messages: list[dict[str, Any]], stream: bool = False, **_: Any) -> Any:
        tag = str(messages[-1]["content"])
        if not stream:
            return ChatResult(text="x", tool_calls=(), finish_reason=FinishReason.STOP)
        return _DelayedStream(_tokens_for(tag, thinking=thinking), rng, load, barrier)

    provider.chat.side_effect = _chat
    services = _services_with(provider, [_installed_chat_model()])
    provider.max_concurrent_chats.return_value = capacity
    set_services(services)
    return load


@pytest.fixture
def _model(monkeypatch):
    monkeypatch.setattr(cfg, "chat_model", INSTALLED_REF)
    yield
    set_services(None)


async def _one_stream(client: httpx.AsyncClient, tag: str) -> list[str]:
    """Return the defects of one stream: its order breaks and any text that is not its own."""
    resp = await client.post(
        "/v1/messages",
        json=_body(stream=True, messages=[{"role": "user", "content": tag}]),
        headers=_h(),
    )
    assert resp.status_code == 200, resp.text
    events = _sse_events(resp.content)
    defects = _order_defects(events)
    expected = "".join(f"[{tag}:{i}]" for i in range(_TOKENS_PER_STREAM))
    if _answer_text(events) != expected:
        defects.append(f"stream {tag} carried text that is not its own")
    return defects


async def _run_rounds(
    streams: int, thinking: bool, *, rendezvous: int = 0
) -> tuple[list[str], int]:
    """Open ``streams`` concurrent requests per round; return every defect and the peak overlap."""
    load = _install_provider(capacity=streams, thinking=thinking, rendezvous=rendezvous)
    found: list[str] = []
    # Litestar's async test client runs each request to completion on the event loop, which
    # would serialize the streams; httpx's ASGI transport keeps the requests concurrent.
    transport = httpx.ASGITransport(app=_build_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        for rnd in range(_ROUNDS):
            tags = [f"r{rnd}s{i}" for i in range(streams)]
            for defects in await asyncio.gather(*(_one_stream(client, t) for t in tags)):
                found.extend(defects)
    return found, load.peak


class TestConcurrentMessagesStreams:
    @pytest.mark.usefixtures("_model", "_auth_token", "_clear_chat_lock")
    @pytest.mark.parametrize("streams", _STREAM_COUNTS)
    @pytest.mark.parametrize("thinking", [False, True])
    async def test_each_stream_carries_exactly_its_own_text(self, thinking, streams):
        found, peak = await _run_rounds(streams, thinking)
        assert found == []
        assert peak >= 2, f"the streams never overlapped (peak {peak})"

    @pytest.mark.usefixtures("_model", "_auth_token", "_clear_chat_lock")
    @pytest.mark.parametrize("thinking", [False, True])
    async def test_one_mapper_shared_between_requests_is_caught(self, monkeypatch, thinking):
        """Power check: one mapper shared by streams that overlap breaks their block order."""
        real = translate._AnthropicStreamMapper
        shared: dict[str, Any] = {}

        def _shared_mapper(*, mode: ReasoningMode = ReasoningMode.SEPARATE) -> Any:
            return shared.setdefault("mapper", real(mode=mode))

        monkeypatch.setattr(translate, "_AnthropicStreamMapper", _shared_mapper)
        found, _ = await _run_rounds(8, thinking, rendezvous=2)
        assert "mapper" in shared, "the shared mapper was never used"
        block_defects = [d for d in found if d.startswith(("delta for", "block "))]
        assert block_defects, found[:5]
