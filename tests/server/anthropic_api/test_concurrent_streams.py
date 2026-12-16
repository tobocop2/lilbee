"""Concurrent ``/v1/messages`` streams each carry exactly their own blocks and message id."""

from __future__ import annotations

import asyncio
import random
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from lilbee.app.services import set_services
from lilbee.core.config import cfg
from lilbee.core.config.enums import ReasoningMode
from lilbee.providers.base import ChatResult, FinishReason, ReasoningDelta, ToolCallDelta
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
_BARRIER_WAIT_S = 10
_THINKING_REQUEST = {"type": "enabled", "budget_tokens": 4000}
_TOOLS_REQUEST = [{"name": "lookup", "description": "d", "input_schema": {"type": "object"}}]
# One thought is 14 or 15 characters: under the cap alone, over it when two are summed.
_SMALL_REASONING_CAP = 20


class _Kind(StrEnum):
    """What a provider stream carries and what the request asks for."""

    TEXT = "text"
    THINKING = "thinking"
    TOOL_USE = "tool_use"


@dataclass
class _Run:
    """What a set of concurrent rounds produced."""

    defects: list[str] = field(default_factory=list)
    message_ids: list[str] = field(default_factory=list)
    peak: int = 0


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
    """A provider stream that emits distinct, ordered frames with random delays.

    With a ``rendezvous`` barrier, the first frame waits until the partner streams have
    also asked for theirs, so those streams are open together whatever the thread timing.
    """

    def __init__(
        self,
        frames: list[Any],
        rng: random.Random,
        load: _Load,
        rendezvous: threading.Barrier | None = None,
    ) -> None:
        self._frames = list(frames)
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
        if not self._frames:
            raise StopIteration
        time.sleep(self._rng.random() * 0.004)
        return self._frames.pop(0)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._load.closed()


def _thought_for(tag: str) -> str:
    return f"(thought {tag})"


def _call_id_for(tag: str) -> str:
    return f"call_{tag}"


def _tool_arguments_for(tag: str) -> str:
    return f'{{"q":"{tag}"}}'


def _frames_for(tag: str, kind: _Kind) -> list[Any]:
    body: list[Any] = [f"[{tag}:{i}]" for i in range(_TOKENS_PER_STREAM)]
    if kind is _Kind.THINKING:
        return [ReasoningDelta(_thought_for(tag)), *body]
    if kind is _Kind.TOOL_USE:
        arguments = _tool_arguments_for(tag)
        return [
            *body,
            ToolCallDelta(index=0, id=_call_id_for(tag), name="lookup", arguments_delta=None),
            ToolCallDelta(index=0, id=None, name=None, arguments_delta=arguments[:6]),
            ToolCallDelta(index=0, id=None, name=None, arguments_delta=arguments[6:]),
        ]
    return body


def _request_extras(kind: _Kind) -> dict[str, Any]:
    """The request fields a client sends to get this kind of stream."""
    if kind is _Kind.THINKING:
        return {"thinking": _THINKING_REQUEST}
    if kind is _Kind.TOOL_USE:
        return {"tools": _TOOLS_REQUEST}
    return {}


def _answer_text(events: list[tuple[str, Any]]) -> str:
    return "".join(
        p["delta"]["text"]
        for t, p in events
        if t == "content_block_delta" and p["delta"]["type"] == "text_delta"
    )


def _thinking_text(events: list[tuple[str, Any]]) -> str:
    return "".join(
        p["delta"]["thinking"]
        for t, p in events
        if t == "content_block_delta" and p["delta"]["type"] == "thinking_delta"
    )


def _tool_arguments(events: list[tuple[str, Any]]) -> str:
    return "".join(
        p["delta"]["partial_json"]
        for t, p in events
        if t == "content_block_delta" and p["delta"]["type"] == "input_json_delta"
    )


def _block_starts(events: list[tuple[str, Any]]) -> list[dict[str, Any]]:
    return [p["content_block"] for t, p in events if t == "content_block_start"]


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


def _content_defects(tag: str, kind: _Kind, events: list[tuple[str, Any]]) -> list[str]:
    """Name each block, text, thought or tool call in the stream that is not this stream's own."""
    defects: list[str] = []
    expected = "".join(f"[{tag}:{i}]" for i in range(_TOKENS_PER_STREAM))
    if _answer_text(events) != expected:
        defects.append(f"stream {tag} carried text that is not its own")
    starts = _block_starts(events)
    kinds = [s["type"] for s in starts]
    thought = _thinking_text(events)
    if kind is _Kind.THINKING:
        if kinds != ["thinking", "text"]:
            defects.append(f"stream {tag} had blocks {kinds}")
        if thought != _thought_for(tag):
            defects.append(f"stream {tag} carried thinking {thought!r} that is not its own")
    elif kind is _Kind.TOOL_USE:
        if kinds != ["text", "tool_use"]:
            defects.append(f"stream {tag} had blocks {kinds}")
        call_ids = [s.get("id") for s in starts if s["type"] == "tool_use"]
        if call_ids != [_call_id_for(tag)]:
            defects.append(f"stream {tag} carried tool call {call_ids} that is not its own")
        if _tool_arguments(events) != _tool_arguments_for(tag):
            defects.append(f"stream {tag} carried tool arguments that are not its own")
    elif kinds != ["text"] or thought:
        defects.append(f"stream {tag} had blocks {kinds} and thinking {thought!r}")
    return defects


def _install_provider(*, capacity: int, kind: _Kind, rendezvous: int = 0) -> _Load:
    rng = random.Random(1733)
    load = _Load()
    barrier = threading.Barrier(rendezvous) if rendezvous > 1 else None
    provider = MagicMock()
    provider.supports_tools.return_value = kind is _Kind.TOOL_USE

    def _chat(*, messages: list[dict[str, Any]], stream: bool = False, **_: Any) -> Any:
        tag = str(messages[-1]["content"])
        if not stream:
            return ChatResult(text="x", tool_calls=(), finish_reason=FinishReason.STOP)
        return _DelayedStream(_frames_for(tag, kind), rng, load, barrier)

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


async def _one_stream(client: httpx.AsyncClient, tag: str, kind: _Kind) -> tuple[list[str], str]:
    """Return the defects of one stream and its message id."""
    resp = await client.post(
        "/v1/messages",
        json=_body(
            stream=True, messages=[{"role": "user", "content": tag}], **_request_extras(kind)
        ),
        headers=_h(),
    )
    assert resp.status_code == 200, resp.text
    events = _sse_events(resp.content)
    defects = _order_defects(events) + _content_defects(tag, kind, events)
    return defects, str(events[0][1]["message"]["id"])


async def _run_rounds(streams: int, kind: _Kind, *, rendezvous: int = 0) -> _Run:
    """Open ``streams`` concurrent requests per round; return the defects, ids and peak overlap."""
    load = _install_provider(capacity=streams, kind=kind, rendezvous=rendezvous)
    run = _Run()
    # The default executor is as small as the host's core count allows; a stream waits in
    # it for the rendezvous, so give every stream its own worker.
    pool = ThreadPoolExecutor(max_workers=streams + 4)
    asyncio.get_running_loop().set_default_executor(pool)
    # Litestar's async test client runs each request to completion on the event loop, which
    # would serialize the streams; httpx's ASGI transport keeps the requests concurrent.
    transport = httpx.ASGITransport(app=_build_app())
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            for rnd in range(_ROUNDS):
                tags = [f"r{rnd}s{i}" for i in range(streams)]
                for defects, message_id in await asyncio.gather(
                    *(_one_stream(client, t, kind) for t in tags)
                ):
                    run.defects.extend(defects)
                    run.message_ids.append(message_id)
    finally:
        pool.shutdown(wait=True)
    run.peak = load.peak
    return run


pytestmark = pytest.mark.usefixtures("_model", "_auth_token", "_clear_chat_lock")


class TestConcurrentMessagesStreams:
    @pytest.mark.parametrize("streams", _STREAM_COUNTS)
    @pytest.mark.parametrize("kind", list(_Kind))
    async def test_each_stream_carries_exactly_its_own_content(self, kind, streams):
        run = await _run_rounds(streams, kind, rendezvous=streams)
        assert run.defects == []
        assert run.peak == streams, f"the streams were not all open at once (peak {run.peak})"
        assert len(set(run.message_ids)) == streams * _ROUNDS, "a message id was reused"

    async def test_a_small_reasoning_cap_never_fires_on_another_streams_thought(self, monkeypatch):
        """Each thought fits the cap alone, so no stream may be capped by the others' thoughts."""
        monkeypatch.setattr(cfg, "max_reasoning_chars", _SMALL_REASONING_CAP)
        assert len(_thought_for("r0s0")) < _SMALL_REASONING_CAP < 2 * len(_thought_for("r0s0"))
        run = await _run_rounds(8, _Kind.THINKING, rendezvous=8)
        assert run.defects == []
        assert run.peak == 8

    @pytest.mark.parametrize("kind", [_Kind.TEXT, _Kind.THINKING])
    async def test_one_mapper_shared_between_requests_is_caught(self, monkeypatch, kind):
        """Power check: one mapper shared by streams that overlap breaks their block order."""
        real = translate._AnthropicStreamMapper
        shared: dict[str, Any] = {}

        def _shared_mapper(*, mode: ReasoningMode = ReasoningMode.SEPARATE) -> Any:
            return shared.setdefault("mapper", real(mode=mode))

        monkeypatch.setattr(translate, "_AnthropicStreamMapper", _shared_mapper)
        run = await _run_rounds(8, kind, rendezvous=2)
        assert "mapper" in shared, "the shared mapper was never used"
        block_defects = [d for d in run.defects if d.startswith(("delta for", "block "))]
        assert block_defects, run.defects[:5]
