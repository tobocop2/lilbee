"""Wire-contract tests for `/api/chat/stream` reasoning split and cap."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from lilbee.core.config import cfg
from lilbee.retrieval.query.searcher import RagContext
from lilbee.retrieval.reasoning import CAP_NOTICE_TEMPLATE
from lilbee.server.chat_dispatch.canonical import (
    CanonicalChatRequest,
    CanonicalStreamEvent,
    ContentBlockDelta,
    ContentBlockStart,
    ContentBlockStop,
    MessageStart,
    MessageStop,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
)
from lilbee.server.handlers import rag as _rag


def _events_from(
    answers: list[str], thoughts: list[str] | None = None
) -> list[CanonicalStreamEvent]:
    """A canonical stream: an optional thinking block, then one text block."""
    events: list[CanonicalStreamEvent] = [MessageStart(id="msg_test", model=cfg.chat_model)]
    index = 0
    if thoughts:
        events += [
            ContentBlockStart(index=index, block=ThinkingBlock(thinking="")),
            *(ContentBlockDelta(index=index, delta=ThinkingDelta(text=t)) for t in thoughts),
            ContentBlockStop(index=index),
        ]
        index += 1
    events += [
        ContentBlockStart(index=index, block=TextBlock(text="")),
        *(ContentBlockDelta(index=index, delta=TextDelta(text=t)) for t in answers),
        ContentBlockStop(index=index),
        MessageStop(),
    ]
    return events


def _async_stream(events: list[CanonicalStreamEvent]) -> AsyncIterator[CanonicalStreamEvent]:
    async def _gen():
        for event in events:
            yield event

    return _gen()


def _rag_return():
    from lilbee.retrieval.query.searcher import RagContext

    return RagContext(
        [],
        [
            {"role": "system", "content": "ctx"},
            {"role": "user", "content": "q"},
        ],
    )


def _parse(events: list[str]) -> list[tuple[str, str]]:
    """Return (event_name, raw_data_line) for each non-empty SSE frame."""
    out: list[tuple[str, str]] = []
    for frame in events:
        if not frame:
            continue
        name = ""
        data = ""
        for line in frame.split("\n"):
            if line.startswith("event: "):
                name = line[len("event: ") :]
            elif line.startswith("data: "):
                data = line[len("data: ") :]
        if name:
            out.append((name, data))
    return out


class TestChatStreamReasoningSplit:
    """`/api/chat/stream` sends thinking blocks as `event: reasoning` frames."""

    async def test_think_block_emits_reasoning_event_and_token_event(
        self, mock_svc, monkeypatch
    ) -> None:
        """Reasoning text rides on `event: reasoning`; answer on `event: token`."""
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        snapshot_show = cfg.show_reasoning
        cfg.show_reasoning = True

        def _stream(_req: CanonicalChatRequest):
            return _async_stream(_events_from(["bar"], ["foo"]))

        monkeypatch.setattr(_rag, "dispatch_chat_stream", _stream)
        try:
            frames = [e async for e in _rag.chat_stream("q", [])]
        finally:
            cfg.show_reasoning = snapshot_show

        parsed = _parse(frames)
        reasoning_data = [d for name, d in parsed if name == "reasoning"]
        token_data = [d for name, d in parsed if name == "token"]
        assert any("foo" in d for d in reasoning_data), parsed
        assert any("bar" in d for d in token_data), parsed
        # No think tags are rebuilt for clients.
        assert not any("<think>" in d for _, d in parsed)
        assert not any("</think>" in d for _, d in parsed)

    async def test_reasoning_hidden_when_show_reasoning_false(self, mock_svc, monkeypatch) -> None:
        """With show_reasoning off, reasoning tokens are dropped, answer still ships."""
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        snapshot_show = cfg.show_reasoning
        cfg.show_reasoning = False

        def _stream(_req: CanonicalChatRequest):
            return _async_stream(_events_from(["bar"], ["foo"]))

        monkeypatch.setattr(_rag, "dispatch_chat_stream", _stream)
        try:
            frames = [e async for e in _rag.chat_stream("q", [])]
        finally:
            cfg.show_reasoning = snapshot_show

        parsed = _parse(frames)
        reasoning_data = [d for name, d in parsed if name == "reasoning"]
        token_data = [d for name, d in parsed if name == "token"]
        assert not any("foo" in d for d in reasoning_data)
        assert any("bar" in d for d in token_data)
        assert not any("<think>" in d for _, d in parsed)
        assert not any("foo" in d for _, d in parsed)


class TestChatStreamReasoningCap:
    """The reasoning cap must re-issue the request when reasoning blows past the limit."""

    async def test_cap_fires_emits_notice_then_continuation(self, mock_svc, monkeypatch) -> None:
        """A long thinking block triggers CapNotice + a second dispatch call for the answer."""
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        snapshot_cap = cfg.max_reasoning_tokens
        snapshot_show = cfg.show_reasoning
        cfg.max_reasoning_tokens = 20
        cfg.show_reasoning = True

        long_reasoning = "x" * 200
        call_count = {"n": 0}

        def _stream(_req: CanonicalChatRequest):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return _async_stream(_events_from(["never reached"], [long_reasoning]))
            return _async_stream(_events_from(["final ", "answer."]))

        monkeypatch.setattr(_rag, "dispatch_chat_stream", _stream)
        try:
            frames = [e async for e in _rag.chat_stream("q", [])]
        finally:
            cfg.max_reasoning_tokens = snapshot_cap
            cfg.show_reasoning = snapshot_show

        parsed = _parse(frames)
        notice_marker = CAP_NOTICE_TEMPLATE.format(tokens=20).strip()
        reasoning_data = [d for name, d in parsed if name == "reasoning"]
        token_data = [d for name, d in parsed if name == "token"]
        assert any(notice_marker in d for d in reasoning_data), parsed
        assert any("final " in d for d in token_data)
        assert any("answer." in d for d in token_data)
        assert call_count["n"] == 2

    async def test_answer_text_ending_in_a_partial_tag_reaches_the_client(
        self, mock_svc, monkeypatch
    ) -> None:
        """Answer text is not parsed here: ``<thi`` is plain text, sent as it came."""
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        snapshot_show = cfg.show_reasoning
        cfg.show_reasoning = True

        def _stream(_req: CanonicalChatRequest):
            return _async_stream(_events_from(["hello <thi"]))

        monkeypatch.setattr(_rag, "dispatch_chat_stream", _stream)
        try:
            frames = [e async for e in _rag.chat_stream("q", [])]
        finally:
            cfg.show_reasoning = snapshot_show

        parsed = _parse(frames)
        token_data = [d for name, d in parsed if name == "token"]
        assert any("hello <thi" in d for d in token_data), parsed

    async def test_stream_without_aclose_is_handled_silently(self, mock_svc, monkeypatch) -> None:
        """An async iterator that lacks ``aclose`` still survives cap-fire."""
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        snapshot_cap = cfg.max_reasoning_tokens
        snapshot_show = cfg.show_reasoning
        cfg.max_reasoning_tokens = 10
        cfg.show_reasoning = True

        class _NoCloseStream:
            def __init__(self, events: list[CanonicalStreamEvent]) -> None:
                self._events = list(events)

            def __aiter__(self) -> _NoCloseStream:
                return self

            async def __anext__(self) -> CanonicalStreamEvent:
                if not self._events:
                    raise StopAsyncIteration
                return self._events.pop(0)

        long_reasoning = "x" * 200
        call_count = {"n": 0}

        def _stream(_req: CanonicalChatRequest):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return _NoCloseStream(_events_from([], [long_reasoning]))
            return _async_stream(_events_from(["done"]))

        monkeypatch.setattr(_rag, "dispatch_chat_stream", _stream)
        try:
            frames = [e async for e in _rag.chat_stream("q", [])]
        finally:
            cfg.max_reasoning_tokens = snapshot_cap
            cfg.show_reasoning = snapshot_show

        parsed = _parse(frames)
        token_data = [d for name, d in parsed if name == "token"]
        assert any("done" in d for d in token_data)
        assert call_count["n"] == 2

    async def test_cap_disabled_skips_continuation(self, mock_svc, monkeypatch) -> None:
        """Short reasoning under the cap does not re-issue."""
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        snapshot_cap = cfg.max_reasoning_tokens
        snapshot_show = cfg.show_reasoning
        cfg.max_reasoning_tokens = 20_000
        cfg.show_reasoning = True

        call_count = {"n": 0}

        def _stream(_req: CanonicalChatRequest):
            call_count["n"] += 1
            return _async_stream(_events_from(["answer"], ["brief"]))

        monkeypatch.setattr(_rag, "dispatch_chat_stream", _stream)
        try:
            frames = [e async for e in _rag.chat_stream("q", [])]
        finally:
            cfg.max_reasoning_tokens = snapshot_cap
            cfg.show_reasoning = snapshot_show

        parsed = _parse(frames)
        notice_marker = CAP_NOTICE_TEMPLATE.format(tokens=20_000).strip()
        assert not any(notice_marker in d for _, d in parsed)
        assert call_count["n"] == 1


@pytest.fixture
def mock_svc():
    """Mirror the lightweight services stub used by tests/test_server_handlers.py."""
    from unittest.mock import MagicMock

    from lilbee.app.services import set_services
    from tests.conftest import make_mock_services

    searcher = MagicMock()
    searcher.build_rag_context.return_value = RagContext([], [], refused=True)
    # These tests exercise the reasoning stream, not the no-embedder refusal.
    searcher.search_unavailable.return_value = False
    services = make_mock_services(searcher=searcher)
    services.registry.list_installed = MagicMock(return_value=[_installed_manifest(cfg.chat_model)])
    set_services(services)
    yield services
    set_services(None)


def _installed_manifest(ref: str):
    from unittest.mock import MagicMock

    m = MagicMock()
    m.ref = ref
    m.task = "chat"
    return m


class TestChatStreamStopsAtTheCap:
    async def test_nothing_the_first_stream_sends_after_the_cap_reaches_the_client(
        self, mock_svc, monkeypatch
    ) -> None:
        """The cap fires on the first thinking delta over it: later deltas and the answer drop."""
        import json

        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        monkeypatch.setattr(cfg, "max_reasoning_tokens", 20)
        monkeypatch.setattr(cfg, "show_reasoning", True)
        first = {"sent": 0, "closed": False}
        calls = {"n": 0}

        def _stream(_req: CanonicalChatRequest):
            calls["n"] += 1
            if calls["n"] > 1:
                return _async_stream(_events_from(["final answer."]))

            async def _gen():
                try:
                    for event in _events_from(["never reached"], ["x" * 200, "after the cap"]):
                        first["sent"] += 1
                        yield event
                finally:
                    first["closed"] = True

            return _gen()

        monkeypatch.setattr(_rag, "dispatch_chat_stream", _stream)
        frames = [e async for e in _rag.chat_stream("q", [])]

        tokens = {
            name: [json.loads(d)["token"] for n, d in _parse(frames) if n == name]
            for name in ("reasoning", "token")
        }
        assert tokens["reasoning"] == ["x" * 200, CAP_NOTICE_TEMPLATE.format(tokens=20)]
        assert tokens["token"] == ["final answer."]
        assert first == {"sent": 3, "closed": True}
