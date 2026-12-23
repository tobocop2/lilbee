"""Wire-contract tests for the reasoning split of `/api/chat/stream`."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from lilbee.core.config import cfg
from lilbee.retrieval.query.searcher import RagContext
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


class TestChatStreamAnswerText:
    """Answer text reaches the client as the dispatch layer sends it."""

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
