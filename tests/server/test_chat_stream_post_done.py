"""The frames after ``done`` on ``/api/chat/stream``.

After ``done`` come the trailer frames. A failed notes save adds one ``error``
frame, always the last, so a client that stops at the first frame it does not
know still reads every trailer frame. A trailer that raises adds no frame.
"""

from __future__ import annotations

import dataclasses
import errno
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import MagicMock

import pytest
from litestar.testing import AsyncTestClient

from lilbee.app.services import set_services
from lilbee.core.config import cfg
from lilbee.providers.base import ChatResult, FinishReason
from lilbee.retrieval.query.compaction import CompactionResult
from lilbee.retrieval.query.searcher import RagContext
from lilbee.runtime.progress import SseErrorCode, SseEvent
from lilbee.server import auth as _auth_mod
from lilbee.server.chat_dispatch.canonical import (
    CanonicalChatRequest,
    ContentBlockDelta,
    ContentBlockStart,
    ContentBlockStop,
    MessageStart,
    MessageStop,
    TextBlock,
    TextDelta,
)
from lilbee.server.handlers import rag
from lilbee.server.handlers.sse import sse_event
from tests.server.conftest import parse_sse_events


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {_auth_mod.session_manager.token}"}


def _installed_manifest(ref: str) -> MagicMock:
    m = MagicMock()
    m.ref = ref
    m.task = "chat"
    return m


@pytest.fixture
def grounded_services():
    from tests.conftest import make_mock_services

    provider = MagicMock()
    provider.max_concurrent_chats.return_value = 1
    provider.supports_tools.return_value = False
    # An engine with no chat count: the history share keeps its estimate.
    provider.count_chat_text_tokens.return_value = None
    # The intent call before retrieval reads a topical question.
    provider.chat.return_value = ChatResult(
        text='{"kind": "topical"}', tool_calls=(), finish_reason=FinishReason.STOP
    )
    services = make_mock_services(provider=provider)
    services.registry.list_installed = MagicMock(return_value=[_installed_manifest(cfg.chat_model)])
    services.searcher.build_rag_context = MagicMock(
        return_value=RagContext(
            [],
            [
                {"role": "system", "content": "ctx"},
                {"role": "user", "content": "q"},
            ],
        )
    )
    set_services(services)
    yield services
    set_services(None)


class _FakeCanonicalStream:
    def __init__(self, events: list[Any]) -> None:
        self._events = list(events)

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        if not self._events:
            raise StopAsyncIteration
        return self._events.pop(0)


def _answer_stream(req: CanonicalChatRequest) -> _FakeCanonicalStream:
    return _FakeCanonicalStream(
        [
            MessageStart(id="msg_test", model=req.model),
            ContentBlockStart(index=0, block=TextBlock(text="")),
            ContentBlockDelta(index=0, delta=TextDelta(text="hel")),
            ContentBlockDelta(index=0, delta=TextDelta(text="lo")),
            ContentBlockStop(index=0),
            MessageStop(),
        ]
    )


class TestPostDoneFrames:
    """The frames after ``done``: trailer frames first, a failed save's error last."""

    async def test_a_failed_notes_save_sends_its_error_after_the_trailer_frames(
        self, grounded_services, monkeypatch
    ) -> None:
        """The error is the last frame of the real stream, after every trailer frame."""
        from lilbee.server import app as app_module

        store = MagicMock()
        store.set_summary.side_effect = OSError(errno.ENOSPC, "No space left on device")
        set_services(dataclasses.replace(grounded_services, session_store=store))
        monkeypatch.setattr(
            grounded_services.searcher,
            "summarize_history",
            MagicMock(return_value=CompactionResult(summary="the notes", condensed=6, stranded=0)),
        )
        monkeypatch.setattr(cfg, "chat_compaction", True)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 2048)
        monkeypatch.setattr(cfg, "sessions_enabled", True)

        async def _trailer(_turn: object) -> list[str]:
            return [sse_event(SseEvent.MEMORY_EXTRACTED, {"count": 1, "items": []})]

        monkeypatch.setattr(rag, "dispatch_chat_stream", _answer_stream)
        monkeypatch.setattr(rag, "_memory_trailer", _trailer)
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 400} for i in range(40)
        ]

        async with AsyncTestClient(app_module.create_app()) as client:
            resp = await client.post(
                "/api/chat/stream",
                json={"question": "q", "history": history, "session_id": "s1"},
                headers=_auth_headers(),
            )

        assert resp.status_code == 200
        events = parse_sse_events(resp.content)
        kinds = [kind for kind, _ in events]
        tokens = [data["token"] for kind, data in events if kind == "token"]
        assert "".join(tokens) == "hello"
        assert kinds[kinds.index("done") :] == ["done", "memory_extracted", "error"], kinds
        assert events[-1][1]["code"] == SseErrorCode.NOTES_NOT_SAVED

    async def test_drained_stream_keeps_the_answer(
        self, grounded_services, monkeypatch, caplog
    ) -> None:
        """A client that drains past ``done`` sees no error frame, and the failure logs."""
        from lilbee.server import app as app_module

        def _boom(_question: str, _answer: str) -> list:
            raise RuntimeError("extraction model is not installed")

        monkeypatch.setattr(rag, "dispatch_chat_stream", _answer_stream)
        monkeypatch.setattr(rag, "auto_extract_enabled", lambda: True)
        monkeypatch.setattr(rag, "auto_extract", _boom)

        async with AsyncTestClient(app_module.create_app()) as client:
            resp = await client.post(
                "/api/chat/stream",
                json={"question": "q", "history": []},
                headers=_auth_headers(),
            )

        assert resp.status_code == 200
        events = parse_sse_events(resp.content)
        kinds = [kind for kind, _ in events]
        tokens = [data["token"] for kind, data in events if kind == "token"]
        assert "".join(tokens) == "hello"
        assert "error" not in kinds, kinds
        assert kinds[-1] == "done", kinds
        assert "extraction model is not installed" in caplog.text

    async def test_a_raising_trailer_gives_no_error_frame(
        self, grounded_services, monkeypatch, caplog
    ) -> None:
        """A trailer stage that raises after done is logged, and the answer stands."""
        from lilbee.server import app as app_module

        async def _boom(_turn: object) -> list[str]:
            raise RuntimeError("the trailer broke")

        monkeypatch.setattr(rag, "dispatch_chat_stream", _answer_stream)
        monkeypatch.setattr(rag, "_memory_trailer", _boom)

        async with AsyncTestClient(app_module.create_app()) as client:
            resp = await client.post(
                "/api/chat/stream",
                json={"question": "q", "history": []},
                headers=_auth_headers(),
            )

        assert resp.status_code == 200
        events = parse_sse_events(resp.content)
        kinds = [kind for kind, _ in events]
        tokens = [data["token"] for kind, data in events if kind == "token"]
        assert "".join(tokens) == "hello"
        assert "error" not in kinds, kinds
        assert kinds[-1] == "done", kinds
        assert "the trailer broke" in caplog.text
