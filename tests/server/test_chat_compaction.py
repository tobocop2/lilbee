"""HTTP chat context management: windowing, compaction, and its SSE events."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import errno
import logging
import time
from collections.abc import AsyncIterator
from unittest.mock import MagicMock

import pytest

from lilbee.core.config import cfg
from lilbee.core.health_warnings import WarningCode
from lilbee.core.security import FileLockUnavailableError
from lilbee.retrieval.query.compaction import (
    COMPACT_KEEP_RECENT,
    HISTORY_TOKEN_BUDGET_FRACTION,
    CompactionResult,
    history_budget,
    summary_messages,
)
from lilbee.retrieval.query.searcher import RagContext
from lilbee.runtime.progress.types import SseErrorCode, SseEvent
from lilbee.server.chat_dispatch.canonical import (
    CanonicalStreamEvent,
    ContentBlockDelta,
    ContentBlockStart,
    ContentBlockStop,
    MessageStart,
    MessageStop,
    TextBlock,
    TextDelta,
)
from lilbee.server.handlers import rag as _rag
from lilbee.server.handlers.sse import sse_event
from lilbee.server.models import ChatRequest, CompactionInfo
from lilbee.sessions import SessionNotFoundError
from tests.server.conftest import parse_sse_events


def _msgs(n: int, size: int = 400) -> list[dict[str, str]]:
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * size} for i in range(n)
    ]


def _events_from(texts: list[str]) -> list[CanonicalStreamEvent]:
    return [
        MessageStart(id="msg_test", model=cfg.chat_model),
        ContentBlockStart(index=0, block=TextBlock(text="")),
        *(ContentBlockDelta(index=0, delta=TextDelta(text=t)) for t in texts),
        ContentBlockStop(index=0),
        MessageStop(),
    ]


def _async_stream(events: list[CanonicalStreamEvent]) -> AsyncIterator[CanonicalStreamEvent]:
    async def _gen():
        for event in events:
            yield event

    return _gen()


def _installed_manifest(ref: str) -> MagicMock:
    m = MagicMock()
    m.ref = ref
    m.task = "chat"
    return m


@pytest.fixture
def mock_svc():
    """Mirror the lightweight services stub used by tests/test_server_handlers.py."""
    from lilbee.app.services import set_services
    from tests.conftest import make_mock_services

    searcher = MagicMock()
    searcher.build_rag_context.return_value = RagContext([], [], refused=True)
    searcher.search_unavailable.return_value = False
    searcher.pre_retrieval_answer.return_value = None
    searcher.direct_messages.return_value = [{"role": "user", "content": "q"}]
    services = dataclasses.replace(make_mock_services(searcher=searcher), session_store=MagicMock())
    services.registry.list_installed = MagicMock(return_value=[_installed_manifest(cfg.chat_model)])
    set_services(services)
    yield services
    set_services(None)


def test_history_budget_is_the_tui_fraction() -> None:
    assert history_budget(2048) == int(2048 * HISTORY_TOKEN_BUDGET_FRACTION)


def _manage(history, summary):
    compact = _rag._compaction_pending(history, summary)
    return _rag._manage_history(history, summary, compact=compact)


class TestManageHistory:
    def test_windows_without_compacting_when_the_toggle_is_off(self, mock_svc, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "chat_compaction", False)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 2048)
        history = _msgs(40)

        managed, info = _manage(history, "")

        assert info is None
        mock_svc.searcher.summarize_history.assert_not_called()
        assert len(managed) < len(history)
        assert managed == history[-len(managed) :]

    def test_compacts_when_due_and_returns_the_result(self, mock_svc, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "chat_compaction", True)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 2048)
        history = _msgs(40)
        dropped = history[:-COMPACT_KEEP_RECENT]
        mock_svc.searcher.summarize_history.return_value = CompactionResult(
            summary="the notes", condensed=len(dropped), stranded=2
        )

        managed, info = _manage(history, "old notes")

        mock_svc.searcher.summarize_history.assert_called_once_with(
            dropped, "old notes", on_batch=None, cancel=None
        )
        assert info == CompactionInfo(summary="the notes", condensed=len(dropped), stranded=2)
        assert managed[:2] == summary_messages("the notes")
        assert managed[2:] == history[-COMPACT_KEEP_RECENT:]

    def test_leaves_a_conversation_under_the_trigger_alone(self, mock_svc, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "chat_compaction", True)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 8192)
        history = _msgs(4)

        managed, info = _manage(history, "")

        assert info is None
        mock_svc.searcher.summarize_history.assert_not_called()
        assert managed == history

    def test_windows_when_only_the_tail_fills_the_budget(self, mock_svc, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "chat_compaction", True)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 2048)
        history = _msgs(COMPACT_KEEP_RECENT, size=4000)

        managed, info = _manage(history, "")

        assert info is None
        mock_svc.searcher.summarize_history.assert_not_called()
        assert len(managed) < len(history)

    def test_rag_history_fitted_by_the_count_reaches_the_engine(
        self, mock_svc, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "chat_compaction", False)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 2048)
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"{i}" + "東京" * 100}
            for i in range(12)
        ]
        mock_svc.provider.count_chat_text_tokens.return_value = None
        by_bound, _ = _manage(history, "")
        mock_svc.provider.count_chat_text_tokens.return_value = 100

        managed, info = _manage(history, "")

        assert info is None
        assert len(by_bound) < len(managed)
        assert managed == history[-len(managed) :]
        mock_svc.provider.count_chat_text_tokens.assert_called()


class TestPersistSummary:
    def test_writes_fresh_notes_to_the_session(self, mock_svc, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "sessions_enabled", True)
        info = CompactionInfo(summary="notes", condensed=3, stranded=0)

        _rag._persist_summary("s1", info)

        mock_svc.session_store.set_summary.assert_called_once_with("s1", "notes")

    @pytest.mark.parametrize(
        ("session_id", "info", "sessions_on"),
        [
            pytest.param("s1", None, True, id="no-compaction"),
            pytest.param(
                None, CompactionInfo(summary="n", condensed=1, stranded=0), True, id="no-session"
            ),
            pytest.param(
                "s1", CompactionInfo(summary="", condensed=0, stranded=4), True, id="empty-summary"
            ),
            pytest.param(
                "s1", CompactionInfo(summary="n", condensed=1, stranded=0), False, id="sessions-off"
            ),
        ],
    )
    def test_skips_when_there_is_nothing_or_nowhere_to_write(
        self, mock_svc, monkeypatch, session_id, info, sessions_on
    ) -> None:
        monkeypatch.setattr(cfg, "sessions_enabled", sessions_on)

        _rag._persist_summary(session_id, info)

        mock_svc.session_store.set_summary.assert_not_called()

    def test_tolerates_a_session_deleted_mid_chat(self, mock_svc, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "sessions_enabled", True)
        mock_svc.session_store.set_summary.side_effect = SessionNotFoundError("s1")

        warning = _rag._persist_summary("s1", CompactionInfo(summary="n", condensed=1, stranded=0))

        assert warning is None

    def test_a_failed_disk_write_returns_a_warning_and_logs(
        self, mock_svc, monkeypatch, caplog
    ) -> None:
        monkeypatch.setattr(cfg, "sessions_enabled", True)
        mock_svc.session_store.set_summary.side_effect = _disk_full()

        with caplog.at_level(logging.WARNING, logger=_rag.log.name):
            warning = _rag._persist_summary(
                "s1", CompactionInfo(summary="n", condensed=1, stranded=0)
            )

        assert warning is not None
        assert warning.code == WarningCode.NOTES_NOT_SAVED
        assert any("s1" in r.getMessage() and r.exc_info for r in caplog.records)

    def test_a_lock_timeout_returns_a_warning_that_names_the_lock(
        self, mock_svc, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "sessions_enabled", True)
        mock_svc.session_store.set_summary.side_effect = _lock_timeout()

        warning = _rag._persist_summary("s1", CompactionInfo(summary="n", condensed=1, stranded=0))

        assert warning is not None
        assert warning.code == WarningCode.NOTES_NOT_SAVED
        assert "another process" in warning.line.lower()
        assert "disk" not in warning.line.lower()

    def test_an_error_other_than_a_disk_error_still_raises(self, mock_svc, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "sessions_enabled", True)
        mock_svc.session_store.set_summary.side_effect = RuntimeError("a bug")

        with pytest.raises(RuntimeError, match="a bug"):
            _rag._persist_summary("s1", CompactionInfo(summary="n", condensed=1, stranded=0))


def _disk_full() -> OSError:
    return OSError(errno.ENOSPC, "No space left on device")


def _lock_timeout() -> FileLockUnavailableError:
    return FileLockUnavailableError("another lilbee process held the lock on s1.json")


def _compacting_turn(mock_svc, monkeypatch, failure: OSError | None = None) -> None:
    """Set up a turn that folds its history and then fails to save the notes."""
    monkeypatch.setattr(cfg, "chat_compaction", True)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 2048)
    monkeypatch.setattr(cfg, "sessions_enabled", True)
    mock_svc.searcher.summarize_history.return_value = CompactionResult(
        summary="the notes", condensed=6, stranded=0
    )
    mock_svc.session_store.set_summary.side_effect = failure or _disk_full()


class TestFailedNotesSave:
    """#1494: a failed notes save keeps the answer and tells the client."""

    async def test_stream_sends_the_answer_then_an_error_after_done(
        self, mock_svc, monkeypatch
    ) -> None:
        _compacting_turn(mock_svc, monkeypatch)
        monkeypatch.setattr(
            _rag, "dispatch_chat_stream", lambda req: _async_stream(_events_from(["hi"]))
        )

        frames = [
            frame
            async for frame in _rag.chat_stream(
                "q", history=_msgs(40), top_k=0, summary="", session_id="s1"
            )
        ]

        events = parse_sse_events("".join(frames).encode())
        names = [name for name, _ in events]
        assert names.count("error") == 1
        assert names[-2:] == ["done", "error"]
        assert names.index("token") < names.index("done")
        tokens = "".join(data["token"] for name, data in events if name == "token")
        assert tokens == "hi"
        error = dict(events)["error"]
        assert error["code"] == SseErrorCode.NOTES_NOT_SAVED
        assert error["message"]

    async def test_stream_sends_the_error_after_a_refusal_too(self, mock_svc, monkeypatch) -> None:
        _compacting_turn(mock_svc, monkeypatch)
        mock_svc.searcher.search_unavailable.return_value = True

        frames = [
            frame
            async for frame in _rag.chat_stream(
                "q", history=_msgs(40), top_k=5, summary="", session_id="s1"
            )
        ]

        names = [name for name, _ in parse_sse_events("".join(frames).encode())]
        assert names[-2:] == ["done", "error"]

    async def test_stream_sends_the_error_after_every_trailer_frame(
        self, mock_svc, monkeypatch
    ) -> None:
        """A client that stops at the first frame it does not know after done must
        still read the memory frame, so the error comes last."""
        _compacting_turn(mock_svc, monkeypatch)
        monkeypatch.setattr(
            _rag, "dispatch_chat_stream", lambda req: _async_stream(_events_from(["hi"]))
        )

        async def _trailer(_turn: object) -> list[str]:
            return [sse_event(SseEvent.MEMORY_EXTRACTED, {"count": 1, "items": []})]

        monkeypatch.setattr(_rag, "_memory_trailer", _trailer)

        frames = [
            frame
            async for frame in _rag.chat_stream(
                "q", history=_msgs(40), top_k=0, summary="", session_id="s1"
            )
        ]

        names = [name for name, _ in parse_sse_events("".join(frames).encode())]
        assert names.index("token") < names.index("done")
        assert names[names.index("done") :] == ["done", "memory_extracted", "error"]

    async def test_stream_names_a_held_lock_not_a_full_disk(self, mock_svc, monkeypatch) -> None:
        _compacting_turn(mock_svc, monkeypatch, _lock_timeout())
        monkeypatch.setattr(
            _rag, "dispatch_chat_stream", lambda req: _async_stream(_events_from(["hi"]))
        )

        frames = [
            frame
            async for frame in _rag.chat_stream(
                "q", history=_msgs(40), top_k=0, summary="", session_id="s1"
            )
        ]

        error = dict(parse_sse_events("".join(frames).encode()))["error"]
        assert error["code"] == SseErrorCode.NOTES_NOT_SAVED
        assert "another process" in error["message"].lower()
        assert "disk" not in error["message"].lower()

    async def test_stream_names_a_full_disk_not_a_held_lock(self, mock_svc, monkeypatch) -> None:
        _compacting_turn(mock_svc, monkeypatch)
        monkeypatch.setattr(
            _rag, "dispatch_chat_stream", lambda req: _async_stream(_events_from(["hi"]))
        )

        frames = [
            frame
            async for frame in _rag.chat_stream(
                "q", history=_msgs(40), top_k=0, summary="", session_id="s1"
            )
        ]

        error = dict(parse_sse_events("".join(frames).encode()))["error"]
        assert "disk" in error["message"].lower()
        assert "another process" not in error["message"].lower()

    async def test_plain_chat_names_a_held_lock_not_a_full_disk(
        self, mock_svc, monkeypatch
    ) -> None:
        _compacting_turn(mock_svc, monkeypatch, _lock_timeout())
        response = MagicMock()
        response.content = [TextBlock(text="an answer")]
        monkeypatch.setattr(_rag, "dispatch_chat", lambda req, *, cancel: response)

        result = await _rag.chat("q", history=_msgs(40), top_k=0, summary="", session_id="s1")

        (warning,) = result.warnings
        assert warning.code == WarningCode.NOTES_NOT_SAVED
        assert "another process" in warning.line.lower()
        assert "disk" not in warning.line.lower()

    async def test_plain_chat_names_a_full_disk_not_a_held_lock(
        self, mock_svc, monkeypatch
    ) -> None:
        _compacting_turn(mock_svc, monkeypatch)
        response = MagicMock()
        response.content = [TextBlock(text="an answer")]
        monkeypatch.setattr(_rag, "dispatch_chat", lambda req, *, cancel: response)

        result = await _rag.chat("q", history=_msgs(40), top_k=0, summary="", session_id="s1")

        (warning,) = result.warnings
        assert "disk" in warning.line.lower()
        assert "another process" not in warning.line.lower()

    async def test_plain_chat_answers_with_a_notes_warning(self, mock_svc, monkeypatch) -> None:
        _compacting_turn(mock_svc, monkeypatch)
        response = MagicMock()
        response.content = [TextBlock(text="an answer")]
        monkeypatch.setattr(_rag, "dispatch_chat", lambda req, *, cancel: response)

        result = await _rag.chat("q", history=_msgs(40), top_k=0, summary="", session_id="s1")

        assert result.answer == "an answer"
        assert [w.code for w in result.warnings] == [WarningCode.NOTES_NOT_SAVED]
        assert result.compaction == CompactionInfo(summary="the notes", condensed=6, stranded=0)

    @pytest.mark.parametrize("early", ["pre-answer", "refusal"])
    async def test_plain_chat_early_answers_carry_the_warning(
        self, mock_svc, monkeypatch, early
    ) -> None:
        _compacting_turn(mock_svc, monkeypatch)
        mock_svc.searcher.skip_retrieval.return_value = False
        if early == "pre-answer":
            mock_svc.searcher.pre_retrieval_answer.return_value = "a canned answer"

        result = await _rag.chat("q", history=_msgs(40), top_k=5, summary="", session_id="s1")

        assert WarningCode.NOTES_NOT_SAVED in [w.code for w in result.warnings]

    async def test_plain_chat_grounded_answer_carries_the_warning(
        self, mock_svc, monkeypatch
    ) -> None:
        _compacting_turn(mock_svc, monkeypatch)
        mock_svc.searcher.skip_retrieval.return_value = False
        mock_svc.searcher.pre_retrieval_answer.return_value = None
        mock_svc.searcher.build_rag_context.return_value = RagContext([], [])
        response = MagicMock()
        response.content = [TextBlock(text="a grounded answer")]
        monkeypatch.setattr(_rag, "dispatch_chat", lambda req, *, cancel: response)

        result = await _rag.chat("q", history=_msgs(40), top_k=5, summary="", session_id="s1")

        assert result.answer == "a grounded answer"
        assert [w.code for w in result.warnings] == [WarningCode.NOTES_NOT_SAVED]


class TestChatStreamCompactionEvents:
    async def _frames(self, history: list[dict[str, str]], summary: str = "") -> list[str]:
        return [
            frame
            async for frame in _rag.chat_stream(
                "q", history=history, top_k=0, summary=summary, session_id="s1"
            )
        ]

    async def test_emits_compacting_then_compaction_before_the_answer(
        self, mock_svc, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "chat_compaction", True)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 2048)
        monkeypatch.setattr(cfg, "sessions_enabled", True)
        monkeypatch.setattr(
            _rag, "dispatch_chat_stream", lambda req: _async_stream(_events_from(["hi"]))
        )
        mock_svc.searcher.summarize_history.return_value = CompactionResult(
            summary="the notes", condensed=6, stranded=0
        )

        frames = await self._frames(_msgs(40))

        events = parse_sse_events("".join(frames).encode())
        names = [name for name, _ in events]
        assert names.index("compacting") < names.index("compaction") < names.index("token")
        compaction = dict(events)["compaction"]
        assert compaction == {"summary": "the notes", "condensed": 6, "stranded": 0}
        mock_svc.session_store.set_summary.assert_called_once_with("s1", "the notes")

    async def test_relays_per_batch_progress_while_condensing(self, mock_svc, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "chat_compaction", True)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 2048)
        monkeypatch.setattr(cfg, "sessions_enabled", True)
        monkeypatch.setattr(
            _rag, "dispatch_chat_stream", lambda req: _async_stream(_events_from(["hi"]))
        )

        def _condense(dropped, summary, on_batch=None, cancel=None):
            if on_batch is not None:
                on_batch(1, 2)
                on_batch(2, 2)
            return CompactionResult(summary="the notes", condensed=len(dropped), stranded=0)

        mock_svc.searcher.summarize_history.side_effect = _condense

        frames = await self._frames(_msgs(40))

        events = parse_sse_events("".join(frames).encode())
        compacting = [data for name, data in events if name == "compacting"]
        assert compacting[0] == {}
        assert {"batch": 1, "batches": 2} in compacting
        assert {"batch": 2, "batches": 2} in compacting
        names = [name for name, _ in events]
        assert names.index("compaction") < names.index("token")

    async def test_a_failed_fold_degrades_to_windowing_and_still_answers(
        self, mock_svc, monkeypatch
    ) -> None:
        """Condensing is best-effort: the turn survives a condenser that blows up."""
        monkeypatch.setattr(cfg, "chat_compaction", True)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 2048)
        monkeypatch.setattr(
            _rag, "dispatch_chat_stream", lambda req: _async_stream(_events_from(["hi"]))
        )
        mock_svc.searcher.summarize_history.side_effect = RuntimeError("engine died")

        frames = await self._frames(_msgs(40))

        events = parse_sse_events("".join(frames).encode())
        names = [name for name, _ in events]
        assert "token" in names, "the answer must still stream"
        assert "compaction" not in names, "no fold to report"
        assert "error" not in names

    async def test_stays_silent_when_compaction_is_off(self, mock_svc, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "chat_compaction", False)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 2048)
        monkeypatch.setattr(
            _rag, "dispatch_chat_stream", lambda req: _async_stream(_events_from(["hi"]))
        )

        frames = await self._frames(_msgs(40))

        names = [name for name, _ in parse_sse_events("".join(frames).encode())]
        assert "compacting" not in names
        assert "compaction" not in names
        mock_svc.searcher.summarize_history.assert_not_called()


class TestStreamKeepsTheLoopFree:
    """bb-izsf: retrieval must not block the event loop for the whole turn."""

    async def test_other_requests_are_served_while_retrieval_runs(
        self, mock_svc, monkeypatch
    ) -> None:
        """A slow, blocking retrieval must not stall a concurrent coroutine.

        The plugin appends each turn to its session while the answer streams. With
        retrieval on the loop those appends queued behind the whole turn, timed out,
        and split one conversation across two sessions during E2E recording.
        """
        monkeypatch.setattr(cfg, "chat_compaction", False)
        monkeypatch.setattr(
            _rag, "dispatch_chat_stream", lambda req: _async_stream(_events_from(["hi"]))
        )

        # Unset, skip_retrieval() returns a truthy MagicMock and the turn takes the
        # direct path, never reaching retrieval at all.
        mock_svc.searcher.skip_retrieval.return_value = False
        mock_svc.searcher.library_empty.return_value = False

        # Did the loop run *while* retrieval was running? A blocked loop cannot
        # schedule anything between the call starting and returning, so record
        # whether the heartbeat ticked inside that window. Counting ticks would
        # be a clock-resolution bet: Windows timers land near 15ms, so a
        # threshold tuned on macOS fails there for reasons unrelated to the bug.
        entered = asyncio.Event()
        ticked_during_retrieval = False
        released = False

        def _slow_context_signalling(question, **_kwargs):
            from lilbee.retrieval.query.searcher import RagContext

            loop.call_soon_threadsafe(entered.set)
            time.sleep(0.3)  # stands in for embed + search + rerank
            return RagContext([], [{"role": "user", "content": "q"}])

        mock_svc.searcher.build_rag_context.side_effect = _slow_context_signalling
        loop = asyncio.get_running_loop()

        async def _heartbeat() -> None:
            nonlocal ticked_during_retrieval
            await entered.wait()
            while not released:
                await asyncio.sleep(0.01)
                ticked_during_retrieval = True

        beat = asyncio.ensure_future(_heartbeat())
        frames = [frame async for frame in _rag.chat_stream("q", history=[], top_k=5)]
        released = True
        beat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await beat

        assert mock_svc.searcher.build_rag_context.called, "retrieval was never reached"
        assert any("token" in f for f in frames), "the turn still answers"
        assert ticked_during_retrieval, (
            "the loop never ran while retrieval was in flight; it must not run on the event loop"
        )


class TestChatResponseCompaction:
    async def test_non_stream_chat_carries_and_persists_the_result(
        self, mock_svc, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "chat_compaction", True)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 2048)
        monkeypatch.setattr(cfg, "sessions_enabled", True)
        response = MagicMock()
        response.content = [TextBlock(text="an answer")]
        monkeypatch.setattr(_rag, "dispatch_chat", lambda req, *, cancel: response)
        mock_svc.searcher.summarize_history.return_value = CompactionResult(
            summary="the notes", condensed=6, stranded=1
        )

        result = await _rag.chat("q", history=_msgs(40), top_k=0, summary="", session_id="s1")

        assert result.compaction == CompactionInfo(summary="the notes", condensed=6, stranded=1)
        mock_svc.session_store.set_summary.assert_called_once_with("s1", "the notes")

    async def test_non_stream_chat_reports_no_compaction_when_none_ran(
        self, mock_svc, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "chat_compaction", False)
        response = MagicMock()
        response.content = [TextBlock(text="an answer")]
        monkeypatch.setattr(_rag, "dispatch_chat", lambda req, *, cancel: response)

        result = await _rag.chat("q", history=_msgs(4), top_k=0)

        assert result.compaction is None


def test_chat_request_defaults_carry_no_conversation_state() -> None:
    req = ChatRequest(question="q")
    assert req.summary == ""
    assert req.session_id is None
