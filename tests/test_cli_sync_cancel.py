"""Tests for Ctrl+C cancellation of the CLI ingest path (lilbee add / sync)."""

from __future__ import annotations

import asyncio
import signal
import threading
from unittest import mock

import pytest

from lilbee.cli.commands import _shared, ingest_sync
from lilbee.runtime.cancellation import SignalFlag, TaskCancelledError
from lilbee.runtime.progress import EventType, FileStartEvent
from tests._signals import press_ctrl_c_in_a_run


def test_cancellable_progress_raises_when_event_set() -> None:
    cancel = threading.Event()
    seen: list[object] = []
    cb = ingest_sync._cancellable_progress(cancel, lambda et, d: seen.append(et))
    event = FileStartEvent(file="x", total_files=1, current_file=1)
    cb(EventType.FILE_START, event)  # not cancelled: forwards
    assert seen == [EventType.FILE_START]
    cancel.set()
    with pytest.raises(TaskCancelledError):
        cb(EventType.FILE_START, event)


def test_cancellable_progress_forwards_to_chain_until_cancelled() -> None:
    cancel = threading.Event()
    seen: list[tuple] = []
    cb = ingest_sync._cancellable_progress(cancel, lambda et, d: seen.append((et, d)))
    e1 = FileStartEvent(file="a", total_files=2, current_file=1)
    e2 = FileStartEvent(file="b", total_files=2, current_file=2)
    cb(EventType.FILE_START, e1)
    cb(EventType.FILE_START, e2)
    assert seen == [(EventType.FILE_START, e1), (EventType.FILE_START, e2)]


def test_run_sync_with_signal_cancel_installs_and_restores_sigint(monkeypatch) -> None:
    async def _fake_sync(**kwargs):
        # The SIGINT handler must be installed while the sync runs.
        handler = signal.getsignal(signal.SIGINT)
        assert handler is not original
        return "sync-result"

    original = signal.getsignal(signal.SIGINT)
    monkeypatch.setattr(ingest_sync, "cfg", mock.MagicMock(json_mode=False))
    monkeypatch.setattr("lilbee.data.ingest.sync", _fake_sync)

    result = ingest_sync.run_sync_with_signal_cancel()
    assert result == "sync-result"
    # The previous handler is restored after the run.
    assert signal.getsignal(signal.SIGINT) is original


def test_run_sync_with_signal_cancel_passes_cancel_event(monkeypatch) -> None:
    captured: dict[str, object] = {}

    async def _fake_sync(**kwargs):
        captured.update(kwargs)
        return "ok"

    monkeypatch.setattr(ingest_sync, "cfg", mock.MagicMock(json_mode=True))
    monkeypatch.setattr("lilbee.data.ingest.sync", _fake_sync)

    ingest_sync.run_sync_with_signal_cancel(force_rebuild=True, retry_skipped=True)
    assert isinstance(captured["cancel"], SignalFlag)
    assert not isinstance(captured["cancel"], threading.Event)
    assert captured["force_rebuild"] is True
    assert captured["retry_skipped"] is True
    assert captured["quiet"] is True  # json_mode -> quiet bar


def test_rebuild_rejects_non_sync_result(monkeypatch) -> None:
    # The signal-cancel runner is typed to return ``object``; rebuild narrows it
    # back to a SyncResult and rejects anything else rather than reading .added
    # off an unexpected type.
    monkeypatch.setattr(ingest_sync, "apply_overrides", lambda **_k: None)
    monkeypatch.setattr(ingest_sync, "cfg", mock.MagicMock(json_mode=False))
    monkeypatch.setattr(ingest_sync, "run_sync_with_signal_cancel", lambda **_k: "not-a-result")
    with pytest.raises(TypeError, match="Expected SyncResult"):
        ingest_sync.rebuild()


def test_sigint_during_sync_sets_cancel_event(monkeypatch) -> None:
    # The installed handler, when fired, must set the cancel event the sync polls.
    seen_cancel: dict[str, threading.Event] = {}

    async def _fake_sync(**kwargs):
        cancel = kwargs["cancel"]
        seen_cancel["event"] = cancel
        # Simulate a SIGINT arriving mid-sync by invoking the current handler.
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        assert cancel.is_set()
        return "cancelled-clean"

    monkeypatch.setattr(ingest_sync, "cfg", mock.MagicMock(json_mode=True))
    monkeypatch.setattr("lilbee.data.ingest.sync", _fake_sync)

    result = ingest_sync.run_sync_with_signal_cancel()
    assert result == "cancelled-clean"
    assert seen_cancel["event"].is_set()


def test_run_sync_with_signal_cancel_noop_off_main_thread(monkeypatch) -> None:
    """When called off the main thread, signal.signal is skipped (finding #9).

    Under pytest-xdist workers (non-main threads) signal.signal raises ValueError.
    The function must complete cleanly without raising.
    """

    async def _fake_sync(**kwargs):
        return "ok"

    monkeypatch.setattr(ingest_sync, "cfg", mock.MagicMock(json_mode=False))
    monkeypatch.setattr("lilbee.data.ingest.sync", _fake_sync)

    result: list[object] = []
    exc: list[BaseException] = []

    def _run() -> None:
        try:
            result.append(ingest_sync.run_sync_with_signal_cancel())
        except BaseException as e:
            exc.append(e)

    t = threading.Thread(target=_run)
    t.start()
    t.join(timeout=10)
    assert not exc, f"unexpected exception in thread: {exc}"
    assert result == ["ok"]


def test_run_crawl_with_signal_cancel_returns_its_pages_off_the_main_thread(monkeypatch) -> None:
    cancel_event = threading.Event()

    async def _fake_crawl(url, **kwargs) -> list:
        return []

    monkeypatch.setattr(ingest_sync, "cfg", mock.MagicMock(json_mode=False))

    result: list[object] = []
    exc: list[BaseException] = []

    def _run() -> None:
        try:
            r = ingest_sync._run_crawl_with_signal_cancel(
                "http://example.com",
                depth=0,
                max_pages=1,
                on_progress=lambda *_: None,
                cancel_event=cancel_event,
                crawl_and_save=_fake_crawl,
            )
            result.append(r)
        except BaseException as e:
            exc.append(e)

    t = threading.Thread(target=_run)
    t.start()
    t.join(timeout=10)
    assert not exc, f"unexpected exception in thread: {exc}"
    assert result == [[]]


def test_ctrl_c_handler_records_without_an_event_or_a_lock(monkeypatch) -> None:
    def _forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the SIGINT handler took a lock")

    with ingest_sync._ctrl_c_stops(ingest_sync.AddRollback()) as cancel:
        assert not cancel.is_set()
        handler = signal.getsignal(signal.SIGINT)
        monkeypatch.setattr(threading.Event, "set", _forbidden)
        monkeypatch.setattr(threading.Condition, "__enter__", _forbidden)
        monkeypatch.setattr(threading, "Lock", _forbidden)
        monkeypatch.setattr(threading, "RLock", _forbidden)
        handler(signal.SIGINT, None)
        monkeypatch.undo()
        assert cancel.is_set()


def test_a_second_ctrl_c_in_a_sync_stops_it_where_it_is(monkeypatch) -> None:
    """The command stops on the second press while the sync is still stuck in its step."""
    steps: list[str] = []
    release = threading.Event()
    loops: list[asyncio.AbstractEventLoop] = []

    async def _fake_sync(**kwargs):
        loops.append(asyncio.get_running_loop())
        press_ctrl_c_in_a_run(kwargs["cancel"])
        press_ctrl_c_in_a_run()
        # A step that never awaits: only the main thread's wait can end the command.
        release.wait(10)
        steps.append("the step ended")
        raise asyncio.CancelledError

    def _forget(_rollback: ingest_sync.AddRollback) -> None:
        steps.append("rollback")

    monkeypatch.setattr(ingest_sync, "cfg", mock.MagicMock(json_mode=True))
    monkeypatch.setattr(_shared, "cfg", mock.MagicMock(json_mode=True))
    monkeypatch.setattr(_shared, "json_output", lambda payload: steps.append(payload["error"]))
    monkeypatch.setattr(ingest_sync.AddRollback, "forget_unfinished", _forget)
    monkeypatch.setattr("lilbee.app.services.force_quit", lambda: steps.append("force quit"))
    monkeypatch.setattr("lilbee.data.ingest.sync", _fake_sync)

    try:
        with pytest.raises(SystemExit) as stopped:
            ingest_sync.run_sync_with_signal_cancel()
        assert stopped.value.code == 130
        # The step is still stuck: a command that waited for it would list its end first.
        assert steps == ["rollback", "Sync cancelled.", "force quit"]
    finally:
        release.set()
        for thread in threading.enumerate():
            if thread.name == "lilbee-run":
                thread.join(timeout=5)
        # The run is left to the process exit, so its loop is still open here.
        if loops and not loops[0].is_closed():
            loops[0].close()
