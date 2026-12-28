"""Tests for DaemonCall, a waitable call on a daemon thread."""

from __future__ import annotations

import contextvars
import threading

import pytest

from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.runtime.daemon_call import DaemonCall, call_unless_stopped


def test_result_returns_the_calls_value() -> None:
    assert DaemonCall(lambda: 42, name="answer").result() == 42


def test_result_reraises_the_calls_exception() -> None:
    def _boom() -> int:
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        DaemonCall(_boom, name="boom").result()


def test_result_reraises_a_base_exception() -> None:
    def _exit() -> int:
        raise SystemExit(3)

    with pytest.raises(SystemExit):
        DaemonCall(_exit, name="exit").result()


def test_result_waits_for_a_call_still_running() -> None:
    release = threading.Event()
    call = DaemonCall(lambda: release.wait(5.0), name="slow")
    assert call.wait(timeout=0.01) is False
    release.set()
    assert call.result() is True


def test_wait_reports_whether_the_call_finished() -> None:
    release = threading.Event()
    call = DaemonCall(lambda: release.wait(5.0), name="gate")
    assert call.wait(timeout=0.01) is False
    release.set()
    assert call.wait(timeout=5.0) is True


def test_call_runs_on_a_named_daemon_thread() -> None:
    call = DaemonCall(threading.current_thread, name="probe-thread")
    thread = call.result()
    assert thread.name == "probe-thread"
    assert thread.daemon is True


def test_wake_returns_a_waiter_at_once_and_leaves_the_call_running() -> None:
    release = threading.Event()
    call = DaemonCall(release.wait, name="held")
    call.wake()
    assert call.wait_unless_woken() is False
    assert call.wait(0) is False
    release.set()
    call.result()
    assert call.wait_unless_woken() is True


def test_wait_unless_woken_reports_a_finished_call() -> None:
    call = DaemonCall(lambda: 1, name="done")
    assert call.wait_unless_woken() is True


_TURN: contextvars.ContextVar[str] = contextvars.ContextVar("_TURN", default="none")


def test_a_call_with_no_cancel_runs_on_the_callers_thread() -> None:
    assert call_unless_stopped(threading.get_ident, None, name="work") == threading.get_ident()


def test_a_call_with_a_cancel_runs_on_its_own_thread_in_the_callers_context() -> None:
    token = _TURN.set("mine")
    try:
        name, turn = call_unless_stopped(
            lambda: (threading.current_thread().name, _TURN.get()), threading.Event(), name="work"
        )
    finally:
        _TURN.reset(token)
    assert (name, turn) == ("work", "mine")


def test_the_error_of_a_call_with_a_cancel_reaches_the_caller() -> None:
    def _boom() -> None:
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        call_unless_stopped(_boom, threading.Event(), name="work")


def test_a_set_cancel_starts_no_call() -> None:
    cancel = threading.Event()
    cancel.set()
    begun: list[None] = []
    with pytest.raises(TaskCancelledError):
        call_unless_stopped(lambda: begun.append(None), cancel, name="work")
    assert begun == []


def _stopped_call(outcome: object) -> list[object]:
    """What a stopped call that ends late with *outcome* gives to its dispose."""
    cancel, release, disposed = threading.Event(), threading.Event(), []
    threads: list[threading.Thread] = []

    def work() -> object:
        threads.append(threading.current_thread())
        cancel.set()
        release.wait(10)
        if isinstance(outcome, Exception):  # one case returns, the other raises
            raise outcome
        return outcome

    with pytest.raises(TaskCancelledError):
        call_unless_stopped(work, cancel, name="work", dispose=disposed.append)
    assert disposed == []
    release.set()
    threads[0].join(10)
    return disposed


def test_a_stopped_call_ends_the_wait_at_once_and_disposes_its_late_value() -> None:
    assert _stopped_call("late") == ["late"]


def test_a_stopped_call_that_fails_late_has_nothing_to_dispose() -> None:
    assert _stopped_call(ValueError("late")) == []


def test_a_stopped_call_with_no_dispose_drops_its_late_value() -> None:
    cancel, release = threading.Event(), threading.Event()
    threads: list[threading.Thread] = []

    def work() -> str:
        threads.append(threading.current_thread())
        cancel.set()
        release.wait(10)
        return "late"

    with pytest.raises(TaskCancelledError):
        call_unless_stopped(work, cancel, name="work")
    release.set()
    threads[0].join(10)
    assert not threads[0].is_alive()
