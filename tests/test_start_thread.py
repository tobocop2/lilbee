"""A stop signal that lands during a thread start leaves after the start."""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Callable

import pytest

from lilbee import parent_monitor
from lilbee.runtime import asyncio_loop
from lilbee.runtime.cancellation import SignalFlag
from lilbee.runtime.stop_watch import StopActions, StopWatch

_NO_ACTIONS = StopActions(
    record=lambda signum: None,
    lose_terminal=lambda: None,
    raise_exit=lambda: None,
    end_process=lambda: None,
)


def _noop() -> None:
    pass


async def _no_work() -> None:
    pass


def _start_a_signalable_run() -> None:
    asyncio_loop.run_waking_on_signals(_noop)


def _start_an_interruptible_run() -> None:
    asyncio_loop.run_interruptible(_no_work(), SignalFlag())


def _start_a_stop_watch() -> None:
    loop = asyncio.new_event_loop()
    try:
        with StopWatch(loop, (), _NO_ACTIONS, 1.0, None).running():
            pass
    finally:
        loop.close()


def _start_a_parent_watch() -> None:
    parent_monitor.watch_parent_thread(os.getpid(), _noop)


@pytest.mark.parametrize(
    "start",
    [
        _start_a_signalable_run,
        _start_an_interruptible_run,
        _start_a_stop_watch,
        _start_a_parent_watch,
    ],
)
def test_a_stop_raised_during_a_thread_start_leaves_after_the_start(
    monkeypatch: pytest.MonkeyPatch, start: Callable[[], None]
) -> None:
    """A raise inside ``Thread.start`` leaves a lock released, so the stop waits for its end."""
    real_start = threading.Thread.start
    started: list[threading.Thread] = []

    def stopped_in_start(thread: threading.Thread) -> None:
        stop = SystemExit(143)
        if not asyncio_loop.hold_exit(stop):  # as the handler of a routed signal does
            raise stop
        real_start(thread)
        started.append(thread)

    # The parent watch ends at once: it takes its parent for one that is gone.
    monkeypatch.setattr(parent_monitor, "_started_after_us", lambda start_time: True)
    monkeypatch.setattr(threading.Thread, "start", stopped_in_start)
    with pytest.raises(SystemExit) as raised:
        start()

    assert raised.value.code == 143
    assert len(started) == 1
    started[0].join(timeout=5)
    assert not started[0].is_alive()
    assert asyncio_loop.hold_exit(SystemExit(1)) is False


def test_a_thread_start_off_the_main_thread_holds_no_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Handlers run on the main thread, so another thread's start must not hold its exit."""
    real_start = threading.Thread.start
    held: list[bool] = []

    def asks(thread: threading.Thread) -> None:
        held.append(asyncio_loop.hold_exit(SystemExit(143)))
        real_start(thread)

    inner = threading.Thread(target=_noop)
    caller = threading.Thread(target=lambda: asyncio_loop.start_thread(inner))
    monkeypatch.setattr(threading.Thread, "start", asks)
    real_start(caller)
    caller.join(timeout=5)

    assert held == [False]
    inner.join(timeout=5)
