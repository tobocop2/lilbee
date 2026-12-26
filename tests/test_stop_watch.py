"""The watch takes each stop signal and the loss of the terminal, and counts the limit."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator

import pytest

from lilbee.runtime import stop_watch
from lilbee.runtime.asyncio_loop import saved_wakeup_fd
from lilbee.runtime.stop_watch import StopActions, StopWatch

_LONG_S = 60.0
_POSIX = pytest.mark.skipif(sys.platform == "win32", reason="Windows has no pseudo-terminal")


@pytest.fixture(autouse=True)
def _terminate_handler() -> Iterator[None]:
    """Give the process back the terminate handler and the wakeup that the test found."""
    handler = signal.getsignal(signal.SIGTERM)
    wakeup = saved_wakeup_fd()
    yield
    signal.signal(signal.SIGTERM, handler)
    signal.set_wakeup_fd(wakeup)


@pytest.fixture
def loop() -> Iterator[asyncio.AbstractEventLoop]:
    made = asyncio.new_event_loop()
    yield made
    made.close()


class _Events:
    """Records what the watch reports."""

    def __init__(self) -> None:
        self.seen: list[object] = []
        self.actions = StopActions(
            record=self.seen.append,
            lose_terminal=lambda: self.seen.append("lost"),
            raise_exit=lambda: None,
            end_process=lambda: self.seen.append("end"),
        )

    def until(self, *wanted: object) -> bool:
        """Whether exactly *wanted* was reported, within some seconds."""
        return _until(lambda: self.seen == list(wanted))


def _until(condition: Callable[[], bool], seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


def _watch(
    loop: asyncio.AbstractEventLoop,
    events: _Events,
    limit_s: float = _LONG_S,
    terminal: int | None = None,
) -> StopWatch:
    return StopWatch(loop, (signal.SIGTERM,), events.actions, limit_s, terminal)


def _threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name == "stop-watch"]


def test_a_signal_is_recorded_while_the_main_thread_waits(loop):
    events = _Events()
    watch = _watch(loop, events)

    with watch.running():
        signal.raise_signal(signal.SIGTERM)
        assert events.until(signal.SIGTERM)
    watch.cancel()

    assert events.seen == [signal.SIGTERM]
    assert _threads() == []


def test_a_signal_is_recorded_when_no_python_handler_runs(loop, monkeypatch):
    """The byte that the C handler writes is enough: a blocked main thread runs no handler."""
    events = _Events()
    watch = _watch(loop, events)
    monkeypatch.setattr(watch, "_handle", lambda signum, frame: None)

    with watch.running():
        signal.raise_signal(signal.SIGTERM)
        assert events.until(signal.SIGTERM)
    watch.cancel()


def test_each_of_two_signals_is_recorded(loop):
    events = _Events()
    watch = _watch(loop, events)

    with watch.running():
        signal.raise_signal(signal.SIGTERM)
        signal.raise_signal(signal.SIGTERM)
    watch.cancel()

    assert events.seen == [signal.SIGTERM, signal.SIGTERM]


def test_a_signal_at_the_end_of_the_block_is_recorded_before_the_block_ends(loop):
    events = _Events()
    watch = _watch(loop, events)

    with watch.running():
        signal.raise_signal(signal.SIGTERM)

    assert events.seen == [signal.SIGTERM]
    watch.cancel()


def test_a_signal_before_the_wakeup_is_set_is_recorded(loop, monkeypatch):
    """The watch's handler is in place and the wakeup is not, so Python writes no byte."""
    events = _Events()
    watch = _watch(loop, events)
    set_wakeup_fd = signal.set_wakeup_fd
    own = watch._writer.fileno()

    def signal_first(fd: int) -> int:
        if fd == own:
            signal.raise_signal(signal.SIGTERM)
        return set_wakeup_fd(fd)

    monkeypatch.setattr(signal, "set_wakeup_fd", signal_first)

    with watch.running():
        assert events.until(signal.SIGTERM)
    watch.cancel()


def test_a_signal_after_the_wakeup_is_given_back_is_recorded(loop, monkeypatch):
    """The watch's handler is still in place, so the signal reaches neither side otherwise."""
    events = _Events()
    watch = _watch(loop, events)
    restore = stop_watch.restore_wakeup_fd

    def signal_after(fd: int) -> None:
        restore(fd)
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(stop_watch, "restore_wakeup_fd", signal_after)

    with watch.running():
        pass

    assert events.seen == [signal.SIGTERM]
    watch.cancel()


def test_the_handler_and_the_wakeup_return_after_the_block(loop):
    before = signal.getsignal(signal.SIGTERM), saved_wakeup_fd()
    watch = _watch(loop, _Events())

    with watch.running():
        handler, wakeup = signal.getsignal(signal.SIGTERM), saved_wakeup_fd()

    assert handler == watch._handle
    assert wakeup not in (before[1], -1)
    assert (signal.getsignal(signal.SIGTERM), saved_wakeup_fd()) == before
    assert _threads() == []


def test_a_signal_of_another_owner_wakes_the_loop_and_starts_no_stop(loop):
    """Its Python handler runs on the main thread, which can sleep in the loop."""
    events = _Events()
    woken = threading.Event()
    loop.call_soon_threadsafe = lambda callback: woken.set()
    watch = _watch(loop, events)
    previous = signal.signal(signal.SIGINT, lambda signum, frame: None)

    try:
        with watch.running():
            assert woken.wait(5)  # the wake of the start
            woken.clear()
            signal.raise_signal(signal.SIGINT)
            assert woken.wait(5)
    finally:
        signal.signal(signal.SIGINT, previous)

    assert events.seen == []
    assert _threads() == []


def test_a_signal_with_a_closed_loop_is_still_recorded(loop):
    loop.close()
    events = _Events()
    watch = _watch(loop, events)

    with watch.running():
        signal.raise_signal(signal.SIGTERM)
        assert events.until(signal.SIGTERM)
        signal.raise_signal(signal.SIGTERM)
        assert events.until(signal.SIGTERM, signal.SIGTERM)
    watch.cancel()


def test_the_limit_ends_the_process_during_the_block(loop):
    events = _Events()
    watch = _watch(loop, events, limit_s=0.2)

    with watch.running():
        signal.raise_signal(signal.SIGTERM)
        assert events.until(signal.SIGTERM, "end")


def test_the_limit_ends_the_process_after_the_block(loop):
    events = _Events()
    watch = _watch(loop, events, limit_s=0.3)

    with watch.running():
        signal.raise_signal(signal.SIGTERM)

    assert events.seen == [signal.SIGTERM]
    assert events.until(signal.SIGTERM, "end")


def test_a_second_signal_does_not_start_the_limit_again(loop):
    events = _Events()
    watch = _watch(loop, events, limit_s=2.0)

    with watch.running():
        started = time.monotonic()
        signal.raise_signal(signal.SIGTERM)
        time.sleep(1.5)
        signal.raise_signal(signal.SIGTERM)
        assert events.until(signal.SIGTERM, signal.SIGTERM, "end")
        waited = time.monotonic() - started

    # A limit that starts again ends after 3.5 seconds.
    assert 1.9 < waited < 3.4


def test_a_cancel_ends_a_limit_that_counts(loop):
    events = _Events()
    watch = _watch(loop, events, limit_s=0.5)

    with watch.running():
        signal.raise_signal(signal.SIGTERM)
    watch.cancel()

    assert _threads() == []
    assert not _until(lambda: "end" in events.seen, 0.7)


@pytest.fixture
def terminal() -> Iterator[tuple[int, int]]:
    """The two descriptors of a pseudo-terminal; a test may close the first."""
    master, slave = os.openpty()
    yield master, slave
    os.close(slave)


@_POSIX
def test_a_closed_terminal_is_lost_once(loop, terminal):
    master, slave = terminal
    events = _Events()
    watch = _watch(loop, events, terminal=slave)

    with watch.running():
        os.close(master)
        assert events.until("lost")
        signal.raise_signal(signal.SIGTERM)
        assert events.until("lost", signal.SIGTERM)
    watch.cancel()


@_POSIX
def test_a_terminal_lost_after_a_signal_starts_no_second_stop(loop, terminal):
    master, slave = terminal
    events = _Events()
    watch = _watch(loop, events, terminal=slave)

    with watch.running():
        signal.raise_signal(signal.SIGTERM)
        assert events.until(signal.SIGTERM)
        os.close(master)
        assert not _until(lambda: "lost" in events.seen, 0.3)
    watch.cancel()


@_POSIX
def test_input_that_nobody_reads_is_no_loss_and_does_not_hide_one(loop, terminal):
    master, slave = terminal
    events = _Events()
    watch = _watch(loop, events, terminal=slave)

    with watch.running():
        os.write(master, b"typed\n")
        assert not _until(lambda: bool(events.seen), 0.3)
        os.close(master)
        assert events.until("lost")
    watch.cancel()


@_POSIX
def test_the_watch_follows_a_descriptor_that_moves_to_another_terminal(loop, terminal):
    """A tool can move a running program: the old terminal then closes and the new one is open."""
    master, slave = terminal
    new_master, new_slave = os.openpty()
    events = _Events()
    watch = _watch(loop, events, terminal=slave)

    with watch.running():
        os.dup2(new_slave, slave)
        os.close(new_slave)
        os.close(master)
        assert not _until(lambda: bool(events.seen), 0.3)
        os.close(new_master)
        assert events.until("lost")
    watch.cancel()


@_POSIX
def test_a_closed_descriptor_is_no_loss(loop):
    master, slave = os.openpty()
    events = _Events()
    watch = _watch(loop, events, terminal=slave)

    with watch.running():
        os.close(slave)
        os.close(master)
        assert not _until(lambda: bool(events.seen), 0.3)

    assert _threads() == []


@_POSIX
def test_a_watch_closes_the_descriptors_that_it_opened(loop, terminal):
    master, slave = terminal
    before = sorted(os.listdir("/dev/fd"))

    with _watch(loop, _Events(), terminal=slave).running():
        during = sorted(os.listdir("/dev/fd"))

    assert len(during) > len(before)
    assert sorted(os.listdir("/dev/fd")) == before
    os.close(master)
