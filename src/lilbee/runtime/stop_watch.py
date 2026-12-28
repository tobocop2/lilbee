"""A thread that sees each stop signal and the loss of the terminal, and limits the stop."""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import select
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterator
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass
from functools import partial

from lilbee.runtime.asyncio_loop import restore_wakeup_fd, saved_wakeup_fd, start_thread

log = logging.getLogger(__name__)

_READ_BYTES = 4096
# No signal has the number 0, so this byte only wakes the thread.
_WAKE = b"\0"


@dataclass(frozen=True)
class StopActions:
    """What the owner of a stop does at each event of its watch."""

    record: Callable[[int], None]
    """Start the stop for a signal, or join it. Runs on the watch's thread."""
    lose_terminal: Callable[[], None]
    """Start the stop for a lost terminal. Runs on the watch's thread."""
    raise_exit: Callable[[], None]
    """Raise the exit that is due, if any. Runs as a callback of the loop."""
    end_process: Callable[[], None]
    """End the process at the limit. Runs on the watch's thread."""


class _SocketEvents:
    """Waits for the wakeup socket alone."""

    def __init__(self, reader: socket.socket, terminal: int | None = None) -> None:
        del terminal
        self._reader = reader

    def wait(self, timeout: float | None) -> bool:
        """Wait for the socket; no terminal is watched, so none is lost."""
        self._reader.settimeout(timeout)
        try:
            with suppress(TimeoutError):
                self._reader.recv(1, socket.MSG_PEEK)
        finally:
            self._reader.setblocking(False)
        return False

    def close(self) -> None:
        """Nothing to close: the socket has its own owner."""


if sys.platform == "win32":  # pragma: windows only - the Windows CI lanes measure it
    # Windows sends a close event for a lost console.
    _Events = _SocketEvents

else:  # pragma: posix only - Windows takes the branch above

    class _PollHangups:
        """Reports hung up descriptors through poll."""

        def __init__(self) -> None:
            self._poll = select.poll()
            self._terminals: set[int] = set()

        def add_reader(self, fd: int) -> None:
            """Wake a wait while *fd* has input or is hung up."""
            self._poll.register(fd, select.POLLIN)

        def add_terminal(self, fd: int) -> None:
            """Wake a wait when *fd* is hung up; its input wakes none."""
            self._poll.register(fd, select.POLLHUP)
            self._terminals.add(fd)

        def remove(self, fd: int) -> None:
            """Stop the watch of *fd*."""
            self._terminals.discard(fd)
            self._poll.unregister(fd)

        def wait(self, timeout: float | None) -> set[int]:
            """Wait for an event; return the hung up descriptors."""
            hung_up = set()
            for fd, event in self._poll.poll(None if timeout is None else timeout * 1000):
                if event & select.POLLHUP:
                    hung_up.add(fd)
                elif fd in self._terminals:
                    # An error alone is no hangup, and it would wake each later wait at once.
                    self.remove(fd)
            return hung_up

        def close(self) -> None:
            """Nothing to close: a poll object holds no descriptor."""

    if sys.platform == "darwin":  # pragma: no cover - macOS alone runs it

        class _KqueueHangups:
            """Reports descriptors at end of file through a kqueue."""

            def __init__(self) -> None:
                self._queue = select.kqueue()

            def add_reader(self, fd: int) -> None:
                """Wake a wait while *fd* has input or is at end of file."""
                self._add(fd, select.KQ_EV_ADD)

            def add_terminal(self, fd: int) -> None:
                """Wake a wait when *fd* changes; input that nobody reads wakes it once."""
                self._add(fd, select.KQ_EV_ADD | select.KQ_EV_CLEAR)

            def _add(self, fd: int, flags: int) -> None:
                self._queue.control([select.kevent(fd, select.KQ_FILTER_READ, flags)], 0)

            def remove(self, fd: int) -> None:
                """Stop the watch of *fd*."""
                change = select.kevent(fd, select.KQ_FILTER_READ, select.KQ_EV_DELETE)
                self._queue.control([change], 0)

            def wait(self, timeout: float | None) -> set[int]:
                """Wait for an event; return the descriptors at end of file."""
                events = self._queue.control(None, 2, timeout)
                return {event.ident for event in events if event.flags & select.KQ_EV_EOF}

            def close(self) -> None:
                """Close the kqueue."""
                self._queue.close()

        _Hangups = _KqueueHangups
    else:  # pragma: no cover - macOS takes the branch above
        _Hangups = _PollHangups

    def _is_hung_up(fd: int) -> bool:
        """Whether *fd* is hung up now; raises OSError when the look itself fails."""
        with closing(_Hangups()) as hangups:
            hangups.add_terminal(fd)
            return fd in hangups.wait(0)

    class _Events:
        """Waits for the wakeup socket and for the hangup of a terminal."""

        def __init__(self, reader: socket.socket, terminal: int | None) -> None:
            self._hangups = _Hangups()
            self._hangups.add_reader(reader.fileno())
            self._terminal = terminal
            self._copy: int | None = None
            self._watch_terminal()

        def _watch_terminal(self) -> None:
            """Watch a private copy, which outlives a close of the terminal's own descriptor."""
            if self._terminal is None:
                return
            with suppress(OSError):
                self._copy = os.dup(self._terminal)
                self._hangups.add_terminal(self._copy)

        def wait(self, timeout: float | None) -> bool:
            """Wait for the socket or the terminal; True when the terminal is lost."""
            hung_up = self._hangups.wait(timeout)
            if self._terminal is None or self._copy not in hung_up:
                return False
            self._drop_copy()
            try:
                if _is_hung_up(self._terminal):
                    return True
            except OSError as error:
                # macOS revokes the terminal of a session leader that ends: the look finds none.
                # Another error proves no loss, and a new watch could wake each wait at once.
                return error.errno == errno.ENOENT
            # The descriptor names another terminal now, so the watch follows it.
            self._watch_terminal()
            return False

        def _drop_copy(self) -> None:
            if self._copy is not None:
                with suppress(OSError, KeyError):
                    self._hangups.remove(self._copy)
                os.close(self._copy)
                self._copy = None

        def close(self) -> None:
            """Close the private copy and the watch."""
            self._drop_copy()
            self._hangups.close()


class StopWatch:
    """One thread that takes the stop signals of a loop, watches a terminal and counts the limit.

    Python writes the number of each signal to the wakeup socket on whatever thread the
    kernel chose, so no signal waits for the main thread. The end of the socket ends the
    watch, after every signal written before it. A limit that counts outlives the watch.
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        signals: Collection[signal.Signals],
        actions: StopActions,
        limit_s: float,
        terminal: int | None = None,
    ) -> None:
        self._loop = loop
        self._signals = signals
        self._actions = actions
        self._limit_s = limit_s
        self._handled: int | None = None
        self._missed: int | None = None
        self._deadline: float | None = None
        self._ended = threading.Event()
        self._cancelled = threading.Event()
        self._reader, self._writer = socket.socketpair()
        self._reader.setblocking(False)
        self._writer.setblocking(False)
        self._events: _Events | _SocketEvents = _Events(self._reader, terminal)
        self._thread = threading.Thread(target=self._run, name="stop-watch", daemon=True)

    @contextmanager
    def running(self) -> Iterator[None]:
        """Take the signals while the block runs, on the main thread; then give them back."""
        with ExitStack() as undo:
            # Set before the start: an exit can leave from either side of it.
            undo.callback(self._end)
            start_thread(self._thread)
            woken_by = saved_wakeup_fd()
            for sig in self._signals:
                undo.callback(signal.signal, sig, signal.getsignal(sig))
                signal.signal(sig, self._handle)
            undo.callback(restore_wakeup_fd, woken_by)
            signal.set_wakeup_fd(self._writer.fileno())
            # A signal before the line above wrote no byte, so the thread takes it from here.
            self._missed = self._handled
            with suppress(BlockingIOError):
                self._writer.send(_WAKE)
            yield

    def cancel(self) -> None:
        """End the watch and a limit that counts."""
        self._cancelled.set()
        self._writer.close()
        self._thread.join()

    def _end(self) -> None:
        """End the watch after the signals already written; a limit that counts goes on."""
        self._writer.close()
        if self._thread.ident is None:  # it never started, so it never sets the event
            return
        self._ended.wait()
        if self._deadline is None:
            self._thread.join()

    def _handle(self, signum: int, frame: object) -> None:
        """Keep the first signal: one that comes while the wakeup changes writes no byte."""
        del frame
        if self._handled is None:
            self._handled = signum

    def _run(self) -> None:
        try:
            self._take_events()
        except Exception as fault:
            self._go_on_after(fault)
        finally:
            self._ended.set()
        left = self._seconds_left()
        if left is not None and not self._cancelled.wait(left):
            self._actions.end_process()
        self._events.close()
        self._reader.close()

    def _go_on_after(self, fault: Exception) -> None:
        """Take the signals from the socket alone; a second fault starts the limit."""
        # This thread writes no log: a full stderr would hold it.
        with suppress(RuntimeError):
            self._loop.call_soon_threadsafe(
                partial(log.error, "The watch of the terminal failed", exc_info=fault)
            )
        with suppress(OSError):
            self._events.close()
        self._events = _SocketEvents(self._reader)
        try:
            self._take_events()
        except Exception:
            self._start_limit()

    def _seconds_left(self) -> float | None:
        """Seconds to the limit, at least 0; None when no stop has begun."""
        if self._deadline is None:
            return None
        return max(0.0, self._deadline - time.monotonic())

    def _take_events(self) -> None:
        """Take each signal and the loss of the terminal until the watch ends or the limit is up."""
        while (left := self._seconds_left()) != 0:
            lost = self._events.wait(left)
            written = self._read()
            for signum in written or b"":
                if signum in self._signals:
                    self._stop_for(signum)
            if written and _WAKE in written:
                self._take_missed(self._missed)
            if written == b"":
                # A signal after the wakeup went back wrote no byte; every other byte is read now.
                self._take_missed(self._handled)
            if lost and self._deadline is None:  # pragma: posix only - no terminal on Windows
                self._start_limit()
                self._actions.lose_terminal()
            if written == b"":
                return
            # The loop can sleep through a signal that another thread took: wake it for each.
            with suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._actions.raise_exit)

    def _read(self) -> bytes | None:
        """The bytes that wait in the socket: none at its end, None when it is only empty."""
        try:
            return self._reader.recv(_READ_BYTES)
        except BlockingIOError:
            return None

    def _take_missed(self, signum: int | None) -> None:
        """Take a signal that wrote no byte, unless a stop began: a byte came before it then."""
        if signum is not None and self._deadline is None:
            self._stop_for(signum)

    def _stop_for(self, signum: int) -> None:
        """Start the limit first, so that it counts even if the stop itself fails."""
        self._start_limit()
        self._actions.record(signum)

    def _start_limit(self) -> None:
        """Start the count of the limit; a later event does not start it again."""
        if self._deadline is None:
            self._deadline = time.monotonic() + self._limit_s
