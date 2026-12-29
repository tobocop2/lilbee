"""Signal setup for test child processes started under a nohup launch, and Ctrl+C from a run."""

from __future__ import annotations

import contextlib
import os
import signal
import socket
import time
from collections.abc import Callable, Iterator

from lilbee.runtime.cancellation import CancelSignal

# Seconds a press from a run's thread gets to reach the main thread's handler.
_PRESS_TAKEN_S = 5.0


def press_ctrl_c_in_a_run(cancel: CancelSignal | None = None) -> None:
    """Press Ctrl+C from inside a cancellable run, as a terminal does.

    The run's loop thread blocks SIGINT, so the press goes to the process and the
    main thread's handler takes it. On Windows ``os.kill`` ends the process, so the
    press is a ``raise_signal`` on the run's thread, and its wakeup reaches the main
    thread as a console press does.
    With *cancel*, return once the press set it.
    """
    if os.name == "posix":
        os.kill(os.getpid(), signal.SIGINT)
    else:
        signal.raise_signal(signal.SIGINT)
    if cancel is None:
        return
    deadline = time.monotonic() + _PRESS_TAKEN_S
    while not cancel.is_set():
        assert time.monotonic() < deadline, "the Ctrl+C did not reach the main thread"
        time.sleep(0.001)


def child_preexec(then: Callable[[], None] | None = None) -> Callable[[], None] | None:
    """Return a ``preexec_fn`` that gives the child the default SIGHUP and SIGINT, then runs *then*.

    A nohup launch leaves SIGHUP ignored, a background job leaves SIGINT ignored,
    and a child inherits both. Windows has no ``preexec_fn``, so the result there
    is *then* alone.
    """
    if os.name != "posix":
        return then

    def setup() -> None:
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        if then is not None:
            then()

    return setup


# A new file takes the lowest free number, so it reaches a high one only when all below are taken.
# The ceiling keeps the descriptor table small where the process limit is very high.
_FD_CEILING = 10_000


class SavedWakeup:
    """The process signal wakeup, set to a descriptor that a test then kills."""

    def __init__(self, fd: int, sock: socket.socket) -> None:
        self.fd = fd
        self._sock = sock

    def close(self) -> None:
        """Close the descriptor; Python refuses to set it again."""
        os.close(self.fd)

    def block(self) -> None:
        """Make the descriptor blocking; Python refuses to set a blocking one."""
        self._sock.setblocking(True)


@contextlib.contextmanager
def saved_wakeup() -> Iterator[SavedWakeup]:
    """Set a non-blocking socket as the process wakeup; give back what the test found.

    The descriptor takes a number far above those in use, so a close leaves it closed
    instead of handing it to the next file the process opens.
    """
    import fcntl  # POSIX only; the callers skip on Windows
    import resource  # POSIX only

    found = signal.set_wakeup_fd(-1)
    sock, other = socket.socketpair()
    sock.setblocking(False)
    limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    fd = fcntl.fcntl(sock.fileno(), fcntl.F_DUPFD, min(limit, _FD_CEILING) - 1)
    try:
        signal.set_wakeup_fd(fd)
        yield SavedWakeup(fd, sock)
    finally:
        signal.set_wakeup_fd(-1)
        with contextlib.suppress(OSError):
            os.close(fd)  # the test may have closed it
        sock.close()
        other.close()
        with contextlib.suppress(OSError, ValueError):
            signal.set_wakeup_fd(found)  # the one found may be closed by now
