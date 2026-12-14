"""Cross-platform TUI driver: PTY (pywinpty / pty.openpty + subprocess) + pyte Screen.

Streaming-output assertions go to the SSE layer, not pyte. This driver asserts
on visible state at stable points (e.g. after a chat round-trip completes).

POSIX backend: pty.openpty() for the master/slave pair, then subprocess.Popen
with the slave as stdin/stdout/stderr and start_new_session=True. subprocess
uses os.posix_spawn() when conditions are right (Python 3.11+, no preexec_fn,
default close_fds), which avoids the multi-threaded fork issue that
ptyprocess and pty.fork() exhibit. Lets pytest-xdist + threaded MCP/HTTP
fixtures coexist with TuiSession spawns without the deadlock risk.

Windows backend: pywinpty (ConPTY). Single-threaded fork is not a concern
on Windows; pywinpty uses CreateProcess under the hood.
"""

from __future__ import annotations

import contextlib
import logging
import os
import select
import signal
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from types import TracebackType
from typing import Self

import pyte

# Posix-only stdlib modules. Windows takes the pywinpty branch below and
# never touches these; importing them at module top breaks `import drivers.tui`
# on the Windows lane.
if sys.platform != "win32":
    import fcntl
    import pty
    import termios

_DEFAULT_COLS = 120
_DEFAULT_ROWS = 40
_READ_CHUNK_BYTES = 65536
_DEFAULT_POLL_INTERVAL = 0.2
_TERM_GRACE_SECONDS = 1.0
_JOIN_TIMEOUT_SECONDS = 5.0
_READ_POLL_SECONDS = 0.05

LOG = logging.getLogger(__name__)


class ScreenModelFailure(AssertionError):
    """The screen model rejected the program output, so the screen is no longer trustworthy."""


class ConsoleScreen(pyte.Screen):
    """A screen that answers terminal queries and takes the private margins sequence as a no-op."""

    def __init__(self, columns: int, lines: int, reply: Callable[[str], None]) -> None:
        super().__init__(columns, lines)
        self._reply = reply

    def write_process_input(self, data: str) -> None:
        # A program that asks the terminal a question (cursor position) waits for the answer.
        self._reply(data)

    def set_margins(self, *args: int, private: bool = False) -> None:
        # CSI ? Pm r restores private modes; the model has no mode to restore.
        if not private:
            super().set_margins(*args)


def end_process_tree(pid: int) -> None:
    """End a Windows process and every child of it; a ConPTY program may hold children."""
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, check=False)


class _PosixPty:
    """POSIX PTY child via subprocess.Popen + pty.openpty().

    Avoids os.forkpty() so we don't trip the Python 3.14 multi-threaded
    DeprecationWarning and the underlying deadlock risk. subprocess.Popen
    uses posix_spawn() under the hood on Python 3.11+ when no preexec_fn
    is set and close_fds defaults to True.

    Mirrors enough of pywinpty.PtyProcess for the TuiSession code below
    to use a single API: classmethod spawn(), write(bytes), read(int),
    pid attribute, fd attribute, isalive(), terminate().
    """

    def __init__(self, master_fd: int, proc: subprocess.Popen[bytes]) -> None:
        self._master_fd = master_fd
        self._proc = proc

    @classmethod
    def spawn(
        cls,
        cmd: list[str],
        *,
        dimensions: tuple[int, int] = (_DEFAULT_ROWS, _DEFAULT_COLS),
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
    ) -> _PosixPty:
        rows, cols = dimensions
        master_fd, slave_fd = pty.openpty()
        try:
            fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
            popen_env = dict(env) if env is not None else None
            proc = subprocess.Popen(
                cmd,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                start_new_session=True,
                close_fds=True,
                env=popen_env,
                cwd=cwd,
            )
        except BaseException:
            os.close(master_fd)
            os.close(slave_fd)
            raise
        os.close(slave_fd)
        # A program that never reads its input must not block a reply write of the reader.
        os.set_blocking(master_fd, False)
        return cls(master_fd, proc)

    @property
    def pid(self) -> int:
        return self._proc.pid

    @property
    def fd(self) -> int:
        return self._master_fd

    def write(self, data: bytes) -> int:
        return os.write(self._master_fd, data)

    def wait_readable(self, timeout: float) -> bool:
        """Return True when the master has output or the end of the file to read."""
        ready, _, _ = select.select([self._master_fd], [], [], timeout)
        return bool(ready)

    def read(self, size: int) -> bytes:
        data = os.read(self._master_fd, size)
        if not data:
            raise EOFError("the program closed the terminal")
        return data

    def isalive(self) -> bool:
        return self._proc.poll() is None

    def terminate(self, force: bool = False) -> None:
        with contextlib.suppress(ProcessLookupError, OSError):
            self._proc.terminate()
        if not force:
            return
        try:
            self._proc.wait(timeout=_TERM_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, OSError):
                self._proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                self._proc.wait(timeout=_TERM_GRACE_SECONDS)

    def close_master(self) -> None:
        with contextlib.suppress(OSError):
            os.close(self._master_fd)


if sys.platform == "win32":
    # `winpty` is a Windows-only dep and not on the import path of mypy
    # runs on POSIX hosts; `import-not-found` is the correct silence here.
    from winpty import PtyProcess  # type: ignore[import-not-found]
else:
    # The two backends share the same `pid`/`fd`/`write`/`read`/`isalive`/
    # `terminate` shape that `TuiSession` uses, but mypy can't model the
    # platform-conditional binding as a type alias without a Protocol the
    # winpty stub doesn't satisfy. Live with the assignment-misc silence.
    PtyProcess = _PosixPty  # type: ignore[misc,assignment]


def _is_pid_alive(pid: int) -> bool:
    """Non-blocking POSIX liveness via WNOHANG waitpid + kill(0)."""
    try:
        wpid, _ = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return False
    if wpid == pid:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OSError):
        return False
    return True


def _reap(pid: int) -> bool:
    """Wait up to the grace time for the child to end; True once it is reaped."""
    deadline = time.monotonic() + _TERM_GRACE_SECONDS
    while time.monotonic() < deadline:
        try:
            wpid, _ = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            return True
        if wpid == pid:
            return True
        time.sleep(0.1)
    return False


def _end_group(pid: int) -> None:
    """Send SIGTERM to the program group, wait the grace time, then SIGKILL and reap."""
    # The program leads its own session, so its process group holds every process on the pty.
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(pid, signal.SIGTERM)
    reaped = _reap(pid)
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(pid, signal.SIGKILL)
    if not reaped:
        with contextlib.suppress(ChildProcessError, OSError):
            os.waitpid(pid, 0)


def _proc_isalive(proc: PtyProcess) -> bool:
    """Wrap ``proc.isalive()`` with the OSError/ValueError swallow that
    pywinpty occasionally raises mid-teardown (the underlying ConPTY
    socket can be closed before isalive's poll lands)."""
    try:
        return bool(proc.isalive())
    except (OSError, ValueError):
        return False


class TuiSession:
    """Drive a TUI binary in a real PTY and assert against the rendered text grid."""

    def __init__(
        self,
        cmd: list[str],
        *,
        cols: int = _DEFAULT_COLS,
        rows: int = _DEFAULT_ROWS,
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
    ) -> None:
        self._replies: list[str] = []
        self._screen = ConsoleScreen(cols, rows, self._replies.append)
        self._stream = pyte.ByteStream()
        self._stream.attach(self._screen)
        self._lock = threading.Lock()
        self._failure: Exception | None = None
        self._closed = False
        self._stop = threading.Event()
        self._proc = PtyProcess.spawn(
            cmd,
            dimensions=(rows, cols),
            env=dict(env) if env is not None else None,
            cwd=str(cwd) if cwd is not None else None,
        )
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _write(self, text: str) -> None:
        # pywinpty writes str; the POSIX backend writes bytes.
        if sys.platform == "win32":
            self._proc.write(text)
        else:
            self._proc.write(text.encode())

    def send(self, keys: str) -> None:
        """Write keys to the PTY input. Use '\\r' to submit a line."""
        self._write(keys)

    def _nothing_to_read(self) -> bool:
        """Wait one poll on a POSIX master; True when it holds no output."""
        proc = self._proc
        return isinstance(proc, _PosixPty) and not proc.wait_readable(_READ_POLL_SECONDS)

    def _read(self) -> None:
        """Feed the program output to the screen until the program ends or the model fails."""
        while True:
            if self._nothing_to_read():
                # Nothing is left to read: stop if close() asked, else wait again.
                if self._stop.is_set():
                    return
                continue
            try:
                chunk = self._proc.read(_READ_CHUNK_BYTES)
            except BlockingIOError:
                continue
            except (EOFError, OSError):
                return
            if not chunk:
                # An empty read is not the end of the file: the pty raises EOFError at the end.
                if not _proc_isalive(self._proc):
                    return
                continue
            payload = chunk if isinstance(chunk, bytes) else chunk.encode("utf-8", "replace")
            try:
                with self._lock:
                    self._stream.feed(payload)
                    replies = list(self._replies)
                    self._replies.clear()
            except Exception as error:  # the screen model rejected the output; the run must fail
                LOG.exception("the screen model failed on the program output")
                self._failure = error
                return
            for reply in replies:
                # The replies go out after the lock is free. A program that left the terminal
                # or does not read its input cannot take one: the reply is dropped.
                with contextlib.suppress(OSError):
                    self._write(reply)

    def _check(self) -> None:
        if self._failure is not None:
            raise ScreenModelFailure(
                f"the screen model failed on the program output: {self._failure!r}"
            )

    def text(self) -> str:
        """Return the visible rows, each without trailing spaces, trailing blank rows dropped."""
        rows = [row.rstrip() for row in self.visible()]
        while rows and not rows[-1]:
            rows.pop()
        return "\n".join(rows)

    def visible(self) -> list[str]:
        """Return only the currently-visible rows."""
        self._check()
        with self._lock:
            return list(self._screen.display)

    def cursor(self) -> tuple[int, int]:
        """Return (row, col) of the cursor on the visible screen."""
        self._check()
        with self._lock:
            return self._screen.cursor.y, self._screen.cursor.x

    def wait_for(
        self,
        needle: str,
        *,
        timeout: float = 30.0,
        poll: float = _DEFAULT_POLL_INTERVAL,
        case_sensitive: bool = False,
    ) -> None:
        deadline = time.monotonic() + timeout
        match = needle if case_sensitive else needle.lower()
        while time.monotonic() < deadline:
            haystack = self.text() if case_sensitive else self.text().lower()
            if match in haystack:
                return
            time.sleep(poll)
        raise AssertionError(
            f"timeout waiting for {needle!r} after {timeout:.1f}s. visible:\n"
            + "\n".join(self.visible())
        )

    def screenshot(self, path: Path) -> None:
        path.write_text(self.text(), encoding="utf-8")

    def is_alive(self) -> bool:
        """Non-blocking liveness check."""
        if sys.platform == "win32":
            return _proc_isalive(self._proc)
        return _is_pid_alive(self._proc.pid)

    def close(self) -> None:
        """End the program and its children, stop the reader and release the PTY; safe to repeat."""
        if self._closed:
            return
        self._closed = True
        if sys.platform == "win32":
            if self.is_alive():
                end_process_tree(self._proc.pid)
            with contextlib.suppress(Exception):
                # close() also closes the two sockets of the process object; terminate() does not.
                self._proc.close(force=True)
            self._reader.join(_JOIN_TIMEOUT_SECONDS)
            return
        _end_group(self._proc.pid)
        # The reader returns once the master has nothing left; the master closes after it.
        self._stop.set()
        self._reader.join(_JOIN_TIMEOUT_SECONDS)
        if not self._reader.is_alive() and isinstance(self._proc, _PosixPty):
            self._proc.close_master()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
