"""The reader and the close of the QA TUI driver, tested on a scripted pty and on real processes."""

from __future__ import annotations

import contextlib
import errno
import os
import queue
import signal
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
from tools.qa.drivers import tui

END = object()
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="the pty is a POSIX one")


class ScriptedPty:
    """A pty that returns the scripted reads in order; END is the end of the file."""

    pid = 4242

    def __init__(
        self,
        reads: list[Any],
        *,
        alive: bool = True,
        block_writes: bool = False,
        fail_writes: bool = False,
    ) -> None:
        self._fail_writes = fail_writes
        self._reads: queue.Queue[Any] = queue.Queue()
        for item in reads:
            self._reads.put(item)
        self.alive = alive
        self.written: list[Any] = []
        self.closed: list[bool] = []
        self.write_started = threading.Event()
        self.release = threading.Event()
        self._block_writes = block_writes

    def read(self, size: int) -> Any:
        item = self._reads.get(timeout=10)
        if item is END:
            raise EOFError
        return item

    def write(self, data: Any) -> int:
        self.write_started.set()
        if self._fail_writes:
            raise OSError(errno.EIO, "the program left the terminal")
        if self._block_writes:
            self.release.wait(10)
        self.written.append(data)
        return len(data)

    def isalive(self) -> bool:
        return self.alive

    def close(self, force: bool = False) -> None:
        self.closed.append(force)
        self._reads.put(END)


def _session(monkeypatch: pytest.MonkeyPatch, pty: ScriptedPty) -> tui.TuiSession:
    monkeypatch.setattr(tui, "PtyProcess", SimpleNamespace(spawn=lambda cmd, **_: pty))
    return tui.TuiSession(["program"], cols=40, rows=5)


def test_an_empty_read_from_a_live_program_does_not_end_the_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _session(monkeypatch, ScriptedPty(["", "late-text", END]))
    session.wait_for("late-text", timeout=5)


def test_an_empty_read_from_a_dead_program_ends_the_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _session(monkeypatch, ScriptedPty(["", "after"], alive=False))
    session._reader.join(5)
    assert session._reader.is_alive() is False
    assert "after" not in session.text()


def test_the_end_of_the_file_ends_the_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _session(monkeypatch, ScriptedPty(["text", END, "never-read"]))
    session._reader.join(5)
    assert session._reader.is_alive() is False
    assert "never-read" not in session.text()


def test_a_program_that_does_not_read_its_input_does_not_block_the_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pty = ScriptedPty(["\x1b[6n"], block_writes=True)
    session = _session(monkeypatch, pty)
    try:
        assert pty.write_started.wait(5), "the reply to the terminal query was never written"
        read = threading.Thread(target=session.text, daemon=True)
        read.start()
        read.join(3)
        assert read.is_alive() is False, "text() waits for the write of the reply"
    finally:
        pty.release.set()
        pty._reads.put(END)


def test_a_reply_that_cannot_be_written_is_dropped_and_the_reader_keeps_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pty = ScriptedPty(["\x1b[6n", "last text", END], fail_writes=True)
    session = _session(monkeypatch, pty)
    session.wait_for("last text", timeout=5)
    session._reader.join(5)
    assert session._reader.is_alive() is False


def test_close_on_windows_ends_the_tree_and_closes_the_process_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ended: list[int] = []
    monkeypatch.setattr(tui, "end_process_tree", ended.append)
    pty = ScriptedPty(["text"])
    session = _session(monkeypatch, pty)
    monkeypatch.setattr(tui.sys, "platform", "win32")
    session.close()
    session.close()
    assert ended == [4242]
    assert pty.closed == [True]
    assert session._reader.is_alive() is False


CLOSE_LIMIT_SECONDS = 2.0
CLOSE_HANG_SECONDS = 8.0
SLEEPER = "import time; time.sleep(300)"


def _close_within_limit(session: tui.TuiSession, monkeypatch: pytest.MonkeyPatch) -> float:
    """Close on a thread so a close that never returns fails the test, and return its time."""
    master_closes: list[int] = []
    original = tui._PosixPty.close_master

    def counted(self: tui._PosixPty) -> None:
        master_closes.append(self.fd)
        original(self)

    monkeypatch.setattr(tui._PosixPty, "close_master", counted)
    closer = threading.Thread(target=session.close, daemon=True)
    started = time.monotonic()
    closer.start()
    closer.join(CLOSE_HANG_SECONDS)
    assert closer.is_alive() is False, f"close() did not return in {CLOSE_HANG_SECONDS}s"
    elapsed = time.monotonic() - started
    assert elapsed < CLOSE_LIMIT_SECONDS, f"close() took {elapsed:.2f}s"
    assert session._reader.is_alive() is False
    assert len(master_closes) == 1, "the master closes once, after the reader ended"
    return elapsed


def _wait_pid_gone(pid: int, seconds: float = 3.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def _child_pid(session: tui.TuiSession) -> int:
    session.wait_for("child ", timeout=30)
    return int(session.text().split("child ")[1].split()[0])


@posix_only
def test_close_ends_a_child_of_the_program_that_holds_the_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = (
        "import subprocess, sys, time\n"
        f"c = subprocess.Popen([sys.executable, '-c', {SLEEPER!r}])\n"
        "print('child', c.pid, flush=True)\n"
        "time.sleep(300)\n"
    )
    session = tui.TuiSession([sys.executable, "-c", program])
    child = _child_pid(session)
    _close_within_limit(session, monkeypatch)
    assert _wait_pid_gone(child), "the child in the program group outlived close()"


@posix_only
def test_close_returns_when_a_child_in_its_own_session_holds_the_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = (
        "import subprocess, sys, time\n"
        f"c = subprocess.Popen([sys.executable, '-c', {SLEEPER!r}], start_new_session=True)\n"
        "print('child', c.pid, flush=True)\n"
        "time.sleep(300)\n"
    )
    session = tui.TuiSession([sys.executable, "-c", program])
    child = _child_pid(session)
    try:
        _close_within_limit(session, monkeypatch)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)


@posix_only
def test_close_kills_a_program_that_ignores_the_term_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = (
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        "time.sleep(300)\n"
    )
    session = tui.TuiSession([sys.executable, "-c", program])
    session.wait_for("ready", timeout=30)
    pid = session._proc.pid
    elapsed = _close_within_limit(session, monkeypatch)
    assert elapsed >= tui._TERM_GRACE_SECONDS
    assert session.is_alive() is False
    assert _wait_pid_gone(pid)


@posix_only
def test_text_written_on_the_term_signal_stays_on_the_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = (
        "import signal, sys, time\n"
        "def bye(*_):\n"
        "    sys.stdout.write('last words\\n'); sys.stdout.flush(); sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, bye)\n"
        "print('ready', flush=True)\n"
        "time.sleep(300)\n"
    )
    session = tui.TuiSession([sys.executable, "-c", program])
    session.wait_for("ready", timeout=30)
    _close_within_limit(session, monkeypatch)
    assert "last words" in session.text()


@posix_only
def test_close_returns_for_a_program_that_floods_queries_and_reads_no_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = (
        "import sys, time, tty\n"
        "tty.setraw(0)\n"
        "sys.stdout.write('\\x1b[6n' * 20000 + 'MARK\\n'); sys.stdout.flush()\n"
        "time.sleep(300)\n"
    )
    session = tui.TuiSession([sys.executable, "-c", program])
    session.wait_for("MARK", timeout=15)
    _close_within_limit(session, monkeypatch)
    assert "MARK" in session.text()


@posix_only
def test_the_posix_pty_raises_the_end_of_the_file_for_an_empty_read() -> None:
    read_end, write_end = os.pipe()
    os.close(write_end)
    no_process: Any = None
    pty = tui._PosixPty(read_end, no_process)
    try:
        with pytest.raises(EOFError, match="closed the terminal"):
            pty.read(10)
    finally:
        pty.close_master()
