"""The reader and the close of the QA TUI driver, tested on a scripted pty and on real processes."""

from __future__ import annotations

import os
import queue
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

    def __init__(self, reads: list[Any], *, alive: bool = True, block_writes: bool = False) -> None:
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


@posix_only
def test_close_ends_a_child_of_the_program_that_holds_the_terminal() -> None:
    program = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])\n"
        "print('spawned', flush=True)\n"
        "time.sleep(300)\n"
    )
    session = tui.TuiSession([sys.executable, "-c", program])
    session.wait_for("spawned", timeout=30)
    started = time.monotonic()
    session.close()
    assert time.monotonic() - started < 3
    assert session._reader.is_alive() is False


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
