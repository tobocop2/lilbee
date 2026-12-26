"""lilbee ends when its terminal disappears, and after a signal that any thread took."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from conftest import clean_env

if sys.platform == "win32":
    pytest.skip("Windows has no pseudo-terminal of this kind", allow_module_level=True)

import pty

_CHILD = """
import asyncio
import queue
import signal
import sys
import threading
import time
from pathlib import Path

from lilbee.app import services
from lilbee.cli import tui
from lilbee.runtime.asyncio_loop import run_without_join

services._EXIT_LIMIT_S = 2.0
services._EXIT_FLUSH_S = 0.5
if sys.argv[2] == "hangup-ignored":
    signal.signal(signal.SIGHUP, signal.SIG_IGN)


def slow_stop():
    time.sleep(0.5)
    Path(sys.argv[3]).write_text("stopped")


def signal_on_this_thread():
    time.sleep(1)
    signal.pthread_kill(threading.get_ident(), signal.SIGTERM)


services.reset_services = slow_stop


class App:
    return_code = 0

    async def run_async(self):
        print("READY", file=sys.stderr, flush=True)
        if sys.argv[2] == "signal-on-a-thread":
            threading.Thread(target=signal_on_this_thread, daemon=True).start()
        if sys.argv[1] == "blocked":
            await asyncio.sleep(0.2)
            full = queue.Queue(maxsize=1)
            full.put(None)
            full.put(None)
        await asyncio.Event().wait()


services.install_engine_lifecycle_hooks()
for _ in range(12):
    threading.Thread(target=threading.Event().wait, daemon=True).start()
run_without_join(tui._run_app(App()))
"""

_ENDS_WITHIN_S = 8.0
_STAYS_FOR_S = 4.0


class _Child:
    """A child on its own pseudo-terminal, whose loss brings it no signal."""

    def __init__(self, tmp_path: Path, state: str, extra: str) -> None:
        script = tmp_path / "terminal_child.py"
        script.write_text(_CHILD, encoding="utf-8")
        self._master: int | None
        self._master, slave = pty.openpty()
        self.stopped = tmp_path / "stopped"
        # A new session with no controlling terminal: the kernel has nobody to signal.
        self.process = subprocess.Popen(
            [sys.executable, str(script), state, extra, str(self.stopped)],
            env=clean_env(tmp_path),
            stdin=slave,
            stdout=slave,
            stderr=slave,
            start_new_session=True,
        )
        os.close(slave)

    def wait_ready(self) -> None:
        shown = b""
        while b"READY" not in shown:
            assert self._master is not None
            shown += os.read(self._master, 4096)
        time.sleep(0.5)

    def close_terminal(self) -> None:
        if self._master is not None:
            os.close(self._master)
            self._master = None

    def ended_within(self, seconds: float) -> int | None:
        """Return the exit status, or None when the child still runs after *seconds*."""
        try:
            return self.process.wait(seconds)
        except subprocess.TimeoutExpired:
            return None


@contextmanager
def _child(tmp_path: Path, state: str, extra: str = "") -> Iterator[_Child]:
    child = _Child(tmp_path, state, extra)
    try:
        child.wait_ready()
        yield child
    finally:
        child.process.kill()
        child.process.wait()
        child.close_terminal()


@pytest.mark.parametrize("state", ["idle", "blocked"])
def test_a_terminal_lost_without_a_signal_ends_the_tui(tmp_path, state):
    with _child(tmp_path, state) as child:
        child.close_terminal()

        assert child.ended_within(_ENDS_WITHIN_S) == 128 + signal.SIGHUP


def test_a_terminal_lost_while_stopped_ends_the_tui_after_it_continues(tmp_path):
    with _child(tmp_path, "idle") as child:
        child.process.send_signal(signal.SIGSTOP)
        child.close_terminal()
        child.process.send_signal(signal.SIGCONT)

        assert child.ended_within(_ENDS_WITHIN_S) == 128 + signal.SIGHUP


def test_a_signal_that_another_thread_takes_ends_a_blocked_process(tmp_path):
    """The kernel can give the second of two signals to a thread that wakes nobody."""
    with _child(tmp_path, "blocked", "signal-on-a-thread") as child:
        assert child.ended_within(_ENDS_WITHIN_S) == 128 + signal.SIGTERM


def test_the_two_hangups_of_one_lost_terminal_do_not_cut_the_stop(tmp_path):
    """A shell passes the hangup on, and the kernel sends its own when the shell ends."""
    with _child(tmp_path, "idle") as child:
        child.process.send_signal(signal.SIGHUP)
        time.sleep(0.05)
        child.process.send_signal(signal.SIGHUP)

        assert child.ended_within(_ENDS_WITHIN_S) == 128 + signal.SIGHUP
        assert child.stopped.exists()


def test_a_second_terminate_still_ends_the_process_at_once(tmp_path):
    with _child(tmp_path, "idle") as child:
        child.process.send_signal(signal.SIGTERM)
        time.sleep(0.05)
        child.process.send_signal(signal.SIGTERM)

        assert child.ended_within(_ENDS_WITHIN_S) == 128 + signal.SIGTERM
        assert not child.stopped.exists()


def test_a_tui_whose_launch_ignored_the_hangup_outlives_its_terminal(tmp_path):
    """nohup leaves the hangup ignored."""
    with _child(tmp_path, "idle", "hangup-ignored") as child:
        child.close_terminal()

        assert child.ended_within(_STAYS_FOR_S) is None


def test_a_stopped_and_continued_tui_with_its_terminal_stays(tmp_path):
    with _child(tmp_path, "idle") as child:
        child.process.send_signal(signal.SIGSTOP)
        time.sleep(0.5)
        child.process.send_signal(signal.SIGCONT)

        assert child.ended_within(_STAYS_FOR_S) is None


def test_a_terminal_that_nobody_reads_does_not_end_the_tui(tmp_path):
    """The state of a detached or slow terminal: open, with a blocked writer."""
    with _child(tmp_path, "blocked") as child:
        assert child.ended_within(_STAYS_FOR_S) is None
