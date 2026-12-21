"""A process the system ended reads as running until it is reaped."""

from __future__ import annotations

import subprocess
import sys
import time

import psutil
import pytest

from tests.test_hang_watchdog import _is_pid_running, _is_running


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no zombie state to read")
def test_a_process_terminated_but_not_yet_reaped_still_reads_as_running() -> None:
    with subprocess.Popen(
        [sys.executable, "-c", "pass"],
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as dead:
        assert dead.stdout is not None
        dead.stdout.read()
        proc = psutil.Process(dead.pid)
        deadline = time.monotonic() + 10
        while proc.status() != psutil.STATUS_ZOMBIE and time.monotonic() < deadline:
            time.sleep(0.05)
        assert proc.status() == psutil.STATUS_ZOMBIE
        assert _is_running(proc)
        assert _is_pid_running(dead.pid)
        dead.wait()
        assert not _is_pid_running(dead.pid)
