"""The one stop for the processes that a conformance tool starts: SIGTERM, a wait, then SIGKILL."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Sequence

STOP_GRACE_S = 60.0


def stop_all(procs: Sequence[subprocess.Popen[bytes]], grace_s: float) -> list[int]:
    """SIGTERM each process, wait *grace_s* in all, SIGKILL the rest; the pids that needed SIGKILL."""
    for proc in procs:
        proc.terminate()
    deadline = time.monotonic() + grace_s
    killed: list[int] = []
    for proc in procs:
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            killed.append(proc.pid)
    return killed
