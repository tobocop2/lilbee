"""The launch command of an engine: hold the card locks from start until the engine answers health.

llama-swap runs this module in place of the engine. It takes an exclusive lock on each
card the engine allocates on, starts the engine, and releases the locks when the engine
answers its health endpoint or exits. Two engines that load on one card therefore read
the free memory of that card one after the other, never both before either has allocated.

Call order: take the locks in sorted order, start the engine, poll health, release the
locks, wait for the engine, forward a stop signal to it. The exit code is the engine's.
The operating system releases a lock when the holding process ends, so a killed or
crashed launch never leaves its card locked.

Usage: ``python -m lilbee.providers.fleet.launch_gate --port N [--health-path P]
[--lock FILE]... [--sweep DIR] -- ENGINE_ARGV...``
"""

from __future__ import annotations

import argparse
import http.client
import signal
import subprocess
import sys
import urllib.request
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from types import FrameType

from filelock import FileLock

from lilbee.providers.fleet.card_scope import CARD_LOCK_GLOB

DEFAULT_HEALTH_PATH = "/health"
_HEALTH_HOST = "127.0.0.1"
_POLL_S = 0.1
_REQUEST_TIMEOUT_S = 2.0
_HEALTHY_STATUS = 200
# A shell reports a process that a signal ended as 128 plus the signal number.
_SIGNAL_EXIT_BASE = 128
_STOP_SIGNALS = (signal.SIGTERM, signal.SIGBREAK) if sys.platform == "win32" else (signal.SIGTERM,)


class _StopForwarder:
    """Passes a stop signal to the engine, or ends the launch when no engine runs yet."""

    def __init__(self) -> None:
        self.child: subprocess.Popen[bytes] | None = None
        self.stopped = False
        self.engine_may_run = False

    def handle(self, signum: int, _frame: FrameType | None) -> None:
        """Signal handler: before the engine starts, exit; afterwards, stop the engine."""
        if not self.engine_may_run:
            raise SystemExit(_SIGNAL_EXIT_BASE + signum)
        self.stopped = True
        if self.child is not None:
            self.child.terminate()

    def attach(self, child: subprocess.Popen[bytes]) -> None:
        """Record the started engine; a stop that arrived while it started stops it now."""
        self.child = child
        if self.stopped:
            child.terminate()


def lock_files(locks: Sequence[Path], sweep_dir: Path | None) -> list[Path]:
    """The lock files to take, sorted: *locks* plus each card lock already in *sweep_dir*."""
    found = set(locks)
    if sweep_dir is not None:
        found.update(sweep_dir.glob(CARD_LOCK_GLOB))
    return sorted(found)


def engine_is_healthy(port: int, health_path: str) -> bool:
    """Whether the engine on *port* answers *health_path* with HTTP 200."""
    url = f"http://{_HEALTH_HOST}:{port}{health_path}"
    try:
        with urllib.request.urlopen(url, timeout=_REQUEST_TIMEOUT_S) as response:  # noqa: S310
            return response.status == _HEALTHY_STATUS
    except (OSError, http.client.HTTPException):
        return False


def _wait_until_loaded(child: subprocess.Popen[bytes], port: int, health_path: str) -> None:
    """Return when the engine answers health or exits."""
    while not engine_is_healthy(port, health_path):
        try:
            child.wait(timeout=_POLL_S)
        except subprocess.TimeoutExpired:
            continue
        return


def run(
    engine_argv: Sequence[str],
    *,
    port: int,
    health_path: str = DEFAULT_HEALTH_PATH,
    locks: Sequence[Path] = (),
    sweep_dir: Path | None = None,
) -> int:
    """Run the engine under the card locks and return its exit code."""
    forwarder = _StopForwarder()
    for sig in _STOP_SIGNALS:
        signal.signal(sig, forwarder.handle)
    with ExitStack() as stack:
        for path in lock_files(locks, sweep_dir):
            path.parent.mkdir(parents=True, exist_ok=True)
            stack.enter_context(FileLock(path))
        forwarder.engine_may_run = True
        child = subprocess.Popen(list(engine_argv))  # noqa: S603 - the planned engine argv
        forwarder.attach(child)
        _wait_until_loaded(child, port, health_path)
    code = child.wait()
    return code if code >= 0 else _SIGNAL_EXIT_BASE - code


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line and run the engine named after ``--``."""
    parser = argparse.ArgumentParser(prog="launch_gate")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--health-path", default=DEFAULT_HEALTH_PATH)
    parser.add_argument("--lock", action="append", default=[], type=Path)
    parser.add_argument("--sweep", type=Path, default=None)
    words = list(sys.argv[1:] if argv is None else argv)
    split = words.index("--") if "--" in words else len(words)
    args = parser.parse_args(words[:split])
    engine = words[split + 1 :]
    if not engine:
        parser.error("no engine command after --")
    return run(
        engine, port=args.port, health_path=args.health_path, locks=args.lock, sweep_dir=args.sweep
    )


if __name__ == "__main__":  # pragma: no cover - process entry glue
    sys.exit(main())
