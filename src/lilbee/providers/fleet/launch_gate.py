"""The launch command of an engine: hold the card locks from start until the engine answers health.

llama-swap runs this module in place of the engine. It takes an exclusive lock on each
card the engine allocates on, starts the engine, and releases the locks when the engine
answers its health endpoint or exits. Two engines that load on one card therefore read
the free memory of that card one after the other, never both before either has allocated.

Every launch takes the host-wide lock first, then tries its card locks without waiting,
and releases the host-wide lock; if a card is busy it frees what it took and retries. A
launch that pins no card reads the card list when it starts, and locks every card that
exists plus every card lock file already in the lock directory. If the card list does
not read, it keeps the host-wide lock until the engine answers, so no launch starts
beside it.

Call order: take the locks, start the engine, poll health, release the locks, wait for
the engine, forward a stop signal to it. The exit code is the engine's. The operating
system releases a lock when the holding process ends, so a killed or crashed launch never
leaves its card locked.

Usage: ``python -m lilbee.providers.fleet.launch_gate --port N --any-lock FILE
[--health-path P] [--lock FILE]... [--sweep DIR] -- ENGINE_ARGV...``
"""

from __future__ import annotations

import argparse
import http.client
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from types import FrameType

from filelock import FileLock, Timeout

from lilbee.providers.fleet.card_scope import CARD_LOCK_GLOB, CardKey
from lilbee.providers.fleet.gpu_backends.nvidia import cards as read_nvidia_cards
from lilbee.providers.fleet.gpu_env import CUDA_VISIBLE_VAR

DEFAULT_HEALTH_PATH = "/health"
# The gate's command-line flags, shared with the builder of the launch command.
ANY_LOCK_FLAG = "--any-lock"
LOCK_FLAG = "--lock"
SWEEP_FLAG = "--sweep"
HEALTH_PATH_FLAG = "--health-path"
_HEALTH_HOST = "127.0.0.1"
_POLL_S = 0.1
_RETRY_S = 0.05
_REQUEST_TIMEOUT_S = 2.0
_HEALTHY_STATUS = 200
# A shell reports a process that a signal ended as 128 plus the signal number.
_SIGNAL_EXIT_BASE = 128
_STOP_SIGNALS = (signal.SIGTERM,)
if sys.platform == "win32":  # pragma: windows only - Windows also stops a process with Ctrl+Break
    _STOP_SIGNALS = (signal.SIGTERM, signal.SIGBREAK)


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


def lock_files(
    locks: Sequence[Path], sweep_dir: Path | None, any_lock: Path
) -> tuple[list[Path], bool]:
    """The card locks to take, sorted, and whether the host-wide lock stays held.

    A launch that sweeps *sweep_dir* pins no card: it takes *locks*, the lock of each
    card that reads now, and each card lock file already there. When no card reads, it
    keeps the host-wide lock for the whole load.
    """
    found = set(locks)
    keep_any = False
    if sweep_dir is not None:
        cards = read_nvidia_cards()
        keep_any = not cards
        found.update(sweep_dir / CardKey(CUDA_VISIBLE_VAR, str(c.index)).lock_name for c in cards)
        found.update(sweep_dir.glob(CARD_LOCK_GLOB))
    found.discard(any_lock)
    return sorted(found), keep_any


def take_locks(
    stack: ExitStack, any_lock: Path, locks: Sequence[Path], sweep_dir: Path | None
) -> None:
    """Take every card lock at once, or none, under the host-wide lock.

    The card list and the lock files already present are read under the host-wide lock, so a
    launch that holds a card has made its lock file before this one reads the folder. A busy
    card frees the locks taken so far and retries after a short wait, so a launch that waits
    for a card never stops a launch of another card from starting.
    """
    host = FileLock(any_lock)
    while True:
        with host:
            cards, keep_any = lock_files(locks, sweep_dir, any_lock)
            taken: list[FileLock] = []
            try:
                for path in cards:
                    held = FileLock(path)
                    held.acquire(timeout=0)
                    taken.append(held)
            except Timeout:
                for held in taken:
                    held.release()
            else:
                for held in taken:
                    stack.callback(held.release)
                if keep_any:
                    host.acquire()
                    stack.callback(host.release)
                return
        time.sleep(_RETRY_S)


def engine_is_healthy(port: int, health_path: str) -> bool:
    """Whether the engine on *port* answers *health_path* with HTTP 200."""
    url = f"http://{_HEALTH_HOST}:{port}{health_path}"
    try:
        with urllib.request.urlopen(url, timeout=_REQUEST_TIMEOUT_S) as response:  # noqa: S310
            return bool(response.status == _HEALTHY_STATUS)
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
    any_lock: Path,
    locks: Sequence[Path] = (),
    sweep_dir: Path | None = None,
) -> int:
    """Run the engine under the card locks and return its exit code."""
    forwarder = _StopForwarder()
    for sig in _STOP_SIGNALS:
        signal.signal(sig, forwarder.handle)
    with ExitStack() as stack:
        take_locks(stack, any_lock, locks, sweep_dir)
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
    parser.add_argument(HEALTH_PATH_FLAG, default=DEFAULT_HEALTH_PATH)
    parser.add_argument(ANY_LOCK_FLAG, type=Path, required=True)
    parser.add_argument(LOCK_FLAG, action="append", default=[], type=Path)
    parser.add_argument(SWEEP_FLAG, type=Path, default=None)
    words = list(sys.argv[1:] if argv is None else argv)
    split = words.index("--") if "--" in words else len(words)
    args = parser.parse_args(words[:split])
    engine = words[split + 1 :]
    if not engine:
        parser.error("no engine command after --")
    return run(
        engine,
        port=args.port,
        health_path=args.health_path,
        any_lock=args.any_lock,
        locks=args.lock,
        sweep_dir=args.sweep,
    )


if __name__ == "__main__":  # pragma: no cover - process entry glue
    sys.exit(main())
