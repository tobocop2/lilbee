"""The launch command of an engine: hold its card locks and stop it when its load hangs.

llama-swap runs this module in place of the engine. It takes an exclusive lock on each
card the engine allocates on, starts the engine, and releases the locks when the engine
answers its health endpoint or exits. Two engines that load on one card therefore read
the free memory of that card one after the other, never both before either has allocated.

While the engine loads, its process tree has to use CPU time or grow in memory. An engine
that does neither for the stall window is killed, and one line on stderr says why.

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

Usage: ``python -m lilbee.providers.fleet.launch_gate --port N --stall-s S
[--health-path P] [--any-lock FILE [--lock FILE]... [--sweep DIR]] -- ENGINE_ARGV...``
"""

from __future__ import annotations

import argparse
import contextlib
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
from typing import TYPE_CHECKING

import psutil
from filelock import FileLock, Timeout

from lilbee.providers.fleet.card_scope import CARD_LOCK_GLOB, CardKey
from lilbee.providers.fleet.gpu_env import CUDA_VISIBLE_VAR

if TYPE_CHECKING:
    from lilbee.providers.fleet.gpu_backends.nvidia import NvidiaCard

DEFAULT_HEALTH_PATH = "/health"
# The gate's command-line flags, shared with the builder of the launch command.
ANY_LOCK_FLAG = "--any-lock"
LOCK_FLAG = "--lock"
SWEEP_FLAG = "--sweep"
HEALTH_PATH_FLAG = "--health-path"
STALL_FLAG = "--stall-s"
# The start of the stderr line that names a killed stalled load; the client reads it.
STALL_MARKER = "lilbee: the engine stopped making progress while it loaded"
# The least growth of CPU time or of resident memory that counts as progress.
_PROGRESS_CPU_S = 1.0
_PROGRESS_BYTES = 16 * 1024 * 1024
_SAMPLE_S = 1.0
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


def read_nvidia_cards() -> list[NvidiaCard]:
    """The NVIDIA cards of this host."""
    # heavy: the card reader pulls numpy, which a launch that takes no lock does not need
    from lilbee.providers.fleet.gpu_backends.nvidia import cards

    return cards()


def _tree_usage(pid: int) -> tuple[float, int]:
    """CPU seconds and resident bytes of *pid* and every descendant; zeros when it is gone."""
    cpu_s, resident = 0.0, 0
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
    except psutil.Error:
        return cpu_s, resident
    for process in processes:
        with contextlib.suppress(psutil.Error):
            times = process.cpu_times()
            cpu_s += times.user + times.system
            resident += process.memory_info().rss
    return cpu_s, resident


class _ProgressWatch:
    """When the process tree of one load last used CPU time or grew in memory."""

    def __init__(self, pid: int, stall_s: float) -> None:
        self._pid = pid
        self._stall_s = stall_s
        self._cpu_s = 0.0
        self._resident = 0
        self._since = self._sampled = time.monotonic()

    def stalled(self) -> bool:
        """Whether the tree made no progress for the whole stall window."""
        now = time.monotonic()
        if now - self._sampled < _SAMPLE_S:
            return False
        self._sampled = now
        cpu_s, resident = _tree_usage(self._pid)
        if cpu_s >= self._cpu_s + _PROGRESS_CPU_S or resident >= self._resident + _PROGRESS_BYTES:
            self._cpu_s = max(cpu_s, self._cpu_s)
            self._resident = max(resident, self._resident)
            self._since = now
        return now - self._since >= self._stall_s


def _kill_tree(child: subprocess.Popen[bytes]) -> None:
    """Kill the engine and every process it started."""
    with contextlib.suppress(psutil.Error):
        for descendant in psutil.Process(child.pid).children(recursive=True):
            with contextlib.suppress(psutil.Error):
                descendant.kill()
    child.kill()


def _wait_until_loaded(
    child: subprocess.Popen[bytes], port: int, health_path: str, stall_s: float
) -> None:
    """Return when the engine answers health or exits; kill one that stalls."""
    watch = _ProgressWatch(child.pid, stall_s)
    while not engine_is_healthy(port, health_path):
        try:
            child.wait(timeout=_POLL_S)
        except subprocess.TimeoutExpired:
            if not watch.stalled():
                continue
            _kill_tree(child)
            print(f"{STALL_MARKER}: none for {stall_s:.0f} s.", file=sys.stderr, flush=True)
        return


def run(
    engine_argv: Sequence[str],
    *,
    port: int,
    stall_s: float,
    health_path: str = DEFAULT_HEALTH_PATH,
    any_lock: Path | None = None,
    locks: Sequence[Path] = (),
    sweep_dir: Path | None = None,
) -> int:
    """Run the engine, under the card locks when *any_lock* is set, and return its exit code."""
    forwarder = _StopForwarder()
    for sig in _STOP_SIGNALS:
        signal.signal(sig, forwarder.handle)
    with ExitStack() as stack:
        if any_lock is not None:
            take_locks(stack, any_lock, locks, sweep_dir)
        forwarder.engine_may_run = True
        child = subprocess.Popen(list(engine_argv))  # noqa: S603 - the planned engine argv
        forwarder.attach(child)
        _wait_until_loaded(child, port, health_path, stall_s)
    code = child.wait()
    return code if code >= 0 else _SIGNAL_EXIT_BASE - code


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line and run the engine named after ``--``."""
    parser = argparse.ArgumentParser(prog="launch_gate")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(HEALTH_PATH_FLAG, default=DEFAULT_HEALTH_PATH)
    parser.add_argument(STALL_FLAG, type=float, required=True)
    parser.add_argument(ANY_LOCK_FLAG, type=Path, default=None)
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
        stall_s=args.stall_s,
        health_path=args.health_path,
        any_lock=args.any_lock,
        locks=args.lock,
        sweep_dir=args.sweep,
    )


if __name__ == "__main__":  # pragma: no cover - process entry glue
    sys.exit(main())
