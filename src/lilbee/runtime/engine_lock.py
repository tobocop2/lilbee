"""Cross-process lifecycle primitives for the shared engine.

The engine (llama-swap + llama-server processes) is machine-level infrastructure:
any lilbee process may build it, every compatible process binds to it, and the
kernel arbitrates liveness through file locks so no pid bookkeeping can go stale.
The mechanics are agnostic to what they front.
"""

from __future__ import annotations

import errno
import hashlib
import logging
import math
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import weakref
from collections import deque
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from filelock import FileLock
from filelock import Timeout as FileLockTimeout

from lilbee.core.client_text import for_client
from lilbee.runtime.shard_process import shard_process

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator

log = logging.getLogger(__name__)

ENGINE_DIR_ENV = "LILBEE_ENGINE_DIR"
_BUILD_LOCK_NAME = "engine.lock"
# A legitimate build holds the lock for the llama-swap spawn (a 30 s boot budget)
# and, before it, the planning sweep, which shells out to gguf-parser once per
# split candidate and per context probe. The model itself loads lazily on the
# first request, outside the lock. So honest contention can run well past the
# spawn budget on a wide box, and the bound is here to catch a wedged holder
# rather than to block forever, which would deadlock every startup and exit.
_BUILD_LOCK_TIMEOUT_S = 90.0
# What a caller that will proceed without the lock waits for it. Teardown and
# config-change are best-effort by definition, so spending the build timeout
# before giving up buys nothing and costs everything: an init system's TERM
# window is typically 90 seconds, and a shutdown that waits that long to then
# proceed anyway gets SIGKILLed mid-teardown, leaving the engines it was about
# to stop alive and holding VRAM.
_BEST_EFFORT_LOCK_TIMEOUT_S = 5.0
_USERS_DIRNAME = "engine-users"
# Held for its whole life by the one reaper process watching a dir's engine.
_REAPER_LOCK_NAME = "engine-reaper.lock"
_USER_LOCK_SUFFIX = ".lock"
# One opt-in file per installation, keyed by config root (not pid, which changes
# every run). Plain files, not locks: an opt-in outlives its process. Per-install
# so a restart reclaims its own prior mark while a peer's stays distinct.
_KEEP_WARM_SUFFIX = ".keep-warm"
_SECONDS_PER_MINUTE = 60
# Throwaway per-process file used to ask whether flock really works here.
_FLOCK_PROBE_PREFIX = ".flock-probe."
# Non-blocking probe: a live peer refuses instantly.
_PROBE_TIMEOUT_S = 0.0
# Finite: infinite acquires trip filelock's thread-local deadlock detection
# after a cross-thread release. Each hold has its own file, so this never
# waits in practice.
_HOLD_TIMEOUT_S = 10.0
_HOLD_TOKEN_BYTES = 4
# Longer than one hold's own limit, which a step under the guard can spend.
_USER_LOCKS_LIMIT_S = 2 * _HOLD_TIMEOUT_S


class DeferringLock:
    """A lock with a time limit, and with work that never waits for it.

    ``defer`` runs its work at once when the lock is free; else the thread that has
    the lock runs it at its release. So a finalizer can defer work on any thread, also
    on one that has the lock. The work must not raise. Not reentrant.
    """

    def __init__(self, limit_s: float) -> None:
        self._lock = threading.Lock()
        self._limit_s = limit_s
        self._owed: deque[Callable[[], None]] = deque()

    def __enter__(self) -> None:
        if not self._lock.acquire(timeout=self._limit_s):
            raise for_client(
                TimeoutError(f"The engine user locks stayed busy for {self._limit_s:.0f} s.")
            )

    def __exit__(self, *exc: object) -> None:
        self._lock.release()
        self._run_owed()

    def defer(self, work: Callable[[], None]) -> None:
        """Run *work* under the lock, now or at its release by the thread that has it."""
        self._owed.append(work)
        self._run_owed()

    def _run_owed(self) -> None:
        # The test comes again after each release, so work that arrives while the lock
        # is taken always has a thread that runs it.
        while self._owed and self._lock.acquire(blocking=False):
            try:
                while self._owed:
                    self._owed.popleft()()
            finally:
                self._lock.release()


class EngineUser(StrEnum):
    """What a live user of an engine dir is to this process."""

    INSTANCE = "instance"
    LEAVING_INSTANCE = "leaving instance"
    OTHER_PROCESS = "other process"


class _ProcessHolds:
    """The user locks this process has now, and the lock around each step on their files.

    A probe shares the lock instance of a hold in this process, and must not delete
    the file while the hold is being taken. The table is weak, so a hold that is
    garbage collected without a release gives its lock back.
    """

    def __init__(self) -> None:
        self.guard = DeferringLock(_USER_LOCKS_LIMIT_S)
        self.by_path: weakref.WeakValueDictionary[Path, UserLockHold] = (
            weakref.WeakValueDictionary()
        )


_HOLDS = _ProcessHolds()


_HOST_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")
_UNKNOWN_HOST = "unknown-host"
_HOST_READABLE_MAX = 100
_HOST_DIGEST_HEX = 8
_MAC_NAME_TOOL = "/usr/sbin/scutil"
_MAC_NAME_TIMEOUT_S = 5.0


@lru_cache(maxsize=1)
def _mac_host_name() -> str | None:
    """The name the user gave this Mac, which a network change does not alter."""
    if sys.platform != "darwin":
        return None
    try:
        done = subprocess.run(  # noqa: S603 - a fixed system tool and arguments
            [_MAC_NAME_TOOL, "--get", "LocalHostName"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=_MAC_NAME_TIMEOUT_S,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None


def _host_folder() -> str:
    """The one folder name of this host: its readable name, a dash and a digest of the raw name."""
    raw = _mac_host_name() or socket.gethostname()
    readable = _HOST_UNSAFE.sub("_", raw).strip(".")[:_HOST_READABLE_MAX] or _UNKNOWN_HOST
    digest = hashlib.sha256(raw.encode("utf-8", "surrogateescape")).hexdigest()
    return f"{readable}-{digest[:_HOST_DIGEST_HEX]}"


def machine_engine_dir() -> Path:
    """The engine slot this process scans first: its card's in a fan-out worker, else the host's."""
    if shard_process.engine_dir is not None:
        return shard_process.engine_dir
    return host_engine_dir()


def host_engine_dir() -> Path:
    """The engine slot of this host and OS user, the same in every lilbee process on it."""
    from lilbee.core.system import default_state_dir

    override = os.environ.get(ENGINE_DIR_ENV, "").strip()
    if override:
        return Path(override)
    return default_state_dir() / "engine" / _host_folder()


def private_engine_dir(config_root: Path) -> Path:
    """The overflow engine dir for one config root, used when the slot is incompatible."""
    return config_root / "data" / "engine"


@contextmanager
def build_lock(engine_dir: Path, *, best_effort: bool = False) -> Iterator[None]:
    """Serialize scan-or-build (and config-change restarts) for *engine_dir*.

    Acquired with a finite timeout so a wedged holder cannot deadlock the machine:
    a blocking acquire would hang every startup behind it and, on the shutdown and
    config-change paths, leave processes unable to exit. A wait is logged so a
    stall is visible. On timeout a build caller raises (it could not acquire the
    engine, better than an unbounded hang); a *best_effort* caller -- teardown and
    config-change, which must not wedge a dying or reconfiguring process -- logs
    and proceeds without the lock.
    """
    engine_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(engine_dir / _BUILD_LOCK_NAME)
    wait_s = _BEST_EFFORT_LOCK_TIMEOUT_S if best_effort else _BUILD_LOCK_TIMEOUT_S
    try:
        lock.acquire(timeout=_PROBE_TIMEOUT_S)
    except FileLockTimeout:
        log.info(
            "Waiting up to %.0fs for another process to build the engine at %s",
            wait_s,
            engine_dir,
        )
        try:
            lock.acquire(timeout=wait_s)
        except FileLockTimeout:
            if not best_effort:
                raise
            log.warning(
                "Engine build lock at %s held past %.0fs; proceeding without it.",
                engine_dir,
                wait_s,
            )
            yield
            return
    try:
        yield
    finally:
        lock.release()


@lru_cache(maxsize=8)
def kernel_arbitrates_locks(engine_dir: Path) -> bool:
    """Whether *engine_dir*'s filesystem gives real kernel-arbitrated file locks.

    The whole membership scheme rests on the kernel releasing a lock on any
    death, so no pid bookkeeping can go stale. On a filesystem where flock
    returns ENOSYS (FUSE, some NFS mounts) filelock by default falls back to a
    soft lock with only a Python warning, and the guarantee is gone: that
    fallback path opens the lock file with O_TRUNC and unlinks it before
    re-acquiring, so a process merely *probing* a live member's lock destroys
    it. live_users_exist would then report an empty slot while members are
    serving, and the last-out stop would kill an engine in use.

    Probed by acquiring a throwaway lock in the dir with the soft fallback off,
    so ENOSYS surfaces as an OSError; cached, since the answer is a property of
    the mount.
    """
    engine_dir.mkdir(parents=True, exist_ok=True)
    # Named per process: the probe asks what the filesystem supports, which needs
    # no mutual exclusion. A shared probe file would make every lilbee queue on
    # one lock, and this runs while the in-process build lock is held.
    probe_path = engine_dir / f"{_FLOCK_PROBE_PREFIX}{os.getpid()}"
    lock = FileLock(probe_path, thread_local=False, fallback_to_soft=False)
    try:
        try:
            lock.acquire(timeout=_HOLD_TIMEOUT_S)
        except FileLockTimeout:
            return True
        except OSError as exc:
            # Only ENOSYS says the filesystem has no flock. Any other unusable
            # probe file says nothing about flock support; assume the filesystem
            # is fine rather than refuse the shared slot over it.
            return exc.errno != errno.ENOSYS
        lock.release()
        return True
    finally:
        probe_path.unlink(missing_ok=True)


def _users_dir(engine_dir: Path) -> Path:
    return engine_dir / _USERS_DIRNAME


def _keep_warm_path(engine_dir: Path, config_root: Path) -> Path:
    token = hashlib.blake2b(str(config_root).encode(), digest_size=8).hexdigest()
    return _users_dir(engine_dir) / f"{token}{_KEEP_WARM_SUFFIX}"


def request_keep_warm(engine_dir: Path, config_root: Path, idle_minutes: int) -> None:
    """Record that the installation at *config_root* wants *engine_dir*'s engine warm.

    The slot is shared across installations whose configs differ, so any one's
    opt-in keeps the engine warm even when a default-config sibling is last out.
    Keyed by config root, not pid: a restart of the same installation reclaims
    its own mark. The marker holds *idle_minutes*, how long the weights stay
    loaded after the last user leaves. ``stop_engine`` clears the set, so a
    rebuilt engine starts unmarked.
    """
    marker = _keep_warm_path(engine_dir, config_root)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(str(idle_minutes), encoding="utf-8")


def withdraw_keep_warm(engine_dir: Path, config_root: Path) -> None:
    """Drop this installation's opt-in for *engine_dir*, leaving every peer's intact.

    Reclaims the mark this installation left, so flipping the setting off (even
    across a restart) lets the engine stop instead of staying warm forever.
    """
    _keep_warm_path(engine_dir, config_root).unlink(missing_ok=True)


def keep_warm_requested(engine_dir: Path) -> bool:
    """Whether any user of *engine_dir* asked for the engine to stay resident.

    Not gated on liveness: an opt-in means "outlive me", so an exited user's
    marker is the case it exists for.
    """
    return bool(_keep_warm_markers(engine_dir))


def keep_warm_idle_s(engine_dir: Path, *, unset_minutes: int) -> float:
    """Seconds a kept-warm engine's weights stay loaded with no user; the longest opt-in wins.

    A marker of 0 never unloads (infinite). An empty or unreadable marker counts
    as *unset_minutes*.
    """
    minutes = [_marker_minutes(path, unset_minutes) for path in _keep_warm_markers(engine_dir)]
    longest = max(minutes, default=unset_minutes)
    return math.inf if 0 in minutes else longest * _SECONDS_PER_MINUTE


def _keep_warm_markers(engine_dir: Path) -> list[Path]:
    return list(_users_dir(engine_dir).glob(f"*{_KEEP_WARM_SUFFIX}"))


def _marker_minutes(marker: Path, unset_minutes: int) -> int:
    try:
        return int(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return unset_minutes


def clear_keep_warm(engine_dir: Path) -> None:
    """Forget every persistence opt-in for *engine_dir*; the engine they applied to is gone."""
    for marker in _keep_warm_markers(engine_dir):
        marker.unlink(missing_ok=True)


def _unlink_best_effort(path: Path) -> None:
    """Delete a released user lock file; a leftover is harmless.

    Windows refuses to delete a file another handle has open (WinError 32),
    for example a concurrent probe. The next probe deletes the leftover.
    """
    with suppress(OSError):
        path.unlink(missing_ok=True)


def _new_user_lock_path(engine_dir: Path, pid: int) -> Path:
    """A file name that no other hold has, in this process or after a reuse of *pid*."""
    token = secrets.token_hex(_HOLD_TOKEN_BYTES)
    return _users_dir(engine_dir) / f"{pid}-{token}{_USER_LOCK_SUFFIX}"


@dataclass
class UserLockHold:
    """One provider's held membership in an engine's user set."""

    engine_dir: Path
    path: Path
    _lock: FileLock = field(repr=False)
    leaving: bool = False
    """Its provider shuts down, so another instance of this process can replace the engine."""

    def release(self) -> None:
        """Release this hold and delete its file, without a wait; safe in a finalizer."""
        _HOLDS.guard.defer(self._end_logged)

    def release_and_check_last(self) -> bool:
        """Release this hold and report whether no live peers remain.

        Idempotent. Acquirable peer files belong to dead processes and are
        deleted in passing.
        """
        with _HOLDS.guard:
            self._end()
        return not live_users(self.engine_dir)

    def _end(self) -> None:
        """Give the lock back and delete its file; caller has the guard."""
        _HOLDS.by_path.pop(self.path, None)
        if self._lock.is_locked:
            self._lock.release()
            _unlink_best_effort(self.path)

    def _end_logged(self) -> None:
        try:
            self._end()
        except Exception:
            log.warning("Releasing the engine hold at %s failed", self.engine_dir, exc_info=True)


def hold_user_lock(engine_dir: Path, pid: int | None = None) -> UserLockHold:
    """Hold a new user lock for *engine_dir* until released or death.

    Each call takes a lock of its own, so two holds in one process are two users.
    *pid* starts the file name and defaults to this process.
    """
    path = _new_user_lock_path(engine_dir, os.getpid() if pid is None else pid)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = _user_file_lock(path)
    hold = UserLockHold(engine_dir=engine_dir, path=path, _lock=lock)
    with _HOLDS.guard:
        lock.acquire(timeout=_HOLD_TIMEOUT_S)
        _HOLDS.by_path[path] = hold
    return hold


def _user_file_lock(path: Path) -> FileLock:
    """One process-wide reentrant lock instance per user-lock path.

    Not thread-local: acquire and release run on different threads.
    Singleton: a probe must see a hold of this process on the same instance,
    since separate instances over fcntl falsely succeed or trip filelock's
    deadlock detection.
    """
    return FileLock(path, thread_local=False, is_singleton=True)


def live_users_exist(engine_dir: Path, *, own: UserLockHold | None = None) -> bool:
    """Whether *engine_dir* has a live user that keeps its engine.

    *own*, the caller's hold, does not count, and neither does an instance of this
    process that shuts down.
    """
    return bool(live_users(engine_dir, own=own) - {EngineUser.LEAVING_INSTANCE})


def live_users(engine_dir: Path, *, own: UserLockHold | None = None) -> frozenset[EngineUser]:
    """The kinds of live user of *engine_dir* other than *own*, the caller's hold.

    The files of dead users are deleted in passing.
    """
    own_path = None if own is None else own.path
    paths = sorted(_users_dir(engine_dir).glob(f"*{_USER_LOCK_SUFFIX}"))
    users = (_live_user(path) for path in paths if path != own_path)
    return frozenset(user for user in users if user is not None)


def _live_user(path: Path) -> EngineUser | None:
    """The kind of the live user with the lock file *path*; a dead user's file is deleted."""
    with _HOLDS.guard:
        probe = _user_file_lock(path)
        if probe.is_locked:
            # Held by this process; acquiring would reentrantly succeed.
            hold = _HOLDS.by_path.get(path)
            leaving = hold is not None and hold.leaving
            return EngineUser.LEAVING_INSTANCE if leaving else EngineUser.INSTANCE
        try:
            probe.acquire(timeout=_PROBE_TIMEOUT_S)
        except FileLockTimeout:
            return EngineUser.OTHER_PROCESS
        probe.release()
        _unlink_best_effort(path)
        return None


def dirs_of_other_instances(own: Collection[UserLockHold]) -> list[Path]:
    """The engine dirs that other instances of this process use and no other process does.

    *own* are the caller's holds. An instance that shuts down does not count.
    """
    own_paths = {hold.path for hold in own}
    with _HOLDS.guard:
        dirs = {
            hold.engine_dir
            for path, hold in _HOLDS.by_path.items()
            if path not in own_paths and not hold.leaving
        }
    return [
        engine_dir
        for engine_dir in sorted(dirs)
        if EngineUser.OTHER_PROCESS not in live_users(engine_dir)
    ]


def try_hold_reaper_lock(engine_dir: Path, *, timeout: float = _PROBE_TIMEOUT_S) -> FileLock | None:
    """Hold *engine_dir*'s reaper lock, or return None when it stays held for *timeout*."""
    engine_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(engine_dir / _REAPER_LOCK_NAME, thread_local=False)
    try:
        lock.acquire(timeout=timeout)
    except FileLockTimeout:
        return None
    return lock


def reaper_running(engine_dir: Path) -> bool:
    """Whether a live reaper process watches *engine_dir*'s engine."""
    lock = try_hold_reaper_lock(engine_dir)
    if lock is None:
        return True
    lock.release()
    return False
