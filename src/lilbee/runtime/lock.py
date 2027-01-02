"""Cross-process locks: LanceDB write locking, the sync mark, and the server singleton.

Write locking combines an in-process mutex with a cross-process file lock
(filelock) so separate processes also coordinate writes. Read consistency is
handled by LanceDB's built-in MVCC via ``read_consistency_interval`` in
``lilbee.data.store``. The server lock makes ``lilbee serve`` a singleton per
data dir.
"""

import asyncio
import errno
import functools
import json
import logging
import os
import sqlite3
import sys
import threading
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Generator, Iterator
from contextlib import (
    AbstractContextManager,
    asynccontextmanager,
    closing,
    contextmanager,
)
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NoReturn, Self, overload

import psutil
from filelock import AsyncFileLock, AsyncReadWriteLock, FileLock, ReadWriteLock
from filelock import Timeout as FileLockTimeout

from lilbee.core.client_text import ClientFacing, for_client
from lilbee.core.config import Config, cfg
from lilbee.runtime.cancellation import CancelSignal

log = logging.getLogger(__name__)

# Default timeout (seconds) for acquiring the write lock
LOCK_TIMEOUT = 30.0
# Seconds an exit with a deadline of its own waits for the library writes still in work.
EXIT_WRITE_LIMIT_S = 60.0
_WRITE_CUT = "A library write did not end in %.0f s, so lilbee exits now. Run the command again."
# Seconds an exit waits for the warning of a cut write to be written.
_CUT_WARNING_WAIT_S = 1.0
# Grace (seconds) for a dying predecessor to release the server lock during a
# restart handoff before a new `lilbee serve` gives up. This budgets the PROMPT
# path only: a predecessor whose llama-swaps honor SIGTERM releases well inside
# it. It deliberately does NOT cover SIGKILL escalation -- the teardown that
# actually holds the lock (_release_engines -> stop_engine -> _stop_stale_swap in
# lilbee.providers.fleet.swap_manager) can spend _ORPHAN_STOP_TIMEOUT_S plus the
# kill and reap waits per group, i.e. tens of seconds across four groups on a
# wedged machine. Sizing this to that worst case would make every ordinary
# restart wait on a pathological one; instead the successor exits with
# LOCK_REFUSAL_EXIT_CODE and the operator retries.
SERVER_LOCK_TIMEOUT = 15.0
_SERVER_LOCK_NAME = "server.lock"
_SCOPE_LOCK_NAME = "server.scope.lock"
_SCOPE_OWNER_NAME = "server.scope.owner.json"
_SYNC_LOCK_NAME = "sync.lock"
# One sync at a time plans and runs on a data root; the others wait for this lock.
_SYNC_TURN_LOCK_NAME = "sync.turn.lock"
# Who holds the turn, so a waiting sync can name it.
SYNC_TURN_OWNER_NAME = "sync.turn.owner.json"
_TURN_OWNER_NOT_WRITTEN = "Could not record the sync owner in %s (%s)."
_TURN_OWNER_NOT_REMOVED = "Could not delete %s (%s); it is safe to delete by hand."
_STOP_WAITING = "Waiting for it to finish. Press Ctrl-C to stop waiting."
_SYNC_WAIT_NAMED = (
    "A sync started by {started_by} (process {pid}) is running on this library. " + _STOP_WAITING
)
_SYNC_WAIT_UNNAMED = "Another sync is running on this library. " + _STOP_WAITING
_SYNC_PROBE_PREFIX = "sync.probe."
# How long the probe waits out a momentary busy before it concludes the filesystem cannot lock.
_PROBE_WAIT_S = 0.3
# Longest attempt of a wait that takes the sync lock in slices; a cancelled wait returns
# within it.
_SYNC_TAKE_SLICE_S = 0.1
# What the filesystem raises when the sync lock cannot be created or taken: OSError
# from making the data root, sqlite3.Error from SQLite (a file that is not a
# database, or a mount that refuses its locks). A busy lock arrives as filelock's
# Timeout instead, which is itself an OSError, so it is caught first.
_SYNC_LOCK_ERRORS = (OSError, sqlite3.Error)
_SYNC_LOCK_REFUSED = "Cannot lock %s (%s); a reset refuses until it can."
_SYNC_RUNNING = "A sync, an import, an add or a wiki build is running on this library."
_RESET_WHEN_DONE = "Reset again when it finishes."
_SYNC_LOCK_UNKNOWN = (
    "Cannot tell whether a sync or import is running: {path} cannot be locked ({error}). "
    "Stop every lilbee process, delete {path}, and {again}."
)
_SYNC_LOCK_NOT_CLOSED = "Could not close %s (%s)."
_DATA_ROOT_UNLOCKABLE = (
    "Cannot tell whether a sync or import is running: {path} cannot be locked ({error})."
)
_SYNC_REFUSED = "Cannot change the library: {path} cannot be locked ({error}). {advice}"
_DELETE_SYNC_LOCK = "Stop every lilbee process, delete {path}, and try again."
_LOCK_FOR_A_CLIENT = Path("<data folder>")
_FREE_OPEN_FILES = "Close some programs or raise the limit of open files, then try again."
_MAKE_WRITABLE = "Make {path} writable, then try again."
# The errors of a write in a place that refuses writes.
WRITE_REFUSED_ERRNOS = (errno.EACCES, errno.EPERM, errno.EROFS)
_SYNC_ADVICE_BY_ERRNO: dict[int | None, str] = {
    errno.EMFILE: _FREE_OPEN_FILES,
    errno.ENFILE: _FREE_OPEN_FILES,
    errno.ENOSPC: "Free some disk space, then try again.",
    errno.EACCES: _MAKE_WRITABLE,
    errno.EPERM: _MAKE_WRITABLE,
    errno.EROFS: _MAKE_WRITABLE,
}
_FIX_THE_CAUSE = "Fix that problem, then try again."
_NO_LOCKING = (
    "{path} is on a filesystem that does not support file locking. Move it to a local disk."
)
# What a client reads in place of the path.
_DATA_FOLDER = "The data folder"
_CANNOT_WRITE = (
    "Cannot write to the library{where}{cause}. Make sure that lilbee can write to {folder} "
    "and that its disk has free space, then try again."
)
_FULL_DISK_ERRNOS = (errno.ENOSPC, errno.EDQUOT)
_FULL_DISK_WINDOWS = ("(os error 39)", "(os error 112)")
_NO_HARD_LINKS = "its filesystem does not support hard links; move it to {disk}"
_LOCAL_DISK = "a local disk"
# The disk to move to, by sys.platform; every other platform gets _LOCAL_DISK.
_HARD_LINK_DISKS = {"darwin": "a disk formatted as APFS"}
_PROBE_LEFT = "Could not delete the lock probe %s (%s); it is safe to delete by hand."
# Minimum blocking wait granted to the in-process mutex even when the file lock
# consumed the whole budget, so a deadline-edge acquire still gets a real attempt.
_MUTEX_MIN_WAIT = 0.1
# The timeout threading reads as "wait until the lock is free".
_NO_DEADLINE = -1
# Seconds between two looks at the thread that writes, while the exit waits for it.
_WRITER_CHECK_S = 0.05


class LockTimeoutError(TimeoutError):
    """Raised when a lock cannot be acquired within the timeout."""


class LibraryRefusedError(RuntimeError):
    """Raised when the library refuses a change; nothing was changed."""


class LockingUnsupportedError(LibraryRefusedError):
    """Raised when the filesystem holding a lock file cannot lock files at all."""


class ResetRefusedError(ClientFacing, RuntimeError):
    """Raised when a reset cannot safely run on the data root; nothing was deleted."""


class LibraryUnlockableError(LibraryRefusedError):
    """Raised when the library cannot be locked or repaired, or a rebuild cannot reset it."""


class _NoHardLinksError(OSError):
    """Raised by the lock probe on a filesystem that has no hard links."""


class SyncMarkWaitCancelledError(Exception):
    """Raised when a cancel ends a wait for the sync lock; the block did not run."""


# How each error that refuses a writer tells the user to run the command again.
_AGAIN = {ResetRefusedError: "reset again", LibraryUnlockableError: "try again"}


class _WriteMutex:
    """A mutex that knows the thread that holds it, so the exit can wait for a live writer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._writer: threading.Thread | None = None
        self._closed = False
        # Set once a close found that no live writer frees the mutex.
        self._leaked = False

    def acquire(self, timeout: float = _NO_DEADLINE) -> bool:
        """Take the mutex within *timeout* seconds; once closed, it stays busy."""
        if not self._lock.acquire(timeout=timeout):
            return False
        self._writer = threading.current_thread()
        # Read after the writer is set: a close reads the two in the other order.
        if not self._closed:
            return True
        self.release()
        threading.Event().wait(None if timeout == _NO_DEADLINE else timeout)
        return False

    def release(self) -> None:
        """Free the mutex."""
        self._writer = None
        self._lock.release()

    def locked(self) -> bool:
        """True while the mutex is held."""
        return self._lock.locked()

    def close(self, deadline: float | None = None) -> bool:
        """Let no other write begin, then wait for the one that another live thread has in work.

        A signal that raised in a writer can leave the mutex held with no live writer.
        False when that write is still in work at *deadline*, a ``time.monotonic`` value.
        """
        self._closed = True
        while not self._leaked and not self._lock.acquire(timeout=_WRITER_CHECK_S):
            writer = self._writer
            if writer is None:
                return True
            self._leaked = writer is threading.current_thread() or not writer.is_alive()
            if not self._leaked and _past(deadline):
                return False
        return True


# In-process write mutex: serializes writers within the same process
_write_mutex = _WriteMutex()
# In-process mutex of the crawl page table: serializes page saves within the process.
_crawl_pages_mutex = _WriteMutex()


class _Changes:
    """The changes of more than one write that have begun to write, by the thread of each."""

    def __init__(self) -> None:
        self._ended = threading.Condition()
        self._threads: set[threading.Thread] = set()
        self._closed = False
        # A stop was asked: a change that has written nothing no longer waits.
        self.stop_asked = False

    def begin(self) -> None:
        """Count the change of this thread, unless the exit has stopped waiting for new ones."""
        with self._ended:
            if self._closed:
                raise _stopping()
            self._threads.add(threading.current_thread())

    def end(self) -> None:
        """Count out the change of this thread."""
        with self._ended:
            self._threads.discard(threading.current_thread())
            self._ended.notify_all()

    def close(self, deadline: float | None = None) -> bool:
        """Let no other change begin, then wait for those of the other live threads.

        False when one is still in work at *deadline*, a ``time.monotonic`` value.
        """
        with self._ended:
            self._closed = True
            current = threading.current_thread()
            while any(t is not current and t.is_alive() for t in self._threads):
                if _past(deadline):
                    return False
                self._ended.wait(_WRITER_CHECK_S)
            return True


class _ThreadChange(threading.local):
    """The change that the current thread is in."""

    def __init__(self) -> None:
        self.depth = 0
        self.began = False
        # The library whose write lock the change holds now, so a write inside takes it once.
        self.holds: Path | None = None


_changes = _Changes()
_thread_change = _ThreadChange()
_CRAWL_PAGES_LOCK_NAME = "crawl_pages.lock"


def _past(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def _lock_path(lancedb_dir: Path | None) -> Path:
    return (lancedb_dir if lancedb_dir is not None else cfg.lancedb_dir) / ".lock"


def server_lock_path(data_dir: Path) -> Path:
    """Path of the one-server-per-data-dir lock file."""
    return data_dir / _SERVER_LOCK_NAME


def acquire_server_lock(data_dir: Path, timeout: float = SERVER_LOCK_TIMEOUT) -> FileLock | None:
    """Hold the one-server-per-data-dir lock, or None when a live server owns it.

    The lock is an OS file lock, so the kernel releases it the moment its holder
    exits, however it died; a crashed or killed server leaves no stale state.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(server_lock_path(data_dir))
    try:
        with _enolck_as_unsupported(data_dir):
            lock.acquire(timeout=timeout)
    except FileLockTimeout:
        return None
    return lock


@dataclass(frozen=True)
class ScopeOwner:
    """The data dir the server holding a scope lock is serving, for the refusal message."""

    data_dir: str


@dataclass(frozen=True)
class ScopeHold:
    """A held scope lock plus its owner sidecar; release removes both."""

    lock: FileLock
    owner_path: Path

    def release(self) -> None:
        """Remove the owner sidecar, then free the scope for the next server."""
        self.owner_path.unlink(missing_ok=True)
        self.lock.release()


def acquire_scope_lock(
    scope_dir: Path, data_dir: Path, timeout: float = SERVER_LOCK_TIMEOUT
) -> ScopeHold | None:
    """Hold the one-server-per-scope lock, or None when a live server owns the scope.

    The scope is a directory shared by several would-be servers (the Obsidian
    plugin's shared root). Like the data-dir lock, the OS releases it the moment
    the holder exits. The owner sidecar records which data dir the holder is
    serving so a refused starter can name it in its message.
    """
    scope_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(scope_dir / _SCOPE_LOCK_NAME)
    try:
        with _enolck_as_unsupported(scope_dir):
            lock.acquire(timeout=timeout)
    except FileLockTimeout:
        return None
    owner_path = scope_dir / _SCOPE_OWNER_NAME
    owner_path.write_text(json.dumps({"data_dir": str(data_dir)}), encoding="utf-8")
    return ScopeHold(lock, owner_path)


def read_scope_owner(scope_dir: Path) -> ScopeOwner | None:
    """The scope's recorded owner, or None when absent or unreadable."""
    try:
        payload = json.loads((scope_dir / _SCOPE_OWNER_NAME).read_text(encoding="utf-8"))
        return ScopeOwner(data_dir=str(payload["data_dir"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


@overload
def _open_sync_lock(data_root: Path, *, write: Literal[True]) -> ReadWriteLock: ...
@overload
def _open_sync_lock(
    data_root: Path, *, write: Literal[False], refused: type[RuntimeError]
) -> AsyncReadWriteLock | None: ...
@overload
def _open_sync_lock(
    data_root: Path,
    *,
    write: Literal[False],
    on_caller_thread: Literal[True],
    refused: type[RuntimeError],
) -> ReadWriteLock | None: ...
@overload
def _open_sync_lock(
    data_root: Path, *, write: Literal[True], refused: type[RuntimeError]
) -> ReadWriteLock: ...
def _open_sync_lock(
    data_root: Path,
    *,
    write: bool,
    on_caller_thread: bool = False,
    refused: type[RuntimeError] = ResetRefusedError,
) -> ReadWriteLock | AsyncReadWriteLock | None:
    """Open the data root's sync lock, or raise *refused* when it cannot be opened.

    None is for a reader on a filesystem with no hard links, which runs unmarked.
    The read side is taken on an event loop unless *on_caller_thread* is set.
    """
    if not _data_root_locks(data_root, refused, unmarked_reader=not write):
        return None
    path = data_root / _SYNC_LOCK_NAME
    try:
        kind = ReadWriteLock if write or on_caller_thread else AsyncReadWriteLock
        return kind(path, is_singleton=False)
    except _SYNC_LOCK_ERRORS as exc:
        _sync_lock_unavailable(path, exc, refused, reader=not write)


def _data_root_locks(
    data_root: Path, refused: type[RuntimeError], *, unmarked_reader: bool
) -> bool:
    """True when *data_root* can lock files; False where an unmarked reader runs; else raise."""
    try:
        data_root.mkdir(parents=True, exist_ok=True)
        _require_locking(data_root)
    except _NoHardLinksError as exc:
        if not unmarked_reader:
            _sync_lock_unavailable(data_root, exc, refused, refusal=_DATA_ROOT_UNLOCKABLE)
        # A reset cannot open the lock on this filesystem either, so it refuses.
        log.warning(_SYNC_LOCK_REFUSED, data_root, exc)
        return False
    except _SYNC_LOCK_ERRORS as exc:
        _sync_lock_unavailable(
            data_root, exc, refused, reader=unmarked_reader, refusal=_DATA_ROOT_UNLOCKABLE
        )
    return True


def refuse_where_a_sync_cannot_lock(data_root: Path) -> None:
    """Raise the error a sync raises when it cannot open or take the sync lock of *data_root*.

    The lock is not held on return, and a busy lock is not waited for.
    """
    lock = _open_sync_lock(
        data_root, write=False, on_caller_thread=True, refused=LibraryUnlockableError
    )
    if lock is None:
        return
    try:
        # SQLite reads the lock file at the take, so a file that is not a lock fails here.
        lock.acquire_read(blocking=False)
    except FileLockTimeout:
        # A reset holds the lock, so the lock works; the sync waits for the reset.
        pass
    except _SYNC_LOCK_ERRORS as exc:
        _sync_lock_unavailable(Path(lock.lock_file), exc, LibraryUnlockableError, reader=True)
    finally:
        _close_sync_lock(lock)


def _close_sync_lock(lock: ReadWriteLock) -> None:
    """Close *lock*; a close that fails only warns, so the caller keeps its own result."""
    try:
        lock.close()
    except _SYNC_LOCK_ERRORS as exc:
        log.warning(_SYNC_LOCK_NOT_CLOSED, lock.lock_file, exc)


def _require_locking(data_root: Path) -> None:
    """Raise ``LockingUnsupportedError`` when a lock nobody else holds still reports busy."""
    # Unique per call: a probe shared with another thread or host would read its hold as busy.
    probe_path = data_root / f"{_SYNC_PROBE_PREFIX}{uuid.uuid4().hex}"
    try:
        with closing(ReadWriteLock(probe_path, is_singleton=False)) as probe:
            probe.acquire_write(timeout=_PROBE_WAIT_S)
    except FileLockTimeout:
        raise _locking_unsupported(data_root) from None
    except OSError as exc:
        if not _hard_link_refused(exc):
            raise
        disk = _HARD_LINK_DISKS.get(sys.platform, _LOCAL_DISK)
        raise for_client(_NoHardLinksError(_NO_HARD_LINKS.format(disk=disk))) from exc
    finally:
        _remove_probe(probe_path)


def _hard_link_refused(error: OSError) -> bool:
    """True when *error* is the lock's hard link, refused by a filesystem that has none."""
    # Only a call on two paths sets filename2, and the link is the lock's only such call.
    return error.errno == errno.ENOTSUP and error.filename2 is not None


@contextmanager
def _enolck_as_unsupported(directory: Path) -> Generator[None, None, None]:
    """Raise ``LockingUnsupportedError`` for a file lock the filesystem refuses with ENOLCK."""
    try:
        yield
    except OSError as exc:
        if exc.errno != errno.ENOLCK:
            raise
        raise _locking_unsupported(directory) from exc


def _locking_unsupported(directory: Path) -> LockingUnsupportedError:
    """The refusal of a *directory* whose filesystem cannot lock files."""
    return for_client(
        LockingUnsupportedError(_NO_LOCKING.format(path=directory)),
        _NO_LOCKING.format(path=_DATA_FOLDER),
    )


def library_not_writable(
    lancedb_dir: Path, error: Exception, *, name_the_file: bool = False
) -> LibraryUnlockableError:
    """The refusal of a write that *error* stopped in the library at *lancedb_dir*."""
    cause = _cause_text(error)
    # Only an OSError can name a file; a client never reads the name.
    named = error.filename if name_the_file and isinstance(error, OSError) else None
    local_cause = cause if named is None else f"{cause}: {str(named)!r}"
    # Only the words of the operating system are sure to name no file.
    safe = isinstance(error, OSError) and error.strerror is not None
    return for_client(
        LibraryUnlockableError(
            _CANNOT_WRITE.format(
                where=f" at {lancedb_dir}", cause=f": {local_cause}", folder="this folder"
            )
        ),
        _CANNOT_WRITE.format(where="", cause=f": {cause}" if safe else "", folder="its folder"),
    )


@contextmanager
def refusing_an_unwritable_library(folder: Path) -> Generator[None, None, None]:
    """Turn a write that the block may not make into the refusal of the library."""
    try:
        yield
    except OSError as exc:
        if exc.errno not in WRITE_REFUSED_ERRNOS:
            raise
        raise library_not_writable(folder, exc, name_the_file=True) from exc


@contextmanager
def refusing_a_full_disk(folder: Path) -> Generator[None, None, None]:
    """Turn a write that a full disk stops in the block into the refusal of the library."""
    try:
        yield
    except LibraryRefusedError:
        raise
    except (OSError, RuntimeError) as exc:
        full = _full_disk_error(exc)
        if full is None:
            raise
        raise library_not_writable(folder, full) from exc


def _full_disk_error(error: Exception) -> OSError | None:
    """The system's error for the full disk that *error* reports, or None for any other."""
    text = str(error)
    for code in _FULL_DISK_ERRNOS:
        words = os.strerror(code)
        # Windows has no words for a quota, and its filler matches unrelated errors.
        worded = words in text and not (sys.platform == "win32" and code == errno.EDQUOT)
        if (isinstance(error, OSError) and error.errno == code) or worded:
            return OSError(code, words)
    # Code under Python reports a Windows disk error by its number alone.
    if sys.platform == "win32" and any(mark in text for mark in _FULL_DISK_WINDOWS):
        return OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
    return None


def _remove_probe(probe_path: Path) -> None:
    """Delete a lock probe; a leftover probe is harmless, so a failure only warns."""
    try:
        probe_path.unlink(missing_ok=True)
    except OSError as exc:
        log.warning(_PROBE_LEFT, probe_path, exc)


def _sync_lock_unavailable(
    path: Path,
    error: Exception,
    refused: type[RuntimeError],
    *,
    reader: bool = False,
    refusal: str = _SYNC_LOCK_UNKNOWN,
) -> NoReturn:
    """Raise *refused* with the text for a *reader* or a writer that cannot lock *path*."""
    text = _SYNC_REFUSED if reader else refusal
    advice = _sync_advice(path, error)
    words = {"again": _AGAIN[refused], "error": _cause_text(error)}
    # A client reads the name of the lock, never where the data folder is.
    named = _LOCK_FOR_A_CLIENT / path.name if path.suffix == ".lock" else _LOCK_FOR_A_CLIENT
    shown = text.format(path=named, advice=_sync_advice(named, error), **words)
    raise for_client(refused(text.format(path=path, advice=advice, **words)), shown) from error


def _cause_text(error: Exception) -> str:
    """The operating system's words for *error*, without the file that it names."""
    # The file can be the lock probe, whose name means nothing to the user.
    if isinstance(error, OSError) and error.strerror is not None:
        return f"[Errno {error.errno}] {error.strerror}"
    return str(error)


def _sync_advice(path: Path, error: Exception) -> str:
    """What to do about *error*, which stopped a sync from locking *path*."""
    # SQLite raises the bare DatabaseError for a file that is not one of its databases.
    if path.name == _SYNC_LOCK_NAME and type(error) is sqlite3.DatabaseError:
        return _DELETE_SYNC_LOCK.format(path=path)
    code = error.errno if isinstance(error, OSError) else None
    return _SYNC_ADVICE_BY_ERRNO.get(code, _FIX_THE_CAUSE).format(path=path)


def _raise_cancel_behind(error: Exception) -> None:
    """Raise the cancel that *error* replaced, when it replaced one."""
    # filelock raises a failed take or close in place of the cancel that interrupted it.
    if isinstance(error.__context__, asyncio.CancelledError):
        raise error.__context__ from None


class _SyncLockAttempt:
    """One try at a side of the sync lock, *seconds* long at most; ``busy`` is how it failed."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.busy: FileLockTimeout | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _kind: object, error: BaseException | None, _traceback: object) -> bool:
        if isinstance(error, _SYNC_LOCK_ERRORS):
            _raise_cancel_behind(error)
        # Only a busy lock is waited out.
        if isinstance(error, FileLockTimeout):
            self.busy = error
        return self.busy is not None


def _sync_lock_wait(cancel: CancelSignal | None) -> Iterator[_SyncLockAttempt]:
    """Every wait for the sync lock or the sync turn: yield attempts until one takes it.

    The caller takes the lock inside the ``with`` of each attempt, for its ``seconds``.
    *cancel* is read after every attempt, the one that took the lock included: a set
    *cancel* raises ``SyncMarkWaitCancelledError``, and the caller closes the lock.
    """
    while True:
        attempt = _SyncLockAttempt(_SYNC_TAKE_SLICE_S)
        yield attempt
        if _is_set(cancel):
            raise SyncMarkWaitCancelledError
        if attempt.busy is None:
            return


def _is_set(cancel: CancelSignal | None) -> bool:
    return cancel is not None and cancel.is_set()


@asynccontextmanager
async def sync_running(
    data_root: Path, cancel: CancelSignal | None = None
) -> AsyncGenerator[bool, None]:
    """Mark a sync or import running on *data_root*, across processes; they share the mark.

    The wait for a reset to finish runs off the event loop. A *cancel* that is set
    during that wait, or when the mark is taken, raises ``asyncio.CancelledError``:
    the block does not run and the mark is free. The block gets False when the
    filesystem cannot hold the mark, and runs unmarked.
    """
    # Opening the lock reads and writes files, so it runs off the event loop too.
    lock = await asyncio.to_thread(
        _open_sync_lock, data_root, write=False, refused=LibraryUnlockableError
    )
    if lock is None:
        yield False
        return
    try:
        try:
            for attempt in _sync_lock_wait(cancel):
                with attempt:
                    await lock.acquire_read(timeout=attempt.seconds)
        except SyncMarkWaitCancelledError:
            raise asyncio.CancelledError from None
        except _SYNC_LOCK_ERRORS as exc:
            _sync_lock_unavailable(Path(lock.lock_file), exc, LibraryUnlockableError, reader=True)
        yield True
    finally:
        try:
            await lock.close()
        except _SYNC_LOCK_ERRORS as exc:
            # Logged only: the block keeps its own result, error or cancel.
            log.warning(_SYNC_LOCK_NOT_CLOSED, lock.lock_file, exc)
            # filelock keeps the worker thread of a lock whose close raised; wait until it ends.
            await asyncio.to_thread(lock.executor.shutdown)
            _raise_cancel_behind(exc)


@dataclass(frozen=True)
class SyncTurnOwner:
    """The process that holds the sync turn of a data root, and what started its sync."""

    started_by: str
    pid: int


def sync_wait_message(owner: SyncTurnOwner | None) -> str:
    """What a sync that waits for the turn tells the user, naming *owner* when it is known."""
    if owner is None:
        return _SYNC_WAIT_UNNAMED
    return _SYNC_WAIT_NAMED.format(started_by=owner.started_by, pid=owner.pid)


def read_sync_turn_owner(data_root: Path) -> SyncTurnOwner | None:
    """The recorded holder of *data_root*'s sync turn, or None when absent, unreadable or dead.

    A holder killed with SIGKILL leaves its record, and the next holder replaces it only
    after it takes the turn. A record whose process is gone is not the holder, so it reads
    as no owner. ``psutil.pid_exists`` does the check on POSIX and on Windows.
    """
    try:
        payload = json.loads((data_root / SYNC_TURN_OWNER_NAME).read_text(encoding="utf-8"))
        owner = SyncTurnOwner(started_by=str(payload["started_by"]), pid=int(payload["pid"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return owner if psutil.pid_exists(owner.pid) else None


def _record_turn_owner(data_root: Path, started_by: str) -> None:
    """Write who holds the turn; the record only names the holder, so a failure only warns."""
    path = data_root / SYNC_TURN_OWNER_NAME
    try:
        path.write_text(
            json.dumps({"started_by": started_by, "pid": os.getpid()}), encoding="utf-8"
        )
    except OSError as exc:
        log.warning(_TURN_OWNER_NOT_WRITTEN, path, exc)


def _clear_turn_owner(data_root: Path) -> None:
    """Delete the holder record before the turn is freed; a failure only warns."""
    path = data_root / SYNC_TURN_OWNER_NAME
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        log.warning(_TURN_OWNER_NOT_REMOVED, path, exc)


@asynccontextmanager
async def sync_turn(
    data_root: Path,
    cancel: CancelSignal | None,
    *,
    started_by: str,
    on_wait: Callable[[SyncTurnOwner | None], None],
) -> AsyncGenerator[None, None]:
    """Hold *data_root*'s sync turn: one sync at a time plans and runs, across processes.

    A sync that finds the turn held calls *on_wait* once with the holder, then waits
    with no time limit. The OS frees the turn when its holder exits, however it died.
    A *cancel* that is set during the wait raises ``asyncio.CancelledError``: the block
    does not run and the turn is free.
    """
    lock = AsyncFileLock(data_root / _SYNC_TURN_LOCK_NAME)
    try:
        try:
            told = False
            for attempt in _sync_lock_wait(cancel):
                with attempt:
                    await lock.acquire(timeout=attempt.seconds)
                if attempt.busy is not None and not told:
                    told = True
                    on_wait(await asyncio.to_thread(read_sync_turn_owner, data_root))
        except SyncMarkWaitCancelledError:
            raise asyncio.CancelledError from None
        except _SYNC_LOCK_ERRORS as exc:
            _sync_lock_unavailable(Path(lock.lock_file), exc, LibraryUnlockableError, reader=True)
        await asyncio.to_thread(_record_turn_owner, data_root, started_by)
        yield
    finally:
        if lock.is_locked:
            await asyncio.to_thread(_clear_turn_owner, data_root)
            await lock.release()


@contextmanager
def source_keys_in_use(
    data_root: Path, cancel: CancelSignal | None = None
) -> Generator[None, None, None]:
    """Hold the sync mark of *data_root* for a block that reads and writes source keys.

    Waits while a reset holds syncs off. A *cancel* that is
    set during that wait, or when the mark is taken, raises
    ``SyncMarkWaitCancelledError``: the block does not run and the mark is free.
    """
    lock = _open_sync_lock(
        data_root, write=False, on_caller_thread=True, refused=LibraryUnlockableError
    )
    if lock is None:
        yield
        return
    try:
        try:
            for attempt in _sync_lock_wait(cancel):
                with attempt:
                    lock.acquire_read(timeout=attempt.seconds)
        except _SYNC_LOCK_ERRORS as exc:
            if _is_set(cancel):
                raise SyncMarkWaitCancelledError from None
            _sync_lock_unavailable(Path(lock.lock_file), exc, LibraryUnlockableError, reader=True)
        yield
    finally:
        _close_sync_lock(lock)


@contextmanager
def _no_sync_running(data_root: Path) -> Generator[None, None, None]:
    """Keep syncs off *data_root* for the block; raise ``ResetRefusedError`` unless it can."""
    try:
        lock = _open_sync_lock(data_root, write=True)
    except LockingUnsupportedError as exc:
        raise ResetRefusedError(str(exc)) from exc
    with closing(lock):
        try:
            lock.acquire_write(blocking=False)
        except FileLockTimeout:
            raise ResetRefusedError(f"{_SYNC_RUNNING} {_RESET_WHEN_DONE}") from None
        except _SYNC_LOCK_ERRORS as exc:
            _sync_lock_unavailable(Path(lock.lock_file), exc, ResetRefusedError)
        yield


def library_held_for_reset(config: Config) -> AbstractContextManager[None]:
    """Keep syncs off *config*'s data root for the block of a reset, with no wait.

    A sync that runs, or a sync lock that cannot be taken, raises ``ResetRefusedError``.
    """
    return _no_sync_running(config.data_root)


@contextmanager
def write_lock(
    lancedb_dir: Path | None = None, timeout: float | None = LOCK_TIMEOUT
) -> Generator[None, None, None]:
    """Acquire the cross-process file lock then the in-process mutex.

    The file lock lives next to the store's data, so cross-process writers
    coordinate only when they lock the *same* directory: callers pass their
    store's ``lancedb_dir`` (a per-instance ``Lilbee`` uses its own dir).
    ``None`` falls back to the global ``cfg.lancedb_dir``.

    The two stages share one budget: the time spent waiting on the file lock is
    deducted before waiting on the mutex (plus a small ``_MUTEX_MIN_WAIT`` floor),
    so a 30s request cannot stall for roughly twice that. A *timeout* of None
    waits for both without a deadline.
    """
    path = _lock_path(lancedb_dir)
    change = _thread_change
    if change.holds == path:
        with refusing_a_full_disk(path.parent):
            yield
        return
    unstarted = bool(change.depth) and not change.began
    with _held(path, _write_mutex, timeout, "write lock", ends_at_a_stop=unstarted):
        if not change.depth:
            yield
            return
        if unstarted:
            _changes.begin()
            change.began = True
        change.holds = path
        try:
            yield
        finally:
            change.holds = None


@contextmanager
def crawl_pages_lock(
    lancedb_dir: Path, timeout: float | None = LOCK_TIMEOUT
) -> Generator[None, None, None]:
    """Hold the lock of the crawl page table in *lancedb_dir*: a file lock, then a mutex.

    It is apart from ``write_lock``, so a page save never waits for a sync batch. A
    holder may take ``write_lock`` inside it; a holder of ``write_lock`` never takes it.
    """
    with _held(lancedb_dir / _CRAWL_PAGES_LOCK_NAME, _crawl_pages_mutex, timeout, "crawl lock"):
        yield


@contextmanager
def whole_change() -> Generator[None, None, None]:
    """Make the writes of the block one change of the library.

    It begins at its first ``write_lock``. A stop ends the wait for that lock, and the
    exit of the process waits for a change that has begun.
    """
    change = _thread_change
    change.depth += 1
    try:
        yield
    finally:
        change.depth -= 1
        if not change.depth and change.began:
            change.began = False
            _changes.end()


def give_up_unstarted_changes() -> None:
    """End the wait of each change that has written nothing: the process is stopping."""
    _changes.stop_asked = True


def wait_for_changes_again() -> None:
    """Undo ``give_up_unstarted_changes``."""
    _changes.stop_asked = False


def _stopping() -> LibraryRefusedError:
    return for_client(LibraryRefusedError("lilbee is stopping, so nothing was changed."))


def _taken(take: Callable[[float], bool], deadline: float | None, ends_at_a_stop: bool) -> bool:
    """Call *take* with the seconds left until *deadline*; False when they run out.

    A wait that *ends_at_a_stop* runs in slices, and a stop ends it with the refusal.
    A free lock is taken also after a stop.
    """
    while True:
        left = _NO_DEADLINE if deadline is None else max(0.0, deadline - time.monotonic())
        if not ends_at_a_stop:
            return take(left)
        if take(_SYNC_TAKE_SLICE_S if left == _NO_DEADLINE else min(left, _SYNC_TAKE_SLICE_S)):
            return True
        if _changes.stop_asked:
            raise _stopping()
        if left != _NO_DEADLINE and left <= _SYNC_TAKE_SLICE_S:
            return False


def _take_file(flock: FileLock, seconds: float) -> bool:
    try:
        flock.acquire(timeout=seconds)
    except FileLockTimeout:
        return False
    return True


def finish_writes_for_exit(timeout: float | None = None) -> bool:
    """Wait for each library write that a live thread has in work, and let no other begin.

    It is for a process that ends next: the locks stay closed. The crawl lock and the
    changes close first, because their holders can still take the write lock. False when
    a write is still in work after *timeout* seconds; None waits without a limit.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    # A list, so each one closes also after an earlier one ran out of time.
    ended = [
        _crawl_pages_mutex.close(deadline),
        _changes.close(deadline),
        _write_mutex.close(deadline),
    ]
    return all(ended)


def finish_writes_at_a_deadline() -> None:
    """``finish_writes_for_exit`` for an exit that must end: a write past the limit is cut."""
    if not finish_writes_for_exit(EXIT_WRITE_LIMIT_S):
        # A full stderr that nobody reads blocks the log call, and the exit must not wait on it.
        warn = threading.Thread(
            target=log.warning, args=(_WRITE_CUT, EXIT_WRITE_LIMIT_S), daemon=True
        )
        warn.start()
        warn.join(_CUT_WARNING_WAIT_S)


@contextmanager
def _held(
    lock_path: Path,
    mutex: _WriteMutex,
    timeout: float | None,
    name: str,
    *,
    ends_at_a_stop: bool = False,
) -> Generator[None, None, None]:
    """Hold the file lock at *lock_path*, then *mutex*, within one *timeout* for both.

    A timeout on the mutex names the lock as *name*. A lock file that cannot be made or
    opened raises ``LibraryUnlockableError``.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    # The first write to a per-instance store can run before its data dir exists;
    # the file lock cannot be created in a missing directory.
    flock = FileLock(lock_path)
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with _enolck_as_unsupported(lock_path.parent):
            locked = _taken(functools.partial(_take_file, flock), deadline, ends_at_a_stop)
    except OSError as exc:
        raise library_not_writable(lock_path.parent, exc) from exc
    if not locked:
        raise for_client(LockTimeoutError("Timed out waiting for exclusive file lock"))
    try:
        # Floor the mutex budget so a file lock that wins right at the deadline
        # still gets a brief blocking attempt instead of a zero-timeout poll that
        # spuriously fails when another thread holds the mutex for an instant.
        floor = None if deadline is None else max(deadline, time.monotonic() + _MUTEX_MIN_WAIT)
        acquired = _taken(mutex.acquire, floor, ends_at_a_stop)
        if not acquired:
            raise for_client(LockTimeoutError(f"Timed out waiting for {name}"))
        try:
            with refusing_a_full_disk(lock_path.parent):
                yield
        finally:
            mutex.release()
    finally:
        flock.release()
