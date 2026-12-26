"""Bind a spawned llama-swap's lifetime to this process, so a crash cannot orphan it.

A graceful exit tears the fleet down and a stale engine is reaped on the next
launch; this closes the window between, when lilbee dies without cleanup (SIGKILL,
segfault, closed terminal). Each platform binds differently and falls back to the
next-launch reap when its primitive is unavailable, so a failure here never fails
a spawn:

* Linux, macOS and other POSIX hosts: a death pipe (see
  :func:`_watch_via_death_pipe`).
* Windows: a kill-on-close job object whose handle is held for the process life.

A spawn passes no ``preexec_fn``: that would run Python, and every at-fork hook of
the loaded libraries, in a fork of this process before the exec.
``processfamily`` covers only prctl+job (needs pywin32, skips macOS), so the
binding stays custom.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# prctl(2) PR_SET_PDEATHSIG=1, with SIGTERM so the child runs its own shutdown.
_PR_SET_PDEATHSIG = 1
_PDEATHSIG = 15

_libc: ctypes.CDLL | None = None
if sys.platform.startswith("linux"):  # pragma: no cover - Linux only
    try:
        _libc = ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:
        _libc = None

# Windows job-object constants (winnt.h).
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_OBJECT_EXTENDED_LIMIT_CLASS = 9
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001

# Live death-pipe write ends, keyed by guarded pid. os.pipe() returns bare fds the
# GC never closes, so this is the only handle to close one deliberately (on child
# stop) or leave for the kernel to close on our death (which fires the binding).
_death_pipe_write_fds: dict[int, int] = {}

_DEATH_PIPE_WATCHER = Path(__file__).with_name("death_pipe_watch.sh")
"""The watcher script; it takes the pid as its argument, never as script text."""

_UNBOUND = (
    "Could not bind an engine program to this process, so it can outlive lilbee. The next run "
    "that starts an engine in this folder stops a llama-swap that has no record or does not "
    "answer, and keeps one that answers. No run stops a leftover device probe or model check "
    "server."
)


def bind_lifetime_to_parent(parent_pid: int) -> None:
    """Bind this process's lifetime to *parent_pid*, where the kernel supports it.

    For a process lilbee spawned that holds resources of its own (an ingest
    worker owns a GPU fleet): orphaning one leaves the card allocated with
    nothing left to release it. A no-op off Linux. Exits when the parent is
    already gone, which the death signal alone would miss.
    """
    if _libc is not None:
        _libc.prctl(_PR_SET_PDEATHSIG, _PDEATHSIG, 0, 0, 0)
    if os.getppid() != parent_pid:
        raise SystemExit(1)


def _close_death_pipes_in_forked_child() -> None:
    """Close the parent's death-pipe write ends in a forked child."""
    held = list(_death_pipe_write_fds.values())
    _death_pipe_write_fds.clear()
    for write_fd in held:
        with contextlib.suppress(OSError):
            os.close(write_fd)


if hasattr(os, "register_at_fork"):  # pragma: no cover - absent on Windows
    os.register_at_fork(after_in_child=_close_death_pipes_in_forked_child)


def _assign_to_kill_on_close_job(pid: int) -> None:  # pragma: no cover - Windows only
    """Put *pid* in a kill-on-close job object.

    The job handle is deliberately leaked: holding it open is what kills the child
    when this process ends, and the OS reclaims it then.
    """
    # windll is a Windows-only loader absent from other platforms' stubs; the
    # Any alias keeps the checker quiet without an attr-defined ignore.
    ct: Any = ctypes
    kernel32 = ct.windll.kernel32

    class JobObjectBasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in ("r", "w", "o", "rb", "wb", "ob")]

    class JobObjectExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JobObjectBasicLimitInformation),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise OSError("CreateJobObjectW failed")
    info = JobObjectExtendedLimitInformation()
    info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(
        job, _JOB_OBJECT_EXTENDED_LIMIT_CLASS, ctypes.byref(info), ctypes.sizeof(info)
    ):
        raise OSError("SetInformationJobObject failed")
    handle = kernel32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
    if not handle:
        raise OSError("OpenProcess failed")
    try:
        if not kernel32.AssignProcessToJobObject(job, handle):
            raise OSError("AssignProcessToJobObject failed")
    finally:
        kernel32.CloseHandle(handle)


def _watch_via_death_pipe(pid: int) -> None:
    """Signal *pid* from a detached ``sh`` watcher script once this process dies.

    Portable stand-in for prctl/job objects: we hold the pipe's write end until the
    child stops or we die, and the watcher (reading the read end as its stdin)
    signals *pid* at EOF without a line, which is our death. The write end is
    O_CLOEXEC, so exec'd children never inherit it, and a forked child closes its
    copy at the fork.

    The read end is passed as the watcher's stdin rather than redirected with
    ``<&N``: dash mis-dups a multi-digit fd there, silently binding the wrong one.
    Best-effort; ``kill -0`` skips an already-dead pid.
    """
    if not _DEATH_PIPE_WATCHER.is_file():
        log.info(_UNBOUND)
        return
    try:
        read_fd, write_fd = os.pipe()
    except OSError:
        log.info(_UNBOUND)
        return
    try:
        subprocess.Popen(  # noqa: S603 - a fixed script and a pid
            ["/bin/sh", str(_DEATH_PIPE_WATCHER), str(pid)],
            stdin=read_fd,
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        os.close(write_fd)
        log.info(_UNBOUND)
    else:
        # A crashed-without-release child can leave a stale entry the OS recycles
        # this pid into; close it before the overwrite so it never leaks.
        release_death_pipe(pid)
        _death_pipe_write_fds[pid] = write_fd
    finally:
        os.close(read_fd)


def release_death_pipe(pid: int) -> None:
    """Tell the watcher of *pid* to exit without a signal, and close its death pipe.

    Called after the guarded child is stopped while this process lives on (fleet
    reload / model switch). The pid can name a new process by then.
    A no-op for a pid with no death pipe (Windows, or already released).
    """
    write_fd = _death_pipe_write_fds.pop(pid, None)
    if write_fd is not None:
        # A line means released; a watcher that is gone leaves a broken pipe.
        with contextlib.suppress(OSError):
            os.write(write_fd, b"\n")
        with contextlib.suppress(OSError):
            os.close(write_fd)


def spawn_bound_child(
    argv: list[str],
    *,
    bind_lifetime: bool = True,
    **popen_kwargs: Any,
) -> subprocess.Popen[Any]:
    """Spawn *argv*, by default bound to this process's lifetime.

    ``bind_lifetime`` is False when something other than this process ends the
    child (the engine reaper, or nothing for a keep-warm engine). A caller that
    ends a bound child itself calls :func:`release_death_pipe` afterwards.

    Pass ``start_new_session=True`` to also put the child in its own group; the
    binding does not depend on it.
    """
    proc = subprocess.Popen(argv, **popen_kwargs)  # noqa: S603 - the caller's resolved argv
    if not bind_lifetime:
        return proc
    if sys.platform == "win32":
        try:
            _assign_to_kill_on_close_job(proc.pid)
        except OSError:
            log.info(_UNBOUND)
    else:
        _watch_via_death_pipe(proc.pid)
    return proc
