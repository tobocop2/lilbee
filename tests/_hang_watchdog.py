"""Dump every thread's stack when a test wedges, before any timeout ends it.

Two timers guard each test, both armed by ``LILBEE_TEST_HANG_DUMP_S``.

The early dump is a Python timer at 75% of the test's pytest-timeout. It writes
every thread's stack, the open file descriptors with their targets and the
POSIX locks the process holds, to the dump file and to the real stderr, so the
text reaches the job log while the test is still stuck. pytest-timeout ends a
wedged test at its limit and the CI job can be cancelled soon after, so a dump
that waits for a later limit never lands (the 90 s limit this file once used
sat above the 60 s pytest-timeout and never fired). The early dump does not
stop the test; pytest-timeout still reports it.

The backstop is ``faulthandler.dump_traceback_later``: a C thread that walks
the interpreter's thread states without the GIL. If a native call holds the GIL
(seen on Windows py3.13), no Python timer runs, pytest-timeout cannot fire, and
the worker hangs until the job's ``timeout-minutes``. The backstop dumps the
stacks and ``_exit``\\s the worker so the run fails fast.

Both timers start at the setup of a test, only in the process that runs it.
The backstop stops when the teardown starts. pytest-timeout still counts in the
teardown of a test that passed, so the early dump stays armed until the
finalizers of that test return. A failed setup or call stops pytest-timeout,
so the early dump stops and the backstop is armed again for the teardown of
that test, and the header it writes is cut from the file then.
Under xdist the controller runs no test, so a run that stalls outside a
test's window, for example while a session fixture tears down after the
last test, hangs until ``timeout-minutes`` with every
dump file empty. The controller therefore re-arms a stall timer on every test
report it receives. When no report arrives for ``_STALL_FACTOR`` times the
backstop, it first signals each worker to dump its stacks to
``hang-stall-<workerid>.txt``. No test clears that file: a stalled test that
ends after the signal clears only its own dump file. The controller then writes
the last failures that it received to its own dump file, because a run that
exits here prints no summary. Last, it dumps its own stacks and ``_exit``\\s, so
the run fails with every stack.
The first test report starts that timer, so a slow collection is not a stall.

``LILBEE_TEST_HANG_TEARDOWN_S`` sets the window for that teardown backstop.
When unset, it equals ``LILBEE_TEST_HANG_DUMP_S``.

Unset or ``0`` is a no-op, so local runs are untouched. Dumps go to
``hang-<workerid>.txt`` in ``LILBEE_TEST_HANG_DUMP_DIR``, else in the
``hang-dumps`` folder of the run's own pytest temp folder, so concurrent runs
keep their own dumps. A run that a test starts inherits ``PYTEST_CURRENT_TEST``
and ignores ``LILBEE_TEST_HANG_DUMP_DIR``, so it never opens the parent run's
files. The run's header names the folder. The next test's
setup truncates the file, so the copy on stderr is the one that lasts.
"""

from __future__ import annotations

import faulthandler
import os
import signal
import sys
import threading
from collections.abc import Generator
from pathlib import Path
from typing import TextIO

import psutil
import pytest

_ENV_SECONDS = "LILBEE_TEST_HANG_DUMP_S"
_ENV_DIR = "LILBEE_TEST_HANG_DUMP_DIR"
_ENV_TEARDOWN_SECONDS = "LILBEE_TEST_HANG_TEARDOWN_S"
# Set by pytest while a test runs, so a run that a test starts inherits it.
_ENV_CURRENT_TEST = "PYTEST_CURRENT_TEST"

# The early dump fires at this share of the test's own timeout.
_EARLY_SHARE = 0.75
_FD_SCAN_LIMIT = 1024
# Seconds the backstop waits past a test's own timeout, so that pytest-timeout fires first.
_BACKSTOP_MARGIN_S = 30.0
# The controller stall limit, as a multiple of the per-test backstop.
_STALL_FACTOR = 4
# The workers dump before the controller exits, so their stacks are on disk.
_STALL_EXIT_GRACE_S = 5.0
# A stalled run writes this many failures, the last ones, and this much of the end of each.
_FAILURES_SHOWN = 50
_FAILURE_CHARS = 8000
# A worker dumps its stacks on this signal. Windows has no SIGUSR1.
_WORKER_DUMP_SIGNAL: signal.Signals | None = getattr(signal, "SIGUSR1", None)
_XDIST_CONTROLLER_PLUGIN = "dsession"
# Set on a node once one of its phases fails.
_PHASE_FAILED = pytest.StashKey[bool]()
# The run's dump folder, set when the watchdog is on.
_DUMP_DIR = pytest.StashKey[Path]()
_DUMP_DIRNAME = "hang-dumps"

# The open dump-file handle. faulthandler writes to its raw fd from a C thread,
# so it must outlive every test; keep a module reference so it is not closed.
_dump_handle: TextIO | None = None
# A worker's file for the dump on the controller's signal.
_stall_handle: TextIO | None = None
_timeout_s = 0.0
_teardown_s = 0.0
_early_timer: threading.Timer | None = None
_early_fired = threading.Event()
_stall_s = 0.0
_stall_timer: threading.Timer | None = None
# The controller's text of each failed phase, for a run that ends without a summary.
_failures: list[str] = []


def _worker_id(config: pytest.Config) -> str:
    """xdist worker id (``gw0``), or ``master`` when running single-process."""
    return getattr(config, "workerinput", {}).get("workerid", "master")


def _test_timeout_s(item: pytest.Item) -> float:
    """The pytest-timeout limit for this test, or 0 when it has none."""
    marker = item.get_closest_marker("timeout")
    if marker is not None:
        raw = marker.args[0] if marker.args else marker.kwargs.get("timeout")
    else:
        raw = item.config.getoption("timeout", None) or item.config.getini("timeout")
    try:
        return float(raw or 0)
    except (TypeError, ValueError):
        return 0.0


def _backstop_s(own_timeout: float) -> float:
    """The backstop for a test: the env limit, or its own timeout plus the margin if longer.

    The margin keeps the backstop behind pytest-timeout, which then reports the stuck test
    before the worker exits. Without a timeout of its own, a test gets the env limit.
    """
    if own_timeout <= 0:
        return _timeout_s
    return max(_timeout_s, own_timeout + _BACKSTOP_MARGIN_S)


def _fd_lines() -> list[str]:
    """One line per open descriptor: number and what it points at."""
    lines = []
    for fd in range(_FD_SCAN_LIMIT):
        try:
            os.fstat(fd)
        except OSError:
            continue
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            target = _fd_path_fallback(fd)
        lines.append(f"  fd {fd}: {target}")
    return lines


def _fd_path_fallback(fd: int) -> str:
    try:
        import fcntl

        return os.fsdecode(fcntl.fcntl(fd, getattr(fcntl, "F_GETPATH", 50), b"\0" * 1024)).split(
            "\0", 1
        )[0]
    except (ImportError, OSError, ValueError):
        return "(path unknown)"


def _lock_lines() -> list[str]:
    """POSIX and flock locks held by this process (Linux; empty elsewhere)."""
    try:
        text = Path("/proc/locks").read_text(encoding="utf-8")
    except OSError:
        return []
    pid = f" {os.getpid()} "
    return [f"  {line}" for line in text.splitlines() if pid in line]


def _write_state(out: TextIO, nodeid: str, delay: float) -> None:
    out.write(f"hang dump: {nodeid} still running after {delay:.0f}s\n")
    out.write("open file descriptors:\n" + "\n".join(_fd_lines()) + "\n")
    out.write("locks held by this process:\n" + "\n".join(_lock_lines() or ["  none"]) + "\n")
    out.write("all thread stacks:\n")
    out.flush()
    faulthandler.dump_traceback(file=out, all_threads=True)
    out.flush()


def _early_dump(config: pytest.Config, nodeid: str, delay: float) -> None:
    handle = _dump_handle
    if handle is None:
        return
    _early_fired.set()
    _write_state(handle, nodeid, delay)
    # Capture would swallow stderr; suspend it so the text reaches the job log.
    capman = config.pluginmanager.getplugin("capturemanager")
    try:
        if capman is None:
            _write_state(sys.stderr, nodeid, delay)
        else:
            with capman.global_and_fixture_disabled():
                _write_state(sys.stderr, nodeid, delay)
    except (OSError, ValueError):
        pass  # The file already holds the dump; a closed stderr must not mask the hang.


def _failure_text(report: pytest.TestReport) -> str:
    """The failed phase and the end of its text, which holds the error."""
    text = report.longreprtext
    cut = len(text) - _FAILURE_CHARS
    note = f"({cut} characters left out)\n" if cut > 0 else ""
    return f"FAILED {report.nodeid} ({report.when})\n{note}{text[-_FAILURE_CHARS:]}\n"


def _signal_workers() -> None:
    """Ask every worker, a child of the controller, for its stacks."""
    if _WORKER_DUMP_SIGNAL is None:
        return
    for child in psutil.Process().children():
        try:
            os.kill(child.pid, _WORKER_DUMP_SIGNAL)
        except OSError:
            continue  # The worker exited between the listing and the signal.


def _report_stall(last_report: str) -> None:
    """Get the stacks of the workers, then write the last failures to the dump file."""
    handle = _dump_handle
    if handle is None:
        return
    # First, because a failed write must not cost the stacks.
    _signal_workers()
    handle.write(f"no test report for {_stall_s:.0f}s after {last_report}; dumping stacks\n")
    left_out = len(_failures) - _FAILURES_SHOWN
    if left_out > 0:
        handle.write(f"{left_out} earlier failures left out\n")
    handle.writelines(_failures[-_FAILURES_SHOWN:])
    handle.flush()


def _arm_stall(last_report: str) -> None:
    """Restart the controller's stall timers from now."""
    global _stall_timer
    handle = _dump_handle
    if handle is None:
        return
    if _stall_timer is not None:
        _stall_timer.cancel()
    _stall_timer = threading.Timer(_stall_s, _report_stall, (last_report,))
    _stall_timer.daemon = True
    _stall_timer.start()
    faulthandler.dump_traceback_later(_stall_s + _STALL_EXIT_GRACE_S, file=handle, exit=True)


def _cancel_stall() -> None:
    global _stall_s, _stall_timer
    if _stall_timer is not None:
        _stall_timer.cancel()
        _stall_timer = None
    if _stall_s > 0:
        faulthandler.cancel_dump_traceback_later()
        _stall_s = 0.0


def _run_dump_dir(config: pytest.Config) -> Path:
    """The folder from ``LILBEE_TEST_HANG_DUMP_DIR``, else one in the run's temp folder.

    A run that a test starts does not use the variable: it names the parent run's folder.
    """
    override = os.environ.get(_ENV_DIR)
    if override and _ENV_CURRENT_TEST not in os.environ:
        return Path(override)
    basetemp = config._tmp_path_factory.getbasetemp()  # type: ignore[attr-defined]
    # An xdist worker's temp folder sits inside the controller's, which holds the run's dumps.
    run_root = basetemp.parent if hasattr(config, "workerinput") else basetemp
    return run_root / _DUMP_DIRNAME


# Last, so that pytest's temp folder plugin is configured first.
@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    global _dump_handle, _stall_handle, _timeout_s, _teardown_s
    raw = os.environ.get(_ENV_SECONDS, "").strip()
    _timeout_s = float(raw) if raw else 0.0
    if _timeout_s <= 0:
        return
    raw_teardown = os.environ.get(_ENV_TEARDOWN_SECONDS, "").strip()
    _teardown_s = float(raw_teardown) if raw_teardown else _timeout_s
    dump_dir = _run_dump_dir(config)
    dump_dir.mkdir(parents=True, exist_ok=True)
    config.stash[_DUMP_DIR] = dump_dir
    # One file per worker: xdist workers share a rootdir but not a process.
    _dump_handle = (dump_dir / f"hang-{_worker_id(config)}.txt").open(
        "w", encoding="utf-8", errors="backslashreplace"
    )
    if hasattr(config, "workerinput") and _WORKER_DUMP_SIGNAL is not None:
        stall_dump = dump_dir / f"hang-stall-{_worker_id(config)}.txt"
        _stall_handle = stall_dump.open("w", encoding="utf-8")
        faulthandler.register(_WORKER_DUMP_SIGNAL, file=_stall_handle, all_threads=True)


def pytest_report_header(config: pytest.Config) -> str | None:
    """The run's dump folder, so the log of a dead run names where its dumps are."""
    dump_dir = config.stash.get(_DUMP_DIR, None)
    return None if dump_dir is None else f"hang dumps: {dump_dir}"


def pytest_sessionstart(session: pytest.Session) -> None:
    """Set the controller's stall limit; the first test report starts the timer."""
    global _stall_s
    if _dump_handle is None or not session.config.pluginmanager.has_plugin(
        _XDIST_CONTROLLER_PLUGIN
    ):
        return
    _stall_s = _timeout_s * _STALL_FACTOR


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if _stall_s > 0:
        if report.failed:
            _failures.append(_failure_text(report))
        _arm_stall(f"{report.nodeid} ({report.when})")


def _timeout_note(config: pytest.Config) -> str:
    raw = config.getoption("timeout", None) or config.getini("timeout")
    limit = float(raw or 0)
    if limit <= 0:
        return "pytest-timeout is off."
    return (
        f"The configured pytest-timeout limit is {limit:g}s"
        " (a test with its own timeout marker can differ)."
        " When a test passes that limit on Windows,"
        " pytest-timeout can end a worker with no traceback."
    )


def _dump_note(config: pytest.Config, worker: str, nodeid: str) -> str:
    """The worker's early dump when it names this test, else a plain statement."""
    dump_dir = config.stash.get(_DUMP_DIR, None)
    if dump_dir is None:
        return f"No hang dump was written for {nodeid} by {worker}."
    path = dump_dir / f"hang-{worker}.txt"
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    if f"hang dump: {nodeid} still running" in text:
        return f"hang dump from {path}:\n{text}"
    return f"No hang dump was written for {nodeid} by {worker}."


@pytest.hookimpl(optionalhook=True)
def pytest_handlecrashitem(crashitem: str, report: pytest.TestReport, sched: object) -> None:
    """Add the timeout limit and the worker's hang dump to a dead worker's report.

    xdist calls this on the controller. The report text changes; the outcome does not.
    """
    node = report.node  # type: ignore[attr-defined]
    worker = node.gateway.id
    report.longrepr = "\n".join(
        [
            str(report.longrepr),
            _timeout_note(node.config),
            _dump_note(node.config, worker, crashitem),
        ]
    )


@pytest.hookimpl(tryfirst=True)
def pytest_sessionfinish(session: pytest.Session) -> None:
    _cancel_stall()


def pytest_runtest_setup(item: pytest.Item) -> None:
    global _early_timer
    if _dump_handle is None:
        return
    # Record which test armed the timer, so a dump names its trigger even though
    # faulthandler itself only prints stacks. Rewinds each test (no accumulation).
    _dump_handle.seek(0)
    _dump_handle.truncate()
    _dump_handle.write(f"hang watchdog armed for {item.nodeid} ({_timeout_s}s)\n")
    _dump_handle.flush()
    _early_fired.clear()
    own_timeout = _test_timeout_s(item)
    backstop = _backstop_s(own_timeout)
    early = own_timeout * _EARLY_SHARE
    if 0 < early < backstop:
        _early_timer = threading.Timer(early, _early_dump, (item.config, item.nodeid, early))
        _early_timer.daemon = True
        _early_timer.start()
    # Re-arms (resets) the single C-thread timer for this test. dump_traceback_later
    # dumps every thread by default, which is what we want on a wedged worker.
    faulthandler.dump_traceback_later(backstop, file=_dump_handle, exit=True)


def _disarm_early(handle: TextIO) -> None:
    """Cancel the early dump and clear the dump file unless it fired."""
    global _early_timer
    if _early_timer is not None:
        _early_timer.cancel()
        _early_timer = None
    if _early_fired.is_set():
        return  # The test ran long enough to dump; keep the evidence for the CI step.
    # The test finished, so its armed dump is stale; clear it.
    _cut_dump(handle, 0)


def _cut_dump(handle: TextIO, size: int) -> None:
    """Cut the dump file back to the position ``size``."""
    handle.seek(size)
    handle.truncate()
    handle.flush()


def pytest_exception_interact(node: pytest.Item | pytest.Collector) -> None:
    node.stash[_PHASE_FAILED] = True


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, None, None]:
    if _dump_handle is None:
        return (yield)
    faulthandler.cancel_dump_traceback_later()
    if not item.stash.get(_PHASE_FAILED, False):
        try:
            return (yield)
        finally:
            _disarm_early(_dump_handle)
    _disarm_early(_dump_handle)
    # pytest-timeout and the faulthandler plugin stop at a failed phase, so only
    # the backstop guards the fixture finalizers of a failed test.
    before_header = _dump_handle.tell()
    _dump_handle.write(f"hang watchdog armed for the teardown of {item.nodeid}\n")
    _dump_handle.flush()
    faulthandler.dump_traceback_later(_teardown_s, file=_dump_handle, exit=True)
    try:
        return (yield)
    finally:
        faulthandler.cancel_dump_traceback_later()
        _cut_dump(_dump_handle, before_header)


def pytest_unconfigure(config: pytest.Config) -> None:
    global _dump_handle, _stall_handle
    if _dump_handle is not None:
        _cancel_stall()
        faulthandler.cancel_dump_traceback_later()
        if _stall_handle is not None and _WORKER_DUMP_SIGNAL is not None:
            faulthandler.unregister(_WORKER_DUMP_SIGNAL)
            _stall_handle.close()
            _stall_handle = None
        _dump_handle.close()
        _dump_handle = None
