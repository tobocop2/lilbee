"""A hung test prints every thread's stack before its timeout ends it."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import time
import types
from collections.abc import Callable
from pathlib import Path

import psutil
import pytest

from tests.conftest import child_pythonpath

_TESTS_DIR = Path(__file__).parent
_TEST_TIMEOUT_S = 4
_BACKSTOP_S = 90
# Below the suite's 60 s pytest-timeout, which ends the whole xdist worker (thread method).
_RUN_LIMIT_S = 50
# The parent run's pytest and coverage state must not leak into the child run.
_PARENT_ENV_PREFIXES = ("PYTEST_", "COV_CORE_")
_DUMP_DIR_ENV = "LILBEE_TEST_HANG_DUMP_DIR"
_CURRENT_TEST_ENV = "PYTEST_CURRENT_TEST"
# What a test that starts a child run leaves in the child's environment.
_PARENT_DUMPS = "parent-dumps"
_PARENT_TEST = "tests/test_parent.py::test_starts_a_run (call)"
_HUNG_TEST = """
import threading
import time

def test_stuck_on_a_lock():
    held = threading.Lock()
    held.acquire()
    def parked_waiter():
        held.acquire()
    threading.Thread(target=parked_waiter, name="parked-waiter", daemon=True).start()
    time.sleep(60)
"""
# The worker stalls after its last test's watchdog is cancelled: pytest-timeout is
# off, so only the controller's stall watchdog can end the run. The teardown blocks
# on a FIFO that nothing writes until the controller has exited, so a controller
# that exits did not wait for the worker.
_STALLED_TEARDOWN = """
import os
import threading

import pytest


def parked_sibling_wait(release):
    release.wait()


@pytest.fixture(scope="session")
def slow_to_close():
    yield
    sibling = threading.Event()
    threading.Thread(
        target=parked_sibling_wait, args=(sibling,), name="parked-sibling", daemon=True
    ).start()
    with open(os.environ["ENTERED"], "w", encoding="utf-8") as marker:
        marker.write(str(os.getpid()))
    with open(os.environ["RELEASE"], "rb") as fifo:
        fifo.read()


def test_last(slow_to_close):
    pass
"""
_STALLED_TEARDOWN_OF_A_FAILED_TEST = _STALLED_TEARDOWN.replace(
    "    pass", "    assert '日本' == ''"
)
# The run goes on after each signal, so later tests clear their own dump file.
# pthread_kill keeps the GIL and raise_signal does not. A dump that walks the stack of a
# thread that runs meanwhile can crash the worker.
_SIGNALLED_TWICE = """
import signal
import threading


def test_first():
    signal.pthread_kill(threading.get_ident(), signal.SIGUSR1)


def test_second():
    signal.pthread_kill(threading.get_ident(), signal.SIGUSR1)
"""
_STALL_BACKSTOP_S = 1
# A worker whose teardown was released ends within this time.
_WORKER_EXIT_S = 30
# The controller stall limit of the slow collection test is 4 x 2 s, and it exits 5 s later.
_SLOW_COLLECTION_BACKSTOP_S = 2
# The worker collects for longer than the controller's stall limit and its exit grace.
_SLOW_COLLECTION = """
import time


def pytest_collection_finish(session):
    time.sleep(16)
"""
# The test fails, which stops pytest-timeout, then its teardown never returns.
_FAILED_THEN_WEDGED = """
import threading

import pytest


@pytest.fixture
def wedged_teardown():
    yield
    threading.Event().wait()


def test_fails(wedged_teardown):
    assert False
"""
# The test passes, so pytest-timeout still counts while its teardown never returns.
_PASSED_THEN_WEDGED = _FAILED_THEN_WEDGED.replace("test_fails", "test_passes").replace(
    "assert False", "assert True"
)
_PASSED_WITH_TEARDOWN = _PASSED_THEN_WEDGED.replace("threading.Event().wait()", "pass")
# The setup blocks on an event that a child timer sets after the teardown window.
_SLOW_SETUP_THEN_WEDGED = """
import threading

import pytest


@pytest.fixture
def wedged_teardown():
    released = threading.Event()
    threading.Timer(3, released.set).start()
    released.wait()
    yield
    threading.Event().wait()


def test_fails(wedged_teardown):
    assert False
"""
# The teardown window of the backstop tests; the setup and call window stays long.
# The controller stall limit is four times the long window, so the worker backstop fires first.
_TEARDOWN_BACKSTOP_S = 2
_FAILED_FAST = "def test_fails():\n    assert False\n"
_PASSING_TEST = "def test_ok():\n    assert True\n"
# The session ends later than the timers of a test would fire after its teardown.
_SLOW_SESSION_FINISH = f"""
import time


def pytest_sessionfinish(session):
    time.sleep({_TEARDOWN_BACKSTOP_S * 2})
"""

# Windows has no signal to make a worker dump, so a worker opens no file for it there.
_STALL_DUMPS: set[str] = set() if sys.platform == "win32" else {"hang-stall-gw0.txt"}


def _child_run(
    tmp_path: Path,
    source: str,
    *extra: str,
    backstop_s: int,
    teardown_s: int | None = None,
    inside_test: bool = False,
) -> tuple[list[str], dict[str, str], Path]:
    """The command, environment and dump directory of a child pytest run.

    A run that CI starts sets the folder for its own dumps. A run that a test starts
    inherits the parent's folder and the name of the test that is running.
    """
    test_file = tmp_path / "test_case.py"
    test_file.write_text(source, encoding="utf-8")
    dump_dir = tmp_path / "dumps"
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith(_PARENT_ENV_PREFIXES)},
        "LILBEE_TEST_HANG_DUMP_S": str(backstop_s),
        _DUMP_DIR_ENV: str(tmp_path / _PARENT_DUMPS if inside_test else dump_dir),
        **({_CURRENT_TEST_ENV: _PARENT_TEST} if inside_test else {}),
        **({} if teardown_s is None else {"LILBEE_TEST_HANG_TEARDOWN_S": str(teardown_s)}),
        "PYTHONPATH": child_pythonpath(_TESTS_DIR),
        "ENTERED": str(tmp_path / "entered"),
        "RELEASE": str(tmp_path / "release"),
    }
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "_hang_watchdog",
        "-p",
        "no:cacheprovider",
        f"--timeout={_TEST_TIMEOUT_S}",
        "--rootdir",
        str(tmp_path),
        # Stops pytest from listing each parent folder, which other tests change.
        "--confcutdir",
        str(tmp_path),
        "-c",
        os.devnull,
        str(test_file),
        *extra,
    ]
    return command, env, dump_dir


def _kill_tree(child: subprocess.Popen[str]) -> None:
    """End a child run and every process it started."""
    try:
        victims = psutil.Process(child.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        victims = []
    for victim in victims:
        with contextlib.suppress(psutil.NoSuchProcess):
            victim.kill()
    child.kill()


def _is_running(proc: psutil.Process) -> bool:
    # A process the system ended still reads as running until it is reaped.
    return proc.is_running()


def _run_pytest(
    tmp_path: Path,
    source: str,
    *extra: str,
    backstop_s: int = _BACKSTOP_S,
    teardown_s: int | None = None,
    inside_test: bool = False,
    limit_s: float = _RUN_LIMIT_S,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    command, env, dump_dir = _child_run(
        tmp_path,
        source,
        *extra,
        backstop_s=backstop_s,
        teardown_s=teardown_s,
        inside_test=inside_test,
    )
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=tmp_path,
    ) as child:
        try:
            stdout, stderr = child.communicate(timeout=limit_s)
        except subprocess.TimeoutExpired:
            _kill_tree(child)
            child.communicate()
            pytest.fail(f"the child run did not end within {limit_s}s")
    result = subprocess.CompletedProcess(command, child.returncode, stdout, stderr)
    return result, dump_dir


_SLOW_TEST_WITH_OWN_TIMEOUT = """
import time

import pytest


@pytest.mark.timeout(30)
def test_slow_but_within_its_own_timeout():
    time.sleep(4)
"""
_SHORT_BACKSTOP_S = 2


def test_the_child_run_limit_ends_before_the_suite_timeout(pytestconfig: pytest.Config) -> None:
    assert 0 < _RUN_LIMIT_S < float(pytestconfig.getini("timeout"))


_DETACHED_GRANDCHILD = """
import subprocess
import sys
import time

grandchild = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True
)
print(grandchild.pid, flush=True)
time.sleep(120)
"""


def test_ending_a_child_run_ends_a_detached_process_that_it_started() -> None:
    with subprocess.Popen(
        [sys.executable, "-c", _DETACHED_GRANDCHILD],
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as child:
        assert child.stdout is not None
        grandchild = psutil.Process(int(child.stdout.readline()))

        try:
            _kill_tree(child)
            child.wait()
            deadline = time.monotonic() + 10
            while _is_running(grandchild) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not _is_running(grandchild)
        finally:
            with contextlib.suppress(psutil.NoSuchProcess):
                grandchild.kill()


def test_a_child_run_past_its_limit_fails_the_test(tmp_path: Path) -> None:
    with pytest.raises(pytest.fail.Exception, match="did not end within 3s"):
        _run_pytest(tmp_path, _HUNG_TEST, "-n", "1", "--timeout=0", limit_s=3)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no signal to make a worker dump")
def test_a_stalled_run_past_its_limit_fails_the_stall_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The stall run needs about 9 s to end itself, so a 3 s limit expires first.
    monkeypatch.setattr(sys.modules[__name__], "_RUN_LIMIT_S", 3)

    with pytest.raises(pytest.fail.Exception, match="did not end within 3s"):
        test_a_stall_outside_any_test_ends_the_run_with_every_stack(tmp_path, _STALLED_TEARDOWN)


def test_a_test_with_a_longer_timeout_of_its_own_outlives_the_backstop(tmp_path: Path) -> None:
    result, _dump_dir = _run_pytest(
        tmp_path, _SLOW_TEST_WITH_OWN_TIMEOUT, backstop_s=_SHORT_BACKSTOP_S
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout


@pytest.mark.parametrize(
    ("own_timeout", "expected"),
    [(0, 90), (60, 90), (120, 150), (600, 630)],
    ids=["no-timeout", "default-timeout", "longer-than-env", "census-timeout"],
)
def test_the_backstop_waits_a_margin_past_the_tests_own_timeout(
    watchdog: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    own_timeout: float,
    expected: float,
) -> None:
    monkeypatch.setattr(watchdog, "_timeout_s", 90.0)

    assert watchdog._backstop_s(own_timeout) == expected


@pytest.mark.parametrize("extra", [(), ("-n", "1")], ids=["single-process", "xdist-worker"])
def test_hung_test_dumps_stacks_to_the_job_log_before_its_timeout(
    tmp_path: Path, extra: tuple[str, ...]
) -> None:
    result, dump_dir = _run_pytest(tmp_path, _HUNG_TEST, *extra)
    log = result.stdout + result.stderr

    assert result.returncode != 0
    if sys.platform != "win32":
        # pytest-timeout defaults to its thread method on Windows, which ends the
        # process after the dump, so no summary line is printed.
        assert "1 failed" in result.stdout
    assert f"still running after {_TEST_TIMEOUT_S * 0.75:.0f}s" in log
    assert "test_stuck_on_a_lock" in log
    assert "parked_waiter" in log
    assert "open file descriptors:" in log
    assert "locks held by this process:" in log
    dump_files = list(dump_dir.glob("hang-*.txt"))
    assert any("parked_waiter" in f.read_text(encoding="utf-8") for f in dump_files), (
        "the dump file is lost when the test ends"
    )


@pytest.mark.parametrize(
    ("extra", "dump_name"),
    [((), "hang-master.txt"), (("-n", "1"), "hang-gw0.txt")],
    ids=["single-process", "xdist-worker"],
)
def test_a_failed_test_whose_teardown_blocks_ends_at_the_backstop(
    tmp_path: Path, extra: tuple[str, ...], dump_name: str
) -> None:
    result, dump_dir = _run_pytest(
        tmp_path, _FAILED_THEN_WEDGED, *extra, teardown_s=_TEARDOWN_BACKSTOP_S
    )

    assert result.returncode != 0
    dump = (dump_dir / dump_name).read_text(encoding="utf-8")
    assert "hang watchdog armed for the teardown of test_case.py::test_fails" in dump
    assert "wedged_teardown" in dump
    controller = (dump_dir / "hang-master.txt").read_text(encoding="utf-8")
    assert "no test report for" not in controller


@pytest.mark.parametrize(
    ("extra", "dump_name"),
    [((), "hang-master.txt"), (("-n", "1"), "hang-gw0.txt")],
    ids=["single-process", "xdist-worker"],
)
def test_a_setup_slower_than_the_teardown_window_still_ends_at_the_teardown_backstop(
    tmp_path: Path, extra: tuple[str, ...], dump_name: str
) -> None:
    result, dump_dir = _run_pytest(
        tmp_path, _SLOW_SETUP_THEN_WEDGED, *extra, teardown_s=_TEARDOWN_BACKSTOP_S
    )

    assert result.returncode != 0
    dump = (dump_dir / dump_name).read_text(encoding="utf-8")
    assert "hang watchdog armed for the teardown of test_case.py::test_fails" in dump
    assert "wedged_teardown" in dump


@pytest.mark.parametrize("extra", [(), ("-n", "1")], ids=["single-process", "xdist-worker"])
def test_a_failed_test_with_a_fast_teardown_leaves_no_dump(
    tmp_path: Path, extra: tuple[str, ...]
) -> None:
    result, dump_dir = _run_pytest(tmp_path, _FAILED_FAST, *extra)

    assert "1 failed" in result.stdout
    dumps = {f.name: f.read_text(encoding="utf-8") for f in dump_dir.glob("hang-*.txt")}
    assert dumps
    assert all(text == "" for text in dumps.values()), dumps


def test_a_failed_test_does_not_arm_the_backstop_past_its_teardown(tmp_path: Path) -> None:
    (tmp_path / "conftest.py").write_text(_SLOW_SESSION_FINISH, encoding="utf-8")
    result, dump_dir = _run_pytest(tmp_path, _FAILED_FAST, teardown_s=_TEARDOWN_BACKSTOP_S)

    assert result.returncode == 1, result.stdout + result.stderr
    assert "1 failed" in result.stdout
    assert (dump_dir / "hang-master.txt").read_text(encoding="utf-8") == ""


@pytest.mark.parametrize(
    ("extra", "dump_name"),
    [((), "hang-master.txt"), (("-n", "1"), "hang-gw0.txt")],
    ids=["single-process", "xdist-worker"],
)
@pytest.mark.parametrize("method", [(), ("--timeout-method=thread",)], ids=["default", "thread"])
def test_a_passed_test_whose_teardown_blocks_dumps_its_stacks_before_its_timeout(
    tmp_path: Path, extra: tuple[str, ...], dump_name: str, method: tuple[str, ...]
) -> None:
    result, dump_dir = _run_pytest(tmp_path, _PASSED_THEN_WEDGED, *extra, *method)
    log = result.stdout + result.stderr

    # The backstop is longer than the limit of the child run, so pytest-timeout ended it.
    assert _BACKSTOP_S > _RUN_LIMIT_S
    assert result.returncode != 0
    dump = (dump_dir / dump_name).read_text(encoding="utf-8")
    for text in (log, dump):
        assert f"test_passes still running after {_TEST_TIMEOUT_S * 0.75:.0f}s" in text
        assert "in wedged_teardown" in text


def test_a_passed_test_leaves_no_timer_past_its_teardown(tmp_path: Path) -> None:
    (tmp_path / "conftest.py").write_text(_SLOW_SESSION_FINISH, encoding="utf-8")
    assert _TEARDOWN_BACKSTOP_S * 2 > _TEST_TIMEOUT_S * 0.75
    result, dump_dir = _run_pytest(tmp_path, _PASSED_WITH_TEARDOWN)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "still running after" not in result.stdout + result.stderr
    assert (dump_dir / "hang-master.txt").read_text(encoding="utf-8") == ""


def test_quiet_test_leaves_no_dump(tmp_path: Path) -> None:
    result, dump_dir = _run_pytest(tmp_path, _PASSING_TEST)

    assert "1 passed" in result.stdout
    assert all(f.stat().st_size == 0 for f in dump_dir.glob("hang-*.txt"))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no signal to make a worker dump")
@pytest.mark.parametrize(
    "source",
    [_STALLED_TEARDOWN, _STALLED_TEARDOWN_OF_A_FAILED_TEST],
    ids=["passed-test", "failed-test"],
)
def test_a_stall_outside_any_test_ends_the_run_with_every_stack(
    tmp_path: Path, source: str
) -> None:
    os.mkfifo(tmp_path / "release")
    command, env, dump_dir = _child_run(
        tmp_path,
        source,
        "-n",
        "1",
        "--timeout=0",
        backstop_s=_STALL_BACKSTOP_S,
        # The teardown backstop of a failed test must not end the worker first.
        teardown_s=_BACKSTOP_S,
    )
    # An ASCII locale: the dump file must take the text of any failure.
    env |= {"LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    with (tmp_path / "run.log").open("w", encoding="utf-8") as log:
        child = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=tmp_path
        )
        try:
            # The worker is still blocked, so the run ends only if the controller exits itself.
            # pytest-timeout ends a controller that never exits.
            returncode = child.wait(timeout=_RUN_LIMIT_S)
            worker = psutil.Process(int((tmp_path / "entered").read_text(encoding="utf-8")))
        except subprocess.TimeoutExpired:
            _kill_tree(child)
            pytest.fail(f"the child run did not end within {_RUN_LIMIT_S}s")
        finally:
            _release_stalled_worker(tmp_path / "release")
            child.wait()

    # The released teardown clears the test's own dump file, and the stacks must outlast it.
    worker.wait(timeout=_WORKER_EXIT_S)
    assert returncode != 0
    controller = (dump_dir / "hang-master.txt").read_text(encoding="utf-8")
    assert "no test report for 4s after test_case.py::test_last (call)" in controller
    # The run prints no summary, so the dump is the one place for the text of a failure.
    assert ("日本" in controller) == ("日本" in source)
    # The main thread waits in the xdist loop and a second thread reads the worker pipe.
    assert "loop_once" in controller
    assert "_thread_receiver" in controller
    stacks = "".join(f.read_text(encoding="utf-8") for f in dump_dir.glob("hang-*gw0.txt"))
    assert "slow_to_close" in stacks
    # A dump of the current thread alone would miss the thread parked beside it.
    assert "parked_sibling_wait" in stacks


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no signal to make a worker dump")
def test_a_worker_keeps_each_stall_dump_of_its_run_and_none_of_an_earlier_run(
    tmp_path: Path,
) -> None:
    dump = tmp_path / "dumps" / "hang-stall-gw0.txt"
    dump.parent.mkdir()
    dump.write_text("stacks of an earlier run\n", encoding="utf-8")

    result, _dump_dir = _run_pytest(tmp_path, _SIGNALLED_TWICE, "-n", "1")

    assert "2 passed" in result.stdout, result.stdout + result.stderr
    text = dump.read_text(encoding="utf-8")
    assert "in test_first" in text
    assert "in test_second" in text
    assert "earlier run" not in text


def _release_stalled_worker(fifo: Path) -> None:
    """Unblock the worker's teardown so no process outlives the test."""
    # The open fails when the worker already exited, so nothing reads the FIFO.
    with contextlib.suppress(OSError):
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))


def test_a_single_process_run_arms_no_stall_watchdog(tmp_path: Path) -> None:
    result, dump_dir = _run_pytest(tmp_path, _PASSING_TEST, backstop_s=_STALL_BACKSTOP_S)

    assert "1 passed" in result.stdout
    assert (dump_dir / "hang-master.txt").read_text(encoding="utf-8") == ""


def test_a_collection_slower_than_the_stall_limit_does_not_end_the_run(tmp_path: Path) -> None:
    (tmp_path / "conftest.py").write_text(_SLOW_COLLECTION, encoding="utf-8")
    result, dump_dir = _run_pytest(
        tmp_path,
        _PASSING_TEST,
        "-n",
        "1",
        backstop_s=_SLOW_COLLECTION_BACKSTOP_S,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
    assert "no test report for" not in (dump_dir / "hang-master.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("extra", "dump_names"),
    [((), {"hang-master.txt"}), (("-n", "1"), {"hang-master.txt", "hang-gw0.txt"} | _STALL_DUMPS)],
    ids=["single-process", "xdist-worker"],
)
def test_a_run_that_a_test_starts_writes_its_dumps_in_its_own_temp_folder(
    tmp_path: Path, extra: tuple[str, ...], dump_names: set[str]
) -> None:
    basetemp = tmp_path / "basetemp"
    result, _ = _run_pytest(
        tmp_path,
        _PASSING_TEST,
        "--basetemp",
        str(basetemp),
        *extra,
        inside_test=True,
    )

    assert "1 passed" in result.stdout, result.stdout + result.stderr
    run_dumps = basetemp.resolve() / "hang-dumps"
    assert {f.name for f in run_dumps.glob("hang-*.txt")} == dump_names
    assert f"hang dumps: {run_dumps}" in result.stdout
    assert not (tmp_path / _PARENT_DUMPS).exists()
    assert not list(tmp_path.glob("hang-*.txt"))


@pytest.mark.parametrize("extra", [(), ("-n", "1")], ids=["single-process", "xdist-worker"])
def test_a_pytester_run_leaves_the_dump_files_of_the_parent_run_as_they_were(
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra: tuple[str, ...],
) -> None:
    parent_dumps = tmp_path / _PARENT_DUMPS
    parent_dumps.mkdir()
    for name in ("hang-master.txt", "hang-gw0.txt"):
        (parent_dumps / name).write_text(f"hang watchdog armed for {name}\n", encoding="utf-8")
    before = {f.name: f.read_bytes() for f in parent_dumps.iterdir()}
    for name in list(os.environ):
        if name.startswith(_PARENT_ENV_PREFIXES) and name != _CURRENT_TEST_ENV:
            monkeypatch.delenv(name)
    monkeypatch.setenv("LILBEE_TEST_HANG_DUMP_S", str(_BACKSTOP_S))
    monkeypatch.setenv(_DUMP_DIR_ENV, str(parent_dumps))
    monkeypatch.setenv("PYTHONPATH", child_pythonpath(_TESTS_DIR))
    pytester.makepyfile(test_inner=_PASSING_TEST)

    result = pytester.runpytest_subprocess("-p", "_hang_watchdog", "-p", "no:cacheprovider", *extra)

    result.assert_outcomes(passed=1)
    assert {f.name: f.read_bytes() for f in parent_dumps.iterdir()} == before
    header = next(line for line in result.outlines if line.startswith("hang dumps: "))
    own_dumps = Path(header.removeprefix("hang dumps: ")).resolve()
    assert own_dumps.is_relative_to(pytester.path.resolve())
    assert list(own_dumps.glob("hang-*.txt"))


class _RecordedTimer:
    """Stands in for ``threading.Timer``: records its arguments and never fires."""

    def __init__(self, delay: float, fn: Callable[..., None], args: tuple[object, ...]) -> None:
        self.delay = delay
        self.fn = fn
        self.args = args
        self.cancelled = False
        self.daemon = False

    def start(self) -> None:
        pass

    def cancel(self) -> None:
        self.cancelled = True


class _Recorders:
    def __init__(self) -> None:
        self.timers: list[_RecordedTimer] = []
        self.exit_dumps: list[tuple[float, bool]] = []
        self.cancelled_dumps = 0


@pytest.fixture
def watchdog() -> types.ModuleType:
    """A private copy of the watchdog, so patching it cannot reach the live plugin."""
    spec = importlib.util.spec_from_file_location(
        "_hang_watchdog_copy", _TESTS_DIR / "_hang_watchdog.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def stall_recorders(watchdog: types.ModuleType, monkeypatch: pytest.MonkeyPatch) -> _Recorders:
    """Run the controller's stall arming with recorder timers instead of real ones."""
    recorders = _Recorders()

    def make_timer(
        delay: float, fn: Callable[..., None], args: tuple[object, ...]
    ) -> _RecordedTimer:
        timer = _RecordedTimer(delay, fn, args)
        recorders.timers.append(timer)
        return timer

    def dump_later(delay: float, *, file: object, exit: bool) -> None:
        recorders.exit_dumps.append((delay, exit))

    def cancel_dump() -> None:
        recorders.cancelled_dumps += 1

    monkeypatch.setattr(watchdog, "threading", types.SimpleNamespace(Timer=make_timer))
    monkeypatch.setattr(
        watchdog,
        "faulthandler",
        types.SimpleNamespace(
            dump_traceback_later=dump_later, cancel_dump_traceback_later=cancel_dump
        ),
    )
    monkeypatch.setattr(watchdog, "_dump_handle", object())
    monkeypatch.setattr(watchdog, "_timeout_s", float(_STALL_BACKSTOP_S))
    monkeypatch.setattr(watchdog, "_stall_s", 0.0)
    monkeypatch.setattr(watchdog, "_stall_timer", None)
    return recorders


def _xdist_controller_session() -> pytest.Session:
    manager = types.SimpleNamespace(has_plugin=lambda name: name == "dsession")
    return types.SimpleNamespace(config=types.SimpleNamespace(pluginmanager=manager))  # type: ignore[return-value]


def _report(nodeid: str, when: str = "call", failure: str = "") -> pytest.TestReport:
    return types.SimpleNamespace(  # type: ignore[return-value]
        nodeid=nodeid, when=when, failed=bool(failure), longreprtext=failure
    )


def test_session_start_sets_the_stall_limit_and_arms_nothing(
    watchdog: types.ModuleType, stall_recorders: _Recorders
) -> None:
    watchdog.pytest_sessionstart(_xdist_controller_session())

    assert watchdog._stall_s == 4.0
    assert stall_recorders.timers == []
    assert stall_recorders.exit_dumps == []


def test_the_first_report_arms_the_stall_timer_and_the_exit(
    watchdog: types.ModuleType, stall_recorders: _Recorders
) -> None:
    watchdog.pytest_sessionstart(_xdist_controller_session())
    watchdog.pytest_runtest_logreport(_report("test_case.py::test_a", "setup"))

    assert [(t.delay, t.args) for t in stall_recorders.timers] == [
        (4.0, ("test_case.py::test_a (setup)",)),
    ]
    assert stall_recorders.exit_dumps == [(4.0 + watchdog._STALL_EXIT_GRACE_S, True)]


def test_a_report_re_arms_the_stall_timer_under_its_own_name(
    watchdog: types.ModuleType, stall_recorders: _Recorders
) -> None:
    watchdog.pytest_sessionstart(_xdist_controller_session())
    watchdog.pytest_runtest_logreport(_report("test_case.py::test_a", "setup"))
    watchdog.pytest_runtest_logreport(_report("test_case.py::test_a"))

    first, second = stall_recorders.timers
    assert first.cancelled
    assert not second.cancelled
    assert (second.delay, second.args) == (4.0, ("test_case.py::test_a (call)",))
    assert len(stall_recorders.exit_dumps) == 2


def _stall(watchdog: types.ModuleType, recorders: _Recorders, *reports: pytest.TestReport) -> None:
    """Send *reports* to a controller, then let its last stall timer fire."""
    watchdog.pytest_sessionstart(_xdist_controller_session())
    for report in reports:
        watchdog.pytest_runtest_logreport(report)
    timer = recorders.timers[-1]
    timer.fn(*timer.args)


@pytest.mark.parametrize("when", ["setup", "call", "teardown"])
def test_a_stalled_controller_writes_the_failures_it_holds(
    watchdog: types.ModuleType,
    stall_recorders: _Recorders,
    monkeypatch: pytest.MonkeyPatch,
    when: str,
) -> None:
    dump = io.StringIO()
    monkeypatch.setattr(watchdog, "_dump_handle", dump)
    monkeypatch.setattr(watchdog, "_WORKER_DUMP_SIGNAL", None)
    _stall(
        watchdog,
        stall_recorders,
        _report("test_case.py::test_a", when, failure="E  1 is not 2"),
        _report("test_case.py::test_b"),
    )

    assert dump.getvalue() == (
        "no test report for 4s after test_case.py::test_b (call); dumping stacks\n"
        f"FAILED test_case.py::test_a ({when})\nE  1 is not 2\n"
    )


def test_a_failed_write_does_not_cost_the_stacks_of_the_workers(
    watchdog: types.ModuleType, stall_recorders: _Recorders, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(text: str) -> None:
        raise OSError("No space left on device")

    signalled: list[tuple[int, int]] = []
    controller = types.SimpleNamespace(children=lambda: [types.SimpleNamespace(pid=7)])
    monkeypatch.setattr(watchdog, "_dump_handle", types.SimpleNamespace(write=full))
    monkeypatch.setattr(watchdog, "_WORKER_DUMP_SIGNAL", 10)
    monkeypatch.setattr(watchdog, "psutil", types.SimpleNamespace(Process=lambda: controller))
    monkeypatch.setattr(
        watchdog, "os", types.SimpleNamespace(kill=lambda pid, sig: signalled.append((pid, sig)))
    )
    with pytest.raises(OSError, match="No space left"):
        _stall(watchdog, stall_recorders, _report("test_case.py::test_a"))

    assert signalled == [(7, 10)]


def test_a_stalled_controller_limits_the_failures_it_writes(
    watchdog: types.ModuleType, stall_recorders: _Recorders, monkeypatch: pytest.MonkeyPatch
) -> None:
    dump = io.StringIO()
    monkeypatch.setattr(watchdog, "_dump_handle", dump)
    monkeypatch.setattr(watchdog, "_WORKER_DUMP_SIGNAL", None)
    failure = "x" * 20_000 + "the end"
    _stall(watchdog, stall_recorders, *(_report(f"test_{n}", failure=failure) for n in range(5000)))

    lines = dump.getvalue().splitlines()
    assert "4950 earlier failures left out" in lines
    failed = [line for line in lines if line.startswith("FAILED ")]
    assert failed == [f"FAILED test_{n} (call)" for n in range(4950, 5000)]
    assert lines.count("(12007 characters left out)") == 50
    assert lines[-1].endswith("the end")
    assert len(dump.getvalue()) < 500_000


_CRASHED_TEST = "tests/test_case.py::test_wedged"


class _FakeConfig:
    """Answers the two timeout lookups the crash hook makes, and holds the dump folder."""

    def __init__(
        self,
        option: object,
        ini: object,
        watchdog: types.ModuleType,
        dump_dir: Path | None = None,
    ) -> None:
        self._option = option
        self._ini = ini
        self.stash = pytest.Stash()
        if dump_dir is not None:
            self.stash[watchdog._DUMP_DIR] = dump_dir

    def getoption(self, name: str, default: object = None) -> object:
        assert name == "timeout"
        return self._option

    def getini(self, name: str) -> object:
        assert name == "timeout"
        return self._ini


def _crash_report(
    config: _FakeConfig, worker: str = "gw2", nodeid: str = _CRASHED_TEST
) -> types.SimpleNamespace:
    """The report xdist builds for a dead worker, with its stock message."""
    node = types.SimpleNamespace(gateway=types.SimpleNamespace(id=worker), config=config)
    return types.SimpleNamespace(
        node=node, longrepr=f"worker {worker!r} crashed while running {nodeid!r}"
    )


def test_a_crashed_worker_report_names_the_configured_timeout_and_the_dump(
    watchdog: types.ModuleType, tmp_path: Path
) -> None:
    dump = f"hang dump: {_CRASHED_TEST} still running after 45s\nall thread stacks:\n"
    (tmp_path / "hang-gw2.txt").write_text(dump, encoding="utf-8")
    report = _crash_report(_FakeConfig(None, "37", watchdog, tmp_path))

    result = watchdog.pytest_handlecrashitem(_CRASHED_TEST, report, None)

    assert result is None
    text = str(report.longrepr)
    assert text.startswith("worker 'gw2' crashed while running 'tests/test_case.py::test_wedged'")
    assert "The configured pytest-timeout limit is 37s (a test with its own" in text
    assert "pytest-timeout can end a worker with no traceback" in text
    assert f"hang dump from {tmp_path / 'hang-gw2.txt'}:" in text
    assert text.endswith(dump)


def test_a_command_line_timeout_overrides_the_ini_value_in_the_crash_report(
    watchdog: types.ModuleType, tmp_path: Path
) -> None:
    report = _crash_report(_FakeConfig(12.5, "60", watchdog, tmp_path))

    watchdog.pytest_handlecrashitem(_CRASHED_TEST, report, None)

    assert "The configured pytest-timeout limit is 12.5s (" in str(report.longrepr)


def test_a_crash_with_no_dump_file_says_no_dump_was_written(
    watchdog: types.ModuleType, tmp_path: Path
) -> None:
    report = _crash_report(_FakeConfig(None, "60", watchdog, tmp_path))

    watchdog.pytest_handlecrashitem(_CRASHED_TEST, report, None)

    text = str(report.longrepr)
    assert "The configured pytest-timeout limit is 60s (" in text
    assert f"No hang dump was written for {_CRASHED_TEST} by gw2." in text
    assert "hang dump from" not in text


def test_a_dump_of_another_test_is_not_attached_to_the_crash_report(
    watchdog: types.ModuleType, tmp_path: Path
) -> None:
    other = "hang dump: tests/test_case.py::test_other still running after 45s\n"
    (tmp_path / "hang-gw2.txt").write_text(other, encoding="utf-8")
    report = _crash_report(_FakeConfig(None, "60", watchdog, tmp_path))

    watchdog.pytest_handlecrashitem(_CRASHED_TEST, report, None)

    text = str(report.longrepr)
    assert f"No hang dump was written for {_CRASHED_TEST} by gw2." in text
    assert "test_other" not in text


def test_a_crash_report_without_a_timeout_says_the_timeout_is_off(
    watchdog: types.ModuleType,
) -> None:
    report = _crash_report(_FakeConfig(None, 0, watchdog))

    watchdog.pytest_handlecrashitem(_CRASHED_TEST, report, None)

    assert "pytest-timeout is off." in str(report.longrepr)


def test_a_crash_with_the_watchdog_off_says_no_dump_was_written(
    watchdog: types.ModuleType,
) -> None:
    report = _crash_report(_FakeConfig(None, "60", watchdog))

    watchdog.pytest_handlecrashitem(_CRASHED_TEST, report, None)

    assert f"No hang dump was written for {_CRASHED_TEST} by gw2." in str(report.longrepr)


def test_session_finish_cancels_the_stall_timer_and_the_exit(
    watchdog: types.ModuleType, stall_recorders: _Recorders
) -> None:
    session = _xdist_controller_session()
    watchdog.pytest_sessionstart(session)
    watchdog.pytest_runtest_logreport(_report("test_case.py::test_a"))
    watchdog.pytest_sessionfinish(session)

    assert stall_recorders.timers[-1].cancelled
    assert stall_recorders.cancelled_dumps == 1
    assert watchdog._stall_s == 0.0
