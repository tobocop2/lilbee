"""The whole shutdown of ``lilbee serve`` has one deadline, proved on a fresh interpreter."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import MagicMock, call

import pytest

import lilbee.app.services as services_module
from lilbee.cli.commands.serve_logging import _BACKSTOP_LEAD_S
from lilbee.providers.base import LLMProvider, ProviderError
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.routing_provider import RoutingProvider
from lilbee.runtime.daemon_call import DaemonCall
from tests._signals import TEST_TIMEOUT_S, child_preexec, killed_at_the_ceiling

pytestmark = pytest.mark.timeout(TEST_TIMEOUT_S)

_FAILURE_CEILING_S = 30.0
_WAKE_LIMIT_S = 5.0
_BLOCKED_LOOP_BOUND_S = 15.0
_QUIET_WINDOW_S = 1.0
_FIXED_PATH = "/usr/bin:/bin"
_DEADLINE_EXIT_STATUS = 1
_SIGINT_EXIT_STATUS = 130
_WRITTEN_KEY = "temperature"
_OLD_VALUE = 0.25
_NEW_VALUE = 0.75
_STALL_BOUND_S = 5.0
_BUSY_DEADLINE_S = 0.2

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal delivery")

# The kernel backstop of a probe fires _STALL_BOUND_S after its deadline, so a stall of the whole
# probe up to that long cannot end it before the Python deadline does.
_STALL_BOUND = (
    "from lilbee.cli.commands import serve_logging as _stall_bound\n"
    f"_stall_bound._BACKSTOP_LEAD_S = {_STALL_BOUND_S!r}\n"
)

_SERVE_PROBE = (
    _STALL_BOUND
    + """\
import os, sys, threading, time
import lilbee.app.services as services
import lilbee.cli.commands.servers as servers
import lilbee.core.security as security
import lilbee.server as server_pkg
import lilbee.server.app as app_mod
import lilbee.server.handlers.rag as rag
from lilbee.retrieval.query.searcher import SearchReport
from lilbee.cli.app import app

def say(line):
    print(line, flush=True)

never = threading.Event()
servers._EXIT_DEADLINE_S = float(os.environ["X_DEADLINE"])
if os.environ.get("X_GRACE"):
    servers._GRACEFUL_SHUTDOWN_S = float(os.environ["X_GRACE"])

class Searcher:
    def search_report(self, q, top_k=5, chunk_type=None, cancel=None):
        say("HELD")
        held_on_the_engine(never)
        return SearchReport([])

def held_on_the_engine(event):
    event.wait()

class Embedder:
    def validate_model(self):
        return True

class Store:
    def open_in_background(self):
        pass

class Services:
    searcher = Searcher()
    embedder = Embedder()
    store = Store()

app_mod.get_services = lambda: Services()
rag.get_services = lambda: Services()

if os.environ.get("X_SLOW_BUILD"):
    def slow_build():
        say("BUILDING")
        while not services._lifecycle.stop_requested:
            time.sleep(0.05)
        raise services.ServicesStoppingError

    app_mod.get_services = slow_build

def stuck_teardown():
    say("HELD")
    never.wait()

teardown = os.environ.get("X_TEARDOWN")
if teardown == "release":
    services.reset_services = never.set
elif teardown == "stuck":
    services.reset_services = stuck_teardown

if os.environ.get("X_HOLD_REPLACE"):
    real_replace = security.os.replace
    def held_in_the_write(src, dst):
        if not str(dst).endswith("config.toml"):
            real_replace(src, dst)
            return
        say("HELD")
        servers.arm_exit_deadline(servers._EXIT_DEADLINE_S)
        never.wait()
    security.os.replace = held_in_the_write

if os.environ.get("X_BLOCK_LOOP"):
    woke = threading.Event()
    real_answer = services.answer_provider_waiters

    def answering():
        woke.set()
        real_answer()

    services.answer_provider_waiters = answering
    servers.answer_provider_waiters = answering
    real_create_app = server_pkg.create_app

    def create_blocking_app():
        inner = real_create_app()

        async def blocking(scope, receive, send):
            if scope["type"] == "http" and scope["path"] == "/block":
                say("BLOCKED")
                woke.wait(float(os.environ["X_BLOCK_LOOP"]))
                say("WOKE" if woke.is_set() else "TIMEOUT")
                return
            await inner(scope, receive, send)

        return blocking

    server_pkg.create_app = create_blocking_app

sys.argv = ["lilbee", "serve", "--host", "127.0.0.1", "--port", "0"]
app()
"""
)

_DIES_IN_THE_WRITE_PROBE = """\
import os, sys
from pathlib import Path
import lilbee.core.security as security
from lilbee.core import settings
root = Path(os.environ["LILBEE_DATA"])
def die_at(*_args):
    os._exit(9)
if sys.argv[1] == "before-sync":
    security.os.fsync = die_at
else:
    security.os.replace = die_at
settings.save(root, {"temperature": 0.75})
"""


def _child_env(home: Path) -> dict[str, str]:
    return {**os.environ, "PATH": _FIXED_PATH, "LILBEE_DATA": str(home), "HOME": str(home)}


class _Serve:
    """A real ``lilbee serve`` in a fresh interpreter, with its output read line by line."""

    def __init__(self, home: Path, *, preexec: Callable[[], None] | None = None, **env: str):
        self.home = home
        self.process = subprocess.Popen(
            [sys.executable, "-u", "-c", _SERVE_PROBE],
            env={**_child_env(home / "data"), "HF_HUB_OFFLINE": "1", **env},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            preexec_fn=child_preexec(preexec),
        )
        self.port = int(self.read_until("Listening on").rsplit(":", 1)[1])
        self.client: socket.socket | None = None
        self.output = ""

    def read_until(self, needle: str) -> str:
        """Block until the server prints a line holding *needle*; EOF is a failure."""
        assert self.process.stdout is not None
        seen = []
        with killed_at_the_ceiling(self.process, _FAILURE_CEILING_S):
            for line in self.process.stdout:
                if needle in line:
                    return line.strip()
                seen.append(line)
            status = self.process.wait()
        raise AssertionError(
            f"the server ended with status {status} before it printed {needle!r}: {seen[-12:]}"
        )

    def read_until_any(self, needles: tuple[str, ...]) -> str:
        """Block until the server prints a line that is one of *needles*; EOF is a failure."""
        assert self.process.stdout is not None
        seen = []
        with killed_at_the_ceiling(self.process, _FAILURE_CEILING_S):
            for line in self.process.stdout:
                if line.strip() in needles:
                    return line.strip()
                seen.append(line)
            status = self.process.wait()
        raise AssertionError(
            f"the server ended with status {status} before it printed one of {needles!r}: "
            f"{seen[-12:]}"
        )

    def request(self, method: str, path: str, body: str = "") -> socket.socket:
        """Send a request with the server's token and return the open connection."""
        token_file = next((self.home / "data").rglob("server.json"))
        token = json.loads(token_file.read_text(encoding="utf-8"))["token"]
        connection = socket.create_connection(("127.0.0.1", self.port), timeout=_FAILURE_CEILING_S)
        connection.sendall(
            f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            f"Authorization: Bearer {token}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n{body}".encode()
        )
        return connection

    def hold_a_read(self) -> None:
        """Open a search and block until its worker sits on the fake engine."""
        self.client = self.request("GET", "/api/search?q=x")
        self.read_until("HELD")

    def wait(self) -> int:
        """Read the rest of the output and return the exit status, under a failure ceiling."""
        self.output, _ = self.process.communicate(timeout=_FAILURE_CEILING_S)
        return self.process.returncode

    def fault_log(self) -> str:
        """Return the text of the server fault log."""
        return next(self.home.rglob("server-fault.log")).read_text(encoding="utf-8")


@pytest.fixture
def start(tmp_path: Path) -> Iterator[Callable[..., _Serve]]:
    """Start servers that a failing test cannot leave behind."""
    started: list[_Serve] = []

    def _start(**kwargs: object) -> _Serve:
        server = _Serve(tmp_path, **kwargs)  # type: ignore[arg-type]
        started.append(server)
        return server

    yield _start
    for server in started:
        if server.process.poll() is None:
            server.process.kill()
        server.process.communicate()


def _ignore_sigint() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _assert_the_deadline_ended_it(server: _Serve) -> None:
    assert server.wait() == _DEADLINE_EXIT_STATUS
    fault_log = server.fault_log()
    assert "Timeout (" in fault_log
    assert "in held_on_the_engine" in fault_log


@posix_only
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["sigint", "sigterm"])
def test_a_signal_with_a_read_blocked_ends_at_the_deadline(
    start: Callable[..., _Serve], signum: signal.Signals
) -> None:
    server = start(X_DEADLINE="1")
    server.hold_a_read()
    server.process.send_signal(signum)
    _assert_the_deadline_ended_it(server)


@posix_only
def test_a_hard_exit_signal_ends_a_blocked_read_without_the_full_grace(
    start: Callable[..., _Serve],
) -> None:
    server = start(X_DEADLINE="25", X_GRACE="20")
    server.hold_a_read()
    assert server.client is not None
    server.client.settimeout(_WAKE_LIMIT_S)
    server.process.send_signal(signal.SIGTERM)
    assert b" 500 " in server.client.recv(200)


@posix_only
@pytest.mark.parametrize(
    "signal_name",
    ["SIGINT", "SIGTERM", "SIGHUP"],
    ids=["sigint", "sigterm", "sighup"],
)
def test_a_stop_signal_wakes_a_wait_on_a_blocked_loop_at_once(
    start: Callable[..., _Serve], signal_name: str
) -> None:
    signum = signal.Signals[signal_name]
    server = start(X_DEADLINE="25", X_BLOCK_LOOP=str(_BLOCKED_LOOP_BOUND_S))
    server.client = server.request("GET", "/block")
    server.read_until("BLOCKED")
    started = time.monotonic()
    server.process.send_signal(signum)
    outcome = server.read_until_any(("WOKE", "TIMEOUT"))
    assert outcome == "WOKE"
    assert time.monotonic() - started < _WAKE_LIMIT_S
    assert server.wait() == 128 + signum


def test_the_shutdown_route_with_a_read_blocked_ends_at_the_deadline(
    start: Callable[..., _Serve],
) -> None:
    server = start(X_DEADLINE="1")
    server.hold_a_read()
    server.request("POST", "/api/shutdown")
    _assert_the_deadline_ended_it(server)


@posix_only
def test_an_inherited_ignore_of_sigint_keeps_the_server_running_until_it_is_told_to_stop(
    start: Callable[..., _Serve],
) -> None:
    server = start(X_DEADLINE="20", X_GRACE="0.1", X_TEARDOWN="release", preexec=_ignore_sigint)
    server.process.send_signal(signal.SIGINT)
    time.sleep(_QUIET_WINDOW_S)
    assert server.process.poll() is None
    server.request("POST", "/api/shutdown")
    assert server.wait() == 0


def _ignore_sighup() -> None:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)


def _ignore_sigterm() -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


@posix_only
def test_an_inherited_ignore_of_sighup_keeps_the_server_answering(
    start: Callable[..., _Serve],
) -> None:
    server = start(X_DEADLINE="20", X_GRACE="0.1", X_TEARDOWN="release", preexec=_ignore_sighup)
    server.process.send_signal(signal.SIGHUP)
    time.sleep(_QUIET_WINDOW_S)
    assert server.process.poll() is None
    answer = server.request("GET", "/api/health")
    answer.settimeout(_WAKE_LIMIT_S)
    assert b" 200 " in answer.recv(200)
    server.request("POST", "/api/shutdown")
    assert server.wait() == 0


@posix_only
def test_a_sighup_with_the_default_disposition_stops_the_server(
    start: Callable[..., _Serve],
) -> None:
    server = start(X_DEADLINE="20", X_GRACE="0.1", X_TEARDOWN="release")
    server.process.send_signal(signal.SIGHUP)
    assert server.wait() == 128 + signal.SIGHUP


@posix_only
def test_an_inherited_ignore_of_sigterm_does_not_stop_sigterm_from_stopping_the_server(
    start: Callable[..., _Serve],
) -> None:
    server = start(X_DEADLINE="20", X_GRACE="0.1", X_TEARDOWN="release", preexec=_ignore_sigterm)
    server.process.send_signal(signal.SIGTERM)
    assert server.wait() == 128 + signal.SIGTERM


@posix_only
def test_a_stop_signal_during_the_startup_build_exits_with_its_status(tmp_path: Path) -> None:
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", _SERVE_PROBE],
        env={
            **_child_env(tmp_path / "data"),
            "HF_HUB_OFFLINE": "1",
            "X_DEADLINE": "20",
            "X_SLOW_BUILD": "1",
        },
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
    )
    try:
        assert process.stdout is not None
        with killed_at_the_ceiling(process, _FAILURE_CEILING_S):
            building = next((line for line in process.stdout if "BUILDING" in line), None)
        assert building is not None, "the server ended before its startup build"
        process.send_signal(signal.SIGTERM)
        output, _ = process.communicate(timeout=_FAILURE_CEILING_S)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()

    server_log = next(tmp_path.rglob("server.log")).read_text(encoding="utf-8")
    assert process.returncode == 128 + signal.SIGTERM, output
    assert "A stop arrived during the services build" in server_log
    assert "The services build failed" not in server_log + output


def test_the_grace_lets_a_clean_exit_reach_the_lifespan_teardown(
    start: Callable[..., _Serve],
) -> None:
    server = start(X_DEADLINE="20", X_GRACE="0.1", X_TEARDOWN="release")
    server.hold_a_read()
    server.request("POST", "/api/shutdown")
    assert server.wait() == 0


@posix_only
def test_a_second_ctrl_c_leaves_a_stuck_teardown_before_the_deadline(
    start: Callable[..., _Serve],
) -> None:
    server = start(X_DEADLINE="20", X_TEARDOWN="stuck")
    server.process.send_signal(signal.SIGINT)
    server.read_until("HELD")
    server.process.send_signal(signal.SIGINT)
    assert server.wait() == _SIGINT_EXIT_STATUS, server.output + server.fault_log()
    assert "Timeout (" not in server.fault_log()


@posix_only
def test_a_ctrl_c_during_a_stuck_shutdown_logs_no_failure(start: Callable[..., _Serve]) -> None:
    server = start(X_DEADLINE="20", X_TEARDOWN="stuck")
    server.request("POST", "/api/shutdown")
    server.read_until("HELD")
    server.process.send_signal(signal.SIGINT)
    server.read_until("HELD")
    time.sleep(_QUIET_WINDOW_S)
    server.process.send_signal(signal.SIGINT)
    assert server.wait() == _SIGINT_EXIT_STATUS
    assert "Application shutdown failed" not in server.output
    assert "SystemExit" not in server.output


@posix_only
# Named, not looked up, at collection: Windows has no SIGHUP, and the test is POSIX only.
@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGHUP"], ids=["sigterm", "sighup"])
def test_a_terminate_signal_during_a_stuck_shutdown_logs_no_failure(
    start: Callable[..., _Serve], signal_name: str
) -> None:
    server = start(X_DEADLINE="20", X_TEARDOWN="stuck")
    server.request("POST", "/api/shutdown")
    server.read_until("HELD")
    server.process.send_signal(signal.Signals[signal_name])
    server.read_until("HELD")
    time.sleep(_QUIET_WINDOW_S)
    server.process.send_signal(signal.SIGINT)
    time.sleep(_QUIET_WINDOW_S)
    server.process.send_signal(signal.SIGINT)
    assert server.wait() == _SIGINT_EXIT_STATUS
    assert "Application shutdown failed" not in server.output
    assert "SystemExit" not in server.output


@posix_only
def test_a_write_held_at_the_deadline_never_answers_200_and_leaves_the_old_file(
    start: Callable[..., _Serve], tmp_path: Path
) -> None:
    config = tmp_path / "data" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text(f"{_WRITTEN_KEY} = {_OLD_VALUE}\n", encoding="utf-8")
    server = start(X_DEADLINE="1", X_HOLD_REPLACE="1")
    client = server.request("PATCH", "/api/config", json.dumps({_WRITTEN_KEY: _NEW_VALUE}))
    server.read_until("HELD")
    assert server.wait() == _DEADLINE_EXIT_STATUS
    assert "Timeout (" in server.fault_log()
    answer = client.recv(200)
    assert b" 200 " not in answer
    assert tomllib.loads(config.read_text(encoding="utf-8"))[_WRITTEN_KEY] == _OLD_VALUE


@pytest.mark.parametrize("phase", ["before-sync", "before-replace"])
def test_a_process_that_dies_in_the_save_leaves_the_old_whole_file(
    tmp_path: Path, phase: str
) -> None:
    config = tmp_path / "config.toml"
    config.write_text(f"{_WRITTEN_KEY} = {_OLD_VALUE}\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", _DIES_IN_THE_WRITE_PROBE, phase],
        env=_child_env(tmp_path),
        capture_output=True,
        encoding="utf-8",
        timeout=_FAILURE_CEILING_S,
    )
    assert result.returncode == 9, result.stderr
    assert tomllib.loads(config.read_text(encoding="utf-8")) == {_WRITTEN_KEY: _OLD_VALUE}


def _run_probe(tmp_path: Path, probe: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", probe],
        env=_child_env(tmp_path),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=_FAILURE_CEILING_S,
    )


# The deadline plus the product's backstop lead, on the probe's CPU clock: a stall stops that
# clock and the probe's busy threads run it, so SIGPROF ends a probe whose deadline they starve.
_BUSY_THREADS_PROBE = (
    _STALL_BOUND
    + f"""\
import signal, sys, threading
from lilbee.cli.commands.serve_logging import arm_exit_deadline

def churn(depth=0):
    while True:
        if depth < 12:
            churn(depth + 1)
        isinstance(depth, threading.Thread)
        threading.Thread(target=len, args=((),)).start()

for _ in range(8):
    threading.Thread(target=churn, daemon=True).start()
arm_exit_deadline({_BUSY_DEADLINE_S!r})
if sys.platform != "win32":
    signal.setitimer(signal.ITIMER_PROF, {_BUSY_DEADLINE_S + _BACKSTOP_LEAD_S!r})
threading.Event().wait()
"""
)


@pytest.mark.parametrize("attempt", range(12))
def test_the_deadline_ends_a_process_whose_threads_are_running(
    tmp_path: Path, attempt: int
) -> None:
    assert _run_probe(tmp_path, _BUSY_THREADS_PROBE).returncode == _DEADLINE_EXIT_STATUS


_FINALIZATION_WEDGE_PROBE = """\
import threading
from lilbee.cli.commands import serve_logging

class Wedge:
    def __del__(self):
        threading.Event().wait()

wedge = Wedge()
serve_logging.arm_exit_deadline(1.0)
"""

_CLEAN_EXIT_PROBE = """\
import atexit
from lilbee.cli.commands.serve_logging import arm_exit_deadline

atexit.register(print, "flushed", flush=True)
arm_exit_deadline(%r)
"""


def _finalization_wedge_status(tmp_path: Path) -> int:
    """Run the finalization wedge probe and return its status; fail if it outlives the backstop."""
    process = subprocess.Popen(
        [sys.executable, "-c", _FINALIZATION_WEDGE_PROBE],
        env=_child_env(tmp_path),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        return process.wait(timeout=_WAKE_LIMIT_S * 3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        pytest.fail("a destructor that hangs in finalization held the process past its deadline")


@posix_only
def test_the_deadline_ends_a_process_that_hangs_in_finalization(tmp_path: Path) -> None:
    assert _finalization_wedge_status(tmp_path) == -signal.SIGALRM


@posix_only
def test_the_backstop_writes_the_hung_thread_to_the_fault_log_and_still_dies_of_sigalrm(
    tmp_path: Path,
) -> None:
    status = _finalization_wedge_status(tmp_path)
    fault_log = "".join(
        path.read_text(encoding="utf-8") for path in tmp_path.rglob("server-fault.log")
    )
    assert status == -signal.SIGALRM
    assert "in __del__" in fault_log


_GIL_HOLD_PROBE = """\
import ctypes, time
from lilbee.cli.commands.serve_logging import arm_exit_deadline

libc = ctypes.PyDLL(None)  # PyDLL keeps the GIL during the call

def held_by_native_call():
    libc.usleep(3_000_000)

def next_function():
    time.sleep(30)

arm_exit_deadline(1.0)
held_by_native_call()
next_function()
"""


@posix_only
def test_a_native_call_that_holds_the_gil_across_the_deadline_is_named(tmp_path: Path) -> None:
    result = _run_probe(tmp_path, _GIL_HOLD_PROBE)
    fault_log = "".join(
        path.read_text(encoding="utf-8") for path in tmp_path.rglob("server-fault.log")
    )
    assert "in held_by_native_call" in fault_log
    assert "in next_function" not in fault_log
    assert result.returncode == -signal.SIGALRM


@posix_only
def test_a_clean_exit_before_the_deadline_runs_its_exit_handlers(tmp_path: Path) -> None:
    result = _run_probe(tmp_path, _CLEAN_EXIT_PROBE % _FAILURE_CEILING_S)
    assert result.returncode == 0
    assert result.stdout.strip() == "flushed"


def test_the_deadline_leaves_the_interpreter_timer_and_the_fault_target_alone(
    tmp_path: Path,
) -> None:
    result = _run_probe(
        tmp_path,
        "import faulthandler, os, threading\n"
        "from lilbee.cli.commands.serve_logging import arm_exit_deadline\n"
        "faulthandler.dump_traceback_later(1, exit=True)\n"
        f"arm_exit_deadline({_FAILURE_CEILING_S * 2})\n"
        "print(faulthandler.is_enabled(), flush=True)\n"
        "threading.Event().wait()\n",
    )
    assert result.stdout.strip() == "False"
    assert "Timeout (" in result.stderr
    assert result.returncode == _DEADLINE_EXIT_STATUS


@pytest.mark.parametrize(
    "broken", ["serve_logging.faulthandler.dump_traceback", "serve_logging._fault_log_path"]
)
def test_a_failed_dump_still_exits_at_the_deadline(tmp_path: Path, broken: str) -> None:
    result = _run_probe(
        tmp_path,
        _STALL_BOUND + "import threading\n"
        "from lilbee.cli.commands import serve_logging\n"
        "def no_dump(**_kwargs):\n"
        "    raise OSError('the disk is full')\n"
        f"{broken} = no_dump\n"
        "serve_logging.arm_exit_deadline(0.1)\n"
        "threading.Event().wait()\n",
    )
    assert result.returncode == _DEADLINE_EXIT_STATUS


@posix_only
def test_a_closed_stderr_and_a_closed_fault_descriptor_still_exit_at_the_deadline(
    tmp_path: Path,
) -> None:
    probe = (
        _STALL_BOUND + "import faulthandler, os, sys, threading\n"
        "from lilbee.cli.commands.serve_logging import _fault_log, arm_exit_deadline\n"
        "_fault_log.enable()\n"
        "os.close(_fault_log._handle.fileno())\n"
        "os.close(2)\n"
        "sys.stderr = None\n"
        "arm_exit_deadline(1.0)\n"
        "threading.Event().wait()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        env=_child_env(tmp_path),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=_FAILURE_CEILING_S,
    )
    assert result.returncode == _DEADLINE_EXIT_STATUS


def test_the_deadline_removes_the_temp_file_of_a_running_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from lilbee.cli.commands import serve_logging
    from lilbee.core.config import cfg
    from lilbee.runtime.exit_removals import exit_removals

    class _Exited(Exception):
        pass

    held = tmp_path / ".pages.parquet.0123456789abcdef.tmp"
    held.write_text("half a dataset", encoding="utf-8")
    seen: list[bool] = []

    def record_exit(_status: int) -> None:
        seen.append(held.exists())
        raise _Exited

    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(serve_logging.os, "_exit", record_exit)
    monkeypatch.setattr(serve_logging, "_set_backstop", lambda seconds: None)  # no real alarm

    with exit_removals.hold(held), pytest.raises(_Exited):
        serve_logging._exit_at_the_deadline(1.0)

    assert seen == [False]


def test_a_failed_dump_still_removes_the_temp_file_and_exits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from lilbee.cli.commands import serve_logging
    from lilbee.runtime.exit_removals import exit_removals

    class _Exited(Exception):
        pass

    held = tmp_path / ".pages.parquet.0123456789abcdef.tmp"
    held.write_text("half a dataset", encoding="utf-8")
    seen: list[bool] = []

    def record_exit(_status: int) -> None:
        seen.append(held.exists())
        raise _Exited

    def broken_path() -> Path:
        raise OSError("the disk is full")

    monkeypatch.setattr(serve_logging, "_fault_log_path", broken_path)
    monkeypatch.setattr(serve_logging.os, "_exit", record_exit)
    monkeypatch.setattr(serve_logging, "_set_backstop", lambda seconds: None)  # no real alarm

    with exit_removals.hold(held), pytest.raises(_Exited):
        serve_logging._exit_at_the_deadline(1.0)

    assert seen == [False]


def test_a_failed_removal_still_exits_at_the_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from lilbee.cli.commands import serve_logging
    from lilbee.core.config import cfg

    class _Exited(Exception):
        pass

    statuses: list[int] = []

    def record_exit(status: int) -> None:
        statuses.append(status)
        raise _Exited

    def broken_removal() -> None:
        raise RuntimeError("the removal list is corrupt")

    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(
        type(serve_logging.exit_removals), "remove_all", staticmethod(broken_removal)
    )
    monkeypatch.setattr(serve_logging.os, "_exit", record_exit)
    monkeypatch.setattr(serve_logging, "_set_backstop", lambda seconds: None)  # no real alarm

    with pytest.raises(_Exited):
        serve_logging._exit_at_the_deadline(1.0)

    assert statuses == [_DEADLINE_EXIT_STATUS]


def _provider_with(work: DaemonCall[object] | None) -> FleetProvider:
    provider = FleetProvider.__new__(FleetProvider)
    provider._lock = threading.Lock()
    provider._reload_done = threading.Condition(provider._lock)
    provider._stopped = threading.Event()
    provider._fleet_work = work
    return provider


def _answer_of_a_join(provider: FleetProvider, work: DaemonCall[None]) -> list[str]:
    """Join *work* on a thread and return what the caller heard within the wake limit."""
    heard: list[str] = []

    def join() -> None:
        try:
            provider._join_fleet_work(work)
        except ProviderError as exc:
            heard.append(str(exc))

    caller = threading.Thread(target=join, daemon=True)
    caller.start()
    caller.join(_WAKE_LIMIT_S)
    return heard


def test_stop_waiting_answers_a_joined_caller_inside_the_wake_limit() -> None:
    release = threading.Event()
    work: DaemonCall[None] = DaemonCall(lambda: release.wait() and None, name="held")
    provider = _provider_with(work)
    provider.stop_waiting()
    heard = _answer_of_a_join(provider, work)
    release.set()
    assert any("The server is stopping" in line for line in heard), heard


def test_stop_waiting_answers_a_caller_that_joins_later_inside_the_wake_limit() -> None:
    release = threading.Event()
    provider = _provider_with(None)
    provider._run_fleet_work = release.wait  # type: ignore[method-assign]
    provider.stop_waiting()
    work = provider._start_fleet_work()
    heard = _answer_of_a_join(provider, work)
    release.set()
    assert any("The server is stopping" in line for line in heard), heard


def test_the_signal_teardown_tells_the_provider_before_it_clears_the_services() -> None:
    calls = MagicMock()
    services_module.set_services(calls.services)
    calls.services.provider.stop_waiting.side_effect = lambda: calls.seen(
        services_module.peek_services() is calls.services
    )
    services_module._lifecycle._stop(signal.SIGTERM)
    # Told before the services clear, and again as the cleared provider is torn down.
    assert calls.seen.call_args_list == [call(True), call(False)]
    calls.services.provider.shutdown.assert_called_once_with()
    assert services_module.peek_services() is None


def test_answering_the_waiters_marks_the_server_as_stopping_until_the_next_serve() -> None:
    services_module.set_server_exit_hook(lambda _status: None)
    try:
        assert services_module.server_is_stopping() is False
        services_module.answer_provider_waiters()
        assert services_module.server_is_stopping() is True
        services_module.set_server_exit_hook(lambda _status: None)
        assert services_module.server_is_stopping() is False
    finally:
        services_module.set_server_exit_hook(None)


def test_stop_waiting_with_no_work_has_nothing_to_wake() -> None:
    provider = _provider_with(None)
    provider.stop_waiting()
    assert provider._stopped.is_set()


def test_the_routing_provider_forwards_stop_waiting_to_the_native_side_only() -> None:
    routing = RoutingProvider.__new__(RoutingProvider)
    routing._local = None
    routing.stop_waiting()
    routing._local = MagicMock()
    routing.stop_waiting()
    routing._local.stop_waiting.assert_called_once_with()


def test_a_provider_with_no_work_ignores_stop_waiting() -> None:
    assert LLMProvider.stop_waiting(MagicMock()) is None
