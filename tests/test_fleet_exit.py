"""A real server process ends after a real SIGINT while an engine start is stuck."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from tests._signals import child_preexec

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="SIGINT is POSIX here")

# The fake write bound is longer than the shutdown bound, so the signal lands with
# the request open. Exit needs both bounds; the budget is far below the rejected
# fix's 6 min 17 s.
_WRITE_BOUND_S = 2
_SHUTDOWN_BOUND_S = 1
_EXIT_BUDGET_S = 20.0
_WAIT_FOR_SERVER_S = 30.0
_INTERRUPTED_STATUS = 130
_SIGTERM_STATUS = 143
_SIGHUP_STATUS = 129
_STOPPING = "The server is stopping."
_OPEN_EXIT_NOTE = "lilbee: the library is still opening; exiting now. The next start finishes it."
_LIBRARY_WAIT = "lilbee is opening the library. Try again in a few seconds."
_SAVED_PLACEMENT = 'placement = "{}"\n'

_PROBE_SETUP = f"""
import signal, sys, threading
import typer
from lilbee.app.services import install_engine_lifecycle_hooks
from lilbee.cli.commands import servers
from lilbee.core.config import cfg
from lilbee.providers.fleet import provider as fleet

fleet._FLEET_WAIT_S = {_WRITE_BOUND_S}
fleet._SHUTDOWN_WORK_WAIT_S = {_SHUTDOWN_BOUND_S}
# Unbuffered, print writes the text and the newline apart, so two threads merge lines.
sys.stdout.reconfigure(line_buffering=True)
cfg.allow_http_engines = True
cfg.allow_http_placement = True
# The memory route reads the fleet only with memory on and an embedding model set.
cfg.memory_enabled = True
cfg.embedding_model = "owner/embed-GGUF/embed.Q8_0.gguf"
# A runner in the background starts this process with SIGINT ignored; a shell does not.
signal.signal(signal.SIGINT, signal.default_int_handler)

def _stuck(self, root):
    print("stuck", flush=True)
    threading.Event().wait()

fleet.FleetProvider._acquire_engine = _stuck
join = fleet.FleetProvider._join_fleet_work

def _joined(self, work, *, bounded=True):
    if bounded:
        print("joined", flush=True)
    join(self, work, bounded=bounded)

fleet.FleetProvider._join_fleet_work = _joined
teardown = fleet.FleetProvider._release_engines

def _announced(self, **kwargs):
    teardown(self, **kwargs)
    if self._shut_down:
        print("teardown", flush=True)

fleet.FleetProvider._release_engines = _announced
"""

# A request waits for the library before it reaches a route, and the server's own open
# runs in the background, so the "library" line tells the test that a request can pass.
_BUILD_WITH_THE_LIBRARY_OPEN = """
def _start_the_stuck_build():
    from lilbee.app.services import get_services
    from lilbee.providers.roles import WorkerRole
    services = get_services()
    services.store.get_db()
    print(f"library open={services.store.is_open}", flush=True)
    services.provider._get_local()._ensure_fleet(list(WorkerRole), bounded=False)
"""

_BUILD_WITH_THE_LIBRARY_HELD = """
from lilbee.data.store.core import Store
from lilbee.server import app

app._UPGRADE_WAIT_SECONDS = 0.1
Store._open_held = lambda self: threading.Event().wait()

def _start_the_stuck_build():
    from lilbee.app.services import get_services
    from lilbee.providers.roles import WorkerRole
    get_services().provider._get_local()._ensure_fleet(list(WorkerRole), bounded=False)
"""

# Building the app adds a key to the class dict of typing.Generic, and a model class that
# another thread builds at that moment fails. The build thread starts once the app exists.
_START_THE_BUILD_AFTER_THE_APP = """
from lilbee import server as server_package

_create_app = server_package.create_app

def _create_app_then_build():
    app = _create_app()
    threading.Thread(target=_start_the_stuck_build, daemon=True).start()
    return app

server_package.create_app = _create_app_then_build
"""

_PROBE_SERVE = """
# The command line installs these before it runs a command.
install_engine_lifecycle_hooks()
try:
    servers.serve(host="127.0.0.1", port=0, data_dir=None, use_global=False)
except typer.Exit as exit_:
    print(f"exit {exit_.exit_code}", flush=True)
    sys.exit(exit_.exit_code)
except KeyboardInterrupt:
    # The interpreter's own status for an unhandled interrupt varies. A normal exit
    # still joins threads and runs atexit, which is what this test proves.
    print("interrupted", flush=True)
    sys.exit(130)
"""

_NO_BUNDLED_ENGINE = """
from lilbee.providers.fleet import binary
binary._bundled_tool = lambda tool: None
"""

_RUN = _START_THE_BUILD_AFTER_THE_APP + _PROBE_SERVE
_PROBE = _PROBE_SETUP + _BUILD_WITH_THE_LIBRARY_OPEN + _RUN
_PROBE_LIBRARY_HELD = _PROBE_SETUP + _BUILD_WITH_THE_LIBRARY_HELD + _RUN
_PROBE_NO_ENGINE = _PROBE_SETUP + _NO_BUNDLED_ENGINE + _BUILD_WITH_THE_LIBRARY_OPEN + _RUN

# The placement route plans before it saves, and the plan reads the engine's devices.
_FAKE_LLAMA_SERVER = "#!/bin/sh\necho 'Available devices:'\n"


def _plant_engine(home: Path) -> Path:
    """Write an engine that lists no device, so a plan does not depend on this machine."""
    binary = home / "fake-llama-server"
    binary.write_text(_FAKE_LLAMA_SERVER, encoding="utf-8")
    binary.chmod(0o755)
    return binary


class _Server:
    """The probe process and the lines it printed, read on a thread.

    PATH is empty, so a llama-server on this machine cannot stand in for *engine*.
    """

    def __init__(self, home: Path, probe: str = _PROBE, *, engine: Path | None = None) -> None:
        env = {
            **os.environ,
            "LILBEE_DATA": str(home),
            "LILBEE_MEMORY_ENABLED": "true",
            "HOME": str(home),
            "PATH": "",
            "LILBEE_LLAMA_SERVER_PATH": "" if engine is None else str(engine),
        }
        self.process = subprocess.Popen(
            [sys.executable, "-c", probe],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            preexec_fn=child_preexec(),
        )
        self.lines: list[str] = []
        self._changed = threading.Condition()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            with self._changed:
                self.lines.append(line.strip())
                self._changed.notify_all()

    def wait_for_line(self, start: str) -> str:
        with self._changed:
            found = self._changed.wait_for(
                lambda: any(line.startswith(start) for line in self.lines), _WAIT_FOR_SERVER_S
            )
            assert found, f"no line {start!r} in {self.lines}"
            return next(line for line in self.lines if line.startswith(start))

    def port(self) -> int:
        return int(self.wait_for_line("Listening on").rsplit(":", 1)[1])

    def stop_and_time_the_exit(self) -> float:
        """Send SIGINT; return the seconds until the process ended."""
        sent = time.monotonic()
        self.process.send_signal(signal.SIGINT)
        return self.time_the_exit(sent)

    def time_the_exit(self, sent: float) -> float:
        """Return the seconds from *sent* until the process ended."""
        try:
            self.process.wait(timeout=_EXIT_BUDGET_S)
        except subprocess.TimeoutExpired:
            pytest.fail(
                f"the process was alive {_EXIT_BUDGET_S} s after the stop: {self.lines[-5:]}"
            )
        self._reader.join(_EXIT_BUDGET_S)
        return time.monotonic() - sent


def _running(started: _Server) -> Iterator[_Server]:
    """Yield *started*; a failure at any point leaves no process behind."""
    yield started
    if started.process.poll() is None:
        started.process.kill()
    started.process.wait()


@pytest.fixture
def server(tmp_path: Path) -> Iterator[_Server]:
    """The probe server, with the library open before the build sticks."""
    yield from _running(_Server(tmp_path, engine=_plant_engine(tmp_path)))


@pytest.fixture
def server_with_the_real_write_wait(tmp_path: Path) -> Iterator[_Server]:
    probe = _PROBE.replace(f"fleet._FLEET_WAIT_S = {_WRITE_BOUND_S}\n", "")
    assert probe != _PROBE
    yield from _running(_Server(tmp_path, probe, engine=_plant_engine(tmp_path)))


@pytest.fixture
def server_with_the_library_held(tmp_path: Path) -> Iterator[_Server]:
    """The probe server, with a library open that never ends."""
    yield from _running(_Server(tmp_path, _PROBE_LIBRARY_HELD, engine=_plant_engine(tmp_path)))


@pytest.fixture
def server_with_no_engine(tmp_path: Path) -> Iterator[_Server]:
    """The probe server on a machine with no engine binary."""
    yield from _running(_Server(tmp_path, _PROBE_NO_ENGINE))


def _request(
    home: Path, port: int, method: str, path: str, body: dict[str, str] | None
) -> httpx.Response:
    """Send one request with the token the server wrote under *home*."""
    token = json.loads(next(home.rglob("server.json")).read_text(encoding="utf-8"))["token"]
    return httpx.request(
        method,
        f"http://127.0.0.1:{port}{path}",
        json=body,
        headers={"Authorization": f"Bearer {token}"},
        timeout=_EXIT_BUDGET_S,
    )


def _assert_ended_by_the_signal(
    server: _Server, elapsed: float, *, open_still_running: bool = False
) -> None:
    """The exit status and the one teardown; an open that still runs ends the process at once."""
    assert elapsed < _EXIT_BUDGET_S
    assert server.process.returncode == _INTERRUPTED_STATUS, "\n".join(server.lines)
    if open_still_running:
        assert _OPEN_EXIT_NOTE in server.lines, "\n".join(server.lines)
    else:
        assert f"exit {_INTERRUPTED_STATUS}" in server.lines
    assert server.lines.count("teardown") == 1, "\n".join(server.lines)


def _sigint_with_a_request_open(
    server: _Server, home: Path, method: str, path: str, body: dict[str, str] | None
) -> tuple[float, httpx.Response]:
    """Open a request that joins the stuck build, then send SIGINT."""
    return _signal_with_a_request_open(server, home, method, path, body, signal.SIGINT)


def _signal_with_a_request_open(
    server: _Server,
    home: Path,
    method: str,
    path: str,
    body: dict[str, str] | None,
    signum: signal.Signals,
) -> tuple[float, httpx.Response]:
    """Open a request that joins the stuck build, then send *signum*."""
    port = server.port()
    assert server.wait_for_line("library") == "library open=True"
    server.wait_for_line("stuck")
    answer: list[httpx.Response] = []
    client = threading.Thread(
        target=lambda: answer.append(_request(home, port, method, path, body)), daemon=True
    )
    client.start()
    server.wait_for_line("joined")
    sent = time.monotonic()
    server.process.send_signal(signum)
    client.join(_EXIT_BUDGET_S)
    assert not client.is_alive()
    assert answer, f"the request got no response: {server.lines[-5:]}"
    return server.time_the_exit(sent), answer[0]


def test_a_server_with_a_queued_write_ends_after_sigint(server: _Server, tmp_path: Path) -> None:
    elapsed, answer = _sigint_with_a_request_open(
        server, tmp_path, "PUT", "/api/engines/preferred", {"engine": "llama.cpp"}
    )
    _assert_ended_by_the_signal(server, elapsed)
    assert answer.status_code == 503
    assert answer.json()["detail"] == (
        "The engine choice is saved, but the running server could not apply it: "
        f"{_STOPPING} Restart lilbee to use the choice."
    )


@pytest.mark.parametrize(
    ("method", "path", "body", "what"),
    [
        ("PUT", "/api/engines/preferred", {"engine": "llama.cpp"}, "engine choice"),
        ("DELETE", "/api/placement", None, "placement"),
    ],
    ids=["engine", "placement"],
)
def test_a_write_wait_past_the_grace_still_says_it_is_saved(
    server_with_the_real_write_wait: _Server,
    tmp_path: Path,
    method: str,
    path: str,
    body: dict[str, str] | None,
    what: str,
) -> None:
    (tmp_path / "config.toml").write_text(_SAVED_PLACEMENT, encoding="utf-8")
    elapsed, answer = _sigint_with_a_request_open(
        server_with_the_real_write_wait, tmp_path, method, path, body
    )
    _assert_ended_by_the_signal(server_with_the_real_write_wait, elapsed)
    assert answer.status_code == 503
    assert f"The {what} is saved" in answer.json()["detail"]
    assert _STOPPING in answer.json()["detail"]


@pytest.mark.parametrize(
    ("signal_name", "status"),
    [("SIGTERM", _SIGTERM_STATUS), ("SIGHUP", _SIGHUP_STATUS)],
)
@pytest.mark.parametrize(
    ("method", "path", "body", "what"),
    [
        ("PUT", "/api/engines/preferred", {"engine": "llama.cpp"}, "engine choice"),
        ("DELETE", "/api/placement", None, "placement"),
    ],
    ids=["engine", "placement"],
)
def test_a_hard_exit_signal_with_a_queued_write_says_it_is_saved_and_keeps_its_status(
    server_with_the_real_write_wait: _Server,
    tmp_path: Path,
    method: str,
    path: str,
    body: dict[str, str] | None,
    what: str,
    signal_name: str,
    status: int,
) -> None:
    server = server_with_the_real_write_wait
    signum = signal.Signals[signal_name]
    (tmp_path / "config.toml").write_text(_SAVED_PLACEMENT, encoding="utf-8")
    _, answer = _signal_with_a_request_open(server, tmp_path, method, path, body, signum)
    assert answer.status_code == 503
    assert f"The {what} is saved" in answer.json()["detail"]
    assert _STOPPING in answer.json()["detail"]
    assert server.process.returncode == status, "\n".join(server.lines)
    assert server.lines.count("teardown") == 1, "\n".join(server.lines)
    assert "Timeout (" not in next(tmp_path.rglob("server-fault.log")).read_text(encoding="utf-8")


def test_a_server_with_a_queued_memory_write_ends_after_sigint(
    server: _Server, tmp_path: Path
) -> None:
    elapsed, answer = _sigint_with_a_request_open(
        server, tmp_path, "POST", "/api/memories", {"text": "a note"}
    )
    _assert_ended_by_the_signal(server, elapsed)
    assert answer.status_code == 503
    assert answer.json()["detail"] == _STOPPING


@pytest.mark.parametrize(
    ("signal_name", "status"),
    [
        ("SIGINT", _INTERRUPTED_STATUS),
        ("SIGTERM", _SIGTERM_STATUS),
        ("SIGHUP", _SIGHUP_STATUS),
    ],
)
def test_a_queued_memory_write_answers_at_once_on_a_stop_signal(
    server_with_the_real_write_wait: _Server, tmp_path: Path, signal_name: str, status: int
) -> None:
    """The write waits the full bound on the engines; the client waits 20 s, so it fails late."""
    server = server_with_the_real_write_wait
    _, answer = _signal_with_a_request_open(
        server, tmp_path, "POST", "/api/memories", {"text": "a note"}, signal.Signals[signal_name]
    )
    assert answer.status_code == 503
    assert answer.json()["detail"] == _STOPPING
    assert server.process.returncode == status, "\n".join(server.lines)
    assert server.lines.count("teardown") == 1, "\n".join(server.lines)


def test_a_server_with_a_queued_placement_write_says_it_is_saved(
    server: _Server, tmp_path: Path
) -> None:
    config = tmp_path / "config.toml"
    config.write_text(_SAVED_PLACEMENT, encoding="utf-8")
    elapsed, answer = _sigint_with_a_request_open(
        server, tmp_path, "DELETE", "/api/placement", None
    )
    _assert_ended_by_the_signal(server, elapsed)
    assert answer.status_code == 503
    assert answer.json()["detail"] == (
        "The placement is saved, but the running server could not apply it: "
        f"{_STOPPING} Restart lilbee to use the placement."
    )
    assert "placement" not in config.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("DELETE", "/api/placement", None),
        ("PUT", "/api/engines/preferred", {"engine": "llama.cpp"}),
        ("POST", "/api/memories", {"text": "a note"}),
    ],
)
def test_a_request_before_the_library_opens_changes_nothing_and_joins_nothing(
    server_with_the_library_held: _Server,
    tmp_path: Path,
    method: str,
    path: str,
    body: dict[str, str] | None,
) -> None:
    server = server_with_the_library_held
    port = server.port()
    server.wait_for_line("stuck")
    config = tmp_path / "config.toml"
    config.write_text(_SAVED_PLACEMENT, encoding="utf-8")
    answer = _request(tmp_path, port, method, path, body)
    assert answer.status_code == 503
    assert answer.json()["detail"] == _LIBRARY_WAIT
    assert config.read_text(encoding="utf-8") == _SAVED_PLACEMENT
    assert not any(line.startswith("joined") for line in server.lines), server.lines
    _assert_ended_by_the_signal(server, server.stop_and_time_the_exit(), open_still_running=True)


def test_a_placement_clear_with_no_engine_removes_the_saved_placement(
    server_with_no_engine: _Server, tmp_path: Path
) -> None:
    server = server_with_no_engine
    port = server.port()
    assert server.wait_for_line("library") == "library open=True"
    config = tmp_path / "config.toml"
    config.write_text(_SAVED_PLACEMENT, encoding="utf-8")
    answer = _request(tmp_path, port, "DELETE", "/api/placement", None)
    assert answer.status_code == 200, answer.text
    assert answer.json()["manual"] is False
    assert "placement" not in config.read_text(encoding="utf-8")
    assert not any(line.startswith("joined") for line in server.lines), server.lines
    _assert_ended_by_the_signal(server, server.stop_and_time_the_exit())


def test_a_server_with_no_write_ends_after_sigint(server: _Server) -> None:
    server.port()
    assert server.wait_for_line("library") == "library open=True"
    server.wait_for_line("stuck")
    elapsed = server.stop_and_time_the_exit()
    _assert_ended_by_the_signal(server, elapsed)
