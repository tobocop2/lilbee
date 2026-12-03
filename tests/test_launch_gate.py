"""The launch gate: card locks held from the engine's start until it answers health."""

from __future__ import annotations

import http.server
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import psutil
import pytest
from filelock import FileLock
from filelock import Timeout as LockTimeout

import lilbee
from lilbee.providers.fleet import launch_gate
from lilbee.providers.fleet.launch_gate import (
    engine_is_healthy,
    lock_files,
    main,
    run,
)

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="a signal ends a process there")

_ENGINE_SRC = r"""
import http.server, os, signal, sys, time

port, mode, marks = int(sys.argv[1]), sys.argv[2], sys.argv[3]


def mark(name):
    with open(os.path.join(marks, name), "w") as handle:
        handle.write(str(os.getpid()))


def on_term(*_):
    mark("termed")
    os._exit(0)


signal.signal(signal.SIGTERM, on_term)
mark("started")
if mode == "exit3":
    sys.exit(3)
if mode == "kill-self":
    os.kill(os.getpid(), signal.SIGKILL)
if mode == "hang":
    time.sleep(120)


ok_path = "/live" if mode == "serve-live" else "/health"


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == ok_path else 503)
        self.end_headers()

    def log_message(self, *_):
        pass


time.sleep(0.6)
server = http.server.HTTPServer(("127.0.0.1", port), Handler)
mark("ready")
server.timeout = 0.1
end = time.time() + 2.5
while time.time() < end:
    server.handle_request()
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for(condition: Callable[[], bool], what: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


def _lock_is_held(path: Path) -> bool:
    probe = FileLock(path)
    try:
        probe.acquire(timeout=0)
    except LockTimeout:
        return True
    probe.release()
    return False


class _Engine:
    """A stand-in engine process: it marks its progress in files and answers health."""

    def __init__(self, folder: Path) -> None:
        self.marks = folder / "marks"
        self.marks.mkdir()
        self.script = folder / "engine.py"
        self.script.write_text(_ENGINE_SRC, encoding="utf-8")
        self.port = _free_port()

    def argv(self, mode: str) -> list[str]:
        return [sys.executable, str(self.script), str(self.port), mode, str(self.marks)]

    def marked(self, name: str) -> bool:
        return (self.marks / name).exists()

    def pid(self, name: str) -> int:
        return int((self.marks / name).read_text(encoding="utf-8"))


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[_Engine]:
    yield _Engine(tmp_path)


@pytest.fixture(autouse=True)
def _keep_stop_handlers() -> Iterator[None]:
    """run() installs the process's stop handlers; give the test process its own back."""
    saved = {sig: signal.getsignal(sig) for sig in launch_gate._STOP_SIGNALS}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)


def _gate_process(engine: _Engine, lock: Path, mode: str) -> subprocess.Popen[bytes]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(lilbee.__file__).resolve().parent.parent)
    argv = [
        sys.executable,
        "-m",
        "lilbee.providers.fleet.launch_gate",
        "--port",
        str(engine.port),
        "--lock",
        str(lock),
        "--",
        *engine.argv(mode),
    ]
    return subprocess.Popen(argv, env=env)


class TestLockFiles:
    def test_the_named_locks_come_back_sorted(self, tmp_path: Path) -> None:
        b, a = tmp_path / "card-b.lock", tmp_path / "card-a.lock"
        assert lock_files([b, a], None) == [a, b]

    def test_a_sweep_adds_each_card_lock_already_in_its_folder(self, tmp_path: Path) -> None:
        old = tmp_path / "card-old.lock"
        old.write_text("", encoding="utf-8")
        (tmp_path / "other.lock").write_text("", encoding="utf-8")
        named = tmp_path / "card-new.lock"
        assert lock_files([named, old], tmp_path) == [named, old]

    def test_a_sweep_of_a_folder_with_no_cards_adds_nothing(self, tmp_path: Path) -> None:
        assert lock_files([], tmp_path) == []


class TestEngineIsHealthy:
    @staticmethod
    def _server(status: int) -> tuple[http.server.HTTPServer, int]:
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(status)
                self.end_headers()

            def log_message(self, *_args: object) -> None:
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, int(server.server_address[1])

    def test_a_200_answer_is_healthy(self) -> None:
        server, port = self._server(200)
        try:
            assert engine_is_healthy(port, "/health") is True
        finally:
            server.shutdown()
            server.server_close()

    def test_a_503_answer_is_not_healthy_yet(self) -> None:
        server, port = self._server(503)
        try:
            assert engine_is_healthy(port, "/health") is False
        finally:
            server.shutdown()
            server.server_close()

    def test_a_port_nobody_listens_on_is_not_healthy(self) -> None:
        assert engine_is_healthy(_free_port(), "/health") is False

    def test_an_answer_that_is_not_http_is_not_healthy(self) -> None:
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)

        def reply() -> None:
            conn, _ = listener.accept()
            conn.sendall(b"not http at all\r\n\r\n")
            conn.close()

        thread = threading.Thread(target=reply, daemon=True)
        thread.start()
        try:
            assert engine_is_healthy(int(listener.getsockname()[1]), "/health") is False
        finally:
            thread.join(timeout=10)
            listener.close()


class TestRun:
    def test_the_lock_is_held_while_the_engine_loads_and_freed_when_it_answers_health(
        self, engine: _Engine, tmp_path: Path
    ) -> None:
        lock = tmp_path / "locks" / "card-0.lock"
        seen: dict[str, bool] = {}

        def watch() -> None:
            _wait_for(lambda: engine.marked("started"), "the engine start")
            seen["held while loading"] = _lock_is_held(lock)
            _wait_for(lambda: engine.marked("ready"), "the engine to answer health")
            _wait_for(lambda: not _lock_is_held(lock), "the lock to be freed")
            seen["engine still running"] = not seen.get("returned", False)

        watcher = threading.Thread(target=watch)
        watcher.start()
        code = run(engine.argv("serve"), port=engine.port, locks=[lock])
        seen["returned"] = True
        watcher.join(timeout=30)
        assert code == 0
        assert seen == {
            "held while loading": True,
            "engine still running": True,
            "returned": True,
        }

    def test_the_lock_is_freed_when_an_engine_that_exits_at_start_ends_the_wait(
        self, engine: _Engine, tmp_path: Path
    ) -> None:
        lock = tmp_path / "card-0.lock"
        assert run(engine.argv("exit3"), port=engine.port, locks=[lock]) == 3
        assert not _lock_is_held(lock)

    def test_the_health_path_of_the_launch_is_the_one_polled(
        self, engine: _Engine, tmp_path: Path
    ) -> None:
        lock = tmp_path / "card-0.lock"
        done: list[bool] = []

        def watch() -> None:
            _wait_for(lambda: engine.marked("ready"), "the engine to answer")
            _wait_for(lambda: not _lock_is_held(lock), "the lock to be freed")
            done.append(not engine_is_healthy(engine.port, "/health"))

        watcher = threading.Thread(target=watch)
        watcher.start()
        code = run(engine.argv("serve-live"), port=engine.port, health_path="/live", locks=[lock])
        watcher.join(timeout=30)
        assert (code, done) == (0, [True])

    @posix_only
    def test_an_engine_that_a_signal_ends_gives_the_shell_exit_code_of_that_signal(
        self, engine: _Engine, tmp_path: Path
    ) -> None:
        code = run(engine.argv("kill-self"), port=engine.port, locks=[tmp_path / "card-0.lock"])
        assert code == 128 + signal.SIGKILL

    def test_a_launch_that_takes_no_lock_runs_the_engine(self, engine: _Engine) -> None:
        assert run(engine.argv("exit3"), port=engine.port) == 3

    @posix_only
    def test_a_stop_signal_before_the_engine_starts_ends_the_launch_without_an_engine(
        self, engine: _Engine, tmp_path: Path
    ) -> None:
        lock = tmp_path / "card-0.lock"
        holder = FileLock(lock)
        holder.acquire()
        timer = threading.Timer(0.5, os.kill, args=(os.getpid(), signal.SIGTERM))
        timer.start()
        try:
            with pytest.raises(SystemExit) as stopped:
                run(engine.argv("serve"), port=engine.port, locks=[lock])
        finally:
            timer.cancel()
            holder.release()
        assert stopped.value.code == 128 + signal.SIGTERM
        assert not engine.marked("started")


class TestStopForwarder:
    def test_a_stop_before_the_engine_may_run_exits_with_the_signal_code(self) -> None:
        forwarder = launch_gate._StopForwarder()
        with pytest.raises(SystemExit) as stopped:
            forwarder.handle(signal.SIGTERM, None)
        assert stopped.value.code == 128 + signal.SIGTERM

    def test_a_stop_while_the_engine_runs_ends_the_engine(self) -> None:
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        forwarder = launch_gate._StopForwarder()
        forwarder.engine_may_run = True
        forwarder.attach(child)
        try:
            forwarder.handle(signal.SIGTERM, None)
            assert child.wait(timeout=30) != 0
        finally:
            child.kill()
            child.wait()

    def test_a_stop_that_arrives_while_the_engine_starts_ends_it_when_it_is_known(self) -> None:
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        forwarder = launch_gate._StopForwarder()
        forwarder.engine_may_run = True
        forwarder.handle(signal.SIGTERM, None)
        assert forwarder.stopped
        assert child.poll() is None
        try:
            forwarder.attach(child)
            assert child.wait(timeout=30) != 0
        finally:
            child.kill()
            child.wait()


class TestGateProcess:
    def test_a_killed_holder_releases_its_lock_while_its_engine_lives(
        self, engine: _Engine, tmp_path: Path
    ) -> None:
        lock = tmp_path / "locks" / "card-0.lock"
        gate = _gate_process(engine, lock, "hang")
        try:
            _wait_for(lambda: engine.marked("started"), "the engine start")
            assert _lock_is_held(lock)
            gate.kill()
            gate.wait(timeout=30)
            _wait_for(lambda: not _lock_is_held(lock), "the lock of the killed holder")
            assert psutil.pid_exists(engine.pid("started"))
        finally:
            gate.kill()
            if engine.marked("started"):
                psutil.Process(engine.pid("started")).kill()

    def test_a_second_launch_waits_for_the_first_to_answer_health(
        self, engine: _Engine, tmp_path: Path
    ) -> None:
        lock = tmp_path / "locks" / "card-0.lock"
        first = _gate_process(engine, lock, "serve")
        try:
            _wait_for(lambda: engine.marked("started"), "the first engine start")
            started_at = time.monotonic()
            with FileLock(lock, timeout=30):
                waited_s = time.monotonic() - started_at
                assert engine.marked("ready")
            assert waited_s >= 0.3
        finally:
            first.wait(timeout=60)

    @posix_only
    def test_a_stop_signal_to_the_gate_reaches_the_engine(
        self, engine: _Engine, tmp_path: Path
    ) -> None:
        gate = _gate_process(engine, tmp_path / "card-0.lock", "hang")
        try:
            _wait_for(lambda: engine.marked("started"), "the engine start")
            gate.send_signal(signal.SIGTERM)
            assert gate.wait(timeout=30) == 0
            assert engine.marked("termed")
        finally:
            gate.kill()
            if engine.marked("started") and psutil.pid_exists(engine.pid("started")):
                psutil.Process(engine.pid("started")).kill()


class TestMain:
    def test_the_command_after_the_separator_runs_with_the_locks_before_it(
        self, engine: _Engine, tmp_path: Path
    ) -> None:
        lock = tmp_path / "locks" / "card-0.lock"
        code = main(
            ["--port", str(engine.port), "--lock", str(lock), "--", *engine.argv("exit3")]
        )
        assert code == 3
        assert lock.exists()

    def test_the_sweep_folder_locks_every_card_in_it(self, engine: _Engine, tmp_path: Path) -> None:
        card = tmp_path / "card-9.lock"
        card.write_text("", encoding="utf-8")
        held = FileLock(card)
        held.acquire()
        timer = threading.Timer(0.8, held.release)
        timer.start()
        started_at = time.monotonic()
        code = main(
            ["--port", str(engine.port), "--sweep", str(tmp_path), "--", *engine.argv("exit3")]
        )
        timer.join()
        assert code == 3
        assert time.monotonic() - started_at >= 0.7

    def test_a_command_line_without_an_engine_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit) as refused:
            main(["--port", "5000", "--lock", str(tmp_path / "card-0.lock"), "--"])
        assert refused.value.code == 2

    def test_a_command_line_without_a_separator_is_refused(self) -> None:
        with pytest.raises(SystemExit) as refused:
            main(["--port", "5000"])
        assert refused.value.code == 2
