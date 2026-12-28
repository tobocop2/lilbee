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
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
from filelock import FileLock
from filelock import Timeout as LockTimeout

import lilbee
from lilbee.providers.fleet import launch_gate
from lilbee.providers.fleet.card_scope import HOST_LOCK_NAME, CardKey
from lilbee.providers.fleet.gpu_backends.nvidia import NvidiaCard
from lilbee.providers.fleet.gpu_env import CUDA_VISIBLE_VAR
from lilbee.providers.fleet.launch_gate import (
    ANY_LOCK_FLAG,
    HEALTH_PATH_FLAG,
    LOCK_FLAG,
    SWEEP_FLAG,
    engine_is_healthy,
    lock_files,
    main,
    take_locks,
)
from tests._reserved_port import reserved_port
from tests.conftest import child_pythonpath

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="a signal ends a process there")

_ENGINE_SRC = r"""
import http.server, os, signal, subprocess, sys, time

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
if mode == "hang-with-child":
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    with open(os.path.join(marks, "worker"), "w") as handle:
        handle.write(str(worker.pid))
    time.sleep(120)


ok_path = "/live" if mode == "serve-live" else "/health"


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == ok_path else 503)
        self.end_headers()

    def log_message(self, *_):
        pass


class SharedPortServer(http.server.HTTPServer):
    allow_reuse_port = True


time.sleep(0.6)
server = SharedPortServer(("127.0.0.1", port), Handler)
mark("ready")
server.timeout = 0.1
end = time.time() + 2.5
while time.time() < end:
    server.handle_request()
"""


def _wait_for(condition: Callable[[], bool], what: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


def _process_runs(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


class TestProgressWatch:
    """A load makes progress when a process of its tree uses CPU time, grows or reads."""

    @staticmethod
    def _stalled_after(
        monkeypatch: pytest.MonkeyPatch,
        usages: list[dict[tuple[int, float], launch_gate._Usage]],
        times: list[int] | None = None,
    ) -> list[bool]:
        """The verdict at each sample with a 25 s window, one sample every 10 s by default."""
        clock = iter([0, *(times or range(10, 10 * (len(usages) + 1), 10))])
        samples = iter(usages)
        monkeypatch.setattr(launch_gate, "time", SimpleNamespace(monotonic=lambda: next(clock)))
        monkeypatch.setattr(launch_gate, "_tree_usage", lambda _pid: next(samples))
        watch = launch_gate._ProgressWatch(1, 25.0)
        return [watch.stalled() for _ in usages]

    @staticmethod
    def _one(
        cpu_s: float | None = 0.0, resident: int | None = 0, read: int | None = 0
    ) -> dict[tuple[int, float], launch_gate._Usage]:
        return {(1, 0.0): launch_gate._Usage(cpu_s, resident, read)}

    def test_cpu_time_is_progress(self, monkeypatch: pytest.MonkeyPatch) -> None:
        usages = [self._one(cpu_s=second) for second in (2, 4, 6, 8, 10)]
        assert self._stalled_after(monkeypatch, usages) == [False] * 5

    def test_memory_growth_is_progress(self, monkeypatch: pytest.MonkeyPatch) -> None:
        usages = [self._one(resident=n * launch_gate._PROGRESS_BYTES) for n in range(1, 6)]
        assert self._stalled_after(monkeypatch, usages) == [False] * 5

    def test_reading_is_progress(self, monkeypatch: pytest.MonkeyPatch) -> None:
        usages = [self._one(read=n * launch_gate._PROGRESS_BYTES) for n in range(1, 6)]
        assert self._stalled_after(monkeypatch, usages) == [False] * 5

    def test_a_tree_that_only_idles_stalls_after_the_window(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        usages = [self._one(cpu) for cpu in (5.0, 5.1, 5.2, 5.3)]
        assert self._stalled_after(monkeypatch, usages) == [False, False, False, True]

    def test_the_exit_of_a_busy_helper_does_not_hide_the_work_of_the_engine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        big = 100 * launch_gate._PROGRESS_BYTES
        helper = {2: launch_gate._Usage(100.0, big, big)}
        usages = [{**self._one(), **helper}]
        usages += [self._one(cpu_s=second) for second in (2, 4, 6, 8, 10)]
        assert self._stalled_after(monkeypatch, usages) == [False] * 6

    def test_a_pause_between_two_samples_is_not_a_stall(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        usages = [self._one(5.0)] * 5
        times = [10, 20, 9000, 9010, 9020]
        assert self._stalled_after(monkeypatch, usages, times) == [False] * 5

    def test_counts_that_cannot_be_read_never_stall_a_load(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        usages = [self._one(None, None, None)] * 5
        assert self._stalled_after(monkeypatch, usages) == [False] * 5

    def test_a_new_process_under_an_old_number_counts_from_zero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        usages = [{(1, 0.0): launch_gate._Usage(100.0, 0, 0)}]
        usages += [{(1, 9.0): launch_gate._Usage(cpu_s, 0, 0)} for cpu_s in (2, 4, 6, 8)]
        assert self._stalled_after(monkeypatch, usages) == [False] * 5

    def test_no_sample_is_read_before_the_sample_interval(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(launch_gate, "_tree_usage", lambda _pid: pytest.fail("sampled"))
        assert not launch_gate._ProgressWatch(os.getpid(), 25.0).stalled()

    def test_a_process_that_is_gone_uses_nothing(self) -> None:
        done = subprocess.Popen([sys.executable, "-c", ""])
        done.wait()
        assert launch_gate._tree_usage(done.pid) == {}

    def test_a_process_whose_reads_are_refused_still_reports_its_cpu_time(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(_process: psutil.Process) -> int:
            raise psutil.AccessDenied()

        monkeypatch.setattr(launch_gate, "_read_bytes", refuse)
        [usage] = [
            one
            for (pid, _), one in launch_gate._tree_usage(os.getpid()).items()
            if pid == os.getpid()
        ]
        assert usage.cpu_s > 0 and usage.read is None


class _FakeProcess:
    """A psutil process of a tree: its usage, its children and whether it is already gone."""

    def __init__(
        self,
        pid: int,
        *,
        user: float = 0.0,
        system: float = 0.0,
        rss: int = 0,
        gone: bool = False,
        hidden: bool = False,
        below: tuple[_FakeProcess, ...] = (),
    ) -> None:
        self.pid = pid
        self._times = SimpleNamespace(user=user, system=system)
        self._rss = rss
        self._gone = gone
        self._hidden = hidden
        self._below = below
        self.killed = False

    def children(self, recursive: bool = False) -> list[_FakeProcess]:
        found = list(self._below)
        if recursive:
            found += [deep for child in self._below for deep in child.children(recursive=True)]
        return found

    def _alive(self) -> None:
        if self._gone:
            raise psutil.NoSuchProcess(self.pid)

    def create_time(self) -> float:
        self._alive()
        return 100.0 + self.pid

    def _readable(self) -> None:
        self._alive()
        if self._hidden:
            raise psutil.AccessDenied(self.pid)

    def cpu_times(self) -> SimpleNamespace:
        self._readable()
        return self._times

    def memory_info(self) -> SimpleNamespace:
        self._readable()
        return SimpleNamespace(rss=self._rss)

    def kill(self) -> None:
        self._alive()
        self.killed = True


class TestTheTreeOfTheEngine:
    """The gate reads and kills every process below the engine, also one that just ended."""

    def test_every_process_of_the_tree_reports_its_own_usage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        grandchild = _FakeProcess(3, user=7.0, system=1.0, rss=30)
        child = _FakeProcess(2, user=3.0, system=2.0, rss=20, below=(grandchild,))
        ended = _FakeProcess(4, gone=True)
        root = _FakeProcess(1, user=1.0, system=0.5, rss=10, below=(ended, child))
        monkeypatch.setattr(launch_gate.psutil, "Process", lambda _pid: root)
        monkeypatch.setattr(launch_gate, "_read_bytes", lambda process: process.pid * 100)

        assert launch_gate._tree_usage(1) == {
            (1, 101.0): launch_gate._Usage(1.5, 10, 100),
            (2, 102.0): launch_gate._Usage(5.0, 20, 200),
            (3, 103.0): launch_gate._Usage(8.0, 30, 300),
        }

    def test_a_count_that_cannot_be_read_is_unknown(self, monkeypatch: pytest.MonkeyPatch) -> None:
        root = _FakeProcess(1, hidden=True)
        monkeypatch.setattr(launch_gate.psutil, "Process", lambda _pid: root)
        monkeypatch.setattr(launch_gate, "_read_bytes", lambda _process: None)

        assert launch_gate._tree_usage(1) == {(1, 101.0): launch_gate._Usage(None, None, None)}

    def test_the_kill_reaches_a_grandchild_past_a_process_that_ended(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        grandchild = _FakeProcess(3)
        ended = _FakeProcess(2, gone=True, below=(grandchild,))
        monkeypatch.setattr(
            launch_gate.psutil, "Process", lambda _pid: _FakeProcess(1, below=(ended,))
        )
        engine = _FakeProcess(1)

        launch_gate._kill_tree(engine)

        assert grandchild.killed and engine.killed

    def test_an_engine_that_is_gone_from_the_process_list_is_still_killed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def gone(pid: int) -> _FakeProcess:
            raise psutil.NoSuchProcess(pid)

        monkeypatch.setattr(launch_gate.psutil, "Process", gone)
        engine = _FakeProcess(1)

        launch_gate._kill_tree(engine)

        assert engine.killed

    def test_the_command_line_hands_the_stall_window_to_the_run_as_a_number(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: dict[str, object] = {}
        monkeypatch.setattr(launch_gate, "run", lambda _argv, **kwargs: seen.update(kwargs) or 0)

        launch_gate.main(["--port", "1", "--stall-s", "2.5", "--", "engine"])

        assert seen["stall_s"] == 2.5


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

    def __init__(self, folder: Path, port: int) -> None:
        self.marks = folder / "marks"
        self.marks.mkdir()
        self.script = folder / "engine.py"
        self.script.write_text(_ENGINE_SRC, encoding="utf-8")
        self.port = port

    def argv(self, mode: str) -> list[str]:
        return [sys.executable, str(self.script), str(self.port), mode, str(self.marks)]

    def marked(self, name: str) -> bool:
        return (self.marks / name).exists()

    def pid(self, name: str) -> int:
        return int((self.marks / name).read_text(encoding="utf-8"))


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[_Engine]:
    with reserved_port() as port:
        yield _Engine(tmp_path, port)


_HOST: dict[str, Path] = {}


class _StillLoading:
    """An engine process that is still running at each wait."""

    pid = os.getpid()

    def __init__(self) -> None:
        self.waits = 0

    def wait(self, timeout: float) -> int:
        self.waits += 1
        raise subprocess.TimeoutExpired("engine", timeout)


@pytest.fixture(autouse=True)
def _host_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test gets its own host-wide lock, and a host whose card list does not read."""
    _HOST["lock"] = tmp_path / "host" / HOST_LOCK_NAME
    monkeypatch.setattr(launch_gate, "read_nvidia_cards", lambda: [])


def run(argv: list[str], **kwargs: object) -> int:
    kwargs.setdefault("stall_s", 600.0)
    return launch_gate.run(argv, any_lock=_HOST["lock"], **kwargs)  # type: ignore[arg-type]


def _nvidia(index: int) -> NvidiaCard:
    return NvidiaCard(index=index, uuid=f"GPU-{index}", name="T4", total_bytes=1, free_bytes=1)


@pytest.fixture(autouse=True)
def _keep_stop_handlers() -> Iterator[None]:
    """run() installs the process's stop handlers; give the test process its own back."""
    saved = {sig: signal.getsignal(sig) for sig in launch_gate._STOP_SIGNALS}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)


def _gate_process(
    engine: _Engine, lock: Path, mode: str, *, sweep_dir: Path | None = None
) -> subprocess.Popen[bytes]:
    """A gate process over *engine*; *sweep_dir* adds the sweep an unpinned launch passes."""
    env = dict(os.environ)
    env["PYTHONPATH"] = child_pythonpath(Path(lilbee.__file__).resolve().parent.parent)
    argv = [
        sys.executable,
        "-m",
        "lilbee.providers.fleet.launch_gate",
        "--port",
        str(engine.port),
        "--stall-s",
        "600",
        "--any-lock",
        str(_HOST["lock"]),
        "--lock",
        str(lock),
    ]
    if sweep_dir is not None:
        argv += [SWEEP_FLAG, str(sweep_dir)]
    argv += ["--", *engine.argv(mode)]
    gate = subprocess.Popen(argv, env=env, start_new_session=not _on_windows())
    if not _on_windows():
        assert os.getpgid(gate.pid) != os.getpgrp()
    return gate


def _on_windows() -> bool:
    return sys.platform == "win32"


class TestLockFiles:
    def test_the_named_locks_come_back_sorted_and_the_host_lock_is_released(
        self, tmp_path: Path
    ) -> None:
        b, a = tmp_path / "card-b.lock", tmp_path / "card-a.lock"
        assert lock_files([b, a], None, _HOST["lock"]) == ([a, b], False)

    def test_a_sweep_adds_each_card_lock_already_in_its_folder(self, tmp_path: Path) -> None:
        old = tmp_path / "card-old.lock"
        old.write_text("", encoding="utf-8")
        (tmp_path / "other.lock").write_text("", encoding="utf-8")
        named = tmp_path / "card-new.lock"
        assert lock_files([named], tmp_path, _HOST["lock"])[0] == [named, old]

    def test_a_sweep_never_takes_the_host_lock_as_a_card(self, tmp_path: Path) -> None:
        host = tmp_path / HOST_LOCK_NAME
        host.write_text("", encoding="utf-8")
        assert lock_files([], tmp_path, host)[0] == []

    def test_a_sweep_with_no_card_reading_keeps_the_host_lock(self, tmp_path: Path) -> None:
        assert lock_files([], tmp_path, _HOST["lock"]) == ([], True)

    def test_a_sweep_creates_the_lock_of_every_card_that_reads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(launch_gate, "read_nvidia_cards", lambda: [_nvidia(1), _nvidia(0)])
        names = [CardKey(CUDA_VISIBLE_VAR, str(i)).lock_name for i in (0, 1)]
        found, keep_any = lock_files([], tmp_path, _HOST["lock"])
        assert (found, keep_any) == ([tmp_path / name for name in names], False)


class TestTakeLocks:
    def test_the_locks_are_held_until_the_stack_closes_and_the_host_lock_is_not(
        self, tmp_path: Path
    ) -> None:
        card = tmp_path / "card-0.lock"
        with ExitStack() as stack:
            take_locks(stack, _HOST["lock"], [card], None)
            assert (_lock_is_held(card), _lock_is_held(_HOST["lock"])) == (True, False)
        assert not _lock_is_held(card)

    def test_the_host_lock_stays_held_when_asked(self, tmp_path: Path) -> None:
        with ExitStack() as stack:
            take_locks(stack, _HOST["lock"], [], tmp_path)
            assert _lock_is_held(_HOST["lock"])
        assert not _lock_is_held(_HOST["lock"])

    def test_a_busy_card_leaves_the_host_lock_and_the_other_cards_free_while_it_waits(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        free, busy = tmp_path / "card-0.lock", tmp_path / "card-1.lock"
        seen: dict[str, bool] = {}
        taken, retried = threading.Event(), threading.Event()
        real_sleep = time.sleep

        def look() -> None:
            host = FileLock(_HOST["lock"])
            try:
                host.acquire(timeout=0)
            except LockTimeout:
                seen["host free while waiting"] = False
                return
            seen["host free while waiting"] = True
            seen["other card free while waiting"] = not _lock_is_held(free)
            host.release()

        def note_retry(seconds: float) -> None:
            # The gate's first retry sleep: the one moment it is known to hold what it keeps.
            if not retried.is_set():
                looker = threading.Thread(target=look)
                looker.start()
                looker.join()
            retried.set()
            real_sleep(seconds)

        monkeypatch.setattr(launch_gate, "time", SimpleNamespace(sleep=note_retry))

        def hold_until_seen() -> None:
            with FileLock(busy):
                taken.set()
                seen["waiting"] = retried.wait(timeout=30)

        thread = threading.Thread(target=hold_until_seen)
        thread.start()
        assert taken.wait(timeout=30)
        with ExitStack() as stack:
            take_locks(stack, _HOST["lock"], [free, busy], None)
            assert _lock_is_held(busy)
        thread.join(timeout=30)
        assert seen == {
            "waiting": True,
            "host free while waiting": True,
            "other card free while waiting": True,
        }

    def test_a_sweep_waits_for_a_held_card_and_ignores_a_free_stale_one(
        self, tmp_path: Path
    ) -> None:
        stale, held = tmp_path / "card-0.lock", tmp_path / "card-1.lock"
        stale.write_text("", encoding="utf-8")
        release = threading.Event()
        taken = threading.Event()
        done = threading.Event()

        def hold() -> None:
            with FileLock(held):
                taken.set()
                release.wait(timeout=30)

        def sweep() -> None:
            with ExitStack() as stack:
                take_locks(stack, _HOST["lock"], [], tmp_path)
                done.set()

        holder = threading.Thread(target=hold)
        holder.start()
        assert taken.wait(timeout=30)
        sweeper = threading.Thread(target=sweep)
        sweeper.start()
        waited = not done.wait(timeout=0.5)
        release.set()
        sweeper.join(timeout=30)
        holder.join(timeout=30)
        assert (waited, done.is_set()) == (True, True)

    def test_a_card_lock_made_while_the_host_lock_is_held_is_seen_by_the_sweep(
        self, tmp_path: Path
    ) -> None:
        card = tmp_path / "card-9.lock"
        host_taken, sweeping = threading.Event(), threading.Event()

        def pinned_launch() -> None:
            with FileLock(_HOST["lock"]):
                host_taken.set()
                sweeping.wait(timeout=30)
                time.sleep(0.2)
                held = FileLock(card)
                held.acquire()
            time.sleep(0.8)
            held.release()

        holder = threading.Thread(target=pinned_launch)
        holder.start()
        assert host_taken.wait(timeout=30)
        sweeping.set()
        started_at = time.monotonic()
        with ExitStack() as stack:
            take_locks(stack, _HOST["lock"], [], tmp_path)
            waited = time.monotonic() - started_at
        holder.join(timeout=30)
        assert waited >= 0.8

    def test_the_cards_are_taken_only_while_the_host_lock_is_held(self, tmp_path: Path) -> None:
        card = tmp_path / "card-0.lock"
        host_taken, release_host = threading.Event(), threading.Event()

        def hold_the_host() -> None:
            with FileLock(_HOST["lock"]):
                host_taken.set()
                release_host.wait(timeout=30)

        holder = threading.Thread(target=hold_the_host)
        holder.start()
        assert host_taken.wait(timeout=30)
        done = threading.Event()

        def take() -> None:
            with ExitStack() as stack:
                take_locks(stack, _HOST["lock"], [card], None)
                done.set()

        taker = threading.Thread(target=take)
        taker.start()
        waited = not done.wait(timeout=0.5)
        release_host.set()
        taker.join(timeout=30)
        holder.join(timeout=30)
        assert (waited, done.is_set()) == (True, True)

    def test_a_lock_folder_and_a_host_lock_folder_that_do_not_exist_are_made(
        self, tmp_path: Path
    ) -> None:
        host = tmp_path / "a" / "b" / HOST_LOCK_NAME
        card = tmp_path / "c" / "d" / "card-0.lock"
        with ExitStack() as stack:
            take_locks(stack, host, [card], None)
            assert (host.parent.is_dir(), card.parent.is_dir(), _lock_is_held(card)) == (
                True,
                True,
                True,
            )

    def test_a_host_lock_inside_the_sweep_folder_is_not_taken_as_a_card(
        self, tmp_path: Path
    ) -> None:
        host = tmp_path / HOST_LOCK_NAME
        card = tmp_path / "card-3.lock"
        card.write_text("", encoding="utf-8")
        taken: list[bool] = []

        def take() -> None:
            with ExitStack() as stack:
                take_locks(stack, host, [], tmp_path)
                taken.append(_lock_is_held(card))

        taker = threading.Thread(target=take, daemon=True)
        taker.start()
        taker.join(timeout=10)
        assert (taker.is_alive(), taken) == (False, [True])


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
        with reserved_port() as port:
            assert engine_is_healthy(port, "/health") is False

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

    def test_a_request_that_is_never_answered_ends_at_the_request_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(launch_gate, "_REQUEST_TIMEOUT_S", 0.3)
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        answers: list[bool] = []
        asker = threading.Thread(
            target=lambda: answers.append(
                engine_is_healthy(int(listener.getsockname()[1]), "/health")
            ),
            daemon=True,
        )
        asker.start()
        asker.join(timeout=10)
        listener.close()
        assert (asker.is_alive(), answers) == (False, [False])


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

    def test_an_engine_still_loading_at_its_wait_is_polled_again(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        polls: list[str] = []
        answers = iter([False, True])

        def healthy(_port: int, path: str) -> bool:
            polls.append(path)
            return next(answers)

        monkeypatch.setattr(launch_gate, "engine_is_healthy", healthy)
        child = _StillLoading()
        launch_gate._wait_until_loaded(child, 8080, "/health", 600.0)
        assert (polls, child.waits) == (["/health", "/health"], 1)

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

    def test_a_launch_without_a_host_lock_takes_no_lock(
        self, engine: _Engine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            launch_gate, "take_locks", lambda *_args: pytest.fail("a lock was taken")
        )
        code = launch_gate.run(engine.argv("exit3"), port=engine.port, stall_s=600.0)
        assert code == 3

    def test_an_engine_that_makes_no_progress_is_killed_with_its_processes(
        self,
        engine: _Engine,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(launch_gate, "_SAMPLE_S", 0.05)
        code = run(engine.argv("hang-with-child"), port=engine.port, stall_s=2.0)
        assert code != 0
        assert capfd.readouterr().err.splitlines()[-1] == (
            f"{launch_gate.STALL_MARKER}: none for 2 s."
        )
        _wait_for(
            lambda: not _process_runs(engine.pid("worker")), "the process of the engine to end"
        )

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

    def test_a_launch_with_a_named_card_lock_and_the_sweep_holds_both_until_health(
        self, engine: _Engine, tmp_path: Path
    ) -> None:
        lock_dir = tmp_path / "locks"
        lock_dir.mkdir()
        named = lock_dir / CardKey(CUDA_VISIBLE_VAR, "3").lock_name
        swept = lock_dir / CardKey(CUDA_VISIBLE_VAR, "7").lock_name
        swept.write_text("", encoding="utf-8")
        gate = _gate_process(engine, named, "serve", sweep_dir=lock_dir)
        try:
            _wait_for(lambda: engine.marked("started"), "the engine start")
            assert (_lock_is_held(named), _lock_is_held(swept)) == (True, True)
            _wait_for(lambda: engine.marked("ready"), "the engine to answer health")
            _wait_for(
                lambda: not _lock_is_held(named) and not _lock_is_held(swept),
                "both card locks to be freed",
            )
            assert psutil.pid_exists(engine.pid("started"))
            assert gate.wait(timeout=60) == 0
        finally:
            gate.kill()
            gate.wait(timeout=30)
            if engine.marked("started") and psutil.pid_exists(engine.pid("started")):
                psutil.Process(engine.pid("started")).kill()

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
            [
                "--port",
                str(engine.port),
                "--stall-s",
                "600",
                "--any-lock",
                str(_HOST["lock"]),
                "--lock",
                str(lock),
                "--",
                *engine.argv("exit3"),
            ]
        )
        assert (code, lock.parent.is_dir(), _lock_is_held(lock)) == (3, True, False)

    def test_the_sweep_folder_locks_every_card_in_it(self, engine: _Engine, tmp_path: Path) -> None:
        card = tmp_path / "card-9.lock"
        taken = threading.Event()

        def hold_a_while() -> None:
            with FileLock(card):
                taken.set()
                time.sleep(0.8)

        holder = threading.Thread(target=hold_a_while)
        holder.start()
        assert taken.wait(timeout=30)
        started_at = time.monotonic()
        code = main(
            [
                "--port",
                str(engine.port),
                "--stall-s",
                "600",
                "--any-lock",
                str(_HOST["lock"]),
                SWEEP_FLAG,
                str(tmp_path),
                "--",
                *engine.argv("exit3"),
            ]
        )
        holder.join(timeout=30)
        assert code == 3
        assert time.monotonic() - started_at >= 0.5

    @pytest.mark.parametrize(
        ("flags", "mode"), [(["/live"], "serve-live"), ([], "serve")], ids=["named", "default"]
    )
    def test_the_lock_is_freed_when_the_engine_answers_the_health_path_of_the_command_line(
        self, engine: _Engine, tmp_path: Path, flags: list[str], mode: str
    ) -> None:
        lock = tmp_path / "card-0.lock"
        engine_alive_when_freed: list[bool] = []

        def watch() -> None:
            _wait_for(lambda: engine.marked("ready"), "the engine to answer")
            _wait_for(lambda: not _lock_is_held(lock), "the lock to be freed")
            engine_alive_when_freed.append(psutil.pid_exists(engine.pid("ready")))

        watcher = threading.Thread(target=watch)
        watcher.start()
        code = main(
            [
                "--port",
                str(engine.port),
                "--stall-s",
                "600",
                *([HEALTH_PATH_FLAG, flags[0]] if flags else []),
                ANY_LOCK_FLAG,
                str(_HOST["lock"]),
                LOCK_FLAG,
                str(lock),
                "--",
                *engine.argv(mode),
            ]
        )
        watcher.join(timeout=30)
        assert (code, engine_alive_when_freed) == (0, [True])

    def test_a_command_line_without_an_engine_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit) as refused:
            main(["--port", "5000", "--stall-s", "600", "--any-lock", str(_HOST["lock"]), "--"])
        assert refused.value.code == 2

    def test_a_command_line_without_a_separator_is_refused(self) -> None:
        with pytest.raises(SystemExit) as refused:
            main(["--port", "5000", "--stall-s", "600", "--any-lock", str(_HOST["lock"])])
        assert refused.value.code == 2


def _frozen_driver(tmp_path: Path) -> Path:
    """A driver that runs ``lilbee.__main__`` as a frozen build reinvoking the launch gate."""
    driver = tmp_path / "frozen_driver.py"
    driver.write_text(
        "import runpy, sys\n"
        "sys.frozen = True\n"
        "sys.argv = ['lilbee', '-m', 'lilbee.providers.fleet.launch_gate', *sys.argv[1:]]\n"
        "runpy.run_module('lilbee.__main__', run_name='__main__')\n",
        encoding="utf-8",
    )
    return driver


def _run_frozen_gate(tmp_path: Path, engine_payload: str) -> int:
    """The exit code of a frozen process that ran the launch gate over an engine payload."""
    env = dict(os.environ)
    env["PYTHONPATH"] = child_pythonpath(Path(lilbee.__file__).resolve().parent.parent)
    with reserved_port() as port:
        done = subprocess.run(
            [
                sys.executable,
                str(_frozen_driver(tmp_path)),
                "--port",
                str(port),
                "--stall-s",
                "600",
                ANY_LOCK_FLAG,
                str(tmp_path / "host" / HOST_LOCK_NAME),
                "--",
                sys.executable,
                "-c",
                engine_payload,
            ],
            env=env,
            timeout=120,
            check=False,
        )
    return done.returncode


class TestFrozenDispatch:
    def test_the_exit_code_of_the_engine_is_the_exit_code_of_the_frozen_process(
        self, tmp_path: Path
    ) -> None:
        assert _run_frozen_gate(tmp_path, "raise SystemExit(3)") == 3

    def test_a_clean_engine_exit_ends_the_frozen_process_with_code_0(self, tmp_path: Path) -> None:
        assert _run_frozen_gate(tmp_path, "raise SystemExit(0)") == 0


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS counts no reads per process")
def test_the_bytes_that_a_process_reads_are_counted(tmp_path: Path) -> None:
    weights = tmp_path / "weights"
    weights.write_bytes(b"x" * 8_000_000)
    process = psutil.Process()
    before = launch_gate._read_bytes(process)

    weights.read_bytes()

    after = launch_gate._read_bytes(process)
    assert before is not None and after is not None
    assert after - before >= 8_000_000


@pytest.mark.parametrize(("platform", "expected"), [("darwin", None), ("linux", 3), ("win32", 5)])
def test_the_read_count_is_the_one_that_the_system_keeps(
    monkeypatch: pytest.MonkeyPatch, platform: str, expected: int | None
) -> None:
    counters = SimpleNamespace(read_chars=3, read_bytes=5)
    process = SimpleNamespace(io_counters=lambda: counters)
    monkeypatch.setattr(launch_gate.sys, "platform", platform)

    assert launch_gate._read_bytes(process) == expected
