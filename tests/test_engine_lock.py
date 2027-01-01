"""The engine's cross-process lifecycle primitives: dirs, build lock, user locks."""

import errno
import gc
import hashlib
import os
import re
import socket
import subprocess
import sys
import threading
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from filelock import FileLock

from lilbee.core.client_text import client_words
from lilbee.runtime import engine_lock
from lilbee.runtime.engine_lock import (
    build_lock,
    hold_user_lock,
    host_engine_dir,
    live_users_exist,
    machine_engine_dir,
    private_engine_dir,
    reaper_running,
    try_hold_reaper_lock,
)
from lilbee.runtime.shard_process import shard_process
from tests._prior_run import request_keep_warm_in_prior_run


@pytest.fixture(autouse=True)
def _linux_host_name(monkeypatch: pytest.MonkeyPatch):
    """Read the host name from the socket, and read the Mac name afresh in each test."""
    monkeypatch.setattr(engine_lock, "sys", types.SimpleNamespace(platform="linux"))
    engine_lock._mac_host_name.cache_clear()
    yield
    engine_lock._mac_host_name.cache_clear()


class TestMacHostName:
    @pytest.fixture(autouse=True)
    def _on_a_mac(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(engine_lock, "sys", types.SimpleNamespace(platform="darwin"))
        monkeypatch.delenv("LILBEE_ENGINE_DIR", raising=False)
        monkeypatch.setattr(socket, "gethostname", lambda: "net-name.local")

    def test_the_name_the_user_set_is_the_key(self, monkeypatch: pytest.MonkeyPatch):
        asked: list[list[str]] = []

        def run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            asked.append(argv)
            return subprocess.CompletedProcess(argv, 0, stdout="My-Mac\n", stderr="")

        monkeypatch.setattr(engine_lock.subprocess, "run", run)
        assert machine_engine_dir().name.startswith("My-Mac-")
        assert asked[0][1:] == ["--get", "LocalHostName"]

    def test_the_name_is_read_once_per_process(self, monkeypatch: pytest.MonkeyPatch):
        calls: list[int] = []

        def run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            calls.append(1)
            return subprocess.CompletedProcess(argv, 0, stdout="My-Mac\n", stderr="")

        monkeypatch.setattr(engine_lock.subprocess, "run", run)
        assert machine_engine_dir() == machine_engine_dir()
        assert len(calls) == 1

    @pytest.mark.parametrize(
        "failure",
        [
            OSError("no scutil"),
            subprocess.CalledProcessError(1, "scutil"),
            subprocess.TimeoutExpired("scutil", 5),
        ],
    )
    def test_a_failed_read_falls_back_to_the_socket_name(
        self, monkeypatch: pytest.MonkeyPatch, failure: Exception
    ):
        def run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            raise failure

        monkeypatch.setattr(engine_lock.subprocess, "run", run)
        assert machine_engine_dir().name.startswith("net-name.local-")

    def test_a_nonzero_exit_with_a_name_falls_back_to_the_socket_name(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            done = subprocess.CompletedProcess(argv, 1, stdout="Bogus\n", stderr="")
            if kwargs.get("check"):
                done.check_returncode()
            return done

        monkeypatch.setattr(engine_lock.subprocess, "run", run)
        assert machine_engine_dir().name.startswith("net-name.local-")

    def test_the_tool_is_the_system_one_and_the_read_has_a_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        seen: list[tuple[list[str], dict[str, object]]] = []

        def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            seen.append((argv, kwargs))
            return subprocess.CompletedProcess(argv, 0, stdout="My-Mac\n", stderr="")

        monkeypatch.setattr(engine_lock.subprocess, "run", run)
        machine_engine_dir()
        argv, kwargs = seen[0]
        assert argv[0] == "/usr/sbin/scutil"
        assert kwargs["timeout"] == engine_lock._MAC_NAME_TIMEOUT_S
        assert engine_lock._MAC_NAME_TIMEOUT_S > 0

    def test_an_empty_answer_falls_back_to_the_socket_name(self, monkeypatch: pytest.MonkeyPatch):
        def run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(argv, 0, stdout="\n", stderr="")

        monkeypatch.setattr(engine_lock.subprocess, "run", run)
        assert machine_engine_dir().name.startswith("net-name.local-")


class TestEngineDirs:
    def test_env_override_wins(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("LILBEE_ENGINE_DIR", str(tmp_path / "slot"))
        assert machine_engine_dir() == tmp_path / "slot"

    def test_default_is_the_per_host_folder_of_the_per_user_slot(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.delenv("LILBEE_ENGINE_DIR", raising=False)
        monkeypatch.setattr(socket, "gethostname", lambda: "node-a")
        path = machine_engine_dir()
        assert re.fullmatch(r"node-a-[0-9a-f]{8}", path.name)
        assert path.parent.name == "engine"
        assert path.parent.parent.name == "lilbee"

    def test_two_hosts_get_two_folders_under_one_home(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("LILBEE_ENGINE_DIR", raising=False)
        monkeypatch.setattr(socket, "gethostname", lambda: "node-a")
        first = machine_engine_dir()
        monkeypatch.setattr(socket, "gethostname", lambda: "node-b")
        second = machine_engine_dir()
        assert first != second
        assert first.parent == second.parent

    @pytest.mark.parametrize(
        ("host", "readable"),
        [
            ("Node_1.lan-x", "Node_1.lan-x"),
            ("a/b c", "a_b_c"),
            ("..", "unknown-host"),
            ("", "unknown-host"),
            (".hidden", "hidden"),
            ("x" * 255, "x" * 100),
            ("Xnode", "Xnode"),
            ("nodeX", "nodeX"),
            ("X.node.X", "X.node.X"),
        ],
    )
    def test_host_name_becomes_one_safe_folder(
        self, monkeypatch: pytest.MonkeyPatch, host: str, readable: str
    ):
        monkeypatch.delenv("LILBEE_ENGINE_DIR", raising=False)
        monkeypatch.setattr(socket, "gethostname", lambda: host)
        path = machine_engine_dir()
        assert re.fullmatch(re.escape(readable) + r"-[0-9a-f]{8}", path.name)
        assert path.parent.name == "engine"

    @pytest.mark.parametrize(
        ("host", "raw_bytes"),
        [("node\udcff", b"node\xff"), ("\udce9-lab", b"\xe9-lab")],
    )
    def test_a_name_with_a_non_utf8_byte_gets_a_folder(
        self, monkeypatch: pytest.MonkeyPatch, host: str, raw_bytes: bytes
    ):
        monkeypatch.delenv("LILBEE_ENGINE_DIR", raising=False)
        monkeypatch.setattr(socket, "gethostname", lambda: host)
        digest = hashlib.sha256(raw_bytes).hexdigest()[:8]
        assert machine_engine_dir().name.endswith(f"-{digest}")

    @pytest.mark.parametrize(
        "names",
        [
            ["a/b", "a b", "a:b", "a\nb", "a_b"],
            [".", "..", "", "..."],
            ["host.", "host", ".host"],
        ],
    )
    def test_names_that_clean_alike_keep_their_own_folders(
        self, monkeypatch: pytest.MonkeyPatch, names: list[str]
    ):
        monkeypatch.delenv("LILBEE_ENGINE_DIR", raising=False)
        folders = []
        for name in names:
            monkeypatch.setattr(socket, "gethostname", lambda name=name: name)
            folders.append(machine_engine_dir())
        assert len(set(folders)) == len(names)
        assert {folder.parent.name for folder in folders} == {"engine"}

    def test_env_override_ignores_the_host(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("LILBEE_ENGINE_DIR", str(tmp_path / "slot"))
        monkeypatch.setattr(socket, "gethostname", lambda: "node-a")
        assert machine_engine_dir() == tmp_path / "slot"

    def test_shard_override_ignores_the_host(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(shard_process, "engine_dir", tmp_path / "shard")
        monkeypatch.setattr(socket, "gethostname", lambda: "node-a")
        assert machine_engine_dir() == tmp_path / "shard"

    def test_the_host_folder_is_the_same_inside_a_fan_out_worker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("LILBEE_ENGINE_DIR", str(tmp_path / "slot"))
        monkeypatch.setattr(shard_process, "engine_dir", tmp_path / "shard")
        assert host_engine_dir() == tmp_path / "slot"

    def test_private_dir_lives_under_the_config_root(self, tmp_path: Path):
        assert private_engine_dir(tmp_path) == tmp_path / "data" / "engine"


class TestBuildLock:
    def test_serializes_two_builders(self, tmp_path: Path):
        order: list[str] = []
        first_in = threading.Event()
        release_first = threading.Event()

        def builder(name: str, gate: threading.Event | None) -> None:
            with build_lock(tmp_path):
                order.append(f"{name}-in")
                if gate is not None:
                    first_in.set()
                    gate.wait(timeout=5)
                order.append(f"{name}-out")

        t1 = threading.Thread(target=builder, args=("a", release_first))
        t2 = threading.Thread(target=builder, args=("b", None))
        t1.start()
        first_in.wait(timeout=5)
        t2.start()
        release_first.set()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert order == ["a-in", "a-out", "b-in", "b-out"]

    def test_creates_the_engine_dir(self, tmp_path: Path):
        missing = tmp_path / "not" / "yet"
        with build_lock(missing):
            assert missing.is_dir()


def _refuse_unlink(monkeypatch: pytest.MonkeyPatch, target: Path) -> None:
    """Make deleting *target* fail the way Windows does while another handle is open."""
    real_unlink = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self == target:
            raise PermissionError(32, "The process cannot access the file", str(self))
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)


class _WatchedGuard(engine_lock.DeferringLock):
    """The lock around the steps on user files; it notes whether *watched* finds it taken."""

    def __init__(self, watched: threading.Thread) -> None:
        super().__init__(10)
        self._watched = watched
        self.asked = threading.Event()
        self.found_taken: list[bool] = []

    def __enter__(self) -> None:
        if threading.current_thread() is self._watched:
            self.found_taken.append(self._lock.locked())
            self.asked.set()
        super().__enter__()


class TestUserLocks:
    def test_sole_holder_is_last_out(self, tmp_path: Path):
        hold = hold_user_lock(tmp_path)
        assert hold.release_and_check_last() is True

    def test_live_peer_means_not_last(self, tmp_path: Path):
        peer = hold_user_lock(tmp_path, pid=111_111)
        me = hold_user_lock(tmp_path, pid=222_222)
        assert me.release_and_check_last() is False
        assert peer.release_and_check_last() is True

    def test_dead_peer_lock_file_is_cleaned_during_the_check(self, tmp_path: Path):
        dead = tmp_path / "engine-users" / "999999.lock"
        dead.parent.mkdir(parents=True, exist_ok=True)
        dead.touch()  # a lock file whose holder never releases: a dead process
        me = hold_user_lock(tmp_path)
        assert me.release_and_check_last() is True
        assert not dead.exists()

    def test_release_is_idempotent(self, tmp_path: Path):
        hold = hold_user_lock(tmp_path)
        assert hold.release_and_check_last() is True
        assert hold.release_and_check_last() is True

    @pytest.mark.parametrize("peer_pid", [None, 666_666], ids=["same_process", "other"])
    def test_own_hold_is_the_only_one_that_does_not_count(
        self, tmp_path: Path, peer_pid: int | None
    ):
        own = hold_user_lock(tmp_path)
        assert live_users_exist(tmp_path) is True
        assert live_users_exist(tmp_path, own=own) is False
        peer = hold_user_lock(tmp_path, pid=peer_pid)
        assert live_users_exist(tmp_path, own=own) is True
        assert own.path.exists() and peer.path.exists()
        assert peer.release_and_check_last() is False
        assert own.release_and_check_last() is True

    def test_a_reused_pid_removes_the_dead_files_and_keeps_the_live_one(self, tmp_path: Path):
        users = tmp_path / "engine-users"
        users.mkdir()
        dead = [users / f"{os.getpid()}.lock", users / f"{os.getpid()}-00000000.lock"]
        for path in dead:
            path.touch()
        own = hold_user_lock(tmp_path)
        assert live_users_exist(tmp_path, own=own) is False
        assert not any(path.exists() for path in dead)
        assert own.path.exists()
        assert own.release_and_check_last() is True

    def test_a_lock_file_named_by_the_pid_alone_is_a_live_user(self, tmp_path: Path):
        """An older lilbee process names its lock file by its pid only."""
        path = tmp_path / "engine-users" / "777777.lock"
        path.parent.mkdir()
        older = FileLock(path, thread_local=False, is_singleton=True)
        older.acquire()
        own = hold_user_lock(tmp_path)
        assert live_users_exist(tmp_path, own=own) is True
        assert path.exists()
        older.release()
        assert own.release_and_check_last() is True

    def test_a_probe_does_not_delete_the_file_of_a_hold_taken_at_that_moment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(engine_lock.secrets, "token_hex", lambda _n: "aa")
        path = tmp_path / "engine-users" / f"{os.getpid()}-aa.lock"
        path.parent.mkdir()
        path.touch()
        real = engine_lock._user_file_lock
        holds: list = []
        holder = threading.Thread(target=lambda: holds.append(hold_user_lock(tmp_path)))
        guard = _WatchedGuard(holder)
        monkeypatch.setattr(engine_lock._HOLDS, "guard", guard)

        class _Probe:
            """The probe's lock; the hold is taken between its check and its acquire."""

            def __init__(self, lock: FileLock) -> None:
                self._lock = lock

            @property
            def is_locked(self) -> bool:
                held = self._lock.is_locked
                holder.start()
                guard.asked.wait(10)
                return held

            def acquire(self, timeout: float) -> None:
                self._lock.acquire(timeout=timeout)

            def release(self) -> None:
                self._lock.release()

        def lock_for(lock_path: Path):
            on_holder = threading.current_thread() is holder
            return real(lock_path) if on_holder else _Probe(real(lock_path))

        monkeypatch.setattr(engine_lock, "_user_file_lock", lock_for)
        live_users_exist(tmp_path)
        holder.join(10)
        monkeypatch.setattr(engine_lock, "_user_file_lock", real)
        assert guard.found_taken == [True]
        assert path.exists()
        assert live_users_exist(tmp_path) is True
        assert holds.pop().release_and_check_last() is True

    def test_a_probe_waits_until_a_release_deleted_its_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        hold = hold_user_lock(tmp_path)
        lock = hold._lock
        answers: list[bool] = []
        prober = threading.Thread(target=lambda: answers.append(live_users_exist(tmp_path)))
        guard = _WatchedGuard(prober)
        monkeypatch.setattr(engine_lock._HOLDS, "guard", guard)

        def release_then_probe() -> None:
            lock.release()
            # On Windows filelock deletes the file here, unless another handle has it open.
            hold.path.touch()
            prober.start()
            guard.asked.wait(10)

        slow = types.SimpleNamespace(is_locked=True, release=release_then_probe)
        monkeypatch.setattr(hold, "_lock", slow)
        assert hold.release_and_check_last() is True
        prober.join(10)
        assert guard.found_taken == [True]
        assert answers == [False]
        assert not hold.path.exists()

    def test_release_survives_a_lock_file_that_cannot_be_deleted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        hold = hold_user_lock(tmp_path, pid=444_444)
        _refuse_unlink(monkeypatch, hold.path)
        assert hold.release_and_check_last() is True
        monkeypatch.undo()
        assert live_users_exist(tmp_path) is False
        assert not hold.path.exists()

    def test_probe_survives_a_dead_lock_file_that_cannot_be_deleted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        dead = tmp_path / "engine-users" / "555555.lock"
        dead.parent.mkdir(parents=True, exist_ok=True)
        dead.touch()
        _refuse_unlink(monkeypatch, dead)
        assert live_users_exist(tmp_path) is False
        # On Windows filelock deletes the lock file itself as the probe releases it, so only
        # the refused delete of lilbee keeps it elsewhere.
        assert dead.exists() == (sys.platform != "win32")
        monkeypatch.undo()
        assert live_users_exist(tmp_path) is False
        assert not dead.exists()

    def test_own_lock_file_is_removed_on_release(self, tmp_path: Path):
        hold = hold_user_lock(tmp_path, pid=333_333)
        assert list((tmp_path / "engine-users").glob("333333-*.lock")) == [hold.path]
        hold.release_and_check_last()
        assert not hold.path.exists()

    def test_peer_in_another_process_refuses_the_probe(self, tmp_path: Path):
        """A lock held by a different process reads as a live peer.

        In-process holders short-circuit on the shared singleton instance, so
        the probe's timeout path is exercised only across a real process
        boundary, where the kernel refuses the acquire.
        """
        path = tmp_path / "engine-users" / "424242.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        script = (
            "import sys, time\n"
            "from filelock import FileLock\n"
            "lock = FileLock(sys.argv[1], thread_local=False)\n"  # keep a ref: GC releases
            "lock.acquire()\n"
            "print('held', flush=True)\n"
            "time.sleep(30)\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", script, str(path)], stdout=subprocess.PIPE, text=True
        )
        try:
            assert proc.stdout is not None and proc.stdout.readline().strip() == "held"
            assert live_users_exist(tmp_path) is True
            assert path.exists()
        finally:
            proc.kill()
            proc.wait()

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="fork is POSIX-only")
    def test_a_forked_child_does_not_reap_its_parents_membership(self, tmp_path: Path):
        """A child inheriting a hold must not release or unlink the parent's lock.

        Before filelock 3.30 the inherited instance released the parent's flock
        through the shared file description and deleted the file, so the child
        read as last out and would stop an engine its parent was still serving.
        """
        hold = hold_user_lock(tmp_path)
        read_fd, write_fd = os.pipe()
        if (pid := os.fork()) == 0:
            os.close(read_fd)
            verdict = b"E"
            try:
                verdict = b"1" if hold.release_and_check_last() else b"0"
            finally:
                os.write(write_fd, verdict)
                os._exit(0)
        os.close(write_fd)
        try:
            assert os.read(read_fd, 1) == b"0"  # the parent is still a live user
        finally:
            os.close(read_fd)
            os.waitpid(pid, 0)
        assert hold.path.exists()
        assert hold.release_and_check_last() is True

    def test_two_holds_in_one_process_are_two_users(self, tmp_path: Path):
        """Each hold has its own file, and only the last release is 'last out'."""
        first = hold_user_lock(tmp_path)
        second = hold_user_lock(tmp_path)
        assert first.path != second.path
        assert first.release_and_check_last() is False  # second still holds
        assert not first.path.exists()
        assert second.path.exists()
        assert second.release_and_check_last() is True
        assert not second.path.exists()

    def test_own_hold_counts_as_a_live_user(self, tmp_path: Path):
        """A process probing a dir where it holds membership must see itself.

        The config-change restart path runs the ladder while this process's
        hold is still in place. This pins that the probe still refuses (and
        never deletes) the live lock file if a filelock upgrade changes its
        per-path singleton semantics.
        """
        hold = hold_user_lock(tmp_path)
        assert live_users_exist(tmp_path) is True
        assert hold.path.exists()
        hold.release_and_check_last()

    def test_reacquire_on_the_original_thread_after_cross_thread_release(self, tmp_path: Path):
        """A worker thread can hold again after a cross-thread release.

        filelock's deadlock-detection registry is thread-local: acquiring on a
        worker thread and releasing on the teardown thread orphans the worker
        thread's registry entry. When a thread pool reuses that worker for the
        next hold (the integration suite's ingest flow), a fresh instance's
        infinite blocking acquire would false-positive as a deadlock; the
        finite acquire timeout keeps the detection out of the picture.
        """
        import gc
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1) as pool:
            hold = pool.submit(hold_user_lock, tmp_path).result()
            assert hold.release_and_check_last() is True  # released on THIS thread
            # The released hold is dropped and collected, as between two tests
            # in a long-lived process; the singleton weak registry forgets the
            # instance, so the next hold constructs a fresh one.
            del hold
            gc.collect()
            second = pool.submit(hold_user_lock, tmp_path).result()  # same worker
            assert second.release_and_check_last() is True

    def test_release_on_another_thread_still_counts_as_last(self, tmp_path: Path):
        """Acquire and release run on different threads in real fronts.

        The fleet builds (and takes membership) on a warm-up thread while
        teardown runs on the signal/exit path. The hold must not mistake its
        own still-held lock for a live peer when the releasing thread differs
        from the acquiring one.
        """
        acquired: list = []

        def acquire() -> None:
            acquired.append(hold_user_lock(tmp_path))

        thread = threading.Thread(target=acquire)
        thread.start()
        thread.join(timeout=5)
        hold = acquired[0]
        assert hold.release_and_check_last() is True
        assert not hold.path.exists()


def test_build_lock_raises_on_timeout_for_a_build_caller(tmp_path, monkeypatch) -> None:
    # A wedged holder must not deadlock a startup: a bounded acquire raises.
    from filelock import Timeout as FileLockTimeout

    import lilbee.runtime.engine_lock as el

    monkeypatch.setattr(el, "_BUILD_LOCK_TIMEOUT_S", 0.1)
    holder = el.FileLock(tmp_path / "engine.lock")
    holder.acquire()
    try:
        with pytest.raises(FileLockTimeout), build_lock(tmp_path):
            pass
    finally:
        holder.release()


def test_build_lock_best_effort_proceeds_when_held(tmp_path, monkeypatch, caplog) -> None:
    # Shutdown/config-change must not hang behind a wedged holder: proceed + warn.
    import lilbee.runtime.engine_lock as el

    monkeypatch.setattr(el, "_BUILD_LOCK_TIMEOUT_S", 0.1)
    holder = el.FileLock(tmp_path / "engine.lock")
    holder.acquire()
    try:
        ran = False
        with (
            caplog.at_level("WARNING", logger="lilbee.runtime.engine_lock"),
            build_lock(tmp_path, best_effort=True),
        ):
            ran = True
        assert ran is True
        assert "proceeding without it" in caplog.text
    finally:
        holder.release()


def test_build_lock_releases_after_use(tmp_path) -> None:
    # A normal acquire/release leaves the lock free for the next caller.
    with build_lock(tmp_path):
        pass
    with build_lock(tmp_path):  # would block/raise if the first never released
        pass


def test_kernel_arbitrates_locks_is_true_on_a_normal_filesystem(tmp_path: Path) -> None:
    from lilbee.runtime.engine_lock import kernel_arbitrates_locks

    kernel_arbitrates_locks.cache_clear()
    assert kernel_arbitrates_locks(tmp_path / "engine") is True


def _flock_failing_with(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    import fcntl

    def _flock(_fd: int, _op: int) -> None:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(fcntl, "flock", _flock)


@pytest.mark.skipif(sys.platform == "win32", reason="flock is POSIX-only")
def test_kernel_arbitrates_locks_is_false_when_the_filesystem_has_no_flock(
    monkeypatch, tmp_path
) -> None:
    """flock answering ENOSYS means filelock's soft fallback would run on the probe.

    That fallback's acquire path truncates and unlinks the lock file, so a
    process probing a live member's lock would destroy it and the slot would
    look free while another setup is serving from it.
    """
    import errno

    from lilbee.runtime import engine_lock as el

    _flock_failing_with(monkeypatch, errno.ENOSYS)
    el.kernel_arbitrates_locks.cache_clear()
    try:
        assert el.kernel_arbitrates_locks(tmp_path / "engine") is False
        assert not list((tmp_path / "engine").glob(".flock-probe*"))
    finally:
        el.kernel_arbitrates_locks.cache_clear()


@pytest.mark.skipif(sys.platform == "win32", reason="flock is POSIX-only")
def test_kernel_arbitrates_locks_stays_true_for_a_flock_error_other_than_enosys(
    monkeypatch, tmp_path
) -> None:
    """Only ENOSYS says flock is missing; an I/O error on the probe says nothing."""
    import errno

    from lilbee.runtime import engine_lock as el

    _flock_failing_with(monkeypatch, errno.EIO)
    el.kernel_arbitrates_locks.cache_clear()
    try:
        assert el.kernel_arbitrates_locks(tmp_path / "engine") is True
        assert not list((tmp_path / "engine").glob(".flock-probe*"))
    finally:
        el.kernel_arbitrates_locks.cache_clear()


def test_kernel_arbitrates_locks_releases_the_probe_lock(monkeypatch, tmp_path) -> None:
    """The probe lock is free once the probe returns; the unlinked file hides a leak."""
    from lilbee.runtime import engine_lock as el

    probes = []

    class _Spy(el.FileLock):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            probes.append(self)

    monkeypatch.setattr(el, "FileLock", _Spy)
    el.kernel_arbitrates_locks.cache_clear()
    try:
        assert el.kernel_arbitrates_locks(tmp_path / "engine") is True
    finally:
        el.kernel_arbitrates_locks.cache_clear()
    assert len(probes) == 1
    assert probes[0].is_locked is False


def test_kernel_arbitrates_locks_leaves_no_probe_file(tmp_path: Path) -> None:
    from lilbee.runtime.engine_lock import kernel_arbitrates_locks

    engine_dir = tmp_path / "engine"
    kernel_arbitrates_locks.cache_clear()
    kernel_arbitrates_locks(engine_dir)
    assert not list(engine_dir.glob(".flock-probe*"))


def test_kernel_arbitrates_locks_assumes_support_when_the_probe_is_unusable(
    monkeypatch, tmp_path
) -> None:
    """An unusable probe says nothing about flock; do not refuse the slot over it."""
    from filelock import Timeout as FileLockTimeout

    from lilbee.runtime import engine_lock as el

    class _Unusable(el.FileLock):
        def acquire(self, *a, **k):
            raise FileLockTimeout(str(self.lock_file))

    monkeypatch.setattr(el, "FileLock", _Unusable)
    el.kernel_arbitrates_locks.cache_clear()
    try:
        assert el.kernel_arbitrates_locks(tmp_path / "engine") is True
        assert not list((tmp_path / "engine").glob(".flock-probe*"))
    finally:
        el.kernel_arbitrates_locks.cache_clear()


@pytest.mark.parametrize(("code", "arbitrates"), [(errno.ENOSYS, False), (errno.EIO, True)])
def test_kernel_arbitrates_locks_reads_only_enosys_from_the_probe_as_no_locks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, code: int, arbitrates: bool
) -> None:
    class _Failing(engine_lock.FileLock):
        def acquire(self, *_args: object, **_kwargs: object) -> None:
            raise OSError(code, os.strerror(code))

    monkeypatch.setattr(engine_lock, "FileLock", _Failing)
    engine_lock.kernel_arbitrates_locks.cache_clear()
    try:
        assert engine_lock.kernel_arbitrates_locks(tmp_path / "engine") is arbitrates
        assert not list((tmp_path / "engine").glob(".flock-probe*"))
    finally:
        engine_lock.kernel_arbitrates_locks.cache_clear()


def test_a_restart_reclaims_its_own_prior_keep_warm(tmp_path: Path) -> None:
    """Keyed by config root, not pid: a later run (new pid) of the same install

    reclaims the mark an earlier run left, which a pid key could not.
    """
    from lilbee.runtime.engine_lock import keep_warm_requested, withdraw_keep_warm

    engine, root = tmp_path / "engine", tmp_path / "cfgroot"
    request_keep_warm_in_prior_run(engine, root, 5)  # run 1, a real process: warm on
    assert keep_warm_requested(engine) is True
    withdraw_keep_warm(engine, root)  # run 2, this process: same install, warm now off
    assert keep_warm_requested(engine) is False


def test_withdrawing_leaves_another_installs_optin_intact(tmp_path: Path) -> None:
    """Each opt-in is one installation's, so withdrawing ours must not revoke a peer's."""
    from lilbee.runtime.engine_lock import (
        keep_warm_requested,
        request_keep_warm,
        withdraw_keep_warm,
    )

    engine = tmp_path / "engine"
    request_keep_warm(engine, tmp_path / "mine", 5)
    request_keep_warm(engine, tmp_path / "peer", 5)
    withdraw_keep_warm(engine, tmp_path / "mine")
    assert keep_warm_requested(engine) is True
    withdraw_keep_warm(engine, tmp_path / "peer")
    assert keep_warm_requested(engine) is False


def test_withdrawing_an_absent_keep_warm_is_a_noop(tmp_path: Path) -> None:
    """Teardown withdraws unconditionally, so an install that never opted in must not raise."""
    from lilbee.runtime.engine_lock import keep_warm_requested, withdraw_keep_warm

    engine = tmp_path / "engine"
    withdraw_keep_warm(engine, tmp_path / "cfgroot")
    assert keep_warm_requested(engine) is False


class TestReaperLock:
    def test_the_first_reaper_holds_and_a_second_is_refused(self, tmp_path: Path):
        first = try_hold_reaper_lock(tmp_path / "engine")
        try:
            assert first is not None
            assert try_hold_reaper_lock(tmp_path / "engine") is None
        finally:
            assert first is not None
            first.release()

    def test_a_released_lock_reads_as_no_reaper(self, tmp_path: Path):
        assert reaper_running(tmp_path) is False
        held = try_hold_reaper_lock(tmp_path)
        assert held is not None
        try:
            assert reaper_running(tmp_path) is True
        finally:
            held.release()
        assert reaper_running(tmp_path) is False


class TestDeferringLock:
    def test_a_busy_lock_ends_the_wait_with_an_error(self):
        lock = engine_lock.DeferringLock(0.01)
        with lock, pytest.raises(TimeoutError, match="stayed busy for 0 s") as raised, lock:
            pytest.fail("the lock was taken twice")
        assert client_words(raised.value) == str(raised.value)
        with lock:
            pass

    def test_the_wait_ends_at_the_limit_of_the_lock(self):
        lock = engine_lock.DeferringLock(0.25)
        lock._lock = MagicMock()
        lock._lock.acquire.return_value = False
        with pytest.raises(TimeoutError), lock:
            pytest.fail("a busy lock was taken")
        lock._lock.acquire.assert_called_once_with(timeout=0.25)

    def test_deferred_work_runs_at_once_on_a_free_lock(self):
        ran: list[int] = []
        engine_lock.DeferringLock(1).defer(lambda: ran.append(1))
        assert ran == [1]

    def test_the_thread_that_has_the_lock_runs_the_work_at_its_release(self):
        lock = engine_lock.DeferringLock(1)
        ran: list[str] = []

        def work() -> None:
            ran.append(threading.current_thread().name)

        with lock:
            other = threading.Thread(target=lambda: lock.defer(work), name="finalizer")
            other.start()
            other.join(5)
            assert not other.is_alive()
            assert ran == []
        assert ran == [threading.current_thread().name]

    def test_work_deferred_by_deferred_work_runs_too(self):
        lock = engine_lock.DeferringLock(1)
        ran: list[int] = []
        lock.defer(lambda: (ran.append(1), lock.defer(lambda: ran.append(2))))
        assert ran == [1, 2]


class TestHoldKinds:
    def test_a_release_deletes_its_own_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(engine_lock, "live_users", lambda *_a, **_kw: frozenset())
        for release in (lambda h: h.release(), lambda h: h.release_and_check_last()):
            hold = hold_user_lock(tmp_path)
            assert hold.path.exists()
            release(hold)
            assert not hold.path.exists()
            assert not hold._lock.is_locked

    def test_a_hold_that_is_collected_without_a_release_gives_its_lock_back(self, tmp_path: Path):
        hold = hold_user_lock(tmp_path)
        assert live_users_exist(tmp_path) is True
        del hold
        gc.collect()
        assert engine_lock.dirs_of_other_instances([]) == []
        assert live_users_exist(tmp_path) is False

    def test_a_release_inside_a_probe_waits_for_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """A finalizer that ends a hold on the thread of a probe, or on another one."""
        own, other = hold_user_lock(tmp_path / "own"), hold_user_lock(tmp_path / "other")
        (tmp_path / "probed" / "engine-users").mkdir(parents=True)
        (tmp_path / "probed" / "engine-users" / "555555.lock").touch()
        real = engine_lock._user_file_lock
        ended: list[bool] = []

        def lock_and_finalize(path: Path) -> FileLock:
            own.release()
            thread = threading.Thread(target=other.release, daemon=True)
            thread.start()
            thread.join(5)
            ended.append(not thread.is_alive())
            assert own.path.exists()
            return real(path)

        monkeypatch.setattr(engine_lock, "_user_file_lock", lock_and_finalize)
        assert live_users_exist(tmp_path / "probed") is False
        assert ended == [True]
        assert not own.path.exists()
        assert not other.path.exists()

    def test_a_leaving_instance_keeps_no_engine_but_counts_for_the_last_user(self, tmp_path: Path):
        leaving, own = hold_user_lock(tmp_path), hold_user_lock(tmp_path)
        users = engine_lock.EngineUser
        assert engine_lock.live_users(tmp_path, own=own) == {users.INSTANCE}
        leaving.leaving = True
        assert engine_lock.live_users(tmp_path, own=own) == {users.LEAVING_INSTANCE}
        assert live_users_exist(tmp_path, own=own) is False
        assert own.release_and_check_last() is False
        assert leaving.release_and_check_last() is True

    def test_a_released_hold_names_no_dir_of_another_instance(self, tmp_path: Path):
        released = [hold_user_lock(tmp_path / name) for name in ("released", "checked")]
        released[0].release()
        released[1].release_and_check_last()
        # The holds are still referenced here, so only the release can take them off the map.
        assert engine_lock.dirs_of_other_instances([]) == []

    def test_the_dirs_of_other_instances(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        names = ("own", "shared", "leaving", "foreign")
        holds = {name: hold_user_lock(tmp_path / name) for name in names}
        mine = hold_user_lock(tmp_path / "shared")
        holds["leaving"].leaving = True
        foreign = tmp_path / "foreign"
        real = engine_lock.live_users
        monkeypatch.setattr(
            engine_lock,
            "live_users",
            lambda path: frozenset(engine_lock.EngineUser) if path == foreign else real(path),
        )
        found = engine_lock.dirs_of_other_instances([holds["own"], mine])
        assert [path for path in found if path.parent == tmp_path] == [tmp_path / "shared"]
        for hold in (*holds.values(), mine):
            hold.release()
