"""The plumbing that binds a spawned llama-swap to this process.

A POSIX host binds through a death pipe and a ``sh`` watcher. Windows binds through
a job object, which only CI on Windows verifies. Verified here: platform dispatch,
the watcher against real processes, that no spawn runs Python in a fork, and that a
binding failure never fails a spawn.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from unittest import mock

import psutil
import pytest

from lilbee.providers.fleet import child_guard


def _stub_popen(monkeypatch, result=None):
    popen = mock.MagicMock(return_value=result or mock.MagicMock(pid=4321))
    monkeypatch.setattr(child_guard.subprocess, "Popen", popen)
    return popen


class TestPlatformDispatch:
    @pytest.mark.parametrize("platform", ["linux", "darwin"])
    def test_a_posix_host_binds_through_a_death_pipe(self, monkeypatch, platform):
        monkeypatch.setattr(child_guard.sys, "platform", platform)
        proc = mock.MagicMock(pid=4321)
        watched: list[int] = []
        monkeypatch.setattr(child_guard, "_watch_via_death_pipe", watched.append)
        popen = _stub_popen(monkeypatch, proc)

        result = child_guard.spawn_bound_child(["/x/llama-swap"], stdout=7)

        assert result is proc
        assert watched == [4321]
        assert popen.call_args.kwargs == {"stdout": 7}

    @pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
    def test_an_unbound_spawn_gets_no_binding(self, monkeypatch, platform):
        monkeypatch.setattr(child_guard.sys, "platform", platform)
        watched: list[int] = []
        assigned: list[int] = []
        monkeypatch.setattr(child_guard, "_watch_via_death_pipe", watched.append)
        monkeypatch.setattr(child_guard, "_assign_to_kill_on_close_job", assigned.append)
        _stub_popen(monkeypatch)

        child_guard.spawn_bound_child(["/x/llama-swap"], bind_lifetime=False)

        assert watched == []
        assert assigned == []

    def test_windows_assigns_the_child_to_a_kill_on_close_job(self, monkeypatch):
        monkeypatch.setattr(child_guard.sys, "platform", "win32")
        proc = mock.MagicMock(pid=4321)
        assigned: list[int] = []
        monkeypatch.setattr(child_guard, "_assign_to_kill_on_close_job", assigned.append)
        _stub_popen(monkeypatch, proc)

        result = child_guard.spawn_bound_child(["/x/llama-swap"])

        assert result is proc
        assert assigned == [4321]


# Prints from the parent-side at-fork hook, which runs for a fork that runs Python
# in the child and for no spawn that execs at once.
_SPAWNS_UNDER_A_FORK_HOOK = """
import os, sys
from lilbee.providers.fleet import child_guard, proc

os.register_at_fork(before=lambda: print("at-fork hooks ran", flush=True))
argv = [sys.executable, "-c", "pass"]
child = child_guard.spawn_bound_child(argv)
print("spawn", child.wait())
print("keep-warm", child_guard.spawn_bound_child(argv, bind_lifetime=False).wait())
print("probe", proc.run_bounded(argv, timeout_s=30, kill_wait_s=5, bind_lifetime=True)[1])
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_no_spawn_runs_the_at_fork_hooks_of_the_loaded_libraries():
    """A hook that runs means Python ran in a fork of a process with a live library."""
    out = _run_in_fresh_interpreter(_SPAWNS_UNDER_A_FORK_HOOK)

    assert out.splitlines() == ["spawn 0", "keep-warm 0", "probe 0"]


class TestFailureNeverFailsASpawn:
    def test_a_windows_job_failure_still_returns_the_child(self, monkeypatch):
        monkeypatch.setattr(child_guard.sys, "platform", "win32")
        proc = mock.MagicMock(pid=1)

        def _boom(_pid):
            raise OSError("no job object here")

        monkeypatch.setattr(child_guard, "_assign_to_kill_on_close_job", _boom)
        _stub_popen(monkeypatch, proc)

        assert child_guard.spawn_bound_child(["/x/llama-swap"]) is proc


def _run_in_fresh_interpreter(code: str, timeout: int = 60) -> str:
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
        check=True,
    )
    return out.stdout


_POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="spawns a real /bin/sh watcher")

# Guards a sleeper through the death pipe, forks a child that outlives the parent,
# records both pids, then dies by SIGKILL so no cleanup runs.
_GUARDS_THEN_FORKS = (
    "import os, signal, subprocess, sys, time\n"
    "from lilbee.providers.fleet import child_guard\n"
    "victim = child_guard.spawn_bound_child(\n"
    "    [sys.executable, '-c', 'import time; time.sleep(600)'],\n"
    "    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
    ")\n"
    "lingerer = os.fork()\n"
    "if lingerer == 0:\n"
    "    time.sleep(600)\n"
    "    os._exit(0)\n"
    "open(sys.argv[1], 'w').write(f'{victim.pid} {lingerer}')\n"
    "os.kill(os.getpid(), signal.SIGKILL)\n"
)


class TestTheDeathPipe:
    """The mock-based cases run on every platform (the death-pipe code is POSIX but
    exercised through a mocked spawn); only the real-``sh`` cases are POSIX-gated."""

    @_POSIX_ONLY
    def test_the_watcher_signals_the_child_when_the_write_end_closes(self, monkeypatch):
        """Closing the write end (what the kernel does at our death) reaps the child."""
        held: dict[int, int] = {}
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", held)
        victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            child_guard._watch_via_death_pipe(victim.pid)
            assert held == {victim.pid: mock.ANY}, "write end not retained under its pid"
            assert victim.poll() is None, "victim died before the pipe closed"

            os.close(held[victim.pid])

            victim.wait(timeout=15)
        finally:
            if victim.poll() is None:
                victim.kill()
                victim.wait(timeout=10)

    def test_the_fork_hook_closes_and_forgets_every_write_end(self, monkeypatch):
        """Closing the only write end gives the reader EOF; an already-closed fd is skipped."""
        read_fd, write_fd = os.pipe()
        held = {1: write_fd, 2: 10**6}
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", held)
        try:
            child_guard._close_death_pipes_in_forked_child()

            assert held == {}
            assert os.read(read_fd, 1) == b""
        finally:
            os.close(read_fd)

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
    def test_a_forked_child_holds_no_death_pipe_write_end(self, monkeypatch):
        """A real fork drops every inherited write end; the parent keeps its own."""
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", {})
        victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            child_guard._watch_via_death_pipe(victim.pid)
            write_fd = child_guard._death_pipe_write_fds[victim.pid]
            pipe = os.fstat(write_fd)
            pid = os.fork()
            if pid == 0:  # pragma: no cover - runs in the forked child
                # Match the pipe by device and inode: another after-fork hook can
                # reopen the freed descriptor number as an unrelated file.
                try:
                    now = os.fstat(write_fd)
                    code = 2 if (now.st_dev, now.st_ino) == (pipe.st_dev, pipe.st_ino) else 0
                except OSError:
                    code = 0
                os._exit(code or (3 if child_guard._death_pipe_write_fds else 0))
            _, status = os.waitpid(pid, 0)

            assert os.waitstatus_to_exitcode(status) == 0, "2: fd still open, 3: table not emptied"
            assert child_guard._death_pipe_write_fds == {victim.pid: write_fd}
            os.fstat(write_fd)
        finally:
            child_guard.release_death_pipe(victim.pid)
            victim.kill()
            victim.wait(timeout=10)

    @_POSIX_ONLY
    def test_the_guarded_process_dies_with_its_parent_while_a_forked_child_lives(self, tmp_path):
        """The inherited write end of a forked child must not hold the guard open."""
        pids = tmp_path / "pids"
        subprocess.run(
            [sys.executable, "-c", _GUARDS_THEN_FORKS, str(pids)],
            stdout=subprocess.DEVNULL,
            timeout=60,
            check=False,
        )
        victim_pid, lingerer_pid = (int(word) for word in pids.read_text(encoding="utf-8").split())
        try:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and psutil.pid_exists(victim_pid):
                time.sleep(0.1)

            assert not psutil.pid_exists(victim_pid), "the guarded process outlived its parent"
            assert psutil.pid_exists(lingerer_pid), (
                "the forked child died; the check proves nothing"
            )
        finally:
            for pid in (victim_pid, lingerer_pid):
                if psutil.pid_exists(pid):
                    os.kill(pid, signal.SIGKILL)

    @_POSIX_ONLY
    def test_a_release_does_not_signal_the_pid(self, monkeypatch):
        """A released pid can name a new process, so the watcher exits without a signal."""
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", {})
        real_popen = subprocess.Popen
        watchers: list[subprocess.Popen[bytes]] = []

        def _recording(argv, **kw):
            watchers.append(real_popen(argv, **kw))
            return watchers[-1]

        bystander = real_popen([sys.executable, "-c", "import time; time.sleep(60)"])
        monkeypatch.setattr(child_guard.subprocess, "Popen", _recording)
        try:
            child_guard._watch_via_death_pipe(bystander.pid)

            child_guard.release_death_pipe(bystander.pid)

            watchers[0].wait(timeout=15)
            with pytest.raises(subprocess.TimeoutExpired):
                bystander.wait(timeout=1)
        finally:
            bystander.kill()
            bystander.wait(timeout=10)

    @_POSIX_ONLY
    def test_a_watcher_for_a_reused_pid_replaces_the_old_one_without_a_signal(self, monkeypatch):
        """A second bind of a pid releases the old watcher, so it does not signal that pid."""
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", {})
        real_popen = subprocess.Popen
        watchers: list[subprocess.Popen[bytes]] = []

        def _recording(argv, **kw):
            watchers.append(real_popen(argv, **kw))
            return watchers[-1]

        engine = real_popen([sys.executable, "-c", "import time; time.sleep(60)"])
        monkeypatch.setattr(child_guard.subprocess, "Popen", _recording)
        try:
            child_guard._watch_via_death_pipe(engine.pid)
            child_guard._watch_via_death_pipe(engine.pid)

            watchers[0].wait(timeout=15)
            with pytest.raises(subprocess.TimeoutExpired):
                engine.wait(timeout=1)
        finally:
            child_guard.release_death_pipe(engine.pid)
            engine.kill()
            engine.wait(timeout=10)

    @_POSIX_ONLY
    def test_a_release_after_the_watcher_died_closes_the_write_end(self, monkeypatch):
        read_fd, write_fd = os.pipe()
        os.close(read_fd)
        held = {1234: write_fd}
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", held)

        child_guard.release_death_pipe(1234)

        assert held == {}
        with pytest.raises(OSError):
            os.fstat(write_fd)

    def test_an_absent_watcher_script_is_logged_and_starts_nothing(
        self, monkeypatch, tmp_path, caplog
    ):
        held: dict[int, int] = {}
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", held)
        monkeypatch.setattr(child_guard, "_DEATH_PIPE_WATCHER", tmp_path / "absent.sh")
        popen = _stub_popen(monkeypatch)

        with caplog.at_level("INFO", logger=child_guard.__name__):
            child_guard._watch_via_death_pipe(1234)

        assert held == {}
        popen.assert_not_called()
        assert [r.getMessage() for r in caplog.records] == [
            "Could not bind an engine program to this process, so it can outlive lilbee. "
            "The next run that starts an engine in this folder stops a llama-swap that has "
            "no record or does not answer, and keeps one that answers. No run stops a "
            "leftover device probe or model check server."
        ]

    def test_release_death_pipe_closes_the_write_end_for_a_stopped_child(self, monkeypatch):
        """Release closes the write end and drops the entry, idempotently."""
        held: dict[int, int] = {}
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", held)
        _stub_popen(monkeypatch)

        child_guard._watch_via_death_pipe(1234)
        write_fd = held[1234]

        child_guard.release_death_pipe(1234)

        assert 1234 not in held, "the write end was not dropped"
        with pytest.raises(OSError):
            os.fstat(write_fd)  # closed -> EBADF
        child_guard.release_death_pipe(1234)  # idempotent second call must not raise

    def test_the_write_end_is_held_under_its_pid_until_released(self, monkeypatch):
        """A dropped reference would close the pipe early and kill a healthy engine."""
        held: dict[int, int] = {}
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", held)
        _stub_popen(monkeypatch)

        child_guard._watch_via_death_pipe(1234)

        assert list(held) == [1234]
        os.fstat(held[1234])  # raises if it was closed
        child_guard.release_death_pipe(1234)
        assert 1234 not in held

    def test_release_is_a_noop_for_an_unbound_pid(self, monkeypatch):
        """Windows records no pipe; release must not raise for it."""
        held: dict[int, int] = {}
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", held)
        child_guard.release_death_pipe(999999)  # must not raise

    def test_a_recycled_pid_closes_the_stale_entry_instead_of_leaking_it(self, monkeypatch):
        """Re-binding a pid whose stale entry was never released closes the old fd."""
        held: dict[int, int] = {}
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", held)
        _stub_popen(monkeypatch)

        child_guard._watch_via_death_pipe(1234)
        stale_fd = held[1234]
        child_guard._watch_via_death_pipe(1234)  # same pid recycled

        assert held[1234] != stale_fd, "the entry was not replaced"
        with pytest.raises(OSError):
            os.fstat(stale_fd)  # the stale write end was closed, not leaked
        child_guard.release_death_pipe(1234)

    def test_the_watcher_reads_the_pipe_as_stdin_with_no_fd_redirect(self, monkeypatch):
        """Pin the stdin design: dash mis-dups a multi-digit fd in a ``<&N`` redirect."""
        held: dict[int, int] = {}
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", held)
        recorded: dict[str, object] = {}

        def _capture(argv, **kw):
            recorded["argv"], recorded["kw"] = argv, kw
            return mock.MagicMock()

        monkeypatch.setattr(child_guard.subprocess, "Popen", _capture)
        child_guard._watch_via_death_pipe(4242)

        assert "<&" not in recorded["argv"][2]  # no fd-number redirect
        assert "pass_fds" not in recorded["kw"]
        # The read end is the watcher's stdin, so it is the fd not retained as write.
        assert recorded["kw"]["stdin"] not in held.values()
        child_guard.release_death_pipe(4242)

    def test_the_watcher_is_spawned_with_the_pipe_read_end_its_own_session_and_no_stdio(
        self, monkeypatch
    ):
        """Each spawn argument is pinned by name, so a dropped or changed one fails alone."""
        held: dict[int, int] = {}
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", held)
        real_pipe = os.pipe
        ends: list[tuple[int, int]] = []

        def _recording_pipe() -> tuple[int, int]:
            pair = real_pipe()
            ends.append(pair)
            return pair

        monkeypatch.setattr(child_guard.os, "pipe", _recording_pipe)
        recorded: dict[str, object] = {}

        def _capture(argv, **kw):
            recorded["argv"], recorded["kw"] = argv, kw
            return mock.MagicMock()

        monkeypatch.setattr(child_guard.subprocess, "Popen", _capture)
        child_guard._watch_via_death_pipe(4242)

        (read_fd, write_fd), kw = ends[0], recorded["kw"]
        assert recorded["argv"] == ["/bin/sh", str(child_guard._DEATH_PIPE_WATCHER), "4242"]
        assert child_guard._DEATH_PIPE_WATCHER.is_file()
        assert set(kw) == {"stdin", "start_new_session", "stdout", "stderr"}
        assert kw["stdin"] == read_fd
        assert held[4242] == write_fd
        assert kw["start_new_session"] is True
        assert kw["stdout"] is subprocess.DEVNULL
        assert kw["stderr"] is subprocess.DEVNULL
        child_guard.release_death_pipe(4242)

    def test_a_watcher_that_cannot_start_leaks_no_fds(self, monkeypatch):
        """The reap is the fallback, but a leaked fd per failed spawn is not."""
        held: dict[int, int] = {}
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", held)
        monkeypatch.setattr(
            child_guard.subprocess, "Popen", mock.MagicMock(side_effect=OSError("no sh"))
        )
        before = len(os.listdir("/dev/fd")) if sys.platform != "win32" else None

        child_guard._watch_via_death_pipe(1234)

        assert held == {}
        if before is not None:
            assert len(os.listdir("/dev/fd")) <= before

    def test_pipe_exhaustion_does_not_fail_the_spawn(self, monkeypatch):
        """os.pipe() shares the binding's best-effort contract: never fail a spawn."""
        held: dict[int, int] = {}
        monkeypatch.setattr(child_guard, "_death_pipe_write_fds", held)
        monkeypatch.setattr(child_guard.os, "pipe", mock.Mock(side_effect=OSError("EMFILE")))

        child_guard._watch_via_death_pipe(1234)  # must not raise

        assert held == {}


class TestBindLifetimeToParent:
    """A spawned worker holds a GPU fleet; orphaning it leaves the card allocated."""

    def test_the_kernel_is_asked_to_signal_this_process_when_its_parent_dies(self, monkeypatch):
        libc = mock.MagicMock()
        monkeypatch.setattr(child_guard, "_libc", libc)
        monkeypatch.setattr(child_guard.os, "getppid", lambda: 4321)

        child_guard.bind_lifetime_to_parent(4321)

        libc.prctl.assert_called_once_with(child_guard._PR_SET_PDEATHSIG, 15, 0, 0, 0)

    def test_a_worker_whose_parent_already_died_exits(self, monkeypatch):
        """The death signal cannot fire for a parent that was gone before the call."""
        monkeypatch.setattr(child_guard, "_libc", None)
        monkeypatch.setattr(child_guard.os, "getppid", lambda: 1)

        with pytest.raises(SystemExit):
            child_guard.bind_lifetime_to_parent(4321)

    def test_a_platform_without_prctl_still_checks_the_parent(self, monkeypatch):
        monkeypatch.setattr(child_guard, "_libc", None)
        monkeypatch.setattr(child_guard.os, "getppid", lambda: 4321)

        child_guard.bind_lifetime_to_parent(4321)  # must not raise
