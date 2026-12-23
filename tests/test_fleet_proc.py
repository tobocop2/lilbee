"""The bounded-reap subprocess runner shared by the device probe and gguf-parser."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from lilbee.providers.fleet import child_guard, proc


def test_returns_stdout_and_returncode() -> None:
    out, rc = proc.run_bounded([sys.executable, "-c", "print('hi')"], timeout_s=10, kill_wait_s=2)
    assert out == "hi\n"
    assert rc == 0


def test_default_discards_stderr_but_merge_folds_it() -> None:
    argv = [sys.executable, "-c", "import sys; sys.stderr.write('err'); print('out')"]
    out, _ = proc.run_bounded(argv, timeout_s=10, kill_wait_s=2)
    assert out == "out\n"  # stderr discarded
    merged, _ = proc.run_bounded(argv, timeout_s=10, kill_wait_s=2, merge_stderr=True)
    assert "err" in merged and "out" in merged


def test_stderr_sink_receives_stderr_and_stdout_stays_clean() -> None:
    argv = [sys.executable, "-c", "import sys; sys.stderr.write('err'); print('out')"]
    sink: list[str] = []
    out, _ = proc.run_bounded(argv, timeout_s=10, kill_wait_s=2, stderr_sink=sink)
    assert out == "out\n"
    assert sink == ["err"]


def test_stderr_tail_that_starts_inside_a_character_decodes_with_a_replacement() -> None:
    """The euro sign is three bytes; the cut falls after its second byte."""
    code = (
        "import sys; sys.stderr.buffer.write(b'\\xe2\\x82\\xac' + b'x' * "
        f"{proc.STDERR_TAIL_BYTES - 1})"
    )
    sink: list[str] = []
    proc.run_bounded([sys.executable, "-c", code], timeout_s=10, kill_wait_s=2, stderr_sink=sink)
    (tail,) = sink
    assert tail == "�" + "x" * (proc.STDERR_TAIL_BYTES - 1)


@pytest.mark.timeout(10)
def test_stderr_sink_is_filled_when_the_child_times_out() -> None:
    code = "import sys,time; sys.stderr.write('slow'); sys.stderr.flush(); time.sleep(30)"
    sink: list[str] = []
    with pytest.raises(subprocess.TimeoutExpired):
        proc.run_bounded([sys.executable, "-c", code], timeout_s=1, kill_wait_s=3, stderr_sink=sink)
    assert sink == ["slow"]


@pytest.mark.timeout(10)
def test_a_timed_out_child_is_killed_and_raises() -> None:
    """A sleeping child is killed on timeout, so the call returns instead of hanging.

    The @timeout guard fails the test if the reap were unbounded (the 30s sleep).
    """
    argv = [sys.executable, "-c", "import time; time.sleep(30)"]
    with pytest.raises(subprocess.TimeoutExpired):
        proc.run_bounded(argv, timeout_s=0.5, kill_wait_s=3)


def test_an_unkillable_child_is_abandoned_with_a_warning(monkeypatch, caplog) -> None:
    """If the killed child never exits, run_bounded gives up after kill_wait_s."""
    fake = MagicMock()
    fake.pid = 424242
    # The run times out; the post-kill reap also times out, standing in for a child
    # wedged in uninterruptible I/O that ignores SIGKILL.
    fake.communicate.side_effect = [
        subprocess.TimeoutExpired(cmd="x", timeout=0.1),
        subprocess.TimeoutExpired(cmd="x", timeout=0.1),
    ]
    monkeypatch.setattr(proc.subprocess, "Popen", lambda *a, **k: fake)
    # Force the POSIX group-kill path so the same lines run on every OS. os.killpg
    # and signal.SIGKILL are absent on Windows, so seed them with raising=False.
    monkeypatch.setattr(proc.os, "name", "posix")
    monkeypatch.setattr(proc.os, "killpg", lambda *a: None, raising=False)
    monkeypatch.setattr(proc.signal, "SIGKILL", 9, raising=False)
    with pytest.raises(subprocess.TimeoutExpired), caplog.at_level("WARNING"):
        proc.run_bounded(["stuck"], timeout_s=0.1, kill_wait_s=0.1, label="stuck")
    assert any("abandoned" in r.message for r in caplog.records)


def test_a_ctrl_c_kills_the_child_not_just_a_timeout(monkeypatch) -> None:
    """A KeyboardInterrupt must kill the child, which has its own session.

    The child writes no state file, so no later reap can match it; without this
    path a Ctrl-C during startup strands it holding a device context.
    """
    fake = MagicMock()
    fake.pid = 4242
    fake.communicate.side_effect = KeyboardInterrupt
    monkeypatch.setattr(proc.subprocess, "Popen", lambda *a, **k: fake)
    killed: list[object] = []
    monkeypatch.setattr(proc, "_abandon_group", lambda p, *_a: killed.append(p))
    with pytest.raises(KeyboardInterrupt):
        proc.run_bounded(["probe"], timeout_s=10, kill_wait_s=1)
    assert killed == [fake]


# Above the largest pid Linux hands out, so it names no process and no group.
_NO_SUCH_PID = 2**22 + 1


def _fake_spawn(record: dict[str, object]):
    def _spy(argv: list[str], **kwargs: object) -> MagicMock:
        record.update(kwargs)
        fake = MagicMock()
        fake.pid = _NO_SUCH_PID
        fake.communicate.return_value = ("", None)
        fake.returncode = 0
        return fake

    return _spy


def test_binding_is_opt_in_so_a_polled_probe_leaks_no_job_handle(monkeypatch) -> None:
    """Default spawns must not be bound.

    The Windows binding leaks a job-object handle per spawn by design. The util
    sampler runs about once a second, so binding it by default would leak a
    handle per sample for the life of the process.
    """
    bound: dict[str, object] = {}
    monkeypatch.setattr(proc, "spawn_bound_child", _fake_spawn(bound))
    # A raise in the call must not reach a real process group.
    monkeypatch.setattr(proc.os, "killpg", lambda *a: None, raising=False)
    proc.run_bounded(["smi"], timeout_s=10, kill_wait_s=1)
    assert bound["bind_lifetime"] is False
    assert bound["start_new_session"] is (os.name == "posix")


@pytest.mark.skipif(os.name != "posix", reason="the death pipe is POSIX-only")
@pytest.mark.parametrize("timeout_s", [30, 0.2], ids=["finishes", "times-out"])
def test_a_bound_probe_is_watched_only_while_it_runs(monkeypatch, timeout_s) -> None:
    """The device probe holds a GPU context, so it binds, and leaves no watcher behind."""
    monkeypatch.setattr(child_guard, "_death_pipe_write_fds", {})
    watched: list[int] = []
    real_watch = child_guard._watch_via_death_pipe

    def _watch(pid: int) -> None:
        real_watch(pid)
        watched.extend(child_guard._death_pipe_write_fds)

    monkeypatch.setattr(child_guard, "_watch_via_death_pipe", _watch)
    seconds = "0" if timeout_s > 1 else "30"
    argv = [sys.executable, "-c", f"import time; time.sleep({seconds})"]
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.run_bounded(argv, timeout_s=timeout_s, kill_wait_s=5, bind_lifetime=True)

    assert len(watched) == 1
    assert child_guard._death_pipe_write_fds == {}
