"""Tests for ``lilbee.cli.launchers.server.spawn_server`` stdout/stderr wiring.

``spawn_bound_child`` is patched so no real ``lilbee serve`` process is spawned;
the tests assert how the child's stdout/stderr are routed (DEVNULL in quiet
mode, a size-capped log file otherwise).
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import httpx
import pytest

from lilbee.cli.launchers import server as server_mod
from lilbee.core.config import cfg
from lilbee.runtime.lock import SERVER_LOCK_TIMEOUT, acquire_server_lock
from tests._mock_effects import repeat_last
from tests._reserved_port import reserved_port
from tests._signals import child_preexec
from tests.conftest import clean_env

# A stand-in for `lilbee serve`: it answers the health probe and writes the session
# files the launcher reads. It records every stop signal it gets, and runs serve's
# parent watcher, which records "parent-gone" and exits. With FAKE_SERVE_SLOW_STOP
# set it keeps running after a SIGTERM, as a real serve does while it stops.
_FAKE_SERVE = """\
import http.server
import json
import os
import signal
import sys

from lilbee.parent_monitor import parse_parent_pid, watch_parent_thread

record = os.environ["FAKE_SERVE_RECORD"]
data = os.path.join(os.environ["LILBEE_DATA"], "data")


def write(event):
    with open(record, "a", encoding="utf-8") as handle:
        handle.write(event + "\\n")


def note(signum, _frame):
    write(signal.Signals(signum).name)
    if signum == signal.SIGTERM and not os.environ.get("FAKE_SERVE_SLOW_STOP"):
        sys.exit(0)


def parent_gone():
    write("parent-gone")
    os._exit(0)


class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"chat_ready": False}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


signal.signal(signal.SIGINT, note)
signal.signal(signal.SIGTERM, note)
watch_parent_thread(parse_parent_pid(), parent_gone, poll_interval_secs=0.05)
with open(os.environ["FAKE_SERVE_PID"], "w", encoding="utf-8") as handle:
    handle.write(str(os.getpid()))
port = int(sys.argv[sys.argv.index("--port") + 1])
class SharedPortServer(http.server.HTTPServer):
    allow_reuse_port = True


httpd = SharedPortServer(("127.0.0.1", port), Health)
os.makedirs(data, exist_ok=True)
with open(os.path.join(data, "server.json"), "w", encoding="utf-8") as handle:
    json.dump({"token": "person-key", "agent_token": "fake-token"}, handle)
with open(os.path.join(data, "server.port"), "w", encoding="utf-8") as handle:
    handle.write(str(port))
httpd.serve_forever()
"""

# A stand-in for the agent client: it says when it runs, then waits for the Ctrl-C.
_FAKE_CLIENT = """\
import os
import time

with open(os.environ["FAKE_CLIENT_PID"], "w", encoding="utf-8") as handle:
    handle.write(str(os.getpid()))
print("client ready", flush=True)
time.sleep(60)
"""

# The launcher: the real run_launcher, over the fake serve and the fake client.
_LAUNCHER = """\
import os

from lilbee.cli.launchers.launcher import run_launcher


class FakeClientLauncher:
    name = "fake-client"
    install_hint = "unused"

    def find_binary(self):
        return os.environ["FAKE_CLIENT"]

    def prepare(self, *, token, port, model_refs):
        return [], dict(os.environ)


try:
    run_launcher(FakeClientLauncher())
except KeyboardInterrupt:
    print("interrupted", flush=True)
"""

# A launcher that spawns a real serve and says its pid.
_LAUNCHER_OF_A_REAL_SERVE = """\
import sys
import time

from lilbee.cli.launchers.server import spawn_server

print(spawn_server(int(sys.argv[1])).pid, flush=True)
time.sleep(120)
"""

# Takes the orphans of its subtree (Linux), so it can read the exit status of the
# serve whose launcher it kills. It kills the launcher once serve has set up its
# logging, so serve is waiting on the server lock the test holds.
_KILLS_THE_LAUNCHER_IN_STARTUP = """\
import ctypes
import json
import os
import signal
import subprocess
import sys
import time

PR_SET_CHILD_SUBREAPER = 36
ctypes.CDLL(None, use_errno=True).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
launcher_source, port, fault_log = sys.argv[1:]
launcher = subprocess.Popen(
    [sys.executable, "-c", launcher_source, port], stdout=subprocess.PIPE, encoding="utf-8"
)
serve_pid = int(launcher.stdout.readline())
deadline = time.monotonic() + 120
while not os.path.exists(fault_log) and time.monotonic() < deadline:
    time.sleep(0.05)
time.sleep(1)
os.kill(launcher.pid, signal.SIGKILL)
launcher.wait()
killed = time.monotonic()
_, status = os.waitpid(serve_pid, 0)
seconds = time.monotonic() - killed
print(json.dumps({"status": os.waitstatus_to_exitcode(status), "seconds": seconds}))
"""


def _write_script(path: Path, source: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{source}", encoding="utf-8")
    path.chmod(0o755)
    return path


def _start_launcher(
    tmp_path: Path,
    source: str = _LAUNCHER,
    *,
    ready: str = "client ready",
    args: tuple[str, ...] = (),
    extra_env: dict[str, str] | None = None,
) -> subprocess.Popen[str]:
    """Start a launcher, in a process group of its own as a terminal job, up to *ready*."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_script(bin_dir / "lilbee", _FAKE_SERVE)
    client = _write_script(tmp_path / "fake-client", _FAKE_CLIENT)
    env = {
        **clean_env(tmp_path),
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "LILBEE_LAUNCHER_SERVE_QUIET": "1",
        "FAKE_CLIENT": str(client),
        "FAKE_CLIENT_PID": str(tmp_path / "client.pid"),
        "FAKE_SERVE_RECORD": str(tmp_path / "stops.txt"),
        "FAKE_SERVE_PID": str(tmp_path / "serve.pid"),
        **(extra_env or {}),
    }
    launcher = subprocess.Popen(
        [sys.executable, "-c", source, *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        start_new_session=True,
        preexec_fn=child_preexec(),
    )
    assert launcher.stdout is not None
    try:
        for line in launcher.stdout:
            if line.strip() == ready:
                return launcher
    except BaseException:
        # A timeout here leaves the launcher and its fakes running; they are ours to end.
        os.killpg(launcher.pid, signal.SIGKILL)
        _end_fakes(tmp_path)
        raise
    stdout, stderr = launcher.communicate()
    _end_fakes(tmp_path)
    raise AssertionError(f"the launcher ended before it was ready: {stdout}{stderr}")


def _stops_seen(tmp_path: Path) -> list[str]:
    """Every stop the fake serve recorded: a signal name, or "parent-gone" from its watcher."""
    record = tmp_path / "stops.txt"
    return record.read_text(encoding="utf-8").split() if record.exists() else []


def _wait_for_stop(tmp_path: Path, event: str, timeout: float) -> None:
    """Wait until the fake serve records *event*, or *timeout* seconds pass."""
    deadline = time.monotonic() + timeout
    while event not in _stops_seen(tmp_path) and time.monotonic() < deadline:
        time.sleep(0.05)


def _end_fakes(tmp_path: Path) -> None:
    """Stop the fake serve and client the test left running; they are this test's own."""
    for name in ("serve.pid", "client.pid"):
        pid_file = tmp_path / name
        if pid_file.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid_file.read_text(encoding="utf-8")), signal.SIGKILL)


@pytest.fixture()
def _capture_popen():
    """Patch the bound spawn to record the stdout/stderr kwargs without spawning."""
    captured: dict = {}

    def fake_popen(cmd, *, stdout, stderr, env=None, **popen_kwargs):
        captured["cmd"] = cmd
        captured["stdout"] = stdout
        captured["stderr"] = stderr
        captured["env"] = env
        captured["popen_kwargs"] = popen_kwargs
        return mock.MagicMock()

    with mock.patch.object(server_mod, "spawn_bound_child", side_effect=fake_popen):
        yield captured


_CTRL_BREAK = 21
_NEW_GROUP = 0x200


def test_spawn_gives_serve_its_own_process_group(monkeypatch, _capture_popen) -> None:
    """A group of its own keeps a console Ctrl-C from reaching serve (Windows)."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", _NEW_GROUP, raising=False)
    # From Python 3.12, shutil.which on win32 calls the Windows API, which POSIX lacks.
    monkeypatch.setattr(server_mod.shutil, "which", lambda _name: None)
    monkeypatch.setenv("LILBEE_LAUNCHER_SERVE_QUIET", "1")
    server_mod.spawn_server(8080)
    assert _capture_popen["popen_kwargs"]["creationflags"] == _NEW_GROUP


def test_windows_stop_asks_serve_to_stop_with_ctrl_break(monkeypatch) -> None:
    """TerminateProcess skips serve's clean stop; CTRL_BREAK reaches its handler."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(signal, "CTRL_BREAK_EVENT", _CTRL_BREAK, raising=False)
    proc = mock.MagicMock()
    proc.poll.return_value = None
    server_mod.stop_spawned_server(proc)
    proc.send_signal.assert_called_once_with(_CTRL_BREAK)
    proc.terminate.assert_not_called()
    proc.kill.assert_not_called()


def test_windows_stop_kills_serve_that_ignores_ctrl_break(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(signal, "CTRL_BREAK_EVENT", _CTRL_BREAK, raising=False)
    proc = mock.MagicMock()
    proc.poll.return_value = None
    proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="x", timeout=10), None]
    server_mod.stop_spawned_server(proc)
    proc.kill.assert_called_once()


def test_windows_stop_kills_serve_when_ctrl_break_cannot_be_sent(monkeypatch) -> None:
    """A launcher with no console (pythonw, a service) cannot send CTRL_BREAK."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(signal, "CTRL_BREAK_EVENT", _CTRL_BREAK, raising=False)
    proc = mock.MagicMock()
    proc.poll.return_value = None
    proc.send_signal.side_effect = OSError("no console")
    server_mod.stop_spawned_server(proc)
    proc.kill.assert_called_once()
    proc.wait.assert_called_once_with(timeout=server_mod._KILL_GRACE_S)


def test_stop_returns_and_warns_when_child_outlives_sigkill(monkeypatch, caplog) -> None:
    """A child stuck past SIGKILL (uninterruptible sleep) must not raise out of stop."""
    monkeypatch.setattr(sys, "platform", "linux")
    proc = mock.MagicMock()
    proc.pid = 4242
    proc.poll.return_value = None
    proc.wait.side_effect = [
        subprocess.TimeoutExpired(cmd="x", timeout=server_mod._TERMINATE_GRACE_S),
        subprocess.TimeoutExpired(cmd="x", timeout=server_mod._KILL_GRACE_S),
    ]
    with caplog.at_level("WARNING", logger=server_mod.log.name):
        server_mod.stop_spawned_server(proc)
    proc.kill.assert_called_once()
    assert "4242" in caplog.text


def test_stop_is_quiet_when_child_is_reaped_after_sigkill(monkeypatch, caplog) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    proc = mock.MagicMock()
    proc.pid = 4242
    proc.poll.return_value = None
    proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="x", timeout=1), None]
    with caplog.at_level("WARNING", logger=server_mod.log.name):
        server_mod.stop_spawned_server(proc)
    proc.kill.assert_called_once()
    assert caplog.text == ""


def test_quiet_mode_routes_output_to_devnull(monkeypatch, _capture_popen) -> None:
    monkeypatch.setenv("LILBEE_LAUNCHER_SERVE_QUIET", "1")
    server_mod.spawn_server(8080)
    assert _capture_popen["stdout"] == subprocess.DEVNULL
    assert _capture_popen["stderr"] == subprocess.DEVNULL


def test_non_quiet_writes_to_log_file(monkeypatch, tmp_path: Path, _capture_popen) -> None:
    monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    server_mod.spawn_server(8080)
    log_path = tmp_path / "logs" / "launcher-serve.log"
    assert log_path.exists()  # the log dir + file were created
    # stdout is an open binary file handle, stderr is folded into it.
    assert _capture_popen["stdout"].name == str(log_path)
    assert _capture_popen["stderr"] == subprocess.STDOUT
    _capture_popen["stdout"].close()


def test_oversized_log_is_truncated_before_reopen(
    monkeypatch, tmp_path: Path, _capture_popen
) -> None:
    """A pre-existing log past the 5 MB cap is unlinked, so the session starts fresh."""
    monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True)
    log_path = log_dir / "launcher-serve.log"
    log_path.write_bytes(b"x" * (5 * 1024 * 1024 + 1))  # one byte over the cap

    server_mod.spawn_server(8080)

    # The oversized file was unlinked then reopened empty (append mode, nothing
    # written by the patched Popen), so the stale firehose did not survive.
    assert log_path.stat().st_size == 0
    _capture_popen["stdout"].close()


def test_win32_cmd_wrapper_falls_back_to_sys_executable(
    monkeypatch, tmp_path: Path, _capture_popen
) -> None:
    """When shutil.which returns a .cmd path on win32, spawn_server falls back to
    sys.executable -m lilbee (finding #5: PermissionError on .cmd with shell=False)."""
    monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    monkeypatch.setattr(server_mod.shutil, "which", lambda _name: r"C:\Python\Scripts\lilbee.cmd")
    monkeypatch.setattr(server_mod.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", _NEW_GROUP, raising=False)
    server_mod.spawn_server(8080)
    cmd = _capture_popen["cmd"]
    assert cmd[0] == server_mod.sys.executable
    assert cmd[1:3] == ["-m", "lilbee"]
    _capture_popen["stdout"].close()


def test_non_cmd_bin_on_win32_is_used_directly(monkeypatch, tmp_path: Path, _capture_popen) -> None:
    """An .exe on win32 (not .cmd) is passed directly without the fallback."""
    monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    monkeypatch.setattr(server_mod.shutil, "which", lambda _name: r"C:\Python\Scripts\lilbee.exe")
    monkeypatch.setattr(server_mod.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", _NEW_GROUP, raising=False)
    server_mod.spawn_server(8080)
    cmd = _capture_popen["cmd"]
    assert cmd[0] == r"C:\Python\Scripts\lilbee.exe"
    _capture_popen["stdout"].close()


def test_log_unlink_permission_error_falls_through_to_append(
    monkeypatch, tmp_path: Path, _capture_popen
) -> None:
    """When unlink raises PermissionError (Windows held-open file), spawn_server
    falls through to append mode rather than crashing (finding #6)."""
    monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True)
    log_path = log_dir / "launcher-serve.log"
    log_path.write_bytes(b"x" * (5 * 1024 * 1024 + 1))  # over cap so unlink is attempted

    original_unlink = Path.unlink

    def _fail_unlink(self, *, missing_ok: bool = False) -> None:
        if self == log_path:
            raise PermissionError("file in use")
        original_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", _fail_unlink)
    # spawn_server must not raise; it falls through to append mode.
    server_mod.spawn_server(8080)
    # The file still exists (not truncated because unlink was denied).
    assert log_path.exists()
    _capture_popen["stdout"].close()


def test_the_server_command_runs_the_lilbee_binary(monkeypatch, _capture_popen) -> None:
    monkeypatch.setenv("LILBEE_LAUNCHER_SERVE_QUIET", "1")
    monkeypatch.setattr(
        server_mod.shutil, "which", lambda name: "/opt/bin/lilbee" if name == "lilbee" else None
    )

    server_mod.spawn_server(8080)

    assert _capture_popen["cmd"] == ["/opt/bin/lilbee", "serve", "--port", "8080"]


def test_the_server_command_falls_back_to_the_module_form(monkeypatch, _capture_popen) -> None:
    monkeypatch.setenv("LILBEE_LAUNCHER_SERVE_QUIET", "1")
    monkeypatch.setattr(server_mod.shutil, "which", lambda _name: None)

    server_mod.spawn_server(8080)

    assert _capture_popen["cmd"] == [sys.executable, "-m", "lilbee", "serve", "--port", "8080"]


@pytest.mark.parametrize(
    "on_path", [None, "/opt/other/bin/lilbee"], ids=["nothing-on-path", "other-lilbee-on-path"]
)
def test_a_frozen_build_serves_from_the_running_binary(
    monkeypatch, _capture_popen, on_path
) -> None:
    monkeypatch.setenv("LILBEE_LAUNCHER_SERVE_QUIET", "1")
    monkeypatch.setattr(server_mod, "is_frozen", lambda: True)
    monkeypatch.setattr(server_mod.shutil, "which", lambda _name: on_path)

    server_mod.spawn_server(8080)

    assert _capture_popen["cmd"] == [sys.executable, "serve", "--port", "8080"]


@pytest.mark.parametrize("overrides", [None, {"A": "1"}], ids=["no-overrides", "overrides"])
def test_serve_gets_a_session_of_its_own_on_posix_with_or_without_env_overrides(
    monkeypatch, _capture_popen, overrides
) -> None:
    # The Windows group flag has its own test; pin the platform so this one runs everywhere.
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("LILBEE_LAUNCHER_SERVE_QUIET", "1")

    server_mod.spawn_server(8080, env_overrides=overrides)

    assert _capture_popen["popen_kwargs"] == {
        "start_new_session": os.name == "posix",
        "creationflags": 0,
        "bind_lifetime": False,
    }


def test_the_log_directory_is_created_with_its_parents(
    monkeypatch, tmp_path: Path, _capture_popen
) -> None:
    monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
    monkeypatch.setattr(cfg, "data_dir", tmp_path / "a" / "b")

    server_mod.spawn_server(8080)

    assert (tmp_path / "a" / "b" / "logs" / "launcher-serve.log").exists()
    _capture_popen["stdout"].close()


def test_a_log_exactly_at_the_cap_is_kept(monkeypatch, tmp_path: Path, _capture_popen) -> None:
    monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    log_path = tmp_path / "logs" / "launcher-serve.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_bytes(b"x" * (5 * 1024 * 1024))

    server_mod.spawn_server(8080)

    assert log_path.stat().st_size == 5 * 1024 * 1024
    _capture_popen["stdout"].close()


class TestHealthProbes:
    """chat_ready / served_chat_ctx / wait_for_chat_warm read /api/health."""

    @pytest.fixture(autouse=True)
    def _token(self, monkeypatch):
        """/api/health needs the token like every other route; these probes read
        it from server.json, which does not exist under test."""
        monkeypatch.setattr(server_mod, "_session_token", lambda: "t")

    def test_no_probe_is_attempted_before_the_token_exists(self, monkeypatch) -> None:
        """A probe racing startup finds no server.json, which means no server
        yet; firing a request that can only 401 is pointless."""
        monkeypatch.setattr(server_mod, "_session_token", lambda: None)

        def _fail(*_a, **_k):
            raise AssertionError("probed without a token")

        monkeypatch.setattr(server_mod.httpx, "get", _fail)
        assert server_mod.health_ok(8080) is False
        assert server_mod.chat_ready(8080) is False
        assert server_mod.served_chat_ctx(8080) is None

    def test_the_probe_sends_the_bearer_token(self, monkeypatch) -> None:
        seen: dict[str, object] = {}

        def _capture(url, **kwargs):
            seen.update(kwargs)
            return httpx.Response(200, json={"status": "ok"})

        monkeypatch.setattr(server_mod.httpx, "get", _capture)
        assert server_mod.health_ok(8080) is True
        assert seen["headers"] == {"Authorization": "Bearer t"}

    def test_chat_ready_false_on_non_ok_status(self, monkeypatch) -> None:
        monkeypatch.setattr(
            server_mod.httpx, "get", lambda *_a, **_k: httpx.Response(503, text="loading")
        )
        assert server_mod.chat_ready(8080) is False

    def test_health_ok_true_on_non_json_200_body(self, monkeypatch) -> None:
        """A 200 with a non-JSON body still counts as healthy (empty parsed body)."""
        monkeypatch.setattr(
            server_mod.httpx, "get", lambda *_a, **_k: httpx.Response(200, text="OK")
        )
        assert server_mod.health_ok(8080) is True
        assert server_mod.chat_ready(8080) is False  # no chat_ready field in body

    def test_served_chat_ctx_none_on_transport_error(self, monkeypatch) -> None:
        def _boom(*_a, **_k):
            raise httpx.ConnectError("refused")

        monkeypatch.setattr(server_mod.httpx, "get", _boom)
        assert server_mod.served_chat_ctx(8080) is None

    def test_served_chat_ctx_none_on_non_ok_status(self, monkeypatch) -> None:
        monkeypatch.setattr(
            server_mod.httpx, "get", lambda *_a, **_k: httpx.Response(500, text="err")
        )
        assert server_mod.served_chat_ctx(8080) is None

    def test_served_chat_ctx_reads_chat_ctx(self, monkeypatch) -> None:
        monkeypatch.setattr(
            server_mod.httpx, "get", lambda *_a, **_k: httpx.Response(200, json={"chat_ctx": 4096})
        )
        assert server_mod.served_chat_ctx(8080) == 4096

    def test_wait_for_chat_warm_returns_true_immediately_when_ready(self, monkeypatch) -> None:
        monkeypatch.setattr(server_mod, "chat_ready", lambda _p: True)
        assert server_mod.wait_for_chat_warm(8080, timeout_s=0.1) is True

    def test_wait_for_chat_warm_polls_until_ready(self, monkeypatch) -> None:
        # Not ready on entry, then ready on the next poll: exercises the loop body
        # (sleep + re-probe) rather than the immediate-return fast path.
        calls = iter([False, False, True])
        monkeypatch.setattr(server_mod, "chat_ready", lambda _p: next(calls))
        monkeypatch.setattr(server_mod.time, "sleep", lambda _s: None)
        assert server_mod.wait_for_chat_warm(8080, timeout_s=5.0) is True

    def test_wait_for_chat_warm_times_out(self, monkeypatch) -> None:
        monkeypatch.setattr(server_mod, "chat_ready", lambda _p: False)
        monkeypatch.setattr(server_mod.time, "sleep", lambda _s: None)
        assert server_mod.wait_for_chat_warm(8080, timeout_s=0.0) is False


class TestServerWithoutAKeyForAgents:
    """A server of an older lilbee writes one key, and no agent gets that key."""

    @pytest.fixture(autouse=True)
    def _older_session(self, monkeypatch, tmp_path: Path) -> mock.MagicMock:
        monkeypatch.setattr(cfg, "data_dir", tmp_path)
        monkeypatch.setattr(cfg, "server_port", 0)
        server_mod.server_json_path().write_text(
            json.dumps({"token": "person-key"}), encoding="utf-8"
        )
        server_mod.port_file().write_text("4321", encoding="utf-8")
        self.spawn = mock.MagicMock(return_value=server_mod._FailedStart(None, ""))
        monkeypatch.setattr(server_mod, "_spawn_and_wait", self.spawn)

    def test_a_healthy_one_stops_the_launch_and_starts_no_second_server(
        self, monkeypatch, capsys
    ) -> None:
        import typer

        health = mock.MagicMock(return_value=True)
        monkeypatch.setattr(server_mod, "health_ok", health)

        with pytest.raises(typer.Exit) as excinfo:
            server_mod.ensure_server_running()

        assert excinfo.value.exit_code == 1
        assert capsys.readouterr().err == f"{server_mod.OLDER_SERVER}\n"
        health.assert_called_once_with(4321)
        self.spawn.assert_not_called()

    @pytest.mark.parametrize(
        ("saved", "healthy", "older"),
        [
            ({"token": "person-key"}, True, True),
            ({"token": "person-key"}, False, False),
            ({"token": "person-key", "agent_token": "agent-key"}, True, False),
        ],
    )
    def test_only_a_healthy_one_without_the_key_is_an_older_server(
        self, monkeypatch, saved: dict[str, str], healthy: bool, older: bool
    ) -> None:
        server_mod.server_json_path().write_text(json.dumps(saved), encoding="utf-8")
        monkeypatch.setattr(server_mod, "health_ok", lambda _port: healthy)

        assert server_mod.older_server_runs() is older

    def test_the_files_of_a_stopped_one_do_not_stop_the_launch(self, monkeypatch) -> None:
        import typer

        monkeypatch.setattr(server_mod, "health_ok", lambda _port: False)

        with pytest.raises(typer.Exit):
            server_mod.ensure_server_running()

        assert self.spawn.call_count == server_mod._SPAWN_ATTEMPTS

    @pytest.mark.parametrize("saved", ["[]", "null", '{"agent_token": 5}', "{"])
    def test_a_session_file_without_a_usable_key_gives_no_session(self, saved: str) -> None:
        server_mod.server_json_path().write_text(saved, encoding="utf-8")
        assert server_mod.running_server_session() is None


class TestEnsureServerRunningRetries:
    """A port stolen between free_port() and bind gets a fresh port on retry."""

    @staticmethod
    def _proc() -> mock.MagicMock:
        proc = mock.MagicMock()
        proc.poll.return_value = None
        return proc

    def test_retries_with_a_fresh_port_then_succeeds(self, monkeypatch) -> None:
        # The stop asserted here is the POSIX one; the Windows stop has its own tests.
        monkeypatch.setattr(sys, "platform", "linux")
        first, second = self._proc(), self._proc()
        monkeypatch.setattr(
            server_mod,
            "running_server_session",
            mock.MagicMock(side_effect=repeat_last(None, ("tok", 2222))),
        )
        monkeypatch.setattr(
            server_mod, "free_port", mock.MagicMock(side_effect=repeat_last(1111, 2222))
        )
        spawn = mock.MagicMock(side_effect=repeat_last(first, second))
        monkeypatch.setattr(server_mod, "spawn_server", spawn)
        monkeypatch.setattr(
            server_mod, "wait_for_health", mock.MagicMock(side_effect=repeat_last(False, True))
        )

        session, spawned = server_mod.ensure_server_running()

        assert session == ("tok", 2222)
        assert spawned is second
        assert spawn.call_args_list == [
            mock.call(1111, env_overrides=None),
            mock.call(2222, env_overrides=None),
        ]
        first.terminate.assert_called_once()
        second.terminate.assert_not_called()

    def test_gives_up_after_bounded_attempts(self, monkeypatch) -> None:
        import typer

        monkeypatch.setattr(sys, "platform", "linux")
        procs = [self._proc() for _ in range(server_mod._SPAWN_ATTEMPTS)]
        monkeypatch.setattr(server_mod, "running_server_session", lambda: None)
        monkeypatch.setattr(
            server_mod, "free_port", mock.MagicMock(side_effect=repeat_last(1, 2, 3))
        )
        spawn = mock.MagicMock(side_effect=procs)
        monkeypatch.setattr(server_mod, "spawn_server", spawn)
        monkeypatch.setattr(server_mod, "wait_for_health", lambda _p, **_kw: False)

        with pytest.raises(typer.Exit) as excinfo:
            server_mod.ensure_server_running()

        assert excinfo.value.exit_code == 1
        assert spawn.call_count == server_mod._SPAWN_ATTEMPTS
        for proc in procs:
            proc.terminate.assert_called_once()

    def test_honors_configured_server_port(self, monkeypatch) -> None:
        import typer

        monkeypatch.setattr(cfg, "server_port", 8080)
        monkeypatch.setattr(server_mod, "running_server_session", lambda: None)
        monkeypatch.setattr(
            server_mod, "free_port", mock.MagicMock(side_effect=repeat_last(1, 2, 3))
        )
        seen: list[int] = []
        monkeypatch.setattr(
            server_mod,
            "_spawn_and_wait",
            lambda port, **_kw: seen.append(port) or server_mod._FailedStart(None, ""),
        )
        with pytest.raises(typer.Exit):
            server_mod.ensure_server_running()
        # The pinned port is used every attempt so a persisted URL stays valid.
        assert seen == [8080] * server_mod._SPAWN_ATTEMPTS

    def test_falls_back_to_free_port_when_server_port_unset(self, monkeypatch) -> None:
        import typer

        monkeypatch.setattr(cfg, "server_port", 0)
        monkeypatch.setattr(server_mod, "running_server_session", lambda: None)
        monkeypatch.setattr(
            server_mod, "free_port", mock.MagicMock(side_effect=repeat_last(7, 8, 9))
        )
        seen: list[int] = []
        monkeypatch.setattr(
            server_mod,
            "_spawn_and_wait",
            lambda port, **_kw: seen.append(port) or server_mod._FailedStart(None, ""),
        )
        with pytest.raises(typer.Exit):
            server_mod.ensure_server_running()
        assert seen == [7, 8, 9]


class TestServerExitAtStartup:
    """A server that exits while the launcher waits ends the wait and shows its log."""

    @staticmethod
    def _proc(poll_result: int | None) -> mock.MagicMock:
        proc = mock.MagicMock()
        proc.poll.return_value = poll_result
        return proc

    @staticmethod
    def _forbid(*_args, **_kwargs):
        raise AssertionError("the launcher kept waiting on an exited server")

    def test_wait_for_health_returns_false_at_once_when_the_server_exited(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(server_mod, "health_ok", self._forbid)
        monkeypatch.setattr(server_mod.time, "sleep", self._forbid)

        assert server_mod.wait_for_health(8080, 60.0, server=self._proc(1)) is False

    def test_wait_for_health_still_polls_a_live_server(self, monkeypatch) -> None:
        health = mock.MagicMock(side_effect=[False, True])
        sleep = mock.MagicMock()
        monkeypatch.setattr(server_mod, "health_ok", health)
        monkeypatch.setattr(server_mod.time, "sleep", sleep)

        assert server_mod.wait_for_health(8080, 60.0, server=self._proc(None)) is True
        assert health.call_args_list == [mock.call(8080), mock.call(8080)]
        sleep.assert_called_once_with(server_mod._SERVER_POLL_INTERVAL_S)

    def test_wait_for_health_with_no_time_left_never_probes(self, monkeypatch) -> None:
        health = mock.MagicMock(return_value=True)
        monkeypatch.setattr(server_mod, "health_ok", health)
        monkeypatch.setattr(server_mod.time, "monotonic", lambda: 100.0)

        assert server_mod.wait_for_health(8080, 0.0) is False
        health.assert_not_called()

    def test_wait_for_health_stops_when_the_server_exits_mid_wait(self, monkeypatch) -> None:
        proc = mock.MagicMock()
        proc.poll.side_effect = [None, 3]
        monkeypatch.setattr(server_mod, "health_ok", lambda _p: False)
        monkeypatch.setattr(server_mod.time, "sleep", lambda _s: None)

        assert server_mod.wait_for_health(8080, 5.0, server=proc) is False
        assert proc.poll.call_count == 2

    def _start_failing_launch(
        self, monkeypatch, tmp_path: Path, *, writes: bool, status: int | None
    ) -> Path:
        """Set up a launch whose every spawn exits; each spawn appends one line when *writes*."""
        log_path = tmp_path / "logs" / "launcher-serve.log"
        log_path.parent.mkdir(parents=True)
        log_path.write_bytes(b"older session: stale error\n")
        monkeypatch.setattr(cfg, "data_dir", tmp_path)
        monkeypatch.setattr(cfg, "server_port", 0)
        monkeypatch.setattr(server_mod, "running_server_session", lambda: None)
        monkeypatch.setattr(server_mod, "free_port", lambda: 4321)
        spawns: list[int] = []

        def fake_spawn(_port, **_kw):
            spawns.append(1)
            if writes:
                with log_path.open("ab") as handle:
                    handle.write(f"attempt {len(spawns)}: build error\n".encode())
            return self._proc(status)

        monkeypatch.setattr(server_mod, "spawn_server", fake_spawn)
        monkeypatch.setattr(server_mod, "health_ok", self._forbid)
        monkeypatch.setattr(server_mod.time, "sleep", self._forbid)
        return log_path

    def test_launcher_shows_only_what_the_last_spawn_wrote(
        self, monkeypatch, tmp_path: Path, capsys
    ) -> None:
        import typer

        monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
        log_path = self._start_failing_launch(monkeypatch, tmp_path, writes=True, status=2)

        with pytest.raises(typer.Exit):
            server_mod.ensure_server_running()

        err = capsys.readouterr().err
        assert "failed to start on port 4321" in err
        assert f"Last lines of {log_path}" in err
        assert f"attempt {server_mod._SPAWN_ATTEMPTS}: build error" in err
        assert "attempt 1: build error" not in err
        assert "stale error" not in err

    def test_launcher_says_so_when_the_server_exits_without_output(
        self, monkeypatch, tmp_path: Path, capsys
    ) -> None:
        import typer

        monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
        log_path = self._start_failing_launch(monkeypatch, tmp_path, writes=False, status=7)

        with pytest.raises(typer.Exit):
            server_mod.ensure_server_running()

        err = capsys.readouterr().err
        assert f"The server exited with status 7; it wrote nothing to {log_path}." in err
        assert "stale error" not in err

    def test_launcher_reports_the_exit_status_alone_in_quiet_mode(
        self, monkeypatch, tmp_path: Path, capsys
    ) -> None:
        import typer

        monkeypatch.setenv("LILBEE_LAUNCHER_SERVE_QUIET", "1")
        self._start_failing_launch(monkeypatch, tmp_path, writes=True, status=3)

        with pytest.raises(typer.Exit):
            server_mod.ensure_server_running()

        err = capsys.readouterr().err
        assert (
            "The server exited with status 3; its output is off (LILBEE_LAUNCHER_SERVE_QUIET)"
            in err
        )
        assert "Last lines" not in err
        assert "build error" not in err

    def test_launcher_adds_nothing_when_the_server_hangs_instead_of_exiting(
        self, monkeypatch, tmp_path: Path, capsys
    ) -> None:
        import typer

        monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
        self._start_failing_launch(monkeypatch, tmp_path, writes=False, status=None)
        monkeypatch.setattr(server_mod, "wait_for_health", lambda _p, **_kw: False)

        with pytest.raises(typer.Exit):
            server_mod.ensure_server_running()

        err = capsys.readouterr().err
        assert "failed to start on port 4321" in err
        assert "exited" not in err
        assert "Last lines" not in err

    def test_log_since_reads_only_after_the_start_offset(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
        monkeypatch.setattr(cfg, "data_dir", tmp_path)
        log_path = tmp_path / "logs" / "launcher-serve.log"
        log_path.parent.mkdir(parents=True)
        log_path.write_bytes(b"old\n")
        start = server_mod._serve_log_size()
        with log_path.open("ab") as handle:
            handle.write(b"new\n")

        assert start == 4
        assert server_mod._serve_log_since(start) == "new"

    def test_log_since_reads_a_log_truncated_after_the_offset_from_its_start(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
        monkeypatch.setattr(cfg, "data_dir", tmp_path)
        log_path = tmp_path / "logs" / "launcher-serve.log"
        log_path.parent.mkdir(parents=True)
        log_path.write_bytes(b"fresh\n")

        assert server_mod._serve_log_since(10_000) == "fresh"

    def test_log_since_bounds_the_read_on_a_large_log(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
        monkeypatch.setattr(cfg, "data_dir", tmp_path)
        log_path = tmp_path / "logs" / "launcher-serve.log"
        log_path.parent.mkdir(parents=True)
        log_path.write_text("".join(f"line {n:06d}\n" for n in range(200_000)), encoding="utf-8")
        reads: list[int] = []
        real = log_path.open("rb")

        def read_and_record() -> bytes:
            data = real.read()
            reads.append(len(data))
            return data

        spy = mock.MagicMock(wraps=real)
        spy.__enter__.return_value = spy
        spy.__exit__.return_value = False
        spy.read.side_effect = read_and_record
        try:
            with monkeypatch.context() as patch:
                patch.setattr(Path, "open", lambda self, *a, **k: spy)
                tail = server_mod._serve_log_since(0)
        finally:
            real.close()

        assert log_path.stat().st_size > 10 * 16 * 1024
        assert reads == [16 * 1024]
        lines = tail.splitlines()
        assert len(lines) == 20
        assert lines[-1] == "line 199999"

    def test_log_since_is_empty_without_a_log(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
        monkeypatch.setattr(cfg, "data_dir", tmp_path)

        assert server_mod._serve_log_size() == 0
        assert server_mod._serve_log_since(0) == ""

    def test_spawn_and_wait_hands_the_child_to_the_wait(self, monkeypatch) -> None:
        proc = self._proc(None)
        monkeypatch.setattr(server_mod, "spawn_server", lambda port, **_kw: proc)
        wait = mock.MagicMock(return_value=True)
        monkeypatch.setattr(server_mod, "wait_for_health", wait)

        assert server_mod._spawn_and_wait(4321) is proc
        wait.assert_called_once_with(4321, server=proc)

    def test_spawn_and_wait_returns_the_exit_status_of_a_dead_child(self, monkeypatch) -> None:
        proc = self._proc(5)
        monkeypatch.setattr(server_mod, "spawn_server", lambda port, **_kw: proc)
        monkeypatch.setattr(server_mod, "wait_for_health", lambda _p, **_kw: False)
        monkeypatch.setattr(server_mod, "_serve_log_since", lambda _start: "boom")

        assert server_mod._spawn_and_wait(4321) == server_mod._FailedStart(5, "boom")

    def test_spawn_and_wait_passes_the_overrides_and_shows_the_status(self, monkeypatch) -> None:
        spawn = mock.MagicMock(return_value=self._proc(None))
        status = mock.MagicMock()
        monkeypatch.setattr(server_mod, "spawn_server", spawn)
        monkeypatch.setattr(server_mod, "wait_for_health", lambda _p, **_kw: True)
        monkeypatch.setattr(type(server_mod.console), "status", staticmethod(status))

        server_mod._spawn_and_wait(4321, env_overrides={"A": "1"})

        spawn.assert_called_once_with(4321, env_overrides={"A": "1"})
        status.assert_called_once_with("Starting lilbee server on port 4321...")

    def test_log_size_is_zero_in_quiet_mode_even_with_a_log(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("LILBEE_LAUNCHER_SERVE_QUIET", "1")
        monkeypatch.setattr(cfg, "data_dir", tmp_path)
        log_path = tmp_path / "logs" / "launcher-serve.log"
        log_path.parent.mkdir(parents=True)
        log_path.write_bytes(b"stale\n")

        assert server_mod._serve_log_size() == 0

    def test_log_since_replaces_bytes_that_are_not_utf8(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.delenv("LILBEE_LAUNCHER_SERVE_QUIET", raising=False)
        monkeypatch.setattr(cfg, "data_dir", tmp_path)
        log_path = tmp_path / "logs" / "launcher-serve.log"
        log_path.parent.mkdir(parents=True)
        log_path.write_bytes(b"ok\n\xff\xfe boom\n")

        assert server_mod._serve_log_since(0) == "ok\n�� boom"

    def test_a_healthy_server_is_reused_after_probing_its_own_port(self, monkeypatch) -> None:
        health = mock.MagicMock(return_value=True)
        monkeypatch.setattr(server_mod, "running_server_session", lambda: ("tok", 1234))
        monkeypatch.setattr(server_mod, "health_ok", health)

        assert server_mod.ensure_server_running() == (("tok", 1234), None)
        health.assert_called_once_with(1234)

    def test_the_overrides_reach_the_spawn(self, monkeypatch) -> None:
        proc = self._proc(None)
        spawn = mock.MagicMock(return_value=proc)
        monkeypatch.setattr(cfg, "server_port", 0)
        monkeypatch.setattr(server_mod, "running_server_session", lambda: None)
        monkeypatch.setattr(server_mod, "free_port", lambda: 4321)
        monkeypatch.setattr(server_mod, "_spawn_and_wait", spawn)
        monkeypatch.setattr(server_mod, "_session_for_spawned", lambda _spawned: ("tok", 4321))

        session, spawned = server_mod.ensure_server_running(env_overrides={"A": "1"})

        assert (session, spawned) == (("tok", 4321), proc)
        spawn.assert_called_once_with(4321, env_overrides={"A": "1"})

    def test_the_failure_line_is_red_on_stderr(self, monkeypatch) -> None:
        import typer

        secho = mock.MagicMock()
        monkeypatch.setattr(cfg, "server_port", 0)
        monkeypatch.setattr(server_mod, "running_server_session", lambda: None)
        monkeypatch.setattr(server_mod, "free_port", lambda: 4321)
        monkeypatch.setattr(
            server_mod, "_spawn_and_wait", lambda _port, **_kw: server_mod._FailedStart(None, "")
        )
        monkeypatch.setattr(server_mod.typer, "secho", secho)

        with pytest.raises(typer.Exit):
            server_mod.ensure_server_running()

        secho.assert_called_once_with(
            "lilbee server failed to start on port 4321.", err=True, fg=typer.colors.RED
        )


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no process groups to signal")
def test_a_ctrl_c_to_the_launcher_group_leaves_the_stop_to_the_launcher(tmp_path: Path) -> None:
    """A terminal Ctrl-C reaches the launcher and client only; serve gets one SIGTERM."""
    with reserved_port() as port:
        launcher = _start_launcher(tmp_path, extra_env={"LILBEE_SERVER_PORT": str(port)})
        try:
            os.killpg(launcher.pid, signal.SIGINT)
            stdout, stderr = launcher.communicate(timeout=30)
        finally:
            _end_fakes(tmp_path)

    assert launcher.returncode == 0, stderr
    assert stdout.split()[-1:] == ["interrupted"], stderr
    assert _stops_seen(tmp_path) == ["SIGTERM"]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGKILL to send")
def test_serve_still_stops_when_the_launcher_is_killed(tmp_path: Path) -> None:
    """When the launcher dies hard, serve's parent watcher alone stops it, with no signal."""
    with reserved_port() as port:
        launcher = _start_launcher(tmp_path, extra_env={"LILBEE_SERVER_PORT": str(port)})
        try:
            os.kill(launcher.pid, signal.SIGKILL)
            launcher.wait(timeout=30)
            _wait_for_stop(tmp_path, "parent-gone", timeout=10)
        finally:
            # The orphaned client holds the launcher's output pipes open until it ends.
            _end_fakes(tmp_path)
            launcher.communicate(timeout=30)

    assert _stops_seen(tmp_path) == ["parent-gone"]


@pytest.mark.skipif(sys.platform != "linux", reason="reading an orphan's status needs a subreaper")
def test_a_real_serve_stops_when_the_launcher_is_killed_during_startup(tmp_path: Path) -> None:
    """Serve watches its launcher from the start, so a kill during its lock wait stops it."""
    env = {
        **clean_env(tmp_path),
        "LILBEE_MODELS_DIR": str(tmp_path / "models"),
        "LILBEE_NO_SPLASH": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    holder = acquire_server_lock(tmp_path / "data", timeout=1)
    assert holder is not None
    try:
        harness = subprocess.run(
            [
                sys.executable,
                "-c",
                _KILLS_THE_LAUNCHER_IN_STARTUP,
                _LAUNCHER_OF_A_REAL_SERVE,
                str(server_mod.free_port()),
                str(tmp_path / "logs" / "server-fault.log"),
            ],
            env=env,
            capture_output=True,
            encoding="utf-8",
            timeout=180,
            check=False,
        )
    finally:
        holder.release()
    serve_log = tmp_path / "data" / "logs" / "launcher-serve.log"
    output = serve_log.read_text(encoding="utf-8") if serve_log.exists() else ""

    assert harness.returncode == 0, harness.stderr
    ended = json.loads(harness.stdout)
    assert ended["status"] == 128 + signal.SIGTERM, output
    assert ended["seconds"] < SERVER_LOCK_TIMEOUT / 2, output
    assert "force quit" not in output


def test_stop_waits_a_bounded_time_for_the_terminate_to_work(monkeypatch) -> None:
    """The first wait carries the terminate grace, so a server that ignores SIGTERM is killed."""
    monkeypatch.setattr(sys, "platform", "linux")
    proc = mock.MagicMock()
    proc.poll.return_value = None
    server_mod.stop_spawned_server(proc)
    proc.terminate.assert_called_once()
    proc.wait.assert_called_once_with(timeout=server_mod._TERMINATE_GRACE_S)
    proc.kill.assert_not_called()


def test_stop_bounds_both_waits_when_the_server_ignores_terminate(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    proc = mock.MagicMock()
    proc.poll.return_value = None
    proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="x", timeout=1), None]
    server_mod.stop_spawned_server(proc)
    assert proc.wait.call_args_list == [
        mock.call(timeout=server_mod._TERMINATE_GRACE_S),
        mock.call(timeout=server_mod._KILL_GRACE_S),
    ]


def test_windows_stop_waits_a_bounded_time_for_ctrl_break(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(signal, "CTRL_BREAK_EVENT", _CTRL_BREAK, raising=False)
    proc = mock.MagicMock()
    proc.poll.return_value = None
    server_mod.stop_spawned_server(proc)
    proc.wait.assert_called_once_with(timeout=server_mod._TERMINATE_GRACE_S)
