"""The tmux backend of the terminal: its private server, its environment and its screen reads."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from tests.e2e import driver
from tests.e2e.driver import TUI_ENV_KEYS, StepFailure, terminal_env
from tests.e2e.scenarios import load_scenarios

pytest.importorskip("libtmux")
from tests.e2e import tmux_terminal
from tests.e2e.tmux_terminal import TmuxTerminal

needs_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
CAT = shutil.which("cat") or "cat"


def _terminal(tmp_path: Path, name: str, env: dict[str, str] | None = None) -> TmuxTerminal:
    return TmuxTerminal(Path(CAT), terminal_env(tmp_path, env or {}), name=name)


@needs_tmux
def test_the_terminal_reads_what_a_program_prints_and_sees_it_exit(tmp_path: Path) -> None:
    terminal = _terminal(tmp_path, "driver-cat")
    try:
        terminal.start((80, 24))
        terminal.send(("literal:hello e2e", "Enter"))
        screen = terminal.wait_for("hello e2e", 10)
        assert "hello e2e" in screen
        assert terminal.has_exited(0.5) is False
        terminal.send(("C-d",))
        assert terminal.has_exited(10) is True
    finally:
        terminal.quit()


@needs_tmux
def test_the_terminal_reports_the_exit_status_of_the_program(tmp_path: Path) -> None:
    program = tmp_path / "exit-with"
    program.write_text("#!/bin/sh\nread line\nexit 130\n", encoding="utf-8")
    program.chmod(0o755)
    terminal = TmuxTerminal(program, terminal_env(tmp_path, {}), name="driver-status")
    try:
        terminal.start((80, 24))
        assert terminal.has_exited(0.5) is False
        with pytest.raises(StepFailure, match="the program has no exit status"):
            terminal.exit_status()
        terminal.send(("Enter",))
        assert terminal.has_exited(10) is True
        assert terminal.exit_status() == 130
    finally:
        terminal.quit()


class _UnreapedServer:
    """A tmux server that knows the exit status of a dead pane only after a SIGCHLD."""

    def __init__(self) -> None:
        self.reaped = False

    def has_session(self, name: str) -> bool:
        return True

    def cmd(self, *args: str) -> SimpleNamespace:
        if args[-1] == "#{pid}":
            return SimpleNamespace(stdout=[str(os.getpid())])
        return SimpleNamespace(stdout=["1 130" if self.reaped else "1 "])


@needs_tmux
def test_the_terminal_gets_the_exit_status_that_the_server_lost(tmp_path: Path) -> None:
    server = _UnreapedServer()
    terminal = _terminal(tmp_path, "driver-lost")
    terminal._server = server
    terminal._pane = SimpleNamespace(pane_id="%0")

    def reap(signum: int, frame: object) -> None:
        server.reaped = True

    previous = signal.signal(signal.SIGCHLD, reap)
    try:
        assert terminal.exit_status() == 130
    finally:
        signal.signal(signal.SIGCHLD, previous)


@needs_tmux
def test_the_terminal_wait_fails_with_the_screen_when_the_text_never_shows(
    tmp_path: Path,
) -> None:
    terminal = _terminal(tmp_path, "driver-wait")
    try:
        terminal.start((80, 24))
        terminal.send(("literal:present",))
        with pytest.raises(StepFailure, match="'absent' is not on the screen after 1 s"):
            terminal.wait_for("absent", 1)
    finally:
        terminal.quit()


@needs_tmux
def test_the_pane_environment_is_the_allowlist_whatever_the_parent_holds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("E2E_SECRET_TOKEN", "hunter2")
    printer = tmp_path / "print-env"
    printer.write_text("#!/bin/sh\nenv\nexec cat\n", encoding="utf-8")
    printer.chmod(0o755)
    terminal = TmuxTerminal(printer, terminal_env(tmp_path, {"E2E_SCENARIO_VAR": "x"}), "env")
    try:
        terminal.start((300, 60))
        screen = terminal.wait_for("LILBEE_DATA=", 10)
    finally:
        terminal.quit()
    names = set(re.findall(r"^([A-Za-z_]\w*)=", screen, flags=re.MULTILINE))
    assert {"LILBEE_DATA", "TERM", "E2E_SCENARIO_VAR"} <= names
    assert "NO_COLOR" not in names
    assert "E2E_SECRET_TOKEN" not in names
    shell_added = {"PWD", "OLDPWD", "SHLVL", "_"}
    assert names <= {*TUI_ENV_KEYS, "LILBEE_DATA", "TERM", "E2E_SCENARIO_VAR", *shell_added}


def test_two_runs_of_one_scenario_get_their_own_tmux_socket(tmp_path: Path) -> None:
    first = _terminal(tmp_path, "same")
    second = _terminal(tmp_path, "same")
    assert first._server.socket_name != second._server.socket_name


def test_the_tmux_socket_path_of_every_scenario_fits_in_107_bytes(tmp_path: Path) -> None:
    folder = "/tmp/tmux-1000/"
    scenarios = load_scenarios()
    assert scenarios
    for scenario in scenarios:
        name = driver.scenario_folder_name(scenario)
        socket = _terminal(tmp_path, name)._server.socket_name
        assert len(folder + str(socket)) <= 107, scenario.id


@needs_tmux
def test_two_runs_of_one_scenario_can_hold_a_terminal_at_once(tmp_path: Path) -> None:
    first = _terminal(tmp_path, "same")
    second = _terminal(tmp_path, "same")
    try:
        first.start((80, 24))
        second.start((80, 24))
        assert first.has_exited(0.5) is False
        assert second.has_exited(0.5) is False
    finally:
        first.quit()
        second.quit()


@needs_tmux
def test_the_pane_starts_in_the_data_folder_so_a_relative_data_dir_lands_there(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    printer = tmp_path / "print-cwd"
    printer.write_text("#!/bin/sh\necho CWD=$(pwd -P)\nexec cat\n", encoding="utf-8")
    printer.chmod(0o755)
    terminal = TmuxTerminal(printer, terminal_env(data, {}), "cwd", data)
    try:
        terminal.start((300, 60))
        screen = terminal.wait_for(f"CWD={data.resolve()}", 10)
    finally:
        terminal.quit()
    assert f"CWD={data.resolve()}" in screen


@needs_tmux
@pytest.mark.parametrize(
    ("on_hangup", "wait"),
    [("trap 'sleep 1; exit 0' HUP", 30.0), ("trap '' HUP", 1.0)],
    ids=["ends after a second", "ignores the hangup"],
)
def test_quit_returns_after_the_program_is_gone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, on_hangup: str, wait: float
) -> None:
    monkeypatch.setattr(tmux_terminal, "QUIT_WAIT", wait)
    program = tmp_path / "slow-to-end"
    # The loop ends by itself after a minute, so a failed run leaves no program behind.
    loop = 'i=0\nwhile [ "$i" -lt 600 ]; do sleep 0.1; i=$((i+1)); done'
    program.write_text(f"#!/bin/sh\n{on_hangup}\necho PID=$$.\n{loop}\n", encoding="utf-8")
    program.chmod(0o755)
    terminal = TmuxTerminal(program, terminal_env(tmp_path, {}), name="driver-quit")
    try:
        terminal.start((80, 24))
        screen = terminal.wait_for("PID=", 10)
        pid = int(re.search(r"PID=(\d+)\.", screen).group(1))  # type: ignore[union-attr]
    finally:
        terminal.quit()
    # The new parent of the program reaps it in its own time.
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


def test_the_wait_for_a_program_ends_when_it_outlives_the_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never_ends(self: psutil.Process, timeout: float) -> None:
        raise psutil.TimeoutExpired(timeout, self.pid)

    monkeypatch.setattr(psutil.Process, "wait", never_ends)
    program = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        with pytest.raises(StepFailure, match="still runs after it was killed"):
            tmux_terminal._end_of(program.pid)
    finally:
        program.kill()
        program.wait()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows keeps no unreaped process")
def test_the_wait_for_a_program_counts_an_unreaped_one_as_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tmux_terminal, "QUIT_WAIT", 0.5)
    # The parent never reaps its child, and the child is not a child of this process.
    fork = (
        "import os, time\n"
        "child = os.fork()\n"
        "if child == 0:\n"
        "    os._exit(0)\n"
        "print(child, flush=True)\n"
        "time.sleep(60)\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", fork], stdout=subprocess.PIPE, encoding="utf-8"
    )
    try:
        assert parent.stdout is not None
        child = psutil.Process(int(parent.stdout.readline()))
        while child.status() != psutil.STATUS_ZOMBIE:
            time.sleep(0.01)
        tmux_terminal._end_of(child.pid)
        assert child.status() == psutil.STATUS_ZOMBIE
    finally:
        parent.kill()
        parent.communicate()


def test_the_wait_for_a_program_that_is_already_gone_returns() -> None:
    program = subprocess.Popen([sys.executable, "-c", ""])
    program.wait()
    tmux_terminal._end_of(program.pid)
    assert not psutil.pid_exists(program.pid)


def test_a_terminal_that_was_never_started_has_no_pane(tmp_path: Path) -> None:
    terminal = _terminal(tmp_path, "driver-none")
    with pytest.raises(StepFailure, match="not started"):
        terminal.screen()
