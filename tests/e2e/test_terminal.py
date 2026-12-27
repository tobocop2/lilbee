"""The contract of the two terminal backends: the same keys, screen text, exit and environment."""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from textual._xterm_parser import XTermParser
from textual.events import Key
from tools.qa.drivers import tui

from tests.e2e import pty_terminal as pty_module
from tests.e2e import terminal as terminal_module
from tests.e2e.driver import StepFailure, terminal_env
from tests.e2e.pty_terminal import PtyTerminal
from tests.e2e.terminal import (
    KEYS,
    Terminal,
    TerminalKind,
    key_bytes,
    open_terminal,
    terminal_kind,
)

STAND_IN = Path(__file__).with_name("keyecho.py")
WINDOWS = sys.platform == "win32"
SCENARIO_ENV = {"E2E_SCENARIO_VAR": "x", "NO_COLOR": "1"}


@pytest.fixture(params=[TerminalKind.TMUX, TerminalKind.PTY])
def make_terminal(request: pytest.FixtureRequest) -> Iterator[Any]:
    """Opens the stand-in in each backend; the pty backend runs over the real pty of the machine."""
    kind = request.param
    if kind == TerminalKind.TMUX:
        if WINDOWS or shutil.which("tmux") is None:
            pytest.skip("tmux is not available")
        module = importlib.import_module("tests.e2e.tmux_terminal")
        backend = module.TmuxTerminal
    else:
        backend = PtyTerminal
    opened: list[Terminal] = []

    def make(env: dict[str, str] | None = None) -> Terminal:
        terminal = backend(Path(sys.executable), terminal_env(Path("data"), env or {}), "contract")
        opened.append(terminal)
        return terminal

    yield make
    for terminal in opened:
        terminal.quit()


def _start_without_wait(terminal: Terminal, size: tuple[int, int] = (100, 30)) -> None:
    terminal.start(size, (str(STAND_IN),))


def _start(terminal: Terminal, size: tuple[int, int] = (100, 30)) -> str:
    _start_without_wait(terminal, size)
    return terminal.wait_for("scenario=", 30)


def test_a_terminal_starts_the_program_in_a_tty_of_the_given_size(make_terminal: Any) -> None:
    screen = _start(make_terminal(SCENARIO_ENV), (100, 30))
    assert "ready size=100x30 tty=True" in screen


def test_a_terminal_holds_the_allowlist_environment_and_never_no_color(
    make_terminal: Any,
) -> None:
    screen = _start(make_terminal(SCENARIO_ENV))
    assert "env no_color=False term=xterm-256color" in screen
    assert "scenario=x" in screen


@pytest.mark.parametrize(
    ("key", "code_point"),
    [
        ("Enter", "U+000D"),
        ("Tab", "U+0009"),
        ("Escape", "U+001B"),
        ("C-c", "U+0003"),
        ("C-a", "U+0001"),
        ("Space", "U+0020"),
        ("a", "U+0061"),
        ("literal:é", "U+00E9"),
    ],
)
def test_a_terminal_types_the_key_that_the_table_names(
    make_terminal: Any, key: str, code_point: str
) -> None:
    terminal = make_terminal()
    _start(terminal)
    terminal.send((key,))
    assert f"key {code_point}" in terminal.wait_for("key U+", 10)


def test_a_terminal_refuses_a_key_name_that_is_not_in_the_table(make_terminal: Any) -> None:
    terminal = make_terminal()
    _start(terminal)
    with pytest.raises(StepFailure, match="'Hyper-x' is not a key name"):
        terminal.send(("Hyper-x",))


def test_the_screen_has_no_trailing_spaces_and_no_trailing_blank_rows(make_terminal: Any) -> None:
    screen = _start(make_terminal(SCENARIO_ENV), (100, 30))
    rows = screen.split("\n")
    assert rows[0].startswith("ready size=100x30")
    assert all(row == row.rstrip() for row in rows)
    assert rows[-1] != ""
    assert len(rows) < 30


def test_a_terminal_keeps_reading_after_the_private_margins_sequence(make_terminal: Any) -> None:
    program = "import sys, time; sys.stdout.write('\\x1b[?1036r\\x1b[2;4rafter\\n'); time.sleep(30)"
    terminal = make_terminal()
    terminal.start((100, 30), ("-c", program))
    assert "after" in terminal.wait_for("after", 15)


def test_a_screen_model_error_fails_the_wait_and_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def refuse(self: Any, data: str) -> None:
        raise RuntimeError("model broke")

    monkeypatch.setattr(tui.ConsoleScreen, "draw", refuse)
    terminal = PtyTerminal(Path(sys.executable), terminal_env(Path("data"), {}), "contract")
    try:
        with caplog.at_level("ERROR", logger=tui.LOG.name):
            _start_without_wait(terminal)
            with pytest.raises(StepFailure, match=r"screen model failed.*model broke"):
                terminal.wait_for("scenario=", 10)
        assert "the screen model failed on the program output" in caplog.text
    finally:
        terminal.quit()


def test_the_console_screen_ignores_the_private_margins_and_keeps_the_plain_ones() -> None:
    screen = tui.ConsoleScreen(80, 24, lambda text: None)
    stream = tui.pyte.Stream(screen)
    stream.feed("\x1b[2;4r")
    assert screen.margins is not None
    assert (screen.margins.top, screen.margins.bottom) == (1, 3)
    stream.feed("\x1b[?1036r")
    stream.feed("\x1b[?5;9r")
    assert screen.margins is not None
    assert (screen.margins.top, screen.margins.bottom) == (1, 3)


@pytest.mark.skipif(WINDOWS, reason="the program reads the reply in raw mode of a POSIX tty")
def test_the_pty_backend_answers_a_cursor_position_query_of_the_program() -> None:
    program = (
        "import sys, time, tty\n"
        "tty.setraw(0)\n"
        "sys.stdout.write('\\x1b[6n')\n"
        "sys.stdout.flush()\n"
        "reply = sys.stdin.read(6)\n"
        "sys.stdout.write('reply=' + ascii(reply) + '\\r\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(30)\n"
    )
    terminal = PtyTerminal(Path(sys.executable), terminal_env(Path("data"), {}), "contract")
    try:
        terminal.start((100, 30), ("-c", program))
        assert "reply='\\x1b[1;1R'" in terminal.wait_for("reply=", 15)
    finally:
        terminal.quit()


@pytest.mark.skipif(WINDOWS, reason="the program is a shell script")
def test_the_pty_backend_starts_the_program_in_the_start_folder(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    printer = tmp_path / "print-cwd"
    printer.write_text("#!/bin/sh\necho CWD=$(pwd -P)\nexec cat\n", encoding="utf-8")
    printer.chmod(0o755)
    terminal = PtyTerminal(printer, terminal_env(data, {}), "cwd", data)
    try:
        terminal.start((300, 60))
        screen = terminal.wait_for(f"CWD={data.resolve()}", 10)
    finally:
        terminal.quit()
    assert f"CWD={data.resolve()}" in screen


@pytest.mark.skipif(WINDOWS or shutil.which("tmux") is None, reason="needs tmux and a shell")
def test_the_terminal_of_this_machine_starts_the_program_in_the_start_folder(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    printer = tmp_path / "print-cwd"
    printer.write_text("#!/bin/sh\necho CWD=$(pwd -P)\nexec cat\n", encoding="utf-8")
    printer.chmod(0o755)
    terminal = open_terminal(printer, terminal_env(data, {}), "opencwd", data)
    try:
        terminal.start((300, 60))
        screen = terminal.wait_for(f"CWD={data.resolve()}", 10)
    finally:
        terminal.quit()
    assert f"CWD={data.resolve()}" in screen


def test_the_end_of_a_process_tree_runs_taskkill_with_the_tree_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def record(command: list[str], **_: Any) -> subprocess.CompletedProcess[bytes]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(tui.subprocess, "run", record)
    tui.end_process_tree(4321)
    assert calls == [["taskkill", "/T", "/F", "/PID", "4321"]]


def test_a_terminal_reports_the_exit_of_the_program(make_terminal: Any) -> None:
    terminal = make_terminal()
    _start(terminal)
    assert terminal.has_exited(0.5) is False
    terminal.send(("literal:Q",))
    assert terminal.has_exited(15) is True


def test_a_wait_names_the_screen_when_the_text_never_shows(make_terminal: Any) -> None:
    terminal = make_terminal()
    _start(terminal)
    with pytest.raises(StepFailure, match="'absent' is not on the screen after 1 s"):
        terminal.wait_for("absent", 1)


def test_quit_can_run_twice(make_terminal: Any) -> None:
    terminal = make_terminal()
    _start(terminal)
    terminal.quit()
    terminal.quit()


def test_quit_ends_the_program_of_the_pty_backend() -> None:
    terminal = PtyTerminal(Path(sys.executable), terminal_env(Path("data"), {}), "contract")
    _start(terminal)
    session = terminal.session
    assert session.is_alive() is True
    terminal.quit()
    assert session.is_alive() is False


@pytest.mark.parametrize(
    ("following", "key_name"),
    [("]", "right_square_bracket"), ("m", "m"), ("C-t", "ctrl+t"), ("literal:/", "slash")],
)
def test_an_escape_and_the_key_after_it_stay_two_keys_in_one_read(
    monkeypatch: pytest.MonkeyPatch, following: str, key_name: str
) -> None:
    typed: list[str] = []
    session = SimpleNamespace(send=typed.append)
    monkeypatch.setattr(pty_module, "TuiSession", lambda *args, **kwargs: session)
    terminal = PtyTerminal(Path("lilbee"), {}, "joined")
    terminal.start((100, 30))
    terminal.send(("Escape", following))
    parser = XTermParser()
    read = [*parser.feed("".join(typed)), *parser.feed("")]
    assert [event.key for event in read if isinstance(event, Key)] == ["escape", key_name]


def test_an_escape_that_ends_a_step_is_the_escape_byte(monkeypatch: pytest.MonkeyPatch) -> None:
    typed: list[str] = []
    session = SimpleNamespace(send=typed.append)
    monkeypatch.setattr(pty_module, "TuiSession", lambda *args, **kwargs: session)
    terminal = PtyTerminal(Path("lilbee"), {}, "alone")
    terminal.start((100, 30))
    terminal.send(("m", "Escape"))
    assert typed == ["m", "\x1b"]


def test_a_program_reads_an_escape_before_a_key_in_its_protocol_form(make_terminal: Any) -> None:
    terminal = make_terminal()
    _start(terminal)
    terminal.send(("Escape", "a"))
    screen = terminal.wait_for("key U+0061", 10)
    read = [line.split()[1] for line in screen.split("\n") if line.startswith("key U+")]
    assert read == ["U+001B", "U+005B", "U+0032", "U+0037", "U+0075", "U+0061"]


def test_a_wait_for_a_text_to_leave_ends_once_it_is_off_the_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    screens = iter(["a notice", "a notice", ""])
    terminal = PtyTerminal(Path("lilbee"), {}, "gone")
    monkeypatch.setattr(terminal, "screen", lambda: next(screens))
    terminal.wait_gone("notice", 10)
    assert next(screens, None) is None


def test_a_text_that_stays_on_the_screen_fails_the_wait_for_it_to_leave(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = PtyTerminal(Path("lilbee"), {}, "stays")
    monkeypatch.setattr(terminal, "screen", lambda: "a notice")
    with pytest.raises(StepFailure, match=r"'notice' is still on the screen after 0\.5 s"):
        terminal.wait_gone("notice", 0.5)


@pytest.mark.parametrize("status", [0, 3])
def test_a_terminal_reports_the_exit_status_of_the_program(make_terminal: Any, status: int) -> None:
    terminal = make_terminal()
    terminal.start((100, 30), ("-c", f"input(); raise SystemExit({status})"))
    terminal.send(("Enter",))
    assert terminal.has_exited(15) is True
    assert terminal.exit_status() == status


@pytest.mark.skipif(WINDOWS, reason="Windows has no signal that ends a program")
def test_the_pty_backend_reports_a_signal_as_128_plus_its_number() -> None:
    terminal = PtyTerminal(Path(sys.executable), terminal_env(Path("data"), {}), "signal")
    try:
        terminal.start((100, 30), ("-c", "import os; os.kill(os.getpid(), 9)"))
        assert terminal.has_exited(15) is True
        assert terminal.exit_status() == 137
    finally:
        terminal.quit()


def test_a_running_program_of_the_pty_backend_has_no_exit_status() -> None:
    terminal = PtyTerminal(Path(sys.executable), terminal_env(Path("data"), {}), "running")
    try:
        _start(terminal)
        with pytest.raises(StepFailure, match="the program has no exit status"):
            terminal.exit_status()
    finally:
        terminal.quit()


def test_the_backend_values_are_what_cell_json_records() -> None:
    assert [kind.value for kind in TerminalKind] == ["tmux", "pty"]


def test_the_key_table_holds_the_bytes_of_each_key_name() -> None:
    assert KEYS["Enter"] == b"\r"
    assert KEYS["BSpace"] == b"\x7f"
    assert KEYS["BTab"] == b"\x1b[Z"
    assert KEYS["Up"] == b"\x1b[A"
    assert KEYS["Down"] == b"\x1b[B"
    assert KEYS["Right"] == b"\x1b[C"
    assert KEYS["Left"] == b"\x1b[D"
    assert KEYS["Home"] == b"\x1b[1~"
    assert KEYS["End"] == b"\x1b[4~"
    assert KEYS["PageUp"] == b"\x1b[5~"
    assert KEYS["PageDown"] == b"\x1b[6~"
    assert KEYS["F1"] == b"\x1bOP"
    assert KEYS["F4"] == b"\x1bOS"
    assert [KEYS[f"F{n}"] for n in range(5, 13)] == [
        b"\x1b[15~",
        b"\x1b[17~",
        b"\x1b[18~",
        b"\x1b[19~",
        b"\x1b[20~",
        b"\x1b[21~",
        b"\x1b[23~",
        b"\x1b[24~",
    ]
    assert KEYS["C-a"] == b"\x01"
    assert KEYS["C-z"] == b"\x1a"
    assert len(KEYS) == 6 + 4 + 4 + 12 + 26


def test_a_printable_character_and_literal_text_are_their_own_bytes() -> None:
    assert key_bytes("3") == b"3"
    assert key_bytes("literal:é x") == "é x".encode()


def test_a_key_name_outside_the_table_is_an_error_and_never_typed_as_text() -> None:
    for name in ("Hyper-x", "enter", "F13", ""):
        with pytest.raises(StepFailure, match="is not a key name"):
            key_bytes(name)


def test_the_backend_follows_the_platform_of_the_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(terminal_module.sys, "platform", "win32")
    assert terminal_kind() == TerminalKind.PTY
    assert terminal_module.runs_windows_cells() is True
    monkeypatch.setattr(terminal_module.sys, "platform", "linux")
    assert terminal_kind() == TerminalKind.TMUX
    assert terminal_module.runs_windows_cells() is False


def test_a_windows_machine_opens_the_pty_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(terminal_module.sys, "platform", "win32")
    opened = open_terminal(Path("lilbee"), {"A": "b"}, "x")
    assert (opened.kind, type(opened).__name__) == (TerminalKind.PTY, "PtyTerminal")


@pytest.mark.skipif(WINDOWS, reason="the tmux backend is not installed on Windows")
def test_a_machine_that_is_not_windows_opens_the_tmux_backend(tmp_path: Path) -> None:
    opened = open_terminal(Path("lilbee"), {"A": "b"}, "x")
    assert (opened.kind, type(opened).__name__) == (TerminalKind.TMUX, "TmuxTerminal")
