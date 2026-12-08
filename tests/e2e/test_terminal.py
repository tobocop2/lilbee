"""The contract of the two terminal backends: the same keys, screen text, exit and environment."""

from __future__ import annotations

import codecs
import importlib
import os
import shutil
import signal
import subprocess
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.e2e import terminal as terminal_module
from tests.e2e.driver import StepFailure, terminal_env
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


class PosixPty:
    """A process in a POSIX pseudo-terminal with the calls of the Windows pty process."""

    def __init__(self, process: subprocess.Popen[bytes], master: int) -> None:
        self._process = process
        self._master = master
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.pid = process.pid

    @classmethod
    def spawn(cls, argv: list[str], env: dict[str, str], dimensions: tuple[int, int]) -> PosixPty:
        import fcntl
        import pty
        import struct
        import termios

        master, slave = pty.openpty()
        rows, columns = dimensions
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))
        process = subprocess.Popen(
            argv, env=env, stdin=slave, stdout=slave, stderr=slave, start_new_session=True
        )
        os.close(slave)
        return cls(process, master)

    def read(self, size: int) -> str:
        try:
            data = os.read(self._master, size)
        except OSError as error:
            raise EOFError from error
        if not data:
            raise EOFError
        return self._decoder.decode(data)

    def write(self, text: str) -> None:
        os.write(self._master, text.encode("utf-8"))

    def isalive(self) -> bool:
        return self._process.poll() is None

    def close(self, force: bool = False) -> None:
        if force and self.isalive():
            os.killpg(self.pid, signal.SIGKILL)
        self._process.wait()
        os.close(self._master)


def _end_the_tree(command: list[str], **_: Any) -> subprocess.CompletedProcess[bytes]:
    os.killpg(int(command[-1]), signal.SIGKILL)
    return subprocess.CompletedProcess(command, 0)


@pytest.fixture
def conpty_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The ConPTY backend module; off Windows it runs over a POSIX pty."""
    if not WINDOWS:
        monkeypatch.setitem(sys.modules, "winpty", types.SimpleNamespace(PtyProcess=PosixPty))
        sys.modules.pop("tests.e2e.conpty_terminal", None)
    module = importlib.import_module("tests.e2e.conpty_terminal")
    if not WINDOWS:
        monkeypatch.setattr(module.subprocess, "run", _end_the_tree)
    return module


@pytest.fixture(params=[TerminalKind.TMUX, TerminalKind.CONPTY])
def make_terminal(request: pytest.FixtureRequest) -> Iterator[Any]:
    """Opens the stand-in in each backend; off Windows the ConPTY backend runs over a POSIX pty."""
    kind = request.param
    if kind == TerminalKind.TMUX:
        if WINDOWS or shutil.which("tmux") is None:
            pytest.skip("tmux is not available")
        module = importlib.import_module("tests.e2e.tmux_terminal")
        backend = module.TmuxTerminal
    else:
        module = request.getfixturevalue("conpty_module")
        backend = module.ConptyTerminal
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
    conpty_module: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def refuse(self: Any, data: str) -> None:
        raise RuntimeError("model broke")

    monkeypatch.setattr(conpty_module.ConsoleScreen, "draw", refuse)
    terminal = conpty_module.ConptyTerminal(
        Path(sys.executable), terminal_env(Path("data"), {}), "contract"
    )
    try:
        with caplog.at_level("ERROR", logger=conpty_module.LOG.name):
            _start_without_wait(terminal)
            with pytest.raises(StepFailure, match=r"screen model failed.*model broke"):
                terminal.wait_for("scenario=", 10)
        assert "the screen model failed on the program output" in caplog.text
    finally:
        terminal.quit()


def test_the_console_screen_ignores_the_private_margins_and_keeps_the_plain_ones(
    conpty_module: Any,
) -> None:
    screen = conpty_module.ConsoleScreen(80, 24)
    stream = conpty_module.pyte.Stream(screen)
    stream.feed("\x1b[2;4r")
    assert screen.margins is not None
    assert (screen.margins.top, screen.margins.bottom) == (1, 3)
    stream.feed("\x1b[?1036r")
    stream.feed("\x1b[?5;9r")
    assert screen.margins is not None
    assert (screen.margins.top, screen.margins.bottom) == (1, 3)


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


def test_quit_ends_the_program_and_can_run_twice(make_terminal: Any) -> None:
    terminal = make_terminal()
    _start(terminal)
    terminal.quit()
    terminal.quit()


def test_the_key_table_holds_the_bytes_of_each_key_name() -> None:
    assert KEYS["Enter"] == b"\r"
    assert KEYS["BSpace"] == b"\x7f"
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
    assert len(KEYS) == 5 + 4 + 4 + 12 + 26


def test_a_printable_character_and_literal_text_are_their_own_bytes() -> None:
    assert key_bytes("3") == b"3"
    assert key_bytes("literal:é x") == "é x".encode()


def test_a_key_name_outside_the_table_is_an_error_and_never_typed_as_text() -> None:
    for name in ("Hyper-x", "enter", "F13", ""):
        with pytest.raises(StepFailure, match="is not a key name"):
            key_bytes(name)


def test_the_backend_follows_the_platform_of_the_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(terminal_module.sys, "platform", "win32")
    assert terminal_kind() == TerminalKind.CONPTY
    assert terminal_module.runs_windows_cells() is True
    monkeypatch.setattr(terminal_module.sys, "platform", "linux")
    assert terminal_kind() == TerminalKind.TMUX
    assert terminal_module.runs_windows_cells() is False


def test_a_windows_machine_opens_the_conpty_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    if not WINDOWS:
        monkeypatch.setitem(sys.modules, "winpty", types.SimpleNamespace(PtyProcess=PosixPty))
        sys.modules.pop("tests.e2e.conpty_terminal", None)
    monkeypatch.setattr(terminal_module.sys, "platform", "win32")
    opened = open_terminal(Path("lilbee"), {"A": "b"}, "x")
    assert (opened.kind, type(opened).__name__) == (TerminalKind.CONPTY, "ConptyTerminal")


@pytest.mark.skipif(WINDOWS, reason="the tmux backend is not installed on Windows")
def test_a_machine_that_is_not_windows_opens_the_tmux_backend(tmp_path: Path) -> None:
    opened = open_terminal(Path("lilbee"), {"A": "b"}, "x")
    assert (opened.kind, type(opened).__name__) == (TerminalKind.TMUX, "TmuxTerminal")
