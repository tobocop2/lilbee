"""The terminal that the end-to-end driver types into and reads: one interface, two backends."""

from __future__ import annotations

import sys
import time
from abc import ABC, abstractmethod
from enum import StrEnum
from pathlib import Path

KEY_PAUSE = 0.2
POLL_PAUSE = 0.25
SETTLE_PAUSE = 0.5
LITERAL_PREFIX = "literal:"
TUI_TERM = "xterm-256color"
NO_COLOR = "NO_COLOR"
WINDOWS_PLATFORM = "win32"
SOCKET_NAME_CHARS = 24

CSI = b"\x1b["
ESCAPE_KEY = "Escape"
# The keyboard-protocol form of Escape: it stays Escape when the next key is read with it.
SEPARATE_ESCAPE = LITERAL_PREFIX + (CSI + b"27u").decode("ascii")
KEYS: dict[str, bytes] = {
    "Enter": b"\r",
    ESCAPE_KEY: b"\x1b",
    "Tab": b"\t",
    "BTab": CSI + b"Z",
    "BSpace": b"\x7f",
    "Space": b" ",
    "Up": CSI + b"A",
    "Down": CSI + b"B",
    "Right": CSI + b"C",
    "Left": CSI + b"D",
    "Home": CSI + b"1~",
    "End": CSI + b"4~",
    "PageUp": CSI + b"5~",
    "PageDown": CSI + b"6~",
    **{f"F{n}": b"\x1bO" + bytes([0x4F + n]) for n in range(1, 5)},
    **{
        f"F{n}": CSI + f"{code}~".encode("ascii")
        for n, code in zip(range(5, 13), (15, 17, 18, 19, 20, 21, 23, 24), strict=True)
    },
    **{f"C-{chr(0x60 + n)}": bytes([n]) for n in range(1, 27)},
}


class TerminalKind(StrEnum):
    """The two backends; the value is what cell.json records."""

    TMUX = "tmux"
    PTY = "pty"


class StepFailure(AssertionError):
    """A step whose result broke an expectation; the message names the evidence folder."""


def key_bytes(key: str) -> bytes:
    """The bytes that the program reads for one key; a name outside the key table is an error."""
    if key.startswith(LITERAL_PREFIX):
        return key[len(LITERAL_PREFIX) :].encode("utf-8")
    if key in KEYS:
        return KEYS[key]
    if len(key) == 1 and key.isprintable():
        return key.encode("utf-8")
    raise StepFailure(f"{key!r} is not a key name of the terminal key table")


def terminal_kind() -> TerminalKind:
    """The backend of this machine: the Windows console, or tmux everywhere else."""
    return TerminalKind.PTY if sys.platform == WINDOWS_PLATFORM else TerminalKind.TMUX


def runs_windows_cells() -> bool:
    """True when this machine can run the cells of a Windows host."""
    return sys.platform == WINDOWS_PLATFORM


class Terminal(ABC):
    """A program in a terminal of a given size, typed into and read as screen text."""

    kind: TerminalKind

    def __init__(
        self, executable: Path, env: dict[str, str], name: str, cwd: Path | None = None
    ) -> None:
        self._executable = executable
        self._env = env
        self._name = name
        self._cwd = cwd

    @abstractmethod
    def start(self, size: tuple[int, int], argv: tuple[str, ...] = ()) -> None:
        """Run the executable with `argv` in a new terminal of (columns, rows)."""

    def send(self, keys: tuple[str, ...]) -> None:
        """Type each key of the key table, or a `literal:` text, with a pause after each."""
        for position, key in enumerate(keys, 1):
            # A bare Escape byte joins the bytes of a key that follows it into another key.
            followed = key == ESCAPE_KEY and position < len(keys)
            self._type(SEPARATE_ESCAPE if followed else key)
            time.sleep(KEY_PAUSE)

    @abstractmethod
    def _type(self, key: str) -> None:
        """Write one key of the key table, or a `literal:` text, to the program."""

    @abstractmethod
    def screen(self) -> str:
        """The visible rows, each without trailing spaces, with trailing blank rows dropped."""

    @abstractmethod
    def has_exited(self, timeout: float) -> bool:
        """True once the program has ended, within the timeout."""

    @abstractmethod
    def exit_status(self) -> int:
        """The exit status of the ended program (128 plus the signal number for a signal)."""

    @abstractmethod
    def quit(self) -> None:
        """End the program and its child processes and release the terminal; safe to repeat."""

    def settled_screen(self, timeout: float) -> str:
        """The screen once two captures half a second apart are equal."""
        deadline = time.monotonic() + timeout
        last = self.screen()
        while time.monotonic() < deadline:
            time.sleep(SETTLE_PAUSE)
            current = self.screen()
            if current == last:
                return current
            last = current
        raise StepFailure(f"the screen did not settle within {timeout:g} s:\n{last}")

    def wait_gone(self, text: str, timeout: float) -> None:
        """Return once `text` is off the screen, as a notice is after its time."""
        deadline = time.monotonic() + timeout
        screen = self.screen()
        while text in screen:
            if time.monotonic() >= deadline:
                raise StepFailure(f"{text!r} is still on the screen after {timeout:g} s:\n{screen}")
            time.sleep(POLL_PAUSE)
            screen = self.screen()

    def wait_for(self, text: str, timeout: float, seen: int = 0) -> str:
        """The first settled screen that shows `text` more than `seen` times."""
        deadline = time.monotonic() + timeout
        screen = self.screen()
        while True:
            if screen.count(text) > seen:
                screen = self.settled_screen(max(deadline - time.monotonic(), 2 * SETTLE_PAUSE))
                if screen.count(text) > seen:
                    return screen
            if time.monotonic() >= deadline:
                raise StepFailure(f"{text!r} is not on the screen after {timeout:g} s:\n{screen}")
            time.sleep(POLL_PAUSE)
            screen = self.screen()


def open_terminal(
    executable: Path, env: dict[str, str], name: str, cwd: Path | None = None
) -> Terminal:
    """A terminal of the backend that this machine runs, started in `cwd` when given."""
    if terminal_kind() == TerminalKind.PTY:
        from tests.e2e.pty_terminal import PtyTerminal

        return PtyTerminal(executable, env, name, cwd)
    from tests.e2e.tmux_terminal import TmuxTerminal

    return TmuxTerminal(executable, env, name, cwd)
