"""The real TUI in a terminal that behaves as xterm does for Meta keys (POSIX only)."""

from __future__ import annotations

import codecs
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import pyte
import pytest
from tools.qa.drivers.tui import ConsoleScreen

from conftest import clean_env
from tests._async_wait import poll_until
from tests._signals import child_preexec

fcntl = pytest.importorskip("fcntl", reason="Windows has no pty")
pty = pytest.importorskip("pty", reason="Windows has no pty")
termios = pytest.importorskip("termios", reason="Windows has no pty")

_MODE_SEQUENCE = re.compile(rb"\x1b\[\?1036([hlsr])")
_CTRL_P = b"\x10"
_ESCAPE = b"\x1b"
_REPLACEMENT_CHARACTER = "�"
# The signal handlers of the lilbee command, so that a SIGTERM leaves through run_tui's cleanup.
_CHILD = """
from lilbee.app.services import install_engine_lifecycle_hooks, mark_interactive_session
from lilbee.cli.tui import run_tui

install_engine_lifecycle_hooks()
mark_interactive_session()
run_tui()
"""
# Raw mode, so that the terminal does not echo the key between the two parts.
_WRITES_IN_TWO_PARTS = """
import os
import sys
import tty

tty.setraw(0)
for part in sys.argv[1:]:
    os.write(1, bytes.fromhex(part))
    os.read(0, 1)
"""
_STEP_TIMEOUT_S = 40.0
_PALETTE = "Search for commands"
_COLUMNS = 120
_ROWS = 40


class _XtermModel:
    """A pseudo terminal that holds metaSendsEscape as xterm does, by the ctlseqs table."""

    def __init__(self, argv: list[str], env: dict[str, str]) -> None:
        controller, terminal = pty.openpty()
        fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", _ROWS, _COLUMNS, 0, 0))
        self._controller = controller
        self._written: list[bytes] = []
        # The test answers no terminal query.
        self._screen = ConsoleScreen(_COLUMNS, _ROWS, lambda reply: None)
        self._stream = pyte.ByteStream(self._screen)
        self._fed = 0
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        self.child = subprocess.Popen(
            argv,
            env=env,
            stdin=terminal,
            stdout=terminal,
            stderr=terminal,
            start_new_session=True,
            preexec_fn=child_preexec(),
        )
        os.close(terminal)

    def _read(self) -> None:
        while True:
            try:
                chunk = os.read(self._controller, 65536)
            except OSError:  # Linux: the child closed the terminal
                return
            if not chunk:
                return
            self._written.append(chunk)

    def output(self) -> bytes:
        return b"".join(self._written)

    def text(self) -> str:
        """Decode the output; a last character that is not whole yet is left out."""
        return codecs.getincrementaldecoder("utf-8")("replace").decode(self.output())

    def meta_sends_escape(self) -> bool:
        """Replay the mode sequences the app wrote: set, reset, save and restore."""
        mode = False
        saved = False
        for match in _MODE_SEQUENCE.finditer(self.output()):
            op = match.group(1)
            if op == b"h":
                mode = True
            elif op == b"l":
                mode = False
            elif op == b"s":
                saved = mode
            else:
                mode = saved
        return mode

    def type_meta(self, key: bytes) -> bytes:
        """Type Meta+key as xterm sends it in the current mode; return the bytes sent."""
        sent = _ESCAPE + key if self.meta_sends_escape() else bytes([key[0] | 0x80])
        os.write(self._controller, sent)
        return sent

    def type(self, data: bytes) -> bytes:
        os.write(self._controller, data)
        return data

    def screen_text(self) -> str:
        """Feed the new output to the screen model and return what the screen shows."""
        output = self.output()
        self._stream.feed(output[self._fed :])
        self._fed = len(output)
        return "\n".join(self._screen.display)

    def palette_becomes(self, shown: bool) -> bool:
        """Return whether the command palette comes to be on the screen, or to leave it."""
        deadline = time.monotonic() + _STEP_TIMEOUT_S
        while time.monotonic() < deadline:
            if (_PALETTE in self.screen_text()) is shown:
                return True
            if self.child.poll() is not None:
                return False
            time.sleep(0.1)
        return False

    def palette_opens(self) -> bool:
        """Ctrl+P opens the command palette only while the input thread lives; close it again."""
        self.type(_CTRL_P)
        opened = self.palette_becomes(True)
        self.type(_ESCAPE)
        # The app ignores Ctrl+P while the palette is open.
        assert self.palette_becomes(False), "the command palette did not close"
        return opened

    def stop(self) -> None:
        if self.child.poll() is None:
            self.child.send_signal(signal.SIGTERM)
        try:
            self.child.wait(timeout=_STEP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
        self._reader.join(timeout=5)
        os.close(self._controller)


def _boot(tmp_path: Path) -> _XtermModel:
    env = clean_env(tmp_path)
    env["TERM"] = "xterm-256color"
    env["LANG"] = "C.UTF-8"
    argv = [sys.executable, "-c", _CHILD]
    terminal = _XtermModel(argv, env)
    # The first screen draws once the app runs; the palette answers once the input thread reads.
    deadline = time.monotonic() + _STEP_TIMEOUT_S * 2
    try:
        while not terminal.palette_opens():
            assert time.monotonic() < deadline, "the TUI never opened the command palette"
            assert terminal.child.poll() is None, "the TUI exited while starting"
    except BaseException:  # A failed start must not leave the app running.
        terminal.stop()
        raise
    return terminal


@pytest.mark.timeout(300)
def test_meta_keys_survive_in_xterm_model(tmp_path: Path) -> None:
    terminal = _boot(tmp_path)
    try:
        assert terminal.meta_sends_escape(), "the app did not ask for ESC-prefixed meta"
        sent: list[bytes] = []
        for send in (
            lambda: terminal.type_meta(b"a"),
            lambda: terminal.type_meta(b"\r"),
            lambda: terminal.type(_ESCAPE + b"a"),
            lambda: terminal.type("é日".encode()),
        ):
            data = send()
            sent.append(data)
            assert terminal.palette_opens(), f"the TUI stopped reading after {data!r}"
            assert terminal.child.poll() is None, f"the TUI exited after {data!r}"
        assert sent[:2] == [b"\x1ba", b"\x1b\r"]
        shown = terminal.text()
        assert "UnicodeDecodeError" not in shown
        assert _REPLACEMENT_CHARACTER not in shown
    finally:
        terminal.stop()
    modes = _MODE_SEQUENCE.findall(terminal.output())
    assert not terminal.meta_sends_escape(), f"the app left ESC-prefixed meta mode on: {modes}"
    assert terminal.child.returncode == 128 + signal.SIGTERM


@pytest.mark.parametrize(
    ("second", "shown"),
    [(b"\x80", "─"), (b"x", f"{_REPLACEMENT_CHARACTER}x")],
    ids=["whole", "broken"],
)
def test_only_a_broken_character_reads_as_one(second: bytes, shown: str) -> None:
    first = b"\xe2\x94"
    parts = [first.hex(), second.hex()]
    terminal = _XtermModel([sys.executable, "-c", _WRITES_IN_TWO_PARTS, *parts], dict(os.environ))
    try:
        assert poll_until(lambda: terminal.output() == first, _STEP_TIMEOUT_S)
        assert terminal.text() == ""
        terminal.type(b" ")
        assert poll_until(lambda: terminal.output() == first + second, _STEP_TIMEOUT_S)
        assert terminal.text() == shown
    finally:
        terminal.stop()
