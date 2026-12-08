"""The terminal backend of Windows: a ConPTY console read through a screen model."""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from pathlib import Path

import pyte
from winpty import PtyProcess

from tests.e2e.terminal import (
    KEY_PAUSE,
    POLL_PAUSE,
    StepFailure,
    Terminal,
    TerminalKind,
    key_bytes,
)

LOG = logging.getLogger(__name__)
READ_SIZE = 65536
JOIN_TIMEOUT = 5.0


class ConsoleScreen(pyte.Screen):
    """A screen that takes the private form of the margins sequence as a no-op, not an error."""

    def set_margins(self, *args: int, private: bool = False) -> None:
        # CSI ? Pm r restores private modes; the model has no mode to restore.
        if not private:
            super().set_margins(*args)


class ConptyTerminal(Terminal):
    """One program in a ConPTY console; a reader thread feeds its output to a screen model."""

    kind = TerminalKind.CONPTY

    def __init__(self, executable: Path, env: dict[str, str], name: str) -> None:
        super().__init__(executable, env, name)
        self._process: PtyProcess | None = None
        self._screen: pyte.Screen | None = None
        self._lock = threading.Lock()
        self._reader: threading.Thread | None = None
        self._failure: Exception | None = None

    def start(self, size: tuple[int, int], argv: tuple[str, ...] = ()) -> None:
        columns, rows = size
        screen = ConsoleScreen(columns, rows)
        stream = pyte.Stream(screen)
        process = PtyProcess.spawn(
            [str(self._executable), *argv], env=self._env, dimensions=(rows, columns)
        )
        # A program that asks the terminal a question (cursor position) waits for the answer.
        screen.write_process_input = process.write
        self._screen = screen
        self._process = process
        self._reader = threading.Thread(target=self._read, args=(process, stream), daemon=True)
        self._reader.start()

    def _read(self, process: PtyProcess, stream: pyte.Stream) -> None:
        while True:
            try:
                data = process.read(READ_SIZE)
            except (EOFError, OSError):
                return
            try:
                with self._lock:
                    stream.feed(data)
            except Exception as error:  # the screen model rejected the output; the run must fail
                LOG.exception("the screen model failed on the program output")
                self._failure = error
                return

    @property
    def process(self) -> PtyProcess:
        """The process that runs the program."""
        if self._process is None:
            raise StepFailure("the TUI is not started")
        return self._process

    def send(self, keys: tuple[str, ...]) -> None:
        for key in keys:
            self.process.write(key_bytes(key).decode("utf-8"))
            time.sleep(KEY_PAUSE)

    def screen(self) -> str:
        if self._screen is None:
            raise StepFailure("the TUI is not started")
        if self._failure is not None:
            raise StepFailure(f"the screen model failed on the program output: {self._failure!r}")
        with self._lock:
            rows = [row.rstrip() for row in self._screen.display]
        while rows and not rows[-1]:
            rows.pop()
        return "\n".join(rows)

    def has_exited(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while self.process.isalive():
            if time.monotonic() >= deadline:
                return False
            time.sleep(POLL_PAUSE)
        return True

    def quit(self) -> None:
        process = self._process
        if process is None:
            return
        self._process = None
        if process.isalive():
            # The program may hold child processes; /T ends the whole tree.
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(process.pid)],
                capture_output=True,
                check=False,
            )
        process.close(force=True)
        if self._reader is not None:
            self._reader.join(JOIN_TIMEOUT)
