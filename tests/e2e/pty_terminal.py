"""The terminal backend of Windows: a TuiSession of the QA driver, typed into by key name."""

from __future__ import annotations

import time
from pathlib import Path

from tools.qa.drivers.tui import ScreenModelFailure, TuiSession

from tests.e2e.terminal import (
    KEY_PAUSE,
    POLL_PAUSE,
    StepFailure,
    Terminal,
    TerminalKind,
    key_bytes,
)


class PtyTerminal(Terminal):
    """One program in a pseudo-terminal; the session owns the pty and the screen model."""

    kind = TerminalKind.PTY

    def __init__(
        self, executable: Path, env: dict[str, str], name: str, cwd: Path | None = None
    ) -> None:
        super().__init__(executable, env, name, cwd)
        self._session: TuiSession | None = None

    def start(self, size: tuple[int, int], argv: tuple[str, ...] = ()) -> None:
        columns, rows = size
        self._session = TuiSession(
            [str(self._executable), *argv],
            cols=columns,
            rows=rows,
            env=self._env,
            cwd=self._cwd,
        )

    @property
    def session(self) -> TuiSession:
        """The session that runs the program."""
        if self._session is None:
            raise StepFailure("the TUI is not started")
        return self._session

    def send(self, keys: tuple[str, ...]) -> None:
        for key in keys:
            self.session.send(key_bytes(key).decode("utf-8"))
            time.sleep(KEY_PAUSE)

    def screen(self) -> str:
        try:
            return self.session.text()
        except ScreenModelFailure as failure:
            raise StepFailure(str(failure)) from failure

    def has_exited(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while self.session.is_alive():
            if time.monotonic() >= deadline:
                return False
            time.sleep(POLL_PAUSE)
        return True

    def exit_status(self) -> int:
        raise StepFailure("the exit status of a program is read on the tmux backend only")

    def quit(self) -> None:
        session = self._session
        if session is None:
            return
        self._session = None
        session.close()
