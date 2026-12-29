"""The terminal backend of macOS and Linux: a private tmux server read through libtmux."""

from __future__ import annotations

import contextlib
import os
import shlex
import signal
import time
import uuid
from pathlib import Path

import libtmux
import psutil

from tests.e2e.terminal import (
    LITERAL_PREFIX,
    POLL_PAUSE,
    SOCKET_NAME_CHARS,
    StepFailure,
    Terminal,
    TerminalKind,
    key_bytes,
)

SESSION = "e2e"
STATUS_WAIT = 2.0
QUIT_WAIT = 30.0


class TmuxTerminal(Terminal):
    """One program in a private tmux server."""

    kind = TerminalKind.TMUX

    def __init__(
        self, executable: Path, env: dict[str, str], name: str, cwd: Path | None = None
    ) -> None:
        super().__init__(executable, env, name, cwd)
        # A socket path holds at most 107 bytes, and a mixed cell id is longer than that.
        short = name[:SOCKET_NAME_CHARS]
        self._server = libtmux.Server(socket_name=f"lilbee-e2e-{short}-{uuid.uuid4().hex[:12]}")
        self._pane: libtmux.Pane | None = None

    def start(self, size: tuple[int, int], argv: tuple[str, ...] = ()) -> None:
        assigns = [f"{key}={value}" for key, value in self._env.items()]
        # `env -i` drops what the tmux server inherited from this process, so the allowlist
        # in `self._env` is the whole environment of the pane (NO_COLOR crashes the TUI, #2084).
        command = shlex.join(["env", "-i", *assigns, str(self._executable), *argv])
        session = self._server.new_session(
            session_name=SESSION,
            window_command=command,
            x=size[0],
            y=size[1],
            kill_session=True,
            attach=False,
            start_directory=str(self._cwd) if self._cwd is not None else None,
        )
        self._pane = session.active_window.active_pane
        # A dead pane stays on the screen, so that its exit status can be read.
        self._server.cmd("set-option", "-g", "remain-on-exit", "on")

    def _pane_state(self) -> list[str]:
        """The dead flag and the exit status of the pane; empty once the session is gone."""
        if not self._server.has_session(SESSION):
            return []
        pane_id = self.pane.pane_id or ""
        shown = self._server.cmd(
            "display-message", "-p", "-t", pane_id, "#{pane_dead} #{pane_dead_status}"
        )
        return shown.stdout[0].split(" ") if shown.stdout else []

    def _signal_child_exit(self) -> None:
        """Send SIGCHLD to the server: tmux before 3.6 can lose it and never reap the pane."""
        shown = self._server.cmd("display-message", "-p", "#{pid}")
        if shown.stdout:
            os.kill(int(shown.stdout[0]), signal.SIGCHLD)

    @property
    def pane(self) -> libtmux.Pane:
        """The pane that runs the program."""
        if self._pane is None:
            raise StepFailure("the TUI is not started")
        return self._pane

    def _type(self, key: str) -> None:
        key_bytes(key)
        if key.startswith(LITERAL_PREFIX):
            self.pane.send_keys(key[len(LITERAL_PREFIX) :], enter=False, literal=True)
        else:
            self.pane.send_keys(key, enter=False)

    def screen(self) -> str:
        return "\n".join(self.pane.capture_pane())

    def has_exited(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while self._pane_state()[:1] == ["0"]:
            if time.monotonic() >= deadline:
                return False
            time.sleep(POLL_PAUSE)
        return True

    def exit_status(self) -> int:
        deadline = time.monotonic() + STATUS_WAIT
        state = self._pane_state()
        while len(state) != 2 or not state[1].isdigit():
            if time.monotonic() >= deadline:
                raise StepFailure(f"the program has no exit status (pane state {state!r})")
            self._signal_child_exit()
            time.sleep(POLL_PAUSE)
            state = self._pane_state()
        return int(state[1])

    def _running_pid(self) -> int | None:
        """The process of the pane while it runs; None once it ended or before a start."""
        if self._pane is None or self._pane_state()[:1] != ["0"]:
            return None
        pane_id = self.pane.pane_id or ""
        shown = self._server.cmd("display-message", "-p", "-t", pane_id, "#{pane_pid}")
        return int(shown.stdout[0])

    def quit(self) -> None:
        if not self._server.is_alive():
            return
        running = self._running_pid()
        self._server.kill()
        # The program gets a hangup and ends on its own time, after the server is gone.
        if running is not None:
            _end_of(running)


def _end_of(pid: int) -> None:
    """Return once process `pid` has ended; kill it after QUIT_WAIT seconds.

    A process that ended and is not yet reaped counts as ended. Raises StepFailure when
    it still runs QUIT_WAIT seconds after the kill.
    """
    with contextlib.suppress(psutil.NoSuchProcess):
        program = psutil.Process(pid)
        try:
            program.wait(QUIT_WAIT)
        except psutil.TimeoutExpired:
            program.kill()
            try:
                program.wait(QUIT_WAIT)
            except psutil.TimeoutExpired:
                # psutil waits for a process that is not a child until its parent reaps it.
                if program.status() != psutil.STATUS_ZOMBIE:
                    raise StepFailure(f"process {pid} still runs after it was killed") from None
