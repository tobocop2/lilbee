"""The MCP server ends the library write in work before it exits for a dead parent."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import pytest

from lilbee import mcp_server
from lilbee.runtime import lock as lockmod
from tests._held_write import SHORT_S, fresh_write_state, held_write, release_later


@pytest.fixture(autouse=True)
def write_state(monkeypatch: pytest.MonkeyPatch) -> None:
    fresh_write_state(monkeypatch)


def test_the_exit_for_a_dead_parent_ends_the_write_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    monkeypatch.setattr("lilbee.app.services.reset_services", lambda: None)
    monkeypatch.setattr(mcp_server.os, "_exit", lambda status: order.append("exit"))
    with held_write(tmp_path) as release:
        release_later(release, order)
        mcp_server._exit_on_parent_death()
    assert order == ["write ended", "exit"]


class _FullPipe(logging.Handler):
    """A log handler whose write does not return until the test lets it."""

    def __init__(self) -> None:
        super().__init__()
        self.read = threading.Event()

    def emit(self, record: logging.LogRecord) -> None:
        self.read.wait()


def test_a_cut_write_does_not_hold_the_exit_on_a_log_that_nothing_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    monkeypatch.setattr(lockmod, "EXIT_WRITE_LIMIT_S", SHORT_S)
    monkeypatch.setattr(lockmod, "_CUT_WARNING_WAIT_S", SHORT_S)
    monkeypatch.setattr("lilbee.app.services.reset_services", lambda: None)
    monkeypatch.setattr(mcp_server.os, "_exit", lambda status: order.append("exit"))
    stuck = _FullPipe()
    monkeypatch.setattr(lockmod.log, "handlers", [stuck])
    with held_write(tmp_path):
        exiting = threading.Thread(target=mcp_server._exit_on_parent_death, daemon=True)
        exiting.start()
        exiting.join(10)
        left = list(order)
        stuck.read.set()
        exiting.join(10)
    assert left == ["exit"]
