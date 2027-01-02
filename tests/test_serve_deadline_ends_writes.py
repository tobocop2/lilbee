"""The exit deadline of ``lilbee serve`` ends the library write in work before the exit."""

from __future__ import annotations

from pathlib import Path

import pytest

from lilbee.cli.commands import serve_logging
from lilbee.core.config import cfg
from lilbee.runtime import lock as lockmod
from tests._held_write import SHORT_S, fresh_write_state, held_write, release_later


class _Exited(Exception):
    pass


@pytest.fixture(autouse=True)
def write_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fresh_write_state(monkeypatch)
    monkeypatch.setattr(cfg, "data_root", tmp_path)


def _fault_text() -> str:
    return serve_logging._fault_log_path().read_text(encoding="utf-8")


def test_the_deadline_ends_the_write_before_the_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    backstops: list[float] = []

    def exit_now(status: int) -> None:
        order.append("exit")
        raise _Exited

    monkeypatch.setattr(serve_logging, "_set_backstop", backstops.append)
    monkeypatch.setattr(serve_logging.os, "_exit", exit_now)
    with held_write(tmp_path) as release, pytest.raises(_Exited):
        release_later(release, order)
        serve_logging._exit_at_the_deadline(1.0)
    assert order == ["write ended", "exit"]
    assert backstops == [lockmod.EXIT_WRITE_LIMIT_S]
    assert "did not end" not in _fault_text()


def test_the_deadline_names_a_write_that_does_not_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def exit_now(status: int) -> None:
        raise _Exited

    monkeypatch.setattr(serve_logging, "EXIT_WRITE_LIMIT_S", SHORT_S)
    monkeypatch.setattr(serve_logging, "_set_backstop", lambda seconds: None)
    monkeypatch.setattr(serve_logging.os, "_exit", exit_now)
    with held_write(tmp_path), pytest.raises(_Exited):
        serve_logging._exit_at_the_deadline(1.0)
    assert "did not end" in _fault_text()
