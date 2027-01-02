"""The exit wait for library writes has a limit, and the exit for open libraries uses it."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from lilbee.app import services as services_mod
from lilbee.runtime import lock as lockmod
from tests._held_write import SHORT_S, fresh_write_state, held_write, release_later


@pytest.fixture(autouse=True)
def write_state(monkeypatch: pytest.MonkeyPatch) -> None:
    fresh_write_state(monkeypatch)


@contextmanager
def _change() -> Iterator[None]:
    """Keep a change of more than one write begun in another thread."""
    begun = threading.Event()
    release = threading.Event()

    def change() -> None:
        lockmod._changes.begin()
        begun.set()
        release.wait()
        lockmod._changes.end()

    thread = threading.Thread(target=change, daemon=True)
    thread.start()
    assert begun.wait(10)
    try:
        yield
    finally:
        release.set()
        thread.join(10)


def test_a_write_that_does_not_end_is_reported_at_the_timeout(tmp_path: Path) -> None:
    with held_write(tmp_path):
        assert lockmod.finish_writes_for_exit(SHORT_S) is False


def test_a_change_that_does_not_end_is_reported_at_the_timeout() -> None:
    with _change():
        assert lockmod.finish_writes_for_exit(SHORT_S) is False


def test_a_crawl_page_write_that_does_not_end_is_reported_at_the_timeout() -> None:
    holding = threading.Event()
    release = threading.Event()

    def save() -> None:
        lockmod._crawl_pages_mutex.acquire()
        holding.set()
        release.wait()
        lockmod._crawl_pages_mutex.release()

    ended: list[bool] = []
    holder = threading.Thread(target=save, daemon=True)
    holder.start()
    assert holding.wait(10)
    waiter = threading.Thread(
        target=lambda: ended.append(lockmod.finish_writes_for_exit(SHORT_S)), daemon=True
    )
    waiter.start()
    waiter.join(10)
    said = list(ended)
    release.set()
    holder.join(10)
    waiter.join(10)
    assert said == [False]


def test_a_write_that_ends_before_the_timeout_is_waited_for(tmp_path: Path) -> None:
    order: list[str] = []
    with held_write(tmp_path) as release:
        release_later(release, order)
        assert lockmod.finish_writes_for_exit(30.0) is True
    assert order == ["write ended"]


def test_no_write_in_work_returns_at_once() -> None:
    assert lockmod.finish_writes_for_exit(0.0) is True


def test_a_cut_write_is_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(lockmod, "EXIT_WRITE_LIMIT_S", SHORT_S)
    with held_write(tmp_path), caplog.at_level(logging.WARNING, logger=lockmod.__name__):
        lockmod.finish_writes_at_a_deadline()
    assert "did not end" in caplog.text


def test_an_ended_write_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=lockmod.__name__):
        lockmod.finish_writes_at_a_deadline()
    assert caplog.text == ""


def test_the_exit_for_open_libraries_ends_the_write_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    monkeypatch.setattr(services_mod, "wait_for_opens", lambda timeout: False)
    monkeypatch.setattr(services_mod, "reset_services_on_exit", lambda: None)
    monkeypatch.setattr(services_mod, "_exit_now", lambda status, note: order.append("exit"))

    with held_write(tmp_path) as release:
        release_later(release, order)
        services_mod.exit_if_opens_remain(143)
    assert order == ["write ended", "exit"]
