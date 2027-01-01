"""A library write that another thread holds while a test runs an exit."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from lilbee.runtime import lock as lockmod

SHORT_S = 0.2


def fresh_write_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the test locks that no earlier exit has closed."""
    monkeypatch.setattr(lockmod, "_write_mutex", lockmod._WriteMutex())
    monkeypatch.setattr(lockmod, "_crawl_pages_mutex", lockmod._WriteMutex())
    monkeypatch.setattr(lockmod, "_changes", lockmod._Changes())


@contextmanager
def held_write(lancedb_dir: Path) -> Iterator[threading.Event]:
    """Hold the write lock in another thread until the event that it yields is set."""
    holding = threading.Event()
    release = threading.Event()

    def write() -> None:
        with lockmod.write_lock(lancedb_dir):
            holding.set()
            release.wait()

    thread = threading.Thread(target=write, daemon=True)
    thread.start()
    assert holding.wait(10)
    try:
        yield release
    finally:
        release.set()
        thread.join(10)


def release_later(release: threading.Event, order: list[str]) -> None:
    """End the held write after a short time, and note in *order* that it ended."""

    def end_write() -> None:
        order.append("write ended")
        release.set()

    threading.Timer(SHORT_S, end_write).start()
