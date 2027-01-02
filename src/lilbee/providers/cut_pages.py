"""The text of each vision page that the repeated-line guard cut, for the caller that knows it."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_collector: ContextVar[list[str] | None] = ContextVar("lilbee_cut_pages", default=None)


def note_cut_page(text: str) -> None:
    """Record the kept *text* of a cut page in the current collection, if there is one."""
    collected = _collector.get()
    if collected is not None:
        collected.append(text)


@contextmanager
def collect_cut_pages(into: list[str]) -> Iterator[None]:
    """Append to *into* the kept text of each page cut inside this block."""
    token = _collector.set(into)
    try:
        yield
    finally:
        _collector.reset(token)
