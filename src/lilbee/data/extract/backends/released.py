"""The names of backends whose provider is gone, waiting to leave xberg's registry."""

from __future__ import annotations

import collections
import itertools
import weakref
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from .caller import CallerKey

_serial = itertools.count(1)


def next_serial() -> int:
    """The next number for a backend name, counted across every table.

    xberg's registries are one per process, so every table that registers a backend
    takes its name number from this one counter.
    """
    return next(_serial)


def drop_names(
    tables: Iterable[dict[CallerKey | None, str]],
    selected: Callable[[CallerKey | None, str], bool],
) -> list[str]:
    """Remove and return each name in *tables* that *selected* picks; the caller holds the lock."""
    dropped = []
    for names in list(tables):
        for key in [key for key, name in names.items() if selected(key, name)]:
            dropped.append(names.pop(key))
    return dropped


def is_name(name: str) -> Callable[[CallerKey | None, str], bool]:
    """A :func:`drop_names` selector that picks the entry holding *name*."""
    return lambda _, stored: stored == name


class ReleasedNames:
    """A queue of backend names that wait to be unregistered.

    A finalizer only appends its name, because a finalizer can run in a garbage
    collection while xberg holds its registry lock and calls into Python.
    """

    def __init__(self) -> None:
        self._queue: collections.deque[str] = collections.deque()

    def release(self, name: str) -> None:
        """Queue *name* now."""
        self._queue.append(name)

    def release_when_collected(self, owner: object, name: str) -> None:
        """Queue *name* when *owner* is collected."""
        weakref.finalize(owner, self._queue.append, name)

    def take(self) -> Iterator[str]:
        """Each queued name once; other threads can take names at the same time."""
        while True:
            try:
                yield self._queue.popleft()
            except IndexError:
                return
