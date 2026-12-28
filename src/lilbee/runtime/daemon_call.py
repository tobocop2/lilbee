"""A call run on a daemon thread that the caller can wait on, and that exit never joins.

concurrent.futures joins every executor worker at interpreter exit whatever its
daemon flag, so a worker stuck in a network read holds the process open.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import functools
import threading
from collections.abc import Callable
from typing import Generic, TypeVar, cast

from lilbee.runtime.cancellation import (
    STOP_POLL_S,
    CancelSignal,
    stop_if_set,
    stop_waits_on,
)

T = TypeVar("T")


class DaemonCall(Generic[T]):
    """Run *fn* on a started daemon thread; ``result()`` returns its value or re-raises."""

    def __init__(self, fn: Callable[[], T], *, name: str) -> None:
        self._fn = fn
        self._value: T | None = None
        self._error: BaseException | None = None
        self._finished = False
        self._woken = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._value = self._fn()
        except BaseException as exc:  # re-raised to the waiting caller by result()
            self._error = exc
        finally:
            self._finished = True
            self._woken.set()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the call finishes or *timeout* passes; return whether it finished."""
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def wake(self) -> None:
        """Return every ``wait_unless_woken`` now; ``wait`` and ``result`` still wait."""
        self._woken.set()

    def wait_unless_woken(self, timeout: float | None = None) -> bool:
        """Block until the call finishes, ``wake`` or *timeout*; return whether it finished."""
        self._woken.wait(timeout)
        return self._finished

    def result(self) -> T:
        """Wait for the call, then return its value or re-raise its exception."""
        self.wait()
        if self._error is not None:
            raise self._error
        return cast(T, self._value)


def call_unless_stopped(
    fn: Callable[[], T],
    cancel: CancelSignal | None,
    *,
    name: str,
    dispose: Callable[[T], object] | None = None,
) -> T:
    """The value of *fn*, run in the caller's context on a daemon thread when *cancel* is given.

    A set *cancel* raises ``TaskCancelledError`` here and leaves *fn* to end by itself;
    its engine requests end, and it sends no more.
    *dispose* then takes the value that *fn* still returns.
    """
    if cancel is None:
        return fn()
    stop_if_set(cancel)
    outcome: concurrent.futures.Future[T] = concurrent.futures.Future()

    def work() -> None:
        try:
            with stop_waits_on(cancel):
                value = fn()
        except BaseException as exc:  # re-raised to the waiting caller by result()
            outcome.set_exception(exc)
        else:
            outcome.set_result(value)

    def drop(late: concurrent.futures.Future[T]) -> None:
        if dispose is not None and late.exception() is None:
            dispose(late.result())

    DaemonCall(functools.partial(contextvars.copy_context().run, work), name=name)
    try:
        while not concurrent.futures.wait([outcome], STOP_POLL_S).done:
            stop_if_set(cancel)
    except BaseException:
        outcome.add_done_callback(drop)
        raise
    return outcome.result()
