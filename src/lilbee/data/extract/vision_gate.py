"""The gate that bounds concurrent vision requests to the vision slot count."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Generator
from contextlib import contextmanager

from lilbee.app.services import get_services
from lilbee.core.config import active_config
from lilbee.providers.base import LLMProvider
from lilbee.providers.fleet import replicas
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.cancellation import CancelSignal, TaskCancelledError

CANCEL_POLL_SECONDS = 0.1
_OLDEST = 0


def vision_slot_limit(provider: LLMProvider) -> int:
    """Vision requests the servers take at once: fitted slots, else the replica estimate."""
    fitted = provider.vision_slot_capacity()
    if fitted is not None:
        return fitted
    adapter = get_services().engines.for_role(WorkerRole.VISION).adapter
    count = replicas.resolve_replica_count(WorkerRole.VISION, replicas.sizing_device_count(adapter))
    return max(1, count * active_config().vision_ocr_concurrency)


class VisionRequestGate:
    """Admits vision requests in arrival order while fewer than the slot limit are in flight."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._in_flight = 0
        self._limit = 0
        self._waiters: deque[object] = deque()

    @contextmanager
    def slot(
        self, limit_fn: Callable[[], int], cancel: CancelSignal | None = None
    ) -> Generator[None, None, None]:
        """Hold one slot for the block; a failed limit read or a set *cancel* raises without one."""
        limit = limit_fn()
        with self._changed:
            self._limit = limit
            self._enter(limit_fn, cancel)
        try:
            yield
        finally:
            with self._changed:
                self._in_flight -= 1
                self._changed.notify_all()

    def _enter(self, limit_fn: Callable[[], int], cancel: CancelSignal | None) -> None:
        """Queue the caller behind every earlier waiter and take a slot on its turn."""
        ticket = object()
        self._waiters.append(ticket)
        try:
            self._wait_turn(ticket, limit_fn, cancel)
        except BaseException:
            self._waiters.remove(ticket)
            self._changed.notify_all()
            raise
        self._waiters.popleft()
        self._in_flight += 1
        self._changed.notify_all()

    def _wait_turn(
        self, ticket: object, limit_fn: Callable[[], int], cancel: CancelSignal | None
    ) -> None:
        """Wait until *ticket* is the oldest waiter and a slot is free; the oldest re-reads."""
        while not (self._waiters[_OLDEST] is ticket and self._in_flight < self._limit):
            if cancel is not None and cancel.is_set():
                raise TaskCancelledError
            self._changed.wait(CANCEL_POLL_SECONDS)
            if self._waiters[_OLDEST] is ticket:
                self._reread(limit_fn)

    def _reread(self, limit_fn: Callable[[], int]) -> None:
        """Store a fresh limit, read with the gate lock released."""
        self._changed.release()
        try:
            limit = limit_fn()
        finally:
            self._changed.acquire()
        self._limit = limit


vision_gate = VisionRequestGate()
