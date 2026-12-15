"""The gate that bounds concurrent vision requests to the vision slot count."""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager

from lilbee.app.services import get_services
from lilbee.core.config import active_config
from lilbee.providers.base import LLMProvider
from lilbee.providers.fleet import replicas
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.cancellation import CancelSignal, TaskCancelledError

CANCEL_POLL_SECONDS = 0.1


def vision_slot_limit(provider: LLMProvider) -> int:
    """Vision requests the servers take at once: fitted slots, else the replica estimate."""
    fitted = provider.vision_slot_capacity()
    if fitted is not None:
        return fitted
    adapter = get_services().engines.for_role(WorkerRole.VISION).adapter
    count = replicas.resolve_replica_count(WorkerRole.VISION, replicas.sizing_device_count(adapter))
    return max(1, count * active_config().vision_ocr_concurrency)


class VisionRequestGate:
    """Counts vision requests in flight and holds a caller until a slot is free."""

    def __init__(self) -> None:
        self._freed = threading.Condition()
        self._in_flight = 0

    @contextmanager
    def slot(
        self, limit_fn: Callable[[], int], cancel: CancelSignal | None = None
    ) -> Generator[None, None, None]:
        """Hold one slot for the block; the limit is read once, before the lock is taken.

        A *cancel* that sets while waiting raises.
        """
        limit = limit_fn()
        with self._freed:
            while self._in_flight >= limit:
                if cancel is not None and cancel.is_set():
                    raise TaskCancelledError
                self._freed.wait(CANCEL_POLL_SECONDS)
            self._in_flight += 1
        try:
            yield
        finally:
            with self._freed:
                self._in_flight -= 1
                self._freed.notify()


vision_gate = VisionRequestGate()
