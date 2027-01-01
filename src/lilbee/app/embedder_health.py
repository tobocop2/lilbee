"""The warning that the set embedding model of another server is not available."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial

from lilbee.app.services import get_services
from lilbee.core.config import cfg
from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.modelhub.model_availability import embedder_step
from lilbee.modelhub.role_validator import is_registry_ref
from lilbee.retrieval.embedder import is_model_available

# A server that does not answer in this time counts as not available.
_ANSWER_TIMEOUT_S = 2.0


def _started(ask: Callable[[], bool]) -> Future[bool]:
    """Run *ask* on a thread that does not hold the process open."""
    answer: Future[bool] = Future()

    def run() -> None:
        try:
            answer.set_result(ask())
        except Exception as exc:
            answer.set_exception(exc)

    threading.Thread(target=run, daemon=True).start()
    return answer


class _AvailabilityProbe:
    """One open question for each model, so a server that hangs holds one thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ref = ""
        self._answer: Future[bool] | None = None

    def available(self, ref: str) -> bool:
        with self._lock:
            if self._answer is None or self._answer.done() or ref != self._ref:
                self._ref = ref
                self._answer = _started(partial(is_model_available, ref, get_services().provider))
            answer = self._answer
        try:
            return answer.result(_ANSWER_TIMEOUT_S)
        except TimeoutError:
            return False


_probe = _AvailabilityProbe()


def embedder_warning() -> HealthWarning | None:
    """The warning for a set embedding model that its server or provider does not give."""
    ref = cfg.embedding_model
    if not ref or is_registry_ref(ref) or _probe.available(ref):
        return None
    return HealthWarning(
        code=WarningCode.EMBEDDER_UNAVAILABLE,
        message=f"The embedding model '{ref}' is not available, so search and sync do not work.",
        remedy=embedder_step(ref),
    )
