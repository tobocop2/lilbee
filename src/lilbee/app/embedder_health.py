"""The warning that the set embedding model of another server is not available."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial

from lilbee.app.services import get_services
from lilbee.core.config import cfg
from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.modelhub.model_availability import embedder_step
from lilbee.modelhub.role_validator import is_registry_ref
from lilbee.providers.added_servers import unadded_server_hint
from lilbee.providers.base import LLMProvider
from lilbee.retrieval.embedder import is_model_available, is_model_installed

# A server that does not answer in this time counts as not available.
_ANSWER_TIMEOUT_S = 2.0
# Health has a caller with a short time limit, so it waits only for a server that answers at once.
HEALTH_WAIT_S = 0.25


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
        self._asked = 0.0
        self._known: dict[str, bool] = {}

    def available(self, ref: str, wait: float) -> bool:
        """The answer for *ref*, waiting until the question is *wait* seconds old at most.

        A question that is still open gives the last answer, and "available" before the first.
        """
        with self._lock:
            if self._answer is None or self._answer.done() or ref != self._ref:
                self._ref = ref
                self._asked = time.monotonic()
                self._answer = _started(partial(self._ask, ref, get_services().provider))
            answer, asked = self._answer, self._asked
        try:
            return answer.result(max(0.0, wait - (time.monotonic() - asked)))
        except TimeoutError:
            if time.monotonic() - asked >= _ANSWER_TIMEOUT_S:
                return False
            return self._known.get(ref, True)

    def _ask(self, ref: str, provider: LLMProvider) -> bool:
        try:
            available = is_model_available(ref, provider)
        except asyncio.CancelledError:  # the process ends while the listing runs
            available = False
        self._known[ref] = available
        return available


_probe = _AvailabilityProbe()


def _is_missing(ref: str, wait: float) -> bool:
    if not is_registry_ref(ref):
        return not _probe.available(ref, wait)
    # A two-part ref that nothing installed can be a model of a removed server.
    return unadded_server_hint(ref) is not None and not is_model_installed(ref)


def embedder_warning(wait: float = _ANSWER_TIMEOUT_S) -> HealthWarning | None:
    """The warning for a set embedding model that its server or provider does not give."""
    ref = cfg.embedding_model
    if not ref or not _is_missing(ref, wait):
        return None
    return HealthWarning(
        code=WarningCode.EMBEDDER_UNAVAILABLE,
        message=f"The embedding model '{ref}' is not available, so search and sync do not work.",
        remedy=embedder_step(ref),
    )
