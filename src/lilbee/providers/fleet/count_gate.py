"""The one clock of the chat token counts: the time they can cost a turn."""

from __future__ import annotations

import contextvars
import threading
import time
from collections.abc import Callable
from typing import TypeVar

import httpx

from lilbee.providers.base import CountUnavailableError, ProviderError, ProviderErrorKind
from lilbee.runtime.daemon_call import DaemonCall

# The seconds that the slow chat token counts of one launch may take together.
# Below the 5 seconds after which llama-server closes an idle connection.
_CHAT_COUNT_LIMIT_S = 4.0
# How long after the last slow count the whole limit is there again.
_CHAT_COUNT_RETRY_S = 30.0
# A faster answer is free: llama-server counts a prompt of 128K tokens in about 0.4 seconds.
_FREE_COUNT_S = 1.0
_T = TypeVar("_T")


class ChatCountGate:
    """The time that the chat token counts of one engine launch and its model may take."""

    def __init__(self, ready: Callable[[], bool]) -> None:
        self._ready = ready
        self._lock = threading.Lock()
        self._left = _CHAT_COUNT_LIMIT_S
        # The monotonic time from which the whole limit is there again.
        self._refills_at = 0.0

    def run(self, ask: Callable[[float | None], _T]) -> _T:
        """The answer of *ask*, sent once; *ask* gets the seconds it may wait.

        ``CountUnavailableError`` says that there is no count: the time is spent, or no
        answer came from the engine itself. A cold engine loads inside the count, so that
        count has no limit, spends nothing, and reports its own transport errors.
        """
        try:
            return self._timed(ask) if self._ready() else ask(None)
        except ProviderError as exc:
            if exc.kind is not ProviderErrorKind.SERVER:
                raise
            raise CountUnavailableError(str(exc)) from exc

    def _timed(self, ask: Callable[[float | None], _T]) -> _T:
        """The answer of *ask* in the time left; a slow answer or error spends its seconds."""
        left = self._time_left()
        started = time.monotonic()
        try:
            return _within(ask, left)
        except httpx.TransportError as exc:
            if isinstance(exc, httpx.TimeoutException):
                self._spend(left)
            raise CountUnavailableError("The engine gave no token count.") from exc
        finally:
            took = time.monotonic() - started
            if took >= _FREE_COUNT_S:
                self._spend(took)

    def _time_left(self) -> float:
        """The seconds that a count may take now; ``CountUnavailableError`` when none are left."""
        with self._lock:
            if time.monotonic() >= self._refills_at:
                self._left = _CHAT_COUNT_LIMIT_S
            if self._left <= 0:
                raise CountUnavailableError("The token counts took too long a moment ago.")
            return self._left

    def _spend(self, seconds: float) -> None:
        """Take *seconds* off the limit."""
        with self._lock:
            self._left -= seconds
            self._refills_at = time.monotonic() + _CHAT_COUNT_RETRY_S


def _within(ask: Callable[[float | None], _T], limit: float) -> _T:
    """Run *ask* for at most *limit* seconds in total: an HTTP read timeout bounds one read."""
    # The thread reads the config and the plan of its caller.
    caller = contextvars.copy_context()
    call = DaemonCall(lambda: caller.run(ask, limit), name="chat-token-count")
    if not call.wait(limit):
        raise httpx.ReadTimeout("The token count passed its limit.")
    return call.result()
