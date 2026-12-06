"""Server-side view of the chat model's cold load, for granular launch feedback.

A launcher streams this while a chat model loads so the user sees real progress
(reading weights with a true byte percentage, then the engine load) instead of a
frozen "Warming..." line. The fleet provider drives the tracker through its warm
path; providers without a managed load report nothing and a launcher falls back
to a plain spinner.
"""

from __future__ import annotations

import threading
import time
import weakref
from enum import StrEnum

from pydantic import BaseModel


class WarmPhase(StrEnum):
    """The stage a chat-model cold load is in."""

    STARTING = "starting"
    """Warm thread has begun; the engine has not been touched yet."""
    READING_WEIGHTS = "reading_weights"
    """Paging the GGUF shards off disk into the page cache; reports a true byte %."""
    LOADING_ENGINE = "loading_engine"
    """The engine is loading the cached weights into VRAM; no byte signal, so
    surfaces show an indeterminate spinner bounded by readiness."""
    READY = "ready"
    """The chat engine is loaded and can serve a first token."""
    ERROR = "error"
    """The load failed; ``error`` carries the user-facing reason."""


class WarmProgress(BaseModel):
    """A snapshot of the chat role's warm state, streamed to a launcher."""

    phase: WarmPhase
    model_ref: str | None = None
    bytes_done: int = 0
    bytes_total: int = 0
    detail: str | None = None
    error: str | None = None
    elapsed_s: float = 0.0


ACTIVE_WARM_PHASES = frozenset(
    {WarmPhase.STARTING, WarmPhase.READING_WEIGHTS, WarmPhase.LOADING_ENGINE}
)
"""Phases in which a load is still in flight. READY and ERROR are terminal."""


def is_active_warm(snapshot: WarmProgress | None) -> bool:
    """Whether *snapshot* is a load still in flight, rather than absent or finished.

    A terminal snapshot outlives the engine it describes: the tracker is not
    cleared when a role is swapped out, so READY can survive an eviction.
    """
    return snapshot is not None and snapshot.phase in ACTIVE_WARM_PHASES


class WarmLease:
    """The hold of the code that runs a warm; released in a finally or when its frame dies."""

    __slots__ = ("__weakref__", "held")

    def __init__(self) -> None:
        self.held = True

    def release(self) -> None:
        """End the hold, even while a stored traceback keeps the runner's frame alive."""
        self.held = False


class WarmProgressTracker:
    """Thread-safe warm-state holder: the warm thread writes, handlers read.

    The fleet warm-up runs on a daemon thread while the health / SSE handlers
    read concurrently, so every mutation and the snapshot read take the lock.
    ``elapsed_s`` is stamped at read time from the ``begin`` monotonic mark so
    callers always see a live elapsed without the writer ticking a clock.

    The code that runs a warm keeps the ``WarmLease`` from ``begin`` or ``claim`` in
    a local and releases it in a ``finally``. An active phase shows only while that
    lease is held and alive, so a stored exception cannot keep a finished warm active.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot: WarmProgress | None = None
        self._started_at: float | None = None
        self._lease: weakref.ref[WarmLease] | None = None

    def begin(self, model_ref: str | None) -> WarmLease:
        """Mark the start of a cold load; the caller keeps the lease until the warm ends."""
        lease = WarmLease()
        with self._lock:
            self._stamp(lease, model_ref)
        return lease

    def claim(self, model_ref: str | None) -> WarmLease | None:
        """Begin a warm unless one is running; None when a lease already holds it."""
        lease = WarmLease()
        with self._lock:
            if self._running():
                return None
            self._stamp(lease, model_ref)
        return lease

    def _stamp(self, lease: WarmLease, model_ref: str | None) -> None:
        """Stamp STARTING under *lease*; caller holds the lock."""
        self._lease = weakref.ref(lease)
        self._started_at = time.monotonic()
        self._snapshot = WarmProgress(phase=WarmPhase.STARTING, model_ref=model_ref)

    def _running(self) -> bool:
        """Whether an active phase has a live lease; caller holds the lock."""
        lease = self._lease() if self._lease is not None else None
        return is_active_warm(self._snapshot) and lease is not None and lease.held

    def reading(self, bytes_done: int, bytes_total: int, detail: str | None = None) -> None:
        """Report read-phase progress in bytes."""
        self._advance(
            WarmPhase.READING_WEIGHTS,
            bytes_done=bytes_done,
            bytes_total=bytes_total,
            detail=detail,
        )

    def loading_engine(self, detail: str | None = None) -> None:
        """Mark the transition into the indeterminate VRAM-load phase."""
        self._advance(WarmPhase.LOADING_ENGINE, detail=detail)

    def ready(self) -> None:
        """Mark the chat engine ready to serve."""
        self._advance(WarmPhase.READY)

    def fail(self, message: str) -> None:
        """Mark the load as failed with a user-facing reason."""
        self._advance(WarmPhase.ERROR, error=message)

    def clear(self) -> None:
        """Drop any recorded warm state."""
        with self._lock:
            self._snapshot = None
            self._started_at = None

    def snapshot(self) -> WarmProgress | None:
        """Return a copy of the current state with live ``elapsed_s``, or None."""
        with self._lock:
            held = self._snapshot
            if held is not None and is_active_warm(held) and not self._running():
                held = None
            started_at = self._started_at
        if held is None:
            return None
        elapsed = time.monotonic() - started_at if started_at is not None else 0.0
        return held.model_copy(update={"elapsed_s": elapsed})

    def _advance(
        self,
        phase: WarmPhase,
        *,
        bytes_done: int = 0,
        bytes_total: int = 0,
        detail: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            model_ref = self._snapshot.model_ref if self._snapshot is not None else None
            self._snapshot = WarmProgress(
                phase=phase,
                model_ref=model_ref,
                bytes_done=bytes_done,
                bytes_total=bytes_total,
                detail=detail,
                error=error,
            )
