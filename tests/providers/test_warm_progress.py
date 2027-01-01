"""Tests for the chat-model warm-progress tracker."""

from __future__ import annotations

import pytest

from lilbee.providers.warm_progress import (
    ModelAdvice,
    WarmLease,
    WarmPhase,
    WarmProgress,
    WarmProgressTracker,
)


def _begun(tracker: WarmProgressTracker, model_ref: str = "m") -> WarmLease:
    """Begin a warm on *tracker*; the caller keeps the lease for as long as the warm runs."""
    lease = WarmLease()
    tracker.begin(lease, model_ref)
    return lease


def test_snapshot_is_none_before_begin() -> None:
    assert WarmProgressTracker().snapshot() is None


def test_a_new_lease_holds_nothing() -> None:
    assert not WarmLease().held


def test_reading_reports_byte_progress() -> None:
    tracker = WarmProgressTracker()
    _lease = _begun(tracker, "repo/Model-Q4.gguf")
    tracker.reading(25, 100, detail="shard 1/3")
    snap = tracker.snapshot()
    assert snap is not None
    assert snap.phase is WarmPhase.READING_WEIGHTS
    assert snap.model_ref == "repo/Model-Q4.gguf"
    assert snap.bytes_done == 25
    assert snap.bytes_total == 100
    assert snap.detail == "shard 1/3"
    assert snap.elapsed_s >= 0.0


def test_phase_transitions_carry_model_ref() -> None:
    tracker = WarmProgressTracker()
    _lease = _begun(tracker)
    tracker.reading(150, 100)
    tracker.loading_engine("on 3 GPUs")
    engine = tracker.snapshot()
    assert engine.phase is WarmPhase.LOADING_ENGINE
    assert engine.detail == "on 3 GPUs"
    assert engine.model_ref == "m"  # model carried across phases


def test_ready_and_error_phases() -> None:
    tracker = WarmProgressTracker()
    _begun(tracker)
    tracker.ready()
    assert tracker.snapshot().phase is WarmPhase.READY
    tracker.fail("out of memory")
    failed = tracker.snapshot()
    assert failed.phase is WarmPhase.ERROR
    assert failed.error == "out of memory"


def test_clear_drops_recorded_state() -> None:
    tracker = WarmProgressTracker()
    _begun(tracker)
    tracker.clear()
    assert tracker.snapshot() is None


def test_an_active_phase_shows_only_while_its_lease_lives() -> None:
    tracker = WarmProgressTracker()
    lease = _begun(tracker)
    assert lease.held
    assert tracker.snapshot().phase is WarmPhase.STARTING
    tracker.reading(10, 100)
    assert tracker.snapshot().phase is WarmPhase.READING_WEIGHTS
    del lease
    assert tracker.snapshot() is None


def test_a_released_lease_hides_an_active_phase_while_the_lease_object_lives() -> None:
    tracker = WarmProgressTracker()
    lease = _begun(tracker)
    lease.release()
    assert tracker.snapshot() is None
    assert tracker.claim(WarmLease(), "m")


def test_a_lease_that_was_never_stamped_hides_and_blocks_nothing() -> None:
    tracker = WarmProgressTracker()
    idle = WarmLease()
    assert tracker.snapshot() is None
    owner = WarmLease()
    assert tracker.claim(owner, "m")
    idle.release()
    assert tracker.snapshot().phase is WarmPhase.STARTING


def test_a_progress_write_after_the_lease_died_stays_hidden() -> None:
    tracker = WarmProgressTracker()
    _begun(tracker)
    tracker.loading_engine()
    assert tracker.snapshot() is None


def test_a_terminal_phase_outlives_its_lease() -> None:
    tracker = WarmProgressTracker()
    lease = _begun(tracker)
    tracker.ready()
    del lease
    assert tracker.snapshot().phase is WarmPhase.READY
    other = _begun(tracker)
    tracker.fail("out of memory")
    del other
    assert tracker.snapshot().phase is WarmPhase.ERROR


def test_a_claimed_warm_that_ends_with_no_result_leaves_the_failure_before_it() -> None:
    tracker = WarmProgressTracker()
    _begun(tracker)
    tracker.fail("out of memory")
    lease = WarmLease()
    assert tracker.claim(lease, "m")
    assert tracker.snapshot().phase is WarmPhase.STARTING
    lease.release()
    assert tracker.snapshot().error == "out of memory"


@pytest.mark.parametrize("end", ["ready", "clear", "clear_failure"])
def test_a_failure_stands_until_the_model_loads_or_a_clear(end: str) -> None:
    tracker = WarmProgressTracker()
    _begun(tracker)
    tracker.fail("out of memory")
    lease = WarmLease()
    assert tracker.claim(lease, "m")
    assert tracker.failure().error == "out of memory"
    getattr(tracker, end)()
    assert tracker.failure() is None


def test_a_new_full_warm_drops_the_failure_before_it() -> None:
    tracker = WarmProgressTracker()
    _begun(tracker)
    tracker.fail("out of memory")
    _begun(tracker)
    assert tracker.failure() is None
    assert tracker.snapshot() is None


def test_a_live_lease_blocks_a_claim() -> None:
    tracker = WarmProgressTracker()
    first = WarmLease()
    assert tracker.claim(first, "first")
    second = WarmLease()
    assert not tracker.claim(second, "second")
    assert not second.held
    assert tracker.snapshot().model_ref == "first"


def test_a_claim_succeeds_after_the_lease_died() -> None:
    tracker = WarmProgressTracker()
    first = WarmLease()
    assert tracker.claim(first, "first")
    del first
    second = WarmLease()
    assert tracker.claim(second, "second")
    assert tracker.snapshot().model_ref == "second"


def test_a_claim_succeeds_after_a_terminal_phase_while_the_old_lease_lives() -> None:
    tracker = WarmProgressTracker()
    old = WarmLease()
    assert tracker.claim(old, "first")
    tracker.ready()
    new = WarmLease()
    assert tracker.claim(new, "second")
    assert tracker.snapshot().phase is WarmPhase.STARTING


def test_begin_replaces_a_live_lease() -> None:
    tracker = WarmProgressTracker()
    first = _begun(tracker, "first")
    second = _begun(tracker, "second")
    assert not tracker.claim(WarmLease(), "third")
    del first
    assert tracker.snapshot().model_ref == "second"
    del second
    assert tracker.snapshot() is None


def test_progress_model_defaults() -> None:
    snap = WarmProgress(phase=WarmPhase.STARTING)
    assert snap.model_ref is None
    assert snap.bytes_done == 0
    assert snap.bytes_total == 0
    assert snap.error is None


def test_the_advice_of_a_failure_stays_out_of_the_wire_report() -> None:
    tracker = WarmProgressTracker()
    tracker.fail("too big", ModelAdvice.SMALLER)
    snap = tracker.snapshot()
    assert snap is not None
    assert snap.advice is ModelAdvice.SMALLER
    assert "advice" not in snap.model_dump()
