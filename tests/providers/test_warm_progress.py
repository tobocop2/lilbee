"""Tests for the chat-model warm-progress tracker."""

from __future__ import annotations

from lilbee.providers.warm_progress import WarmPhase, WarmProgress, WarmProgressTracker


def test_snapshot_is_none_before_begin() -> None:
    assert WarmProgressTracker().snapshot() is None


def test_reading_reports_byte_progress() -> None:
    tracker = WarmProgressTracker()
    _lease = tracker.begin("repo/Model-Q4.gguf")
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
    _lease = tracker.begin("m")
    tracker.reading(150, 100)
    tracker.loading_engine("on 3 GPUs")
    engine = tracker.snapshot()
    assert engine.phase is WarmPhase.LOADING_ENGINE
    assert engine.detail == "on 3 GPUs"
    assert engine.model_ref == "m"  # model carried across phases


def test_ready_and_error_phases() -> None:
    tracker = WarmProgressTracker()
    tracker.begin("m")
    tracker.ready()
    assert tracker.snapshot().phase is WarmPhase.READY
    tracker.fail("out of memory")
    failed = tracker.snapshot()
    assert failed.phase is WarmPhase.ERROR
    assert failed.error == "out of memory"


def test_clear_drops_recorded_state() -> None:
    tracker = WarmProgressTracker()
    tracker.begin("m")
    tracker.clear()
    assert tracker.snapshot() is None


def test_an_active_phase_shows_only_while_its_lease_lives() -> None:
    tracker = WarmProgressTracker()
    lease = tracker.begin("m")
    assert tracker.snapshot().phase is WarmPhase.STARTING
    tracker.reading(10, 100)
    assert tracker.snapshot().phase is WarmPhase.READING_WEIGHTS
    del lease
    assert tracker.snapshot() is None


def test_a_released_lease_hides_an_active_phase_while_the_lease_object_lives() -> None:
    tracker = WarmProgressTracker()
    lease = tracker.begin("m")
    lease.release()
    assert tracker.snapshot() is None
    assert tracker.claim("m") is not None


def test_a_progress_write_after_the_lease_died_stays_hidden() -> None:
    tracker = WarmProgressTracker()
    tracker.begin("m")
    tracker.loading_engine()
    assert tracker.snapshot() is None


def test_a_terminal_phase_outlives_its_lease() -> None:
    tracker = WarmProgressTracker()
    lease = tracker.begin("m")
    tracker.ready()
    del lease
    assert tracker.snapshot().phase is WarmPhase.READY
    other = tracker.begin("m")
    tracker.fail("out of memory")
    del other
    assert tracker.snapshot().phase is WarmPhase.ERROR


def test_a_live_lease_blocks_a_claim() -> None:
    tracker = WarmProgressTracker()
    first = tracker.claim("first")
    assert first is not None
    assert tracker.claim("second") is None
    assert tracker.snapshot().model_ref == "first"


def test_a_claim_succeeds_after_the_lease_died() -> None:
    tracker = WarmProgressTracker()
    first = tracker.claim("first")
    assert first is not None
    del first
    second = tracker.claim("second")
    assert second is not None
    assert tracker.snapshot().model_ref == "second"


def test_a_claim_succeeds_after_a_terminal_phase_while_the_old_lease_lives() -> None:
    tracker = WarmProgressTracker()
    old = tracker.claim("first")
    tracker.ready()
    new = tracker.claim("second")
    assert old is not None
    assert new is not None
    assert tracker.snapshot().phase is WarmPhase.STARTING


def test_begin_replaces_a_live_lease() -> None:
    tracker = WarmProgressTracker()
    first = tracker.begin("first")
    second = tracker.begin("second")
    assert first is not second
    assert tracker.claim("third") is None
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
