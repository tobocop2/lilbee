"""Tests for the gate that bounds concurrent vision requests to the vision slot count."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import pytest

from lilbee.core.config import cfg
from lilbee.data.extract import vision_gate as gate_module
from lilbee.data.extract.backends.vision_ocr import (
    VisionOcrBackend,
    backend_options_for,
    ocr_request,
)
from lilbee.data.extract.figures import read_figures
from lilbee.data.extract.vision_gate import VisionRequestGate, vision_slot_limit
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.runtime.cancellation import TaskCancelledError

WORKERS = 12
JOIN_SECONDS = 10


def _caption_only(images, provider, cancel=None):
    """Caption *images* with no OCR pass."""
    return read_figures(
        images,
        images,
        provider,
        "m",
        ocr_prompt=None,
        text_pages=set(),
        page_sizes={},
        timeout=0.0,
        cancel=cancel,
    )


class _Peak:
    """Counts callers inside a section at once and keeps the highest count."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.now = 0
        self.peak = 0

    def enter(self) -> None:
        with self._lock:
            self.now += 1
            self.peak = max(self.peak, self.now)

    def leave(self) -> None:
        with self._lock:
            self.now -= 1


def _hold_until_full(limit: int) -> threading.Barrier:
    """A barrier that trips only when *limit* callers are inside at once."""
    return threading.Barrier(limit, timeout=JOIN_SECONDS)


class _Limit:
    """A settable slot limit that counts its reads and lets a test wait for a read count."""

    def __init__(self, value: int, on_read: Callable[[], None] | None = None) -> None:
        self.value = value
        self.reads = 0
        self.error: Exception | None = None
        self._on_read = on_read
        self._read = threading.Condition()

    def __call__(self) -> int:
        if self._on_read is not None:
            self._on_read()
        with self._read:
            self.reads += 1
            self._read.notify_all()
        if self.error is not None:
            raise self.error
        return self.value

    def wait_reads(self, count: int) -> bool:
        """Wait for *count* reads; False at the timeout, which a gate that never re-reads hits."""
        with self._read:
            return self._read.wait_for(lambda: self.reads >= count, JOIN_SECONDS)


def _caller(gate: VisionRequestGate, limit_fn, admitted: threading.Event) -> threading.Thread:
    """A thread that takes one slot, sets *admitted* and leaves."""

    def run() -> None:
        with gate.slot(limit_fn):
            admitted.set()

    return threading.Thread(target=run)


def _record_entry(gate: VisionRequestGate, limit_fn, order: list[str], name: str) -> None:
    with gate.slot(limit_fn):
        order.append(name)


def _gate_conditions(gate: VisionRequestGate) -> list[threading.Condition]:
    """Every condition the gate keeps; at least one."""
    conditions = [v for v in vars(gate).values() if isinstance(v, threading.Condition)]
    assert conditions, "the gate keeps no condition to check"
    return conditions


def _gate_lock_owned(gate: VisionRequestGate) -> bool:
    """Whether the calling thread owns any condition the gate keeps."""
    return any(condition._is_owned() for condition in _gate_conditions(gate))


def _wait_sleepers(gate: VisionRequestGate, count: int) -> bool:
    """Wait until *count* threads sleep on the gate's condition; False at the timeout."""
    conditions = _gate_conditions(gate)
    deadline = time.monotonic() + JOIN_SECONDS
    while sum(len(condition._waiters) for condition in conditions) < count:
        if time.monotonic() > deadline:
            return False
        time.sleep(0.001)
    return True


def _run_all(work, count: int = WORKERS) -> None:
    with ThreadPoolExecutor(max_workers=count) as pool:
        for future in [pool.submit(work, index) for index in range(count)]:
            future.result(timeout=JOIN_SECONDS)


class TestVisionRequestGate:
    @pytest.mark.parametrize("limit", [1, 3])
    def test_callers_inside_never_exceed_the_limit(self, limit):
        gate = VisionRequestGate()
        inside = _Peak()
        full = _hold_until_full(limit)

        def work(_index):
            with gate.slot(lambda: limit):
                inside.enter()
                full.wait()
                inside.leave()

        _run_all(work)
        assert inside.peak == limit

    def test_a_cancel_set_while_every_slot_is_held_raises_without_taking_one(self):
        gate = VisionRequestGate()
        cancel = threading.Event()
        cancel.set()
        with (
            gate.slot(lambda: 1),
            pytest.raises(TaskCancelledError),
            gate.slot(lambda: 1, cancel),
        ):
            pytest.fail("the gate admitted a cancelled caller")
        with gate.slot(lambda: 1):
            pass

    def test_a_cancel_that_sets_during_the_wait_raises(self):
        gate = VisionRequestGate()
        cancel = threading.Event()
        waiting = threading.Event()
        outcome: list[BaseException] = []

        def waiter():
            waiting.set()
            try:
                with gate.slot(lambda: 1, cancel):
                    pass
            except TaskCancelledError as exc:
                outcome.append(exc)

        with gate.slot(lambda: 1):
            thread = threading.Thread(target=waiter)
            thread.start()
            assert waiting.wait(JOIN_SECONDS)
            cancel.set()
            thread.join(JOIN_SECONDS)
        assert len(outcome) == 1

    def test_a_slot_is_free_again_after_the_block_raises(self):
        gate = VisionRequestGate()
        with pytest.raises(RuntimeError, match="server down"), gate.slot(lambda: 1):
            raise RuntimeError("server down")
        with gate.slot(lambda: 1):
            pass

    def test_a_caller_arriving_after_the_limit_grows_is_admitted(self):
        gate = VisionRequestGate()
        limit = [1]
        admitted = threading.Event()

        def late_caller():
            with gate.slot(lambda: limit[0]):
                admitted.set()

        with gate.slot(lambda: limit[0]):
            limit[0] = 2
            thread = threading.Thread(target=late_caller)
            thread.start()
            assert admitted.wait(JOIN_SECONDS)
        thread.join(JOIN_SECONDS)

    def test_a_waiter_is_admitted_when_the_limit_grows_without_a_release(self):
        gate = VisionRequestGate()
        limit = _Limit(1)
        admitted = threading.Event()
        waiter = _caller(gate, limit, admitted)
        with gate.slot(lambda: 1):
            waiter.start()
            assert limit.wait_reads(1)
            limit.value = 2
            assert admitted.wait(JOIN_SECONDS), "the grow never admitted the waiter"
        waiter.join(JOIN_SECONDS)

    def test_no_request_is_admitted_after_a_shrink_until_in_flight_is_under_the_new_limit(self):
        gate = VisionRequestGate()
        limit = _Limit(2)
        admitted = threading.Event()
        waiter = _caller(gate, limit, admitted)
        with gate.slot(lambda: 2):
            with gate.slot(lambda: 2):
                waiter.start()
                assert limit.wait_reads(1)
                limit.value = 1
                limit.wait_reads(2)
            reads_after_release = limit.reads
            limit.wait_reads(reads_after_release + 2)
            assert not admitted.is_set(), "admitted with 1 in flight on 1 slot"
        assert admitted.wait(JOIN_SECONDS)
        waiter.join(JOIN_SECONDS)

    def test_a_returning_caller_queues_behind_an_older_waiter(self):
        gate = VisionRequestGate()
        limit = _Limit(1)
        order: list[str] = []
        waiter = threading.Thread(target=_record_entry, args=(gate, limit, order, "waiter"))
        switch_interval = sys.getswitchinterval()
        try:
            with gate.slot(lambda: 1):
                waiter.start()
                limit.wait_reads(2)
                sys.setswitchinterval(JOIN_SECONDS)
            _record_entry(gate, lambda: 1, order, "returning")
        finally:
            sys.setswitchinterval(switch_interval)
        waiter.join(JOIN_SECONDS)
        assert order == ["waiter", "returning"]

    def test_a_release_and_an_admission_each_wake_the_next_waiter(self, monkeypatch):
        monkeypatch.setattr(gate_module, "CANCEL_POLL_SECONDS", 3 * JOIN_SECONDS)
        gate = VisionRequestGate()
        younger_asleep = threading.Event()

        def wait_for_younger_to_sleep() -> None:
            if younger_asleep.is_set():
                return
            if oldest.value == 3:
                assert _wait_sleepers(gate, 1)
                younger_asleep.set()

        oldest, younger = _Limit(1, wait_for_younger_to_sleep), _Limit(1)
        first_in, second_in, hold = threading.Event(), threading.Event(), threading.Event()

        def hold_slot() -> None:
            with gate.slot(oldest):
                first_in.set()
                hold.wait(JOIN_SECONDS)

        first = threading.Thread(target=hold_slot, daemon=True)
        second = _caller(gate, younger, second_in)
        second.daemon = True
        with gate.slot(lambda: 1):
            first.start()
            assert _wait_sleepers(gate, 1)
            second.start()
            assert _wait_sleepers(gate, 2)
            oldest.value = younger.value = 3
        assert first_in.wait(JOIN_SECONDS), "the release never woke the oldest waiter"
        assert younger_asleep.is_set()
        assert second_in.wait(JOIN_SECONDS), "the admission never woke the next waiter"
        hold.set()
        first.join(JOIN_SECONDS)
        second.join(JOIN_SECONDS)

    def test_only_the_oldest_waiter_rereads_the_limit(self, monkeypatch):
        monkeypatch.setattr(gate_module, "CANCEL_POLL_SECONDS", 0.001)
        gate = VisionRequestGate()
        oldest, younger = _Limit(1), _Limit(1)
        first = _caller(gate, oldest, threading.Event())
        second = _caller(gate, younger, threading.Event())
        with gate.slot(lambda: 1):
            first.start()
            oldest.wait_reads(2)
            second.start()
            assert younger.wait_reads(1)
            oldest.wait_reads(oldest.reads + 20)
            assert younger.reads == 1
        first.join(JOIN_SECONDS)
        second.join(JOIN_SECONDS)
        assert not first.is_alive() and not second.is_alive()

    def test_the_limit_is_read_with_the_gate_lock_released(self, monkeypatch):
        monkeypatch.setattr(gate_module, "CANCEL_POLL_SECONDS", 0.001)
        gate = VisionRequestGate()
        owned_at_read: list[bool] = []
        limit = _Limit(1, on_read=lambda: owned_at_read.append(_gate_lock_owned(gate)))
        waiter = _caller(gate, limit, threading.Event())
        with gate.slot(lambda: 1):
            waiter.start()
            limit.wait_reads(5)
        waiter.join(JOIN_SECONDS)
        assert owned_at_read
        assert not any(owned_at_read)

    def test_a_failed_limit_read_takes_no_slot_and_the_next_waiter_enters(self):
        gate = VisionRequestGate()
        limit = _Limit(1)
        admitted = threading.Event()
        waiter = _caller(gate, limit, admitted)

        def failing():
            raise RuntimeError("probe failed")

        with gate.slot(lambda: 1):
            waiter.start()
            assert limit.wait_reads(1)
            with pytest.raises(RuntimeError, match="probe failed"), gate.slot(failing):
                pytest.fail("the gate admitted a caller whose limit read failed")
        assert admitted.wait(JOIN_SECONDS)
        waiter.join(JOIN_SECONDS)
        with gate.slot(lambda: 1):
            pass

    def test_a_failed_reread_raises_to_the_oldest_waiter_and_the_next_one_enters(self):
        gate = VisionRequestGate()
        failing = _Limit(1)
        behind = _Limit(1)
        failed: list[RuntimeError] = []
        admitted = threading.Event()

        def oldest():
            try:
                with gate.slot(failing):
                    pytest.fail("the gate admitted a caller whose limit read failed")
            except RuntimeError as exc:
                failed.append(exc)

        first = threading.Thread(target=oldest)
        second = _caller(gate, behind, admitted)
        with gate.slot(lambda: 1):
            first.start()
            assert failing.wait_reads(2), "the oldest waiter never re-read the limit"
            second.start()
            assert behind.wait_reads(1)
            failing.error = RuntimeError("probe failed")
            first.join(JOIN_SECONDS)
            assert [str(exc) for exc in failed] == ["probe failed"]
        assert admitted.wait(JOIN_SECONDS)
        second.join(JOIN_SECONDS)

    def test_a_waiter_that_fails_wakes_the_next_waiter(self, monkeypatch):
        monkeypatch.setattr(gate_module, "CANCEL_POLL_SECONDS", 3 * JOIN_SECONDS)
        gate = VisionRequestGate()
        next_asleep = threading.Event()
        failing_armed = threading.Event()

        def fail_once_the_next_waiter_sleeps() -> None:
            if failing_armed.is_set():
                assert _wait_sleepers(gate, 1)
                next_asleep.set()

        failing = _Limit(1, fail_once_the_next_waiter_sleeps)
        behind = _Limit(1)
        admitted = threading.Event()

        def oldest() -> None:
            with pytest.raises(RuntimeError, match="probe failed"), gate.slot(failing):
                pytest.fail("the gate admitted a caller whose limit read failed")

        first = threading.Thread(target=oldest, daemon=True)
        second = _caller(gate, behind, admitted)
        second.daemon = True
        with gate.slot(lambda: 1):
            first.start()
            assert _wait_sleepers(gate, 1)
            second.start()
            assert _wait_sleepers(gate, 2)
            failing.error = RuntimeError("probe failed")
            failing_armed.set()
        first.join(JOIN_SECONDS)
        assert next_asleep.is_set()
        assert admitted.wait(JOIN_SECONDS), "the failed waiter never woke the next waiter"
        second.join(JOIN_SECONDS)


class TestVisionSlotLimit:
    @staticmethod
    def _services(monkeypatch, fitted):
        services = mock.MagicMock()
        services.provider.vision_slot_capacity.return_value = fitted
        monkeypatch.setattr(gate_module, "get_services", lambda: services)
        return services

    def test_the_fitted_slots_win_over_the_estimate(self, monkeypatch):
        services = self._services(monkeypatch, 5)
        monkeypatch.setattr(cfg, "vision_replicas", 8)
        monkeypatch.setattr(cfg, "vision_ocr_concurrency", 4)
        assert vision_slot_limit(services.provider) == 5

    def test_before_the_fleet_is_up_it_is_replicas_times_slots(self, monkeypatch):
        services = self._services(monkeypatch, None)
        monkeypatch.setattr("lilbee.providers.fleet.replicas.gpu_device_count", lambda _e: 8)
        monkeypatch.setattr(cfg, "vision_replicas", 8)
        monkeypatch.setattr(cfg, "vision_ocr_concurrency", 4)
        assert vision_slot_limit(services.provider) == 32

    def test_the_estimate_never_falls_below_one_slot(self, monkeypatch):
        services = self._services(monkeypatch, None)
        monkeypatch.setattr("lilbee.providers.fleet.replicas.sizing_device_count", lambda _a: 1)
        monkeypatch.setattr("lilbee.providers.fleet.replicas.resolve_replica_count", lambda *_a: 0)
        monkeypatch.setattr(cfg, "vision_ocr_concurrency", 1)
        assert vision_slot_limit(services.provider) == 1

    @pytest.mark.parametrize("kind", list(ProviderErrorKind), ids=str)
    def test_a_failed_device_probe_sizes_one_replica(self, monkeypatch, kind):
        services = self._services(monkeypatch, None)

        def failing(_engine):
            raise ProviderError("probe failed", kind=kind)

        monkeypatch.setattr("lilbee.providers.fleet.replicas.gpu_device_count", failing)
        monkeypatch.setattr(cfg, "vision_replicas", 0)
        monkeypatch.setattr(cfg, "vision_ocr_concurrency", 3)
        assert vision_slot_limit(services.provider) == 3


class TestEveryVisionRequestIsGated:
    def test_the_ocr_backend_holds_requests_at_the_slot_count(self):
        inside = _Peak()
        full = _hold_until_full(2)

        def ocr_fn(image_bytes, model, prompt, /, *, timeout, cancel):
            inside.enter()
            full.wait()
            inside.leave()
            return "text"

        backend = VisionOcrBackend(
            ocr_fn=ocr_fn, model_ref_fn=lambda: "vendor/glm-ocr", slot_limit_fn=lambda: 2
        )
        _run_all(lambda _index: backend.process_image(b"PNG", _ocr_config()))
        assert inside.peak == 2

    def test_a_page_whose_request_ends_while_it_waits_for_a_slot_is_not_read(self):
        calls: list[bytes] = []

        def ocr_fn(image_bytes, model, prompt, /, *, timeout, cancel):
            calls.append(image_bytes)
            return "text"

        backend = VisionOcrBackend(
            ocr_fn=ocr_fn, model_ref_fn=lambda: "vendor/glm-ocr", slot_limit_fn=lambda: 1
        )
        refused: list[TaskCancelledError] = []

        def page(options):
            try:
                backend.process_image(b"PNG", options)
            except TaskCancelledError as exc:
                refused.append(exc)

        with gate_module.vision_gate.slot(lambda: 1), ocr_request() as request:
            options = _ocr_config(backend_options=backend_options_for(request.token))
            thread = threading.Thread(target=page, args=(options,))
            thread.start()
            assert _wait_sleepers(gate_module.vision_gate, 1)
        thread.join(30)

        assert not thread.is_alive()
        assert len(refused) == 1
        assert calls == []

    def test_a_page_waiting_for_a_slot_is_refused_when_the_run_is_cancelled(self):
        cancel = threading.Event()
        calls: list[bytes] = []

        def ocr_fn(image_bytes, model, prompt, /, *, timeout, cancel):
            calls.append(image_bytes)
            return "text"

        backend = VisionOcrBackend(
            ocr_fn=ocr_fn, model_ref_fn=lambda: "vendor/glm-ocr", slot_limit_fn=lambda: 1
        )
        refused: list[TaskCancelledError] = []

        def page(options):
            try:
                backend.process_image(b"PNG", options)
            except TaskCancelledError as exc:
                refused.append(exc)

        with ocr_request(cancel=cancel) as request, gate_module.vision_gate.slot(lambda: 1):
            options = _ocr_config(backend_options=backend_options_for(request.token))
            thread = threading.Thread(target=page, args=(options,))
            thread.start()
            time.sleep(2 * gate_module.CANCEL_POLL_SECONDS)
            cancel.set()
            thread.join(JOIN_SECONDS)
        assert len(refused) == 1
        assert calls == []
        assert request.cancel_refused.is_set()

    def test_figure_captions_are_held_at_the_slot_count(self):
        inside = _Peak()
        provider = mock.MagicMock()
        provider.vision_slot_capacity.return_value = 2
        full = _hold_until_full(2)

        def vision_ocr(png_bytes, model, prompt, *, timeout, cancel):
            inside.enter()
            full.wait()
            inside.leave()
            return "a chart"

        provider.vision_ocr.side_effect = vision_ocr
        images = [mock.MagicMock(page_number=1, data=b"png")]

        def work(_index):
            figures = _caption_only(images, provider)
            assert [figure.text for figure in figures] == ["a chart"]

        _run_all(work)
        assert inside.peak == 2

    def test_an_unnumbered_image_does_not_stop_the_numbered_ones_after_it(self):
        provider = mock.MagicMock()
        provider.vision_slot_capacity.return_value = 1
        provider.vision_ocr.return_value = "a chart"
        images = [
            mock.MagicMock(page_number=None, data=b"loose"),
            mock.MagicMock(page_number=2, data=b"png"),
        ]
        figures = _caption_only(images, provider)
        assert [(figure.page, figure.text) for figure in figures] == [(2, "a chart")]
        assert provider.vision_ocr.call_count == 1

    def test_a_caption_waiting_for_a_slot_is_refused_when_the_run_is_cancelled(self):
        cancel = threading.Event()
        provider = mock.MagicMock()
        provider.vision_slot_capacity.return_value = 1
        images = [mock.MagicMock(page_number=1, data=b"png")]
        refused: list[TaskCancelledError] = []

        def caption() -> None:
            try:
                _caption_only(images, provider, cancel)
            except TaskCancelledError as exc:
                refused.append(exc)

        with gate_module.vision_gate.slot(lambda: 1):
            thread = threading.Thread(target=caption, daemon=True)
            thread.start()
            time.sleep(2 * gate_module.CANCEL_POLL_SECONDS)
            cancel.set()
            thread.join(JOIN_SECONDS)
        assert len(refused) == 1
        provider.vision_ocr.assert_not_called()


def _ocr_config(backend_options=None):
    from xberg import OcrConfig

    from lilbee.data.types import OcrBackendName

    return OcrConfig(
        backend=OcrBackendName.LILBEE_VISION, vlm_prompt=None, backend_options=backend_options
    )
