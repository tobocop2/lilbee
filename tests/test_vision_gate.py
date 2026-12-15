"""Tests for the gate that bounds concurrent vision requests to the vision slot count."""

from __future__ import annotations

import threading
import time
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
from lilbee.data.extract.figures import caption_figures
from lilbee.data.extract.vision_gate import VisionRequestGate, vision_slot_limit
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.runtime.cancellation import TaskCancelledError

WORKERS = 12
JOIN_SECONDS = 10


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

    def test_a_waiter_reads_the_limit_once_however_long_it_waits(self, monkeypatch):
        monkeypatch.setattr(gate_module, "CANCEL_POLL_SECONDS", 0.001)
        gate = VisionRequestGate()
        reads: list[int] = []

        def limit_fn():
            reads.append(1)
            return 1

        def waiter():
            with gate.slot(limit_fn):
                pass

        with gate.slot(lambda: 1):
            thread = threading.Thread(target=waiter)
            thread.start()
            time.sleep(100 * gate_module.CANCEL_POLL_SECONDS)
        thread.join(JOIN_SECONDS)
        assert reads == [1]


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
            figures = caption_figures(images, provider, "m", timeout=0.0, cancel=None)
            assert [figure.caption for figure in figures] == ["a chart"]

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
        figures = caption_figures(images, provider, "m", timeout=0.0, cancel=None)
        assert [(figure.page, figure.caption) for figure in figures] == [(2, "a chart")]
        assert provider.vision_ocr.call_count == 1

    def test_a_caption_waiting_for_a_slot_is_refused_when_the_run_is_cancelled(self):
        cancel = threading.Event()
        provider = mock.MagicMock()
        provider.vision_slot_capacity.return_value = 1
        images = [mock.MagicMock(page_number=1, data=b"png")]
        refused: list[TaskCancelledError] = []

        def caption() -> None:
            try:
                caption_figures(images, provider, "m", timeout=0.0, cancel=cancel)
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
