"""Tests for merging vendor SMI samples into the engine device list."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lilbee.providers.fleet import gpu_stats as mod
from lilbee.providers.fleet.gpu_backends import UtilSample
from lilbee.providers.fleet.gpu_backends.amd import AmdCard
from lilbee.providers.fleet.pci import PciAddress


def _address(bus: int) -> PciAddress:
    return PciAddress(0, bus, 0, 0)


def _reading(bus: int, util: int) -> UtilSample:
    return UtilSample(
        index=bus,
        utilization_pct=util,
        free_bytes=1,
        total_bytes=8,
        temperature_c=None,
        pci=_address(bus),
    )


def _cuda(*indices: int) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(index=i, backend="CUDA", name="A40", free_bytes=0, total_bytes=8)
        for i in indices
    ]


@pytest.fixture
def four_cards(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """A driver that prints four cards, the card at bus ``n`` busy ``n * 10`` percent."""
    readings = {_address(n): _reading(n, n * 10) for n in range(1, 5)}
    monkeypatch.setattr(mod, "samples_by_address", lambda: readings)
    return monkeypatch


class TestCudaDevicesJoinTheirReadingByBusAddress:
    """The engine numbers devices after a mask, the driver numbers them before it.

    Each side names the card by its bus address, so the join needs no arithmetic and no
    mask grammar: a mask by index, by uuid or by MIG instance gives the same answer.
    """

    def test_a_masked_fleet_reads_the_cards_the_mask_names(self, four_cards) -> None:
        four_cards.setattr(mod, "cuda_addresses", lambda: {0: _address(3), 1: _address(4)})

        stats = mod.probe_gpu_stats(_cuda(0, 1))

        assert [stats[0].utilization_pct, stats[1].utilization_pct] == [30, 40]
        assert [stats[0].pci, stats[1].pci] == [_address(3), _address(4)]

    def test_a_cuda_device_is_never_joined_by_index(self, four_cards) -> None:
        asked: list[str] = []
        four_cards.setattr(mod, "cuda_addresses", lambda: {0: _address(1), 1: _address(2)})
        four_cards.setattr(mod, "_safe_sample", lambda backend, _i: asked.append(backend) or {})

        mod.probe_gpu_stats(_cuda(0, 1))

        assert asked == []

    def test_a_device_with_no_address_keeps_its_structural_reading(self, four_cards) -> None:
        four_cards.setattr(mod, "cuda_addresses", lambda: {0: _address(1)})

        stats = mod.probe_gpu_stats(_cuda(0, 1))

        assert stats[0].utilization_pct == 10
        assert (stats[1].utilization_pct, stats[1].pci, stats[1].free_bytes) == (None, None, 0)

    def test_an_address_the_driver_printed_no_reading_for_gives_no_value(self, four_cards) -> None:
        four_cards.setattr(mod, "cuda_addresses", lambda: {0: _address(9)})

        stats = mod.probe_gpu_stats(_cuda(0))

        assert (stats[0].utilization_pct, stats[0].pci) == (None, None)

    def test_a_failing_driver_read_gives_no_value(self, four_cards) -> None:
        def broken() -> dict[PciAddress, UtilSample]:
            raise RuntimeError("tool crashed")

        four_cards.setattr(mod, "cuda_addresses", lambda: {0: _address(1)})
        four_cards.setattr(mod, "samples_by_address", broken)

        assert mod.probe_gpu_stats(_cuda(0))[0].utilization_pct is None

    def test_the_stats_of_a_device_carry_no_address_without_a_reading(self) -> None:
        stat = mod.GpuStat(0, None, 1, 2)
        assert stat.pci is None


class TestAMaskDoesNotChangeWhichAmdCardIsRead:
    """The AMD join keys on the bus address, so no visible-devices mask changes the card read."""

    @pytest.fixture(autouse=True)
    def _sampler(self, monkeypatch: pytest.MonkeyPatch) -> list[frozenset[int]]:
        asked: list[frozenset[int]] = []

        def sample(_backend: str, indices: frozenset[int]) -> dict[int, UtilSample]:
            asked.append(indices)
            return {i: UtilSample(i, 77, 1, 2, None) for i in indices}

        card = AmdCard("rx", UtilSample(5, 66, 1, 2, None, _address(3)))
        monkeypatch.setattr(mod, "_safe_sample", sample)
        monkeypatch.setattr(mod, "cards", lambda: [card])
        for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "ONEAPI_DEVICE_SELECTOR"):
            monkeypatch.delenv(var, raising=False)
        self.asked = asked
        return asked

    @staticmethod
    def _amd(backend: str) -> list[SimpleNamespace]:
        return [SimpleNamespace(index=0, backend=backend, name="rx", free_bytes=0, total_bytes=8)]

    @pytest.mark.parametrize("var", ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"])
    @pytest.mark.parametrize("backend", ["ROCm", "HIP"])
    def test_a_mask_reads_the_card_by_its_address(
        self, monkeypatch, var: str, backend: str
    ) -> None:
        monkeypatch.setenv(var, "1,2")

        stat = mod.probe_gpu_stats(self._amd(backend))[0]

        assert (stat.utilization_pct, stat.pci) == (66, _address(3))
        assert self.asked == []

    def test_no_mask_reads_the_same_card(self) -> None:
        assert mod.probe_gpu_stats(self._amd("ROCm"))[0].utilization_pct == 66

    def test_a_failing_tool_leaves_the_card_unread(self, monkeypatch) -> None:
        def broken() -> list[AmdCard]:
            raise RuntimeError("tool crashed")

        monkeypatch.setattr(mod, "cards", broken)

        assert mod.probe_gpu_stats(self._amd("ROCm"))[0].utilization_pct is None

    def test_intel_reads_by_the_engine_index_whatever_the_selector(self, monkeypatch) -> None:
        """ONEAPI_DEVICE_SELECTOR is a selector grammar, not an index list."""
        monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:1,2")

        stats = mod.probe_gpu_stats(self._amd("SYCL"))

        assert stats[0].utilization_pct == 77
        assert self.asked == [frozenset({0})]
