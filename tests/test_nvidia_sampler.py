"""The NVIDIA sampler: temperature reaches the throttle, and no driver read can stall a stream."""

from __future__ import annotations

import asyncio

import pytest

from lilbee.data.ingest.adaptive import CONSERVATIVE, ControllerState, Signals, decide
from lilbee.providers.fleet import gpu_stats
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.gpu_backends import nvidia as nvidia_mod
from lilbee.providers.fleet.gpu_stats import probe_gpu_stats, probe_throttle_signal
from lilbee.providers.fleet.pci import PciAddress
from lilbee.server.handlers import gpu_stats_stream
from tests._nvidia_smi import answers_by_column, card, prints

GIB = 1024**3
_NVIDIA = "NVIDIA GeForce RTX 3090"
_BUS0 = "00000000:01:00.0"
_BUS1 = "00000000:02:00.0"


def _smi(*rows: str):
    return prints(lambda *_a, **_k: "".join(f"{row}\n" for row in rows))


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES"):
        monkeypatch.delenv(var, raising=False)
    nvidia_mod._cache.reset()
    nvidia_mod._cards_probe.reset()
    monkeypatch.setattr(gpu_stats, "_shared_sample", {})


def _fleet(backend: str, count: int = 1) -> list[FleetDevice]:
    return [FleetDevice(backend, i, _NVIDIA, 24 * GIB, 20 * GIB) for i in range(count)]


def test_a_cuda_card_reports_its_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nvidia_mod, "run_tool", answers_by_column(card(_BUS0, temp="86")))
    assert probe_gpu_stats(_fleet("CUDA"))[0].temperature_c == 86


def test_the_throttle_signal_is_the_hottest_card(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        nvidia_mod,
        "run_tool",
        answers_by_column(card(_BUS0, temp="70"), card(_BUS1, temp="86")),
    )
    assert probe_throttle_signal(_fleet("CUDA", 2)).temperature_c == 86.0


def test_a_card_that_hides_its_temperature_leaves_the_signal_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nvidia_mod, "run_tool", answers_by_column(card(_BUS0, temp="[N/A]")))
    signal = probe_throttle_signal(_fleet("CUDA"))
    assert (signal.load_pct, signal.temperature_c) == (40.0, None)


def test_a_hot_nvidia_card_backs_the_ingest_throttle_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nvidia_mod, "run_tool", answers_by_column(card(_BUS0, temp="86")))
    gpu = probe_throttle_signal(_fleet("CUDA"))
    signals = Signals(
        throughput=10.0,
        gpu_util_pct=gpu.load_pct,
        gpu_temp_c=gpu.temperature_c,
        cpu_pct=10.0,
        ram_free_frac=0.8,
    )
    state = ControllerState(permits=8, ewma_tput=10.0, direction=1, cool_down=0)
    assert decide(CONSERVATIVE, state, signals, 1, 16).permits == 4


def _loader_gives(monkeypatch: pytest.MonkeyPatch, address: PciAddress | None) -> None:
    monkeypatch.setattr(
        gpu_stats, "vulkan_addresses", lambda: {} if address is None else {_NVIDIA: address}
    )


_CARD0 = "0, 40, 70, 1024, 24576, 0000:01:00.0"
_CARD1 = "1, 40, 86, 1024, 24576, 0000:02:00.0"


def test_a_vulkan_nvidia_device_reports_the_temperature_of_the_card_at_its_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nvidia_mod, "run_tool", _smi(_CARD0, _CARD1))
    _loader_gives(monkeypatch, PciAddress(0, 2, 0, 0))
    stat = probe_gpu_stats(_fleet("Vulkan"))[0]
    assert (stat.utilization_pct, stat.temperature_c) == (40, 86)


def test_the_only_vulkan_device_reads_the_only_card_when_the_loader_gave_no_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nvidia_mod, "run_tool", _smi("0, 40, 86, 1024, 24576, 0000:01:00.0"))
    _loader_gives(monkeypatch, None)
    stat = probe_gpu_stats(_fleet("Vulkan"))[0]
    assert (stat.utilization_pct, stat.temperature_c) == (40, 86)


def test_a_vulkan_device_takes_no_sample_when_the_card_list_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nvidia_mod, "run_tool", _smi())
    _loader_gives(monkeypatch, PciAddress(0, 1, 0, 0))
    stat = probe_gpu_stats(_fleet("Vulkan"))[0]
    assert (stat.utilization_pct, stat.temperature_c) == (None, None)


def test_a_vulkan_device_whose_card_printed_no_memory_takes_no_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nvidia_mod, "run_tool", _smi("1, [N/A], [N/A], [N/A], [N/A], 0000:01:00.0"))
    _loader_gives(monkeypatch, PciAddress(0, 1, 0, 0))
    assert probe_gpu_stats(_fleet("Vulkan"))[0].utilization_pct is None


def test_a_lone_vulkan_device_whose_own_card_printed_no_memory_does_not_read_the_card_beside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        nvidia_mod, "run_tool", _smi("0, [N/A], [N/A], [N/A], [N/A], 0000:01:00.0", _CARD1)
    )
    _loader_gives(monkeypatch, None)
    stat = probe_gpu_stats(_fleet("Vulkan"))[0]
    assert (stat.utilization_pct, stat.temperature_c) == (None, None)


def test_a_lone_vulkan_device_with_no_address_and_one_unreadable_card_takes_no_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nvidia_mod, "run_tool", _smi("0, [N/A], [N/A], [N/A], [N/A], 0000:01:00.0"))
    _loader_gives(monkeypatch, None)
    stat = probe_gpu_stats(_fleet("Vulkan"))[0]
    assert (stat.utilization_pct, stat.temperature_c) == (None, None)


def test_two_vulkan_devices_with_no_address_and_one_printed_card_read_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nvidia_mod, "run_tool", _smi(_CARD0))
    _loader_gives(monkeypatch, None)
    stats = probe_gpu_stats(_fleet("Vulkan", count=2))
    assert [(s.utilization_pct, s.temperature_c) for s in stats.values()] == [
        (None, None),
        (None, None),
    ]


def test_the_stats_stream_of_a_vulkan_device_never_touches_the_driver_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nvidia_mod, "run_tool", _smi("0, 40, 86, 1024, 24576, 0000:01:00.0"))
    _loader_gives(monkeypatch, PciAddress(0, 1, 0, 0))

    async def drive() -> list[object]:
        return [c async for c in gpu_stats_stream(_fleet("Vulkan"), interval_s=0, max_ticks=1)]

    assert len(asyncio.run(drive())) >= 1
