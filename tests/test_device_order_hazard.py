"""One device number means one card: CUDA numbers follow bus order, Vulkan numbers join nothing.

The sampler stub answers by driver index with that card's true figure, so a
device that shows a figure other than its own Vulkan reading took it from a card
that no Vulkan number is known to name.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from lilbee.core.config import cfg
from lilbee.data.ingest.adaptive import (
    CONSERVATIVE,
    ControllerState,
    Signals,
    decide,
    make_signal_sampler,
)
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import devices, gpu_hardware, gpu_stats, planning
from lilbee.providers.fleet.devices import FleetDevice, visible_env
from lilbee.providers.fleet.gpu_backends import UtilSample
from lilbee.providers.fleet.gpu_backends.amd import AmdCard
from lilbee.providers.fleet.gpu_stats import GpuStat, probe_gpu_stats
from lilbee.providers.fleet.pci import PciAddress
from lilbee.providers.roles import WorkerRole
from lilbee.server.handlers import gpu_stats_stream

GIB = 1024**3
_VULKAN_FREE = 50 * GIB
_NVIDIA = "NVIDIA GeForce RTX 3090"
_AMD = "AMD Radeon RX 7900"
_INTEL = "Intel Arc A770"
_INSTALL_HINT = object()
# Chat and embed each run a local model, so a plan on two engines is a mixed fleet.
_MODELS = {
    "chat_model": "org/repo/chat.gguf",
    "embedding_model": "org/repo/embed.gguf",
    "reranker_model": "",
}


def _card_free(index: int) -> int:
    return (index + 2) * GIB


def _address(driver_index: int) -> PciAddress:
    return PciAddress(0, driver_index, 0, 0)


def _readings() -> dict[PciAddress, GpuStat]:
    """What the driver prints for each of its eight cards, keyed by the card's bus address."""
    return {
        _address(i): GpuStat(i, 10, _card_free(i), 100 * GIB, pci=_address(i)) for i in range(8)
    }


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """A host with no order or mask variable, a sampler that answers by driver index
    and an NVIDIA driver that answers by bus address, its card ``i`` at address ``i``."""

    def sample(_backend: str, wanted: frozenset[int]) -> dict[int, GpuStat]:
        return {p: GpuStat(p, 10, _card_free(p), 100 * GIB) for p in wanted}

    def amd_cards() -> list[AmdCard]:
        return [AmdCard("", UtilSample(0, 10, None, _card_free(0), 100 * GIB, _address(0)))]

    monkeypatch.setattr(gpu_stats, "_safe_sample", sample)
    monkeypatch.setattr(gpu_stats, "_safe_amd_cards", amd_cards)
    monkeypatch.setattr(gpu_stats, "_safe_samples_by_address", _readings)
    monkeypatch.setattr(gpu_stats, "cuda_addresses", lambda: {i: _address(i) for i in range(8)})
    for var in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(gpu_stats, "vulkan_addresses", dict)
    monkeypatch.setattr(planning, "nvidia_card_rows", lambda: 0)
    monkeypatch.setattr(gpu_hardware, "installed_gpu_counts", Counter)
    for field, ref in _MODELS.items():
        monkeypatch.setattr(cfg, field, ref)
    monkeypatch.setattr(planning, "vision_role_wanted", lambda _ref: False)
    return monkeypatch


def _fleet(*names: str, backend: str = "Vulkan") -> list[FleetDevice]:
    return [FleetDevice(backend, i, n, 100 * GIB, _VULKAN_FREE) for i, n in enumerate(names)]


_RTX_3060 = "NVIDIA GeForce RTX 3060"


def test_memory_vulkan_cards_that_share_a_name_keep_each_vulkan_figure(host) -> None:
    """Two cards of one name have no address to tell them apart, so neither reads a sample."""
    stats = probe_gpu_stats(_fleet(_NVIDIA, _NVIDIA))
    assert [s.free_bytes for s in stats.values()] == [_VULKAN_FREE, _VULKAN_FREE]
    assert [s.utilization_pct for s in stats.values()] == [None, None]


def test_a_vulkan_card_reads_the_card_at_its_own_address_whatever_the_loader_order(host) -> None:
    """Vulkan0 is the card at bus 2 and Vulkan1 the card at bus 1; no index names either."""
    host.setattr(
        gpu_stats, "vulkan_addresses", lambda: {_RTX_3060: _address(2), _NVIDIA: _address(1)}
    )
    stats = probe_gpu_stats(_fleet(_RTX_3060, _NVIDIA))
    assert [s.free_bytes for s in stats.values()] == [_card_free(2), _card_free(1)]
    assert [s.pci for s in stats.values()] == [_address(2), _address(1)]


def test_the_nvidia_card_reads_beside_a_vulkan_device_of_another_vendor(host) -> None:
    host.setattr(gpu_stats, "vulkan_addresses", lambda: {_AMD: _address(3), _NVIDIA: _address(1)})
    stats = probe_gpu_stats(_fleet(_AMD, _NVIDIA))
    assert stats[1].free_bytes == _card_free(1)
    assert stats[1].utilization_pct == 10
    assert stats[0].free_bytes == _VULKAN_FREE
    assert stats[0].utilization_pct is None


def test_a_vulkan_card_the_driver_printed_no_row_for_reads_nothing(host) -> None:
    host.setattr(gpu_stats, "vulkan_addresses", lambda: {_NVIDIA: _address(9)})
    stats = probe_gpu_stats(_fleet(_NVIDIA))
    assert stats[0].free_bytes == _VULKAN_FREE
    assert stats[0].utilization_pct is None


def test_memory_cuda_mask_does_not_apply_to_a_vulkan_number(host) -> None:
    host.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    stats = probe_gpu_stats(_fleet(_NVIDIA, _NVIDIA))
    assert [s.free_bytes for s in stats.values()] == [_VULKAN_FREE, _VULKAN_FREE]


def test_memory_lone_vulkan_device_with_no_address_keeps_its_vulkan_figure(host) -> None:
    """One device with no address does not say which card it is, so no card is named."""
    stats = probe_gpu_stats(_fleet(_NVIDIA))
    assert stats[0].free_bytes == _VULKAN_FREE
    assert stats[0].utilization_pct is None


def test_the_intel_hint_is_silent_for_a_vulkan_device_no_tool_can_name(host) -> None:
    """No Intel reader prints an address, so installing a tool does not give the sample."""
    host.setattr(gpu_stats, "_detect_intel_util_hint", lambda: _INSTALL_HINT)
    for names in ((_INTEL, _INTEL), (_INTEL,)):
        fleet = _fleet(*names)
        missing = {d.index: GpuStat(d.index, None, _VULKAN_FREE, 100 * GIB) for d in fleet}
        assert gpu_stats.intel_util_hint(fleet, missing) is None


def test_memory_cuda_devices_never_ask_the_loader(host) -> None:
    """A CUDA tick starts no Vulkan child."""

    def ask_loader() -> dict[str, PciAddress]:
        raise AssertionError("a CUDA fleet does not need the loader")

    host.setattr(gpu_stats, "vulkan_addresses", ask_loader)
    stats = probe_gpu_stats(_fleet(_NVIDIA, _NVIDIA, backend="CUDA"))
    assert [s.free_bytes for s in stats.values()] == [_card_free(0), _card_free(1)]


def test_memory_cuda_preset_order_reads_the_card_by_bus(host) -> None:
    """The child runs in bus order whatever the parent set, so the driver index is the card."""
    host.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    stats = probe_gpu_stats(_fleet(_NVIDIA, _NVIDIA, backend="CUDA"))
    assert [s.free_bytes for s in stats.values()] == [_card_free(0), _card_free(1)]


def test_a_cuda_mask_reads_the_card_at_the_address_of_its_place(host) -> None:
    """Fleet CUDA1 is the card the mask lists second; its address names the reading."""
    host.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    host.setattr(gpu_stats, "cuda_addresses", lambda: {0: _address(2), 1: _address(3)})
    stats = probe_gpu_stats(_fleet(_NVIDIA, _NVIDIA, backend="CUDA"))
    assert [s.free_bytes for s in stats.values()] == [_card_free(2), _card_free(3)]
    assert [s.pci for s in stats.values()] == [_address(2), _address(3)]


def test_another_backend_is_unaffected(host) -> None:
    host.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    for var in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        host.delenv(var, raising=False)
    stats = probe_gpu_stats(_fleet(_AMD, backend="ROCm"))
    assert stats[0].free_bytes == _card_free(0)


@pytest.fixture
def order_warnings(host, caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    """Warnings of the device module, with the warned-once memory of earlier tests cleared."""
    devices._warn_order_replaced.cache_clear()
    host.setattr("lilbee.providers.fleet.cuda_runtime.cuda_runtime_env", lambda _binary: {})
    caplog.set_level(logging.WARNING, logger=devices.log.name)
    return caplog


_CUDA_ONE = (FleetDevice("CUDA", 1, "n", 8 * GIB, 8 * GIB),)


def _probe_order() -> str:
    return devices._probe_env(Path("/nonexistent/engine"))["CUDA_DEVICE_ORDER"]


@pytest.mark.parametrize("preset", ["FASTEST_FIRST", "fastest_first"])
def test_a_preset_order_is_replaced_with_a_warning_that_names_it(
    host, order_warnings, preset
) -> None:
    host.setenv("CUDA_DEVICE_ORDER", preset)
    assert visible_env(_CUDA_ONE)["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert _probe_order() == "PCI_BUS_ID"
    assert [r.levelno for r in order_warnings.records] == [logging.WARNING]
    assert preset in order_warnings.records[0].getMessage()


def test_the_probe_alone_warns_about_a_preset_order(host, order_warnings) -> None:
    host.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    assert _probe_order() == "PCI_BUS_ID"
    assert "FASTEST_FIRST" in order_warnings.text


@pytest.mark.parametrize("preset", [None, "PCI_BUS_ID", ""], ids=["unset", "bus", "empty"])
def test_the_bus_order_is_set_with_no_warning(host, order_warnings, preset) -> None:
    if preset is not None:
        host.setenv("CUDA_DEVICE_ORDER", preset)
    assert visible_env(_CUDA_ONE)["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert _probe_order() == "PCI_BUS_ID"
    assert order_warnings.records == []


_CHAT, _EMBED = WorkerRole.CHAT, WorkerRole.EMBED
_INPUTS = [
    SimpleNamespace(role=_CHAT, est_vram_bytes=GIB, own_gpu=False),
    SimpleNamespace(role=_EMBED, est_vram_bytes=GIB, own_gpu=False),
]


def _engine(name: str, backend: str, count: int, takes_names: bool) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        binary=lambda: Path(f"/nonexistent/{name}"),
        takes_device_names=takes_names,
        gpu_vendors=None,
        served_roles=frozenset(WorkerRole),
        reading=[FleetDevice(backend, i, "n", 8 * GIB, 8 * GIB) for i in range(count)],
    )


def _unpinnable(host, backend: str, seen: int, cards: int) -> tuple[WorkerRole, ...]:
    """Roles refused for a plan on *backend* that sees *seen* devices on a host of *cards*."""
    first = _engine("first", backend, seen, True)
    other = _engine("other", "CUDA", seen, False)
    cache = SimpleNamespace(get=lambda _b, engine: SimpleNamespace(devices=engine.reading))
    host.setattr(planning, "_read_device_cache", cache)
    host.setattr(planning, "nvidia_card_rows", lambda: cards)
    engines = {_CHAT: first, _EMBED: other}
    on_host = planning.HostCards(first.reading)
    return planning._roles_without_a_pin(_INPUTS, first.reading, engines, None, on_host)


def test_mixed_plan_with_a_mask_hiding_a_card_is_refused(host) -> None:
    host.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert _unpinnable(host, "Vulkan", seen=1, cards=2) == (_EMBED,)


def test_mixed_plan_with_gpu_devices_hiding_a_card_is_refused(host) -> None:
    host.setenv("GGML_VK_VISIBLE_DEVICES", "1")
    host.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert _unpinnable(host, "Vulkan", seen=1, cards=2) == (_EMBED,)


def test_a_planned_card_outside_the_mask_raises_a_provider_error_naming_the_variable(host) -> None:
    """The self-check of pin reach asks visible_env, so the planner raises for a stale mask."""
    host.setenv("CUDA_VISIBLE_DEVICES", "0")
    first = _engine("first", "CUDA", 3, True)
    other = _engine("other", "CUDA", 3, False)
    cache = SimpleNamespace(get=lambda _b, engine: SimpleNamespace(devices=engine.reading))
    host.setattr(planning, "_read_device_cache", cache)
    host.setattr(planning, "nvidia_card_rows", lambda: 3)
    devices_planned = first.reading[1:]
    engines = {_CHAT: first, _EMBED: other}
    on_host = planning.HostCards(first.reading)
    with pytest.raises(ProviderError, match=r"Card index 1 is outside CUDA_VISIBLE_DEVICES='0'"):
        planning._roles_without_a_pin(_INPUTS, devices_planned, engines, None, on_host)


def test_mixed_plan_on_one_card_is_not_refused(host) -> None:
    assert _unpinnable(host, "Vulkan", seen=1, cards=1) == ()


def test_mixed_plan_with_a_failed_driver_read_uses_the_visible_count(host) -> None:
    assert _unpinnable(host, "Vulkan", seen=1, cards=0) == ()
    assert _unpinnable(host, "Vulkan", seen=2, cards=0) == (_EMBED,)


def test_cuda_plan_under_a_mask_is_not_refused(host) -> None:
    host.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert _unpinnable(host, "CUDA", seen=1, cards=2) == ()


def test_a_role_with_no_model_turns_a_refused_mixed_plan_into_one_engine(host) -> None:
    """Embed has no model, so only the chat engine is planned: nothing is mixed to refuse."""
    host.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert _unpinnable(host, "Vulkan", seen=1, cards=2) == (_EMBED,)
    host.setattr(cfg, "embedding_model", "")
    assert _unpinnable(host, "Vulkan", seen=1, cards=2) == ()


def test_a_remote_role_turns_a_refused_mixed_plan_into_one_engine(host) -> None:
    host.setenv("CUDA_VISIBLE_DEVICES", "1")
    host.setattr(cfg, "embedding_model", "openai/embed-model")
    assert _unpinnable(host, "Vulkan", seen=1, cards=2) == ()


def test_a_plan_with_no_visible_device_refuses_nothing(host) -> None:
    assert _unpinnable(host, "Vulkan", seen=0, cards=2) == ()


def test_a_plan_with_one_engine_reads_no_driver_count(host) -> None:
    def read_count() -> int:
        raise AssertionError("one engine needs no driver count")

    host.setattr(planning, "nvidia_card_rows", read_count)
    engine = _engine("only", "Vulkan", 1, True)
    engines = {_CHAT: engine, _EMBED: engine}
    cards = planning.HostCards(engine.reading)
    assert planning._roles_without_a_pin(_INPUTS, engine.reading, engines, None, cards) == ()


def _refusal_text(host, caplog, seen: int, cards: int) -> str:
    """The warning for a role refused on *seen* visible devices of a host of *cards*."""
    first = _engine("first", "Vulkan", seen, True)
    other = _engine("other", "CUDA", seen, False)
    cache = SimpleNamespace(get=lambda _b, engine: SimpleNamespace(devices=engine.reading))
    host.setattr(planning, "_read_device_cache", cache)
    host.setattr(planning, "_roles_that_fit_alone", lambda *_args: set())
    host.setattr(planning, "nvidia_card_rows", lambda: cards)
    placement = SimpleNamespace(
        unplaceable_roles=(_EMBED,), instances=(), swap_classes=(), room_left={}
    )
    with caplog.at_level(logging.WARNING, logger=planning.log.name):
        planning._log_refused_roles(
            placement,
            {_CHAT: "chat-model", _EMBED: "embed-model"},
            {_CHAT: first, _EMBED: other},
            _INPUTS,
            first.reading,
            planning.HostCards(first.reading),
            unified_budget=None,
            capacity={d.index: 8 * GIB for d in first.reading},
        )
    return caplog.text


@pytest.mark.parametrize(
    ("seen", "cards", "count"),
    [(1, 2, 2), (2, 0, 2), (3, 2, 3)],
    ids=["mask-hides-a-card", "driver-read-fails", "more-visible-than-driver-cards"],
)
def test_the_refusal_states_the_count_of_cards_that_caused_it(
    host, caplog, seen: int, cards: int, count: int
) -> None:
    assert f"this computer has {count} GPUs" in _refusal_text(host, caplog, seen, cards)


def _hot_cards(host, fleet: list[FleetDevice]) -> Signals:
    """One tick of the throttle's sampler while every card runs at 99 percent and 90 C."""

    def sample(_backend: str, wanted: frozenset[int]) -> dict[int, GpuStat]:
        return {p: GpuStat(p, 99, _card_free(p), 100 * GIB, temperature_c=90) for p in wanted}

    hot = {
        _address(i): GpuStat(i, 99, _card_free(i), 100 * GIB, temperature_c=90, pci=_address(i))
        for i in range(8)
    }
    named = {d.name: _address(d.index) for d in fleet}

    def amd_cards() -> list[AmdCard]:
        return [AmdCard("", UtilSample(0, 99, 90, _card_free(0), 100 * GIB, _address(0)))]

    host.setattr(gpu_stats, "_safe_sample", sample)
    host.setattr(gpu_stats, "_safe_amd_cards", amd_cards)
    host.setattr(gpu_stats, "_safe_samples_by_address", lambda: hot)
    host.setattr(gpu_stats, "vulkan_addresses", lambda: named)
    host.setattr(psutil, "cpu_percent", lambda interval: 10.0)
    host.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=8, total=10))
    return make_signal_sampler(fleet)(throughput=10.0)


@pytest.mark.parametrize(
    "fleet",
    [
        _fleet(_NVIDIA, _RTX_3060),
        _fleet(_NVIDIA, _RTX_3060, "NVIDIA GeForce RTX 3050"),
        _fleet(_AMD, _NVIDIA),
    ],
    ids=["two-cards", "three-cards", "second-vendor"],
)
def test_hot_cards_on_a_multi_card_vulkan_host_halve_the_permits(host, fleet) -> None:
    signals = _hot_cards(host, fleet)
    assert (signals.gpu_util_pct, signals.gpu_temp_c) == (99.0, 90.0)
    state = ControllerState(permits=8, ewma_tput=10.0, direction=1, cool_down=0)
    assert decide(CONSERVATIVE, state, signals, 1, 16).permits == 4


def test_the_throttle_signal_leaves_the_figures_of_each_card_alone(host) -> None:
    """Two cards of one name have no address, so neither takes the other's heat."""
    fleet = _fleet(_NVIDIA, _NVIDIA)
    _hot_cards(host, fleet)
    host.setattr(gpu_stats, "vulkan_addresses", dict)
    stats = probe_gpu_stats(fleet)
    assert [s.free_bytes for s in stats.values()] == [_VULKAN_FREE, _VULKAN_FREE]
    assert [s.utilization_pct for s in stats.values()] == [None, None]
    assert [s.temperature_c for s in stats.values()] == [None, None]


def test_a_vulkan_intel_device_reads_nothing_by_its_vulkan_number(host) -> None:
    """The vendor tool's index is not the Vulkan number, and no address joins the two yet."""

    def by_index(_backend: str, _wanted: frozenset[int]) -> dict[int, GpuStat]:
        raise AssertionError("a Vulkan number must not name a vendor tool's card")

    host.setattr(gpu_stats, "_safe_sample", by_index)
    host.setattr(gpu_stats, "vulkan_addresses", lambda: {_INTEL: _address(0)})
    stats = probe_gpu_stats(_fleet(_INTEL))
    assert stats[0].utilization_pct is None
    assert stats[0].free_bytes == _VULKAN_FREE


@pytest.mark.parametrize(
    ("name", "reads"), [(_INTEL, False), (_NVIDIA, True)], ids=["intel", "nvidia"]
)
def test_the_stats_stream_never_reads_the_driver_on_its_event_loop(
    host, name: str, reads: bool
) -> None:
    readers: list[int] = []

    def read_cards() -> dict[str, PciAddress]:
        readers.append(threading.get_ident())
        return {}

    host.setattr(gpu_stats, "vulkan_addresses", read_cards)
    host.setattr(gpu_stats, "_shared_sample", {})
    host.setattr(gpu_stats, "_detect_intel_util_hint", lambda: None)
    host.setattr(gpu_stats, "_safe_sample", lambda _backend, _wanted: {})

    async def drive() -> int:
        fleet = _fleet(name)
        _ = [chunk async for chunk in gpu_stats_stream(fleet, interval_s=0, max_ticks=1)]
        return threading.get_ident()

    loop_thread = asyncio.run(drive())
    assert bool(readers) is reads
    assert loop_thread not in readers
