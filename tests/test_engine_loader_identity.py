"""A card read from the Vulkan loader is the same card as in an engine's own listing."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from lilbee.providers.fleet import gpu_select, planning
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.base import MemoryEstimate, MemoryKind
from lilbee.providers.fleet.engines.ik_llama import IK_LLAMA, IkLlamaAdapter
from lilbee.providers.fleet.gpu_select import PCIVendorID, VkDeviceType, VulkanDevice
from lilbee.providers.fleet.pci import PciAddress
from lilbee.providers.roles import WorkerRole
from tests._fleet_engines import GIB, CardEngine, Role, loader_card, prepare_host

# A measured RTX 3090: the loader's two device-local heaps and llama.cpp's listed total.
LOADER_BYTES = 25769803776 + 257949696
LISTED_BYTES = 24124 * (1 << 20)
NAME = "NVIDIA GeForce RTX 3090"
SLOT_A = PciAddress(0, 0x88, 0, 0)
SLOT_B = PciAddress(0, 0xC1, 0, 0)
UUID_BYTES = bytes.fromhex("e8ef509043012fb584263973b9d98450")
SMI_UUID = "GPU-e8ef5090-4301-2fb5-8426-3973b9d98450"
INTEL = frozenset({PCIVendorID.INTEL})
INTEL_NAME = "Intel(R) Arc(TM) A770 Graphics"
RASTERIZER = VulkanDevice(
    index=1,
    device_type=VkDeviceType.CPU,
    device_name="llvmpipe (LLVM 15.0.7, 256 bits)",
    vendor_id=0x10005,
    vram_bytes=270050246656,
)


@pytest.fixture(autouse=True)
def _clean_snapshot() -> Iterator[None]:
    planning.clear_plan_probe()
    gpu_select.integrated_vulkan_indices.cache_clear()
    yield
    planning.clear_plan_probe()
    gpu_select.integrated_vulkan_indices.cache_clear()


def _loader_reads(
    monkeypatch: pytest.MonkeyPatch,
    *adapters: VulkanDevice,
    vendors: frozenset[PCIVendorID] | None = None,
) -> tuple[FleetDevice, ...]:
    monkeypatch.setattr(gpu_select, "_enumerate_vulkan_devices", lambda: list(adapters))
    return tuple(planning._loader_devices(vendors))


def _listed(
    index: int,
    *,
    name: str = NAME,
    pci: PciAddress | None = None,
    backend: str = "CUDA",
    total: int = LISTED_BYTES,
) -> FleetDevice:
    return FleetDevice(backend, index, name, total, total, pci=pci)


def _read(
    monkeypatch: pytest.MonkeyPatch,
    engine_cards: tuple[FleetDevice, ...],
    planned: tuple[FleetDevice, ...],
) -> tuple[FleetDevice, ...]:
    probe = planning._PlanProbe(
        devices=engine_cards, sizing_budget=0, free_system=0, engine="engine"
    )
    monkeypatch.setattr(planning, "_current_plan_probe", lambda _engine: probe)
    return planning._in_engine_reading(planned, LLAMA, WorkerRole.CHAT)


def test_the_loader_card_carries_the_drivers_uuid_and_bus_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = loader_card(0, LOADER_BYTES, pci=SLOT_A, uuid=UUID_BYTES)
    (card,) = _loader_reads(monkeypatch, adapter, RASTERIZER)
    assert (card.name, card.uuid, card.pci, card.from_loader) == ("", SMI_UUID, SLOT_A, True)


@pytest.mark.parametrize(
    "adapter",
    [
        loader_card(0, LOADER_BYTES),
        replace(loader_card(0, LOADER_BYTES, uuid=UUID_BYTES), vendor_id=0x8086),
    ],
    ids=["no UUID read", "another vendor"],
)
def test_only_an_nvidia_uuid_that_was_read_is_put_on_a_card(
    monkeypatch: pytest.MonkeyPatch, adapter: VulkanDevice
) -> None:
    (card,) = _loader_reads(monkeypatch, adapter)
    assert card.uuid == ""


def test_the_uuid_matches_the_loader_and_nvidia_smi_with_no_bus_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = _loader_reads(monkeypatch, loader_card(0, LOADER_BYTES, uuid=UUID_BYTES))
    smi = (replace(_listed(0, name="other", total=LOADER_BYTES - 4 * GIB), uuid=SMI_UUID),)
    assert _read(monkeypatch, loader, smi) == loader
    assert _read(monkeypatch, smi, loader) == smi


def test_one_card_matches_between_the_loader_and_a_listing_in_both_directions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = _loader_reads(monkeypatch, loader_card(0, LOADER_BYTES, pci=SLOT_A))
    listed = (_listed(0, pci=SLOT_A),)
    assert _read(monkeypatch, loader, listed) == loader
    assert _read(monkeypatch, listed, loader) == listed


def test_the_bus_address_matches_one_card_whatever_the_totals_say(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = _loader_reads(monkeypatch, loader_card(0, LOADER_BYTES, pci=SLOT_A))
    listed = (_listed(0, pci=SLOT_A, total=LOADER_BYTES - 4 * GIB),)
    assert _read(monkeypatch, loader, listed) == loader
    assert _read(monkeypatch, listed, loader) == listed


def test_the_bus_address_matches_one_card_that_two_drivers_name_differently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = _loader_reads(
        monkeypatch,
        loader_card(0, LOADER_BYTES, name="AMD Radeon RX 7900 XTX (RADV NAVI31)", pci=SLOT_A),
    )
    listed = (_listed(0, name="AMD Radeon RX 7900 XTX", pci=SLOT_A, backend="HIP"),)
    assert _read(monkeypatch, loader, listed) == loader


def test_two_equal_cards_are_told_apart_by_their_bus_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loader numbers the two cards in the other order than the listing does."""
    loader = _loader_reads(
        monkeypatch,
        loader_card(0, LOADER_BYTES, pci=SLOT_B),
        loader_card(1, LOADER_BYTES, pci=SLOT_A),
    )
    listed = (_listed(0, pci=SLOT_A), _listed(1, pci=SLOT_B))
    assert _read(monkeypatch, loader, (listed[0],)) == (loader[1],)
    assert _read(monkeypatch, loader, (listed[1],)) == (loader[0],)
    assert _read(monkeypatch, listed, loader) == (listed[1], listed[0])


@pytest.mark.parametrize("side", ["listing", "loader"])
def test_two_equal_cards_with_no_shared_identity_are_refused(
    monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    loader = _loader_reads(
        monkeypatch,
        loader_card(0, LOADER_BYTES, pci=SLOT_A),
        loader_card(1, LOADER_BYTES, pci=SLOT_B),
    )
    listed = tuple(_listed(i, backend="Vulkan") for i in (0, 1))
    engine_cards, planned = (listed, loader) if side == "listing" else (loader, listed)
    with pytest.raises(planning.CardNotListedError, match="lists a different card at device 1"):
        _read(monkeypatch, engine_cards, (planned[1],))


def test_one_listed_card_at_another_bus_address_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = _loader_reads(monkeypatch, loader_card(0, LOADER_BYTES, pci=SLOT_A))
    with pytest.raises(planning.CardNotListedError, match="lists a different card at device 0"):
        _read(monkeypatch, loader, (_listed(0, pci=SLOT_B),))


@pytest.mark.parametrize("side", ["listing", "loader"])
def test_two_equal_cards_of_one_vendor_read_are_refused(
    monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    """A Vulkan listing prints no bus address for a repeated name."""
    adapters = (
        replace(loader_card(i, LOADER_BYTES, name=INTEL_NAME, pci=pci), vendor_id=PCIVendorID.INTEL)
        for i, pci in enumerate((SLOT_A, SLOT_B))
    )
    loader = _loader_reads(monkeypatch, *adapters, vendors=INTEL)
    listed = tuple(_listed(i, name=INTEL_NAME, backend="Vulkan") for i in (0, 1))
    engine_cards, planned = (listed, loader) if side == "listing" else (loader, listed)
    for card in planned:
        with pytest.raises(planning.CardNotListedError, match="cannot tell apart"):
            _read(monkeypatch, engine_cards, (card,))


def test_two_cards_of_one_name_and_two_sizes_are_not_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loader numbers the two cards in the other order than the listing does."""
    big, small = 16 * GIB, 8 * GIB
    adapters = (
        replace(loader_card(i, size, name=INTEL_NAME), vendor_id=PCIVendorID.INTEL)
        for i, size in enumerate((big, small))
    )
    loader = _loader_reads(monkeypatch, *adapters, vendors=INTEL)
    listed = tuple(
        _listed(i, name=INTEL_NAME, backend="Vulkan", total=size)
        for i, size in enumerate((small, big))
    )
    assert _read(monkeypatch, listed, loader) == (listed[1], listed[0])
    assert _read(monkeypatch, loader, listed) == (loader[1], loader[0])


@pytest.mark.parametrize(
    "total",
    [LISTED_BYTES, LOADER_BYTES - GIB // 2],
    ids=["equal twin", "same name, a little smaller"],
)
def test_a_listing_that_may_show_another_card_is_refused(
    monkeypatch: pytest.MonkeyPatch, total: int
) -> None:
    """The listing shows one card, with no identity the loader card shares."""
    loader = _loader_reads(monkeypatch, loader_card(0, LOADER_BYTES))
    shown = (_listed(1, total=total),)
    with pytest.raises(planning.CardNotListedError, match="lists only device 1"):
        _read(monkeypatch, shown, loader)


@pytest.mark.parametrize(
    ("name", "gib", "kind"),
    [
        ("NVIDIA GeForce RTX 4090", 24, VkDeviceType.DISCRETE_GPU),
        ("NVIDIA Tegra Orin", 8, VkDeviceType.INTEGRATED_GPU),
    ],
    ids=["two different cards", "integrated beside discrete"],
)
def test_two_unlike_cards_each_match_their_own_reading(
    monkeypatch: pytest.MonkeyPatch, name: str, gib: int, kind: VkDeviceType
) -> None:
    loader = _loader_reads(
        monkeypatch,
        replace(loader_card(0, gib * GIB, name=name, pci=SLOT_B), device_type=kind),
        loader_card(1, LOADER_BYTES, pci=SLOT_A),
    )
    assert [card.unified for card in loader] == [kind is VkDeviceType.INTEGRATED_GPU, False]
    listed = (
        _listed(0, pci=SLOT_A),
        _listed(1, name=name, pci=SLOT_B, total=gib * GIB, backend="Vulkan"),
    )
    assert _read(monkeypatch, loader, (listed[0],)) == (loader[1],)
    assert _read(monkeypatch, loader, (listed[1],)) == (loader[0],)


def test_a_fleet_of_llama_cpp_and_ik_llama_cpp_on_one_card_plans_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reported fleet: ik_llama.cpp has no listing, so it reads the card from the loader."""
    roles = (Role(WorkerRole.CHAT, 4), Role(WorkerRole.EMBED, 0.5))
    prepare_host(monkeypatch, tmp_path, roles, 32 * GIB)
    monkeypatch.setattr(
        gpu_select,
        "_enumerate_vulkan_devices",
        lambda: [loader_card(0, LOADER_BYTES, pci=SLOT_A)],
    )
    binary = tmp_path / "ik-llama-server"
    binary.write_bytes(b"ik")
    monkeypatch.setattr(IkLlamaAdapter, "binary", lambda _self: binary)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.engine_advertises", lambda _b, _flag: True
    )
    monkeypatch.setattr(
        IkLlamaAdapter,
        "model_meta",
        lambda _self, _path: {"architecture": "fakearch", "context_length": "4096"},
    )
    monkeypatch.setattr(
        IkLlamaAdapter,
        "estimate_memory",
        lambda _self, _request: MemoryEstimate(
            kind=MemoryKind.SIZED,
            device_bytes=4 * GIB,
            host_bytes=0,
            shared_bytes=4 * GIB,
        ),
    )
    listing = CardEngine(
        LLAMA.name,
        tmp_path / "llama-server",
        roles,
        [_listed(0, pci=SLOT_A)],
        takes_device_names=True,
    )
    engines = {WorkerRole.CHAT: IK_LLAMA, WorkerRole.EMBED: listing}
    planning.capture_plan_probe(engines)
    plan = planning.plan_all_launches(engines=engines)
    assert plan.refused_roles == {}
    assert sorted(launch.role for launch in plan.launches) == [WorkerRole.CHAT, WorkerRole.EMBED]
