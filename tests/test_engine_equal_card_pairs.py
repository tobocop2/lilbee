"""No pair of card readings puts a planned card on another physical card.

Each case holds two readings of the same host and asks, card by card, which card of one
reading a role lands on when it was planned on a card of the other. The answer is the same
physical card or a refusal. A pair that shares a UUID or a bus address gives the same card.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pytest

from lilbee.providers.fleet import gpu_select, planning
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.gpu_select import PCIVendorID, VkDeviceType, VulkanDevice
from lilbee.providers.fleet.pci import PciAddress
from lilbee.providers.roles import WorkerRole

GIB = 1 << 30
MIB = 1 << 20
LOADER_BYTES = 25769803776 + 257949696
LISTED_BYTES = 24124 * MIB
SMI_BYTES = 24576 * MIB
UUIDS = (
    bytes.fromhex("e8ef509043012fb584263973b9d98450"),
    bytes.fromhex("11ef509043012fb584263973b9d98450"),
)
SLOTS = (PciAddress(0, 0x88, 0, 0), PciAddress(0, 0xC1, 0, 0))
INTEL = frozenset({PCIVendorID.INTEL})

Cards = tuple[tuple[str, float], ...]
ONE: Cards = (("NVIDIA GeForce RTX 3090", 1.0),)
DIFFERENT: Cards = (("NVIDIA GeForce RTX 3090", 1.0), ("NVIDIA GeForce RTX 4090", 1.0))
EQUAL: Cards = (("NVIDIA GeForce RTX 3090", 1.0), ("NVIDIA GeForce RTX 3090", 1.0))
ARC: Cards = (
    ("Intel(R) Arc(TM) A770 Graphics", 0.66),
    ("Intel(R) Arc(TM) A770 Graphics", 0.66),
)
CARD_SETS = {"one": ONE, "diff": DIFFERENT, "equal": EQUAL}


@dataclass(frozen=True)
class Loader:
    """The Vulkan loader read: its slot *n* holds physical card ``order[n]``."""

    cards: Cards
    order: tuple[int, ...]
    pci: bool
    uuid: bool = False
    vendor: PCIVendorID = PCIVendorID.NVIDIA
    only: frozenset[PCIVendorID] | None = None

    def devices(self, monkeypatch: pytest.MonkeyPatch) -> tuple[FleetDevice, ...]:
        adapters = [
            VulkanDevice(
                index=slot,
                device_type=VkDeviceType.DISCRETE_GPU,
                device_name=self.cards[card][0],
                vendor_id=self.vendor,
                vram_bytes=int(LOADER_BYTES * self.cards[card][1]),
                device_uuid=UUIDS[card] if self.uuid else b"",
                pci_address=SLOTS[card] if self.pci else None,
            )
            for slot, card in enumerate(self.order)
        ]
        monkeypatch.setattr(gpu_select, "_enumerate_vulkan_devices", lambda: list(adapters))
        gpu_select.integrated_vulkan_indices.cache_clear()
        return tuple(planning._loader_devices(self.only))


@dataclass(frozen=True)
class Listing:
    """A listing of *backend*: its index *n* holds physical card ``order[n]``."""

    cards: Cards
    order: tuple[int, ...]
    backend: str
    pci: bool
    smi: bool = False
    bytes_each: int = 0

    def devices(self, monkeypatch: pytest.MonkeyPatch) -> tuple[FleetDevice, ...]:
        out = []
        for slot, card in enumerate(self.order):
            name, scale = self.cards[card]
            size = self.bytes_each or int((SMI_BYTES if self.smi else LISTED_BYTES) * scale)
            uuid = VulkanDevice(
                index=slot,
                device_type=VkDeviceType.DISCRETE_GPU,
                device_name=name,
                vendor_id=PCIVendorID.NVIDIA,
                vram_bytes=size,
                device_uuid=UUIDS[card],
            ).nvidia_uuid
            out.append(
                FleetDevice(
                    self.backend,
                    slot,
                    name,
                    size,
                    size,
                    uuid=uuid if self.smi else "",
                    pci=SLOTS[card] if self.pci else None,
                )
            )
        return tuple(out)


Side = Loader | Listing


@dataclass(frozen=True)
class Case:
    """Card *k* of the planned reading, started by the engine of the other reading."""

    group: str
    engine: Side
    planned: Side
    k: int


def _pair(out: dict[str, Case], tag: str, group: str, engine: Side, planned: Side) -> None:
    for k in range(len(planned.order)):
        out[f"{tag} [card {k}]"] = Case(group, engine, planned, k)


def _listings(cards: Cards) -> dict[str, Listing]:
    straight = tuple(range(len(cards)))
    return {
        "cuda+pci": Listing(cards, straight, "CUDA", True),
        "cuda-nopci": Listing(cards, straight, "CUDA", False),
        "vk+pci": Listing(cards, straight, "Vulkan", True),
        "vk-nopci": Listing(cards, straight, "Vulkan", False),
        "smi+pci": Listing(cards, straight, "CUDA", True, smi=True),
        "smi-nopci": Listing(cards, straight, "CUDA", False, smi=True),
    }


def _loader_pairs(out: dict[str, Case], label: str, cards: Cards, order: tuple[int, ...]) -> None:
    order_name = "sameorder" if order == tuple(range(len(cards))) else "swapped"
    for name, other in _listings(cards).items():
        flags = [(True, True), (False, False)]
        if other.smi:
            flags = [(True, True), (True, False), (False, True), (False, False)]
        for pci, uuid in flags:
            load = Loader(cards, order, pci, uuid)
            tag = f"{label}/{order_name} loader(pci={int(pci)},uuid={int(uuid)}) x {name}"
            _pair(out, f"{tag} planned=loader", "first", other, load)
            _pair(out, f"{tag} planned=list", "first", load, other)


def _first_set(out: dict[str, Case]) -> None:
    for label, cards in CARD_SETS.items():
        straight = tuple(range(len(cards)))
        _loader_pairs(out, label, cards, straight)
        if len(cards) > 1:
            _loader_pairs(out, label, cards, straight[::-1])
        listings = _listings(cards)
        for a in ("cuda+pci", "cuda-nopci"):
            for b in ("smi+pci", "smi-nopci"):
                tag = f"{label}/sameorder {a} x {b}"
                _pair(out, f"{tag} planned=list", "first", listings[b], listings[a])
                _pair(out, f"{tag} planned=smi", "first", listings[a], listings[b])
    _masked_cases(out)
    _intel_cases(out)
    _window_cases(out)


def _masked_cases(out: dict[str, Case]) -> None:
    masked = {
        "cuda+pci": Listing(EQUAL, (1,), "CUDA", True),
        "vk-nopci": Listing(EQUAL, (1,), "Vulkan", False),
        "vk+pci": Listing(EQUAL, (1,), "Vulkan", True),
    }
    for name, shown in masked.items():
        for pci in (True, False):
            load = Loader(EQUAL, (0, 1), pci)
            tag = f"masked-1of2 loader(pci={int(pci)}) x {name}"
            _pair(out, f"{tag} planned=loader", "first", shown, load)
            _pair(out, f"{tag} planned=list", "first", load, shown)


def _intel_cases(out: dict[str, Case]) -> None:
    for n, label in ((1, "one"), (2, "equal")):
        for pci in (True, False):
            order = tuple(range(n))
            load = Loader(ARC[:n], order, pci, vendor=PCIVendorID.INTEL, only=INTEL)
            listing = Listing(ARC[:n], order, "Vulkan", False)
            tag = f"intel-{label} loader(pci={int(pci)}) x vk-nopci"
            _pair(out, f"{tag} planned=list", "first", load, listing)
            _pair(out, f"{tag} planned=loader", "first", listing, load)


def _window_cases(out: dict[str, Case]) -> None:
    for gib in (0.5, 0.99, 1.01, 2.0):
        for pci in (True, False):
            twins = (ONE[0], ONE[0])
            load = Loader(twins, (0,), pci)
            other = Listing(twins, (1,), "CUDA", pci, bytes_each=int(LOADER_BYTES - gib * GIB))
            tag = f"window second-card-{gib}GiB-smaller loader(pci={int(pci)})"
            _pair(out, tag, "first", other, load)


def _added_set(out: dict[str, Case]) -> None:
    for label, cards in CARD_SETS.items():
        straight = tuple(range(len(cards)))
        for pa in (True, False):
            for pb in (True, False):
                vk = Listing(cards, straight, "Vulkan", pa)
                others = {
                    "smi": Listing(cards, straight, "CUDA", pb, smi=True),
                    "cuda": Listing(cards, straight, "CUDA", pb),
                }
                for name, other in others.items():
                    tag = f"{label}/listings vk(pci={int(pa)}) x {name}(pci={int(pb)})"
                    _pair(out, f"{tag} planned=vk", "added", other, vk)
                    _pair(out, f"{tag} planned=other", "added", vk, other)
    for pci in (True, False):
        for shown in (0, 1):
            load = Loader(ARC, (0, 1), pci, vendor=PCIVendorID.INTEL, only=INTEL)
            one = Listing(ARC, (shown,), "Vulkan", False)
            tag = f"intel-masked shown={shown} loader(pci={int(pci)})"
            _pair(out, f"{tag} planned=loader", "added", one, load)
            _pair(out, f"{tag} planned=list", "added", load, one)
        for n, label in ((1, "one"), (2, "equal")):
            order = tuple(range(n))
            named = Loader(ARC[:n], order, pci, vendor=PCIVendorID.INTEL, only=INTEL)
            bare = Loader(ARC[:n], order, pci, vendor=PCIVendorID.INTEL)
            tag = f"intel-{label} loaders(pci={int(pci)})"
            _pair(out, f"{tag} named-read planned=all-read", "added", named, bare)
            _pair(out, f"{tag} all-read planned=named-read", "added", bare, named)


def _table() -> dict[str, Case]:
    out: dict[str, Case] = {}
    _first_set(out)
    _added_set(out)
    return out


TABLE = _table()


def outcome(case: Case, monkeypatch: pytest.MonkeyPatch) -> tuple[str, bool]:
    """``same``, ``refused`` or ``other-card``, and whether the two readings share an identity."""
    engine_cards = case.engine.devices(monkeypatch)
    planned = case.planned.devices(monkeypatch)
    probe = planning._PlanProbe(devices=engine_cards, sizing_budget=0, free_system=0, engine="e")
    monkeypatch.setattr(planning, "_current_plan_probe", lambda _engine: probe)
    card = planned[case.k]
    physical = case.planned.order[case.k]
    twins = [d for d, p in zip(engine_cards, case.engine.order, strict=True) if p == physical]
    shared = any((card.uuid and d.uuid) or (card.pci and d.pci) for d in twins)
    try:
        (hit,) = planning._in_engine_reading((card,), LLAMA, WorkerRole.CHAT)
    except planning.CardNotListedError:
        return "refused", shared
    same = case.engine.order[engine_cards.index(hit)] == physical
    return ("same" if same else "other-card"), shared


@pytest.fixture(autouse=True)
def _clean_caches() -> Iterator[None]:
    planning.clear_plan_probe()
    gpu_select.integrated_vulkan_indices.cache_clear()
    yield
    planning.clear_plan_probe()
    gpu_select.integrated_vulkan_indices.cache_clear()


def test_the_table_has_the_reviewed_size() -> None:
    groups = [case.group for case in TABLE.values()]
    assert (groups.count("first"), groups.count("added")) == (366, 104)


@pytest.mark.parametrize("name", list(TABLE))
def test_a_planned_card_is_the_same_card_or_a_refusal(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, shared = outcome(TABLE[name], monkeypatch)
    assert result in ({"same"} if shared else {"same", "refused"})


def _look_alikes(case: Case) -> bool:
    """Whether either reading holds two cards with the planned card's name."""
    name = case.planned.cards[case.planned.order[case.k]][0]
    return any([c[0] for c in side.cards].count(name) > 1 for side in (case.engine, case.planned))


def _reading_kind(side: Side) -> tuple[bool, str]:
    """The index space of a reading: the loader, or one backend's listing."""
    return (True, "") if isinstance(side, Loader) else (False, side.backend)


@pytest.mark.parametrize("name", list(TABLE))
def test_look_alikes_match_only_by_a_shared_identity_or_one_reading(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = TABLE[name]
    result, shared = outcome(case, monkeypatch)
    guessable = _look_alikes(case) and _reading_kind(case.engine) != _reading_kind(case.planned)
    assert shared or not guessable or result == "refused"
