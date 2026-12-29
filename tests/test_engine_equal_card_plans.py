"""A role on one of two equal cards starts on that card or is refused with a fix."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from lilbee.app import placement as app_placement
from lilbee.app.engine_choice import BookReading
from lilbee.core.config import cfg
from lilbee.providers.fleet import gpu_select, planning
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.base import EngineAdapter, MemoryEstimate, MemoryKind
from lilbee.providers.fleet.engines.openvino import OPENVINO, OpenvinoAdapter
from lilbee.providers.fleet.gpu_select import PCIVendorID
from lilbee.providers.fleet.openvino_listing import parse_devices
from lilbee.providers.fleet.pci import PciAddress
from lilbee.providers.roles import WorkerRole
from tests._fleet_engines import GIB, CardEngine, Role, loader_card, prepare_host

NV = "NVIDIA GeForce RTX 3090"
OTHER_NV = "NVIDIA GeForce RTX 4090"
ARC = "Intel(R) Arc(TM) A770 Graphics"
SLOTS = (PciAddress(0, 0x88, 0, 0), PciAddress(0, 0xC1, 0, 0))
UUIDS = ("GPU-first", "GPU-second")
BOTH = (Role(WorkerRole.CHAT, 4), Role(WorkerRole.EMBED, 0.5))
TOLD_APART = "cannot tell apart"
OPENVINO_DEVICE = "GGML_OPENVINO_DEVICE=GPU.0"


@pytest.fixture(autouse=True)
def _clean_caches() -> Iterator[None]:
    planning.clear_plan_probe()
    gpu_select.integrated_vulkan_indices.cache_clear()
    yield
    planning.clear_plan_probe()
    gpu_select.integrated_vulkan_indices.cache_clear()


def _host(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    names: tuple[str, ...],
    vendor: PCIVendorID = PCIVendorID.NVIDIA,
) -> None:
    """A computer whose Vulkan loader reports one 24 GiB card for each of *names*."""
    prepare_host(monkeypatch, tmp_path, BOTH, 32 * GIB)
    adapters = [
        replace(loader_card(i, 24 * GIB, name=name), vendor_id=vendor)
        for i, name in enumerate(names)
    ]
    monkeypatch.setattr(gpu_select, "_enumerate_vulkan_devices", lambda: list(adapters))


def _listing(
    backend: str, names: tuple[str, ...], *, free_gib: int, identity: bool = False
) -> list[FleetDevice]:
    return [
        FleetDevice(
            backend,
            i,
            name,
            24 * GIB,
            free_gib * GIB,
            uuid=UUIDS[i] if identity else "",
            pci=SLOTS[i] if identity else None,
        )
        for i, name in enumerate(names)
    ]


def _llama(tmp_path: Path, devices: list[FleetDevice], backend: str = "Vulkan") -> CardEngine:
    return CardEngine(
        LLAMA.name,
        tmp_path / "llama-server",
        BOTH,
        devices,
        takes_device_names=backend == "Vulkan",
    )


def _tei(tmp_path: Path, names: tuple[str, ...]) -> CardEngine:
    """An engine that reads the cards as nvidia-smi does, with both identities."""
    cards = _listing("CUDA", names, free_gib=24, identity=True)
    return CardEngine("tei", tmp_path / "tei-server", BOTH, cards)


def _openvino(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cards: int) -> EngineAdapter:
    """The OpenVINO engine on a computer with *cards* Intel cards."""
    binary = tmp_path / "openvino-server"
    binary.write_bytes(b"ov")
    listing = "Available devices:\n" + "".join(
        f"  OPENVINO{i}: GGML_OPENVINO_DEVICE=GPU.{i} - {ARC} (1 MiB, 1 MiB free)\n"
        for i in range(cards)
    )
    size = MemoryEstimate(MemoryKind.SIZED, 4 * GIB, 0, 4 * GIB)
    meta = {"architecture": "fakearch", "context_length": "4096"}
    monkeypatch.setattr(OpenvinoAdapter, "_installed_tool", lambda _s: binary)
    monkeypatch.setattr(OpenvinoAdapter, "_listed", staticmethod(lambda _b: parse_devices(listing)))
    monkeypatch.setattr(OpenvinoAdapter, "estimate_memory", lambda _s, _r: size)
    monkeypatch.setattr(OpenvinoAdapter, "model_meta", lambda _s, _p: meta)
    return OPENVINO


def _plan(engines: dict[WorkerRole, EngineAdapter]) -> planning.FleetPlan:
    planning.capture_plan_probe(engines)
    return planning.plan_all_launches(engines=engines)


def _started(plan: planning.FleetPlan) -> set[WorkerRole]:
    return {launch.role for launch in plan.launches}


def _spec(monkeypatch: pytest.MonkeyPatch, chat: str, embed: str) -> None:
    monkeypatch.setattr(cfg, "placement", f'{{"chat": {chat}, "embed": {embed}}}')


ON_CARD_ZERO = '{"devices": [0], "target": "gpu"}'
ON_CARD_ONE = '{"devices": [1], "target": "gpu"}'
ON_CPU = '{"target": "cpu"}'


def _one_shown_beside_tei(
    tmp_path: Path, names: tuple[str, ...] = (NV, NV), *, identity: bool = False
) -> dict[WorkerRole, EngineAdapter]:
    """Chat on a Vulkan listing that shows one card, embed on tei, which reads both."""
    llama = _llama(tmp_path, _listing("Vulkan", names[:1], free_gib=23, identity=identity))
    return {WorkerRole.CHAT: llama, WorkerRole.EMBED: _tei(tmp_path, names)}


def test_a_role_on_an_equal_card_the_other_listing_hides_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(monkeypatch, tmp_path, (NV, NV))
    plan = _plan(_one_shown_beside_tei(tmp_path))
    assert _started(plan) == {WorkerRole.CHAT}
    assert plan.refused_roles == {
        WorkerRole.EMBED: (
            "embed is placed on device 0, but this computer has cards that lilbee "
            "cannot tell apart, so it does not know which card the tei engine would use. Set "
            "the embed target to cpu, or use llama.cpp with a GGUF model for every role."
        )
    }


def test_the_placement_view_reports_the_look_alike_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(monkeypatch, tmp_path, (NV, NV))
    engines = _one_shown_beside_tei(tmp_path)
    planning.capture_plan_probe(engines)
    reading = BookReading(adapters=engines, notices={})
    monkeypatch.setattr(app_placement, "_planning_engines", lambda: reading)
    view = app_placement.get_placement()
    assert view.refusal is not None and TOLD_APART in view.refusal
    assert view.refusal_kind is app_placement.PlacementRefusal.REFUSED


def test_the_cpu_target_starts_the_refused_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(monkeypatch, tmp_path, (NV, NV))
    _spec(monkeypatch, ON_CARD_ZERO, ON_CPU)
    plan = _plan(_one_shown_beside_tei(tmp_path))
    assert _started(plan) == {WorkerRole.CHAT, WorkerRole.EMBED}
    assert plan.refused_roles == {}


@pytest.mark.parametrize(
    ("name", "vendor"),
    [(NV, PCIVendorID.NVIDIA), (ARC, PCIVendorID.INTEL)],
    ids=["beside tei", "beside openvino"],
)
def test_llama_for_every_role_starts_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, vendor: PCIVendorID
) -> None:
    _host(monkeypatch, tmp_path, (name, name), vendor)
    llama = _llama(tmp_path, _listing("Vulkan", (name,), free_gib=23))
    plan = _plan({WorkerRole.CHAT: llama, WorkerRole.EMBED: llama})
    assert _started(plan) == {WorkerRole.CHAT, WorkerRole.EMBED}
    assert plan.refused_roles == {}


@pytest.mark.parametrize(
    ("names", "identity"),
    [((NV,), False), ((NV, OTHER_NV), False), ((NV, NV), True)],
    ids=["one card", "two unlike cards", "equal cards with a shared identity"],
)
def test_cards_that_can_be_told_apart_start_both_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...], identity: bool
) -> None:
    _host(monkeypatch, tmp_path, names)
    plan = _plan(_one_shown_beside_tei(tmp_path, names, identity=identity))
    assert _started(plan) == {WorkerRole.CHAT, WorkerRole.EMBED}
    assert plan.refused_roles == {}


def _openvino_chat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, names: tuple[str, ...]
) -> dict[WorkerRole, EngineAdapter]:
    """Chat on OpenVINO, which reads every card, embed on a listing that shows one card."""
    llama = _llama(tmp_path, _listing("Vulkan", names[:1], free_gib=23))
    return {
        WorkerRole.CHAT: _openvino(monkeypatch, tmp_path, len(names)),
        WorkerRole.EMBED: llama,
    }


def test_openvino_beside_a_listing_that_hides_an_equal_intel_card_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(monkeypatch, tmp_path, (ARC, ARC), PCIVendorID.INTEL)
    plan = _plan(_openvino_chat(monkeypatch, tmp_path, (ARC, ARC)))
    assert _started(plan) == {WorkerRole.EMBED}
    assert plan.refused_roles == {
        WorkerRole.CHAT: (
            "chat is placed on device 0, but this computer has cards that lilbee "
            "cannot tell apart, so it does not know which card the openvino engine would use. "
            "Set the chat target to cpu, or use llama.cpp with a GGUF model for every role."
        )
    }


def test_openvino_starts_on_one_intel_card_beside_another_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(monkeypatch, tmp_path, (ARC,), PCIVendorID.INTEL)
    plan = _plan(_openvino_chat(monkeypatch, tmp_path, (ARC,)))
    assert _started(plan) == {WorkerRole.CHAT, WorkerRole.EMBED}


def test_the_cpu_target_starts_openvino_on_two_equal_intel_cards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(monkeypatch, tmp_path, (ARC, ARC), PCIVendorID.INTEL)
    _spec(monkeypatch, ON_CPU, ON_CARD_ZERO)
    plan = _plan(_openvino_chat(monkeypatch, tmp_path, (ARC, ARC)))
    assert _started(plan) == {WorkerRole.CHAT, WorkerRole.EMBED}
    assert plan.refused_roles == {}


@pytest.mark.parametrize("card", [None, ON_CARD_ONE], ids=["no pin", "pinned to card 1"])
def test_openvino_alone_on_two_equal_intel_cards_starts_on_its_first_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, card: str | None
) -> None:
    _host(monkeypatch, tmp_path, (ARC, ARC), PCIVendorID.INTEL)
    if card is not None:
        _spec(monkeypatch, card, ON_CPU)
    openvino = _openvino(monkeypatch, tmp_path, 2)
    plan = _plan({WorkerRole.CHAT: openvino, WorkerRole.EMBED: openvino})
    # OpenVINO serves no embeddings, so only the chat role is of interest here.
    assert WorkerRole.CHAT not in plan.refused_roles
    (chat,) = [launch for launch in plan.launches if launch.role is WorkerRole.CHAT]
    assert OPENVINO_DEVICE in chat.argv


def test_a_mixed_fleet_whose_listing_shows_both_equal_cards_keeps_the_pin_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(monkeypatch, tmp_path, (NV, NV))
    llama = _llama(tmp_path, _listing("Vulkan", (NV, NV), free_gib=23))
    plan = _plan({WorkerRole.CHAT: llama, WorkerRole.EMBED: _tei(tmp_path, (NV, NV))})
    reason = plan.refused_roles[WorkerRole.EMBED]
    assert "cannot be told which one to use" in reason
    assert TOLD_APART not in reason
    assert _started(plan) == {WorkerRole.CHAT}


SPLIT = (Role(WorkerRole.CHAT, 30), Role(WorkerRole.EMBED, 0.5))
ON_BOTH = '{"devices": [0, 1], "target": "gpu"}'


def _large_chat_beside_a_listing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cards: int
) -> dict[WorkerRole, EngineAdapter]:
    """Chat on an engine that reads the loader, embed on a listing with no bus address."""
    names = (NV,) * cards
    _host(monkeypatch, tmp_path, names)
    prepare_host(monkeypatch, tmp_path, SPLIT, 32 * GIB)
    loader = [
        replace(card, pci=PciAddress(0, card.index + 1, 0, 0), from_loader=True)
        for card in _listing("Vulkan", names, free_gib=24)
    ]
    ik = CardEngine(
        "ik_llama.cpp", tmp_path / "ik-server", SPLIT, loader, spans=True, takes_device_names=True
    )
    llama = CardEngine(
        LLAMA.name,
        tmp_path / "llama-server",
        SPLIT,
        _listing("Vulkan", names, free_gib=20),
        spans=True,
        takes_device_names=True,
    )
    return {WorkerRole.CHAT: ik, WorkerRole.EMBED: llama}


@pytest.mark.parametrize("chat", [ON_BOTH, None], ids=["by hand", "split by the plan"])
def test_a_role_on_both_equal_cards_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chat: str | None
) -> None:
    engines = _large_chat_beside_a_listing(monkeypatch, tmp_path, 2)
    if chat is not None:
        _spec(monkeypatch, chat, ON_CPU)
    plan = _plan(engines)
    assert plan.refused_roles == {}
    (launch,) = [launch for launch in plan.launches if launch.role is WorkerRole.CHAT]
    split = launch.argv[launch.argv.index("--tensor-split") + 1]
    assert len(split.split(",")) == 2


def test_a_role_on_two_of_three_equal_cards_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines = _large_chat_beside_a_listing(monkeypatch, tmp_path, 3)
    _spec(monkeypatch, ON_BOTH, ON_CPU)
    plan = _plan(engines)
    assert TOLD_APART in plan.refused_roles[WorkerRole.CHAT]
    assert _started(plan) == {WorkerRole.EMBED}
