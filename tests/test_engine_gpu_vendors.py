"""A role on an engine that runs on one vendor's GPUs is never charged to another vendor's card."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from lilbee.app import placement as app_placement
from lilbee.app.engine_choice import BookReading
from lilbee.app.placement import PlacementView, RolePlacementView
from lilbee.cli.placement import placement_app
from lilbee.cli.tui.widgets.fleet_body import FleetBody, _edits_from_view
from lilbee.core.config import cfg
from lilbee.providers.fleet import gpu_select, planning
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.engines.base import MemoryEstimate, MemoryKind
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.engines.openvino import OPENVINO, OpenvinoAdapter, parse_devices
from lilbee.providers.fleet.engines.ovms import OVMS
from lilbee.providers.fleet.gpu_select import PCIVendorID, VkDeviceType, VulkanDevice
from lilbee.providers.fleet.placement import RolePlacement
from lilbee.providers.fleet.placement_spec import PlacementSpec, TargetRefusedError
from lilbee.providers.roles import RoleTarget, RunsOn, WorkerRole
from tests._fleet_engines import GIB, CardEngine, Role, prepare_host

ROLES = (Role(WorkerRole.CHAT, 3.5), Role(WorkerRole.EMBED, 0.3))
SMALL_ROLES = (Role(WorkerRole.CHAT, 1), Role(WorkerRole.EMBED, 0.3))
IGPU_NAME = "Intel(R) UHD Graphics 630 (CFL GT2)"
DGPU_NAME = "NVIDIA GeForce GTX 1650 Ti"
ARC_NAME = "Intel(R) Arc(TM) A380 Graphics (DG2)"
IGPU_BYTES = 7 * GIB
DGPU_BYTES = 4 * GIB

NVIDIA_CUDA = [FleetDevice("CUDA", 0, DGPU_NAME, DGPU_BYTES, DGPU_BYTES)]
IGPU_AND_NVIDIA_VULKAN = [
    FleetDevice("Vulkan", 0, IGPU_NAME, IGPU_BYTES, IGPU_BYTES, unified=True),
    FleetDevice("Vulkan", 1, DGPU_NAME, DGPU_BYTES, DGPU_BYTES),
]

OPENVINO_HYBRID_LIST = (
    "Available devices:\n"
    "  OPENVINO0: GGML_OPENVINO_DEVICE=CPU - cpu (1 MiB, 1 MiB free)\n"
    "  OPENVINO1: GGML_OPENVINO_DEVICE=GPU (selected) - Intel(R) UHD Graphics 630 (iGPU)"
    " (1 MiB, 1 MiB free)\n"
)
OPENVINO_NO_GPU_LIST = (
    "Available devices:\n  OPENVINO0: GGML_OPENVINO_DEVICE=CPU - cpu (1 MiB, 1 MiB free)\n"
)


def _adapter(
    index: int, name: str, vendor: PCIVendorID, vram: int, kind: VkDeviceType
) -> VulkanDevice:
    return VulkanDevice(
        index=index, device_type=kind, device_name=name, vendor_id=vendor, vram_bytes=vram
    )


IGPU = _adapter(0, IGPU_NAME, PCIVendorID.INTEL, IGPU_BYTES, VkDeviceType.INTEGRATED_GPU)
NVIDIA = _adapter(1, DGPU_NAME, PCIVendorID.NVIDIA, DGPU_BYTES, VkDeviceType.DISCRETE_GPU)
ARC = _adapter(0, ARC_NAME, PCIVendorID.INTEL, DGPU_BYTES, VkDeviceType.DISCRETE_GPU)


@pytest.fixture(autouse=True)
def _clean_snapshot() -> Iterator[None]:
    planning.clear_plan_probe()
    gpu_select.integrated_vulkan_indices.cache_clear()
    yield
    planning.clear_plan_probe()
    gpu_select.integrated_vulkan_indices.cache_clear()


def _host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapters: list[VulkanDevice],
    openvino_list: str = OPENVINO_HYBRID_LIST,
    roles: tuple[Role, ...] = ROLES,
) -> None:
    prepare_host(monkeypatch, tmp_path, roles, 32 * GIB)
    monkeypatch.setattr(gpu_select, "_enumerate_vulkan_devices", lambda: list(adapters))
    binary = tmp_path / "openvino-server"
    binary.write_bytes(b"openvino")
    monkeypatch.setattr(OpenvinoAdapter, "binary", lambda _self: binary)
    monkeypatch.setattr(
        OpenvinoAdapter, "_listed", staticmethod(lambda _b: parse_devices(openvino_list))
    )
    chat_bytes = int(roles[0].gib * GIB)
    monkeypatch.setattr(
        OpenvinoAdapter,
        "estimate_memory",
        lambda _self, _request: MemoryEstimate(
            kind=MemoryKind.SIZED,
            device_bytes=chat_bytes,
            host_bytes=0,
            shared_bytes=chat_bytes,
        ),
    )
    monkeypatch.setattr(
        OpenvinoAdapter,
        "model_meta",
        lambda _self, _path: {"architecture": "fakearch", "context_length": "4096"},
    )


def _engines(
    tmp_path: Path,
    devices: list[FleetDevice],
    roles: tuple[Role, ...] = ROLES,
    chat=OPENVINO,
) -> dict:
    llama = CardEngine(
        LLAMA.name, tmp_path / "llama-server", roles, devices, takes_device_names=True
    )
    return {WorkerRole.CHAT: chat, WorkerRole.EMBED: llama}


def _plan(engines: dict) -> planning.FleetPlan:
    planning.capture_plan_probe(engines)
    return planning.plan_all_launches(engines=engines)


def _launch(plan: planning.FleetPlan, role: WorkerRole):
    return next(launch for launch in plan.launches if launch.role is role)


def _assert_chat_on_the_intel_gpu(plan: planning.FleetPlan) -> None:
    assert plan.refused_roles == {}
    chat = _launch(plan, WorkerRole.CHAT)
    assert chat.argv[:2] == ["/usr/bin/env", "GGML_OPENVINO_DEVICE=GPU"]
    assert chat.env_overrides.get("CUDA_VISIBLE_DEVICES") is None


@pytest.mark.parametrize("roles", [ROLES, SMALL_ROLES], ids=["over the card", "fits the card"])
def test_chat_is_not_planned_on_an_nvidia_card_that_openvino_cannot_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, roles: tuple[Role, ...]
) -> None:
    """The reported laptop: the llama.cpp build lists only the NVIDIA card."""
    _host(tmp_path, monkeypatch, [IGPU, NVIDIA], roles=roles)
    plan = _plan(_engines(tmp_path, NVIDIA_CUDA, roles))
    _assert_chat_on_the_intel_gpu(plan)
    assert _launch(plan, WorkerRole.EMBED).env_overrides["CUDA_VISIBLE_DEVICES"] == "0"


def test_chat_is_not_planned_on_an_nvidia_card_that_the_llama_engine_lists_beside_intel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(tmp_path, monkeypatch, [IGPU, NVIDIA])
    plan = _plan(_engines(tmp_path, IGPU_AND_NVIDIA_VULKAN))
    _assert_chat_on_the_intel_gpu(plan)


def test_the_view_shows_chat_on_no_card_of_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(tmp_path, monkeypatch, [IGPU, NVIDIA])
    engines = _engines(tmp_path, NVIDIA_CUDA)
    planning.capture_plan_probe(engines)
    resolved = planning.resolve_placement_plan(None, engines=engines)
    placed = {inst.role: (inst.devices, inst.target) for inst in resolved.instances}
    assert placed[WorkerRole.CHAT] == ((), RoleTarget.GPU)
    assert placed[WorkerRole.EMBED] == ((0,), RoleTarget.GPU)
    assert resolved.unlaunched_roles == {}
    assert resolved.unplaceable_roles == ()


def test_chat_on_the_only_intel_card_is_still_planned_on_that_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One discrete Arc: the two device lists name the same card, so the card is charged."""
    _host(tmp_path, monkeypatch, [ARC], roles=SMALL_ROLES)
    arc = [FleetDevice("Vulkan", 0, ARC_NAME, DGPU_BYTES, DGPU_BYTES)]
    engines = _engines(tmp_path, arc, SMALL_ROLES)
    planning.capture_plan_probe(engines)
    resolved = planning.resolve_placement_plan(None, engines=engines)
    placed = {inst.role: inst.devices for inst in resolved.instances}
    assert placed == {WorkerRole.CHAT: (0,), WorkerRole.EMBED: (0,)}
    _assert_chat_on_the_intel_gpu(planning.plan_all_launches(engines=engines))


def test_a_pin_to_the_nvidia_card_is_still_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(tmp_path, monkeypatch, [IGPU, NVIDIA], roles=SMALL_ROLES)
    monkeypatch.setattr(
        cfg,
        "placement",
        '{"chat": {"devices": [0], "target": "gpu"}, "embed": {"devices": [0], "target": "gpu"}}',
    )
    plan = _plan(_engines(tmp_path, NVIDIA_CUDA, SMALL_ROLES))
    assert [launch.role for launch in plan.launches] == [WorkerRole.EMBED]
    assert "lists a different card at device 0" in plan.refused_roles[WorkerRole.CHAT]


@pytest.mark.parametrize("cards", [1, 2], ids=["one NVIDIA card", "two NVIDIA cards"])
def test_an_openvino_build_that_lists_no_gpu_refuses_chat_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cards: int
) -> None:
    """An NVIDIA computer: chat is refused and embed still runs on an NVIDIA card."""
    _host(tmp_path, monkeypatch, [NVIDIA], openvino_list=OPENVINO_NO_GPU_LIST, roles=SMALL_ROLES)
    devices = [FleetDevice("CUDA", i, DGPU_NAME, DGPU_BYTES, DGPU_BYTES) for i in range(cards)]
    plan = _plan(_engines(tmp_path, devices, SMALL_ROLES))
    assert [launch.role for launch in plan.launches] == [WorkerRole.EMBED]
    assert plan.refused_roles == {
        WorkerRole.CHAT: "chat is set to the GPU, but the openvino engine has no GPU that it "
        "can use on this computer. Set the chat target to cpu, or choose another engine for "
        "this role."
    }


@pytest.mark.parametrize("adapter", [OPENVINO, OVMS], ids=["openvino", "ovms"])
def test_an_intel_engine_reads_only_the_intel_cards_of_the_vulkan_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adapter
) -> None:
    monkeypatch.setattr(gpu_select, "_enumerate_vulkan_devices", lambda: [IGPU, NVIDIA])
    binary = tmp_path / "server"
    binary.write_bytes(b"server")
    devices = planning.resolve_devices(binary, adapter)
    assert [(d.index, d.name, d.total_bytes, d.unified) for d in devices] == [
        (0, IGPU_NAME, IGPU_BYTES, True)
    ]
    assert all(d.from_loader for d in devices)


def test_the_placement_editor_saves_a_gpu_row_that_holds_no_card() -> None:
    rows = (
        RolePlacementView(
            WorkerRole.CHAT, "org/chat.gguf", (), None, 1, "openvino", runs_on=RunsOn.OWN_GPU
        ),
        RolePlacementView(WorkerRole.EMBED, "org/embed.gguf", (0,), None, 1, "llama.cpp"),
    )
    view = PlacementView(gpus=(), roles=rows, unplaceable=(), manual=False, spec_json=None)
    spec = FleetBody._spec_from_editor(SimpleNamespace(_edits=_edits_from_view(view)))
    assert spec.roles[WorkerRole.CHAT] == RolePlacement(devices=(), target=RoleTarget.AUTO)
    assert spec.roles[WorkerRole.EMBED].devices == (0,)


def test_the_plan_keeps_the_nvidia_card_when_the_intel_list_has_less_free_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(tmp_path, monkeypatch, [IGPU, NVIDIA])
    big = [FleetDevice("CUDA", 0, DGPU_NAME, 24 * GIB, 24 * GIB)]
    plan = _plan(_engines(tmp_path, big))
    _assert_chat_on_the_intel_gpu(plan)
    assert _launch(plan, WorkerRole.EMBED).env_overrides["CUDA_VISIBLE_DEVICES"] == "0"


def test_a_cpu_role_counts_the_memory_of_a_role_off_the_cards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Intel GPU shares system memory, so its chat leaves less for a CPU embedder."""
    _host(tmp_path, monkeypatch, [IGPU, NVIDIA])
    monkeypatch.setattr(planning, "total_system_memory", lambda: 3 * GIB)
    spec = PlacementSpec.from_json('{"chat": {"target": "auto"}, "embed": {"target": "cpu"}}')
    engines = _engines(tmp_path, NVIDIA_CUDA)
    planning.capture_plan_probe(engines)
    with pytest.raises(TargetRefusedError, match="embed"):
        planning.resolve_placement_plan(spec, engines=engines)


@pytest.mark.parametrize(
    ("chat_on_the_card", "warned"),
    [(False, []), (True, ["The chat"])],
    ids=["chat on the Intel GPU", "chat on the NVIDIA card"],
)
def test_only_a_role_on_a_card_is_warned_as_spilled_from_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    chat_on_the_card: bool,
    warned: list[str],
) -> None:
    _host(tmp_path, monkeypatch, [IGPU, NVIDIA])
    # Chat is past the 4 GiB card and inside the computer's memory, so it loads and spills.
    monkeypatch.setattr(
        planning,
        "_resident_weights_bytes",
        lambda role, *_a, **_k: 8 * GIB if role is WorkerRole.CHAT else GIB,
    )
    engines = _engines(tmp_path, NVIDIA_CUDA)
    if chat_on_the_card:
        engines[WorkerRole.CHAT] = engines[WorkerRole.EMBED]
    _plan(engines)
    spilled = [r.getMessage() for r in caplog.records if "of GPU memory, so" in r.getMessage()]
    assert [m.split(" model ")[0] for m in spilled] == warned


def _show_output(monkeypatch: pytest.MonkeyPatch, engines: dict) -> str:
    """What `lilbee placement show` prints for the plan of *engines*."""
    reading = BookReading(adapters=engines, notices={})
    monkeypatch.setattr(app_placement, "_planning_engines", lambda: reading)
    result = CliRunner().invoke(placement_app, ["show"])
    assert result.exit_code == 0, result.output
    return " ".join(result.output.split())


def test_placement_show_says_why_chat_is_refused_and_not_that_it_does_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(tmp_path, monkeypatch, [NVIDIA], openvino_list=OPENVINO_NO_GPU_LIST, roles=SMALL_ROLES)
    out = _show_output(monkeypatch, _engines(tmp_path, NVIDIA_CUDA, SMALL_ROLES))
    assert "the openvino engine has no GPU that it can use on this computer" in out
    assert "does not fit" not in out


def test_placement_show_places_chat_on_the_intel_gpu_with_no_complaint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(tmp_path, monkeypatch, [IGPU, NVIDIA])
    out = _show_output(monkeypatch, _engines(tmp_path, NVIDIA_CUDA))
    assert "does not fit" not in out
    assert "no GPU that it can use" not in out
    assert "lists a different card" not in out


def test_a_role_that_does_not_fit_is_not_refused_beside_a_role_off_the_cards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roles = (Role(WorkerRole.CHAT, 1), Role(WorkerRole.EMBED, 2), Role(WorkerRole.RERANK, 2))
    _host(tmp_path, monkeypatch, [IGPU, NVIDIA], roles=roles)
    engines = _engines(tmp_path, NVIDIA_CUDA, roles)
    engines[WorkerRole.RERANK] = engines[WorkerRole.EMBED]
    planning.capture_plan_probe(engines)
    reasons = planning.resolve_placement_plan(None, engines=engines).unplaceable_reasons
    assert "beside the other models (embed)" in reasons[WorkerRole.RERANK]


@pytest.mark.parametrize(
    ("adapters", "off_cards"),
    [([ARC], False), ([IGPU, NVIDIA], True)],
    ids=["Intel card only", "NVIDIA card beside Intel"],
)
def test_a_loader_card_with_no_name_is_matched_to_its_vendor(
    monkeypatch: pytest.MonkeyPatch, adapters: list[VulkanDevice], off_cards: bool
) -> None:
    monkeypatch.setattr(gpu_select, "_enumerate_vulkan_devices", lambda: list(adapters))
    cards = planning._loader_devices(None)
    assert [card.name for card in cards] == [""] * len(adapters)
    assert planning._runs_off_cards(OPENVINO, cards) is off_cards


def test_the_view_says_where_each_role_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(tmp_path, monkeypatch, [IGPU, NVIDIA])
    reading = BookReading(adapters=_engines(tmp_path, NVIDIA_CUDA), notices={})
    monkeypatch.setattr(app_placement, "_planning_engines", lambda: reading)
    rows = app_placement.get_placement().roles
    assert {row.role: row.runs_on for row in rows} == {
        WorkerRole.CHAT: RunsOn.OWN_GPU,
        WorkerRole.EMBED: RunsOn.CARDS,
    }
