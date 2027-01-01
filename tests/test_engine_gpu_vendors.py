"""A role on an engine that runs on one vendor's GPUs is never charged to another vendor's card."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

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
from lilbee.providers.fleet.engines.openvino import OPENVINO, OpenvinoAdapter
from lilbee.providers.fleet.engines.ovms import OVMS
from lilbee.providers.fleet.gpu_select import PCIVendorID, VkDeviceType, VulkanDevice
from lilbee.providers.fleet.openvino_listing import parse_devices
from lilbee.providers.fleet.placement import RolePlacement
from lilbee.providers.fleet.placement_spec import PlacementSpec, TargetRefusedError
from lilbee.providers.roles import RoleTarget, RunsOn, WorkerRole
from tests._fleet_editor import editor_spec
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
AMD_NAME = "AMD Radeon 780M Graphics (RADV PHOENIX)"
AMD = _adapter(0, AMD_NAME, PCIVendorID.AMD, IGPU_BYTES, VkDeviceType.INTEGRATED_GPU)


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
    monkeypatch.setattr(OpenvinoAdapter, "_installed_tool", lambda _self: binary)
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


_NO_GPU_TEXT = (
    "chat: the openvino engine has no GPU that it can use on this computer. "
    "Choose another engine for this role."
)


@pytest.mark.parametrize(
    ("adapters", "devices"),
    [
        ([NVIDIA], [FleetDevice("CUDA", 0, DGPU_NAME, DGPU_BYTES, DGPU_BYTES)]),
        (
            [NVIDIA],
            [FleetDevice("CUDA", i, DGPU_NAME, DGPU_BYTES, DGPU_BYTES) for i in range(2)],
        ),
        ([AMD], [FleetDevice("Vulkan", 0, AMD_NAME, IGPU_BYTES, IGPU_BYTES, unified=True)]),
    ],
    ids=["one NVIDIA card", "two NVIDIA cards", "one AMD integrated GPU"],
)
def test_an_openvino_build_that_lists_no_gpu_refuses_chat_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapters: list[VulkanDevice],
    devices: list[FleetDevice],
) -> None:
    """No Intel GPU: chat is refused with no CPU advice, and embed still runs."""
    _host(tmp_path, monkeypatch, adapters, openvino_list=OPENVINO_NO_GPU_LIST, roles=SMALL_ROLES)
    plan = _plan(_engines(tmp_path, devices, SMALL_ROLES))
    assert [launch.role for launch in plan.launches] == [WorkerRole.EMBED]
    assert plan.refused_roles == {WorkerRole.CHAT: _NO_GPU_TEXT}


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


def _editor_spec(view: PlacementView) -> PlacementSpec:
    """The spec the Fleet editor builds from *view* with nothing saved."""
    body = FleetBody()
    body._edits = _edits_from_view(view, {})
    return editor_spec(body)


def test_the_placement_editor_saves_a_gpu_row_that_holds_no_card() -> None:
    rows = (
        RolePlacementView(
            WorkerRole.CHAT, "org/chat.gguf", (), None, 1, "openvino", runs_on=RunsOn.OWN_GPU
        ),
        RolePlacementView(WorkerRole.EMBED, "org/embed.gguf", (0,), None, 1, "llama.cpp"),
    )
    view = PlacementView(gpus=(), roles=rows, unplaceable=(), manual=False, spec_json=None)
    spec = _editor_spec(view)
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


def _vulkan(index: int, name: str, gib: int, unified: bool = False) -> FleetDevice:
    return FleetDevice("Vulkan", index, name, gib * GIB, gib * GIB, unified=unified)


ARC_16 = _adapter(0, ARC_NAME, PCIVendorID.INTEL, 16 * GIB, VkDeviceType.DISCRETE_GPU)
NV_1 = _adapter(1, DGPU_NAME, PCIVendorID.NVIDIA, 4 * GIB, VkDeviceType.DISCRETE_GPU)
AMD_1 = _adapter(1, AMD_NAME, PCIVendorID.AMD, IGPU_BYTES, VkDeviceType.INTEGRATED_GPU)
IGPU_2 = _adapter(2, IGPU_NAME, PCIVendorID.INTEL, IGPU_BYTES, VkDeviceType.INTEGRATED_GPU)
ARC_LINE = _vulkan(0, ARC_NAME, 16)
BESIDE_ARC = {
    "NVIDIA": ([ARC_16, NV_1], [ARC_LINE, _vulkan(1, DGPU_NAME, 4)]),
    "AMD integrated": ([ARC_16, AMD_1], [ARC_LINE, _vulkan(1, AMD_NAME, 7, unified=True)]),
}
CHAT_ON_THE_ARC = '{"chat": {"devices": [0], "target": "gpu"}, "embed": {"target": "%s"}}'


def _arc_engines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapters: list[VulkanDevice],
    devices: list[FleetDevice],
    *gib: float,
    ram: int = 32,
    chat_weights: int | None = None,
) -> tuple[dict, tuple[Role, ...]]:
    """A host of *adapters*: chat on OpenVINO and embed on llama.cpp, sized *gib* each."""
    chat, embed = gib
    roles = (Role(WorkerRole.CHAT, chat), Role(WorkerRole.EMBED, embed))
    _host(tmp_path, monkeypatch, adapters, roles=roles)
    monkeypatch.setattr(planning, "total_system_memory", lambda: ram * GIB)
    monkeypatch.setattr(planning.model_cache, "total_system_memory", lambda: ram * GIB)
    monkeypatch.setattr(planning.model_cache, "free_system_memory", lambda: ram * GIB)
    if chat_weights is not None:
        monkeypatch.setattr(
            planning,
            "_resident_weights_bytes",
            lambda role, *_a, **_k: chat_weights * GIB if role is WorkerRole.CHAT else GIB,
        )
    return _engines(tmp_path, devices, roles), roles


def _resolve(engines: dict, spec: str | None = None):
    planning.capture_plan_probe(engines)
    return planning.resolve_placement_plan(
        None if spec is None else PlacementSpec.from_json(spec), engines=engines
    )


def _cards_of_roles(resolved) -> dict[WorkerRole, list[tuple[int, ...]]]:
    held: dict[WorkerRole, list[tuple[int, ...]]] = {}
    for inst in resolved.instances:
        held.setdefault(inst.role, []).append(inst.devices)
    return held


@pytest.mark.parametrize("computer", BESIDE_ARC)
def test_the_only_intel_card_is_not_filled_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, computer: str
) -> None:
    """Two 10 GiB models and one 16 GiB Arc card: one of them is refused."""
    engines, _roles = _arc_engines(tmp_path, monkeypatch, *BESIDE_ARC[computer], 10, 10)
    resolved = _resolve(engines)
    assert _cards_of_roles(resolved) == {WorkerRole.EMBED: [(0,)]}
    assert resolved.unplaceable_roles == (WorkerRole.CHAT,)


@pytest.mark.parametrize("computer", BESIDE_ARC)
def test_the_memory_of_the_only_intel_card_is_room_for_its_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, computer: str
) -> None:
    """12 GiB of weights and 8 GiB of system memory: the 16 GiB Arc card holds them."""
    engines, _roles = _arc_engines(
        tmp_path, monkeypatch, *BESIDE_ARC[computer], 12, 0.3, ram=8, chat_weights=12
    )
    plan = _plan(engines)
    assert plan.refused_roles == {}
    assert _cards_of_roles(_resolve(engines))[WorkerRole.CHAT] == [(0,)]
    assert WorkerRole.CHAT in [launch.role for launch in plan.launches]


@pytest.mark.parametrize("computer", BESIDE_ARC)
def test_a_refusal_names_the_role_pinned_to_the_arc_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, computer: str
) -> None:
    engines, _roles = _arc_engines(tmp_path, monkeypatch, *BESIDE_ARC[computer], 10, 10)
    with pytest.raises(TargetRefusedError) as refused:
        _resolve(engines, CHAT_ON_THE_ARC % "auto")
    assert "memory left beside chat. Use" in refused.value.reasons[WorkerRole.EMBED]


TWO_INTEL = (
    [ARC_16, NV_1, IGPU_2],
    [ARC_LINE, _vulkan(1, DGPU_NAME, 4), _vulkan(2, IGPU_NAME, 7, unified=True)],
)


@pytest.mark.parametrize("computer", BESIDE_ARC.values(), ids=BESIDE_ARC)
def test_a_role_pinned_to_the_arc_card_is_sized_against_that_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, computer: tuple
) -> None:
    engines, _roles = _arc_engines(
        tmp_path, monkeypatch, *computer, 12, 0.3, ram=8, chat_weights=12
    )
    monkeypatch.setattr(cfg, "placement", CHAT_ON_THE_ARC % "cpu")
    plan = _plan(engines)
    assert plan.refused_roles == {}
    assert sorted(launch.role for launch in plan.launches) == [WorkerRole.CHAT, WorkerRole.EMBED]


ARC_580 = _adapter(
    2, "Intel(R) Arc(TM) B580", PCIVendorID.INTEL, 12 * GIB, VkDeviceType.DISCRETE_GPU
)
TWO_ARCS = (
    [ARC_16, NV_1, ARC_580],
    [ARC_LINE, _vulkan(1, DGPU_NAME, 4), _vulkan(2, "Intel(R) Arc(TM) B580", 12)],
)


@pytest.mark.parametrize(
    ("computer", "card"),
    [
        (TWO_INTEL, 0),
        (TWO_ARCS, 0),
        (TWO_ARCS, 2),
        (([ARC_16, NV_1, IGPU_2], [ARC_LINE, _vulkan(1, DGPU_NAME, 4)]), 0),
        (([ARC_16, NV_1], TWO_INTEL[1]), 0),
    ],
    ids=[
        "beside the integrated one",
        "first of two",
        "second of two",
        "integrated one unlisted",
        "integrated one not in the loader",
    ],
)
def test_a_pin_to_a_card_the_engine_may_not_start_on_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, computer: tuple, card: int
) -> None:
    engines, _roles = _arc_engines(tmp_path, monkeypatch, *computer, 1, 0.3)
    with pytest.raises(TargetRefusedError) as refused:
        _resolve(engines, CHAT_ON_THE_ARC.replace("[0]", f"[{card}]") % "auto")
    assert refused.value.reasons == {WorkerRole.CHAT: f"chat: {planning._PIN_REFUSED}"}


def test_a_pin_to_the_integrated_one_of_two_intel_gpus_holds_that_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines, _roles = _arc_engines(tmp_path, monkeypatch, *TWO_INTEL, 1, 0.3)
    spec = CHAT_ON_THE_ARC.replace("[0]", "[2]") % "auto"
    assert _cards_of_roles(_resolve(engines, spec))[WorkerRole.CHAT] == [(2,)]


@pytest.mark.parametrize(
    "computer",
    [TWO_INTEL, ([ARC_16, NV_1, IGPU_2], [ARC_LINE, _vulkan(1, DGPU_NAME, 4)])],
    ids=["both listed", "the integrated one only in the loader"],
)
def test_with_two_intel_gpus_the_role_holds_no_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, computer: tuple
) -> None:
    engines, _roles = _arc_engines(tmp_path, monkeypatch, *computer, 1, 0.3)
    assert _cards_of_roles(_resolve(engines))[WorkerRole.CHAT] == [()]


def test_a_build_that_lists_no_gpu_does_not_take_the_arc_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(
        tmp_path,
        monkeypatch,
        [ARC_16, NV_1],
        openvino_list=OPENVINO_NO_GPU_LIST,
        roles=SMALL_ROLES,
    )
    devices = [ARC_LINE, _vulkan(1, DGPU_NAME, 4)]
    plan = _plan(_engines(tmp_path, devices, SMALL_ROLES))
    assert plan.refused_roles == {WorkerRole.CHAT: _NO_GPU_TEXT}


def test_a_role_that_takes_only_the_arc_card_picks_before_a_role_that_takes_any(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nv = _adapter(1, DGPU_NAME, PCIVendorID.NVIDIA, 12 * GIB, VkDeviceType.DISCRETE_GPU)
    engines, _roles = _arc_engines(
        tmp_path, monkeypatch, [ARC_16, nv], [ARC_LINE, _vulkan(1, DGPU_NAME, 12)], 9, 10
    )
    resolved = _resolve(engines)
    assert _cards_of_roles(resolved) == {WorkerRole.CHAT: [(0,)], WorkerRole.EMBED: [(1,)]}


def _bigger_nvidia(gib: int) -> tuple[list[VulkanDevice], list[FleetDevice]]:
    nv = _adapter(1, DGPU_NAME, PCIVendorID.NVIDIA, gib * GIB, VkDeviceType.DISCRETE_GPU)
    return [ARC_16, nv], [ARC_LINE, _vulkan(1, DGPU_NAME, gib)]


def test_the_refusal_of_a_role_on_the_arc_card_gives_the_figures_of_that_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roles = (Role(WorkerRole.CHAT, 10), Role(WorkerRole.EMBED, 13), Role(WorkerRole.RERANK, 5))
    adapters, devices = _bigger_nvidia(12)
    _host(tmp_path, monkeypatch, adapters, roles=roles)
    engines = _engines(tmp_path, devices, roles)
    engines[WorkerRole.RERANK] = engines[WorkerRole.EMBED]
    reason = _resolve(engines).unplaceable_reasons[WorkerRole.CHAT]
    assert "the GPU with the most room has 1.4 GiB left" in reason
    assert "beside the other models (embed)" in reason


def test_a_model_past_the_arc_card_is_refused_with_the_size_of_that_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines, _roles = _arc_engines(tmp_path, monkeypatch, *_bigger_nvidia(24), 20, 1)
    reason = _resolve(engines).unplaceable_reasons[WorkerRole.CHAT]
    assert "more than any one GPU can hold (14.4 GiB usable)" in reason


@pytest.mark.parametrize("chat_engine", ["llama.cpp", "openvino"], ids=["mixed", "one engine"])
def test_each_replica_of_an_intel_role_stays_on_the_arc_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chat_engine: str
) -> None:
    roles = (Role(WorkerRole.CHAT, 1), Role(WorkerRole.EMBED, 1, replicas=2))
    adapters, devices = _bigger_nvidia(24)
    _host(tmp_path, monkeypatch, adapters, roles=roles)
    llama = _engines(tmp_path, devices, roles)[WorkerRole.EMBED]
    engines = {
        WorkerRole.CHAT: llama if chat_engine == "llama.cpp" else OPENVINO,
        WorkerRole.EMBED: OPENVINO,
    }
    planning.capture_plan_probe({**engines, WorkerRole.RERANK: llama})
    resolved = planning.resolve_placement_plan(None, engines=engines)
    assert _cards_of_roles(resolved)[WorkerRole.EMBED] == [(0,), (0,)]


def test_a_model_pinned_past_the_arc_card_is_warned_as_spilled_from_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """18 GiB of weights is past the 16 GiB Arc card, though inside both cards together."""
    engines, _roles = _arc_engines(
        tmp_path, monkeypatch, *_bigger_nvidia(24), 10, 0.3, chat_weights=18
    )
    monkeypatch.setattr(cfg, "placement", CHAT_ON_THE_ARC % "auto")
    _plan(engines)
    spilled = [r.getMessage() for r in caplog.records if "of GPU memory, so" in r.getMessage()]
    assert [m.split(" model ")[0] for m in spilled] == ["The chat"]
    assert "has 16.0 GiB of GPU memory" in spilled[0]


def test_an_intel_role_on_a_computer_with_one_pool_is_charged_to_the_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roles = (Role(WorkerRole.CHAT, 10), Role(WorkerRole.EMBED, 10))
    _host(tmp_path, monkeypatch, [AMD, IGPU_2], roles=roles)
    devices = [_vulkan(0, AMD_NAME, 16, unified=True)]
    resolved = _resolve(_engines(tmp_path, devices, roles))
    assert resolved.unplaceable_roles == (WorkerRole.CHAT,)


def test_an_explicit_count_gives_that_many_servers_on_the_engines_own_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roles = (Role(WorkerRole.CHAT, 1), Role(WorkerRole.EMBED, 1, replicas=2))
    _host(tmp_path, monkeypatch, [IGPU, NVIDIA], roles=roles)
    llama = _engines(tmp_path, NVIDIA_CUDA, roles)[WorkerRole.EMBED]
    engines = {WorkerRole.CHAT: llama, WorkerRole.EMBED: OPENVINO}
    planning.capture_plan_probe(engines)
    resolved = planning.resolve_placement_plan(None, engines=engines)
    assert _cards_of_roles(resolved)[WorkerRole.EMBED] == [(), ()]


def test_the_free_memory_of_an_intel_card_is_the_drivers_figure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arc = VulkanDevice(
        index=0,
        device_type=VkDeviceType.DISCRETE_GPU,
        device_name=ARC_NAME,
        vendor_id=PCIVendorID.INTEL,
        vram_bytes=16 * GIB,
        free_bytes=3 * GIB,
    )
    monkeypatch.setattr(gpu_select, "_enumerate_vulkan_devices", lambda: [arc])
    cards = planning._loader_devices(OPENVINO.gpu_vendors)
    assert [(c.total_bytes, c.free_bytes) for c in cards] == [(16 * GIB, 3 * GIB)]


@pytest.mark.parametrize("kind", [VkDeviceType.VIRTUAL_GPU, VkDeviceType.CPU])
def test_an_intel_adapter_that_is_not_a_gpu_is_not_a_card(
    monkeypatch: pytest.MonkeyPatch, kind: VkDeviceType
) -> None:
    adapter = _adapter(0, ARC_NAME, PCIVendorID.INTEL, DGPU_BYTES, kind)
    monkeypatch.setattr(gpu_select, "_enumerate_vulkan_devices", lambda: [adapter])
    assert gpu_select.vulkan_adapters_of(frozenset({PCIVendorID.INTEL})) == []


@pytest.mark.parametrize(
    ("runs_on", "swap_classes"),
    [
        (RunsOn.SHARED_POOL, ()),
        (RunsOn.CPU, ()),
        (RunsOn.NPU, ()),
        (RunsOn.CARDS, (frozenset({WorkerRole.CHAT, WorkerRole.VISION}),)),
    ],
    ids=["shared pool", "cpu", "npu", "a role that shares a server"],
)
def test_the_placement_editor_leaves_a_row_with_no_cards_of_its_own_to_the_planner(
    runs_on: RunsOn, swap_classes: tuple[frozenset[WorkerRole], ...]
) -> None:
    cards = (0,) if runs_on is RunsOn.CARDS else ()
    rows = (
        RolePlacementView(
            WorkerRole.CHAT, "org/chat.gguf", cards, None, 1, "llama.cpp", runs_on=runs_on
        ),
    )
    view = PlacementView(
        gpus=(),
        roles=rows,
        unplaceable=(),
        manual=False,
        spec_json=None,
        swap_classes=swap_classes,
    )
    spec = _editor_spec(view)
    assert spec.roles[WorkerRole.CHAT] == RolePlacement(devices=(), target=RoleTarget.AUTO)


@pytest.mark.parametrize("computer", BESIDE_ARC)
def test_a_pin_of_an_intel_role_to_the_other_card_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, computer: str
) -> None:
    engines, _roles = _arc_engines(tmp_path, monkeypatch, *BESIDE_ARC[computer], 1, 0.3)
    monkeypatch.setattr(cfg, "placement", CHAT_ON_THE_ARC.replace("[0]", "[1]") % "auto")
    plan = _plan(engines)
    assert list(plan.refused_roles) == [WorkerRole.CHAT]
    assert "lists only device 0" in plan.refused_roles[WorkerRole.CHAT]


PINS_WITHOUT_A_TARGET = '{"chat": {"devices": [0]}, "embed": {"devices": [1]}}'


def _replaced_pins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ram: int) -> dict:
    """Chat on OpenVINO with 12 GiB of weights, and an embed pin that no engine takes."""
    adapters = [IGPU, NVIDIA]
    devices = [_vulkan(0, IGPU_NAME, 8, unified=True), _vulkan(1, DGPU_NAME, 24)]
    engines, _roles = _arc_engines(
        tmp_path, monkeypatch, adapters, devices, 12, 1, ram=ram, chat_weights=12
    )
    engines[WorkerRole.EMBED].takes_device_names = False
    monkeypatch.setattr(planning, "visible_env", lambda *_a, **_k: {})
    return engines


def _view_of(engines: dict, spec: str | None):
    planning.capture_plan_probe(engines)
    return planning.resolve_placement_plan(
        None if spec is None else PlacementSpec.from_json(spec),
        engines=engines,
        fall_back_to_auto=True,
    )


@pytest.mark.parametrize("ram", [8, 64], ids=["weights past memory", "weights that fit"])
def test_the_automatic_plan_that_replaces_saved_pins_is_the_plan_with_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, ram: int
) -> None:
    engines = _replaced_pins(tmp_path, monkeypatch, ram)
    replaced = _view_of(engines, PINS_WITHOUT_A_TARGET)
    plain = _view_of(engines, None)
    assert not replaced.spec_applied
    assert replace(replaced, spec_replaced_reason="", pins_dropped="") == plain
    plans, warned = [], []
    for placement in ("", PINS_WITHOUT_A_TARGET):
        monkeypatch.setattr(cfg, "placement", placement)
        caplog.clear()
        plans.append(_plan(engines))
        warned.append([m for m in caplog.messages if "cannot load" in m])
    assert plans[0] == plans[1]
    assert warned[0] == warned[1]
    assert bool(warned[0]) is (ram == 8)


def test_the_launch_is_built_from_the_sizing_of_the_plan_that_replaces_saved_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pin named the integrated card. The plan that replaces it sizes chat on no card."""
    engines = _replaced_pins(tmp_path, monkeypatch, 64)
    build = planning._launches_and_refusals
    sized: list[dict[WorkerRole, frozenset[int] | None]] = []

    def spy(placement, inputs, *args, **kwargs):
        sized.append({model.role: model.cards for model in inputs})
        return build(placement, inputs, *args, **kwargs)

    monkeypatch.setattr(planning, "_launches_and_refusals", spy)
    monkeypatch.setattr(cfg, "placement", PINS_WITHOUT_A_TARGET)
    _plan(engines)
    assert sized[0][WorkerRole.CHAT] == frozenset()


def test_a_dropped_pin_of_a_role_on_the_engines_own_gpu_says_that_it_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines = _replaced_pins(tmp_path, monkeypatch, 64)
    assert _view_of(engines, PINS_WITHOUT_A_TARGET).pins_dropped == (
        "The pins are dropped: embed was pinned to device 1 and does not run; chat was "
        "pinned to device 0 and now runs on the GPU that its engine picks."
    )


def test_a_fleet_with_no_intel_engine_keeps_the_sizing_of_a_replaced_placement() -> None:
    sized = ([], {}, 0, {})
    unpinned = planning._sized_without_pins(
        None, [], sized, engines={WorkerRole.CHAT: LLAMA}, unified_budget=None
    )
    assert unpinned() is sized


def test_a_pin_off_the_start_card_is_refused_behind_a_role_that_takes_any_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines, _roles = _arc_engines(tmp_path, monkeypatch, *TWO_INTEL, 1, 1)
    swapped = {WorkerRole.CHAT: engines[WorkerRole.EMBED], WorkerRole.EMBED: OPENVINO}
    spec = '{"chat": {"target": "auto"}, "embed": {"devices": [0], "target": "gpu"}}'
    with pytest.raises(TargetRefusedError) as refused:
        _resolve(swapped, spec)
    assert refused.value.reasons == {WorkerRole.EMBED: f"embed: {planning._PIN_REFUSED}"}


@pytest.mark.parametrize("computer", BESIDE_ARC.values(), ids=BESIDE_ARC)
def test_the_view_charges_an_applied_pin_as_the_spec_sizes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, computer: tuple
) -> None:
    """A CPU role is charged its system memory, which only the sizing of the spec reads."""
    engines, _roles = _arc_engines(tmp_path, monkeypatch, *computer, 1, 2)
    planning.capture_plan_probe(engines)
    resolved = planning.resolve_placement_plan(
        PlacementSpec.from_json(CHAT_ON_THE_ARC % "cpu"),
        engines=engines,
        fall_back_to_auto=True,
    )
    assert resolved.spec_applied
    assert resolved.charged_bytes[WorkerRole.EMBED] >= 2 * GIB


def test_a_replaced_placement_keeps_the_roles_that_the_plan_was_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines, _roles = _arc_engines(tmp_path, monkeypatch, *BESIDE_ARC["NVIDIA"], 1, 1)
    monkeypatch.setattr(cfg, "placement", '{"chat": {"devices": [9]}}')
    planning.capture_plan_probe(engines)
    plan = planning.plan_all_launches(engines=engines, roles=(WorkerRole.CHAT,))
    assert [launch.role for launch in plan.launches] == [WorkerRole.CHAT]


def test_a_replaced_placement_on_one_memory_pool_is_sized_against_the_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    devices = [_vulkan(0, IGPU_NAME, 8, unified=True), _vulkan(1, AMD_NAME, 7, unified=True)]
    engines, _roles = _arc_engines(tmp_path, monkeypatch, [IGPU, AMD_1], devices, 1, 1)
    build = planning._launches_and_refusals
    sized: list[tuple] = []

    def spy(placement, inputs, *args, **kwargs):
        sized.append((inputs, kwargs["chat_reservation"], kwargs["unified_budget"]))
        return build(placement, inputs, *args, **kwargs)

    monkeypatch.setattr(planning, "_launches_and_refusals", spy)
    missing = '{"chat": {"devices": [9]}, "embed": {"devices": [9]}}'
    assert not _view_of(engines, missing).spec_applied
    _view_of(engines, None)
    for placement in (missing, ""):
        monkeypatch.setattr(cfg, "placement", placement)
        _plan(engines)
    view_replaced, view_plain, launch_replaced, launch_plain = sized
    assert view_replaced == view_plain
    assert launch_replaced == launch_plain
    assert launch_plain[1] > 0


def test_the_plan_that_replaces_saved_pins_leaves_out_a_role_refused_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chat names a missing card, and the embed model is past the card that embed names."""
    engines, _roles = _arc_engines(tmp_path, monkeypatch, *BESIDE_ARC["NVIDIA"], 1, 10)
    spec = '{"chat": {"devices": [9], "target": "gpu"}, "embed": {"devices": [1], "target": "gpu"}}'
    resolved = _view_of(engines, spec)
    assert not resolved.spec_applied
    assert list(resolved.refused_roles) == [WorkerRole.CHAT]
    assert list(_cards_of_roles(resolved)) == [WorkerRole.EMBED]
    monkeypatch.setattr(cfg, "placement", spec)
    assert [launch.role for launch in _plan(engines).launches] == [WorkerRole.EMBED]


def test_the_plan_and_the_view_report_the_tight_roles_of_the_launches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    devices = [_vulkan(0, IGPU_NAME, 8, unified=True), _vulkan(1, AMD_NAME, 7, unified=True)]
    engines, _roles = _arc_engines(tmp_path, monkeypatch, [IGPU, AMD_1], devices, 1, 1)
    judge = planning._as_launched

    def tight_chat(placement, drafts):
        return replace(
            judge(placement, drafts),
            tight_roles={WorkerRole.CHAT: GIB},
            share_bound=frozenset({WorkerRole.CHAT}),
        )

    monkeypatch.setattr(planning, "_as_launched", tight_chat)
    view = _view_of(engines, None)
    caplog.clear()
    _plan(engines)

    assert view.tight_roles == {WorkerRole.CHAT: GIB}
    assert view.share_bound_roles == {WorkerRole.CHAT}
    warned = [m for m in caplog.messages if m.startswith("Memory is tight")]
    assert len(warned) == 1
    assert "raise usable_vram_fraction" in warned[0]
    assert "more GPU memory than usable_vram_fraction allows" in warned[0]
