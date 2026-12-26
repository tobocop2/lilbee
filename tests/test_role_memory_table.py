"""Where each role runs, and what every later step charges for it, one cell at a time.

A cell is (computer, role, engine kind, target). Every role is 1 GiB on the device and
0.25 GiB in the host part. Memory figures are in GiB.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from lilbee.core.config import cfg
from lilbee.providers.fleet import gpu_hardware, gpu_select, planning
from lilbee.providers.fleet.devices import DeviceProbe, FleetDevice
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.gpu_select import PCIVendorID, VkDeviceType, VulkanDevice
from lilbee.providers.fleet.placement_spec import PlacementSpec, TargetRefusedError
from lilbee.providers.roles import EngineBackend, RoleTarget, WorkerRole
from tests._fleet_engines import GIB, CardEngine, Role, prepare_host

ROLE_GIB = 1.0
HOST_GIB = 0.25
RAM = 32 * GIB
SPILL_WEIGHTS = 12 * GIB

IGPU_NAME = "Intel(R) UHD Graphics 630 (CFL GT2)"
DGPU_NAME = "NVIDIA GeForce GTX 1650 Ti"
ARC_NAME = "Intel(R) Arc(TM) A380 Graphics (DG2)"
AMD_NAME = "AMD Radeon 780M Graphics (RADV PHOENIX)"
ROLES = ("chat", "embed", "vision", "rerank")
ENGINE_KINDS = ("llama", "openvino", "ovms")


def _adapter(
    index: int, name: str, vendor: PCIVendorID, gib: int, kind: VkDeviceType
) -> VulkanDevice:
    return VulkanDevice(
        index=index, device_type=kind, device_name=name, vendor_id=vendor, vram_bytes=gib * GIB
    )


IGPU = _adapter(0, IGPU_NAME, PCIVendorID.INTEL, 7, VkDeviceType.INTEGRATED_GPU)
NV1 = _adapter(1, DGPU_NAME, PCIVendorID.NVIDIA, 4, VkDeviceType.DISCRETE_GPU)
NV2 = _adapter(2, DGPU_NAME, PCIVendorID.NVIDIA, 4, VkDeviceType.DISCRETE_GPU)
NV0 = _adapter(0, DGPU_NAME, PCIVendorID.NVIDIA, 4, VkDeviceType.DISCRETE_GPU)
ARC = _adapter(0, ARC_NAME, PCIVendorID.INTEL, 4, VkDeviceType.DISCRETE_GPU)
AMD_IGPU = _adapter(1, AMD_NAME, PCIVendorID.AMD, 7, VkDeviceType.INTEGRATED_GPU)
AMD_ALONE = _adapter(0, AMD_NAME, PCIVendorID.AMD, 7, VkDeviceType.INTEGRATED_GPU)


def _card(backend: str, index: int, name: str, gib: int, unified: bool = False) -> FleetDevice:
    return FleetDevice(backend, index, name, gib * GIB, gib * GIB, unified=unified)


@dataclass(frozen=True)
class Computer:
    llama_cards: tuple[FleetDevice, ...]
    adapters: tuple[VulkanDevice, ...]
    backend: EngineBackend = EngineBackend.CUDA

    def count(self, vendor: PCIVendorID) -> int:
        return sum(a.vendor_id == vendor for a in self.adapters)


COMPUTERS = {
    "intel+nvidia": Computer((_card("CUDA", 0, DGPU_NAME, 4),), (IGPU, NV1)),
    "intel+nvidia-vulkan": Computer(
        (_card("Vulkan", 0, IGPU_NAME, 7, True), _card("Vulkan", 1, DGPU_NAME, 4)),
        (IGPU, NV1),
        EngineBackend.VULKAN,
    ),
    "intel+two-nvidia": Computer(
        (_card("CUDA", 0, DGPU_NAME, 4), _card("CUDA", 1, DGPU_NAME, 4)), (IGPU, NV1, NV2)
    ),
    "nvidia": Computer((_card("CUDA", 0, DGPU_NAME, 4),), (NV0,)),
    "intel": Computer((_card("Vulkan", 0, IGPU_NAME, 7, True),), (IGPU,), EngineBackend.VULKAN),
    "two-nvidia": Computer(
        (_card("CUDA", 0, DGPU_NAME, 4), _card("CUDA", 1, DGPU_NAME, 4)), (NV0, NV1)
    ),
    "cpu": Computer((), (), EngineBackend.CPU),
    "arc+nvidia": Computer(
        (_card("Vulkan", 0, ARC_NAME, 4), _card("Vulkan", 1, DGPU_NAME, 4)),
        (ARC, NV1),
        EngineBackend.VULKAN,
    ),
    "arc+amd-igpu": Computer(
        (_card("Vulkan", 0, ARC_NAME, 4), _card("Vulkan", 1, AMD_NAME, 7, True)),
        (ARC, AMD_IGPU),
        EngineBackend.VULKAN,
    ),
    "amd-igpu": Computer(
        (_card("Vulkan", 0, AMD_NAME, 7, True),), (AMD_ALONE,), EngineBackend.VULKAN
    ),
    "mac": Computer((_card("MTL", 0, "Apple M3 Pro", 24, True),), (), EngineBackend.METAL),
}


class _Recording(CardEngine):
    """A test engine that keeps each launch request."""

    gpu_vendors = None

    def __init__(self, *args, targets: frozenset[RoleTarget], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.requests: list = []
        self._targets = targets

    def device_targets(self, binary: Path) -> frozenset[RoleTarget]:
        return self._targets

    def launch_argv(self, spec, request) -> list[str]:
        self.requests.append(request)
        return super().launch_argv(spec, request)


class _Intel(_Recording):
    """An engine that picks its own Intel GPU: it lists no device, so the loader answers."""

    gpu_vendors = frozenset({PCIVendorID.INTEL})

    def discover_devices(self, binary: Path) -> DeviceProbe:
        return DeviceProbe(devices=[], output="", spoke_protocol=False, has_listing=False)


ALL_TARGETS = frozenset({RoleTarget.GPU, RoleTarget.CPU, RoleTarget.NPU})


def _intel_targets(kind: str, computer: Computer) -> frozenset[RoleTarget]:
    if computer.count(PCIVendorID.INTEL):
        return ALL_TARGETS
    return frozenset({RoleTarget.CPU}) if kind == "ovms" else frozenset()


def _companion(role: WorkerRole) -> WorkerRole:
    return WorkerRole.RERANK if role is WorkerRole.EMBED else WorkerRole.EMBED


@pytest.fixture(autouse=True)
def _clean() -> Iterator[None]:
    planning.clear_plan_probe()
    gpu_select.integrated_vulkan_indices.cache_clear()
    yield
    planning.clear_plan_probe()
    gpu_select.integrated_vulkan_indices.cache_clear()


def _setup(tmp_path, monkeypatch, computer: Computer, role: WorkerRole, kind: str):
    roles = (Role(role, ROLE_GIB), Role(_companion(role), ROLE_GIB))
    prepare_host(monkeypatch, tmp_path, roles, RAM)
    monkeypatch.setattr(cfg, "embed_replicas", 0)
    monkeypatch.setattr(cfg, "vision_replicas", 0)
    monkeypatch.setattr(gpu_select, "_enumerate_vulkan_devices", lambda: list(computer.adapters))
    nvidia = computer.count(PCIVendorID.NVIDIA)
    counts = {v: computer.count(v) for v in PCIVendorID if computer.count(v)}
    monkeypatch.setattr(planning, "nvidia_card_rows", lambda: nvidia)
    monkeypatch.setattr(gpu_hardware, "installed_gpu_counts", lambda: gpu_hardware.Counter(counts))
    monkeypatch.setattr(gpu_hardware, "installed_gpu_vendor_ids", lambda: frozenset(counts))
    llama = _Recording(
        LLAMA.name,
        tmp_path / "llama-server",
        roles,
        list(computer.llama_cards),
        takes_device_names=True,
        backend=computer.backend,
        host_gib=HOST_GIB,
        targets=ALL_TARGETS,
    )
    under = llama
    if kind != "llama":
        under = _Intel(
            kind,
            tmp_path / f"{kind}-server",
            roles,
            [],
            host_gib=HOST_GIB,
            targets=_intel_targets(kind, computer),
        )
    return {role: under, _companion(role): llama}, under


def _gib(value: int | None) -> float | None:
    return None if value is None else round(value / GIB, 2)


def _refusal(text: str | None) -> str:
    if not text:
        return "none"
    if "no GPU that it can use" in text:
        return "no-gpu"
    if "lists a different card" in text or "lists no card" in text:
        return "other-card"
    return text[:60]


def _reason_of(exc: Exception, role: WorkerRole) -> str:
    reasons = getattr(exc, "reasons", None)
    return _refusal(reasons.get(role) if reasons else str(exc))


def _spec(role: WorkerRole, target: str, companion: str) -> PlacementSpec:
    entry: dict = {"target": target}
    if target == "pin":
        entry = {"target": "gpu", "devices": [0]}
    return PlacementSpec.from_json(
        json.dumps({role.value: entry, _companion(role).value: {"target": companion}})
    )


def _observe_launch(tmp_path, monkeypatch, computer, role, kind, target) -> dict:
    """The cards, the charges, the refusal and the start arguments of one plan."""
    engines, under = _setup(tmp_path, monkeypatch, computer, role, kind)
    spec = None if target == "auto" else _spec(role, target, "auto")
    monkeypatch.setattr(cfg, "placement", None if spec is None else spec.to_json())
    record: dict = {}
    try:
        planning.capture_plan_probe(engines)
        resolved = planning.resolve_placement_plan(spec, engines=engines, fall_back_to_auto=True)
        under.requests.clear()
        plan = planning.plan_all_launches(engines=engines)
    except Exception as exc:  # the record states what a surface raises
        return {"raised": f"{type(exc).__name__}: {str(exc)[:80]}"}
    launches = [launch for launch in plan.launches if launch.role is role]
    cards = [list(i.devices) for i in resolved.instances if i.role is role]
    charge = resolved.charged_bytes.get(role)
    requests = [r for r in under.requests if r.model_path.name == f"{role.value}.gguf"]
    record["refusal"] = _refusal(plan.refused_roles.get(role))
    record["launched"] = len(launches)
    record["cards"] = cards
    record["card_mem"] = _gib((charge or 0) * sum(len(c) for c in cards))
    record["charge"] = _gib(charge)
    record["view_unplaced"] = role in resolved.unplaceable_roles
    record["view_unlaunched"] = role in resolved.unlaunched_roles
    record["pin_env"] = sorted(
        {k for launch in launches for k in launch.env_overrides if "VISIBLE" in k}
    )
    record["argv_devices"] = sorted({d for r in requests[-len(launches) :] for d in r.devices})
    last = requests[-1] if launches and requests else None
    record["ubatch"] = None if last is None else last.ubatch_size
    record["batch"] = None if last is None else last.batch_size
    return record


def _observe_computer_memory(tmp_path, monkeypatch, computer, role, kind, target):
    """The computer memory the role commits, read from the figure of a CPU companion."""
    engines, _under = _setup(tmp_path, monkeypatch, computer, role, kind)
    monkeypatch.setattr(planning.model_cache, "free_system_memory", lambda: 1 << 20)
    spec = _spec(role, target, "cpu")
    other = _companion(role)
    try:
        planning.capture_plan_probe(engines)
        planning.resolve_placement_plan(spec, engines=engines)
        monkeypatch.setattr(cfg, "placement", spec.to_json())
        plan = planning.plan_all_launches(engines=engines)
    except TargetRefusedError as exc:
        return f"refused: {_reason_of(exc, role)}"
    except Exception as exc:  # the record states what a surface raises
        return f"raised: {type(exc).__name__}"
    short = planning.warn_low_free_memory(
        plan, plan.launches, {launch.role for launch in plan.launches}
    )
    if other not in short:
        return "unread"
    total = max(found.wanted for found in short.values())
    return _gib(total - plan.shared_bytes[other])


def _observe_weights(tmp_path, monkeypatch, caplog, computer, role, kind, weights) -> str:
    """The memory warning of the role when its weights are *weights*."""
    engines, _under = _setup(tmp_path, monkeypatch, computer, role, kind)
    monkeypatch.setattr(planning, "_resident_weights_bytes", lambda *_a, **_k: weights)
    monkeypatch.setattr(cfg, "placement", None)
    caplog.clear()
    try:
        planning.capture_plan_probe(engines)
        planning.plan_all_launches(engines=engines)
    except Exception as exc:  # the record states what a surface raises
        return f"raised: {type(exc).__name__}"
    kinds = set()
    for message in (r.getMessage() for r in caplog.records):
        if not message.startswith(f"The {role.value} model"):
            continue
        if "keep the layers" in message:
            kinds.add("spill")
        elif "cannot load" in message:
            kinds.add("too-big")
    return "+".join(sorted(kinds)) or "none"


def observe(tmp_path, monkeypatch, caplog, cell: tuple[str, str, str, str]) -> dict:
    """Every column of one cell."""
    name, role_name, kind, target = cell
    computer, role = COMPUTERS[name], WorkerRole(role_name)
    caplog.set_level(logging.INFO)
    observed: dict = {}
    for step in ("launch", "memory", "warning"):
        folder = tmp_path / step
        folder.mkdir()
        with monkeypatch.context() as patch:
            planning.clear_plan_probe()
            gpu_select.integrated_vulkan_indices.cache_clear()
            args = (folder, patch)
            if step == "launch":
                observed.update(_observe_launch(*args, computer, role, kind, target))
            elif step == "memory":
                observed["computer_mem"] = _observe_computer_memory(
                    *args, computer, role, kind, target
                )
            elif target == "auto":
                observed["warning"] = _observe_weights(
                    *args, caplog, computer, role, kind, SPILL_WEIGHTS
                )
    return observed


# The start arguments of a role that holds no card: (ubatch, batch).
_POOL_BATCHES = {
    "chat": (None, None),
    "embed": (None, 648),
    "vision": (None, None),
    "rerank": (None, 648),
}


def _no_card(role: str) -> dict:
    """A role on no card of the plan: the shared pool, or the engine's own GPU or the CPU."""
    ubatch, batch = _POOL_BATCHES[role]
    return {
        "refusal": "none",
        "launched": 1,
        "cards": [[]],
        "card_mem": 0.0,
        "charge": ROLE_GIB,
        "computer_mem": ROLE_GIB,
        "warning": "none",
        "view_unplaced": False,
        "view_unlaunched": False,
        "pin_env": [],
        "argv_devices": [],
        "ubatch": ubatch,
        "batch": batch,
    }


def _on_cards(
    cards: list[list[int]],
    *,
    argv: list[int],
    pin: bool = True,
    ubatch: int | None = None,
    batch: int | None = None,
) -> dict:
    """A llama.cpp role that holds one card per server."""
    servers = len(cards)
    return {
        "refusal": "none",
        "launched": servers,
        "cards": cards,
        "card_mem": ROLE_GIB * servers,
        "charge": ROLE_GIB,
        "computer_mem": HOST_GIB * servers,
        "warning": "spill",
        "view_unplaced": False,
        "view_unlaunched": False,
        "pin_env": ["CUDA_VISIBLE_DEVICES"] if pin else [],
        "argv_devices": argv,
        "ubatch": ubatch,
        "batch": batch,
    }


# Refused: the engine lists no GPU and no CPU. It holds nothing and starts nothing.
_NO_GPU = {
    "refusal": "no-gpu",
    "launched": 0,
    "card_mem": 0.0,
    "computer_mem": 0.0,
    "warning": "none",
    "pin_env": [],
    "argv_devices": [],
    "ubatch": None,
    "batch": None,
}


def _npu(role: str, *, computer_mem: float, ubatch: int | None) -> dict:
    """A role named for the NPU: it charges as before the run location was stored."""
    record = _no_card(role)
    del record["warning"]
    record.update(computer_mem=computer_mem, ubatch=ubatch)
    return record


_LLAMA_ON_ONE_NVIDIA = {
    "chat": _on_cards([[0]], argv=[0], ubatch=1024),
    "embed": _on_cards([[0]], argv=[0], batch=648),
    "vision": _on_cards([[0]], argv=[0]),
    "rerank": _on_cards([[0]], argv=[0], batch=648),
}
_LLAMA_ON_TWO_NVIDIA = {
    "chat": _on_cards([[1]], argv=[1], ubatch=1024),
    "embed": _on_cards([[0], [0]], argv=[0], batch=648),
    "vision": _on_cards([[1], [0]], argv=[0, 1]),
    "rerank": _on_cards([[1]], argv=[1], batch=648),
}
_LLAMA_ON_VULKAN = {
    "chat": _on_cards([[1]], argv=[1], pin=False, ubatch=1024),
    "embed": _on_cards([[1], [1]], argv=[1], pin=False, batch=648),
    "vision": _on_cards([[1]], argv=[1], pin=False),
    "rerank": _on_cards([[1]], argv=[1], pin=False, batch=648),
}
# The llama.cpp expectation of each computer; a computer with none holds no card.
_LLAMA = {
    "intel+nvidia": _LLAMA_ON_ONE_NVIDIA,
    "intel+nvidia-vulkan": _LLAMA_ON_VULKAN,
    "intel+two-nvidia": _LLAMA_ON_TWO_NVIDIA,
    "nvidia": _LLAMA_ON_ONE_NVIDIA,
    "two-nvidia": _LLAMA_ON_TWO_NVIDIA,
}


def _unpinned(cards: list[list[int]], **kwargs) -> dict:
    """A llama.cpp role on Vulkan cards: they are named in the arguments, not pinned."""
    argv = sorted({card for server in cards for card in server})
    return _on_cards(cards, argv=argv, pin=False, **kwargs)


# A llama.cpp role on a computer with an Arc card.
_LLAMA.update(
    {
        "arc+nvidia": {
            "chat": _unpinned([[1]], ubatch=1024),
            "embed": _unpinned([[0], [0]], batch=648),
            "vision": _unpinned([[1], [0]]),
            "rerank": _unpinned([[1]], batch=648),
        },
        "arc+amd-igpu": {
            "chat": _unpinned([[0]], ubatch=1024),
            "embed": _unpinned([[0], [0]], batch=648),
            "vision": _unpinned([[0]]),
            "rerank": _unpinned([[0]], batch=648),
        },
    }
)

# An Intel engine whose only GPU is a dedicated Arc card holds that card. The plan has
# two engines, so weights past the card are refused and not spilled.
_ARC_COMPUTERS = ("arc+nvidia", "arc+amd-igpu")
_ON_THE_ARC = {
    "chat": {**_unpinned([[0]], ubatch=1024), "warning": "none"},
    "embed": {**_unpinned([[0]], batch=648), "warning": "none"},
    "vision": {**_unpinned([[0]]), "warning": "none"},
    "rerank": {**_unpinned([[0]], batch=648), "warning": "none"},
}


def _auto(name: str, role: str, kind: str) -> dict:
    """What the rule expects of one automatic cell."""
    if kind == "llama":
        return _LLAMA[name][role] if name in _LLAMA else _no_card(role)
    if kind == "openvino" and name in ("nvidia", "two-nvidia", "amd-igpu"):
        return _NO_GPU
    if name in _ARC_COMPUTERS:
        return _ON_THE_ARC[role]
    return _no_card(role)


AUTO_CELLS = {
    (name, role, kind, "auto"): _auto(name, role, kind)
    for name in COMPUTERS
    for role in ROLES
    for kind in ENGINE_KINDS
    if not (name == "mac" and kind != "llama")
}

NAMED_ROLES = ("chat", "embed")
# The computer memory of a llama.cpp role named for the NPU, and its chat ubatch.
_NPU_HOSTS = {
    "intel+nvidia": (HOST_GIB, 1024),
    "intel": (ROLE_GIB, None),
    "nvidia": (HOST_GIB, 1024),
    "cpu": (ROLE_GIB, None),
}
_NO_DEVICE = "this engine's installed build lists no device that it "
_NO_NPU = "this engine's installed build cannot run on an NPU. Choose"
_NO_PIN = "this engine's installed build cannot run on a GPU. Choose"


def _refused(text: str) -> dict:
    """A named target that is refused: nothing starts, and the surface raises *text*."""
    return {"refusal": text[:60], "launched": 0, "card_mem": 0.0, "pin_env": [], "argv_devices": []}


def _named_npu(name: str, role: str, kind: str) -> dict:
    computer_mem, chat_ubatch = _NPU_HOSTS[name]
    if name in ("nvidia", "cpu") and kind == "openvino":
        return _refused(f"{role}: {_NO_DEVICE}")
    if kind == "ovms" and name in ("nvidia", "cpu"):
        return _refused(f"{role}: {_NO_NPU}")
    ubatch = chat_ubatch if role == "chat" else None
    return _npu(role, computer_mem=computer_mem, ubatch=ubatch)


def _named_cpu(name: str, role: str, kind: str) -> dict:
    if kind == "openvino" and name in ("nvidia", "two-nvidia", "cpu", "amd-igpu"):
        return _refused(f"{role}: {_NO_DEVICE}")
    record = _no_card(role)
    del record["warning"]
    return record


def _named_pin(name: str, role: str, kind: str) -> dict:
    """A card pin on an Intel engine: kept on an Intel GPU, refused elsewhere."""
    if name == "intel":
        ubatch, batch = _POOL_BATCHES[role]
        return {
            "refusal": "none",
            "launched": 1,
            "cards": [[0]],
            "card_mem": ROLE_GIB,
            "computer_mem": ROLE_GIB,
            "argv_devices": [0],
            "ubatch": ubatch,
            "batch": batch,
        }
    if name == "intel+nvidia":
        return {"refusal": "other-card", "launched": 0, "card_mem": 0.0, "argv_devices": []}
    if name == "cpu":
        return _refused(f"{role} is pinned to device 0, but this machine lists no device")
    return _refused(f"{role}: {_NO_DEVICE if kind == 'openvino' else _NO_PIN}")


NPU_CELLS = {
    (name, role, kind, "npu"): _named_npu(name, role, kind)
    for name in _NPU_HOSTS
    for role in NAMED_ROLES
    for kind in ENGINE_KINDS
}
CPU_CELLS = {
    (name, role, kind, "cpu"): _named_cpu(name, role, kind)
    for name in COMPUTERS
    for role in NAMED_ROLES
    for kind in ENGINE_KINDS
    if not (name == "mac" and kind != "llama")
}
PIN_CELLS = {
    (name, role, kind, "pin"): _named_pin(name, role, kind)
    for name in _NPU_HOSTS
    for role in NAMED_ROLES
    for kind in ("openvino", "ovms")
}
CELLS = {**AUTO_CELLS, **NPU_CELLS, **CPU_CELLS, **PIN_CELLS}


@pytest.mark.parametrize("cell", CELLS, ids=["|".join(c) for c in CELLS])
def test_each_step_charges_the_place_the_role_runs(cell, tmp_path, monkeypatch, caplog) -> None:
    observed = observe(tmp_path, monkeypatch, caplog, cell)
    expected = CELLS[cell]
    assert {column: observed.get(column) for column in expected} == expected


@pytest.mark.parametrize("kind", ["openvino", "ovms"])
def test_weights_past_computer_memory_cannot_load_on_an_engines_own_gpu(
    kind: str, tmp_path, monkeypatch, caplog
) -> None:
    # Past the computer's 32 GiB, inside the 32 GiB plus the 4 GiB card.
    said = _observe_weights(
        tmp_path,
        monkeypatch,
        caplog,
        COMPUTERS["intel+nvidia"],
        WorkerRole.CHAT,
        kind,
        34 * GIB,
    )
    assert said == "too-big"


def test_on_a_card_only_the_cpu_role_is_in_the_start_warning(tmp_path, monkeypatch) -> None:
    engines, _under = _setup(tmp_path, monkeypatch, COMPUTERS["nvidia"], WorkerRole.CHAT, "llama")
    monkeypatch.setattr(planning.model_cache, "free_system_memory", lambda: 1 << 20)
    monkeypatch.setattr(cfg, "placement", _spec(WorkerRole.CHAT, "cpu", "auto").to_json())
    planning.capture_plan_probe(engines)
    plan = planning.plan_all_launches(engines=engines)
    short = planning.warn_low_free_memory(
        plan, plan.launches, {launch.role for launch in plan.launches}
    )
    assert {launch.role for launch in plan.launches} == {WorkerRole.CHAT, WorkerRole.EMBED}
    assert set(short) == {WorkerRole.CHAT}


def test_a_role_named_cpu_and_its_companion_are_both_in_the_start_warning(
    tmp_path, monkeypatch
) -> None:
    engines, _under = _setup(tmp_path, monkeypatch, COMPUTERS["mac"], WorkerRole.CHAT, "llama")
    monkeypatch.setattr(planning.model_cache, "free_system_memory", lambda: 1 << 20)
    monkeypatch.setattr(cfg, "placement", _spec(WorkerRole.CHAT, "cpu", "auto").to_json())
    planning.capture_plan_probe(engines)
    plan = planning.plan_all_launches(engines=engines)
    short = planning.warn_low_free_memory(
        plan, plan.launches, {launch.role for launch in plan.launches}
    )
    assert set(short) == {WorkerRole.CHAT, WorkerRole.EMBED}
