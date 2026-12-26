"""Whether a launch is meant to run on a GPU on this computer, and what it did."""

from __future__ import annotations

import platform
import re
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lilbee.core.config import active_config
from lilbee.providers import model_cache
from lilbee.providers.fleet import gpu_hardware
from lilbee.providers.fleet.cuda_runtime import is_cuda_build
from lilbee.providers.fleet.engine_diagnostics import dir_entries
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.gpu_select import PCIVendorID
from lilbee.providers.fleet.placement_spec import PlacementSpec
from lilbee.providers.fleet.readback import DeviceEvidence, DeviceUse
from lilbee.providers.fleet.rocm_runtime import is_rocm_build
from lilbee.providers.roles import RoleTarget, WorkerRole

if TYPE_CHECKING:
    from lilbee.providers.fleet.engines.base import EngineAdapter
    from lilbee.providers.fleet.launch import InstanceLaunch

_CUDA = "cuda"
_ROCM = "rocm"
_METAL = "metal"
_VULKAN = "vulkan"
_SYCL = "sycl"
_OPENVINO = "openvino"
_CPU = "cpu"
_APPLE_SILICON = "arm64"
# The GPU vendors each backend drives. Metal is not listed: every Mac it builds for has a GPU.
_BACKEND_VENDORS: dict[str, frozenset[PCIVendorID]] = {
    _CUDA: frozenset({PCIVendorID.NVIDIA}),
    _ROCM: frozenset({PCIVendorID.AMD}),
    _VULKAN: frozenset({PCIVendorID.NVIDIA, PCIVendorID.AMD, PCIVendorID.INTEL}),
    _SYCL: frozenset({PCIVendorID.INTEL}),
    _OPENVINO: frozenset({PCIVendorID.INTEL}),
}
# "libggml-cuda.so", "ggml-vulkan.dll": the backend modules that sit beside llama-server.
_MODULE_RE = re.compile(
    r"(?:lib)?ggml-(?P<name>cuda|hip|vulkan|sycl|openvino|metal)"
    r"(?:\.\d+)*\.(?:so|dll|dylib)(?:\.\d+)*"
)
_MODULE_BACKENDS = {"hip": _ROCM}
# "libggml-cpu.0.dylib", "libggml-cpu-apple_m1.so": the CPU backend of a Mac bundle.
_CPU_MODULE_RE = re.compile(r"(?:lib)?ggml-cpu(?:-\w+)?(?:\.\d+)*\.(?:so|dylib)")


class CpuCause(StrEnum):
    """Why a launch is meant to run on the CPU."""

    GPU_LAYERS_ZERO = "GPU layers 0"
    PLACED_ON_CPU = "placed on the CPU"
    CPU_BUILD = "CPU build"
    NO_GPU = "no GPU found"
    NO_USABLE_GPU = "no GPU that this pack can use"


@dataclass(frozen=True)
class DeviceReport:
    """What one running model did, beside why it was or was not meant to use a GPU."""

    evidence: DeviceEvidence
    cpu_cause: CpuCause | None

    @property
    def missed_gpu(self) -> bool:
        """True when a GPU run is expected and the engine put the model on the CPU."""
        return self.cpu_cause is None and self.evidence.use is DeviceUse.CPU

    @property
    def text(self) -> str:
        """The device in words; it says GPU only when the engine's evidence does."""
        labels = ", ".join(self.evidence.devices)
        layers = self.evidence.layers
        match self.evidence.use:
            case DeviceUse.GPU:
                counted = f"{layers[0]}/{layers[1]} layers" if layers else ""
                detail = ", ".join(part for part in (labels, counted) if part)
                return f"on GPU ({detail})" if detail else "on GPU"
            case DeviceUse.PARTIAL:
                counted = f"{layers[0]} of {layers[1]} layers" if layers else "partly"
                return f"{counted} on GPU ({labels})" if labels else f"{counted} on GPU"
        return self._off_gpu_text()

    def _off_gpu_text(self) -> str:
        match self.cpu_cause:
            case CpuCause.CPU_BUILD:
                return "on CPU"
            case CpuCause.GPU_LAYERS_ZERO | CpuCause.PLACED_ON_CPU:
                return f"on CPU ({self.cpu_cause.value})"
        if self.evidence.use is not DeviceUse.CPU:
            return "device not known"
        return f"on CPU ({self.cpu_cause.value})" if self.cpu_cause else "runs on the CPU"

    def to_payload(self) -> dict[str, Any]:
        """The JSON form of this report."""
        layers = self.evidence.layers
        return {
            "device": self.evidence.use.value,
            "labels": list(self.evidence.devices),
            "layers": list(layers) if layers else None,
            "cpu_cause": self.cpu_cause.value if self.cpu_cause else None,
        }


def _llama_backends(binary: Path) -> set[str]:
    """The GPU backends a llama.cpp build at *binary* can load."""
    names = [entry.name for entry in dir_entries(binary.parent)]
    found = {
        _MODULE_BACKENDS.get(match["name"], match["name"])
        for name in names
        if (match := _MODULE_RE.fullmatch(name))
    }
    if is_cuda_build(binary):
        found.add(_CUDA)
    if is_rocm_build(binary):
        found.add(_ROCM)
    if _builtin_metal(names):
        found.add(_METAL)
    return found


def _builtin_metal(names: list[str]) -> bool:
    """Whether a build with the files *names* has Metal without a Metal library to show it."""
    # A bundle that carries ggml's CPU library carries each backend it has, so none is built in.
    if any(_CPU_MODULE_RE.fullmatch(name) for name in names):
        return False
    # An Intel Mac has no Metal build; its packs run on the CPU.
    return sys.platform == "darwin" and platform.machine() == _APPLE_SILICON


def _gpu_backends(engine: EngineAdapter, binary: Path) -> set[str]:
    """The GPU backends of the build that *engine* runs; empty for a CPU build."""
    if engine.name == EngineName.LLAMA:
        return _llama_backends(binary)
    return {str(engine.pin_record()["backend"])} - {_CPU}


def _host_serves(backend: str) -> bool:
    """Whether this computer has a GPU that *backend* can use."""
    if backend == _METAL or (backend == _CUDA and model_cache.has_nvidia_gpu()):
        return True
    vendors = _BACKEND_VENDORS.get(backend, frozenset())
    return bool(vendors & gpu_hardware.installed_gpu_vendor_ids())


def _has_gpu() -> bool:
    """Whether this computer holds a card of a GPU vendor, with a driver or without."""
    vendors = gpu_hardware.installed_gpu_vendor_ids() | gpu_hardware.undriven_gpu_vendor_ids()
    return model_cache.has_nvidia_gpu() or not vendors.isdisjoint(PCIVendorID)


def _placed_on_cpu(role: WorkerRole) -> bool:
    placement = active_config().placement
    if not placement:
        return False
    entry = PlacementSpec.from_json(placement).roles.get(role)
    return entry is not None and entry.device_target is RoleTarget.CPU


def cpu_cause(engine: EngineAdapter, launch: InstanceLaunch) -> CpuCause | None:
    """Why *launch* is meant to run on the CPU, or None when a GPU run is expected."""
    if active_config().n_gpu_layers == 0:
        return CpuCause.GPU_LAYERS_ZERO
    if _placed_on_cpu(launch.role):
        return CpuCause.PLACED_ON_CPU
    backends = _gpu_backends(engine, Path(launch.server_binary))
    if not backends:
        return CpuCause.CPU_BUILD
    if not any(_host_serves(backend) for backend in backends):
        return CpuCause.NO_USABLE_GPU if _has_gpu() else CpuCause.NO_GPU
    return None
