"""The OpenVINO adapter: upstream llama-server on OpenVINO, serving chat on CPU, GPU or NPU."""

from __future__ import annotations

import re
import subprocess
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

from cachetools import TTLCache, cached

from lilbee._generated.engine_archs import LLAMA_CPP_ARCHS
from lilbee.catalog.hf_client import HfToken
from lilbee.catalog.types import ArchKey, ArchSet, ModelFormat
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.adapters import (
    LLAMA_SPEC_VALUES,
    ROLE_SPECS,
    RoleServerSpec,
    build_server_argv,
    spec_type_value,
)
from lilbee.providers.fleet.devices import DeviceProbe, FleetDevice, require_clean_probe_exit
from lilbee.providers.fleet.engine_manifest import (
    pack_digest,
    pack_licences,
    pack_platforms,
)
from lilbee.providers.fleet.engines.base import (
    EngineName,
    LaunchRequest,
    RequestProfile,
    ServerProcess,
    gates,
)
from lilbee.providers.fleet.engines.host_gate import PASS, PLATFORM_UNREAD, HostGate, npu_gate
from lilbee.providers.fleet.engines.llama import _PACK_VERSION as _LLAMA_PACK_VERSION
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.gpu_select import PCIVendorID
from lilbee.providers.fleet.host_caps import HostArch, HostCaps, HostOS, NpuVendor
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.memory_types import (
    NO_DISK_TENSORS,
    DiskTensors,
    MemoryEstimate,
    MemoryKind,
    MemoryRequest,
)
from lilbee.providers.fleet.model_memory import estimate_memory
from lilbee.providers.fleet.proc import run_bounded
from lilbee.providers.gguf_meta import read_gguf_metadata
from lilbee.providers.roles import RerankMode, RoleTarget, WorkerRole

# The pack is the openvino cell of the llama.cpp pack build: the llama.cpp pack at the version
# of the other llama.cpp packs, built from the same llama.cpp tag, with the build tag "openvino".
_VERSION = _LLAMA_PACK_VERSION
_PACK_ENGINE = EngineName.LLAMA.value
_BACKEND = "openvino"
_TOOL = "llama-server"
# The License-Expression of the pack: the terms of the llama.cpp Linux packs, which cover the
# OpenVINO runtime, oneTBB and oneDNN (Apache-2.0), hwloc (BSD-3-Clause) and the OpenCL loader
# (BSD-2-Clause). The OpenVINO runtime comes from the Apache-2.0 PyPI wheel.
_LICENCES = ["MIT AND Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause AND ISC AND MIT-0 AND Unlicense"]
_DEVICE_VAR = "GGML_OPENVINO_DEVICE"
_CPU_DEVICE = "CPU"
_GPU_DEVICE = "GPU"
_INTEL = "intel"
_ENV = "/usr/bin/env"
_LIST_TIMEOUT_S = 60.0
_LIST_KILL_WAIT_S = 5.0
_DEVICE_LINE = re.compile(
    r"^\s*OPENVINO\d+:\s*" + _DEVICE_VAR + r"=([\w.]+)(?:\s*\(selected\))?\s*-\s*([^\n]*)",
    re.MULTILINE,
)
_PIN_LAUNCH = ["{binary}", "--model", "{model}", "--host", "127.0.0.1", "--port", "{port}"]
_NPU_DEVICE = "NPU"
_NPU_CTX = 512
"""The context of an NPU process; upstream keeps it small ("-c 512") to avoid load failures."""
_INTEL_PCI_VENDOR = 0x8086
_NO_INTEL_DEVICE = (
    "OpenVINO is offered on computers with an Intel GPU or an Intel NPU, "
    "and this computer has neither."
)
NO_INTEL_DEVICE_LISTED = (
    "OpenVINO lists no Intel GPU and no Intel NPU on this computer. "
    "Install the Intel compute runtime for the graphics, or choose another engine for this role."
)
_GRAPHICS_UNREAD = "The graphics cards of this computer could not be read."
NPU_MISSING = (
    "OpenVINO runs on the Intel NPU only when the computer has one and its driver is installed, "
    "and this computer has no NPU that OpenVINO can use. "
    "OpenVINO does not switch to another device by itself. "
    "Install the Intel NPU driver, or choose another engine for this role."
)
GPU_MISSING = (
    "OpenVINO runs on Intel graphics only, and this computer has no Intel graphics device "
    "that OpenVINO can use. A missing Intel compute runtime also causes this. "
    "OpenVINO does not switch to the CPU by itself. "
    "Install the Intel compute runtime, or choose another engine for this role."
)

_PROFILE = RequestProfile(
    embed_fields={},
    stream_fields={"return_progress": True},
    tokenize_path="/tokenize",
    detokenize_path="/detokenize",
    apply_template_path="/apply-template",
    label="llama-server (OpenVINO)",
    context_overflow=re.compile("exceed_context_size|context size", re.IGNORECASE),
    batch_overflow=re.compile("too large to process"),
    unreadable_embedding_hint="OpenVINO serves embed only after its canary passes.",
    reasoning_field="reasoning_content",
)


@dataclass(frozen=True)
class ListedDevice:
    """One line of ``llama-server --list-devices``: the full name and its description."""

    name: str
    description: str


def parse_devices(output: str) -> tuple[ListedDevice, ...]:
    """The devices that ``llama-server --list-devices`` printed, in list order."""
    return tuple(ListedDevice(name, rest) for name, rest in _DEVICE_LINE.findall(output))


def _gpu_ordinal(name: str) -> int:
    """The number in ``GPU.1``; plain ``GPU`` is the alias of ``GPU.0``."""
    _, _, tail = name.partition(".")
    return int(tail) if tail.isdigit() else 0


def has_npu(devices: tuple[ListedDevice, ...]) -> bool:
    """Whether the list names the NPU device, which OpenVINO lists as plain ``NPU``."""
    return any(d.name == _NPU_DEVICE for d in devices)


def pick_gpu(devices: tuple[ListedDevice, ...]) -> str | None:
    """The one GPU name a launch passes, or None when no listed GPU is an Intel GPU.

    The OpenVINO GPU plugin runs on Intel GPUs only, integrated or discrete, although
    the list also shows other cards. Intel GPUs are numbered ``GPU.X``, and an
    integrated one is always ``GPU.0``, so the lowest number wins.
    """
    gpus = [
        d
        for d in devices
        if (d.name == _GPU_DEVICE or d.name.startswith(_GPU_DEVICE + "."))
        and d.description.lower().startswith(_INTEL)
    ]
    if not gpus:
        return None
    return min(gpus, key=lambda d: _gpu_ordinal(d.name)).name


class Presence(StrEnum):
    """What a reading says about one kind of Intel device: found, ruled out, or unreadable."""

    PRESENT = "present"
    ABSENT = "absent"
    UNKNOWN = "unknown"


def _listed_presence(devices: tuple[ListedDevice, ...]) -> tuple[Presence, Presence]:
    """The Intel graphics and NPU readings of an installed runtime's device list."""
    return (
        Presence.PRESENT if pick_gpu(devices) is not None else Presence.ABSENT,
        Presence.PRESENT if has_npu(devices) else Presence.ABSENT,
    )


def _intel_device_gate(host: HostCaps) -> HostGate:
    """The offer of the host reading: Intel graphics or an Intel NPU, or cannot tell.

    An empty list of display controllers means "cannot tell", so it never refuses.
    """
    npu = npu_gate(host, NpuVendor.INTEL)
    if not host.display_vendors:
        graphics = Presence.UNKNOWN
    elif _INTEL_PCI_VENDOR in host.display_vendors:
        graphics = Presence.PRESENT
    else:
        graphics = Presence.ABSENT
    if not npu.known:
        npu_reading = Presence.UNKNOWN
    else:
        npu_reading = Presence.PRESENT if npu.ok else Presence.ABSENT
    if not OpenvinoAdapter.offered_targets(graphics, npu_reading):
        return HostGate(False, _NO_INTEL_DEVICE)
    if Presence.PRESENT in (graphics, npu_reading):
        return PASS
    return HostGate(True, _GRAPHICS_UNREAD if graphics is Presence.UNKNOWN else npu.reason, False)


def _run_listing(binary: Path) -> tuple[ListedDevice, ...] | None:
    """The device list of the binary, or None when the run fails or hangs."""
    try:
        return OpenvinoAdapter._listed(binary)
    except (ProviderError, OSError, subprocess.TimeoutExpired):
        return None


_LISTING_TTL_S = 30.0
_listing_cache: TTLCache[Any, tuple[ListedDevice, ...] | None] = TTLCache(
    maxsize=2, ttl=_LISTING_TTL_S
)
_listing_lock = threading.Lock()


@cached(_listing_cache, lock=_listing_lock)
def _cached_listing(binary: Path, mtime_ns: int, size: int) -> tuple[ListedDevice, ...] | None:
    """The device list of one build of the binary, kept for one TTL, a failed run included.

    A hung run costs one wait per TTL, and a runtime installed after a refusal is read again
    within it.
    """
    return _run_listing(binary)


class OpenvinoAdapter:
    """llama-server on OpenVINO behind the engine contract; it serves chat.

    Requantized weights change vectors, so embed and rerank run only after the canary
    shows that the engine matches llama.cpp on the same model file.
    The NPU runs one slot and a small context. The NPU and Arc rows of the coverage
    table have no record, so ``auto`` never picks the engine.
    """

    name = EngineName.OPENVINO
    formats = frozenset({ModelFormat.GGUF})
    architectures: frozenset[str] = frozenset()
    served_roles = frozenset({WorkerRole.CHAT})
    memory_kind = MemoryKind.SIZED
    takes_device_names = False
    gpu_vendors: frozenset[PCIVendorID] | None = frozenset({PCIVendorID.INTEL})
    spec_values = LLAMA_SPEC_VALUES
    max_spec_slots: int | None = None
    concatenates_pooling = False
    writes_own_log = False
    bundled = False
    server_process = ServerProcess(name=_TOOL)

    def arch_set(self, fmt: ModelFormat, role: WorkerRole | None, host: HostCaps) -> ArchSet | None:
        return ArchSet(ArchKey.GGUF, LLAMA_CPP_ARCHS)

    def host_gate(self, host: HostCaps) -> HostGate:
        """Linux on x86_64 with Intel graphics or an Intel NPU; the installed runtime decides."""
        if host.os is None or host.arch is None:
            return PLATFORM_UNREAD
        if (host.os, host.arch) != (HostOS.LINUX, HostArch.X86_64):
            return HostGate(False, f"OpenVINO is not offered on {host.os.value} {host.arch.value}.")
        gate = _intel_device_gate(host)
        listed = self._installed_listing() if gate.ok else None
        if listed is None:
            return gate
        if self.offered_targets(*_listed_presence(listed)):
            return PASS
        return HostGate(False, NO_INTEL_DEVICE_LISTED)

    @staticmethod
    def offered_targets(graphics: Presence, npu: Presence) -> frozenset[RoleTarget]:
        """The targets OpenVINO offers for these readings: none when both devices are ruled out.

        The CPU device is offered only beside one of them, never alone. An unreadable reading
        keeps its device in the set, so the host reading offers the install and the installed
        runtime's device list decides after it.
        """
        if graphics is Presence.ABSENT and npu is Presence.ABSENT:
            return frozenset()
        targets = {RoleTarget.CPU}
        if graphics is not Presence.ABSENT:
            targets.add(RoleTarget.GPU)
        if npu is not Presence.ABSENT:
            targets.add(RoleTarget.NPU)
        return frozenset(targets)

    def _installed_listing(self) -> tuple[ListedDevice, ...] | None:
        """The device list of the installed runtime, or None when none is installed or it fails."""
        try:
            binary = self.binary()
        except (ProviderError, OSError):
            return None
        return self._known_listing(binary)

    @staticmethod
    def _known_listing(binary: Path) -> tuple[ListedDevice, ...] | None:
        """The kept device list of *binary*, or None when its run fails; never raises."""
        try:
            info = binary.stat()
        except OSError:
            return _run_listing(binary)
        return _cached_listing(binary, info.st_mtime_ns, info.st_size)

    def binary(self) -> Path:
        from lilbee.catalog.runnable import session_host
        from lilbee.providers.fleet.engines.choice import install_advice, store_tool

        host = session_host()
        tool = store_tool(self.pin_record(), _TOOL, host)
        if tool is None:
            raise ProviderError(
                f"The OpenVINO engine is not installed. {install_advice(self, host)}",
                kind=ProviderErrorKind.NOT_FOUND,
            )
        return tool

    def identity(self, binary: Path) -> str:
        return f"{self.name.value} {_VERSION} {binary}"

    def pack_libraries(self, host_os: HostOS | None) -> Sequence[str]:
        return ()

    def pin_record(self) -> Mapping[str, Any]:
        from lilbee.catalog.runnable import session_host

        host = session_host()
        return {
            "engine": self.name.value,
            "version": _VERSION,
            "backend": _BACKEND,
            "sha256": pack_digest(_PACK_ENGINE, _VERSION, host, _BACKEND),
            "tool": _TOOL,
            "launch": _PIN_LAUNCH,
            "platforms": pack_platforms(_PACK_ENGINE, _VERSION, host, _BACKEND),
            "memory": {"sizing": None, "rule": None},
            "licenses": pack_licences(_PACK_ENGINE, _VERSION, host, _BACKEND, _LICENCES),
        }

    def role_spec(
        self, role: WorkerRole, rerank_mode: RerankMode | None, meta: dict[str, str] | None
    ) -> RoleServerSpec:
        if role in self.served_roles:
            return ROLE_SPECS[role]
        if not gates(self.name, role) or rerank_mode is RerankMode.LLM:
            raise ProviderError(f"Engine {self.name.value} does not serve {role}.")
        return LLAMA.role_spec(role, rerank_mode, meta)

    def launch_argv(self, spec: RoleServerSpec, request: LaunchRequest) -> list[str]:
        """The llama command behind ``env``, which sets the one device of the process.

        OpenVINO aborts when the named device is missing and never falls back to the
        CPU, so every target is checked against the device list before it starts.
        """
        device, request = self._device_for(request)
        argv = build_server_argv(
            binary=request.binary,
            spec=spec,
            model_path=request.model_path,
            devices=(),
            n_gpu_layers=request.n_gpu_layers,
            slots=request.slots,
            ctx_per_slot=request.ctx_per_slot,
            mmproj=request.mmproj,
            flash_attn=request.flash_attn,
            cache_type=request.cache_type,
            batch_size=request.batch_size,
            no_mmap=request.no_mmap,
            cache_ram_mib=request.cache_ram_mib,
            ctx_checkpoints=request.ctx_checkpoints,
            spec_type=spec_type_value(self.spec_values, request.speculation),
        )
        return [_ENV, f"{_DEVICE_VAR}={device}", *argv]

    def _device_for(self, request: LaunchRequest) -> tuple[str, LaunchRequest]:
        """The device name of the process, and the request with the limits of that device."""
        if request.target is RoleTarget.CPU:
            known = self._known_listing(request.binary)
            if known is not None and not self.offered_targets(*_listed_presence(known)):
                raise ProviderError(NO_INTEL_DEVICE_LISTED)
            return _CPU_DEVICE, replace(request, n_gpu_layers=0, fit_target_mib=())
        listed = self._listed(request.binary)
        targets = self.offered_targets(*_listed_presence(listed))
        if not targets:
            raise ProviderError(NO_INTEL_DEVICE_LISTED)
        if request.target is RoleTarget.NPU:
            if RoleTarget.NPU not in targets:
                raise ProviderError(NPU_MISSING)
            return _NPU_DEVICE, replace(request, slots=1, fit_target_mib=())
        gpu = pick_gpu(listed)
        if gpu is None:
            raise ProviderError(GPU_MISSING)
        return gpu, request

    @staticmethod
    def _listed(binary: Path) -> tuple[ListedDevice, ...]:
        output, code = run_bounded(
            [str(binary), "--list-devices"],
            timeout_s=_LIST_TIMEOUT_S,
            kill_wait_s=_LIST_KILL_WAIT_S,
            merge_stderr=True,
        )
        require_clean_probe_exit(binary, code, output)
        return parse_devices(output)

    def device_targets(self, binary: Path) -> frozenset[RoleTarget]:
        return self.offered_targets(*_listed_presence(self._listed(binary)))

    def discover_devices(self, binary: Path) -> DeviceProbe:
        return DeviceProbe(devices=[], output="", spoke_protocol=False, has_listing=False)

    def estimate_memory(self, request: MemoryRequest) -> MemoryEstimate:
        """The GGUF figure without the repacked copy, for every OpenVINO request.

        The flag is cleared whatever the device. Measured on the AVX2 CPU device only, chat
        role: the resident memory of llama-server on OpenVINO does not grow with the Q4_0
        weights that the llama.cpp CPU build repacks. Other devices, the embed and rerank
        roles, AVX-512 and ARM are not measured.
        """
        return estimate_memory(ModelFormat.GGUF, replace(request, cpu_repack=False))

    def disk_tensors(
        self, model_path: Path, binary: Path, devices: Sequence[FleetDevice]
    ) -> DiskTensors:
        return NO_DISK_TENSORS

    def check_readback(self, binary: Path) -> bool:
        return False

    def supports_fit_target(self, binary: Path) -> bool:
        return False

    def supports_shared_kv(self, binary: Path) -> bool:
        return False

    def model_meta(self, path: Path) -> dict[str, str] | None:
        return read_gguf_metadata(path)

    def assert_loadable(self, repo: str, filename: str, token: HfToken) -> None:
        return None

    def runtime_env(self, binary: Path) -> Mapping[str, str]:
        return {}

    def target_env(self, target: RoleTarget, cards: int) -> Mapping[str, str]:
        return {}

    def ctx_cap(self, target: RoleTarget) -> int | None:
        return _NPU_CTX if target is RoleTarget.NPU else None

    def swap_extras(self, launch: InstanceLaunch) -> Mapping[str, Any]:
        return {}

    def request_profile(self, role: WorkerRole) -> RequestProfile:
        return _PROFILE


OPENVINO = OpenvinoAdapter()
ADAPTER = OPENVINO
