"""The ik_llama.cpp adapter, composed from the llama.cpp adapter; opt-in, installed from a pack."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from lilbee._generated.engine_archs import IK_LLAMA_ARCHS
from lilbee._generated.engine_pins import IK_LLAMA_COMMIT, IK_LLAMA_PACK_VERSION
from lilbee.catalog.hf_client import HfToken
from lilbee.catalog.types import ArchKey, ArchSet, ModelFormat
from lilbee.core.client_text import for_client, joined
from lilbee.core.config import active_config
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.adapters import FLAG_NO_CONTEXT_SHIFT, RoleServerSpec, SpecType
from lilbee.providers.fleet.binary import EngineTool
from lilbee.providers.fleet.devices import DeviceProbe, FleetDevice
from lilbee.providers.fleet.engine_key import KeyOption
from lilbee.providers.fleet.engine_manifest import (
    pack_digest,
    pack_licences,
    pack_platforms,
)
from lilbee.providers.fleet.engine_store import EngineStore, engines_root
from lilbee.providers.fleet.engines.base import (
    PLAN_CARDS,
    EngineName,
    LaunchRequest,
    RequestProfile,
    ServerProcess,
)
from lilbee.providers.fleet.engines.host_gate import HostGate, cpu_build_gate, gate_on
from lilbee.providers.fleet.engines.llama import LLAMA, has_usable_cuda
from lilbee.providers.fleet.host_caps import HostArch, HostCaps, HostOS
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.memory_types import (
    NO_DISK_TENSORS,
    DiskTensors,
    MemoryEstimate,
    MemoryKind,
    MemoryRequest,
)
from lilbee.providers.roles import RerankMode, RoleTarget, WorkerRole

log = logging.getLogger(__name__)

VERSION = IK_LLAMA_PACK_VERSION

# The CUDA build is made with CUDA 12.4 for compute capability 7.5 (Turing) and newer.
# A test reads the build script and fails when it stops agreeing with these two.
_CUDA_DRIVER_FLOOR = (12, 4)
_CUDA_MIN_COMPUTE = (7, 5)
_CUDA_LICENCES = ["MIT AND LicenseRef-NVIDIA-CUDA-EULA AND Apache-2.0 AND MIT-0 AND Unlicense"]
_CPU_LICENCES = ["MIT AND Apache-2.0 AND MIT-0 AND Unlicense AND LicenseRef-libgomp-exception"]
# The MTP type is named `mtp`, and its draft length stays at llama.cpp's default of three: the
# server's default length costs about three times the memory (measured on one L4).
_SPEC_VALUES: Mapping[SpecType, str] = MappingProxyType(
    {SpecType.NGRAM_SIMPLE: "ngram-simple", SpecType.DRAFT_MTP: "mtp:n_max=3"}
)
_PIN_LAUNCH = ["{binary}", "--model", "{model}", "--host", "127.0.0.1", "--port", "{port}"]
_PIN_SIZING = ["gguf-parser", "--model", "{model}"]
_REFUSAL_TAIL = "ik_llama.cpp needs a CPU with AVX2 or NEON."
_CPU_INSTALLS = "lilbee installs the CPU build."
# The embed request budget is llama.cpp's 2048. The CPU pack of the pin accepted a request of
# 38400 tokens, so the figure is a safe lower bound (tests/test_ik_llama_adapter.py).
_PROFILE = dataclasses.replace(
    LLAMA.request_profile(WorkerRole.CHAT),
    label="ik_llama.cpp server",
    takes_reasoning_budget=False,
    load_hint=None,
    unreadable_embedding_hint="The ik_llama.cpp server answered embeddings that cannot be decoded.",
)


class IkBackend(StrEnum):
    """The builds of the pack: one CPU baseline, or the same server with CUDA."""

    CPU = "cpu"
    CUDA = "cuda"


@dataclasses.dataclass(frozen=True)
class BuildPick:
    """The build chosen for a host, with the reason when it is not the CUDA build."""

    backend: IkBackend
    reason: str = ""


def _has_cuda_build(host: HostCaps) -> bool:
    """Whether the pack has a CUDA build for the OS and architecture of *host*."""
    return (host.os, host.arch) == (HostOS.LINUX, HostArch.X86_64)


def _version(pair: tuple[int, int]) -> str:
    return f"{pair[0]}.{pair[1]}"


class IkLlamaAdapter:
    """ik_llama.cpp behind the engine contract; llama.cpp's but the build and context shift."""

    name = EngineName.IK_LLAMA
    formats = frozenset({ModelFormat.GGUF})
    served_roles = frozenset({WorkerRole.CHAT, WorkerRole.EMBED})
    memory_kind = MemoryKind.SIZED
    takes_device_names = True
    gpu_vendors = PLAN_CARDS
    spec_values = _SPEC_VALUES
    max_spec_slots: int | None = 1
    concatenates_pooling = False
    key_option = KeyOption(flag="--api-key-file")
    port_choices: tuple[int, ...] = ()
    writes_own_log = True
    bundled = False
    server_process = ServerProcess(name="llama-server")

    def arch_set(self, fmt: ModelFormat, role: WorkerRole | None, host: HostCaps) -> ArchSet | None:
        return ArchSet(ArchKey.GGUF, IK_LLAMA_ARCHS)

    def host_gate(self, host: HostCaps) -> HostGate:
        """Pass on a CPU with AVX2 (x86) or NEON (ARM); an unreadable CPU stays selectable."""
        feature = host.neon if host.arch is HostArch.ARM64 else host.avx2
        gate = gate_on(feature)
        if not gate.ok:
            return HostGate(False, f"{gate.reason} {_REFUSAL_TAIL}")
        pick = self.pick_build(host)
        if pick.backend is IkBackend.CUDA:
            return gate
        exists = _has_cuda_build(host)
        fallback = cpu_build_gate(
            host, pick.reason, engine=self.name.value, build_exists=exists
        ).reason
        return dataclasses.replace(gate, reason=" ".join(filter(None, (gate.reason, fallback))))

    def pick_build(self, host: HostCaps) -> BuildPick:
        """The CUDA build on a Linux x86_64 host with a card and driver that it serves, else CPU."""
        if not _has_cuda_build(host):
            return BuildPick(
                IkBackend.CPU,
                f"No ik_llama.cpp CUDA build exists for this computer. {_CPU_INSTALLS}",
            )
        if has_usable_cuda(host, _CUDA_DRIVER_FLOOR, _CUDA_MIN_COMPUTE):
            return BuildPick(IkBackend.CUDA)
        if not host.gpus:
            return BuildPick(IkBackend.CPU, host.nvidia_reason or "No NVIDIA GPU found.")
        card = max(host.gpus, key=lambda gpu: gpu.compute)
        if card.compute < _CUDA_MIN_COMPUTE:
            return BuildPick(
                IkBackend.CPU,
                f"The NVIDIA GPU {card.name} has compute capability {_version(card.compute)}, "
                f"and the ik_llama.cpp CUDA build needs {_version(_CUDA_MIN_COMPUTE)} or newer. "
                f"{_CPU_INSTALLS}",
            )
        if host.nvidia_driver_cuda is None:
            offered = "lilbee could not read the CUDA version of the NVIDIA driver for"
            found = f"{offered} {card.name}"
        else:
            version = _version(host.nvidia_driver_cuda)
            found = f"The NVIDIA driver for {card.name} offers CUDA {version}"
        return BuildPick(
            IkBackend.CPU,
            f"{found}, and the ik_llama.cpp CUDA build needs CUDA "
            f"{_version(_CUDA_DRIVER_FLOOR)}. Update the driver. {_CPU_INSTALLS}",
        )

    def binary(self) -> Path:
        """The server of the installed build of the pin; raises when the pack is not installed."""
        from lilbee.catalog.runnable import session_host
        from lilbee.providers.fleet.engines.choice import install_advice

        host = session_host()
        backend = self.pick_build(host).backend
        store = EngineStore(engines_root(active_config().models_dir))
        for build in store.installed():
            of_pin = (build.engine, build.version, build.backend) == (self.name, VERSION, backend)
            if of_pin and build.binary is not None:
                return build.binary
        raise for_client(
            ProviderError(
                joined(f"Engine {self.name} is not installed. ", install_advice(self, host)),
                kind=ProviderErrorKind.NOT_FOUND,
            )
        )

    def identity(self, binary: Path) -> str:
        return LLAMA.identity(binary)

    def pack_libraries(self, host_os: HostOS | None) -> Sequence[str]:
        return ()

    def pin_record(self) -> Mapping[str, Any]:
        from lilbee.catalog.runnable import session_host

        host = session_host()
        backend = self.pick_build(host).backend
        platforms = pack_platforms(self.name.value, VERSION, host, backend)
        return {
            "engine": self.name.value,
            "version": VERSION,
            "upstream_ref": IK_LLAMA_COMMIT,
            "backend": backend.value,
            "sha256": pack_digest(self.name.value, VERSION, host, backend),
            "tool": EngineTool.LLAMA_SERVER.value,
            "launch": _PIN_LAUNCH,
            "platforms": platforms,
            "memory": {"sizing": _PIN_SIZING, "rule": None},
            "licenses": pack_licences(
                self.name.value,
                VERSION,
                host,
                backend.value,
                _CUDA_LICENCES if backend is IkBackend.CUDA else _CPU_LICENCES,
            ),
        }

    def role_spec(
        self, role: WorkerRole, rerank_mode: RerankMode | None, meta: dict[str, str] | None
    ) -> RoleServerSpec:
        return LLAMA.role_spec(role, rerank_mode, meta)

    def launch_argv(self, spec: RoleServerSpec, request: LaunchRequest) -> list[str]:
        argv = LLAMA.argv_with(spec, request, self.spec_values)
        # Always carries the flag, once.
        return argv if FLAG_NO_CONTEXT_SHIFT in argv else [*argv, FLAG_NO_CONTEXT_SHIFT]

    def discover_devices(self, binary: Path) -> DeviceProbe:
        """An empty probe: this engine's server has no device listing to run."""
        log.debug("%s has no --list-devices option, so no device probe runs.", binary.name)
        return DeviceProbe([], "", has_listing=False)

    def device_targets(self, binary: Path) -> frozenset[RoleTarget]:
        return LLAMA.device_targets(binary)

    def model_meta(self, path: Path) -> dict[str, str] | None:
        return LLAMA.model_meta(path)

    def assert_loadable(self, repo: str, filename: str, token: HfToken) -> None:
        LLAMA.assert_loadable(repo, filename, token)

    def runtime_env(self, binary: Path) -> Mapping[str, str]:
        return LLAMA.runtime_env(binary)

    def target_env(self, target: RoleTarget, cards: int) -> Mapping[str, str]:
        return LLAMA.target_env(target, cards)

    def estimate_memory(self, request: MemoryRequest) -> MemoryEstimate:
        """The llama.cpp figure without the repacked copy.

        Measured on the AVX2 CPU build, chat role: its resident memory does not grow with the
        Q4_0, Q4_K or IQ4_NL weights that the llama.cpp CPU build repacks. The embed and rerank
        roles, AVX-512, ARM and the CUDA build at zero GPU layers are not measured.
        """
        return LLAMA.estimate_memory(dataclasses.replace(request, cpu_repack=False))

    def disk_tensors(
        self, model_path: Path, binary: Path, devices: Sequence[FleetDevice]
    ) -> DiskTensors:
        return NO_DISK_TENSORS

    def check_readback(self, binary: Path) -> bool:
        return LLAMA.check_readback(binary)

    def supports_fit_target(self, binary: Path) -> bool:
        return LLAMA.supports_fit_target(binary)

    def supports_shared_kv(self, binary: Path) -> bool:
        return LLAMA.supports_shared_kv(binary)

    def ctx_cap(self, target: RoleTarget) -> int | None:
        return None

    def swap_extras(self, launch: InstanceLaunch) -> Mapping[str, Any]:
        return LLAMA.swap_extras(launch)

    def request_profile(self, role: WorkerRole) -> RequestProfile:
        return _PROFILE


IK_LLAMA = IkLlamaAdapter()
ADAPTER = IK_LLAMA
