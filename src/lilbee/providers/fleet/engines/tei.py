"""The text-embeddings-inference adapter; the only module that names its server and builds."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lilbee._generated.engine_archs import TEI_CPU_METAL_MODEL_TYPES, TEI_CUDA_MODEL_TYPES
from lilbee._generated.engine_pins import TEI_VERSION
from lilbee.catalog.hf_client import HfToken
from lilbee.catalog.types import ArchKey, ArchSet, ModelFormat
from lilbee.core.client_text import for_client, joined
from lilbee.core.config import active_config
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.engine_params import INPUT_HEADROOM_TOKENS
from lilbee.providers.fleet.adapters import NO_SPEC_VALUES, RoleServerSpec
from lilbee.providers.fleet.devices import DeviceProbe, FleetDevice, visible_nvidia_cards
from lilbee.providers.fleet.engine_key import KeyOption
from lilbee.providers.fleet.engine_manifest import (
    pack_digest,
    pack_licences,
    pack_platforms,
)
from lilbee.providers.fleet.engine_store import (
    EngineStore,
    InstalledEngine,
    engines_root,
)
from lilbee.providers.fleet.engines.base import (
    PLAN_CARDS,
    EngineName,
    LaunchRequest,
    RequestProfile,
    ServerProcess,
)
from lilbee.providers.fleet.engines.cuda_cells import cuda_cell
from lilbee.providers.fleet.engines.host_gate import (
    PASS,
    PLATFORM_UNREAD,
    HostGate,
    cpu_build_gate,
)
from lilbee.providers.fleet.engines.llama import has_usable_cuda
from lilbee.providers.fleet.gpu_env import CUDA_VISIBLE_VAR
from lilbee.providers.fleet.host_caps import HostArch, HostCaps, HostOS
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.memory_types import (
    NO_DISK_TENSORS,
    DiskTensors,
    MemoryEstimate,
    MemoryKind,
    MemoryRequest,
)
from lilbee.providers.fleet.model_memory import (
    EncoderCharge,
    estimate_hub_encoder,
    estimate_installed_encoder,
)
from lilbee.providers.folder_embed_width import folder_model_meta
from lilbee.providers.roles import RerankMode, RoleTarget, WorkerRole

_VERSION = TEI_VERSION
_CPU = "cpu"
_METAL = "metal"
_CUDA_PREFIX = "cuda-sm"
_MIN_COMPUTE = (7, 5)
_CUDA_DRIVER_FLOOR = (12, 8)
"""The CUDA version that a driver offers at least: the PTX of the CUDA packs needs CUDA 12.8."""
_CUDA_CELLS = (75, 80, 86, 89, 90, 100, 120)
"""The compute capabilities (major * 10 + minor) a CUDA build exists for."""
_FLOAT32_BELOW_CELL = 80
"""The CUDA builds under this cell (Turing) run in float32."""
_DTYPE_FLAG = "--dtype"
_FLOAT32 = "float32"
_BATCH_LIMIT = 64
"""The inputs per request: the launch argv sets it on the server, the client splits at it."""
_TOKENIZATION_WORKERS = 2
"""The router starts one tokenizer worker per core, and each holds its own copy of the vocabulary
and its own allocator arena. Two keep the load peak the same on every host and are far from the
bottleneck: the forward pass sets the speed of an embed or rerank."""
_SERVED = frozenset({WorkerRole.EMBED, WorkerRole.RERANK})
_ENDPOINTS = {WorkerRole.EMBED: "/v1/embeddings", WorkerRole.RERANK: "/rerank"}

_REQUEST_TOKENS = 2048
"""TEI's --max-batch-tokens bounds one forward batch; the inputs of a request queue into
batches. A request is bounded by its input count (``_BATCH_LIMIT``) and the 2 MB payload."""
_PROFILE = RequestProfile(
    request_tokens=_REQUEST_TOKENS,
    embed_fields={},
    stream_fields={},
    tokenize_path=None,
    detokenize_path=None,
    apply_template_path="/apply-template",
    label="text-embeddings-inference",
    context_overflow=re.compile(r"must have less than \d+ (?:tokens|characters)"),
    batch_overflow=None,
    unreadable_embedding_hint="the server returns vectors that could not be decoded.",
    reasoning_field="reasoning_content",
    rerank_path="/rerank",
    batch_limit=_BATCH_LIMIT,
    batch_count_refusal=re.compile(r"maximum allowed batch size"),
    rerank_fields={"truncate": False},
    context_overflow_status=422,
    input_count_path="/tokenize",
    input_limit_path="/info",
)
_TOOL = "text-embeddings-router"
# At its default level the router logs every start argument, the key among them. The
# device line of the backend and the start line of the HTTP server stay.
_LOG_LEVEL = "info,text_embeddings_router=warn,text_embeddings_router::http=info"
_PIN_LAUNCH = ["{binary}", "--model-id", "{model}", "--hostname", "127.0.0.1", "--port", "{port}"]


@dataclass(frozen=True)
class BuildPick:
    """The build chosen for a host: its backend, or none with the reason."""

    backend: str | None
    reason: str = ""


def _driver_reason(host: HostCaps) -> str:
    """Why the NVIDIA driver of *host* cannot run the CUDA build, in words for the user."""
    card = max(host.gpus, key=lambda gpu: gpu.compute)
    needed = ".".join(map(str, _CUDA_DRIVER_FLOOR))
    if host.nvidia_driver_cuda is None:
        offered = "lilbee could not read the CUDA version of the NVIDIA driver for"
        return (
            f"{offered} {card.name}, and the TEI CUDA build needs CUDA {needed}. "
            "Update the driver. lilbee installs the CPU build."
        )
    found = ".".join(map(str, host.nvidia_driver_cuda))
    return (
        f"The NVIDIA driver for {card.name} offers CUDA {found}, and the "
        f"TEI CUDA build needs CUDA {needed}. Update the driver. lilbee installs the CPU build."
    )


def _gpu_pick(host: HostCaps) -> BuildPick:
    """The CUDA build for the newest GPU, else the CPU build with the reason."""
    if not host.gpus:
        return BuildPick(_CPU, host.nvidia_reason or "no NVIDIA GPU")
    card = max(host.gpus, key=lambda gpu: gpu.compute)
    best = card.compute
    found = ".".join(map(str, best))
    if best < _MIN_COMPUTE:
        needed = ".".join(map(str, _MIN_COMPUTE))
        return BuildPick(
            _CPU,
            f"The NVIDIA GPU {card.name} has compute capability {found}, and the TEI CUDA "
            f"build needs {needed} or newer. lilbee installs the CPU build.",
        )
    if not has_usable_cuda(host, _CUDA_DRIVER_FLOOR, _MIN_COMPUTE):
        return BuildPick(_CPU, _driver_reason(host))
    cell = cuda_cell(_CUDA_CELLS, best)
    if cell is None:
        return BuildPick(
            _CPU,
            f"The NVIDIA GPU {card.name} has compute capability {found}, and no TEI CUDA "
            "build covers it. lilbee installs the CPU build.",
        )
    return BuildPick(f"{_CUDA_PREFIX}{cell}")


def _longest_input_tokens() -> int:
    """The token ceiling of the longest input lilbee sends: a chunk, plus its headroom.

    The chunker counts tokens with this server's tokenizer, so a chunk has about ``chunk_size``
    tokens, and up to 2 more when the sizing leaves out the special tokens. The headroom for a
    rerank query absorbs the difference. The router warms up with one batch of this length, so
    it must not grow with the context.
    """
    return active_config().chunk_size + INPUT_HEADROOM_TOKENS


def _runs_float32(backend: str | None) -> bool:
    """Whether TEI runs this build in float32; a Turing CUDA build does."""
    if backend is None or not backend.startswith(_CUDA_PREFIX):
        return False
    return int(backend.removeprefix(_CUDA_PREFIX)) < _FLOAT32_BELOW_CELL


def _encoder_charge(backend: str | None, *, on_cpu: bool) -> EncoderCharge:
    """How a launch holds the weights: a CPU role is a CPU launch whatever the build."""
    if on_cpu:
        return EncoderCharge.VOCABULARY
    if _runs_float32(backend):
        return EncoderCharge.CUDA_FLOAT32
    if backend is not None and backend.startswith(_CUDA_PREFIX):
        return EncoderCharge.CUDA_FLOAT16
    return EncoderCharge.VOCABULARY


class TeiAdapter:
    """text-embeddings-inference behind the engine contract; embed and rerank only."""

    name = EngineName.TEI
    formats = frozenset({ModelFormat.SAFETENSORS})
    architectures: frozenset[str] = frozenset()
    served_roles = _SERVED
    memory_kind = MemoryKind.FIXED_RESERVE
    takes_device_names = False
    gpu_vendors = PLAN_CARDS
    spec_values = NO_SPEC_VALUES
    max_spec_slots: int | None = None
    concatenates_pooling = False
    key_option = KeyOption(env="API_KEY")
    port_choices: tuple[int, ...] = ()
    writes_own_log = False
    bundled = False
    server_process = ServerProcess(name=_TOOL)

    def arch_set(self, fmt: ModelFormat, role: WorkerRole | None, host: HostCaps) -> ArchSet | None:
        backend = self.pick_build(host).backend
        cuda = backend is not None and backend.startswith(_CUDA_PREFIX)
        return ArchSet(
            ArchKey.MODEL_TYPE, TEI_CUDA_MODEL_TYPES if cuda else TEI_CPU_METAL_MODEL_TYPES
        )

    def pick_build(self, host: HostCaps) -> BuildPick:
        """The build for *host*: CUDA by compute capability, metal on Apple silicon, else CPU."""
        if host.os is HostOS.WINDOWS:
            return BuildPick(None, "No build exists for Windows.")
        if host.os is HostOS.MACOS:
            if host.arch is HostArch.ARM64:
                return BuildPick(_METAL)
            return BuildPick(None, "No build exists for macOS on this CPU architecture.")
        if host.os is HostOS.LINUX and host.arch is HostArch.X86_64:
            return _gpu_pick(host)
        return BuildPick(None, "No build exists for this operating system and CPU architecture.")

    def host_gate(self, host: HostCaps) -> HostGate:
        if host.os is None or host.arch is None:
            return PLATFORM_UNREAD
        pick = self.pick_build(host)
        if pick.backend is None:
            return HostGate(False, pick.reason)
        if pick.backend != _CPU:
            return PASS
        return cpu_build_gate(host, pick.reason, engine="TEI")

    def binary(self) -> Path:
        from lilbee.catalog.runnable import session_host
        from lilbee.providers.fleet.engines.choice import install_advice

        record = self._record()
        if record is None or record.binary is None:
            raise for_client(
                ProviderError(
                    joined(
                        f"Engine {self.name} is not installed. ",
                        install_advice(self, session_host()),
                    ),
                    kind=ProviderErrorKind.NOT_FOUND,
                )
            )
        return record.binary

    def _record(self) -> InstalledEngine | None:
        pin = self.pin_record()
        store = EngineStore(engines_root(active_config().models_dir))
        for build in store.installed():
            if (build.engine, build.version, build.backend) == (
                pin["engine"],
                pin["version"],
                pin["backend"],
            ):
                return build
        return None

    def identity(self, binary: Path) -> str:
        return f"{self.name}@{_VERSION}"

    def pack_libraries(self, host_os: HostOS | None) -> Sequence[str]:
        return ()

    def pin_record(self) -> Mapping[str, Any]:
        from lilbee.catalog.runnable import session_host

        host = session_host()
        backend = self.pick_build(host).backend
        platforms = pack_platforms(self.name.value, _VERSION, host, backend)
        return {
            "engine": self.name.value,
            "version": _VERSION,
            "backend": backend,
            "sha256": pack_digest(self.name.value, _VERSION, host, backend),
            "tool": _TOOL,
            "launch": _PIN_LAUNCH,
            "platforms": platforms,
            "memory": {"sizing": None, "rule": MemoryKind.FIXED_RESERVE.value},
            "licenses": pack_licences(self.name.value, _VERSION, host, backend, ["Apache-2.0"]),
        }

    def role_spec(
        self, role: WorkerRole, rerank_mode: RerankMode | None, meta: dict[str, str] | None
    ) -> RoleServerSpec:
        if role not in _SERVED:
            raise for_client(ValueError(f"Engine {self.name} serves embed and rerank, not {role}."))
        return RoleServerSpec(
            role=role, endpoint_path=_ENDPOINTS[role], extra_args=(), server_capable=True
        )

    def launch_argv(self, spec: RoleServerSpec, request: LaunchRequest) -> list[str]:
        from lilbee.catalog.runnable import session_host

        # Works around a TEI defect; drop it when float16 on sm75 scores a mixed-length batch.
        on_turing = request.target is RoleTarget.GPU and _runs_float32(
            self.pick_build(session_host()).backend
        )
        return [
            str(request.binary),
            "--model-id",
            str(request.model_path),
            "--hostname",
            "127.0.0.1",
            "--max-client-batch-size",
            str(_PROFILE.batch_limit),
            "--max-batch-tokens",
            str(_longest_input_tokens()),
            "--tokenization-workers",
            str(_TOKENIZATION_WORKERS),
            *((_DTYPE_FLAG, _FLOAT32) if on_turing else ()),
            *spec.extra_args,
        ]

    def discover_devices(self, binary: Path) -> DeviceProbe:
        from lilbee.catalog.runnable import session_host

        if self.pick_build(session_host()).backend in (None, _CPU):
            return DeviceProbe(devices=[], output="", spoke_protocol=False, has_listing=False)
        return DeviceProbe(
            devices=visible_nvidia_cards(), output="", spoke_protocol=False, has_listing=False
        )

    def device_targets(self, binary: Path) -> frozenset[RoleTarget]:
        from lilbee.catalog.runnable import session_host

        if self.pick_build(session_host()).backend in (None, _CPU):
            return frozenset({RoleTarget.CPU})
        return frozenset({RoleTarget.GPU, RoleTarget.CPU})

    def _charge(self, *, on_cpu: bool) -> EncoderCharge:
        """The charge of a launch on the build this host gets."""
        from lilbee.catalog.runnable import session_host

        return _encoder_charge(self.pick_build(session_host()).backend, on_cpu=on_cpu)

    def estimate_memory(self, request: MemoryRequest) -> MemoryEstimate:
        """The load peak: by vocabulary for a CPU launch, weights plus an allowance on CUDA."""
        return estimate_installed_encoder(
            request.model_path, charge=self._charge(on_cpu=request.on_cpu)
        )

    def estimate_pull_memory(
        self, parameter_count: Mapping[str, int], config: Mapping[str, Any] | None
    ) -> MemoryEstimate:
        """The load peak of a repo that is not downloaded yet, as a launch on a card takes it."""
        return estimate_hub_encoder(parameter_count, config, charge=self._charge(on_cpu=False))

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
        return folder_model_meta(path)

    def assert_loadable(self, repo: str, filename: str, token: HfToken) -> None:
        return None

    def runtime_env(self, binary: Path) -> Mapping[str, str]:
        return {"LOG_LEVEL": _LOG_LEVEL}

    def target_env(self, target: RoleTarget, cards: int) -> Mapping[str, str]:
        """A CPU role hides every card: the CUDA build of TEI has no CPU flag."""
        return {CUDA_VISIBLE_VAR: ""} if target is RoleTarget.CPU else {}

    def ctx_cap(self, target: RoleTarget) -> int | None:
        return None

    def swap_extras(self, launch: InstanceLaunch) -> Mapping[str, Any]:
        return {"checkEndpoint": "/health"}

    def request_profile(self, role: WorkerRole) -> RequestProfile:
        return _PROFILE


TEI = TeiAdapter()
ADAPTER = TEI
