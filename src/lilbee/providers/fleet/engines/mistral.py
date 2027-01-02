"""The mistral.rs adapter; the only module that names mistral.rs's tools."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

from lilbee._generated.engine_archs import (
    MISTRALRS_CHAT_CLASSES,
    MISTRALRS_EMBED_CLASSES,
    MISTRALRS_GGUF_ARCHS,
    MISTRALRS_GGUF_VISION_ARCHS,
    MISTRALRS_VISION_CLASSES,
)
from lilbee._generated.engine_pins import MISTRALRS_VERSION
from lilbee.catalog.hf_client import HfToken
from lilbee.catalog.types import ArchKey, ArchSet, ModelFormat
from lilbee.core.client_text import for_client, joined
from lilbee.core.config import active_config
from lilbee.core.config.defaults import DEFAULT_NUM_CTX
from lilbee.core.remedy import Step, remedy
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.adapters import NO_SPEC_VALUES, ROLE_SPECS, RoleServerSpec
from lilbee.providers.fleet.devices import DeviceProbe, FleetDevice, visible_nvidia_cards
from lilbee.providers.fleet.engine_key import NO_KEY_OPTION
from lilbee.providers.fleet.engine_manifest import (
    pack_digest,
    pack_licences,
    pack_platforms,
)
from lilbee.providers.fleet.engines.base import (
    PLAN_CARDS,
    PORT_SLOT,
    EngineName,
    LaunchRequest,
    RequestProfile,
    ServerProcess,
    SplitRefusedError,
)
from lilbee.providers.fleet.engines.cuda_cells import cuda_cell
from lilbee.providers.fleet.engines.host_gate import PASS, PLATFORM_UNREAD, HostGate
from lilbee.providers.fleet.host_caps import HostArch, HostCaps, HostOS
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.memory_types import (
    NO_DISK_TENSORS,
    DiskTensors,
    MemoryEstimate,
    MemoryKind,
    MemoryRequest,
)
from lilbee.providers.fleet.model_memory import estimate_memory, fixed_file_estimate
from lilbee.providers.folder_embed_width import folder_model_meta, read_folder_config
from lilbee.providers.gguf_meta import (
    is_hf_cache_blob,
    read_gguf_metadata,
    snapshot_entry_of_blob,
)
from lilbee.providers.roles import RerankMode, RoleTarget, WorkerRole

_MIN_SPLIT_CARDS = 2
# With two or more visible cards the engine starts tensor parallelism unless this is "1".
_NO_COLLECTIVE_ENV = "MISTRALRS_NO_NCCL"
# A split uses peer-to-peer only over NVLink; a PCIe pair in a VM can stall without this.
_P2P_LEVEL_ENV = "NCCL_P2P_LEVEL"
_P2P_NVLINK_ONLY = "NVL"
# A user who sets either variable keeps their choice.
_P2P_USER_ENV = (_P2P_LEVEL_ENV, "NCCL_P2P_DISABLE")
_LAYERS_KEY = "num_hidden_layers"
_HEADS_KEY = "num_attention_heads"
_KV_HEADS_KEY = "num_key_value_heads"
_ARCHITECTURES_KEY = "architectures"
_WINDOW_KEY = "max_position_embeddings"
# The multimodal loaders of mistral.rs v0.9.5 that cap their window to ``--max-model-len``
# (their ``runtime_config``); the trait default of every other loader refuses the flag.
_CAPPED_VISION_ARCHITECTURES = frozenset(
    {
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
        "Gemma4ForConditionalGeneration",
        "Gemma4ForCausalLM",
        "Gemma4UnifiedForConditionalGeneration",
        "Gemma4UnifiedForCausalLM",
        "MuseGlimmerForConditionalGeneration",
    }
)
_TEXT_CONFIG_KEY = "text_config"
_GGUF_LAYERS_KEY = "block_count"
_GGUF_HEADS_KEY = "head_count"
_GGUF_KV_HEADS_KEY = "head_count_kv"
_SPLIT_FIX = f"Use the {EngineName.LLAMA.value} engine for this role, or a smaller model."
_DAMAGED_MODEL = "its model file is incomplete or damaged. " + remedy(
    Step.REMOVE_AND_DOWNLOAD,
    "Run 'lilbee model list', remove that model with 'lilbee model rm', then pull it again.",
)
_VERSION = MISTRALRS_VERSION
_TOOL = "mistralrs"
_HOST = "127.0.0.1"
# The ports that lilbee gives this server.
_PORT_CHOICES = (
    1719,
    1720,
    1723,
    2049,
    3659,
    4045,
    5060,
    5061,
    6000,
    6566,
    6665,
    6666,
    6667,
    6668,
    6669,
    6697,
    10080,
)
_UNPUBLISHED_LICENCES = ["MIT"]
_CPU = "cpu"
# The one id the engine serves a model under; it answers 400 to any other.
_SERVED_NAME = "default"
_GGUF_SUFFIX = ".gguf"


class _Subcommand(StrEnum):
    """The model subcommand of ``serve``; ``AUTO`` picks the loader from the model config."""

    AUTO = "auto"
    TEXT = "text"
    MULTIMODAL = "multimodal"
    EMBEDDING = "embedding"


# The model subcommand of a role; chat is absent, its model format decides.
_SUBCOMMAND = {
    WorkerRole.EMBED: _Subcommand.EMBEDDING,
    WorkerRole.VISION: _Subcommand.MULTIMODAL,
}
# Per model subcommand, the model folder architectures whose loader takes the window flag.
_CAPPED_TEXT_ARCHITECTURES = frozenset({"Qwen3_5ForCausalLM"})
_CAPPED_ARCHITECTURES = {
    _Subcommand.AUTO: _CAPPED_VISION_ARCHITECTURES | _CAPPED_TEXT_ARCHITECTURES,
    _Subcommand.TEXT: _CAPPED_TEXT_ARCHITECTURES,
    _Subcommand.MULTIMODAL: _CAPPED_VISION_ARCHITECTURES,
}
# The engine's ``auto`` takes a folder that holds this file for an embedding model.
_SENTENCE_TRANSFORMERS_FILE = "config_sentence_transformers.json"
_METAL = "metal"
_CLASSES = {
    WorkerRole.CHAT: MISTRALRS_CHAT_CLASSES,
    WorkerRole.EMBED: MISTRALRS_EMBED_CLASSES,
    WorkerRole.VISION: MISTRALRS_VISION_CLASSES,
}
_CUDA_PREFIX = "cuda-sm"
# The compute capabilities (major * 10 + minor) of the CUDA 12.8 archives of the release.
_CUDA_CELLS = (80, 86, 89, 90, 100, 120)
_MIN_COMPUTE = (8, 0)
_CUDA_DRIVER_FLOOR = (12, 8)
_SUPPORTED_HOSTS = frozenset(
    {
        (HostOS.LINUX, HostArch.X86_64),
        (HostOS.MACOS, HostArch.ARM64),
        (HostOS.WINDOWS, HostArch.X86_64),
    }
)

_PROFILE = RequestProfile(
    embed_fields={},
    stream_fields={},
    tokenize_path=None,
    detokenize_path=None,
    apply_template_path="/apply-template",
    label="mistral.rs",
    context_overflow=re.compile("Prompt sequence length is greater than", re.IGNORECASE),
    batch_overflow=re.compile(r"(?!)"),
    unreadable_embedding_hint="mistral.rs answers embeddings as lists of floats.",
    # mistral.rs v0.9.5 reads the penalty as "repetition_penalty" (mistralrs-server-core
    # openai.rs ChatCompletionRequest); it has no alias for "repeat_penalty" and drops it.
    option_names={"repeat_penalty": "repetition_penalty"},
    reasoning_field="reasoning_content",
    applies_file_sampling=False,
)


@dataclass(frozen=True)
class BuildPick:
    """The archive for one host: its backend name, or ``None`` with the reason it has none."""

    backend: str | None
    reason: str


def _version(pair: tuple[int, int]) -> str:
    return f"{pair[0]}.{pair[1]}"


def _linux_pick(host: HostCaps) -> BuildPick:
    """The CUDA archive that every card of *host* runs, else the CPU archive with the reason.

    One binary serves every card, so the weakest card picks the archive: machine code for
    sm89 does not run on an sm86 card. It does not run on a card of another major version
    either, so cards of two generations get the CPU archive.
    """
    if not host.nvidia_known:
        return BuildPick(_CPU, f"{host.nvidia_reason}, so the CPU archive runs.")
    if not host.gpus:
        return BuildPick(_CPU, "This computer has no NVIDIA GPU, so the CPU archive runs.")
    card = min(host.gpus, key=lambda gpu: gpu.compute)
    driver = host.nvidia_driver_cuda or (0, 0)
    if driver < _CUDA_DRIVER_FLOOR:
        return BuildPick(
            _CPU,
            f"The NVIDIA driver for {card.name} offers CUDA {_version(driver)}, and the "
            f"mistral.rs CUDA build needs CUDA {_version(_CUDA_DRIVER_FLOOR)}. "
            "Update the driver. lilbee installs the CPU build.",
        )
    cell = cuda_cell(_CUDA_CELLS, card.compute)
    other = next((g for g in host.gpus if g.compute[0] != card.compute[0]), None)
    if cell is not None and other is not None:
        return BuildPick(
            _CPU,
            f"The NVIDIA GPUs {card.name} (compute {_version(card.compute)}) and {other.name} "
            f"(compute {_version(other.compute)}) are of different generations, and one "
            "mistral.rs CUDA build runs on one generation only. lilbee installs the CPU build.",
        )
    if cell is None:
        return BuildPick(
            _CPU,
            f"The NVIDIA GPU {card.name} has compute capability {_version(card.compute)}, and "
            f"the mistral.rs CUDA builds cover {_version(_MIN_COMPUTE)} (Ampere) up to Blackwell. "
            "lilbee installs the CPU build.",
        )
    return BuildPick(f"{_CUDA_PREFIX}{cell}", "")


def _positive_int(value: object) -> int | None:
    """*value* as a whole number above zero, or ``None``."""
    if isinstance(value, bool) or not isinstance(value, int | str):
        return None
    try:
        count = int(value)
    except ValueError:
        return None
    return count if count > 0 else None


def _config_sections(path: Path) -> list[Mapping[str, Any]]:
    """The top level and the text section of a model folder's config, as far as they are objects."""
    config = read_folder_config(path)
    return [s for s in (config, config.get(_TEXT_CONFIG_KEY)) if isinstance(s, dict)]


def _layer_count(path: Path) -> int | None:
    """The layer count a GGUF file or a model folder declares, or ``None``."""
    if path.suffix.lower() == _GGUF_SUFFIX:
        meta = read_gguf_metadata(path)
        return _positive_int(meta.get(_GGUF_LAYERS_KEY)) if meta else None
    for section in _config_sections(path):
        count = _positive_int(section.get(_LAYERS_KEY))
        if count is not None:
            return count
    return None


def _context_flag(path: Path, subcommand: _Subcommand, planned: int) -> int:
    """The context flag of a launch, or 0 for none.

    A GGUF text launch takes the planned context. A model folder takes the flag only
    when its loader does, and that loader refuses a figure above the window the
    config declares. A config that declares none gets no flag.
    """
    if subcommand is _Subcommand.TEXT and path.suffix.lower() == _GGUF_SUFFIX:
        return planned
    capped = _CAPPED_ARCHITECTURES.get(subcommand)
    if capped is None:
        return 0
    sections = _config_sections(path)
    if _architecture(sections) not in capped:
        return 0
    window = _positive_int(sections[-1].get(_WINDOW_KEY))
    return min(planned, window) if window else 0


def _architecture(sections: list[Mapping[str, Any]]) -> str | None:
    """The one architecture the top level of a config names, or ``None``."""
    names = sections[0].get(_ARCHITECTURES_KEY) if sections else None
    if isinstance(names, list) and len(names) == 1 and isinstance(names[0], str):
        return names[0]
    return None


def _chat_subcommand(path: Path) -> _Subcommand:
    """The subcommand that starts the chat model at *path*."""
    if path.suffix.lower() == _GGUF_SUFFIX:
        return _Subcommand.TEXT
    if not (path / _SENTENCE_TRANSFORMERS_FILE).exists():
        return _Subcommand.AUTO
    if _architecture(_config_sections(path)) in MISTRALRS_VISION_CLASSES:
        return _Subcommand.MULTIMODAL
    return _Subcommand.TEXT


def _heads_in(section: Mapping[str, Any], heads_key: str, kv_key: str) -> tuple[int, int] | None:
    """Query and key-value head counts of *section*; an absent key-value count equals the first."""
    heads = _positive_int(section.get(heads_key))
    if heads is None:
        return None
    kv_heads = section.get(kv_key)
    return heads, heads if kv_heads is None else (_positive_int(kv_heads) or 0)


def _head_counts(path: Path) -> tuple[int, int] | None:
    """Query and key-value head counts a GGUF file or a model folder declares, or ``None``."""
    if path.suffix.lower() == _GGUF_SUFFIX:
        meta = read_gguf_metadata(path)
        return _heads_in(meta, _GGUF_HEADS_KEY, _GGUF_KV_HEADS_KEY) if meta else None
    for section in _config_sections(path):
        counts = _heads_in(section, _HEADS_KEY, _KV_HEADS_KEY)
        if counts is not None:
            return counts
    return None


def _heads_divide(heads: int, kv_heads: int, cards: int) -> bool:
    """Whether the heads shard over *cards*: queries divide, key-value heads divide or repeat."""
    if heads % cards or kv_heads <= 0:
        return False
    return kv_heads % cards == 0 if cards <= kv_heads else cards % kv_heads == 0


def _apportion(layers: int, ratio: tuple[int, ...]) -> tuple[int, ...] | None:
    """Layers per card by largest remainder; ``None`` when a card gets none."""
    total = sum(ratio)
    if total <= 0:
        return None
    shares = [layers * part // total for part in ratio]
    by_remainder = sorted(range(len(ratio)), key=lambda i: (-(layers * ratio[i] % total), i))
    for i in by_remainder[: layers - sum(shares)]:
        shares[i] += 1
    return tuple(shares) if min(shares) > 0 else None


class MistralAdapter:
    """mistral.rs behind the engine contract; it serves chat, embed and vision, never rerank."""

    name = EngineName.MISTRAL
    formats = frozenset({ModelFormat.GGUF, ModelFormat.SAFETENSORS})
    architectures: frozenset[str] = frozenset()
    served_roles = frozenset({WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.VISION})
    refused_role_formats: Mapping[WorkerRole, frozenset[str]] = {
        WorkerRole.EMBED: frozenset({ModelFormat.GGUF})
    }
    memory_kind = MemoryKind.FIXED_RESERVE
    equal_split_only = True
    takes_device_names = False
    gpu_vendors = PLAN_CARDS
    spec_values = NO_SPEC_VALUES
    max_spec_slots: int | None = None
    concatenates_pooling = True
    key_option = NO_KEY_OPTION
    port_choices: tuple[int, ...] = _PORT_CHOICES
    writes_own_log = False
    bundled = False
    server_process = ServerProcess(name=_TOOL)

    def arch_set(self, fmt: ModelFormat, role: WorkerRole | None, host: HostCaps) -> ArchSet | None:
        if fmt is ModelFormat.GGUF:
            # A projector beside the file opens more architectures, to vision only.
            projected = role in (None, WorkerRole.VISION)
            vision = MISTRALRS_GGUF_VISION_ARCHS if projected else frozenset()
            return ArchSet(ArchKey.GGUF, MISTRALRS_GGUF_ARCHS | vision)
        names = _CLASSES.get(role) if role is not None else None
        return ArchSet(ArchKey.CLASSES, names or frozenset().union(*_CLASSES.values()))

    def host_gate(self, host: HostCaps) -> HostGate:
        if host.os is None or host.arch is None:
            return PLATFORM_UNREAD
        if (host.os, host.arch) in _SUPPORTED_HOSTS:
            reason = self._archive(host, host.os).reason
            return HostGate(True, reason) if reason else PASS
        return HostGate(False, f"mistral.rs is not offered on {host.os.value} {host.arch.value}.")

    def pick_build(self, host: HostCaps) -> BuildPick:
        """The archive that runs on *host*; ``backend`` is ``None`` when the gate refuses it."""
        gate = self.host_gate(host)
        if not gate.ok or host.os is None:
            return BuildPick(None, gate.reason)
        return self._archive(host, host.os)

    @staticmethod
    def _archive(host: HostCaps, os: HostOS) -> BuildPick:
        if os is HostOS.MACOS:
            return BuildPick(_METAL, "")
        if os is HostOS.WINDOWS:
            return BuildPick(_CPU, "The release has no CUDA archive for Windows.")
        return _linux_pick(host)

    def pack_libraries(self, host_os: HostOS | None) -> Sequence[str]:
        return ()

    def pin_record(self) -> Mapping[str, Any]:
        from lilbee.catalog.runnable import session_host

        host = session_host()
        backend = self.pick_build(host).backend or _CPU
        platforms = pack_platforms(self.name.value, _VERSION, host, backend)
        return {
            "engine": self.name.value,
            "version": _VERSION,
            "backend": backend,
            "sha256": pack_digest(self.name.value, _VERSION, host, backend),
            "tool": _TOOL,
            "launch": [_TOOL, "serve"],
            "platforms": platforms,
            "memory": {"sizing": None, "rule": MemoryKind.FIXED_RESERVE.value},
            "licenses": pack_licences(
                self.name.value, _VERSION, host, backend, _UNPUBLISHED_LICENCES
            ),
        }

    def binary(self) -> Path:
        from lilbee.catalog.runnable import session_host
        from lilbee.providers.fleet.engines.choice import install_advice, store_tool

        host = session_host()
        tool = store_tool(self.pin_record(), _TOOL, host)
        if tool is None:
            raise for_client(
                ProviderError(
                    joined("The mistral.rs engine is not installed. ", install_advice(self, host)),
                    kind=ProviderErrorKind.NOT_FOUND,
                )
            )
        return tool

    def identity(self, binary: Path) -> str:
        return f"{self.name.value} {_VERSION} {binary}"

    def role_spec(
        self, role: WorkerRole, rerank_mode: RerankMode | None, meta: dict[str, str] | None
    ) -> RoleServerSpec:
        if role not in self.served_roles:
            raise for_client(ProviderError(f"Engine {self.name.value} does not serve {role}."))
        return RoleServerSpec(role, ROLE_SPECS[role].endpoint_path, (), server_capable=True)

    def launch_argv(self, spec: RoleServerSpec, request: LaunchRequest) -> list[str]:
        """The serve command; an equal split over cards adds no flag.

        Chat and vision pass the planned context as ``--max-model-len``, the figure the
        memory estimate prices, where the loader takes it (``_context_flag``). A chat
        folder whose loader refuses the flag serves the window its config declares, which
        is never under the planned context. An embedding model takes none: its context is
        its tokenizer limit, and no cache grows with it.

        A cpu target gets ``--cpu`` on any build. Otherwise the backend of the build
        decides the device flags: a CPU build gets ``--cpu``, and
        any GPU build turns paged attention off, because its cache takes the whole card
        and the first chat then answers 503. The port flag
        belongs to ``serve``, so it sits before the model subcommand. The device flags
        belong to the subcommand: before it the engine ignores ``--cpu`` and takes the
        whole card (20536 MiB measured), so every role names its subcommand. A chat model
        folder takes ``auto``, because some classes load only as multimodal; with a
        sentence-transformers file its class names the loader instead. A GGUF file
        goes by ``-f`` with its folder as ``-m``. The cache stores the file as a blob
        that has no name, so the launch names the snapshot file that points at it.
        """
        argv = [str(request.binary), "serve", "--host", _HOST, "--port", PORT_SLOT]
        path = snapshot_entry_of_blob(request.model_path)
        subcommand = _SUBCOMMAND.get(spec.role) or _chat_subcommand(path)
        argv.append(subcommand)
        argv += self._device_flags(request.target)
        self._check_split(request)
        if is_hf_cache_blob(path):
            raise for_client(
                ProviderError("mistral.rs cannot launch this model: " + _DAMAGED_MODEL)
            )
        context = _context_flag(path, subcommand, request.ctx_per_slot)
        if context:
            argv += ["--max-model-len", str(context)]
        if path.suffix.lower() == _GGUF_SUFFIX:
            return [*argv, "-m", str(path.parent), "-f", path.name]
        return [*argv, "-m", str(path)]

    def _device_flags(self, target: RoleTarget) -> list[str]:
        from lilbee.catalog.runnable import session_host

        if target is RoleTarget.CPU or self.pick_build(session_host()).backend in (None, _CPU):
            return ["--cpu"]
        return ["--paged-attn", "off"]

    def _check_split(self, request: LaunchRequest) -> None:
        """Refuse a launch split over several cards that the engine cannot run."""
        if request.target is not RoleTarget.CPU:
            self.check_split(request.model_path, request.tensor_split)

    def check_split(self, model_path: Path, ratio: tuple[int, ...]) -> None:
        """Refuse a split over several cards unless the engine can run it as equal shards."""
        if len(ratio) < _MIN_SPLIT_CARDS:
            return
        from lilbee.catalog.runnable import session_host

        path = snapshot_entry_of_blob(model_path)
        name = path.name
        cards = len(ratio)
        backend = self.pick_build(session_host()).backend
        if backend in (None, _CPU, _METAL):
            label = "Metal" if backend == _METAL else "CPU"
            raise SplitRefusedError(
                f"mistral.rs cannot split {name} across {cards} cards on the {label} build. "
                f"{_SPLIT_FIX}"
            )
        if len(set(ratio)) != 1:
            raise SplitRefusedError(
                f"mistral.rs splits {name} only evenly across cards. "
                f"Use the {EngineName.LLAMA.value} engine for an uneven split."
            )
        if is_hf_cache_blob(path):
            raise SplitRefusedError(
                f"mistral.rs cannot split this model across {cards} cards: " + _DAMAGED_MODEL
            )
        heads = _head_counts(path)
        if heads is None or not _heads_divide(*heads, cards):
            raise SplitRefusedError(
                f"mistral.rs cannot split {name} across {cards} cards: "
                f"the attention heads of the model do not divide over {cards} cards, "
                f"or the model does not list its heads. {_SPLIT_FIX}"
            )

    def device_targets(self, binary: Path) -> frozenset[RoleTarget]:
        from lilbee.catalog.runnable import session_host

        if self.pick_build(session_host()).backend in (None, _CPU):
            return frozenset({RoleTarget.CPU})
        return frozenset({RoleTarget.CPU, RoleTarget.GPU})

    def discover_devices(self, binary: Path) -> DeviceProbe:
        from lilbee.catalog.runnable import session_host

        if self.pick_build(session_host()).backend in (None, _CPU, _METAL):
            return DeviceProbe(devices=[], output="", has_listing=False)
        return DeviceProbe(devices=visible_nvidia_cards(), output="", has_listing=False)

    def estimate_memory(self, request: MemoryRequest) -> MemoryEstimate:
        whole = self._whole_estimate(request)
        if len(request.tensor_split) < _MIN_SPLIT_CARDS:
            return whole
        layers = _layer_count(snapshot_entry_of_blob(request.model_path))
        if layers is None:
            return whole
        shares = _apportion(layers, request.tensor_split)
        if shares is None:
            return whole
        per_device = tuple(whole.device_bytes * count // layers for count in shares)
        return replace(whole, per_device=per_device)

    @staticmethod
    def _whole_estimate(request: MemoryRequest) -> MemoryEstimate:
        if request.model_path.is_dir():
            return estimate_memory(ModelFormat.SAFETENSORS, request)
        return fixed_file_estimate(request.model_path)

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
        return None

    def chat_meta(self, path: Path) -> dict[str, str] | None:
        """The window of a model folder, only when it is under the context lilbee asks for.

        That context is the ``num_ctx`` pin, else the default for a model with no metadata.
        """
        meta = folder_model_meta(path)
        asked = active_config().num_ctx or DEFAULT_NUM_CTX
        return meta if meta and int(meta["context_length"]) < asked else None

    def assert_loadable(self, repo: str, filename: str, token: HfToken) -> None:
        return None

    def runtime_env(self, binary: Path) -> Mapping[str, str]:
        return {}

    def target_env(self, target: RoleTarget, cards: int) -> Mapping[str, str]:
        """Tensor parallelism needs the collective library; any other launch turns it off."""
        if target is not RoleTarget.CPU and cards >= _MIN_SPLIT_CARDS:
            if any(name in os.environ for name in _P2P_USER_ENV):
                return {}
            return {_P2P_LEVEL_ENV: _P2P_NVLINK_ONLY}
        return {_NO_COLLECTIVE_ENV: "1"}

    def ctx_cap(self, target: RoleTarget) -> int | None:
        return None

    def swap_extras(self, launch: InstanceLaunch) -> Mapping[str, Any]:
        return {"useModelName": _SERVED_NAME}

    def request_profile(self, role: WorkerRole) -> RequestProfile:
        return _PROFILE


MISTRAL = MistralAdapter()
ADAPTER = MISTRAL
