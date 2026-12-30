"""The Lemonade adapter: ``lemond`` runs NPU models through flm and GGUF files through llamacpp."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lilbee._generated.engine_pins import LEMONADE_FLM_TAG, LEMONADE_VERSION
from lilbee.catalog.hf_client import HfToken
from lilbee.catalog.types import ArchSet, ModelFormat
from lilbee.catalog.xdna import read_checkpoint, read_context_length
from lilbee.core.client_text import for_client, split_text
from lilbee.core.config import active_config
from lilbee.core.file_replace import replace_past_sharing_refusal
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.adapters import (
    NO_SPEC_VALUES,
    RoleServerSpec,
    attention_args,
)
from lilbee.providers.fleet.devices import DeviceProbe, FleetDevice
from lilbee.providers.fleet.engine_key import KeyOption
from lilbee.providers.fleet.engine_manifest import (
    pack_digest,
    pack_licences,
    pack_platforms,
)
from lilbee.providers.fleet.engine_store import engines_root
from lilbee.providers.fleet.engines.base import (
    PLAN_CARDS,
    PORT_SLOT,
    TYPED_CONTEXT_OVERFLOW,
    EngineName,
    LaunchRequest,
    RequestProfile,
    ServerProcess,
    UpstreamCheck,
)
from lilbee.providers.fleet.engines.host_gate import PLATFORM_UNREAD, HostGate, npu_gate
from lilbee.providers.fleet.engines.lemonade_models import parse_models
from lilbee.providers.fleet.host_caps import HostArch, HostCaps, HostOS, NpuVendor
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.memory_types import (
    NO_DISK_TENSORS,
    DiskTensors,
    MemoryEstimate,
    MemoryKind,
    MemoryRequest,
)
from lilbee.providers.fleet.model_memory import estimate_gguf_memory, estimate_memory
from lilbee.providers.gguf_meta import read_gguf_metadata, starts_with_gguf_magic
from lilbee.providers.roles import RerankMode, RoleTarget, WorkerRole

if TYPE_CHECKING:
    from lilbee.catalog.models import CatalogModel

_VERSION = LEMONADE_VERSION
_FLM_TAG = LEMONADE_FLM_TAG
"""The ``flm.npu`` tag in ``backend_versions.json`` of the Lemonade release ``_VERSION``."""
_MODELS_URL = f"https://raw.githubusercontent.com/ROCm/FastFlowLM/{_FLM_TAG}/src/model_list.json"
_TOOL = "lemond"
_BACKEND = "npu"
_HOST = "127.0.0.1"
_LICENCES = ["Apache-2.0 AND MIT AND BSD-3-Clause AND ISC AND curl"]
"""The licence terms of the pack: Lemonade, the libraries that it links in, and libdrm on Linux."""
_PACK_LIBRARIES = ["drm_amdgpu"]
"""Libraries of the Linux pack, by name without prefix or suffix; the Windows pack holds none."""
_LIBRARY_PATH_VAR = "LD_LIBRARY_PATH"
_XDNA2 = "XDNA2"
_SUPPORTED_SYSTEMS = frozenset({HostOS.LINUX, HostOS.WINDOWS})
_ENDPOINTS = {
    WorkerRole.CHAT: "/v1/chat/completions",
    WorkerRole.EMBED: "/v1/embeddings",
}
_DATA_DIRNAME = ".lemonade-data"
_RECIPE = "flm"
_RECIPE_LLAMACPP = "llamacpp"
_USER_PREFIX = "user."
_KEY_CHECKPOINT = "checkpoint"
_KEY_RECIPE = "recipe"
_KEY_LABELS = "labels"
_KEY_CTX = "ctx_size"
_KEY_CHECKPOINTS = "checkpoints"
_KEY_MAIN = "main"
_KEY_MMPROJ = "mmproj"
_KEY_SOURCE = "source"
_SOURCE_LOCAL = "local_path"
_KEY_BACKEND = "llamacpp_backend"
_BACKEND_CPU = "cpu"
_KEY_LLAMA_ARGS = "llamacpp_args"
_KEY_PREFER_SYSTEM = "prefer_system"
_LABEL_EMBEDDINGS = "embeddings"
_TMP_SUFFIX = ".tmp"
_INSTALL_DOCS_URL = "https://lemonade-server.ai/docs/guide/install/"
_INSTALL_HINT = (
    "lilbee has no Lemonade pack. Unpack the lemonade-embeddable archive from "
    f"https://github.com/lemonade-sdk/lemonade/releases/tag/v{_VERSION}, "
    f"then put the folder with {_TOOL} on PATH. "
    f"On Linux, the Lemonade packages from {_INSTALL_DOCS_URL} also install {_TOOL}. "
    f"On Windows, use the archive: the Windows installer has no {_TOOL}."
)

_PROFILE = RequestProfile(
    embed_fields={},
    stream_fields={},
    tokenize_path=None,
    detokenize_path=None,
    apply_template_path="/apply-template",
    label="Lemonade",
    context_overflow=TYPED_CONTEXT_OVERFLOW,
    batch_overflow=None,
    unreadable_embedding_hint="Lemonade answers embeddings as lists of floats.",
    reasoning_field="reasoning_content",
    silent_prefill=True,
)
_HEALTH_PATH = "/v1/health"
_SYSTEM_INFO_PATH = "/v1/system-info"
_DEVICE_NPU = "npu"
_KNOWN_DEVICES = frozenset({"cpu", "gpu"})
_OTHER_DEVICE = "another device"
_STATE_UNSUPPORTED = "unsupported"
_NPU_FIX = "Check that the AMD XDNA driver is installed, then restart lilbee."
_NO_NPU = "This machine has no NPU that Lemonade can use"
_NO_NPU_FIX = "Choose a CPU or GPU engine for this role."
_RUNS_HERE = "Lemonade runs on the GPU or CPU here."
_MODELS_NEED_NPU = "These models need an AMD XDNA2 NPU."


def npu_refusal(health: Any, name: str) -> str | None:
    """None when the ``/v1/health`` reply *health* lists *name* loaded on the NPU.

    Otherwise the error says what the reply shows instead, another device or no such
    model, and how to fix it. ``device`` is a space-separated list, such as ``gpu npu``.
    """
    # isinstance: the reply is untyped JSON from the network
    loaded = health.get("all_models_loaded") if isinstance(health, dict) else None
    for entry in loaded if isinstance(loaded, list) else []:
        if isinstance(entry, dict) and entry.get("model_name") == name:
            device = entry.get("device")
            if isinstance(device, str) and _DEVICE_NPU in device.split():
                return None
            where = f"the {device.upper()}" if isinstance(device, str) else _OTHER_DEVICE
            # A client gets a device name only when lilbee knows it.
            shown = where if device in _KNOWN_DEVICES else _OTHER_DEVICE
            full = f"Lemonade loaded {name} on {where}, not the NPU. {_NPU_FIX}"
            return split_text(full, f"Lemonade loaded {name} on {shown}, not the NPU. {_NPU_FIX}")
    return f"Lemonade does not list {name} as loaded, so it cannot confirm the NPU. {_NPU_FIX}"


def no_npu_refusal(info: Any) -> str | None:
    """The no-NPU error when the ``/v1/system-info`` reply *info* says flm cannot run here.

    The error carries Lemonade's own message and names the fix. None when the reply does
    not say so.
    """
    try:
        backend = info["recipes"][_RECIPE]["backends"][_BACKEND]
        state, message = backend["state"], backend.get("message")
    except (KeyError, TypeError):
        return None
    if state != _STATE_UNSUPPORTED:
        return None
    # isinstance: the reply is untyped JSON from the network
    if isinstance(message, str) and message.strip():
        full = f"{_NO_NPU}: {message.strip().rstrip('.')}. {_NO_NPU_FIX}"
        return split_text(full, f"{_NO_NPU}. {_NO_NPU_FIX}")
    return f"{_NO_NPU}. {_NO_NPU_FIX}"


def data_root() -> Path:
    """The folder that holds every Lemonade role folder, apart from any Lemonade of the user."""
    return engines_root(active_config().models_dir) / _DATA_DIRNAME


def role_dir(role: WorkerRole, replica: int) -> Path:
    """The private cache, config and model view of one role instance."""
    return data_root() / f"{role.value}-{replica}"


def _entry_name(role: WorkerRole) -> str:
    """The key of the model of *role* in ``user_models.json``."""
    return f"lilbee-{role.value}"


def model_name(role: WorkerRole) -> str:
    """The name Lemonade gives the model of *role* in requests and in ``recipe_options.json``."""
    return f"{_USER_PREFIX}{_entry_name(role)}"


def _role_profile(role: WorkerRole) -> RequestProfile:
    """The profile of *role*: it reads the NPU claim back and explains a refused load."""
    return replace(
        _PROFILE,
        device_check=UpstreamCheck(_HEALTH_PATH, partial(npu_refusal, name=model_name(role))),
        load_failure_check=UpstreamCheck(_SYSTEM_INFO_PATH, no_npu_refusal),
    )


_PROFILES = {role: _role_profile(role) for role in _ENDPOINTS}


def _write_atomic(path: Path, text: str) -> None:
    """Write *text* to *path* through a temporary file, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + _TMP_SUFFIX)
    try:
        tmp.write_text(text, encoding="utf-8")
        replace_past_sharing_refusal(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def uses_npu(host: HostCaps) -> bool:
    """True when *host* runs the NPU recipe: it has an XDNA2 NPU, or its NPU list is unread.

    Any other host runs the llama.cpp recipe of Lemonade, which picks the GPU or the CPU backend.
    """
    return npu_gate(host, NpuVendor.AMD, _XDNA2).ok


def _session_uses_npu() -> bool:
    from lilbee.catalog.runnable import session_host

    return uses_npu(session_host())


def _gguf_source(model: Path, mmproj: Path | None) -> dict[str, Any]:
    """The entry fields that name a GGUF file on disk, with its projector when it has one."""
    files: dict[str, Any] = {_KEY_CHECKPOINT: str(model)}
    if mmproj is not None:
        files = {_KEY_CHECKPOINTS: {_KEY_MAIN: str(model), _KEY_MMPROJ: str(mmproj)}}
    return {**files, _KEY_RECIPE: _RECIPE_LLAMACPP, _KEY_SOURCE: _SOURCE_LOCAL}


def _tag_source(ticket: Path) -> dict[str, Any]:
    """The entry fields that name a ticket's model, which ``lemond`` downloads by its tag."""
    recipe = _RECIPE if _session_uses_npu() else _RECIPE_LLAMACPP
    return {_KEY_CHECKPOINT: read_checkpoint(ticket), _KEY_RECIPE: recipe}


def _registration(role: WorkerRole, request: LaunchRequest) -> dict[str, dict[str, Any]]:
    """The ``user_models.json`` content: the one model of *role*, a GGUF file or an NPU tag."""
    if starts_with_gguf_magic(request.model_path):
        entry = _gguf_source(request.model_path, request.mmproj)
    else:
        entry = _tag_source(request.model_path)
    if role is WorkerRole.EMBED:
        entry[_KEY_LABELS] = [_LABEL_EMBEDDINGS]
    return {_entry_name(role): entry}


def _llama_args(request: LaunchRequest) -> list[str]:
    """The planned flags that ``lemond`` passes on to its llama-server."""
    args = attention_args(request.flash_attn, request.cache_type)
    if request.batch_size is not None:
        batch = str(request.batch_size)
        args += ["--batch-size", batch, "--ubatch-size", batch]
    return args


def _recipe_options(role: WorkerRole, request: LaunchRequest) -> dict[str, dict[str, Any]]:
    """The ``recipe_options.json`` content: the window, a CPU backend and llama-server flags.

    A GGUF launch names the cache the memory estimate assumes and the planned batch size.
    """
    options: dict[str, Any] = {_KEY_CTX: request.ctx_per_slot * request.slots}
    if request.target is RoleTarget.CPU:
        options[_KEY_BACKEND] = _BACKEND_CPU
    if starts_with_gguf_magic(request.model_path) and (args := _llama_args(request)):
        options[_KEY_LLAMA_ARGS] = " ".join(args)
    return {model_name(role): options}


def _prepare(spec: RoleServerSpec, request: LaunchRequest) -> Path:
    """Write the folders, the config and the model registration of one role; safe to repeat."""
    root = role_dir(spec.role, request.replica)
    (root / "cache").mkdir(parents=True, exist_ok=True)
    registry = _registration(spec.role, request)
    options = _recipe_options(spec.role, request)
    # A llama-server on PATH must not replace the one that lemond ships.
    server = {"websocket_port": "auto", _RECIPE_LLAMACPP: {_KEY_PREFER_SYSTEM: False}}
    config = root / "config"
    _write_atomic(config / "config.json", json.dumps(server, indent=2))
    _write_atomic(config / "user_models.json", json.dumps(registry, indent=2))
    _write_atomic(config / "recipe_options.json", json.dumps(options, indent=2))
    return root


class LemonadeAdapter:
    """Lemonade behind the engine contract: chat and embed on an XDNA2 NPU, else the GPU or CPU."""

    name = EngineName.LEMONADE
    architectures: frozenset[str] = frozenset()
    served_roles = frozenset(_ENDPOINTS)
    takes_device_names = False
    gpu_vendors = PLAN_CARDS
    spec_values = NO_SPEC_VALUES
    max_spec_slots: int | None = None
    concatenates_pooling = False
    key_option = KeyOption(env="LEMONADE_API_KEY")
    port_choices: tuple[int, ...] = ()
    writes_own_log = False
    bundled = False
    server_process = ServerProcess(name=_TOOL, folder=data_root)
    install_hint = _INSTALL_HINT
    install_docs_url = _INSTALL_DOCS_URL
    models_url = _MODELS_URL
    models_requirement = _MODELS_NEED_NPU

    @property
    def formats(self) -> frozenset[ModelFormat]:
        """XDNA, and GGUF on a supported host that has no XDNA2 NPU."""
        from lilbee.catalog.runnable import session_host

        host = session_host()
        if self.host_gate(host).ok and not uses_npu(host):
            return frozenset({ModelFormat.XDNA, ModelFormat.GGUF})
        return frozenset({ModelFormat.XDNA})

    @property
    def memory_kind(self) -> MemoryKind:
        """Sized where GGUF loads, so the window shrinks to fit; else a fixed reserve."""
        sized = ModelFormat.GGUF in self.formats
        return MemoryKind.SIZED if sized else MemoryKind.FIXED_RESERVE

    def parse_models(self, payload: Any) -> list[CatalogModel]:
        return parse_models(payload)

    def arch_set(self, fmt: ModelFormat, role: WorkerRole | None, host: HostCaps) -> ArchSet | None:
        return None

    def host_gate(self, host: HostCaps) -> HostGate:
        """Linux or Windows on x86_64; with no XDNA2 NPU it runs on the GPU or CPU, by name only."""
        if host.os is None or host.arch is None:
            return PLATFORM_UNREAD
        if host.os not in _SUPPORTED_SYSTEMS or host.arch is not HostArch.X86_64:
            return HostGate(False, f"Lemonade is not offered on {host.os.value} {host.arch.value}.")
        gate = npu_gate(host, NpuVendor.AMD, _XDNA2)
        if gate.ok:
            return gate
        return HostGate(
            True,
            f"{gate.reason} {_RUNS_HERE}",
            known=False,
            lists_models=False,
            hidden_text=f"{gate.reason} {_MODELS_NEED_NPU}",
        )

    def binary(self) -> Path:
        from lilbee.catalog.runnable import session_host
        from lilbee.providers.fleet.engines.choice import store_tool

        tool = store_tool(self.pin_record(), _TOOL, session_host()) or self.user_binary()
        if tool is None:
            raise for_client(
                ProviderError(
                    "The Lemonade engine is not installed. " + self.install_step(),
                    kind=ProviderErrorKind.NOT_FOUND,
                )
            )
        return tool

    def install_step(self) -> str:
        """The install command when a pack is published, else the manual steps."""
        from lilbee.catalog.runnable import session_host
        from lilbee.providers.fleet.engines.choice import install_advice

        if not self.pin_record()["sha256"]:
            return _INSTALL_HINT
        return install_advice(self, session_host())

    def user_binary(self) -> Path | None:
        """The ``lemond`` that the user put on PATH, or ``None``."""
        found = shutil.which(_TOOL)
        return None if found is None else Path(found)

    def identity(self, binary: Path) -> str:
        return f"{self.name.value} {_VERSION} {binary}"

    def pack_libraries(self, host_os: HostOS | None) -> Sequence[str]:
        return _PACK_LIBRARIES if host_os is HostOS.LINUX else ()

    def pin_record(self) -> Mapping[str, Any]:
        from lilbee.catalog.runnable import session_host

        host = session_host()
        return {
            "engine": self.name.value,
            "version": _VERSION,
            "backend": _BACKEND,
            "sha256": pack_digest(self.name.value, _VERSION, host, _BACKEND),
            "tool": _TOOL,
            "launch": [_TOOL, "--port", PORT_SLOT],
            "platforms": pack_platforms(self.name.value, _VERSION, host, _BACKEND),
            "memory": {"sizing": None, "rule": MemoryKind.FIXED_RESERVE.value},
            "licenses": pack_licences(self.name.value, _VERSION, host, _BACKEND, _LICENCES),
            "libraries": self.pack_libraries(host.os),
        }

    def role_spec(
        self, role: WorkerRole, rerank_mode: RerankMode | None, meta: dict[str, str] | None
    ) -> RoleServerSpec:
        if role not in self.served_roles:
            raise for_client(ProviderError(f"Engine {self.name.value} does not serve {role}."))
        return RoleServerSpec(role, _ENDPOINTS[role], (), server_capable=True)

    def launch_argv(self, spec: RoleServerSpec, request: LaunchRequest) -> list[str]:
        """The ``lemond`` command, after the role folder holds its config and model entry.

        ``lemond`` downloads an NPU model on its first load and picks the ports of
        its model server and WebSocket itself.
        """
        root = _prepare(spec, request)
        return [
            str(request.binary),
            "--port",
            PORT_SLOT,
            "--host",
            _HOST,
            "--no-broadcast",
            str(root / "cache"),
            str(root / "config"),
        ]

    def device_targets(self, binary: Path) -> frozenset[RoleTarget]:
        if _session_uses_npu():
            return frozenset({RoleTarget.NPU})
        return frozenset({RoleTarget.GPU, RoleTarget.CPU})

    def discover_devices(self, binary: Path) -> DeviceProbe:
        return DeviceProbe(devices=[], output="", spoke_protocol=False, has_listing=False)

    def estimate_memory(self, request: MemoryRequest) -> MemoryEstimate:
        if starts_with_gguf_magic(request.model_path):
            return estimate_gguf_memory(request)
        return estimate_memory(ModelFormat.XDNA, request)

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
        """The header of a GGUF file, else the window that the ticket records, or ``None``.

        A ticket from a release that recorded no window gives ``None``, so the default bound
        holds.
        """
        if starts_with_gguf_magic(path):
            return read_gguf_metadata(path)
        window = read_context_length(path)
        return None if window is None else {"context_length": str(window)}

    def assert_loadable(self, repo: str, filename: str, token: HfToken) -> None:
        return None

    def runtime_env(self, binary: Path) -> Mapping[str, str]:
        """The ``lib`` folder of the pack on ``LD_LIBRARY_PATH``, when the pack has one."""
        resolved = binary.resolve()
        lib = resolved.parent.parent / "lib"
        in_store = engines_root(active_config().models_dir).resolve() in resolved.parents
        if not (in_store and lib.is_dir()):
            return {}
        existing = os.environ.get(_LIBRARY_PATH_VAR, "")
        return {_LIBRARY_PATH_VAR: os.pathsep.join(p for p in (str(lib), existing) if p)}

    def target_env(self, target: RoleTarget, cards: int) -> Mapping[str, str]:
        return {}

    def ctx_cap(self, target: RoleTarget) -> int | None:
        return None

    def swap_extras(self, launch: InstanceLaunch) -> Mapping[str, Any]:
        return {"checkEndpoint": "/live", "useModelName": model_name(launch.role)}

    def request_profile(self, role: WorkerRole) -> RequestProfile:
        return _PROFILES.get(role, _PROFILE) if _session_uses_npu() else _PROFILE


LEMONADE = LemonadeAdapter()
ADAPTER = LEMONADE
