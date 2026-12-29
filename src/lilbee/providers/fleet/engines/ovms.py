"""The OpenVINO Model Server adapter: chat, embed, rerank and vision of OpenVINO IR models."""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from lilbee._generated.engine_pins import OVMS_VERSION
from lilbee.catalog.hf_client import HfToken
from lilbee.catalog.types import ArchSet, ModelFormat
from lilbee.core.client_text import for_client, joined
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.adapters import NO_SPEC_VALUES, RoleServerSpec
from lilbee.providers.fleet.devices import DeviceProbe, FleetDevice
from lilbee.providers.fleet.engine_key import KeyOption
from lilbee.providers.fleet.engine_manifest import (
    pack_digest,
    pack_licences,
    pack_platforms,
)
from lilbee.providers.fleet.engines.base import (
    PORT_SLOT,
    EngineName,
    LaunchRequest,
    RequestProfile,
    RerankShape,
    ServerProcess,
)
from lilbee.providers.fleet.engines.host_gate import PASS, PLATFORM_UNREAD, HostGate, npu_gate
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
from lilbee.providers.fleet.model_memory import OVMS_RERANK_BATCH, estimate_memory
from lilbee.providers.roles import RerankMode, RoleTarget, WorkerRole

_VERSION = OVMS_VERSION
_BACKEND = "openvino"
_TOOL = "ovms"
_INSTALL_DOCS_URL = (
    "https://docs.openvino.ai/2026/model-server/ovms_docs_deploying_server_baremetal.html"
)
_LIBRARY_PATH_VAR = "LD_LIBRARY_PATH"
_INSTALL_HINT = (
    "lilbee has no OpenVINO Model Server pack for this computer. "
    f"Install OpenVINO Model Server {_VERSION} as {_INSTALL_DOCS_URL} tells, "
    f"then put the folder with {_TOOL} on PATH and set {_LIBRARY_PATH_VAR} to its lib folder."
)
_PACK_LIBRARIES = ["openvino", "ovms_shared"]
"""Libraries that the Linux pack must hold, by name without prefix or suffix."""
_WINDOWS_PACK_LIBRARIES = ["openvino"]
"""Libraries that the Windows pack must hold: its server file has no separate shared library."""
_LICENCES = [
    "Apache-2.0 AND MIT AND BSD-2-Clause AND BSD-3-Clause AND ISC AND Zlib AND BSL-1.0 "
    "AND Unicode-3.0 AND curl AND libpng-2.0 AND IJG AND OpenSSL "
    "AND LicenseRef-Intel-Simplified-Software-License "
    "AND LicenseRef-libgit2-linking-exception AND LicenseRef-ittnotify-GPL-2.0-option"
]
"""The licence expression of the Linux pack; the pack states the same one."""
_WINDOWS_TERM = "LicenseRef-Microsoft-VC-Runtime"
"""The licence term of the Windows pack's Visual C++ runtime files; the pack tools read it here."""
_WINDOWS_LICENCES = [f"{_LICENCES[0]} AND {_WINDOWS_TERM}"]
"""The licence expression of the Windows pack: the Linux terms and the Visual C++ runtime."""
_SUPPORTED_HOSTS = frozenset({(HostOS.LINUX, HostArch.X86_64), (HostOS.WINDOWS, HostArch.X86_64)})
_HOST = "127.0.0.1"
_INTEL_PCI_VENDOR = 0x8086
_SERVED_NAME = "default_model"
"""The one name OVMS serves the model under; llama-swap rewrites the model of a request to it."""
_TASKS = {
    WorkerRole.CHAT: "text_generation",
    WorkerRole.EMBED: "embeddings",
    WorkerRole.RERANK: "rerank",
    WorkerRole.VISION: "text_generation",
}
_ENDPOINTS = {
    WorkerRole.CHAT: "/v3/chat/completions",
    WorkerRole.EMBED: "/v3/embeddings",
    WorkerRole.RERANK: "/v3/rerank",
    WorkerRole.VISION: "/v3/chat/completions",
}
_POSITION_KEY = "max_position_embeddings"
_DEVICES = {RoleTarget.CPU: "CPU", RoleTarget.GPU: "GPU", RoleTarget.NPU: "NPU"}
"""The ``--target_device`` value of each target a launch accepts."""
_PIN_LAUNCH = [
    "{binary}",
    "--model_path",
    "{model}",
    "--model_name",
    _SERVED_NAME,
    "--rest_port",
    PORT_SLOT,
]

_PROFILE = RequestProfile(
    embed_fields={},
    stream_fields={},
    tokenize_path=None,
    detokenize_path=None,
    apply_template_path="/apply-template",
    label="OpenVINO Model Server",
    context_overflow=re.compile("exceeds model max length", re.IGNORECASE),
    batch_overflow=None,
    unreadable_embedding_hint="OpenVINO Model Server returned vectors that could not be decoded.",
    reasoning_field="reasoning_content",
    structured_output=False,
)
_RERANK_PROFILE = replace(
    _PROFILE,
    rerank_path="/v3/rerank",
    rerank_shape=RerankShape.DOCUMENTS,
    rerank_model=_SERVED_NAME,
    batch_limit=OVMS_RERANK_BATCH,
)
_CHAT_PROFILE = replace(
    _PROFILE,
    window_tokenize_path="/v3/tokenize",
    window_tokenize_model=_SERVED_NAME,
)


def _position_limit(model_dir: Path) -> int | None:
    """The input length that the model's ``config.json`` names, or ``None``."""
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    limit = config.get(_POSITION_KEY) if isinstance(config, dict) else None
    if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
        return limit
    return None


class OvmsAdapter:
    """OpenVINO Model Server behind the engine contract.

    It loads OpenVINO IR folders only, one model for each process. Its HTTP port is
    ``--rest_port``; ``--port`` is its gRPC port, which lilbee leaves off. Its routes sit
    under ``/v3``, and its rerank route takes the Cohere request shape. A vision model is a
    text-generation model whose IR folder holds a vision encoder; it takes an image as a data
    URI in the chat request.

    An installed pack comes first and an ``ovms`` that the user put on PATH second.
    """

    name = EngineName.OVMS
    formats = frozenset({ModelFormat.OPENVINO})
    architectures: frozenset[str] = frozenset()
    served_roles = frozenset(_TASKS)
    memory_kind = MemoryKind.SIZED
    takes_device_names = False
    gpu_vendors: frozenset[PCIVendorID] | None = frozenset({PCIVendorID.INTEL})
    spec_values = NO_SPEC_VALUES
    max_spec_slots: int | None = None
    concatenates_pooling = False
    key_option = KeyOption(env="API_KEY")
    port_choices: tuple[int, ...] = ()
    writes_own_log = False
    bundled = False
    server_process = ServerProcess(name=_TOOL)
    install_hint = _INSTALL_HINT
    install_docs_url = _INSTALL_DOCS_URL

    def arch_set(self, fmt: ModelFormat, role: WorkerRole | None, host: HostCaps) -> ArchSet | None:
        return None

    def host_gate(self, host: HostCaps) -> HostGate:
        """Linux or Windows on x86_64 only. The CPU device runs on any x86 CPU."""
        if host.os is None or host.arch is None:
            return PLATFORM_UNREAD
        if (host.os, host.arch) not in _SUPPORTED_HOSTS:
            return HostGate(
                False, f"OpenVINO Model Server is not offered on {host.os.value} {host.arch.value}."
            )
        return PASS

    def binary(self) -> Path:
        from lilbee.catalog.runnable import session_host
        from lilbee.providers.fleet.engines.choice import install_advice, store_tool

        host = session_host()
        record = self.pin_record()
        tool = store_tool(record, _TOOL, host) or self.user_binary()
        if tool is None:
            advice = install_advice(self, host) if record["sha256"] else _INSTALL_HINT
            raise for_client(
                ProviderError(
                    joined("The OpenVINO Model Server engine is not installed. ", advice),
                    kind=ProviderErrorKind.NOT_FOUND,
                )
            )
        return tool

    def user_binary(self) -> Path | None:
        """The ``ovms`` that the user put on PATH, or ``None``."""
        found = shutil.which(_TOOL)
        return None if found is None else Path(found)

    def identity(self, binary: Path) -> str:
        return f"{self.name.value} {_VERSION} {binary}"

    def pack_libraries(self, host_os: HostOS | None) -> Sequence[str]:
        return _WINDOWS_PACK_LIBRARIES if host_os is HostOS.WINDOWS else _PACK_LIBRARIES

    def pin_record(self) -> Mapping[str, Any]:
        from lilbee.catalog.runnable import session_host

        host = session_host()
        windows = host.os is HostOS.WINDOWS
        return {
            "engine": self.name.value,
            "version": _VERSION,
            "backend": _BACKEND,
            "sha256": pack_digest(self.name.value, _VERSION, host, _BACKEND),
            "tool": _TOOL,
            "launch": _PIN_LAUNCH,
            "platforms": pack_platforms(self.name.value, _VERSION, host, _BACKEND),
            "memory": {"sizing": None, "rule": None},
            "licenses": pack_licences(
                self.name.value,
                _VERSION,
                host,
                _BACKEND,
                _WINDOWS_LICENCES if windows else _LICENCES,
            ),
            "libraries": self.pack_libraries(host.os),
        }

    def role_spec(
        self, role: WorkerRole, rerank_mode: RerankMode | None, meta: dict[str, str] | None
    ) -> RoleServerSpec:
        if role not in self.served_roles:
            raise for_client(ProviderError(f"Engine {self.name.value} does not serve {role}."))
        return RoleServerSpec(role, _ENDPOINTS[role], ("--task", _TASKS[role]), server_capable=True)

    def launch_argv(self, spec: RoleServerSpec, request: LaunchRequest) -> list[str]:
        """The server command; the HTTP port is ``--rest_port`` and the gRPC port stays off.

        An embed launch on the NPU bounds the input and cuts a longer one: the NPU compiles for
        one fixed length. The bound is the smaller of the window and the model's position limit.
        A chat launch caps the sequences at the slots: lilbee sends the server more requests than
        it has slots, and the cache of each running sequence is memory the charge does not hold.
        """
        device = _DEVICES.get(request.target, _DEVICES[RoleTarget.CPU])
        bound: list[str] = []
        if spec.role is WorkerRole.EMBED and request.target is RoleTarget.NPU:
            limit = _position_limit(request.model_path) or request.ctx_per_slot
            limit = min(limit, request.ctx_per_slot)
            bound = ["--max_length", str(limit), "--truncate", "true"]
        elif spec.role is WorkerRole.CHAT:
            bound = ["--max_num_seqs", str(request.slots)]
        return [
            str(request.binary),
            "--model_path",
            str(request.model_path),
            "--model_name",
            _SERVED_NAME,
            "--rest_bind_address",
            _HOST,
            "--rest_port",
            PORT_SLOT,
            "--target_device",
            device,
            *spec.extra_args,
            *bound,
        ]

    def discover_devices(self, binary: Path) -> DeviceProbe:
        return DeviceProbe(devices=[], output="", spoke_protocol=False, has_listing=False)

    def device_targets(self, binary: Path) -> frozenset[RoleTarget]:
        from lilbee.catalog.runnable import session_host

        host = session_host()
        targets = {RoleTarget.CPU}
        if _INTEL_PCI_VENDOR in host.display_vendors:
            targets.add(RoleTarget.GPU)
        npu = npu_gate(host, NpuVendor.INTEL)
        if npu.ok and npu.known:
            targets.add(RoleTarget.NPU)
        return frozenset(targets)

    def estimate_memory(self, request: MemoryRequest) -> MemoryEstimate:
        return estimate_memory(ModelFormat.OPENVINO, request)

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
        """The window of the chat model, from the ``config.json`` in its folder, or ``None``."""
        window = _position_limit(path)
        return None if window is None else {"context_length": str(window)}

    def assert_loadable(self, repo: str, filename: str, token: HfToken) -> None:
        return None

    def runtime_env(self, binary: Path) -> Mapping[str, str]:
        """``ovms/lib`` on ``LD_LIBRARY_PATH``: the binary finds ``libtbb`` only through it.

        The pack and the release archive hold ``bin/ovms`` beside ``lib``. A value already set
        stays after the new folder. Nothing is added when there is no ``lib`` folder.
        """
        lib = binary.resolve().parent.parent / "lib"
        if not lib.is_dir():
            return {}
        existing = os.environ.get(_LIBRARY_PATH_VAR, "")
        return {_LIBRARY_PATH_VAR: os.pathsep.join(p for p in (str(lib), existing) if p)}

    def target_env(self, target: RoleTarget, cards: int) -> Mapping[str, str]:
        return {}

    def ctx_cap(self, target: RoleTarget) -> int | None:
        return None

    def swap_extras(self, launch: InstanceLaunch) -> Mapping[str, Any]:
        return {"checkEndpoint": "/v2/health/ready", "useModelName": _SERVED_NAME}

    def request_profile(self, role: WorkerRole) -> RequestProfile:
        if role is WorkerRole.RERANK:
            return _RERANK_PROFILE
        return _CHAT_PROFILE if role is WorkerRole.CHAT else _PROFILE


OVMS = OvmsAdapter()
ADAPTER = OVMS
