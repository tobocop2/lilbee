"""Enumerate and pin GPUs using the llama-server binary's own device view.

The hazard this avoids: a device index from one API (Vulkan) is meaningless to
another (CUDA); the same ordinal can be a different physical card. So both
enumeration and pinning go through the binary's native backend index space,
obtained from ``llama-server --list-devices``. The Vulkan VRAM probe is only a
fallback when the binary can't enumerate. See docs/internals/engine.md.
"""

from __future__ import annotations

import logging
import re
import signal
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.gpu_select import USABLE_VULKAN_TYPES, VkDeviceType
from lilbee.providers.fleet.openvino_listing import (
    OPENVINO_BACKEND,
    is_integrated,
    planned_gpu_name,
)
from lilbee.providers.fleet.pci import PciAddress
from lilbee.providers.fleet.proc import run_bounded
from lilbee.providers.fleet.redact import redact_output
from lilbee.providers.roles import EngineBackend
from lilbee.runtime.vc_runtime import STATUS_DLL_NOT_FOUND, VC_REDIST_URL

if TYPE_CHECKING:
    from lilbee.providers.fleet.gpu_backends.nvidia import NvidiaCard

log = logging.getLogger(__name__)

_LIST_DEVICES_TIMEOUT_S = 60.0
# How long to wait for a killed probe to be reaped before abandoning it: a child
# wedged in uninterruptible GPU-driver I/O ignores even SIGKILL.
_PROBE_KILL_WAIT_S = 5.0
# How much of the probe's own output to quote in a diagnostic. Enough to carry
# the driver's error line, short enough to stay a readable message.
_PROBE_TAIL_CHARS = 400
_TOPO_TIMEOUT_S = 15.0
_GPU_LABEL_RE = re.compile(r"^GPU(\d+)$")
# llama-server prints this before the device loop, so a run that lists no GPUs
# still prints it. Its absence means the binary never got as far as enumerating.
_DEVICE_LIST_HEADER = "Available devices:"
DLL_MISSING_LEAD = "The engine could not start because a DLL it needs is missing"
# Windows status STATUS_ILLEGAL_INSTRUCTION; POSIX reports the same death as SIGILL.
_STATUS_ILLEGAL_INSTRUCTION = 0xC000001D
_ILLEGAL_INSTRUCTION_STATUSES = frozenset({-signal.SIGILL, _STATUS_ILLEGAL_INSTRUCTION})
# nvidia-smi emits SGR escapes (e.g. an underlined header) even when stdout is
# not a tty; strip them or the header's GPU labels never match.
_ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")
# A topo-matrix header is 2+ leading GPU labels; a data row has exactly one. And
# a link needs at least two GPUs to exist between.
_TOPO_MIN_GPUS = 2
MIB = 1024 * 1024
# Per-backend visible-devices env vars (the probe inherits them; the children
# re-emit them, composed through any parent restriction).
_CUDA_ORDER_VAR = "CUDA_DEVICE_ORDER"
_PCI_BUS_ID_ORDER = "PCI_BUS_ID"
# "  CUDA0: NVIDIA GeForce RTX 3090 (24268 MiB, 23500 MiB free)"
_DEVICE_RE = re.compile(
    r"^\s*([A-Za-z]+)(\d+):\s*(.+?)\s*\((\d+)\s*MiB(?:,\s*(\d+)\s*MiB\s*free)?\)\s*$"
)
# The engine's own name for the backend. Vendor-agnostic, so several rules key
# on it: a Vulkan device's type has to be asked of the loader, and its util
# source is chosen by the vendor in its device name rather than by the backend.
VULKAN_BACKEND = "Vulkan"
# The two names the engine listing gives a ROCm build.
AMD_BACKENDS = ("ROCm", "HIP")
# One row per backend string the engine prints: its pin priority, and the name a
# client reports for it. Several engine names mean one backend (HIP is ROCm, MTL
# is Metal), so a surface that printed the raw name told two hosts apart that are
# the same machine class.
#
# The two tables below are derived from this one rather than transcribed beside
# it. Adding a backend is what makes a new GPU class usable at all, and with two
# hand-written tables that edit ranked the new backend while leaving it nameless,
# so a working GPU host reported "unknown".
_BACKENDS: dict[str, tuple[int, EngineBackend]] = {
    "CUDA": (3, EngineBackend.CUDA),
    "ROCm": (3, EngineBackend.ROCM),
    "HIP": (3, EngineBackend.ROCM),
    "MTL": (3, EngineBackend.METAL),
    "Metal": (3, EngineBackend.METAL),
    "SYCL": (2, EngineBackend.SYCL),
    OPENVINO_BACKEND: (2, EngineBackend.OPENVINO),
    VULKAN_BACKEND: (1, EngineBackend.VULKAN),
}
# Pin priority when a build reports more than one GPU backend: a real GPU backend
# always wins over Vulkan, which wins over CPU.
_BACKEND_RANK = {name: rank for name, (rank, _) in _BACKENDS.items()}
# The engine's own backend names mapped to the name a client reports.
_REPORTED_BACKEND = {name: reported for name, (_, reported) in _BACKENDS.items()}
# Backends whose memory is always the host's: Apple Silicon reports a working-set
# slice of system RAM, never a dedicated pool.
METAL_BACKENDS = frozenset({"MTL", "Metal"})
# Below this, a reported total is a BIOS carveout rather than a card's own pool.
# An APU hands out a fixed slice of system RAM as "VRAM", often a few hundred
# MiB, and planned as a dedicated device that size it refuses every role while
# the machine has the whole system's memory to share. No real discrete GPU worth
# serving from ships with less.
_DEDICATED_VRAM_FLOOR = 2 * 1024 * MIB


@dataclass(frozen=True)
class FleetDevice:
    """One GPU as the binary's backend enumerates it (native index space)."""

    backend: str
    index: int
    name: str
    total_bytes: int
    free_bytes: int
    # Whether this device's memory is the host's memory. An integrated GPU or an
    # Apple Silicon Mac has no dedicated VRAM, so its reported total is a slice
    # of the same RAM the OS and every other process is using, and placement
    # must stay inside the system budget rather than treating it as headroom.
    unified: bool = False
    # Whether this device came from the host's Vulkan loader rather than from the
    # engine's own listing. Its index is then a raw loader ordinal, which is a
    # different space from the one the engine names its devices in, so it can be
    # sized against but never pinned by.
    from_loader: bool = False
    # The card's UUID where the reader has one (the driver query does; the
    # engine's listing does not). Empty when unknown.
    uuid: str = ""
    # The card's PCI bus address, the one identity every reader of the card shares. ``None``
    # when no reader printed it for this card; no guess stands in for it.
    pci: PciAddress | None = None


@dataclass(frozen=True)
class DeviceProbe:
    """The device probe's parsed devices plus its raw output for diagnostics."""

    devices: list[FleetDevice]
    output: str
    # Whether the engine answered --list-devices at all: exited cleanly and
    # printed the header it always prints. False means the binary does not speak
    # this protocol (a build predating the flag prints usage text and exits
    # non-zero), so its silence about devices is not a statement that there are
    # none. Defaults False so a probe that never ran is never mistaken for one
    # that ran and found nothing.
    spoke_protocol: bool = False
    # Whether the engine listed GPU devices and every one was rejected. Distinct
    # from a host that simply has none: the engine will still pick one of those
    # devices at launch unless it is told not to.
    refused_all: bool = False
    # Which backend the engine selected. Defaults to UNKNOWN so a probe that never
    # ran reports no claim rather than CPU.
    backend: EngineBackend = EngineBackend.UNKNOWN
    # False when the engine has no device listing to ask. Its empty result is then
    # not a probe that failed, so planning does not warn about it.
    has_listing: bool = True


def _parse_topo_matrix(topo_text: str) -> tuple[set[int], set[frozenset[int]]]:
    """GPU row indices and NVLink-joined pairs from ``nvidia-smi topo -m`` output.

    The matrix header row labels the GPU columns; each ``GPU<r>`` row lists the
    link type to each column (``NV#`` is NVLink; ``PIX``/``PHB``/``SYS`` are PCIe).
    """
    header_cols: list[int] = []
    gpu_rows: set[int] = set()
    pairs: set[frozenset[int]] = set()
    for line in _ANSI_SGR_RE.sub("", topo_text).splitlines():
        tokens = line.split()
        # Leading run of GPU-label tokens: the header is all labels (>=2), a data
        # row is one label ("GPU3") followed by link-type cells. split() strips the
        # header's leading whitespace, so this run length is what tells them apart.
        leading_labels: list[int] = []
        for token in tokens:
            match = _GPU_LABEL_RE.match(token)
            if match is None:
                break
            leading_labels.append(int(match.group(1)))
        if len(leading_labels) >= _TOPO_MIN_GPUS:
            header_cols = leading_labels
        elif len(leading_labels) == 1:
            row_idx = leading_labels[0]
            gpu_rows.add(row_idx)
            for col_idx, cell in zip(header_cols, tokens[1:], strict=False):
                if row_idx != col_idx and cell.startswith("NV"):
                    pairs.add(frozenset({row_idx, col_idx}))
    return gpu_rows, pairs


def host_lacks_nvlink() -> bool:
    """Whether this host's GPUs are joined only by PCIe (no NVLink anywhere).

    Tensor-splitting a large model across PCIe-only cards is all-reduce bound and
    much slower than over NVLink. Deliberately a host-level claim: the fleet's
    device indices live in the serving binary's backend index space, which does
    not map onto ``nvidia-smi``'s physical numbering under a visible-devices
    restriction (the very hazard this module exists to avoid), so per-pair
    verdicts against plan indices would be unreliable. Returns False (no claim)
    when the probe fails or reports fewer than two GPUs, so a non-NVIDIA or
    single-card host stays silent rather than warning wrongly.
    """
    try:
        stdout, _ = run_bounded(
            ["nvidia-smi", "topo", "-m"],
            timeout_s=_TOPO_TIMEOUT_S,
            kill_wait_s=_PROBE_KILL_WAIT_S,
            label="nvidia-smi topo",
        )
    except (OSError, subprocess.SubprocessError):
        return False
    gpu_rows, pairs = _parse_topo_matrix(stdout)
    return len(gpu_rows) >= _TOPO_MIN_GPUS and not pairs


@cache
def _warn_order_replaced(preset: str) -> None:
    """Warn once for each preset order that a child does not get."""
    log.warning(
        "Ignoring %s=%s: lilbee numbers NVIDIA cards in bus order, so it sets %s.",
        _CUDA_ORDER_VAR,
        preset,
        _PCI_BUS_ID_ORDER,
    )


def _bus_order(env: Mapping[str, str]) -> str:
    """The CUDA order of every child, with a warning when it replaces a preset order."""
    preset = env.get(_CUDA_ORDER_VAR)
    if preset and preset != _PCI_BUS_ID_ORDER:
        _warn_order_replaced(preset)
    return _PCI_BUS_ID_ORDER


def _probe_env(binary: Path) -> dict[str, str]:
    """Env for the probe: stable PCI ordering so CUDA indices match what we pin.

    ``visible_env`` sets the same order, so the probe, the spawned servers and the
    driver tools see one device ordering. The probe runs under the engine's own
    environment (pin, loader safety) and with the CUDA runtime libraries *binary*
    needs on its library path, so a zero-device result reflects an unusable GPU
    rather than a probe that lacked them.
    """
    from lilbee.providers.fleet.cuda_runtime import cuda_runtime_env
    from lilbee.providers.fleet.gpu_env import engine_environ

    env = engine_environ()
    env.update(cuda_runtime_env(binary))
    env[_CUDA_ORDER_VAR] = _bus_order(env)
    return env


class EngineDllMissingError(ProviderError):
    """The engine binary stopped at load time because a DLL it imports is absent."""


class EngineIllegalInstructionError(ProviderError):
    """The engine binary died on an instruction this CPU does not have."""


def probe_devices(binary: Path, *, timeout_s: float = _LIST_DEVICES_TIMEOUT_S) -> DeviceProbe:
    """Parse ``<binary> --list-devices``; empty devices when unavailable/unparseable.

    Filtered to a single GPU backend (the highest-ranked one present) so device
    indices are unambiguous when a build exposes several backends. A probe that
    does not respond within *timeout_s* raises a ``ProviderError`` naming the
    stuck probe: that is a wedged GPU driver, not a GPU-less host, and treating
    it as "no devices" would silently plan a CPU fleet on a GPU box. A probe
    stopped by a signal before it listed anything raises the same way.
    """
    try:
        output, returncode = _run_list_devices(binary, timeout_s)
    except (OSError, subprocess.SubprocessError) as exc:
        # Silently returning an empty probe here made an unrunnable binary look
        # exactly like a host with no GPU, and the fleet planned for CPU with
        # nothing said. The reason is the whole diagnosis: a wrong architecture,
        # a missing loader, a permission denial.
        log.warning(
            "Could not run the GPU device probe (%s --list-devices): %s. Continuing "
            "as though this host has no GPU; check that the engine binary is "
            "executable and built for this machine.",
            binary.name,
            exc,
        )
        return DeviceProbe([], "")
    parsed = _parse_devices(output)
    selected = _select_backend(parsed)
    offered = [d for d in parsed if d.backend in _BACKEND_RANK]
    answered = _DEVICE_LIST_HEADER in output
    if returncode == STATUS_DLL_NOT_FOUND and not answered:
        message = (
            f"{DLL_MISSING_LEAD} (status "
            f"0x{STATUS_DLL_NOT_FOUND:X}). The usual cause is a missing Microsoft "
            f"Visual C++ runtime. Install it from {VC_REDIST_URL}."
        )
        raise EngineDllMissingError(message, kind=ProviderErrorKind.SERVER, public_message=message)
    if returncode in _ILLEGAL_INSTRUCTION_STATUSES and not answered:
        message = (
            f"The engine {binary.name} stopped on an instruction this CPU does not have "
            f"(exit {returncode}). Install a build for an older CPU, or pick another engine."
        )
        raise EngineIllegalInstructionError(
            message, kind=ProviderErrorKind.CPU_UNSUPPORTED, public_message=message
        )
    if returncode < 0 and not answered:
        reason = (
            f"The GPU device probe ({binary.name} --list-devices) {_exit_phrase(returncode)} "
            "before it listed any device, so "
            "the engine cannot start. Something ended the probe: a GPU driver fault, "
            "the out-of-memory killer or a service manager. lilbee does not guess a GPU "
            "from the Vulkan loader of this computer here, because the engine would then fail the "
            "same way."
        )
        raise _probe_failure(reason, output)
    spoke = returncode == 0 and answered
    if not spoke and answered:
        # It knew the flag and started answering, then died. Blaming the flag
        # here sent the reader looking for the wrong engine build, when what
        # they have is a crash partway through enumeration.
        log.warning(
            "%s --list-devices printed its device header then crashed (exit %d), so the "
            "device list may be incomplete. This is usually a GPU driver or ICD fault "
            "during enumeration. The probe reported: %s",
            binary.name,
            returncode,
            _probe_tail(output),
        )
    elif not spoke:
        log.warning(
            "%s --list-devices exited %d without printing its device header, so it "
            "does not appear to support the flag. Falling back to the host's Vulkan "
            "loader to find GPUs; set %s if this is not the engine you meant to use.",
            binary.name,
            returncode,
            "LILBEE_ENGINE_DIR",
        )
    return DeviceProbe(
        attach_pci(selected),
        output,
        spoke_protocol=spoke,
        refused_all=bool(offered) and not selected,
        backend=_selected_backend(selected, spoke=spoke),
    )


def require_clean_probe_exit(binary: Path, returncode: int, output: str) -> None:
    """Raise a ``ProviderError`` naming the exit status or signal of a probe that did not exit 0."""
    if returncode == 0:
        return
    reason = (
        f"The device probe ({binary.name} --list-devices) {_exit_phrase(returncode)}, "
        "so its device list may be incomplete and the engine cannot be planned from it. "
        "A GPU driver fault, the out-of-memory killer or a service manager can end the probe."
    )
    raise _probe_failure(reason, output)


def _exit_phrase(returncode: int) -> str:
    """How a probe ended: the signal that stopped it, or its exit status."""
    if returncode < 0:
        return f"was stopped by signal {-returncode} ({_signal_name(-returncode)})"
    return f"exited with status {returncode}"


def _signal_name(number: int) -> str:
    """The name of POSIX signal *number*, or ``unknown signal``."""
    try:
        return signal.Signals(number).name
    except ValueError:
        return "unknown signal"


def _selected_backend(selected: list[FleetDevice], *, spoke: bool) -> EngineBackend:
    """Which backend the engine selected, or UNKNOWN when it did not answer.

    An empty device list means CPU only when the engine answered the question. A
    binary that never spoke the protocol said nothing about its backend, and
    calling that CPU labels a GPU host as a CPU one in every diagnostic.

    A selected device's backend is always a row of ``_BACKENDS``, because that is
    what the selector filters on, so this indexes rather than defaulting. A
    default here would turn a table the selector and the reporter disagree about
    into a working GPU host that reports "unknown", which is this function's own
    defect one backend along.
    """
    if selected:
        return _REPORTED_BACKEND[selected[0].backend]
    return EngineBackend.CPU if spoke else EngineBackend.UNKNOWN


def _run_list_devices(binary: Path, timeout_s: float) -> tuple[str, int]:
    """Run the probe with a bounded reap; raise on timeout.

    A probe wedged in uninterruptible GPU-driver I/O would otherwise hang the
    caller forever, since ``subprocess.run``'s timeout waits unbounded for the
    reap; ``run_bounded`` abandons an unkillable child after a short wait.

    The probe holds a device context and writes no state file, so nothing can reap
    it later by record. It is the one caller that opts into the lifetime binding,
    where the kernel offers one, and it is killed on the way out of every abort,
    not just the timeout.
    """
    try:
        return run_bounded(
            [str(binary), "--list-devices"],
            timeout_s=timeout_s,
            kill_wait_s=_PROBE_KILL_WAIT_S,
            env=_probe_env(binary),
            merge_stderr=True,
            label=f"{binary.name} --list-devices",
            bind_lifetime=True,
        )
    except subprocess.TimeoutExpired as exc:
        # Whatever the probe managed to print before it wedged says more than any
        # fixed advice can, and the fixed advice named one vendor's tool at a host
        # that may have neither that vendor nor that tool.
        reason = (
            f"The GPU device probe ({binary.name} --list-devices) did not respond "
            f"within {timeout_s:.0f}s, so the engine cannot start. The GPU driver is "
            "most likely wedged; check that your vendor's tool responds (nvidia-smi, "
            "rocm-smi, xpu-smi) and reboot the computer if it hangs."
        )
        raise _probe_failure(reason, _decoded_output(exc.output)) from None


def _decoded_output(output: object) -> str:
    """Partial child output from a timeout, which arrives as bytes even under text mode."""
    if isinstance(output, bytes):
        return output.decode(errors="replace")
    return output if isinstance(output, str) else ""


def _probe_tail(output: str) -> str:
    """The tail of what the probe printed, for a message that has to stay readable."""
    text = redact_output(output.strip())
    return text[-_PROBE_TAIL_CHARS:] if text else "(nothing)"


def _probe_failure(reason: str, output: str) -> ProviderError:
    """A failed probe: *reason* for a client, and what the probe printed beside it."""
    return ProviderError(
        f"{reason}\nThe probe reported: {_probe_tail(output)}",
        kind=ProviderErrorKind.SERVER,
        public_message=reason,
    )


def _parse_devices(text: str) -> list[FleetDevice]:
    devices: list[FleetDevice] = []
    # Sampled at most once per parse, and only when a line actually needs it:
    # free memory is live, so it is read fresh here rather than cached, and the
    # loader must not be opened once per device line to answer the same question.
    loader_free: dict[str, int] | None = None
    for line in text.splitlines():
        match = _DEVICE_RE.match(line)
        if match is None:
            continue
        backend, index, name, total_mib, free_mib = match.groups()
        if backend == OPENVINO_BACKEND:
            gpu_name = planned_gpu_name(line)
            if gpu_name is None:
                continue
            name = gpu_name
        total = int(total_mib) * MIB
        if total == 0:
            # No memory is not a small GPU, it is one that cannot hold a model:
            # a driver listing an adapter before its memory is queryable. Kept, it
            # is the smallest card in the fleet and collapses every budget sized
            # against the smallest, while the non-empty list switches off the
            # shared-memory budget a host with no usable GPU depends on.
            log.warning(
                "Ignoring GPU %s%s (%s): it reports no memory, so nothing can be "
                "placed on it. Check the GPU driver if this device should be usable.",
                backend,
                index,
                name.strip(),
            )
            continue
        if free_mib:
            free = int(free_mib) * MIB
        else:
            if loader_free is None:
                loader_free = _loader_free_bytes(backend)
            free = loader_free.get(name.strip(), total)
        devices.append(
            FleetDevice(
                backend,
                int(index),
                name.strip(),
                total,
                free,
                unified=_is_unified(backend, name.strip()) or total < _DEDICATED_VRAM_FLOOR,
            )
        )
    return devices


# Mesa and friends expose CPU rasterizers through the Vulkan loader, and
# llama.cpp's Vulkan backend enumerates them exactly like a GPU: same
# "VulkanN: <name> (<total> MiB, <free> MiB free)" shape, with system RAM
# reported as VRAM. Planning against one is worse than having no GPU at all,
# because the "VRAM" looks enormous: a host with a real iGPU beside lavapipe
# can be planned as a two-GPU machine and tensor-split across a real adapter
# and a software renderer, which runs orders of magnitude slower than either
# CPU inference or the iGPU alone.
_SOFTWARE_RENDERER_MARKERS = ("llvmpipe", "lavapipe", "softpipe", "swiftshader")


def _is_software_renderer(device: FleetDevice) -> bool:
    """Whether *device* is a CPU rasterizer masquerading as a GPU.

    A name test, so it only recognizes the rasterizers it already knows, and a
    renamed or newly written one walks past it. It stays as the answer for hosts
    where the Vulkan loader can't be opened from this process and the device
    type is therefore unavailable; where the type is available,
    ``_is_unusable_vulkan`` decides and this never gets the chance to be wrong.
    """
    name = device.name.casefold()
    return any(marker in name for marker in _SOFTWARE_RENDERER_MARKERS)


def _loader_free_bytes(backend: str) -> dict[str, int]:
    """Live free memory per device name, for a listing that printed no free figure.

    ggml omits the figure when the driver has no ``VK_EXT_memory_budget``, and
    treating the omission as "all of it" is how a desktop holding gigabytes of
    compositor and browser VRAM was planned as an empty card. The loader exposes
    that extension to this process even when the engine build cannot use it, so
    it is asked directly; a name it cannot speak for keeps the heap size.

    Empty for any other backend: the Vulkan loader knows nothing about the
    devices a CUDA or ROCm listing names.
    """
    if backend != VULKAN_BACKEND:
        return {}
    from lilbee.providers.fleet.gpu_select import vulkan_free_bytes_by_name

    return vulkan_free_bytes_by_name()


def _vulkan_device_type(name: str) -> VkDeviceType | None:
    """The loader's type for the Vulkan adapter the engine printed as *name*.

    ``None`` when the loader can't be reached or reports no adapter by that
    name, which reads as "no opinion": the device is kept and assumed dedicated,
    preserving the behaviour of hosts that never had a type to consult.
    """
    from lilbee.providers.fleet.gpu_select import vulkan_device_types_by_name

    return vulkan_device_types_by_name().get(name)


def _is_unusable_vulkan(device: FleetDevice) -> bool:
    """Whether *device* is a Vulkan adapter ggml would not choose to run on.

    ggml's Vulkan backend builds its device pool from discrete and integrated
    adapters only, and falls back to the first non-CPU adapter when it finds
    neither. In a VM that fallback is a paravirtual adapter (VMware SVGA,
    VirtIO-GPU Venus, QXL), which reports guest RAM as VRAM and is typically
    compute-incomplete or fails at allocation. Planning a fleet onto one costs
    more than planning no GPU at all, since a non-empty device list also turns
    off the shared-RAM budget.

    Only a positive claim counts. VIRTUAL_GPU and CPU are the loader naming what
    the adapter is; OTHER is it declining to, and refusing on a shrug took the
    GPU away from real hardware whose driver simply does not classify itself.
    """
    if device.backend != VULKAN_BACKEND:
        return False
    device_type = _vulkan_device_type(device.name)
    if device_type is None or device_type in USABLE_VULKAN_TYPES:
        return False
    # OTHER is the loader shrugging, not an accusation. The spec's own wording is
    # "does not match any other available types", which a driver reaches for when
    # it cannot classify itself, and some real adapters do. Refusing on it took a
    # working GPU away from a machine the engine had already listed one for.
    # VIRTUAL_GPU and CPU are positive claims and keep their veto.
    return device_type is not VkDeviceType.OTHER


def _is_unified(backend: str, name: str) -> bool:
    """Whether the device *backend* printed as *name* shares its memory with the host.

    Metal is unified by construction on Apple Silicon: the figure it reports is
    ``recommendedMaxWorkingSetSize``, a slice of system RAM rather than a
    separate pool. For Vulkan the loader knows the device type, so the type is
    asked for rather than guessed; a size heuristic cannot work here, since a
    24 GB discrete card in a 32 GB host and an Apple GPU reporting two thirds of
    RAM are indistinguishable by proportion.

    CUDA, ROCm and SYCL print no type at all, and an AMD APU or a Jetson looks
    exactly like a discrete card there while reporting system RAM as its memory.
    Those fall back to a question about the machine rather than the device: a
    host whose Vulkan loader sees adapters but no discrete one has no discrete
    GPU for another backend to be enumerating.
    """
    if backend in METAL_BACKENDS:
        return True
    if backend == OPENVINO_BACKEND:
        return is_integrated(name)
    if backend == VULKAN_BACKEND:
        return _vulkan_device_type(name) is VkDeviceType.INTEGRATED_GPU
    from lilbee.providers.fleet.gpu_select import host_has_no_discrete_gpu

    return host_has_no_discrete_gpu()


def _select_backend(devices: list[FleetDevice]) -> list[FleetDevice]:
    """Keep one GPU backend's devices: highest rank, then most memory.

    Returns a single backend so pinning is unambiguous: ``visible_env`` keys off
    one backend, and mixing index spaces is the very hazard this module avoids.

    CUDA, ROCm, HIP and Metal all rank alike, and a build that loads several
    backends (``ggml_backend_load_all`` does) makes the tie real. Breaking it on
    the backend's name meant a host with a 4090 beside an RX 6600 planned onto
    the AMD card because "ROCm" sorts after "CUDA", and the NVIDIA card idled
    with nothing said. Total memory decides instead; the name is only the last
    resort that keeps the choice deterministic.
    """
    ranked = [
        d
        for d in devices
        if d.backend in _BACKEND_RANK
        and not _is_software_renderer(d)
        and not _is_unusable_vulkan(d)
    ]
    if not ranked:
        return []
    by_backend: dict[str, list[FleetDevice]] = {}
    for device in ranked:
        by_backend.setdefault(device.backend, []).append(device)
    backend, chosen = max(by_backend.items(), key=_backend_preference)
    for other, group in by_backend.items():
        if other != backend:
            log.info(
                "Engine reports %d %s device(s) beside %d %s device(s); planning onto %s, "
                "which has more memory. Backends cannot be mixed: their device indexes "
                "name different cards.",
                len(group),
                other,
                len(chosen),
                backend,
                backend,
            )
    return chosen


def _backend_preference(item: tuple[str, list[FleetDevice]]) -> tuple[int, int, int, str]:
    """Sort key for choosing one backend's devices: rank, dedicated bytes, size.

    Dedicated bytes come before raw size because the discrete backends all tie at
    the same rank, and a shared-heap carveout reports a total that is host RAM
    the host budget already counts. Left on raw size, an APU advertising a large
    carveout beat a discrete card, which was then discarded and left idle while
    the plan double-promised memory it did not have.
    """
    backend, group = item
    dedicated = sum(d.total_bytes for d in group if not d.unified)
    return _BACKEND_RANK[backend], dedicated, sum(d.total_bytes for d in group), backend


def _pin_source(parent_value: str) -> str:
    """The text that names the ``gpu_devices`` setting when it supplied *parent_value*."""
    from lilbee.core.config import active_config

    if parent_value == active_config().gpu_devices:
        return " or the gpu_devices setting"
    return ""


def _compose_visible(indices: list[int], var: str, parent_value: str | None) -> str:
    """Visible-devices value naming the same physical devices the probe saw.

    When the parent env already restricts the var, the probe's indices are
    relative to that comma-separated list (integer or UUID entries), so each
    index maps through it; the child's value then names the same physical
    devices instead of being re-interpreted as absolute.
    """
    if parent_value is None:
        return ",".join(str(i) for i in indices)
    entries = [entry.strip() for entry in parent_value.split(",") if entry.strip()]
    out: list[str] = []
    for i in indices:
        if i >= len(entries):
            # The probe enumerates devices under the parent restriction, so every
            # index must map into it. An out-of-range index is an invariant
            # violation; emitting a bare ``str(i)`` would pin an absolute integer
            # into a possibly UUID-namespaced list, silently selecting the wrong
            # GPU. Fail loudly instead.
            message = (
                f"Card index {i} is outside {var}={parent_value!r}. "
                f"Edit {var}{_pin_source(parent_value)} so that it lists that card."
            )
            raise ProviderError(message, kind=ProviderErrorKind.SERVER, public_message=message)
        out.append(entries[i])
    return ",".join(out)


def visible_nvidia_cards() -> list[FleetDevice]:
    """The NVIDIA cards a child would see, in CUDA numbering; starts a cached nvidia-smi child.

    The list is empty when the cards do not read or the mask names one card twice, which
    NVIDIA documents no rule for.
    """
    # circular: nvidia -> devices via MIB
    from lilbee.providers.fleet.gpu_backends.nvidia import cards as read_cards

    return _visible_devices(read_cards())


def _visible_devices(cards: Sequence[NvidiaCard]) -> list[FleetDevice]:
    """The devices a child would see of *cards*, under the CUDA mask when one is set."""
    from lilbee.providers.fleet.gpu_env import CUDA_VISIBLE_VAR, cuda_visible_cards, gpu_environ

    if gpu_environ().get(CUDA_VISIBLE_VAR) is None:
        return [
            FleetDevice(
                "CUDA", c.index, c.name, c.total_bytes, c.free_bytes, uuid=c.uuid, pci=c.pci
            )
            for c in cards
        ]
    # Under a mask the child's index is the card's place in the mask list.
    return [
        FleetDevice(
            "CUDA",
            place,
            card.name,
            card.total_bytes,
            card.free_bytes,
            uuid=card.uuid,
            pci=card.pci,
        )
        for place, card in enumerate(cuda_visible_cards(cards))
    ]


def cuda_addresses() -> dict[int, PciAddress]:
    """The bus address of each CUDA card a child sees, by the index the child numbers it with.

    A card that does not read is left out alone, so its neighbours keep their addresses. The
    card query runs again only when the addresses in the shared stats probe or the mask
    change, so a stats tick starts one nvidia-smi child and not two.
    """
    # circular: nvidia -> devices via MIB
    from lilbee.providers.fleet.gpu_backends.nvidia import (
        address_map,
        readable_cards,
        samples_by_address,
    )
    from lilbee.providers.fleet.gpu_env import CUDA_VISIBLE_VAR, gpu_environ

    key = (frozenset(samples_by_address()), gpu_environ().get(CUDA_VISIBLE_VAR))
    return address_map.get(
        key,
        lambda: {
            card.index: card.pci
            for card in _visible_devices(readable_cards())
            if card.pci is not None
        },
    )


def vulkan_addresses() -> dict[str, PciAddress]:
    """The bus address of each Vulkan adapter the loader names once, by its name."""
    from lilbee.providers.fleet.gpu_select import vulkan_addresses_by_name

    return vulkan_addresses_by_name()


def amd_addresses(devices: Sequence[FleetDevice]) -> dict[int, PciAddress]:
    """The bus address of each AMD device of the engine listing, by the engine's device index."""
    from lilbee.providers.fleet.gpu_backends.amd import cards, match_cards

    return {i: c.sample.pci for i, c in match_cards(devices, cards()).items() if c.sample.pci}


def attach_pci(devices: Sequence[FleetDevice]) -> list[FleetDevice]:
    """*devices* with the bus address filled in wherever a reader printed one for the card.

    The one producer of ``FleetDevice.pci`` for engine listings. A CUDA device takes the
    address of the nvidia-smi card at its place in the visible list, the list
    ``visible_nvidia_cards`` builds with the mask applied. A Vulkan device takes the address
    of the loader adapter that has its name, and no address when two adapters share the name
    or the loader prints none. An AMD device takes the address of the card the vendor tool
    lists under its name. Other backends are not changed.
    """
    by_index = cuda_addresses() if any(d.backend == "CUDA" for d in devices) else {}
    by_name = vulkan_addresses() if any(d.backend == VULKAN_BACKEND for d in devices) else {}
    amd = [d for d in devices if d.backend in AMD_BACKENDS]
    by_card = amd_addresses(amd) if amd else {}
    attached: list[FleetDevice] = []
    for d in devices:
        if d.backend == "CUDA":
            d = replace(d, pci=by_index.get(d.index))
        elif d.backend == VULKAN_BACKEND:
            d = replace(d, pci=by_name.get(d.name))
        elif d.backend in AMD_BACKENDS:
            d = replace(d, pci=by_card.get(d.index))
        attached.append(d)
    return attached


def visible_env(devices: tuple[FleetDevice, ...]) -> dict[str, str]:
    """Env that pins a child to *devices* via the right var for their backend.

    Indices are the backend-native ones from ``probe_devices``, composed through
    any parent visible-devices restriction so the child names the same physical
    devices the probe enumerated; no cross-API index translation occurs.
    """
    if not devices:
        return {}
    from lilbee.providers.fleet.gpu_env import CUDA_VISIBLE_VAR, gpu_environ

    env = gpu_environ()
    backend = devices[0].backend
    indices = [d.index for d in devices]
    if backend == "CUDA":
        return {
            CUDA_VISIBLE_VAR: _compose_visible(
                indices, CUDA_VISIBLE_VAR, env.get(CUDA_VISIBLE_VAR)
            ),
            _CUDA_ORDER_VAR: _bus_order(env),
        }
    if backend in AMD_BACKENDS:
        return _amd_visible_env(indices, env)
    if backend == VULKAN_BACKEND:
        # Deliberately not GGML_VK_VISIBLE_DEVICES. That variable indexes the raw
        # loader enumeration, while these indices come from the engine's own
        # filtered list, so the two disagree wherever ggml drops or merges a
        # device -- two ICDs for one card being the clear case. Setting it also
        # disables ggml's type filter, support check and dedup. Vulkan is pinned
        # with --device instead, in the same space the names were parsed from.
        return {}
    if backend == "SYCL":
        # Deliberately no ONEAPI_DEVICE_SELECTOR. It is a selector grammar over a
        # backend runtime, not the index space --list-devices numbers, so a
        # composed level_zero ordinal can name a different physical card than the
        # one the probe enumerated. SYCL pins by --device instead, in the space
        # the indices were read from. An inherited parent selector still applies:
        # the engine enumerated behind it, so its names are already relative to it.
        return {}
    return {}


def amd_visible_var(env: Mapping[str, str]) -> str:
    """The one AMD visibility var in *env* an index list may be written to.

    ``ROCR_VISIBLE_DEVICES`` and ``HIP_VISIBLE_DEVICES`` are applied sequentially:
    ROCr filters first, then HIP re-indexes within the survivors. Writing the same
    indices to both double-filters and selects the wrong cards, or none at all.

    So exactly one is ever written: whichever the environment already restricts,
    in the runtime's precedence (HIP, then ROCr), or HIP when
    nothing restricts. An empty value means "no devices" rather than "this is the
    variable in use", so it does not claim precedence. Every caller writing an AMD
    pin asks here; two callers each picking their own would put the pair back.
    """
    from lilbee.providers.fleet.gpu_env import (
        HIP_VISIBLE_VAR,
        ROCR_VISIBLE_VAR,
    )

    for name in (HIP_VISIBLE_VAR, ROCR_VISIBLE_VAR):
        if env.get(name, "").strip():
            return name
    return HIP_VISIBLE_VAR


def _amd_visible_env(indices: list[int], env: Mapping[str, str]) -> dict[str, str]:
    """Pin an AMD ROCm/HIP child to the probe's *indices* with one visibility var.

    The probe enumerated a single index space already filtered by whichever var
    the parent set, so the chosen var is composed against that parent value and
    the other is left inherited untouched. The child inherits the parent env, so
    an unset override keeps any inherited sibling var in force.
    """
    var = amd_visible_var(env)
    return {var: _compose_visible(indices, var, env.get(var))}
