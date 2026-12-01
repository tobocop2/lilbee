"""What the OS says each process holds on a GPU, read per PCI address.

This is a measured value. The planner charge stays an estimate in its own field. A reading
that the tool prints as N/A, a tool that is missing or exits non-zero, and a pid the tool does
not list all give no value: a row is dropped, never read as zero.

Two readers: ``held_memory`` parses nvidia-smi, ``fdinfo_held_memory`` reads the DRM fdinfo
files of the processes (AMD, Intel).
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from lilbee.providers.fleet.devices import MIB
from lilbee.providers.fleet.gpu_backends.base import run_tool
from lilbee.providers.fleet.gpu_backends.fdinfo import _PROC, ClientKey, client_key, fdinfo_texts

log = logging.getLogger(__name__)

_TOOL = "nvidia-smi"
# The call always passes nounits, so a row with a units suffix (482 MiB) is dropped, not scaled.
_ARGS = (
    "--query-compute-apps=pid,gpu_bus_id,used_memory",
    "--format=csv,noheader,nounits",
)
_TIMEOUT_S = 5.0
_FIELDS = 3
# ASCII only: str.isdigit() accepts a superscript digit that int() then rejects.
_DIGITS = re.compile(r"[0-9]+")
# nvidia-smi prints an eight-digit domain (00000000:03:00.0); the kernel prints four digits.
_BUS_ID = re.compile(r"([0-9a-f]+):([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])", re.IGNORECASE)

# A memory line of a DRM fdinfo file. "memory" is the old name of "resident" and only amdgpu
# prints it. A device-local region counts: vram (amdgpu), vram0 and vram1 (xe), local0 and
# stolen-local0 (i915). The bare stolen region of xe is carved from VRAM on a discrete card and
# is host memory on an iGPU, so it counts only beside another device region of the same client.
# A host region (system, gtt, cpu) does not count. A region with any other name does not count
# either, and the reader logs its name.
_REGION_KEY = re.compile(r"drm-(resident|memory)-([a-z][a-z0-9-]*)")
_DEVICE_REGION = re.compile(r"(?:stolen-)?(?:vram|local)[0-9]*")
_HOST_REGION = re.compile(r"(?:stolen-)?system[0-9]*|gtt|cpu")
_STOLEN = "stolen"
# A size is a bare number of bytes, or a number with a unit.
_AMOUNT = re.compile(r"([0-9]+)(?: ?(KiB|MiB|GiB))?")
_UNIT_BYTES = {None: 1, "KiB": 1024, "MiB": MIB, "GiB": 1024 * MIB}


class MemorySource(StrEnum):
    """The tool a reading came from; the text of a surface shows it beside the figure."""

    NVIDIA_SMI = "nvidia-smi"
    DRM_FDINFO = "drm-fdinfo"


@dataclass(frozen=True)
class HeldMemory:
    """Bytes held on each card by a set of processes, keyed by lowercase PCI address."""

    bytes_by_pci: dict[str, int]
    source: MemorySource


def parse_compute_apps(text: str) -> dict[int, dict[str, int]]:
    """Bytes per pid per PCI address from ``--query-compute-apps`` CSV (MiB, no units).

    A row that does not parse, or whose memory prints N/A or Not Supported, is dropped.
    Rows of one pid on one card add up.
    """
    apps: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != _FIELDS:
            continue
        pid, bus, used = parts
        address = _pci_address(bus)
        if not _DIGITS.fullmatch(pid) or address is None or not _DIGITS.fullmatch(used):
            continue
        apps[int(pid)][address] += int(used) * MIB
    return {pid: dict(cards) for pid, cards in apps.items()}


def probe_compute_apps() -> str | None:
    """The tool's rows, or ``None`` when it cannot start, times out or exits non-zero."""
    out, code = run_tool(_TOOL, _ARGS, _TIMEOUT_S)
    return out if code == 0 else None


def held_memory(pids: Iterable[int], smi_output: str | None) -> HeldMemory | None:
    """The sum over *pids* of what each holds per card, or ``None`` when no pid has a reading.

    *smi_output* is the text of ``probe_compute_apps``; ``None`` means the tool gave nothing.
    """
    if smi_output is None:
        return None
    apps = parse_compute_apps(smi_output)
    held: dict[str, int] = defaultdict(int)
    for pid in set(pids):
        for address, used in apps.get(pid, {}).items():
            held[address] += used
    return HeldMemory(dict(held), MemorySource.NVIDIA_SMI) if held else None


def fdinfo_held_memory(pids: Iterable[int], proc: Path = _PROC) -> HeldMemory | None:
    """The sum over *pids* of the device memory their DRM clients hold, or ``None``.

    Each client counts once, however many descriptors or processes name it. A client with no
    device-local region (an iGPU shows only ``system``), no readable size or no ``drm-pdev`` gives
    nothing, and so does a process whose fdinfo cannot be read. No client at all is ``None``.
    """
    seen: set[ClientKey] = set()
    held: dict[str, int] = defaultdict(int)
    for pid in pids:
        for fd, text in fdinfo_texts(proc / str(pid)):
            key = client_key(text, str(pid), fd)
            address = None if key.pdev is None else _pci_address(key.pdev)
            used = _device_bytes(text)
            if address is None or used is None or key in seen:
                continue
            seen.add(key)
            held[address] += used
    return HeldMemory(dict(held), MemorySource.DRM_FDINFO) if held else None


def _device_bytes(text: str) -> int | None:
    """Bytes in the device-local regions of one fdinfo text, or ``None`` when it shows none.

    ``drm-resident-<region>`` wins over the old ``drm-memory-<region>`` for the same region.
    A line whose size does not parse is skipped.
    """
    resident: dict[str, int] = {}
    memory: dict[str, int] = {}
    for line in text.splitlines():
        name, _, value = line.partition(":")
        region = _REGION_KEY.fullmatch(name)
        amount = _AMOUNT.fullmatch(value.strip())
        if region is None or amount is None:
            continue
        if region[2] != _STOLEN and not _DEVICE_REGION.fullmatch(region[2]):
            if not _HOST_REGION.fullmatch(region[2]):
                log.debug("Ignored DRM memory region %s of a client", region[2])
            continue
        sizes = resident if region[1] == "resident" else memory
        sizes[region[2]] = int(amount[1]) * _UNIT_BYTES[amount[2]]
    regions = memory | resident
    if regions.keys() == {_STOLEN}:
        return None
    return sum(regions.values()) if regions else None


def _pci_address(bus_id: str) -> str | None:
    """The kernel's form (lowercase, four-digit domain) of an nvidia-smi bus id, or ``None``."""
    match = _BUS_ID.fullmatch(bus_id)
    if match is None:
        return None
    domain, bus, device, function = match.groups()
    return f"{int(domain, 16):04x}:{bus.lower()}:{device.lower()}.{function}"
