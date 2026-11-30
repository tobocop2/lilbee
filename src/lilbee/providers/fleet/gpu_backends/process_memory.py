"""What the OS says each process holds on a GPU, read per PCI address.

This is a measured value. The planner charge stays an estimate in its own field. A reading
that the tool prints as N/A, a tool that is missing or exits non-zero, and a pid the tool does
not list all give no value: a row is dropped, never read as zero.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from lilbee.providers.fleet.devices import MIB
from lilbee.providers.fleet.gpu_backends.base import run_tool

_TOOL = "nvidia-smi"
# The call always passes nounits, so a row with a units suffix (482 MiB) is dropped, not scaled.
_ARGS = (
    "--query-compute-apps=pid,gpu_bus_id,used_memory",
    "--format=csv,noheader,nounits",
)
_TIMEOUT_S = 5.0
_PROC = Path("/proc")
_FIELDS = 3
# ASCII only: str.isdigit() accepts a superscript digit that int() then rejects.
_DIGITS = re.compile(r"[0-9]+")
# nvidia-smi prints an eight-digit domain (00000000:03:00.0); the kernel prints four digits.
_BUS_ID = re.compile(r"([0-9a-f]+):([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])", re.IGNORECASE)


class MemorySource(StrEnum):
    """The tool a reading came from; the text of a surface shows it beside the figure."""

    NVIDIA_SMI = "nvidia-smi"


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


def held_memory(
    pids: Iterable[int], smi_output: str | None, *, proc: Path = _PROC
) -> HeldMemory | None:
    """The sum over *pids* of what each holds per card, or ``None`` when no pid has a reading.

    *smi_output* is the text of ``probe_compute_apps``; ``None`` means the tool gave nothing.
    *proc* is the folder the per-process files are read from; the NVIDIA reading does not use it.
    """
    if smi_output is None:
        return None
    apps = parse_compute_apps(smi_output)
    held: dict[str, int] = defaultdict(int)
    for pid in set(pids):
        for address, used in apps.get(pid, {}).items():
            held[address] += used
    return HeldMemory(dict(held), MemorySource.NVIDIA_SMI) if held else None


def _pci_address(bus_id: str) -> str | None:
    """The kernel's form (lowercase, four-digit domain) of an nvidia-smi bus id, or ``None``."""
    match = _BUS_ID.fullmatch(bus_id)
    if match is None:
        return None
    domain, bus, device, function = match.groups()
    return f"{int(domain, 16):04x}:{bus.lower()}:{device.lower()}.{function}"
