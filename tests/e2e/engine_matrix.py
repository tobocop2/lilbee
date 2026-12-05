"""The engine matrix of the end-to-end gate, generated from the engine and coverage sources."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

SEATS = ("chat", "embed", "rerank", "vision")
FLEET_SEATS = ("chat", "embed", "rerank")
"""The roles of a query: a fleet row names an engine for each; vision is run by its own cell."""
BASELINE_ENGINE = "llama.cpp"


class HostKind(StrEnum):
    """A class of machine that runs scenarios."""

    LINUX_NVIDIA = "linux-nvidia"
    LINUX_NVIDIA_X2 = "linux-nvidia-x2"
    LINUX_CPU = "linux-cpu"
    LINUX_INTEL = "linux-intel"
    WINDOWS_NVIDIA = "windows-nvidia"
    MACOS_M3 = "macos-m3"


@dataclass(frozen=True)
class HostSpec:
    """Where a host kind runs and which coverage devices it owns."""

    os: str
    arch: str
    devices: frozenset[str]
    machine: str
    single_cells: bool = True
    """False for a host kind that runs only the mixed-fleet rows of its devices."""
    cuda_classes: frozenset[str] = frozenset()
    """The compute classes of the card of the host kind; empty means every class.

    A host kind with classes runs only the CUDA rows that name one of them.
    """


HOSTS: Mapping[HostKind, HostSpec] = {
    HostKind.LINUX_NVIDIA: HostSpec(
        "linux", "x86_64", frozenset({"cuda"}), "rented NVIDIA GPU host"
    ),
    HostKind.LINUX_NVIDIA_X2: HostSpec(
        "linux", "x86_64", frozenset({"cuda"}), "rented two-GPU host", single_cells=False
    ),
    HostKind.LINUX_CPU: HostSpec("linux", "x86_64", frozenset({"cpu"}), "rented CPU-only host"),
    HostKind.LINUX_INTEL: HostSpec(
        "linux",
        "x86_64",
        frozenset({"vulkan", "intel-igpu", "cuda"}),
        "the owner's ThinkPad",
        cuda_classes=frozenset({"sm75"}),
    ),
    HostKind.WINDOWS_NVIDIA: HostSpec(
        "windows", "x86_64", frozenset({"cuda", "cpu"}), "rented Windows GCP host"
    ),
    HostKind.MACOS_M3: HostSpec("macos", "arm64", frozenset({"metal"}), "the owner's M3 (ssh m3)"),
}

_EXCLUDED = "excluded"
_RANK = {"excluded": 0, "deferred": 1, "recorded": 2, "compared": 3}
_CLASS = re.compile(r" \(sm\d+\)$")
_CELL_CLASS = re.compile(r"-(sm\d+)$")


@dataclass(frozen=True)
class Cell:
    """One engine on one device of one host kind, serving one role."""

    host: HostKind
    engine: str
    device: str
    device_label: str
    role: str
    status: str

    @property
    def id(self) -> str:
        return f"{self.host.value}:{self.engine}:{self.device}:{self.role}"


@dataclass(frozen=True)
class MixedRow:
    """A fleet of at least two engines on one device of one host kind."""

    host: HostKind
    device: str
    seats: tuple[tuple[str, str], ...]
    """The engine of each seat, in ``FLEET_SEATS`` order."""

    @property
    def id(self) -> str:
        return f"{self.host.value}:mixed:{self.device}:" + "+".join(
            f"{seat}={engine}" for seat, engine in self.seats
        )


def _row_host(row: Mapping[str, Any], host: HostKind) -> bool:
    spec = HOSTS[host]
    card = _CELL_CLASS.search(row["cell"])
    wrong_card = (
        row["device"] == "cuda"
        and bool(spec.cuda_classes)
        and (card is None or card.group(1) not in spec.cuda_classes)
    )
    return (
        row["status"] != _EXCLUDED
        and row["cell"].startswith(f"{spec.os}-{spec.arch}-")
        and row["device"] in spec.devices
        and not wrong_card
    )


def engine_devices(
    coverage: Iterable[Mapping[str, Any]], host: HostKind
) -> dict[tuple[str, str], tuple[str, str]]:
    """The ``(engine, device)`` of *host* with its device label and best status.

    Build variants of one device, such as the CUDA compute classes of one engine, are one entry.
    The label drops the compute class, and the status is the best of the variants: which variant
    the host runs depends on its card.
    """
    found: dict[tuple[str, str], tuple[str, str]] = {}
    for row in coverage:
        if not _row_host(row, host):
            continue
        key = (row["engine"], row["device"])
        label = _CLASS.sub("", row["device_label"])
        status = row["status"]
        if key in found and _RANK[found[key][1]] >= _RANK[status]:
            continue
        found[key] = (label, status)
    return found


def build_cells(
    coverage: Iterable[Mapping[str, Any]], served: Mapping[str, frozenset[str]]
) -> tuple[Cell, ...]:
    """Every single-engine cell. An engine with no adapter in *served* has no cell."""
    rows = tuple(coverage)
    cells = [
        Cell(host, engine, device, label, role, status)
        for host, spec in HOSTS.items()
        if spec.single_cells
        for (engine, device), (label, status) in engine_devices(rows, host).items()
        if engine in served
        for role in SEATS
        if role in served[engine]
    ]
    return tuple(sorted(cells, key=lambda c: c.id))


def _fill(
    device_engines: list[str], served: Mapping[str, frozenset[str]], seat: str, engine: str
) -> tuple[tuple[str, str], ...] | None:
    """The seats of a fleet with *engine* in *seat*; the others take the first other engine."""
    seats = [(seat, engine)]
    for other in FLEET_SEATS:
        if other == seat:
            continue
        others = [e for e in device_engines if e != engine and other in served[e]]
        pick = BASELINE_ENGINE if BASELINE_ENGINE in others else next(iter(others), None)
        if pick is None and other in served[engine]:
            pick = engine
        if pick is not None:
            seats.append((other, pick))
    if len({e for _, e in seats}) < 2:
        return None
    return tuple(sorted(seats, key=lambda s: FLEET_SEATS.index(s[0])))


def build_mixed(
    coverage: Iterable[Mapping[str, Any]], served: Mapping[str, frozenset[str]]
) -> tuple[MixedRow, ...]:
    """The mixed-fleet rows: each engine in each role it serves, beside another engine."""
    rows = tuple(coverage)
    out: dict[str, MixedRow] = {}
    for host in HOSTS:
        pairs = engine_devices(rows, host)
        for device in sorted({d for _, d in pairs}):
            engines = [e for e in served if (e, device) in pairs]
            for seat in FLEET_SEATS:
                for engine in engines:
                    if seat not in served[engine]:
                        continue
                    seats = _fill(engines, served, seat, engine)
                    if seats is not None:
                        row = MixedRow(host, device, seats)
                        out[row.id] = row
    return tuple(out[key] for key in sorted(out))
