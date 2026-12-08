"""The engine matrix of the end-to-end gate, generated from the engine and coverage sources."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from lilbee.catalog.types import ModelFormat
from lilbee.providers.fleet.engines import proof
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.engines.openvino import OPENVINO, Presence
from lilbee.providers.roles import RoleTarget
from tests.conformance.record_hw import _MODELS

SEATS = ("chat", "embed", "rerank", "vision")
FLEET_SEATS = ("chat", "embed", "rerank")
"""The roles of a query: a fleet row names an engine for each; vision is run by its own cell."""
BASELINE_ENGINE = "llama.cpp"
MLX_RECORD = Path(__file__).parents[1] / "conformance" / "fixtures" / "engines" / "mlx-metal.json"
SCENARIOS = Path(__file__).parent / "scenarios" / "engine_matrix.toml"
SERVED = {str(name): frozenset(r.value for r in a.served_roles) for name, a in ADAPTERS.items()}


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
    intel: bool = False
    """Whether the host kind has Intel graphics; the OpenVINO rule decides its OpenVINO rows."""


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
        intel=True,
    ),
    HostKind.WINDOWS_NVIDIA: HostSpec(
        "windows", "x86_64", frozenset({"cuda", "cpu"}), "rented Windows GCP host"
    ),
    HostKind.MACOS_M3: HostSpec("macos", "arm64", frozenset({"metal"}), "the owner's M3 (ssh m3)"),
}

UNRUN: Mapping[tuple[str, str], str] = {}
"""Each ``(engine, device)`` row of the coverage table that no scenario runs, with the reason.

A row of a host kind is a cell or a row of this table. ``test_engine_matrix_coverage.py`` fails on
any other row.
"""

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


def host_rows(coverage: Iterable[Mapping[str, Any]], host: HostKind) -> list[Mapping[str, Any]]:
    """The coverage rows that the host kind could run, before the ``UNRUN`` table applies."""
    return [row for row in coverage if _row_host(row, host)]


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
        and _offered(row, spec)
    )


_OPENVINO_ROW_TARGET = {
    "cpu": RoleTarget.CPU,
    "intel-igpu": RoleTarget.GPU,
    "intel-arc": RoleTarget.GPU,
    "npu": RoleTarget.NPU,
}


def _offered(row: Mapping[str, Any], spec: HostSpec) -> bool:
    """False for an OpenVINO row whose device the adapter's rule does not offer on the host kind."""
    if row["engine"] != EngineName.OPENVINO.value:
        return True
    graphics = Presence.PRESENT if spec.intel else Presence.ABSENT
    offered = OPENVINO.offered_targets(graphics, Presence.ABSENT)
    return _OPENVINO_ROW_TARGET[row["device"]] in offered


def engine_devices(
    coverage: Iterable[Mapping[str, Any]], host: HostKind
) -> dict[tuple[str, str], tuple[str, str]]:
    """The ``(engine, device)`` of *host* with its device label and best status.

    Build variants of one device, such as the CUDA compute classes of one engine, are one entry.
    The label drops the compute class, and the status is the best of the variants: which variant
    the host runs depends on its card.
    """
    found: dict[tuple[str, str], tuple[str, str]] = {}
    for row in host_rows(coverage, host):
        key = (row["engine"], row["device"])
        if key in UNRUN:
            continue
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


def small_model(engine: str, role: str) -> str | None:
    """The repo of the small model of a cell.

    mlx runs the models of its hardware record. An engine with no table of its own that loads
    GGUF files uses the table of llama.cpp.
    """
    name = EngineName(engine)
    if name is EngineName.MLX:
        recorded: dict[str, str] = json.loads(MLX_RECORD.read_text(encoding="utf-8"))["models"]
        return recorded.get(role)
    gguf_only = set(ADAPTERS[name].formats) == {"gguf"}
    own = _MODELS.get(name, _MODELS[EngineName.LLAMA] if gguf_only else {})
    return next((m.repo for r, m in own.items() if r.value == role), None)


def small_model_format(engine: str, repo: str) -> ModelFormat | None:
    """The format of the weights of `repo` in the table of `engine`, or None if it is not there."""
    for model in _MODELS.get(EngineName(engine), {}).values():
        if model.repo == repo:
            safetensors = model.file.endswith(".safetensors")
            return ModelFormat.SAFETENSORS if safetensors else ModelFormat.GGUF
    return None


ModelSource = Callable[[str, str], str | None]
Scenario = dict[str, Any]


def _scenario(
    sid: str,
    host: HostKind,
    device: str,
    engines: Mapping[str, str],
    labels: Mapping[str, str],
    model_of: ModelSource,
) -> Scenario:
    models = {role: model_of(engine, role) for role, engine in engines.items()}
    missing = sorted(role for role, model in models.items() if model is None)
    if missing:
        raise ValueError(f"{sid}: no small model for {missing}")
    panel = [
        {"role": role, "engine": engine, "device": labels[engine]}
        for role, engine in engines.items()
    ]
    return {
        "id": sid,
        "host": host.value,
        "device": device,
        "engines": dict(engines),
        "models": models,
        "expect": {"panel": panel},
    }


def cell_scenario(
    cell: Cell,
    coverage: Iterable[Mapping[str, Any]],
    served: Mapping[str, frozenset[str]],
    model_of: ModelSource,
) -> Scenario:
    """The scenario of one cell: its engine in its role, llama.cpp in the other roles."""
    pairs = engine_devices(coverage, cell.host)
    has_baseline = any(engine == BASELINE_ENGINE for engine, _ in pairs)
    baseline_roles = served.get(BASELINE_ENGINE, frozenset())
    engines: dict[str, str] = {}
    for seat in FLEET_SEATS:
        if cell.role == seat:
            engines[seat] = cell.engine
        elif has_baseline and seat in baseline_roles:
            engines[seat] = BASELINE_ENGINE
    if cell.role == "vision":
        engines["vision"] = cell.engine
    labels = {
        engine: (
            pairs[(engine, cell.device)][0]
            if (engine, cell.device) in pairs
            else next(label for (name, _), (label, _) in pairs.items() if name == engine)
        )
        for engine in engines.values()
    }
    return _scenario(cell.id, cell.host, cell.device, engines, labels, model_of)


def mixed_scenario(
    row: MixedRow, coverage: Iterable[Mapping[str, Any]], model_of: ModelSource
) -> Scenario:
    """The scenario of one mixed-fleet row."""
    pairs = engine_devices(coverage, row.host)
    engines = dict(row.seats)
    labels = {engine: pairs[(engine, row.device)][0] for engine in engines.values()}
    return _scenario(row.id, row.host, row.device, engines, labels, model_of)


def build_scenarios(
    coverage: Iterable[Mapping[str, Any]],
    served: Mapping[str, frozenset[str]],
    model_of: ModelSource,
) -> tuple[Scenario, ...]:
    """One scenario for each cell and mixed-fleet row, cells first."""
    rows = tuple(coverage)
    return (
        *(cell_scenario(c, rows, served, model_of) for c in build_cells(rows, served)),
        *(mixed_scenario(m, rows, model_of) for m in build_mixed(rows, served)),
    )


def engines_without_scenarios(
    coverage: Iterable[Mapping[str, Any]], served: Mapping[str, frozenset[str]]
) -> dict[str, str]:
    """Each engine of the coverage table that no scenario runs, with the reason."""
    rows = tuple(coverage)
    used = {c.engine for c in build_cells(rows, served)}
    used |= {engine for m in build_mixed(rows, served) for _, engine in m.seats}
    out: dict[str, str] = {}
    for engine in sorted({r["engine"] for r in rows} - used):
        decisions = sorted({r["owner_decision"] for r in rows if r["engine"] == engine} - {""})
        if engine not in served:
            out[engine] = "no adapter"
        else:
            out[engine] = "; ".join(decisions) or "no host kind owns a device of its rows"
    return out


def _header(unrun: Mapping[str, str]) -> str:
    lines = [
        "# One scenario for each cell and mixed-fleet row of the engine matrix.",
        "# tests/e2e/test_engine_matrix_coverage.py compares each scenario with the output of the",
        "# generator in tests/e2e/engine_matrix.py. `engines` names the engine of each role,",
        "# `models` the small model of each role, and `expect.panel` the engine and device label",
        "# that the fleet panel shows for each role.",
        "# Engines with no scenario, and why:",
        *(f"#   {engine}: {reason}" for engine, reason in unrun.items()),
        "# Rows of the coverage table with no scenario, and why:",
        *(f"#   {engine} on {device}: {reason}" for (engine, device), reason in UNRUN.items()),
        "",
    ]
    return "\n".join(lines)


def _render(scenario: Scenario) -> str:
    panel = ", ".join(
        f'{{ role = "{p["role"]}", engine = "{p["engine"]}", device = "{p["device"]}" }}'
        for p in scenario["expect"]["panel"]
    )
    lines = ["[[scenario]]", f'id = "{scenario["id"]}"']
    lines += [f'host = "{scenario["host"]}"', f'device = "{scenario["device"]}"']
    lines += ["[scenario.engines]"]
    lines += [f'{role} = "{engine}"' for role, engine in scenario["engines"].items()]
    lines += ["[scenario.models]"]
    lines += [f'{role} = "{model}"' for role, model in scenario["models"].items()]
    lines += ["[scenario.expect]", f"panel = [{panel}]", ""]
    return "\n".join(lines)


def render_file() -> str:
    """The text of the scenario file, from the coverage table and the adapters."""
    rows = proof.coverage()
    scenarios = build_scenarios(rows, SERVED, small_model)
    unrun = engines_without_scenarios(rows, SERVED)
    return "\n".join([_header(unrun), *(_render(s) for s in scenarios)])


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(render_file(), encoding="utf-8")
