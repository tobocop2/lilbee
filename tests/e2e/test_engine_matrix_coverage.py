"""Every supported engine cell has one scenario, and no scenario names an unsupported cell."""

from __future__ import annotations

import json
import tomllib
from collections import Counter
from pathlib import Path

from lilbee.providers.fleet.engines import proof
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from tests.conformance.record_hw import _MODELS
from tests.e2e.engine_matrix import HOSTS, build_cells, build_mixed

SCENARIOS = Path(__file__).parent / "scenarios" / "engine_matrix.toml"
MLX_RECORD = Path(__file__).parents[1] / "conformance" / "fixtures" / "engines" / "mlx-metal.json"

SERVED = {str(name): frozenset(r.value for r in a.served_roles) for name, a in ADAPTERS.items()}
CELLS = build_cells(proof.coverage(), SERVED)
MIXED = build_mixed(proof.coverage(), SERVED)


def _entries() -> list[dict[str, str]]:
    assert SCENARIOS.is_file(), f"no scenario file at {SCENARIOS}"
    entries: list[dict[str, str]] = tomllib.loads(SCENARIOS.read_text(encoding="utf-8"))["scenario"]
    return entries


def _small_model(engine: str, role: str) -> str | None:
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


def test_the_matrix_is_not_empty_for_any_host_kind() -> None:
    per_host = Counter(c.host for c in CELLS)
    mixed_hosts = {m.host for m in MIXED}
    for host, spec in HOSTS.items():
        assert per_host[host] > 0 or (not spec.single_cells and host in mixed_hosts), host


def test_every_host_kind_with_two_engines_has_a_mixed_row() -> None:
    engines_per_host: dict[object, set[str]] = {}
    for cell in CELLS:
        engines_per_host.setdefault(cell.host, set()).add(cell.engine)
    two = {h for h, engines in engines_per_host.items() if len(engines) >= 2}
    assert two, "no host kind has two engines"
    assert two <= {m.host for m in MIXED}


def test_every_cell_and_mixed_row_has_exactly_one_scenario() -> None:
    wanted = {c.id for c in CELLS} | {m.id for m in MIXED}
    counts = Counter(e["id"] for e in _entries())
    assert wanted
    assert {i: counts[i] for i in wanted if counts[i] != 1} == {}


def test_no_scenario_names_an_unsupported_cell() -> None:
    wanted = {c.id for c in CELLS} | {m.id for m in MIXED}
    assert {e["id"] for e in _entries()} - wanted == set()


def test_every_cell_names_a_small_model_to_run() -> None:
    assert {c.id for c in CELLS if _small_model(c.engine, c.role) is None} == set()
