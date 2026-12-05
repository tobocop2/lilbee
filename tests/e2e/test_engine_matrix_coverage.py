"""Every supported engine cell has one scenario, and no scenario names an unsupported cell."""

from __future__ import annotations

import tomllib
from collections import Counter
from pathlib import Path

import pytest

from lilbee.providers.fleet.engines import proof
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.engines.mlx import SERVED_FAMILIES
from tests.conformance.record_hw import _MODELS
from tests.e2e.engine_matrix import HOSTS, build_cells, build_mixed

SCENARIOS = Path(__file__).parent / "scenarios" / "engine_matrix.toml"

SERVED = {str(name): frozenset(r.value for r in a.served_roles) for name, a in ADAPTERS.items()}
CELLS = build_cells(proof.coverage(), SERVED)
MIXED = build_mixed(proof.coverage(), SERVED)


def _entries() -> list[dict[str, str]]:
    assert SCENARIOS.is_file(), f"no scenario file at {SCENARIOS}"
    return tomllib.loads(SCENARIOS.read_text(encoding="utf-8"))["scenario"]


def _small_model(engine: str, role: str) -> str | None:
    """The repo of the small model of a cell; an engine with no table of its own that loads
    GGUF files uses the table of llama.cpp. mlx has no chat model in the repository."""
    if engine == "mlx" and role in {r.value for r in SERVED_FAMILIES}:
        return next(ref for r, (_, ref) in SERVED_FAMILIES.items() if r.value == role)
    own = _MODELS.get(engine)
    gguf_only = {str(n): set(a.formats) == {"gguf"} for n, a in ADAPTERS.items()}
    models = own if own is not None else _MODELS["llama.cpp"] if gguf_only[engine] else {}
    return next((m.repo for r, m in models.items() if r.value == role), None)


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
