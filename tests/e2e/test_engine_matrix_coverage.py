"""Every supported engine cell has one scenario, and each scenario equals the generator output."""

from __future__ import annotations

import tomllib
from collections import Counter
from typing import Any

import pytest

from lilbee.providers.fleet.engines import proof
from tests.e2e.engine_matrix import (
    FLEET_SEATS,
    HOSTS,
    SCENARIOS,
    SEATS,
    SERVED,
    UNRUN,
    HostKind,
    build_cells,
    build_mixed,
    build_scenarios,
    engines_without_scenarios,
    host_rows,
    render_file,
    small_model,
)

CELLS = build_cells(proof.coverage(), SERVED)
MIXED = build_mixed(proof.coverage(), SERVED)


def _entries() -> list[dict[str, Any]]:
    assert SCENARIOS.is_file(), f"no scenario file at {SCENARIOS}"
    parsed = tomllib.loads(SCENARIOS.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = parsed["scenario"]
    return entries


def _generated() -> dict[str, dict[str, Any]]:
    return {s["id"]: s for s in build_scenarios(proof.coverage(), SERVED, small_model)}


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


def test_a_host_kind_without_intel_graphics_runs_no_openvino_cell() -> None:
    def hosts_of_openvino() -> set[object]:
        cells = {c.host for c in CELLS if c.engine == "openvino"}
        mixed = {m.host for m in MIXED if "openvino" in {e for _, e in m.seats}}
        return cells | mixed

    assert HostKind.LINUX_INTEL in hosts_of_openvino()
    assert HostKind.LINUX_CPU not in hosts_of_openvino()
    assert hosts_of_openvino() == {kind for kind, spec in HOSTS.items() if spec.intel}


def test_the_matrix_keeps_no_hand_kept_openvino_exception() -> None:
    assert not any(engine == "openvino" for engine, _ in UNRUN)
    cpu_row = {"engine": "openvino", "device": "cpu", "cell": "linux-x86_64-openvino"}
    cpu_row |= {"status": "recorded"}
    assert not [kind for kind in HostKind if cpu_row in host_rows([cpu_row], kind)]
    igpu_row = cpu_row | {"device": "intel-igpu"}
    assert [kind for kind in HostKind if igpu_row in host_rows([igpu_row], kind)] == [
        HostKind.LINUX_INTEL
    ]


def test_every_coverage_row_of_a_host_kind_is_a_cell_or_a_named_unrun_row() -> None:
    """A host kind that runs single cells has one cell for each role of each row it could run."""
    rows = proof.coverage()
    checked = 0
    for host, spec in HOSTS.items():
        if not spec.single_cells:
            continue
        wanted = {
            f"{host.value}:{row['engine']}:{row['device']}:{role}"
            for row in host_rows(rows, host)
            if (row["engine"], row["device"]) not in UNRUN and row["engine"] in SERVED
            for role in SEATS
            if role in SERVED[row["engine"]]
        }
        generated = {c.id for c in CELLS if c.host is host}
        assert wanted, host
        assert wanted - generated == set(), f"{host}: coverage rows with no cell"
        assert generated - wanted == set(), f"{host}: cells with no coverage row"
        checked += 1
    assert checked


def _expected_mixed_seats(host: HostKind) -> set[tuple[str, str, str]]:
    """The (device, seat, engine) of a host kind whose device holds a partner for another seat."""
    on_device: dict[str, set[str]] = {}
    for row in host_rows(proof.coverage(), host):
        if (row["engine"], row["device"]) not in UNRUN and row["engine"] in SERVED:
            on_device.setdefault(row["device"], set()).add(row["engine"])
    fleet = set(FLEET_SEATS)
    wanted: set[tuple[str, str, str]] = set()
    for device, engines in on_device.items():
        for engine in engines:
            for seat in FLEET_SEATS:
                has_partner = any(SERVED[other] & (fleet - {seat}) for other in engines - {engine})
                if seat in SERVED[engine] and has_partner:
                    wanted.add((device, seat, engine))
    return wanted


def _generated_mixed_seats(host: HostKind) -> set[tuple[str, str, str]]:
    return {
        (s["device"], seat, engine)
        for s in _generated().values()
        if s["host"] == host.value and ":mixed:" in s["id"]
        for seat, engine in s["engines"].items()
    }


@pytest.mark.parametrize("host", list(HOSTS), ids=lambda h: h.value)
def test_a_host_kind_runs_each_engine_in_each_seat_beside_another_engine(host: HostKind) -> None:
    wanted = _expected_mixed_seats(host)
    generated = _generated_mixed_seats(host)
    assert wanted - generated == set(), f"{host}: mixed fleets lack these (device, seat, engine)"
    assert generated - wanted == set(), f"{host}: mixed fleets run seats the table does not allow"


def test_the_two_gpu_host_and_the_one_gpu_host_both_have_mixed_seats_to_pin() -> None:
    assert _expected_mixed_seats(HostKind.LINUX_NVIDIA_X2)
    assert _expected_mixed_seats(HostKind.LINUX_NVIDIA)


def test_every_unrun_row_names_a_coverage_row_a_reason_and_no_cell() -> None:
    rows = proof.coverage()
    covered = {(r["engine"], r["device"]) for host in HOSTS for r in host_rows(rows, host)}
    assert set(UNRUN) <= covered
    assert all(reason.strip() for reason in UNRUN.values())
    assert {(c.engine, c.device) for c in CELLS}.isdisjoint(UNRUN)
    assert {(e, m.device) for m in MIXED for _, e in m.seats}.isdisjoint(UNRUN)


def test_an_engine_with_no_adapter_in_a_host_kind_row_is_listed_as_unrun() -> None:
    rows = proof.coverage()
    unserved = {r["engine"] for host in HOSTS for r in host_rows(rows, host)} - set(SERVED)
    assert unserved <= set(engines_without_scenarios(rows, SERVED))


def test_every_cell_and_mixed_row_has_exactly_one_scenario() -> None:
    wanted = {c.id for c in CELLS} | {m.id for m in MIXED}
    counts = Counter(e["id"] for e in _entries())
    assert wanted
    assert {i: counts[i] for i in wanted if counts[i] != 1} == {}


def test_no_scenario_names_an_unsupported_cell() -> None:
    wanted = {c.id for c in CELLS} | {m.id for m in MIXED}
    assert {e["id"] for e in _entries()} - wanted == set()


def test_every_cell_names_a_small_model_to_run() -> None:
    assert {c.id for c in CELLS if small_model(c.engine, c.role) is None} == set()


def test_each_scenario_equals_the_generator_output() -> None:
    generated = _generated()
    entries = _entries()
    assert generated
    assert len(entries) == len(generated)
    drift = {e["id"] for e in entries if e != generated.get(e["id"])}
    assert drift == set()


def test_the_scenario_file_is_the_generator_output_text() -> None:
    assert SCENARIOS.read_text(encoding="utf-8") == render_file()


def test_an_engine_with_no_scenario_is_listed_with_its_reason() -> None:
    unrun = engines_without_scenarios(proof.coverage(), SERVED)
    assert "no NPU hardware" in unrun["lemonade"]
    assert unrun["infinity"] == "no adapter"
    in_scenarios = {engine for e in _entries() for engine in e["engines"].values()}
    assert in_scenarios.isdisjoint(unrun)
