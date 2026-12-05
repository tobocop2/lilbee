"""Compares the surface inventory with the scenarios and waivers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from tests.e2e.inventory import Kind
from tests.e2e.scenarios import Scenario, Waiver


def coverage_problems(
    surfaces: Mapping[Kind, frozenset[str]],
    scenarios: Iterable[Scenario],
    waivers: Iterable[Waiver],
) -> list[str]:
    """One line for each way the scenarios and waivers fail to account for the surfaces."""
    problems: list[str] = []
    every = set().union(*surfaces.values()) if surfaces else set()
    covered: set[str] = set()
    for scenario in scenarios:
        covered |= scenario.covers
        problems += [
            f"scenario {scenario.id} covers {name}, which is no surface"
            for name in sorted(scenario.covers - every)
        ]
    waiver_list = list(waivers)
    for kind in Kind:
        if not surfaces.get(kind):
            problems.append(f"the census found no {kind.value} surface")
    for waiver in waiver_list:
        matched = {s for s in every if waiver.matches(s)}
        if not matched:
            problems.append(f"waiver {waiver.surface} matches no surface")
        elif matched <= covered:
            problems.append(f"waiver {waiver.surface} is not needed: every match has a scenario")
    waived = {s for s in every if any(w.matches(s) for w in waiver_list)}
    problems += [
        f"{surface} has no scenario and no waiver" for surface in sorted(every - covered - waived)
    ]
    return problems
