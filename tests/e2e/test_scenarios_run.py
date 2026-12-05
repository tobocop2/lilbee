"""Runs the scenario files against an installed lilbee; opt in with LILBEE_E2E_INSTALL."""

from __future__ import annotations

import os
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from tests.e2e.cells import HOST_ENV, host_selected
from tests.e2e.driver import Install, StepFailure, run_scenario
from tests.e2e.scenarios import Scenario, load_scenarios

INSTALL_ENV = "LILBEE_E2E_INSTALL"
FROZEN_ENV = "LILBEE_E2E_FROZEN"
SCENARIO_ENV = "LILBEE_E2E_SCENARIO"
OUT_ENV = "LILBEE_E2E_OUT"
SCENARIO_TIMEOUT = 5400
WANTED = os.environ.get(SCENARIO_ENV, "*")
HOST = os.environ.get(HOST_ENV)

pytestmark = pytest.mark.e2e


def _install() -> Install:
    kind = os.environ.get(INSTALL_ENV)
    if kind == "source":
        return Install.source()
    if kind == "frozen":
        return Install.frozen(Path(os.environ[FROZEN_ENV]))
    pytest.skip(f"set {INSTALL_ENV} to source or frozen to run the scenarios")


@pytest.mark.timeout(SCENARIO_TIMEOUT)
@pytest.mark.parametrize(
    "scenario",
    [s for s in load_scenarios() if fnmatchcase(s.id, WANTED) and host_selected(s, HOST)],
    ids=lambda s: s.id,
)
def test_scenario(scenario: Scenario, tmp_path: Path) -> None:
    out = Path(os.environ.get(OUT_ENV, str(tmp_path)))
    try:
        run_scenario(scenario, _install(), out)
    except StepFailure as failure:
        pytest.fail(str(failure), pytrace=False)
