"""Runs the scenario files against an installed lilbee; opt in with LILBEE_E2E_INSTALL."""

from __future__ import annotations

import os
import shutil
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
from _pytest.mark.structures import ParameterSet

from lilbee.core.system import canonical_models_dir
from tests.conftest import restore_real_home
from tests.e2e.driver import (
    CellSkipped,
    Install,
    StepFailure,
    run_scenario,
    scenario_folder_name,
)
from tests.e2e.hub import RecordedHub
from tests.e2e.scenarios import HubSource, Scenario, ScenarioError, load_scenarios

INSTALL_ENV = "LILBEE_E2E_INSTALL"
FROZEN_ENV = "LILBEE_E2E_FROZEN"
SCENARIO_ENV = "LILBEE_E2E_SCENARIO"
OUT_ENV = "LILBEE_E2E_OUT"
SCENARIO_TIMEOUT = 5400
# Stand-ins for the models a recorded scenario lists as installed: manifests and 4-byte blobs.
MACHINE_MODELS = Path(__file__).parent / "fixtures" / "machine-models"

pytestmark = pytest.mark.e2e


def _selected(scenarios: tuple[Scenario, ...], wanted: str | None) -> list[Scenario]:
    """The scenarios a selection names; a named selection that matches none is an error."""
    selected = [s for s in scenarios if fnmatchcase(s.id, wanted or "*")]
    if wanted and not selected:
        raise ScenarioError(f"{SCENARIO_ENV}={wanted!r} matches no scenario")
    return selected


def uses_recorded_hub(scenario: Scenario) -> bool:
    """True for a scenario whose Hub requests the recorded answers serve."""
    # An engine cell pulls its models, so it takes the real Hub.
    return scenario.recipe is None and scenario.setup.hub is not HubSource.LIVE


def _param(scenario: Scenario) -> ParameterSet:
    """The pytest parameter of a scenario; `-m recorded_hub` selects by what the scenario is."""
    marks = [pytest.mark.recorded_hub] if uses_recorded_hub(scenario) else []
    return pytest.param(scenario, marks=marks, id=scenario.id)


def _install() -> Install:
    kind = os.environ.get(INSTALL_ENV)
    if kind == "source":
        return Install.source()
    if kind == "frozen":
        # Resolved: the driver starts the executable from the data folder.
        return Install.frozen(Path(os.environ[FROZEN_ENV]).resolve())
    pytest.skip(f"set {INSTALL_ENV} to source or frozen to run the scenarios")


def _run(scenario: Scenario, install: Install, out: Path) -> None:
    """Run one scenario, against the recorded Hub unless it needs the real one."""
    if not uses_recorded_hub(scenario):
        run_scenario(scenario, install, out)
        return
    with RecordedHub(scenario.id, out / "hub" / scenario_folder_name(scenario)) as hub:
        try:
            run_scenario(scenario, install, out, process_extra=hub.env)
        except StepFailure as failure:
            hub.check(failure)
            raise
        hub.check()


@pytest.mark.timeout(SCENARIO_TIMEOUT)
@pytest.mark.parametrize(
    "scenario", [_param(s) for s in _selected(load_scenarios(), os.environ.get(SCENARIO_ENV))]
)
def test_scenario(scenario: Scenario, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The suite points HOME at a scratch folder. An engine cell and a live-Hub scenario need the
    # real one, where engines and models are installed once for the machine.
    if uses_recorded_hub(scenario):
        # The installed models are part of what the recordings answer, so no machine gives its own.
        shutil.copytree(MACHINE_MODELS, canonical_models_dir(), dirs_exist_ok=True)
    else:
        restore_real_home(monkeypatch)
    # The suite also sets offline mode for the Hugging Face client; a scenario needs its requests.
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    out = Path(os.environ.get(OUT_ENV, str(tmp_path)))
    try:
        _run(scenario, _install(), out)
    except CellSkipped as skipped:
        pytest.skip(str(skipped))
    except StepFailure as failure:
        pytest.fail(str(failure), pytrace=False)
