"""Runs the scenario files against an installed lilbee; opt in with LILBEE_E2E_INSTALL."""

from __future__ import annotations

import os
import shutil
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
from _pytest.mark.structures import ParameterSet

from lilbee.core.system import canonical_models_dir
from lilbee.providers.fleet.binary import EngineTool, _bundled_tool
from tests.conftest import restore_real_home
from tests.e2e.driver import (
    CellSkipped,
    Install,
    StepFailure,
    Target,
    run_scenario,
    scenario_folder_name,
)
from tests.e2e.hub import RecordedHub
from tests.e2e.hub_store import SCENARIO_ENV
from tests.e2e.scenarios import HubSource, Scenario, ScenarioError, load_scenarios

INSTALL_ENV = "LILBEE_E2E_INSTALL"
FROZEN_ENV = "LILBEE_E2E_FROZEN"
OUT_ENV = "LILBEE_E2E_OUT"
SCENARIO_TIMEOUT = 5400
# Stand-ins for the models a recorded scenario lists as installed: manifests and 4-byte blobs.
MACHINE_MODELS = Path(__file__).parent / "fixtures" / "machine-models"
MACHINE_VARIABLES = frozenset(
    {"HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"}
)
SERVER_ENV = "LILBEE_LLAMA_SERVER_PATH"
# Read at import, because the suite removes the variable before each test.
MACHINE_SERVER = os.environ.get(SERVER_ENV, "")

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


def _points_at_the_machine(name: str) -> bool:
    """True for a variable that gives lilbee the models, caches or settings of this machine."""
    if name.startswith("LILBEE_"):
        return not name.startswith(("LILBEE_E2E_", "LILBEE_SKIP_"))
    return name in MACHINE_VARIABLES


def isolate_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give a recorded scenario the same installed models on every machine.

    Call it under the scratch home of the suite: it writes into that home's models folder.
    """
    for name in [name for name in os.environ if _points_at_the_machine(name)]:
        monkeypatch.delenv(name)
    shutil.copytree(MACHINE_MODELS, canonical_models_dir(), dirs_exist_ok=True)


def _install() -> Install:
    kind = os.environ.get(INSTALL_ENV)
    if kind == "source":
        return Install.source()
    if kind == "frozen":
        # Resolved: the driver starts the executable from the data folder.
        return Install.frozen(Path(os.environ[FROZEN_ENV]).resolve())
    if kind:
        pytest.fail(f"{INSTALL_ENV} is {kind!r}; set it to source or frozen", pytrace=False)
    pytest.skip(f"set {INSTALL_ENV} to source or frozen to run the scenarios")


def _engine_env(scenario: Scenario, install: Install) -> dict[str, str]:
    """The machine's llama-server, for a source install whose scenario needs a load check."""
    if not (MACHINE_SERVER and scenario.setup.broken_model and install.target is Target.SOURCE):
        return {}
    return {SERVER_ENV: MACHINE_SERVER}


def _require_engine(scenario: Scenario, install: Install) -> None:
    """Fail a load-check scenario of a source install that has no llama-server to run."""
    if not scenario.setup.broken_model or install.target is not Target.SOURCE:
        return
    server = Path(MACHINE_SERVER) if MACHINE_SERVER else _bundled_tool(EngineTool.LLAMA_SERVER)
    if server is None or not server.is_file():
        pytest.fail(
            f"{scenario.id} needs an engine for its load check: set {SERVER_ENV} to a "
            "llama-server file, or install the engine wheel",
            pytrace=False,
        )


def _run(scenario: Scenario, install: Install, out: Path) -> None:
    """Run one scenario, against the recorded Hub unless it needs the real one."""
    if not uses_recorded_hub(scenario):
        run_scenario(scenario, install, out)
        return
    _require_engine(scenario, install)
    work = out / "hub" / scenario_folder_name(scenario)
    with RecordedHub(scenario.id, work, broken_model=scenario.setup.broken_model) as hub:
        try:
            extra = {**hub.env, **_engine_env(scenario, install)}
            run_scenario(scenario, install, out, process_extra=extra)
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
        isolate_machine(monkeypatch)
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
