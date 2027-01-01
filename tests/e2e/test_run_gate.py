"""A scenario run that must test something is red when it tests nothing."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.e2e.conftest import NO_PASS_MESSAGE, REQUIRE_PASS_ENV
from tests.e2e.hub_store import SCENARIO_ENV

REPO_ROOT = Path(__file__).parents[2]
INSTALL_ENV = "LILBEE_E2E_INSTALL"
DURATIONS = "tests/e2e/recorded_durations.json"


def _scenario_pytest(tmp_path: Path) -> list[str]:
    """The command of an inner pytest over the scenario file."""
    argv = [sys.executable, "-m", "pytest", "tests/e2e/test_scenarios_run.py", "-n", "0"]
    argv += ["--no-cov", "-p", "no:randomly", "-p", "no:cacheprovider"]
    # Without its own folder the child makes its run cache in the shared temp root.
    return [*argv, f"--basetemp={tmp_path / 'basetemp'}"]


def _run_one_scenario(tmp_path: Path, **variables: str) -> subprocess.CompletedProcess[str]:
    """Run the scenario file in its own pytest, narrowed to one scenario."""
    env = {k: v for k, v in os.environ.items() if k not in (INSTALL_ENV, REQUIRE_PASS_ENV)}
    env.update(variables)
    env[SCENARIO_ENV] = "cli-options:validation"
    argv = [*_scenario_pytest(tmp_path), "-rs"]
    return subprocess.run(
        argv, cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", check=False
    )


def _recorded_scenarios(tmp_path: Path, *arguments: str) -> list[str]:
    """The recorded scenarios that a run of the scenario file with the arguments collects."""
    env = {k: v for k, v in os.environ.items() if k != SCENARIO_ENV}
    argv = [*_scenario_pytest(tmp_path), "-m", "recorded_hub", "--collect-only", "-q", *arguments]
    result = subprocess.run(
        argv, cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", check=True
    )
    return [line for line in result.stdout.splitlines() if "::test_scenario[" in line]


def test_the_parts_of_the_recorded_run_hold_each_scenario_once_and_take_equal_time(
    tmp_path: Path,
) -> None:
    seconds: dict[str, float] = json.loads((REPO_ROOT / DURATIONS).read_text(encoding="utf-8"))
    split = ["--splits=2", "--splitting-algorithm=least_duration"]
    split.append(f"--durations-path={DURATIONS}")
    parts = [_recorded_scenarios(tmp_path, *split, f"--group={part}") for part in (1, 2)]
    whole = _recorded_scenarios(tmp_path)
    assert whole
    assert sorted(name for part in parts for name in part) == sorted(whole)
    assert sorted(seconds) == sorted(whole), f"measure {DURATIONS} again, as the Makefile says"
    short, long = sorted(sum(seconds[name] for name in part) for part in parts)
    assert long <= 1.1 * short


@pytest.mark.parametrize(
    "variables,code,text",
    [
        pytest.param({}, 0, "1 skipped", id="not-asked-to-run"),
        pytest.param({REQUIRE_PASS_ENV: "1"}, 1, NO_PASS_MESSAGE, id="gate-with-skips-only"),
        pytest.param({INSTALL_ENV: "sorce"}, 1, "is 'sorce'", id="unknown-install-kind"),
    ],
)
def test_a_run_that_tests_nothing_is_red_where_it_must_test(
    tmp_path: Path, variables: dict[str, str], code: int, text: str
) -> None:
    result = _run_one_scenario(tmp_path, **variables)
    assert result.returncode == code, result.stdout
    assert text in result.stdout
