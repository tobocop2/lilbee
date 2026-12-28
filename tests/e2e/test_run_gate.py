"""A scenario run that must test something is red when it tests nothing."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.e2e.conftest import NO_PASS_MESSAGE, REQUIRE_PASS_ENV
from tests.e2e.hub_store import SCENARIO_ENV

REPO_ROOT = Path(__file__).parents[2]
INSTALL_ENV = "LILBEE_E2E_INSTALL"


def _run_one_scenario(**variables: str) -> subprocess.CompletedProcess[str]:
    """Run the scenario file in its own pytest, narrowed to one scenario."""
    env = {k: v for k, v in os.environ.items() if k not in (INSTALL_ENV, REQUIRE_PASS_ENV)}
    env.update(variables)
    env[SCENARIO_ENV] = "cli-options:validation"
    argv = [sys.executable, "-m", "pytest", "tests/e2e/test_scenarios_run.py", "-n", "0"]
    argv += ["--no-cov", "-p", "no:randomly", "-p", "no:cacheprovider", "-rs"]
    return subprocess.run(
        argv, cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", check=False
    )


@pytest.mark.parametrize(
    "variables,code,text",
    [
        pytest.param({}, 0, "1 skipped", id="not-asked-to-run"),
        pytest.param({REQUIRE_PASS_ENV: "1"}, 1, NO_PASS_MESSAGE, id="gate-with-skips-only"),
        pytest.param({INSTALL_ENV: "sorce"}, 1, "is 'sorce'", id="unknown-install-kind"),
    ],
)
def test_a_run_that_tests_nothing_is_red_where_it_must_test(
    variables: dict[str, str], code: int, text: str
) -> None:
    result = _run_one_scenario(**variables)
    assert result.returncode == code, result.stdout
    assert text in result.stdout
