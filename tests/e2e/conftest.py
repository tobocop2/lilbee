"""The gate of a scenario run: it fails when a run that must test something passed no scenario."""

from __future__ import annotations

import os

import pytest

# Set by a make target that gates a merge, so a run of skips only is red.
REQUIRE_PASS_ENV = "LILBEE_E2E_REQUIRE_PASS"
_SCENARIO_NODE = "::test_scenario["
NO_PASS_MESSAGE = f"no scenario passed, and {REQUIRE_PASS_ENV} requires one"


def _no_scenario_passed(config: pytest.Config) -> bool:
    """True on the reporting process of a gate run in which no scenario passed."""
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if not os.environ.get(REQUIRE_PASS_ENV) or reporter is None or hasattr(config, "workerinput"):
        return False
    return not any(_SCENARIO_NODE in r.nodeid for r in reporter.stats.get("passed", []))


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if exitstatus == pytest.ExitCode.OK and _no_scenario_passed(session.config):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    if _no_scenario_passed(terminalreporter.config):
        terminalreporter.write_line(NO_PASS_MESSAGE, red=True)
