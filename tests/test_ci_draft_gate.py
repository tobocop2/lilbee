"""A draft integration pull request starts no test job."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).parents[1] / ".github/workflows"
DRAFT_INTEGRATION = (
    "github.event_name == 'pull_request' && github.event.pull_request.draft"
    " && startsWith(github.head_ref, 'integration/')"
)


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _triggers(name: str) -> dict:
    # YAML reads the bare key ``on`` as the boolean true.
    return _workflow(name)[True]


@pytest.mark.parametrize(
    ("name", "job"), [("ci.yml", "changes"), ("min-versions.yml", "min-versions")]
)
def test_the_first_job_skips_a_draft_integration_pull_request(name, job):
    assert _workflow(name)["jobs"][job]["if"] == f"!({DRAFT_INTEGRATION})"


@pytest.mark.parametrize("name", ["ci.yml", "min-versions.yml"])
def test_the_test_workflows_keep_the_default_pull_request_types(name):
    assert "types" not in _triggers(name)["pull_request"]


def test_every_ci_job_hangs_off_the_first_one():
    jobs = _workflow("ci.yml")["jobs"]
    assert all("changes" in job["needs"] for name, job in jobs.items() if name != "changes")


def test_the_gate_is_told_of_a_draft_integration_pull_request():
    gate = _workflow("ci.yml")["jobs"]["ci-result"]
    assert gate["if"] == "always()"
    assert gate["steps"][-1]["env"]["DRAFT_INTEGRATION"] == f"${{{{ {DRAFT_INTEGRATION} }}}}"
