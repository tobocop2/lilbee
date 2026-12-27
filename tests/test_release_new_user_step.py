"""The release build runs the new-user scenario before a required asset attaches."""

from pathlib import Path
from typing import Any

import yaml

_WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "release.yml"
_STEP = "New-user run"
_ATTACH = "Attach binary to the GH pre-release"


def _job_steps() -> list[dict[str, Any]]:
    """The steps of the one job that runs the scenario."""
    workflow = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))
    (steps,) = [
        job["steps"]
        for job in workflow["jobs"].values()
        if any(step.get("name") == _STEP for step in job.get("steps", []))
    ]
    return steps


def test_every_required_cell_runs_it_and_a_failure_fails_the_job() -> None:
    (step,) = [step for step in _job_steps() if step.get("name") == _STEP]
    assert step["if"] == "${{ !matrix.soft && inputs.only_asset == '' }}"
    assert step["run"] == (
        'bash scripts/release_new_user_run.sh "dist/${{ matrix.asset_name }}" new-user-evidence'
    )
    assert step["env"] == {"HF_TOKEN": "${{ secrets.HF_TOKEN }}"}
    assert "continue-on-error" not in step


def test_it_runs_before_the_asset_attaches() -> None:
    names = [step.get("name") for step in _job_steps()]
    assert names.index(_STEP) < names.index(_ATTACH)
