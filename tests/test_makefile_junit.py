"""``make setup`` prepares a clone and each CI job that checks it; tests leave a JUnit report."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests._workflow_steps import WORKFLOWS, commands

ROOT = Path(__file__).resolve().parent.parent

needs_make = pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")

# A word that can stand between ``make`` and a later target: a flag, a variable or a target.
_PHONY = next(
    line.split()[1:]
    for line in (ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    if line.startswith(".PHONY:")
)
_MAKE_ARG = rf"(?:-\S+|\w+=\S*|\d+|{'|'.join(_PHONY)})(?![\w-])"
# The targets and calls that need the optional libraries: the unit tests and the type check.
NEEDS_EXTRAS = re.compile(
    rf"\bmake(?: {_MAKE_ARG})*?"
    r" (?:test(?:-ci(?:-split|-serial)?|-integration|-presets|-workflows)?"
    r"|typecheck|check)(?![\w-])"
    r"|\bpytest\b[^|;&]*? tests/?(?![\w./-])"
)
# Every install: ``make setup``, or ``uv sync`` with its flags.
SYNCS = re.compile(r"\bmake setup(?![\w-])|\buv sync(?: -\S+(?: (?!make\b|uv\b)[^-\s|;&]\S*)?)*")


def _jobs_that_lack_the_extras(jobs: dict[str, Any]) -> tuple[list[str], list[str]]:
    """The jobs that test or type-check, and those of them that did not install the extras first."""
    needing: list[str] = []
    lacking: list[str] = []
    for name, job in jobs.items():
        installed = False
        for step in job.get("steps", []):
            script = step.get("run", "")
            if "make" not in script and "uv sync" not in script and "pytest" not in script:
                continue
            words = commands(script)
            for sync in SYNCS.findall(words):
                if sync == "make setup" or "--all-extras" in sync.split():
                    # A step with a condition can be skipped.
                    installed = installed or "if" not in step
                else:
                    installed = False
            if NEEDS_EXTRAS.search(words):
                needing.append(name)
                if not installed:
                    lacking.append(name)
                break
    return needing, lacking


def test_every_workflow_job_installs_the_extras_before_it_tests() -> None:
    needing: list[str] = []
    lacking: list[str] = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
        found, without = _jobs_that_lack_the_extras(jobs)
        needing += [f"{path.name}:{job}" for job in found]
        lacking += [f"{path.name}:{job}" for job in without]
    assert {"release.yml:test", "release.yml:lint", "ci.yml:test-shard"} <= set(needing)
    assert lacking == []


@pytest.mark.parametrize(
    ("scripts", "lacks"),
    [
        (["make setup", "make test-ci"], False),
        (["uv sync --locked --all-extras", "make typecheck"], False),
        (["uv sync", "make test-ci"], True),
        (["uv sync --locked --extra providers", "make test"], True),
        (["uv sync  # make setup", "make test-ci-split SHARDS=2"], True),
        (["make test-ci", "make setup"], True),
        (["uv sync", ".venv/bin/python -m pytest -n 8 tests/"], True),
        (["uv sync", "make lint typecheck"], True),
        (["uv sync", "make -j4 test"], True),
        (["uv sync", "make --no-print-directory test-ci"], True),
        (["uv sync", "make SHARDS=2 test-ci"], True),
        (["make setup", "make lint typecheck"], False),
        (["uv sync --all-extras", "uv sync", "make test"], True),
        (["make setup", "uv sync --locked", "make test-ci"], True),
        (["uv sync", "uv sync --locked --all-extras", "make test"], False),
    ],
)
def test_the_workflow_check_refuses_a_job_without_the_extras(
    scripts: list[str], lacks: bool
) -> None:
    jobs = {"job": {"steps": [{"run": script} for script in scripts]}}
    assert _jobs_that_lack_the_extras(jobs) == (["job"], ["job"] if lacks else [])


def test_the_workflow_check_does_not_count_a_conditional_install() -> None:
    install = {"run": "make setup", "if": "runner.os == 'Linux'"}
    jobs = {"job": {"steps": [install, {"run": "make test-ci"}]}}
    assert _jobs_that_lack_the_extras(jobs) == (["job"], ["job"])


def test_the_workflow_check_leaves_the_shell_tests_alone() -> None:
    jobs = {"job": {"steps": [{"run": "make test-shell"}, {"run": "make lint test-shell"}]}}
    assert _jobs_that_lack_the_extras(jobs) == ([], [])


def _commands(recipe: str) -> str:
    """The commands that ``recipe`` would run, without running them."""
    shown = subprocess.run(
        ["make", "-n", recipe], cwd=ROOT, capture_output=True, encoding="utf-8", check=False
    )
    assert shown.returncode == 0, shown.stderr
    return shown.stdout


@needs_make
def test_the_test_recipe_writes_a_junit_report() -> None:
    assert "--junitxml=reports/junit.xml" in _commands("test").split()


@needs_make
def test_setup_installs_the_locked_versions_and_the_providers_extra() -> None:
    assert "uv sync --locked --extra providers" in _commands("setup").splitlines()


def test_every_phony_name_has_a_rule() -> None:
    lines = (ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    phony = next(line for line in lines if line.startswith(".PHONY:")).split()[1:]
    rules = {line.split(":", 1)[0] for line in lines if line[:1].isalpha() and ":" in line}
    assert [name for name in phony if name not in rules] == []


def test_the_report_folder_is_ignored() -> None:
    assert "/reports/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
