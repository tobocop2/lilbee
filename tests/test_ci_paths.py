"""Which paths start which CI jobs, and which test files a workflow change runs."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
# A mention of the .github folder. A host name such as api.github.com is not one.
_NAMES_THE_FOLDER = re.compile(r"(?<!api)\.github(?![.\w])")


def _jobs() -> dict[str, Any]:
    text = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    return dict(yaml.safe_load(text)["jobs"])


def _groups() -> dict[str, list[str]]:
    (step,) = [s for s in _jobs()["changes"]["steps"] if s.get("id") == "filter"]
    return dict(yaml.safe_load(step["with"]["filters"]))


def _matches(path: str, pattern: str) -> bool:
    """Match the two glob forms the filter uses: ``**`` crosses folders, ``*`` does not."""
    parts = (re.escape(part).replace(r"\*", "[^/]*") for part in pattern.split("**"))
    return re.fullmatch(".*".join(parts), path) is not None


def _groups_of(path: str) -> set[str]:
    return {
        name
        for name, patterns in _groups().items()
        if any(_matches(path, pattern) for pattern in patterns)
    }


@pytest.mark.parametrize(
    ("path", "groups"),
    [
        (".github/workflows/guard-comments.yml", {"workflows"}),
        (".github/workflows/release.yml", {"workflows"}),
        (".github/release-cells.yml", {"workflows"}),
        (".github/actions/ollama-up/action.yml", {"workflows"}),
        (".github/actions/tessdata-cache/action.yml", {"code", "workflows"}),
        (".github/workflows/ci.yml", {"code", "flake", "workflows"}),
        (".github/workflows/build-multigpu.yml", {"engine", "workflows"}),
        ("src/lilbee/app/release_check.py", {"code"}),
        ("README.md", set()),
    ],
)
def test_a_changed_path_starts_its_groups(path: str, groups: set[str]) -> None:
    assert _groups_of(path) == groups


def _actions_of(steps: list[dict[str, Any]]) -> set[str]:
    """The local actions that *steps* use, and the ones those use."""
    found: set[str] = set()
    for step in steps:
        uses = step.get("uses", "")
        if not uses.startswith("./.github/actions/"):
            continue
        folder = uses.removeprefix("./")
        action = yaml.safe_load((ROOT / folder / "action.yml").read_text(encoding="utf-8"))
        found |= {folder} | _actions_of(action["runs"].get("steps", []))
    return found


def test_the_code_group_lists_the_actions_of_its_jobs() -> None:
    used: set[str] = set()
    for job in _jobs().values():
        if "outputs.code == 'true'" in job.get("if", ""):
            used |= _actions_of(job.get("steps", []))
    assert used
    listed = {p for p in _groups()["code"] if p.startswith(".github/")}
    assert listed == {".github/workflows/ci.yml"} | {f"{folder}/**" for folder in used}


def test_a_change_of_the_scenario_job_runs_the_scenarios() -> None:
    job = _jobs()["e2e-recorded"]
    assert job["if"] == "needs.changes.outputs.code == 'true'"
    assert "code" in _groups_of(".github/workflows/ci.yml")
    assert _actions_of(job["steps"])
    for folder in _actions_of(job["steps"]):
        assert "code" in _groups_of(f"{folder}/action.yml")


def _readers() -> set[str]:
    """The test files that name the folder, themselves or through a helper module."""
    texts = {
        path: path.read_text(encoding="utf-8")
        for path in TESTS.rglob("*.py")
        if "integration" not in path.relative_to(TESTS).parts
    }
    found = {path for path, text in texts.items() if _NAMES_THE_FOLDER.search(text)}
    added = found
    while added:
        helpers = [p.stem for p in added if not p.name.startswith("test_")]
        added = {
            path
            for path, text in texts.items()
            if path not in found and any(re.search(rf"\b{stem}\b", text) for stem in helpers)
        }
        found |= added
    return {p.relative_to(ROOT).as_posix() for p in found if p.name.startswith("test_")}


_needs_make = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("make") is None,
    reason="the recipe searches with grep and only runs on Linux",
)


def test_the_workflow_tests_job_runs_the_recipe() -> None:
    job = _jobs()["workflow-tests"]
    (step,) = [s for s in job["steps"] if s.get("run") == "make test-workflows"]
    assert "continue-on-error" not in job
    assert not {"if", "continue-on-error"} & set(step)


def test_the_workflow_tests_recipe_is_the_pytest_run_alone() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    (recipe,) = re.findall(r"^test-workflows:\n((?:\t.*\n)+)", makefile, re.MULTILINE)
    assert recipe == "\tuv run pytest -v $(XDIST) $(WORKFLOW_TESTS)\n"


_OUTPUTS = ("code", "flake", "engine", "workflows")
_OUTPUT_TEST = re.compile(r"needs\.changes\.outputs\.(\w+) (==|!=) 'true'")
# A condition with one of these starts its job even when a needed job did not run.
_IGNORES_NEEDS = ("!cancelled()", "always()")
_REQUIRED_BLOCK = re.compile(r"\$\{\{ (.*?) && '([^']*)' \|\| '' \}\}")


def _any_of_all(text: str) -> bool:
    terms = [[atom.strip() for atom in term.split("&&")] for term in text.split("||")]
    assert all(atom in {"True", "False"} for term in terms for atom in term), text
    return any(all(atom == "True" for atom in term) for term in terms)


def _holds(condition: str, changed: set[str]) -> bool:
    """The value of a workflow condition when the path groups in *changed* changed."""
    text = condition.removeprefix("${{").removesuffix("}}")
    for check in _IGNORES_NEEDS:
        text = text.replace(check, "True")
    text = _OUTPUT_TEST.sub(lambda m: str((m[1] in changed) == (m[2] == "==")), text)
    while "(" in text:
        text = re.sub(r"\(([^()]*)\)", lambda m: str(_any_of_all(m[1])), text)
    return _any_of_all(text)


def _starts(name: str, changed: set[str]) -> bool:
    """Whether GitHub starts the job, when every job that starts succeeds."""
    if name == "changes":
        return True
    job = _jobs()[name]
    condition = job.get("if", "True")
    if not _holds(condition, changed):
        return False
    if any(check in condition for check in _IGNORES_NEEDS):
        return True
    return all(_starts(needed, changed) for needed in job["needs"])


def _required(changed: set[str]) -> set[str]:
    """The jobs that ci-result requires to succeed."""
    (command,) = [s["run"] for s in _jobs()["ci-result"]["steps"] if "run" in s]
    start = command.index("${{")
    script = command[:start].split()
    assert script[:2] == ["bash", "scripts/ci_result.sh"]
    blocks = command[start:]
    assert not _REQUIRED_BLOCK.sub("", blocks).strip()
    required = set(script[2:])
    for condition, names in _REQUIRED_BLOCK.findall(blocks):
        if _holds(condition, changed):
            required |= set(names.split())
    return required


@pytest.mark.parametrize(
    "changed",
    [set(c) for n in range(len(_OUTPUTS) + 1) for c in combinations(_OUTPUTS, n)],
    ids=lambda changed: "+".join(sorted(changed)) or "nothing",
)
def test_ci_result_requires_each_job_that_its_condition_starts(changed: set[str]) -> None:
    jobs = _jobs()
    assert set(jobs["changes"]["outputs"]) == set(_OUTPUTS)
    started = {name for name in jobs if name != "ci-result" and _starts(name, changed)}
    assert _required(changed) == started


@_needs_make
def test_a_workflow_change_runs_every_test_that_reads_the_folder() -> None:
    command = ["make", "-n", "test-workflows"]
    shown = subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf-8", check=True)
    selected = {word for word in shown.stdout.split() if word.endswith(".py")}
    readers = _readers()
    assert "tests/test_ci_draft_gate.py" in readers
    assert readers - selected == set()
