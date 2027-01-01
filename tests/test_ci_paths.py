"""Which paths start which CI jobs, and which test files a workflow change runs."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from itertools import combinations, product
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
        (".github/actions/tessdata-cache/action.yml", {"code", "platform", "workflows"}),
        (".github/workflows/ci.yml", {"code", "flake", "platform", "workflows"}),
        (".github/workflows/build-multigpu.yml", {"engine", "workflows"}),
        ("src/lilbee/runtime/lock.py", {"code", "platform"}),
        ("src/lilbee/retrieval/embedder.py", {"code"}),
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


_OUTPUTS = ("code", "flake", "engine", "workflows", "full")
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


_FULL_SHARDS = {
    *(
        (os, py, n)
        for os, last in (("ubuntu-latest", 3), ("windows-latest", 4))
        for py in ("3.11", "3.12", "3.13")
        for n in range(1, last + 1)
        if (os, py) != ("windows-latest", "3.11")
    ),
    *(("macos-latest", py, n) for py in ("3.12", "3.13") for n in (1, 2)),
}
_PR_SHARDS = {
    *(("ubuntu-latest", "3.12", n) for n in (1, 2, 3)),
    *(("windows-latest", "3.12", n) for n in (1, 2, 3, 4)),
}
_CELLS = {
    "full": {
        "test-shard": _FULL_SHARDS,
        "coverage": {(os, py) for os, py, _ in _FULL_SHARDS},
        "integration": {
            (os, py)
            for os in ("ubuntu-22.04", "macos-latest", "windows-latest")
            for py in ("3.11", "3.12", "3.13")
        },
    },
    "small": {
        "test-shard": _PR_SHARDS,
        "coverage": {("ubuntu-latest", "3.12"), ("windows-latest", "3.12")},
        "integration": {("ubuntu-22.04", "3.12"), ("windows-latest", "3.12")},
    },
}
_CODE_JOBS = {
    "lint",
    "shell",
    "npm-launcher",
    "claude-plugin",
    "fuzz-smoke",
    "e2e-recorded",
    "test-shard",
    "coverage",
    "integration",
}


def _evaluate(expression: str, context: dict[str, str]) -> Any:
    """The value of a workflow expression made of names, ==, !=, &&, || and fromJSON."""
    text = expression.strip().removeprefix("${{").removesuffix("}}")
    for name, value in context.items():
        text = text.replace(name, repr(value))
    text = text.replace("&&", " and ").replace("||", " or ").replace("fromJSON", "loads")
    return eval(text.strip(), {"__builtins__": {}, "loads": json.loads})  # noqa: S307


def _outputs(event: str, files: list[str] | None) -> dict[str, str]:
    """The outputs of the ``changes`` job. *files* is None when no diff was read."""
    groups = set().union(*(_groups_of(path) for path in files)) if files is not None else None
    context = {"github.event_name": event}
    for name in _groups():
        found = "" if groups is None else str(name in groups).lower()
        context[f"steps.filter.outputs.{name}"] = found
    return {
        name: str(_evaluate(value, context)).lower()
        for name, value in _jobs()["changes"]["outputs"].items()
    }


def _cells(job: str, outputs: dict[str, str]) -> set[tuple[Any, ...]]:
    """The matrix cells of *job*, expanded as GitHub expands the axes and excludes."""
    matrix = dict(_jobs()[job]["strategy"]["matrix"])
    excludes = matrix.pop("exclude", [])
    includes = matrix.pop("include", [])
    context = {"needs.changes.outputs.full": outputs["full"]}
    axes = {
        name: _evaluate(values, context) if isinstance(values, str) else values
        for name, values in matrix.items()
    }
    combos = [dict(zip(axes, values, strict=True)) for values in product(*axes.values())]
    kept = [c for c in combos if not any(rule.items() <= c.items() for rule in excludes)]
    for extra in includes:
        shared = {name: value for name, value in extra.items() if name in axes}
        # GitHub adds a cell for an include that fits no combination.
        assert any(shared.items() <= combo.items() for combo in kept), extra
    return {tuple(combo.values()) for combo in kept}


@pytest.mark.parametrize(
    ("event", "files", "jobs", "size"),
    [
        pytest.param("pull_request", ["README.md", "docs/usage.md"], set(), None, id="docs-only"),
        pytest.param(
            "pull_request",
            [".github/workflows/release.yml"],
            {"lint", "shell", "workflow-tests"},
            None,
            id="workflow-only",
        ),
        pytest.param(
            "pull_request",
            ["src/lilbee/retrieval/embedder.py", "tests/test_embedder.py"],
            _CODE_JOBS,
            "small",
            id="ordinary-code",
        ),
        pytest.param(
            "pull_request",
            ["src/lilbee/providers/mlx_roles.py"],
            _CODE_JOBS,
            "full",
            id="mac-path",
        ),
        pytest.param(
            "pull_request",
            ["src/lilbee/runtime/launcher.py"],
            _CODE_JOBS,
            "full",
            id="process-path",
        ),
        pytest.param("pull_request", ["uv.lock"], _CODE_JOBS, "full", id="dependency"),
        pytest.param(
            "pull_request",
            [".github/workflows/ci.yml"],
            _CODE_JOBS | {"flake"},
            "full",
            id="this-workflow",
        ),
        pytest.param(
            "pull_request",
            ["engine-versions.env"],
            _CODE_JOBS | {"engine"},
            "full",
            id="engine-bump-branch",
        ),
        pytest.param("pull_request", None, None, "full", id="pull-request-unread-diff"),
        pytest.param(
            "push", ["src/lilbee/retrieval/embedder.py"], _CODE_JOBS, "full", id="push-to-main"
        ),
        pytest.param("push", ["README.md"], set(), None, id="push-of-docs"),
        pytest.param("push", None, None, "full", id="workflow-call-from-a-tag"),
        pytest.param("workflow_dispatch", None, None, "full", id="dispatch"),
    ],
)
def test_the_jobs_and_cells_of_a_run(
    event: str, files: list[str] | None, jobs: set[str] | None, size: str | None
) -> None:
    outputs = _outputs(event, files)
    changed = {name for name in _OUTPUTS if name != "full" and outputs[name] == "true"}
    started = {name for name in _jobs() if name not in {"changes", "ci-result"}}
    started = {name for name in started if _starts(name, changed)}
    # A run with no diff starts every job; the workflow tests are part of the shards then.
    every = _CODE_JOBS | {"flake", "engine"}
    assert started == (every if jobs is None else jobs)
    assert _required(changed) == started | {"changes"}
    if size is None:
        return
    for job, cells in _CELLS[size].items():
        assert _cells(job, outputs) == cells, job


# Code that branches on the platform, or starts, stops, watches or locks across processes,
# or replaces and links files.
_PLATFORM_CODE = re.compile(
    r"^\s*(?:import|from) (?:[\w.]+, )*"
    r"(?:subprocess|multiprocessing|signal|psutil|fcntl|msvcrt|winreg|filelock)\b"
    r"|^\s*from sys import .*\bplatform\b"
    r"|\bos\.(?:kill|killpg|fork|exec\w*|spawn\w*|setsid|waitpid|getpid|getppid|name)\b"
    r"|\bos\.(?:replace|rename|symlink|link|readlink|chmod)\b"
    r"|\.(?:symlink_to|hardlink_to|is_symlink)\("
    r"|\bsys\.platform\b|\bplatform\.(?:system|machine|release|mac_ver)\("
    r"|\bcreate_subprocess|\bregister_at_fork\b|\badd_signal_handler\b"
    r"|\bshutil\.which\b|\bProcessPoolExecutor\b",
    re.MULTILINE,
)
# A test that runs on macOS alone, or that some supported Python versions skip.
_PARTIAL_TEST = re.compile(
    r"sys\.platform != \"darwin\"|platform\.system\(\) != \"Darwin\"|only on mac[O]S\""
    r"|skipif\(\s*sys\.version_info"
)


def _outside_the_full_matrix(paths: list[str]) -> list[str]:
    patterns = _groups()["platform"]
    return [p for p in paths if not any(_matches(p, pattern) for pattern in patterns)]


def _files_that_match(files: str, pattern: re.Pattern[str]) -> list[str]:
    return sorted(
        path.relative_to(ROOT).as_posix()
        for path in ROOT.glob(files)
        if pattern.search(path.read_text(encoding="utf-8"))
    )


@pytest.mark.parametrize(
    ("files", "pattern"),
    [
        ("src/**/*.py", _PLATFORM_CODE),
        ("tests/**/*.py", _PARTIAL_TEST),
        ("tests/**/_*.py", _PLATFORM_CODE),
        ("tests/**/conftest.py", _PLATFORM_CODE),
    ],
)
def test_platform_code_runs_the_full_matrix(files: str, pattern: re.Pattern[str]) -> None:
    found = _files_that_match(files, pattern)
    assert found
    assert _outside_the_full_matrix(found) == []


@pytest.mark.parametrize(
    "line",
    [
        "import subprocess",
        "import os, subprocess",
        "from filelock import FileLock",
        "from sys import platform",
        "loop.add_signal_handler(number, stop)",
        'shutil.which("llama-server")',
        "with ProcessPoolExecutor() as pool:",
        "os.replace(source, target)",
        "link.symlink_to(target)",
    ],
)
def test_the_census_reads_each_form_of_platform_code(line: str) -> None:
    assert _PLATFORM_CODE.search(line)


@pytest.mark.parametrize(
    "line",
    [
        "sys.platform != " + '"darwin"',
        "platform.system() != " + '"Darwin"',
        "@pytest.mark.skipif(\n    sys.version_info < (3, 13),",
    ],
)
def test_the_census_reads_each_form_of_partial_test(line: str) -> None:
    assert _PARTIAL_TEST.search(line)


@pytest.mark.parametrize(
    "path",
    [
        "pyproject.toml",
        "uv.lock",
        "Makefile",
        "engines/cells.yml",
        "engine-pins.json",
        "tools/wheel-build/build_llama_server.sh",
        "tests/conformance/harness.py",
    ],
)
def test_a_build_input_runs_the_full_matrix(path: str) -> None:
    assert (ROOT / path).is_file()
    assert _outside_the_full_matrix([path]) == []


@pytest.mark.parametrize("job", ["test-shard", "coverage", "integration"])
def test_what_a_matrix_job_runs_from_the_repository_runs_the_full_matrix(job: str) -> None:
    steps = _jobs()[job]["steps"]
    used = [f"{folder}/action.yml" for folder in _actions_of(steps)]
    for step in steps:
        used += re.findall(r"scripts/[\w/]+\.(?:sh|py)", step.get("run", ""))
    assert used
    assert _outside_the_full_matrix(used) == []


def test_each_platform_pattern_names_a_file() -> None:
    patterns = _groups()["platform"]
    assert patterns
    assert [p for p in patterns if not any(ROOT.glob(p))] == []
