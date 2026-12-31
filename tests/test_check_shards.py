"""The shard checker fails each way a sharded run can lose a test or its data."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import scripts.check_shards as check_shards
import yaml
from coverage import CoverageData

from tests._shard_record import COLLECTED_ENV
from tests.conftest import RUN_CACHE_DIRNAME

ROOT = Path(__file__).resolve().parent.parent
TESTS = [f"tests/test_x.py::test_{index}" for index in range(6)]
needs_make = pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")


def _shard(folder: Path, collected: list[str], ran: list[str], *, session: str = "all") -> Path:
    folder.mkdir(exist_ok=True)
    (folder / "coverage.dat").write_bytes(b"data")
    (folder / f"collected-{session}.txt").write_text("\n".join(collected) + "\n", encoding="utf-8")
    entries = [
        json.dumps({"$report_type": "TestReport", "nodeid": node, "when": when})
        for node in ran
        for when in ("setup", "call", "teardown")
    ]
    entries.append(json.dumps({"$report_type": "SessionFinish"}))
    (folder / f"report-{session}.jsonl").write_text("\n".join(entries) + "\n", encoding="utf-8")
    return folder


def _two_shards(tmp_path: Path, first: list[str], second: list[str]) -> list[str]:
    return [
        str(_shard(tmp_path / "shard-1", TESTS, first)),
        str(_shard(tmp_path / "shard-2", TESTS, second)),
    ]


def test_shards_that_ran_each_test_once_pass(tmp_path, capsys):
    folders = _two_shards(tmp_path, TESTS[::2], TESTS[1::2])

    assert check_shards.main(["2", *folders]) == 0
    assert "6 tests, each run once by 2 shards" in capsys.readouterr().out


def test_two_sessions_in_one_shard_count_together(tmp_path):
    first = _shard(tmp_path / "shard-1", TESTS[:2], TESTS[:2], session="tui")
    _shard(first, TESTS[2:], TESTS[2:4], session="rest")
    second = _shard(tmp_path / "shard-2", TESTS[:2], [], session="tui")
    _shard(second, TESTS[2:], TESTS[4:], session="rest")

    assert check_shards.main(["2", str(first), str(second)]) == 0


@pytest.mark.parametrize(
    ("first", "second", "message"),
    [
        (TESTS[::2], TESTS[3::2], "1 tests run by no shard, first: tests/test_x.py::test_1"),
        (TESTS[::2], [*TESTS[1::2], TESTS[0]], "1 tests run more than once"),
        (TESTS[::2], [*TESTS[1::2], "tests/test_x.py::test_new"], "1 tests run but not collected"),
    ],
)
def test_a_test_lost_or_repeated_fails(tmp_path, capsys, first, second, message):
    folders = _two_shards(tmp_path, first, second)

    assert check_shards.main(["2", *folders]) == 1
    assert message in capsys.readouterr().out


def test_shards_that_collected_different_lists_fail(tmp_path, capsys):
    folders = [
        str(_shard(tmp_path / "shard-1", TESTS, TESTS[::2])),
        str(_shard(tmp_path / "shard-2", TESTS[1:], TESTS[1::2])),
    ]

    assert check_shards.main(["2", *folders]) == 1
    assert "shard-2: collected a different list of tests" in capsys.readouterr().out


def test_a_missing_shard_fails(tmp_path, capsys):
    folders = _two_shards(tmp_path, TESTS, [])

    assert check_shards.main(["2", folders[0]]) == 1
    assert "1 shard folders, expected 2" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("coverage.dat", "no coverage data"),
        ("report-all.jsonl", "no test report"),
        ("collected-all.txt", "no list of tests"),
    ],
)
def test_a_shard_without_one_of_its_files_fails(tmp_path, capsys, name, message):
    folders = _two_shards(tmp_path, TESTS[::2], TESTS[1::2])
    (tmp_path / "shard-2" / name).rename(tmp_path / f"moved-{name}")

    assert check_shards.main(["2", *folders]) == 1
    assert f"shard-2: {message}" in capsys.readouterr().out


def test_empty_coverage_data_fails(tmp_path, capsys):
    folders = _two_shards(tmp_path, TESTS[::2], TESTS[1::2])
    (tmp_path / "shard-1" / "coverage.dat").write_bytes(b"")

    assert check_shards.main(["2", *folders]) == 1
    assert "shard-1: no coverage data" in capsys.readouterr().out


def test_no_folder_at_all_fails(tmp_path, capsys):
    assert check_shards.main(["2", str(tmp_path / "shards" / "*")]) == 1
    assert "no collected tests" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [[], ["two", "shard-1"]])
def test_a_bad_count_prints_the_usage(argv, capsys):
    assert check_shards.main(argv) == 2
    assert "Usage: check_shards.py" in capsys.readouterr().err


def test_a_split_run_records_every_test_before_the_split(tmp_path):
    """The record holds the whole list, though the shard runs half of it."""
    record = tmp_path / "out" / "collected.txt"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "COV_CORE_"))}
    env[COLLECTED_ENV] = str(record)
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_check_shards.py",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            # Without its own folder the child makes its run cache in the shared temp root.
            f"--basetemp={tmp_path / 'basetemp'}",
            "--splits",
            "2",
            "--group",
            "1",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=50,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert list(tmp_path.rglob(RUN_CACHE_DIRNAME))

    recorded = record.read_text(encoding="utf-8").splitlines()
    selected = [line for line in run.stdout.splitlines() if "::" in line]
    assert selected
    assert set(selected) < set(recorded)


def _coverage_job_command(step_name: str, rcfile: str) -> list[str]:
    """The command of the coverage job's step *step_name*, run by this interpreter."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["coverage"]["steps"]
    (run,) = [s["run"] for s in steps if s.get("name") == step_name]
    words = shlex.split(run.replace("${RCFILE}", rcfile))
    assert words[:3] == ["uv", "run", "coverage"]
    return [sys.executable, "-m", "coverage", *words[3:]]


@pytest.mark.parametrize("rcfile", ["pyproject.toml", ".coveragerc-windows"])
def test_each_report_lists_the_source_tree_alone(tmp_path, rcfile):
    """A module that a test writes outside the source tree is in no report."""
    sources = ["src/lilbee/data/nested.py", "src/lilbee/module.py"]
    extra = tmp_path / "written_by_a_test" / "extra.py"
    for module in (*(tmp_path / name for name in sources), extra):
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text("A = 1\n", encoding="utf-8")
    shutil.copy(ROOT / rcfile, tmp_path)
    data = CoverageData(str(tmp_path / ".coverage"))
    data.add_lines({name: [1] for name in [*sources, str(extra)]})
    data.write()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("COVERAGE_", "COV_CORE_"))}
    report = [sys.executable, "-m", "coverage", "json", f"--rcfile={rcfile}", "-o", "out.json"]

    subprocess.run(report, cwd=tmp_path, env=env, check=True)

    listed = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["files"]
    assert sorted(Path(name).as_posix() for name in listed) == sources


@pytest.mark.parametrize(("ran_lines", "passes"), [([1, 2], True), ([1], False)])
def test_the_coverage_job_gates_the_source_tree_alone(tmp_path, ran_lines, passes):
    """A measured file that existed on the shard's runner only does not break the report."""
    (tmp_path / "src/lilbee").mkdir(parents=True)
    (tmp_path / "src/lilbee/module.py").write_text("A = 1\nB = 2\n", encoding="utf-8")
    shutil.copy(ROOT / "pyproject.toml", tmp_path)
    shard = tmp_path / "shards" / "shard-1"
    shard.mkdir(parents=True)
    data = CoverageData(str(shard / "coverage.dat"))
    data.add_lines({"src/lilbee/module.py": ran_lines, str(tmp_path / "gone" / "extra.py"): [1]})
    data.write()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("COVERAGE_", "COV_CORE_"))}

    combine = _coverage_job_command("Combine the coverage", "pyproject.toml")
    report = _coverage_job_command("Apply 100% to lines", "pyproject.toml")
    assert combine[-1] == "shards/*/coverage.dat"
    subprocess.run([*combine[:-1], str(shard / "coverage.dat")], cwd=tmp_path, env=env, check=True)
    shown = subprocess.run(report, cwd=tmp_path, env=env, capture_output=True, encoding="utf-8")

    assert (shown.returncode == 0) is passes, shown.stdout + shown.stderr


# Every arc of the two-line branch below, and the same run with the false branch never taken.
_ALL_ARCS = [(-1, 1), (1, 2), (2, 3), (3, 4), (2, 4), (4, -1)]
_ONE_BRANCH = [arc for arc in _ALL_ARCS if arc != (2, 4)]


@needs_make
@pytest.mark.parametrize(("arcs", "passes"), [(_ALL_ARCS, True), (_ONE_BRANCH, False)])
def test_the_linux_coverage_job_gates_branches(tmp_path, arcs, passes):
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["coverage"]["steps"]
    (gate,) = [s for s in steps if s.get("name") == "Apply 100% to lines and branches"]
    assert gate["if"] == "matrix.os == 'ubuntu-latest'"
    assert gate["run"] == "make coverage-gate"
    (tmp_path / "src/lilbee").mkdir(parents=True)
    source = "A = 1\nif A:\n    B = 2\nC = 3\n"
    (tmp_path / "src/lilbee/module.py").write_text(source, encoding="utf-8")
    for name in ("pyproject.toml", ".coveragerc-lineonly"):
        shutil.copy(ROOT / name, tmp_path)
    data = CoverageData(str(tmp_path / ".coverage"))
    # The second file existed on the shard's runner only.
    gone = str(tmp_path / "gone" / "extra.py")
    data.add_arcs({"src/lilbee/module.py": arcs, gone: [(-1, 1), (1, -1)]})
    data.write()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("COVERAGE_", "COV_CORE_"))}

    # The first report of the gate measures branches; the second, lines of packages not used here.
    branch_report = shlex.split(_recipe("coverage-gate")[0])
    assert branch_report[:3] == ["uv", "run", "coverage"]
    command = [sys.executable, "-m", "coverage", *branch_report[3:]]
    shown = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, encoding="utf-8")

    assert (shown.returncode == 0) is passes, shown.stdout + shown.stderr


def _recipe(*args: str) -> list[str]:
    env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "MAKELEVEL")}
    shown = subprocess.run(
        ["make", "-n", *args], cwd=ROOT, env=env, capture_output=True, encoding="utf-8", check=True
    )
    return shown.stdout.splitlines()


@needs_make
@pytest.mark.parametrize(("target", "sessions"), [("test-ci", 1), ("test-ci-split", 2)])
def test_a_shard_run_splits_each_session_and_applies_no_threshold(target, sessions):
    lines = _recipe(target, "SHARDS=4", "SHARD=3", "BRANCH_CHECK=the-gate")
    runs = [line for line in lines if " pytest " in line]

    assert len(runs) == sessions
    for line in runs:
        assert "--splits 4 --group 3" in line
        assert "--cov-fail-under=0" in line
        assert "COVERAGE_FILE=shard-out/coverage.dat" in line
    assert len({line.split("--report-log=")[1].split()[0] for line in runs}) == sessions
    assert "the-gate" not in lines


@needs_make
def test_an_unsharded_run_keeps_its_gate_and_does_not_split():
    lines = _recipe("test-ci", "BRANCH_CHECK=the-gate")

    assert "the-gate" in lines
    assert not any("--splits" in line or "shard-out" in line for line in lines)


@needs_make
def test_a_shard_recipe_hands_no_shard_to_what_it_starts(tmp_path):
    """Neither the environment nor MAKEFLAGS, which a child make reads, names the shard."""
    probe = tmp_path / "probe.mk"
    probe.write_text(
        "probe:\n\t+@echo PROBE $${SHARDS}/$${SHARD} $$MAKEFLAGS\ntest-ci: probe\n",
        encoding="utf-8",
    )

    lines = _recipe(
        "-f", "Makefile", "-f", str(probe), "test-ci", "SHARDS=4", "SHARD=3", "COV_FLAGS=x"
    )

    probed = next(line for line in lines if line.startswith("PROBE"))
    assert probed.startswith("PROBE / ")
    assert "COV_FLAGS=x" in probed
    assert "SHARD" not in probed


def _checker_step(os_name: str, folders: list[str]) -> list[str]:
    """The once-only command of the coverage job for *os_name*, run by this interpreter."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["coverage"]["steps"]
    (run,) = [s["run"] for s in steps if s.get("name") == "Each test ran in one shard"]
    command = run.replace("${{ matrix.os }}", os_name).replace("${SHARD_COUNT}", str(len(folders)))
    words = shlex.split(command)
    assert words[:4] == ["uv", "run", "python", "scripts/check_shards.py"]
    assert words[-1] == "shards/*"
    return [sys.executable, str(ROOT / words[3]), *words[4:-1], *folders]


@pytest.mark.parametrize(
    ("os_name", "sessions", "lacked"),
    [
        ("macos-latest", ["tui", "rest"], None),
        ("macos-latest", ["rest"], "tui"),
        ("macos-latest", ["tui"], "rest"),
        ("ubuntu-latest", ["all"], None),
        ("ubuntu-latest", ["other"], "all"),
        ("windows-latest", ["all"], None),
        ("windows-latest", ["other"], "all"),
    ],
)
def test_the_coverage_job_fails_when_every_shard_lacks_a_session(
    tmp_path, os_name, sessions, lacked
):
    """Each shard ran what it collected, so only the list of sessions shows the gap."""
    folders = []
    for index in (1, 2):
        folder = tmp_path / f"shard-{index}"
        for session in sessions:
            name = f"tests/test_{session}.py::test_one"
            _shard(folder, [f"{name}[1]", f"{name}[2]"], [f"{name}[{index}]"], session=session)
        folders.append(str(folder))

    done = subprocess.run(
        _checker_step(os_name, folders), capture_output=True, encoding="utf-8", timeout=50
    )

    assert done.returncode == (1 if lacked else 0), done.stdout + done.stderr
    if lacked:
        assert f"no list of tests of session {lacked}" in done.stdout
        assert f"no test report of session {lacked}" in done.stdout


@needs_make
@pytest.mark.parametrize(
    ("os_name", "target"),
    [
        ("ubuntu-latest", "test-ci"),
        ("windows-latest", "test-ci"),
        ("macos-latest", "test-ci-split"),
    ],
)
def test_the_checker_names_the_sessions_of_the_make_recipe(os_name, target):
    dry = subprocess.run(
        ["make", "-n", target, "SHARDS=2", "SHARD=1"],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        timeout=50,
        check=True,
    )

    named = re.findall(r"collected-(\w+)\.txt", dry.stdout)

    assert tuple(named) == check_shards.SESSIONS[os_name]


def test_an_unknown_runner_name_prints_the_usage(capsys):
    assert check_shards.main(["--os", "plan9", "2"]) == 2
    assert "Usage: check_shards.py" in capsys.readouterr().err
