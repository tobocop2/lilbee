"""The driver's checks, its CLI runner and its tmux screen reader, tested on stand-in programs."""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.driver import (
    TUI_ENV_KEYS,
    Cli,
    CliResult,
    Install,
    NotSupportedYet,
    StepFailure,
    Target,
    Tui,
    cli_problems,
    guard_violations,
    json_problem,
    process_env,
    run_scenario,
    screen_problems,
    tui_env,
)
from tests.e2e.scenarios import JsonCheck, JsonOp, Scenario, Setup, Step, StepKind, parse_scenario

needs_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
CAT = shutil.which("cat") or "cat"


def _cli_step(**changes: Any) -> Step:
    return Step(kind=StepKind.CLI, argv=("x",), **changes)


def _tui_step(**changes: Any) -> Step:
    return Step(kind=StepKind.TUI, keys=("a",), **changes)


@pytest.mark.parametrize(
    "screen",
    ["value is None", "Traceback (most recent call last)", "<Thing object at 0x10>"],
)
def test_a_guard_catches_a_bad_screen(screen: str) -> None:
    assert len(guard_violations(screen)) == 1


@pytest.mark.parametrize("screen", ["Embed none, pick one", "NoneOfThat", "a <tag> only"])
def test_a_guard_passes_a_clean_screen(screen: str) -> None:
    assert guard_violations(screen) == []


def test_screen_problems_list_missing_and_forbidden_text() -> None:
    step = _tui_step(screen_contains=("yes",), screen_not_contains=("no",))
    assert screen_problems(step, "no") == ["screen lacks 'yes'", "screen holds 'no'"]
    assert screen_problems(step, "yes") == []


def test_json_checks() -> None:
    doc = {"a": {"b": [1, {"c": "text"}]}, "n": 0}
    assert json_problem(doc, JsonCheck("a.b.1.c", JsonOp.EQUALS, "text")) is None
    assert json_problem(doc, JsonCheck("a.b.1.c", JsonOp.CONTAINS, "ex")) is None
    assert json_problem(doc, JsonCheck("n", JsonOp.EXISTS)) is None
    assert json_problem(doc, JsonCheck("a.b.1.c", JsonOp.EQUALS, "other")) == (
        "json a.b.1.c is 'text', not 'other'"
    )
    assert json_problem(doc, JsonCheck("a.b.1.c", JsonOp.CONTAINS, "zz")) == (
        "json a.b.1.c does not contain 'zz'"
    )
    assert json_problem(doc, JsonCheck("a.z", JsonOp.EXISTS)) == "json path a.z is missing"
    assert json_problem(doc, JsonCheck("a.b.9", JsonOp.EXISTS)) == "json path a.b.9 is missing"
    assert json_problem(doc, JsonCheck("a.b.x", JsonOp.EXISTS)) == "json path a.b.x is missing"


def test_cli_problems() -> None:
    step = _cli_step(rc=2, stdout_contains=("ok",), stdout_not_contains=("bad",), json=True)
    ok = CliResult(2, "ok", "", {"k": 1})
    assert cli_problems(step, ok) == []
    worse = CliResult(0, "bad", "", None)
    assert cli_problems(step, worse) == [
        "rc is 0, expected 2",
        "stdout lacks 'ok'",
        "stdout holds 'bad'",
        "stdout is not JSON",
    ]


def test_cli_problems_run_the_json_checks() -> None:
    step = _cli_step(json=True, json_checks=(JsonCheck("k", JsonOp.EQUALS, 2),))
    assert cli_problems(step, CliResult(0, "{}", "", {"k": 1})) == ["json k is 1, not 2"]


def test_cli_runs_a_program_and_parses_its_json(tmp_path: Path) -> None:
    cli = Cli(Install(Target.SOURCE, Path(sys.executable)), tmp_path, {"E2E_PROBE": "1"})
    script = (
        "import json, os; "
        "print(json.dumps({'data': os.environ['LILBEE_DATA'], 'probe': os.environ['E2E_PROBE']}))"
    )
    result = cli.run(("-c", script), json_output=True)
    assert result.rc == 0
    assert result.parsed == {"data": str(tmp_path), "probe": "1"}


def test_cli_leaves_unparsable_output_unparsed(tmp_path: Path) -> None:
    cli = Cli(Install(Target.SOURCE, Path(sys.executable)), tmp_path, {})
    result = cli.run(("-c", "import sys; print('plain'); sys.exit(3)"), json_output=True)
    assert (result.rc, result.stdout.strip(), result.parsed) == (3, "plain", None)


def test_the_source_install_points_next_to_the_interpreter() -> None:
    assert Install.source().executable == Path(sys.executable).parent / "lilbee"
    assert Install.frozen(Path("/x/lilbee")).target is Target.FROZEN


@needs_tmux
def test_the_tui_reads_what_a_program_prints_and_sees_it_exit(tmp_path: Path) -> None:
    tui = Tui(Install(Target.SOURCE, Path(CAT)), tmp_path, {}, name="driver-cat")
    try:
        tui.start((80, 24))
        tui.send(("literal:hello e2e", "Enter"))
        screen = tui.wait_for("hello e2e", 10)
        assert "hello e2e" in screen
        assert tui.has_exited(0.5) is False
        tui.send(("C-d",))
        assert tui.has_exited(10) is True
    finally:
        tui.quit()


@needs_tmux
def test_the_tui_wait_fails_with_the_screen_when_the_text_never_shows(tmp_path: Path) -> None:
    tui = Tui(Install(Target.SOURCE, Path(CAT)), tmp_path, {}, name="driver-wait")
    try:
        tui.start((80, 24))
        tui.send(("literal:present",))
        with pytest.raises(StepFailure, match="'absent' is not on the screen after 1 s"):
            tui.wait_for("absent", 1)
    finally:
        tui.quit()


def test_the_cli_environment_drops_no_color(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("E2E_KEPT", "yes")
    env = process_env(tmp_path)
    assert "NO_COLOR" not in env
    assert env["E2E_KEPT"] == "yes"
    assert env["LILBEE_DATA"] == str(tmp_path)


def test_the_tui_environment_holds_only_what_it_needs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("E2E_SECRET_TOKEN", "hunter2")
    monkeypatch.setenv("HOME", "/home/e2e")
    env = tui_env(tmp_path)
    assert env["HOME"] == "/home/e2e"
    assert env["TERM"] == "xterm-256color"
    assert env["LILBEE_DATA"] == str(tmp_path)
    assert "NO_COLOR" not in env
    assert "E2E_SECRET_TOKEN" not in env
    assert set(env) <= {*TUI_ENV_KEYS, "LILBEE_DATA", "TERM"}


def test_a_scenario_cannot_put_no_color_on_the_tui(tmp_path: Path) -> None:
    tui = Tui(Install(Target.SOURCE, Path(CAT)), tmp_path, {"NO_COLOR": "1", "A": "b"}, name="n")
    assert tui._env["A"] == "b"
    assert "NO_COLOR" not in tui._env


@needs_tmux
def test_the_pane_environment_is_the_allowlist_whatever_the_parent_holds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("E2E_SECRET_TOKEN", "hunter2")
    printer = tmp_path / "print-env"
    printer.write_text("#!/bin/sh\nenv\nexec cat\n", encoding="utf-8")
    printer.chmod(0o755)
    tui = Tui(Install(Target.SOURCE, printer), tmp_path, {"E2E_SCENARIO_VAR": "x"}, name="env")
    try:
        tui.start((300, 60))
        screen = tui.wait_for("LILBEE_DATA=", 10)
    finally:
        tui.quit()
    names = set(re.findall(r"^([A-Za-z_]\w*)=", screen, flags=re.MULTILINE))
    assert {"LILBEE_DATA", "TERM", "E2E_SCENARIO_VAR"} <= names
    assert "NO_COLOR" not in names
    assert "E2E_SECRET_TOKEN" not in names
    shell_added = {"PWD", "OLDPWD", "SHLVL", "_"}
    assert names <= {*TUI_ENV_KEYS, "LILBEE_DATA", "TERM", "E2E_SCENARIO_VAR", *shell_added}


def test_two_runs_of_one_scenario_get_their_own_tmux_socket(tmp_path: Path) -> None:
    first = Tui(Install(Target.SOURCE, Path(CAT)), tmp_path, {}, name="same")
    second = Tui(Install(Target.SOURCE, Path(CAT)), tmp_path, {}, name="same")
    assert first._server.socket_name != second._server.socket_name


@needs_tmux
def test_two_runs_of_one_scenario_can_hold_a_tui_at_once(tmp_path: Path) -> None:
    first = Tui(Install(Target.SOURCE, Path(CAT)), tmp_path, {}, name="same")
    second = Tui(Install(Target.SOURCE, Path(CAT)), tmp_path, {}, name="same")
    try:
        first.start((80, 24))
        second.start((80, 24))
        assert first.has_exited(0.5) is False
        assert second.has_exited(0.5) is False
    finally:
        first.quit()
        second.quit()


def test_a_tui_that_was_never_started_has_no_pane(tmp_path: Path) -> None:
    tui = Tui(Install(Target.SOURCE, Path(CAT)), tmp_path, {}, name="driver-none")
    with pytest.raises(StepFailure, match="not started"):
        tui.screen()


def _scenario(*steps: Step, setup: Setup | None = None) -> Scenario:
    return Scenario(
        id="unit:driver",
        source=Path("t.toml"),
        declared_covers=("cli:version",),
        steps=steps,
        setup=setup or Setup(),
    )


def test_a_scenario_run_keeps_evidence_and_names_it_on_failure(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    step = Step(kind=StepKind.CLI, argv=("-c", "print('hi')"), stdout_contains=("hi",))
    run_scenario(_scenario(step), install, tmp_path)
    folder = tmp_path / "unit_driver"
    assert (folder / "1.stdout").read_text(encoding="utf-8").strip() == "hi"
    assert (folder / "1.cmd").is_file()

    wrong = Step(kind=StepKind.CLI, argv=("-c", "print('hi')"), stdout_contains=("bye",))
    expected = r"unit:driver step 1: stdout lacks 'bye' \(evidence: .*unit_driver\)"
    with pytest.raises(StepFailure, match=expected):
        run_scenario(_scenario(wrong), install, tmp_path)


@needs_tmux
def test_a_scenario_run_drives_a_tui_step_to_the_end(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(CAT))
    steps = (
        Step(kind=StepKind.TUI, keys=("literal:shown", "Enter"), wait_for="shown", timeout=10),
        Step(kind=StepKind.TUI, keys=("C-d",), exited=True, timeout=10),
    )
    run_scenario(_scenario(*steps), install, tmp_path)
    assert "shown" in (tmp_path / "unit_driver" / "1.screen.txt").read_text(encoding="utf-8")


@needs_tmux
def test_a_tui_step_that_fails_a_guard_or_a_wait_or_an_exit_is_a_failure(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(CAT))
    keys = ("literal:value None", "Enter")
    bad = Step(kind=StepKind.TUI, keys=keys, wait_for="value", timeout=10)
    with pytest.raises(StepFailure, match="the screen shows the word None"):
        run_scenario(_scenario(bad), install, tmp_path)
    missing = Step(kind=StepKind.TUI, keys=("literal:x",), wait_for="never", timeout=1)
    with pytest.raises(StepFailure, match="'never' is not on the screen"):
        run_scenario(_scenario(missing), install, tmp_path)
    stays = Step(kind=StepKind.TUI, keys=("literal:y",), exited=True, timeout=1)
    with pytest.raises(StepFailure, match="the TUI is still running after 1 s"):
        run_scenario(_scenario(stays), install, tmp_path)
    settle = Step(kind=StepKind.TUI, keys=("literal:z",), timeout=5)
    run_scenario(_scenario(settle), install, tmp_path)


def test_a_recipe_or_unsupported_setup_is_refused(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    cell = parse_scenario({"id": "c", "engines": {"chat": "llama.cpp"}}, Path("t.toml"))
    with pytest.raises(NotSupportedYet, match="engine-cell recipe has no driver"):
        run_scenario(cell, install, tmp_path)
    step = Step(kind=StepKind.CLI, argv=("-c", "pass"))
    for setup in (Setup(config={"a": 1}), Setup(files=("f",)), Setup(data="fixture:x")):
        with pytest.raises(NotSupportedYet, match="only a clean data folder and env"):
            run_scenario(_scenario(step, setup=setup), install, tmp_path)
