"""The scenario schema accepts the shipped files and refuses a file that breaks it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.e2e.scenarios import (
    JsonOp,
    Scenario,
    ScenarioError,
    StepKind,
    load_scenarios,
    parse_scenario,
)

SOURCE = Path("t.toml")
CLI_STEP = {"kind": "cli", "argv": ["version"]}


def _raw(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"id": "a", "covers": ["cli:version"], "steps": [CLI_STEP]}
    return {**base, **changes}


def test_the_shipped_scenarios_load_with_unique_ids() -> None:
    scenarios = load_scenarios()
    assert scenarios
    assert len({s.id for s in scenarios}) == len(scenarios)


def test_the_smoke_scenario_has_cli_and_tui_steps() -> None:
    smoke = next(s for s in load_scenarios() if s.id == "smoke:first-run")
    assert smoke.frame == 1
    assert {step.kind for step in smoke.steps} == {StepKind.CLI, StepKind.TUI}
    assert smoke.steps[0].json_checks[0].op is JsonOp.EQUALS
    assert smoke.steps[-1].exited


def test_a_scenario_with_engines_and_no_steps_uses_the_engine_cell_recipe() -> None:
    raw = {"id": "cell", "host": "linux-cpu", "device": "cpu", "engines": {"chat": "llama.cpp"}}
    scenario = parse_scenario(raw, SOURCE)
    assert scenario.recipe == "engine-cell"
    assert scenario.covers == {"engine:llama.cpp"}


def test_covers_adds_the_engines_of_the_scenario() -> None:
    scenario = parse_scenario(_raw(engines={"chat": "mlx"}, recipe=None), SOURCE)
    assert scenario.covers == {"cli:version", "engine:mlx"}


def test_defaults_for_a_tui_step() -> None:
    raw = _raw(covers=["tui-screen:S"], steps=[{"kind": "tui", "keys": ["Enter"]}])
    step = parse_scenario(raw, SOURCE).steps[0]
    assert (step.size, step.timeout, step.wait_for) == ((120, 40), 30.0, "")


def test_a_tui_step_takes_its_size() -> None:
    raw = _raw(
        covers=["tui-screen:S"], steps=[{"kind": "tui", "keys": ["Enter"], "size": [60, 20]}]
    )
    assert parse_scenario(raw, SOURCE).steps[0].size == (60, 20)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"covers": ["a"]}, "a scenario has no id"),
        (_raw(color="red"), "unknown key 'color'"),
        (_raw(steps=[]), "give steps or a recipe"),
        (_raw(recipe="engine-cell"), "give steps or a recipe"),
        (_raw(steps=[], recipe="nothing"), "unknown recipe 'nothing'"),
        (_raw(frame=11), "frame must be 1 to 10"),
        (_raw(covers=[]), "covers names no surface"),
        (_raw(covers="cli:version"), "must be a list of strings"),
        (_raw(steps=[{"kind": "web"}]), "kind must be cli or tui"),
        (_raw(steps=[{"kind": "cli"}]), "a cli step needs argv"),
        (_raw(steps=[{"kind": "cli", "argv": ["a"], "tab": 1}]), "unknown key 'tab'"),
        (_raw(steps=[{"kind": "cli", "argv": ["a"], "expect": {"x": 1}}]), "unknown key 'x'"),
        (_raw(steps=[{"kind": "tui"}]), "a tui step needs keys or wait_for"),
        (_raw(steps=[{"kind": "tui", "keys": ["a"], "size": [1]}]), "size must be"),
        (_raw(steps=[{"kind": "tui", "keys": ["a"], "expect": {"x": 1}}]), "unknown key 'x'"),
        (
            _raw(steps=[{**CLI_STEP, "expect": {"json": [{"path": "a", "op": "near"}]}}]),
            "needs a path and an op",
        ),
        (
            _raw(steps=[{**CLI_STEP, "expect": {"json": [{"path": "a", "op": "eq", "x": 1}]}}]),
            "unknown key 'x'",
        ),
        (_raw(setup={"data": "dirty"}), "data must be 'clean'"),
        (_raw(setup={"colour": 1}), "unknown key 'colour'"),
    ],
)
def test_a_scenario_that_breaks_the_schema_is_refused(raw: dict[str, Any], message: str) -> None:
    with pytest.raises(ScenarioError, match=message):
        parse_scenario(raw, SOURCE)


@pytest.mark.parametrize(
    "cover",
    ["cli:ask", "cli:model pull", "cli-opt:model ls:--top-k", "cli-opt:ask:--json"],
)
def test_a_cover_that_no_cli_step_drives_is_refused(cover: str) -> None:
    steps = [{"kind": "cli", "argv": ["--json", "model", "ls", "version"]}]
    with pytest.raises(ScenarioError, match="but no step drives it"):
        parse_scenario(_raw(covers=[cover], steps=steps), SOURCE)


@pytest.mark.parametrize(
    "cover",
    ["cli:version", "cli:model ls", "cli-opt:lilbee:--json", "cli-opt:model ls:--json"],
)
def test_a_cover_that_a_cli_step_drives_is_accepted(cover: str) -> None:
    steps = [{"kind": "cli", "argv": ["--json", "model", "ls", "version"]}]
    assert parse_scenario(_raw(covers=[cover], steps=steps), SOURCE).covers == {cover}


def test_a_flag_given_with_a_value_drives_its_option() -> None:
    steps = [{"kind": "cli", "argv": ["ask", "--top-k=3", "q"]}]
    scenario = parse_scenario(_raw(covers=["cli-opt:ask:--top-k"], steps=steps), SOURCE)
    assert scenario.covers == {"cli-opt:ask:--top-k"}


def test_a_fixture_data_folder_is_accepted() -> None:
    scenario = parse_scenario(_raw(setup={"data": "fixture:notes", "env": {"A": 1}}), SOURCE)
    assert scenario.setup.data == "fixture:notes"
    assert scenario.setup.env == {"A": "1"}


def test_the_same_id_in_two_files_is_refused(tmp_path: Path) -> None:
    body = (
        '[[scenario]]\nid = "dup"\ncovers = ["cli:version"]\n'
        '[[scenario.steps]]\nkind = "cli"\nargv = ["version"]\n'
    )
    (tmp_path / "a.toml").write_text(body, encoding="utf-8")
    (tmp_path / "b.toml").write_text(body, encoding="utf-8")
    with pytest.raises(ScenarioError, match=r"id 'dup' is also in a\.toml"):
        load_scenarios(tmp_path)


def test_every_shipped_scenario_names_a_title_and_frame_or_is_an_engine_cell() -> None:
    scenarios: list[Scenario] = load_scenarios()
    assert scenarios
    assert [s.id for s in scenarios if not (s.title and s.frame) and not s.engines] == []
