"""The scenario schema accepts the shipped files and refuses a file that breaks it."""

from __future__ import annotations

import re
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
import typer
import typer.main

from tests.e2e import scenarios
from tests.e2e.driver import Install
from tests.e2e.engine_matrix import HostKind
from tests.e2e.scenarios import (
    FileCheck,
    HubSource,
    JsonOp,
    Scenario,
    ScenarioError,
    StepKind,
    Watch,
    load_scenarios,
    parse_scenario,
)
from tests.e2e.scripted_chat import ChatMode
from tests.e2e.terminal import KEYS
from tests.e2e.test_scenarios_run import (
    FROZEN_ENV,
    INSTALL_ENV,
    _engine_env,
    _install,
    _require_engine,
    _selected,
)

SOURCE = Path("t.toml")
CLI_STEP = {"kind": "cli", "argv": ["version"]}
HTTP_STEP: dict[str, Any] = {"kind": "http", "route": "/api/ask"}
ROLE = {"role": "chat", "engine": "llama.cpp", "model": "m"}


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


SEES_S = {"screen_contains": ["S"]}


def test_defaults_for_a_tui_step() -> None:
    raw = _raw(
        covers=["tui-screen:S"],
        steps=[{"kind": "tui", "until_gone": "x", "keys": ["Enter"], "expect": SEES_S}],
    )
    step = parse_scenario(raw, SOURCE).steps[0]
    assert (step.size, step.timeout, step.wait_for) == ((120, 40), 30.0, "")


def test_a_tui_step_takes_its_size() -> None:
    steps = [
        {"kind": "tui", "wait_for": "x", "keys": ["Enter"], "size": [60, 20], "expect": SEES_S}
    ]
    raw = _raw(covers=["tui-screen:S"], steps=steps)
    assert parse_scenario(raw, SOURCE).steps[0].size == (60, 20)


def test_a_tui_step_takes_the_command_that_the_terminal_runs() -> None:
    steps = [
        {"kind": "tui", "argv": ["model", "browse"], "wait_for": "Catalog"},
        {"kind": "tui", "wait_for": "x", "keys": ["C-c"]},
    ]
    scenario = parse_scenario(_raw(covers=["cli:model browse"], steps=steps), SOURCE)
    assert [step.argv for step in scenario.steps] == [("model", "browse"), ()]


def test_a_cover_is_driven_by_the_command_of_the_terminal_and_by_no_other() -> None:
    steps = [{"kind": "tui", "argv": ["chat"], "wait_for": "Ask"}]
    assert parse_scenario(_raw(covers=["cli:chat"], steps=steps), SOURCE).covers == {"cli:chat"}
    with pytest.raises(ScenarioError, match="covers 'cli:model browse', but no step drives it"):
        parse_scenario(_raw(covers=["cli:model browse"], steps=steps), SOURCE)


def test_only_the_first_tui_step_may_name_the_terminal_command() -> None:
    steps = [
        {"kind": "tui", "wait_for": "x", "keys": ["a"]},
        {"kind": "tui", "argv": ["chat"], "wait_for": "x", "keys": ["b"]},
    ]
    with pytest.raises(ScenarioError, match="a: only the first tui step may have argv"):
        parse_scenario(_raw(covers=["cli:chat"], steps=steps), SOURCE)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"covers": ["a"]}, "a scenario has no id"),
        (
            _raw(steps=[{"kind": "tui", "argv": "chat", "wait_for": "Ask"}]),
            r"steps\[0\]\.argv: must be a list of strings",
        ),
        (_raw(color="red"), "unknown key 'color'"),
        (_raw(steps=[]), "give steps or a recipe"),
        (_raw(recipe="engine-cell"), "give steps or a recipe"),
        (_raw(steps=[], recipe="nothing"), "unknown recipe 'nothing'"),
        (_raw(frame=11), "frame must be 1 to 10"),
        (_raw(covers=[]), "covers names no surface"),
        (_raw(covers="cli:version"), "must be a list of strings"),
        (_raw(steps=[{"kind": "web"}]), "kind must be cli, tui, serve, http or write"),
        (_raw(steps=[{"kind": "cli"}]), "a cli step needs argv"),
        (_raw(steps=[{"kind": "cli", "argv": ["a"], "tab": 1}]), "unknown key 'tab'"),
        (_raw(steps=[{"kind": "cli", "argv": ["a"], "expect": {"x": 1}}]), "unknown key 'x'"),
        (_raw(steps=[{"kind": "tui"}]), "a tui step needs keys, wait_for or first_card"),
        (
            _raw(steps=[{"kind": "tui", "wait_for": "x", "keys": ["a"], "size": [1]}]),
            "size must be",
        ),
        (
            _raw(steps=[{"kind": "tui", "wait_for": "x", "keys": ["a"], "expect": {"x": 1}}]),
            "unknown key 'x'",
        ),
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
        (_raw(setup={"files": ["../up.pdf"]}), "must be a file or folder name, not a path"),
        (_raw(setup={"files": [""]}), "must be a file or folder name, not a path"),
        (_raw(setup={"data": "fixture:a/b"}), "must be a file or folder name, not a path"),
        (_raw(steps=[{"kind": "serve"}]), "a serve step needs a port"),
        (_raw(steps=[{"kind": "serve", "port": 0}]), "a serve step needs a port"),
        (_raw(steps=[{"kind": "serve", "port": True}]), "a serve step needs a port"),
        (_raw(steps=[{"kind": "serve", "port": 80, "host": "x"}]), "unknown key 'host'"),
        (_raw(steps=[HTTP_STEP | {"method": "PUT"}]), "method must be GET or POST"),
        (_raw(steps=[HTTP_STEP | {"route": "api"}]), "needs a route that starts with /"),
        (_raw(steps=[{"kind": "http"}]), "needs a route that starts with /"),
        (_raw(steps=[HTTP_STEP | {"body": [1]}]), "body must be a table"),
        (_raw(steps=[HTTP_STEP | {"expect": {"code": 1}}]), "unknown key 'code'"),
        (
            _raw(steps=[{**CLI_STEP, "expect": {"json": [{"path": "a", "op": "includes"}]}}]),
            "includes needs a table",
        ),
        (
            _raw(steps=[{**CLI_STEP, "expect": {"roles": [{"role": "chat"}]}, "json": True}]),
            "needs a role, an engine and a model",
        ),
        (
            _raw(steps=[{**CLI_STEP, "expect": {"roles": [ROLE | {"tab": 1}]}, "json": True}]),
            "unknown key 'tab'",
        ),
        (
            _raw(steps=[{**CLI_STEP, "expect": {"roles": [ROLE]}}]),
            "a roles check needs json = true",
        ),
    ],
)
def test_a_scenario_that_breaks_the_schema_is_refused(raw: dict[str, Any], message: str) -> None:
    with pytest.raises(ScenarioError, match=message):
        parse_scenario(raw, SOURCE)


SEES_TEXT = {"stdout_contains": ["x"]}
LISTS_MODELS = {
    "kind": "cli",
    "argv": ["--json", "search", "--top-k", "3", "q"],
    "expect": SEES_TEXT,
}


@pytest.mark.parametrize(
    "cover",
    [
        "cli:ask",
        "cli:model pull",
        "cli-opt:search:--scope",
        "cli-opt:ask:--json",
        "cli-opt:model list:--top-k",
        "cli-opt:lilbee:--top-k",
    ],
)
def test_a_cover_that_no_cli_step_drives_is_refused(cover: str) -> None:
    with pytest.raises(ScenarioError, match="but no step drives it"):
        parse_scenario(_raw(covers=[cover], steps=[LISTS_MODELS]), SOURCE)


@pytest.mark.parametrize(
    "cover",
    ["cli:search", "cli-opt:lilbee:--json", "cli-opt:search:--top-k"],
)
def test_a_cover_that_a_cli_step_drives_is_accepted(cover: str) -> None:
    assert parse_scenario(_raw(covers=[cover], steps=[LISTS_MODELS]), SOURCE).covers == {cover}


def test_an_option_of_a_group_is_not_driven_by_a_step_for_its_subcommand() -> None:
    group_app = typer.Typer()
    sub = typer.Typer()

    @group_app.callback()
    def top(own: bool = typer.Option(False, "--own")) -> None: ...

    @sub.command("leaf")
    def leaf(inner: bool = typer.Option(False, "--inner")) -> None: ...

    group_app.add_typer(sub, name="mid")
    command = typer.main.get_command(group_app)
    given = scenarios.options_given(command, ("--own", "mid", "leaf", "--inner"))
    assert given["lilbee"] == {"--own"}
    assert given["mid"] == frozenset()
    assert given["mid leaf"] == {"--inner"}


def test_a_positional_argument_after_the_command_is_not_taken_for_a_subcommand() -> None:
    steps = [{"kind": "cli", "argv": ["search", "model", "--top-k", "3"], "expect": SEES_TEXT}]
    assert parse_scenario(_raw(covers=["cli-opt:search:--top-k"], steps=steps), SOURCE)


def test_the_options_are_read_with_the_parser_of_typer() -> None:
    given = scenarios.given_options(("model", "list", "--task", "chat"))
    assert "model list" in given
    assert "model" in given
    assert given["model"] == frozenset()
    assert given["lilbee"] == frozenset()
    assert "--task" in given["model list"]


def test_a_flag_of_the_command_is_not_driven_by_the_command_below_it() -> None:
    steps = [{"kind": "cli", "argv": ["preset", "remove", "box", "--yes"], "expect": SEES_TEXT}]
    with pytest.raises(ScenarioError, match="covers 'cli-opt:remove:--yes', but no step drives it"):
        parse_scenario(_raw(covers=["cli-opt:remove:--yes"], steps=steps), SOURCE)
    assert parse_scenario(_raw(covers=["cli-opt:preset remove:--yes"], steps=steps), SOURCE)


def test_a_root_flag_after_the_command_is_the_flag_of_the_command() -> None:
    argv = ["--data-dir", "d", "status", "--global"]
    steps = [{"kind": "cli", "argv": argv, "expect": SEES_TEXT}]
    assert parse_scenario(_raw(covers=["cli-opt:lilbee:--data-dir"], steps=steps), SOURCE)
    assert parse_scenario(_raw(covers=["cli-opt:status:--global"], steps=steps), SOURCE)
    with pytest.raises(ScenarioError, match="but no step drives it"):
        parse_scenario(_raw(covers=["cli-opt:lilbee:--global"], steps=steps), SOURCE)
    with pytest.raises(ScenarioError, match="but no step drives it"):
        parse_scenario(_raw(covers=["cli-opt:status:--data-dir"], steps=steps), SOURCE)


@pytest.mark.parametrize(
    "expect",
    [{}, {"rc": 1}, {"stdout_not_contains": ["x"]}],
)
def test_an_option_whose_step_reads_no_effect_is_refused(expect: dict[str, Any]) -> None:
    steps = [{"kind": "cli", "argv": ["search", "--top-k", "3", "q"], "expect": expect}]
    with pytest.raises(ScenarioError, match="covers 'cli-opt:search:--top-k', but no step reads"):
        parse_scenario(_raw(covers=["cli-opt:search:--top-k"], steps=steps), SOURCE)


@pytest.mark.parametrize(
    "expect",
    [
        {"stdout_contains": ["x"]},
        {"stderr_contains": ["x"]},
        {"files": [{"path": "f", "absent": True}]},
        {"files": [{"path": "f", "contains": ["x"]}]},
    ],
)
def test_an_option_whose_step_reads_an_effect_is_accepted(expect: dict[str, Any]) -> None:
    steps = [{"kind": "cli", "argv": ["search", "--top-k", "3", "q"], "expect": expect}]
    assert parse_scenario(_raw(covers=["cli-opt:search:--top-k"], steps=steps), SOURCE)


def test_an_option_is_read_by_the_step_that_gives_it_not_by_another_step() -> None:
    steps = [
        {"kind": "cli", "argv": ["search", "--top-k", "3", "q"]},
        {"kind": "cli", "argv": ["model", "ls"], "expect": SEES_TEXT},
    ]
    with pytest.raises(ScenarioError, match="but no step reads its effect"):
        parse_scenario(_raw(covers=["cli-opt:search:--top-k"], steps=steps), SOURCE)


def test_a_json_check_reads_an_effect() -> None:
    check = {"path": "k", "op": "exists"}
    steps = [{"kind": "cli", "argv": ["search", "--top-k", "3", "q"], "json": True}]
    steps[0]["expect"] = {"json": [check]}
    assert parse_scenario(_raw(covers=["cli-opt:search:--top-k"], steps=steps), SOURCE)


def test_a_role_check_reads_an_effect() -> None:
    step = {"kind": "cli", "argv": ["search", "--top-k", "3", "q"], "json": True}
    steps = [{**step, "expect": {"roles": [ROLE]}}]
    assert parse_scenario(_raw(covers=["cli-opt:search:--top-k"], steps=steps), SOURCE)


def test_a_watch_reads_an_effect() -> None:
    watch = {"argv": ["pmset", "-g", "assertions"], "contains": ["lilbee"]}
    steps = [{"kind": "cli", "argv": ["search", "--top-k", "3", "q"], "watch": watch}]
    assert parse_scenario(_raw(covers=["cli-opt:search:--top-k"], steps=steps), SOURCE)


def test_a_terminal_that_must_exit_reads_an_effect() -> None:
    keys = {"kind": "tui", "keys": ["C-c"], "expect": {"exited": True}}
    cover = "tui-key:S:ctrl+c:quit"
    assert parse_scenario(_raw(covers=[cover], steps=[keys]), SOURCE)
    with pytest.raises(ScenarioError, match="no step reads its effect"):
        parse_scenario(
            _raw(covers=[cover], steps=[{**keys, "expect": {}, "wait_for": "x"}]), SOURCE
        )


def test_a_tui_step_takes_a_name() -> None:
    step = {"kind": "tui", "name": "add-pdf", "wait_for": "x", "keys": ["Enter"], "expect": SEES_S}
    parsed = parse_scenario(_raw(covers=["tui-screen:S"], steps=[step]), SOURCE)
    assert parsed.steps[0].name == "add-pdf"


def test_a_selection_that_matches_no_scenario_is_an_error() -> None:
    with pytest.raises(ScenarioError, match="matches no scenario"):
        _selected(load_scenarios(), "no-such-scenario:*")


def test_the_new_user_run_installs_a_first_card_only_once_it_fits() -> None:
    (new_user,) = _selected(load_scenarios(), "new-user:*")
    steps = {step.name: (before, step) for before, step in pairwise(new_user.steps)}
    for name in ("install-first-chat-pick", "install-first-embedding-pick"):
        before, step = steps[name]
        assert (before.first_card, before.keys, step.keys) == ("fits", (), ("Enter",))


def test_the_new_user_run_logs_every_detail() -> None:
    (new_user,) = _selected(load_scenarios(), "new-user:*")
    assert new_user.setup.env["LILBEE_LOG_LEVEL"] == "DEBUG"


def test_a_selection_names_its_scenarios() -> None:
    assert [s.id for s in _selected(load_scenarios(), "new-user:*")] == [
        "new-user:empty-library-to-answer"
    ]


@pytest.mark.parametrize(
    ("scenario_id", "install", "named", "handed"),
    [
        ("cli-broken-model:pull", Install.source(), "/e/llama-server", True),
        ("cli-broken-model:pull", Install.source(), "", False),
        ("cli-broken-model:pull", Install.frozen(Path("lilbee")), "/e/llama-server", False),
        ("new-user:empty-library-to-answer", Install.source(), "/e/llama-server", False),
    ],
)
def test_only_a_source_load_check_takes_the_engine_the_machine_names(
    monkeypatch: pytest.MonkeyPatch, scenario_id: str, install: Install, named: str, handed: bool
) -> None:
    (scenario,) = _selected(load_scenarios(), scenario_id)
    monkeypatch.setattr("tests.e2e.test_scenarios_run.MACHINE_SERVER", named)
    expected = {"LILBEE_LLAMA_SERVER_PATH": named} if handed else {}
    assert _engine_env(scenario, install) == expected


@pytest.mark.parametrize(
    ("named", "bundled"),
    [("", None), ("no-such-server", "wheel-server"), ("", "no-such-server")],
)
def test_a_load_check_with_no_engine_fails_and_names_the_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, named: str, bundled: str | None
) -> None:
    (tmp_path / "wheel-server").touch()
    (scenario,) = _selected(load_scenarios(), "cli-broken-model:pull")
    server = str(tmp_path / named) if named else ""
    monkeypatch.setattr("tests.e2e.test_scenarios_run.MACHINE_SERVER", server)
    monkeypatch.setattr(
        "tests.e2e.test_scenarios_run._bundled_tool",
        lambda tool: tmp_path / bundled if bundled else None,
    )

    with pytest.raises(pytest.fail.Exception, match="LILBEE_LLAMA_SERVER_PATH"):
        _require_engine(scenario, Install.source())


@pytest.mark.parametrize(
    ("scenario_id", "install", "named", "bundled"),
    [
        ("cli-broken-model:pull", Install.source(), "server", None),
        ("cli-broken-model:pull", Install.source(), "", "server"),
        ("cli-broken-model:pull", Install.frozen(Path("lilbee")), "", None),
        ("new-user:empty-library-to-answer", Install.source(), "", None),
    ],
)
def test_a_scenario_with_its_engine_or_no_load_check_goes_on(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    scenario_id: str,
    install: Install,
    named: str,
    bundled: str | None,
) -> None:
    (tmp_path / "server").touch()
    (scenario,) = _selected(load_scenarios(), scenario_id)
    server = str(tmp_path / named) if named else ""
    monkeypatch.setattr("tests.e2e.test_scenarios_run.MACHINE_SERVER", server)
    monkeypatch.setattr(
        "tests.e2e.test_scenarios_run._bundled_tool",
        lambda tool: tmp_path / bundled if bundled else None,
    )

    _require_engine(scenario, install)


def test_no_selection_takes_every_scenario() -> None:
    assert len(_selected(load_scenarios(), None)) == len(load_scenarios())


def test_a_frozen_executable_path_is_absolute(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(INSTALL_ENV, "frozen")
    monkeypatch.setenv(FROZEN_ENV, "dist/lilbee")
    assert _install().executable == tmp_path.resolve() / "dist" / "lilbee"


def test_a_terminal_step_reads_the_exit_status_and_the_open_issue_it_shows() -> None:
    expect = {"exited": True, "exit_rc": 130}
    keys = {"kind": "tui", "keys": ["C-c"], "expect": expect, "known_gap": "#1"}
    scenario = parse_scenario(_raw(covers=["tui-key:S:ctrl+c:quit"], steps=[keys]), SOURCE)
    assert (scenario.steps[0].exit_rc, scenario.steps[0].known_gap) == (130, "#1")
    plain = parse_scenario(
        _raw(covers=["tui-key:S:ctrl+c:quit"], steps=[{**keys, "expect": {"exited": True}}]),
        SOURCE,
    )
    assert (plain.steps[0].exit_rc, plain.steps[0].known_gap) == (None, "#1")


def test_a_step_that_waits_for_the_screen_to_drop_a_text_takes_keys() -> None:
    step = {
        "kind": "tui",
        "keys": ["Escape"],
        "until_gone": "close line",
        "expect": {"screen_contains": ["grid"]},
    }
    covers = ["tui-screen:S"]
    scenario = parse_scenario(_raw(covers=covers, steps=[step]), SOURCE)
    assert scenario.steps[0].until_gone == "close line"
    waited = parse_scenario(_raw(covers=covers, steps=[{**step, "wait_for": "grid"}]), SOURCE)
    assert (waited.steps[0].wait_for, waited.steps[0].until_gone) == ("grid", "close line")
    for wrong in ({"kind": "tui", "wait_for": "x", "until_gone": "y"},):
        with pytest.raises(ScenarioError, match="until_gone needs keys"):
            parse_scenario(_raw(covers=covers, steps=[wrong]), SOURCE)


@pytest.mark.parametrize(
    "evidence",
    [
        pytest.param({"wait_for": "x"}, id="wait_for"),
        pytest.param({"until_gone": "x"}, id="until_gone"),
        pytest.param({"no_effect": "colour only"}, id="no_effect"),
        pytest.param({"expect": {"exited": True}}, id="exited"),
    ],
)
def test_a_step_with_keys_states_the_evidence_of_its_keys(evidence: dict[str, Any]) -> None:
    keys = {"kind": "tui", "keys": ["Enter"]}
    seen = {"kind": "tui", "keys": ["a"], "wait_for": "y", "expect": {"screen_contains": ["y"]}}
    covers = ["tui-screen:S"]
    assert parse_scenario(_raw(covers=covers, steps=[keys | evidence, seen]), SOURCE)
    unstated = keys | {"expect": {"screen_contains": ["x"]}}
    with pytest.raises(ScenarioError, match="needs wait_for, until_gone, no_effect or exited"):
        parse_scenario(_raw(covers=covers, steps=[unstated, seen]), SOURCE)


@pytest.mark.parametrize(
    "step",
    [
        pytest.param({"keys": ["Enter"], "wait_for": "x"}, id="with-wait_for"),
        pytest.param({"keys": ["Enter"], "until_gone": "x"}, id="with-until_gone"),
        pytest.param({"keys": ["Enter"], "expect": {"exited": True}}, id="with-exited"),
        pytest.param({"wait_for": "x"}, id="without-keys"),
    ],
)
def test_no_effect_stands_only_for_keys_with_no_other_evidence(step: dict[str, Any]) -> None:
    raw = {"kind": "tui", "no_effect": "colour only"} | step
    with pytest.raises(ScenarioError, match="no_effect is for keys with no other evidence"):
        parse_scenario(_raw(covers=[], steps=[raw]), SOURCE)


def test_a_setup_takes_the_recorded_hub_unless_it_names_the_live_one() -> None:
    assert parse_scenario(_raw(), SOURCE).setup.hub is HubSource.RECORDED
    assert parse_scenario(_raw(setup={"hub": "live"}), SOURCE).setup.hub is HubSource.LIVE
    with pytest.raises(ScenarioError, match="hub must be recorded or live"):
        parse_scenario(_raw(setup={"hub": "offline"}), SOURCE)


def test_a_broken_model_needs_the_recorded_hub() -> None:
    assert parse_scenario(_raw(setup={"broken_model": "a/b"}), SOURCE).setup.broken_model == "a/b"
    with pytest.raises(ScenarioError, match="broken_model needs the recorded hub"):
        parse_scenario(_raw(setup={"broken_model": "a/b", "hub": "live"}), SOURCE)


def test_a_step_that_waits_for_a_text_to_leave_needs_keys_and_the_text() -> None:
    step = {"kind": "tui", "keys": ["Enter"], "wait_for": "x", "wait_gone": True}
    cover = "tui-screen:S"
    expect = {"expect": {"screen_contains": ["x"]}}
    scenario = parse_scenario(_raw(covers=[cover], steps=[step | expect]), SOURCE)
    assert scenario.steps[0].wait_gone is True
    for missing in ("keys", "wait_for"):
        partial = {key: value for key, value in step.items() if key != missing}
        with pytest.raises(ScenarioError, match="wait_gone needs keys and wait_for"):
            parse_scenario(_raw(covers=[cover], steps=[partial]), SOURCE)


def test_a_screen_is_read_from_its_text_and_not_from_the_exit_of_the_terminal() -> None:
    keys = {"kind": "tui", "keys": ["Enter"]}
    cover = "tui-screen:S"
    with pytest.raises(ScenarioError, match="covers 'tui-screen:S', but no step reads its effect"):
        parse_scenario(_raw(covers=[cover], steps=[{**keys, "expect": {"exited": True}}]), SOURCE)
    steps = [{**keys, "wait_for": "x", "expect": {"screen_contains": ["x"]}}]
    assert parse_scenario(_raw(covers=[cover], steps=steps), SOURCE)


def test_a_terminal_check_reads_an_effect_only_in_the_step_that_sends_the_key() -> None:
    steps = [
        {"kind": "tui", "wait_for": "x", "keys": ["C-c"]},
        {"kind": "tui", "wait_for": "x", "keys": ["Enter"], "expect": {"screen_contains": ["x"]}},
    ]
    with pytest.raises(ScenarioError, match="no step reads its effect"):
        parse_scenario(_raw(covers=["tui-key:S:ctrl+c:quit"], steps=steps), SOURCE)
    steps = [
        {"kind": "tui", "wait_for": "x", "keys": ["C-c"]},
        {"kind": "tui", "wait_for": "x", "expect": {"screen_contains": ["x"]}},
    ]
    with pytest.raises(ScenarioError, match="no step reads its effect"):
        parse_scenario(_raw(covers=["tui-key:S:ctrl+c:quit"], steps=steps), SOURCE)


@pytest.mark.parametrize(
    "keys",
    [
        pytest.param(["Tab", "Enter"], id="two-keys"),
        pytest.param(["literal:/clear", "Enter"], id="a-text-and-a-key"),
    ],
)
def test_a_step_that_forbids_a_text_sends_no_second_key(keys: list[str]) -> None:
    step = {"kind": "tui", "wait_for": "x", "expect": {"screen_not_contains": ["error"]}}
    with pytest.raises(ScenarioError, match="sends one key or one typed text"):
        parse_scenario(_raw(steps=[{**step, "keys": keys}]), SOURCE)


@pytest.mark.parametrize(
    "keys",
    [
        pytest.param({}, id="no-key"),
        pytest.param({"keys": ["Enter"]}, id="one-key"),
        pytest.param({"keys": ["literal:/clear all"]}, id="one-typed-text"),
    ],
)
def test_a_step_with_one_key_forbids_a_text(keys: dict[str, Any]) -> None:
    step = {"kind": "tui", "wait_for": "x", "expect": {"screen_not_contains": ["error"]}}
    scenario = parse_scenario(_raw(steps=[CLI_STEP, {**step, **keys}]), SOURCE)
    assert scenario.steps[-1].screen_not_contains == ("error",)


def _key_scenario(binding: str, keys: list[str]) -> Scenario:
    steps = [{"kind": "tui", "wait_for": "x", "keys": keys, "expect": {"screen_contains": ["x"]}}]
    return parse_scenario(_raw(covers=[f"tui-key:S:{binding}:act"], steps=steps), SOURCE)


def test_every_name_of_the_key_table_is_one_key_press_of_the_program() -> None:
    assert KEYS
    for name in KEYS:
        assert scenarios._decoded_names(name), f"{name} does not decode to one key press"


@pytest.mark.parametrize(
    ("binding", "sent"),
    [
        ("ctrl+r", "C-r"),
        ("pageup", "PageUp"),
        ("pagedown", "PageDown"),
        ("less_than_sign", "<"),
        ("greater_than_sign", "literal:>"),
        ("question_mark", "literal:?"),
        ("backspace", "BSpace"),
        ("backspace", "C-h"),
        ("enter", "C-m"),
        ("tab", "C-i"),
        ("shift+tab", "BTab"),
        ("space", " "),
        ("f6", "F6"),
    ],
)
def test_a_binding_is_driven_by_each_key_whose_bytes_the_program_reads_as_it(
    binding: str, sent: str
) -> None:
    assert _key_scenario(binding, [sent])


@pytest.mark.parametrize(("binding", "sent"), [("G", "g"), ("g", "G"), ("C", "c"), ("c", "C")])
def test_a_binding_in_one_case_is_not_driven_by_the_key_in_the_other_case(
    binding: str, sent: str
) -> None:
    with pytest.raises(ScenarioError, match="no step drives it"):
        _key_scenario(binding, [sent])
    assert _key_scenario(binding, [binding])


def test_a_step_key_outside_the_key_table_is_refused_when_the_scenario_loads() -> None:
    with pytest.raises(ScenarioError, match="'PPage' is not a key name of the terminal key table"):
        _key_scenario("pageup", ["PPage"])


@pytest.mark.parametrize("binding", ["shift+enter", "ctrl+shift+r"])
def test_a_binding_that_no_key_of_the_table_sends_is_not_covered(binding: str) -> None:
    pressable = [*KEYS, *(chr(code) for code in range(0x20, 0x7F))]
    wanted = re.escape(f"covers 'tui-key:S:{binding}:act', but no step drives it")
    with pytest.raises(ScenarioError, match=wanted):
        _key_scenario(binding, pressable)


def test_a_serve_step_drives_the_serve_command_and_no_other() -> None:
    steps = [{"kind": "serve", "port": 8123}]
    assert parse_scenario(_raw(covers=["cli:serve"], steps=steps), SOURCE).covers == {"cli:serve"}
    with pytest.raises(ScenarioError, match="but no step drives it"):
        parse_scenario(_raw(covers=["cli:ask"], steps=steps), SOURCE)


def test_a_flag_given_with_a_value_drives_its_option() -> None:
    steps = [{"kind": "cli", "argv": ["search", "--top-k=3", "q"], "expect": SEES_TEXT}]
    scenario = parse_scenario(_raw(covers=["cli-opt:search:--top-k"], steps=steps), SOURCE)
    assert scenario.covers == {"cli-opt:search:--top-k"}


def test_a_serve_step_drives_the_options_it_starts_the_server_with() -> None:
    steps = [{"kind": "serve", "port": 18000, "args": ["--host", "127.0.0.1"]}]
    scenario = parse_scenario(
        _raw(covers=["cli-opt:serve:--host", "cli-opt:serve:--port"], steps=steps), SOURCE
    )
    assert scenario.steps[0].argv == ("serve", "--port", "18000", "--host", "127.0.0.1")


def test_a_serve_step_does_not_drive_an_option_it_was_not_started_with() -> None:
    steps = [{"kind": "serve", "port": 18000}]
    with pytest.raises(ScenarioError, match="no step drives it"):
        parse_scenario(_raw(covers=["cli-opt:serve:--host"], steps=steps), SOURCE)


def test_a_setup_takes_the_mode_of_the_scripted_chat() -> None:
    assert parse_scenario(_raw(), SOURCE).setup.chat is None
    scenario = parse_scenario(_raw(setup={"chat": "uncited"}), SOURCE)
    assert scenario.setup.chat is ChatMode.UNCITED


def test_a_scripted_chat_mode_that_is_unknown_is_refused() -> None:
    with pytest.raises(ScenarioError, match=r"t\.toml:a\.setup: chat must be cited or uncited"):
        parse_scenario(_raw(setup={"chat": "loud"}), SOURCE)


def test_the_wiki_pages_scenario_asks_for_a_cited_scripted_chat_and_covers_both_commands() -> None:
    scenario = next(s for s in load_scenarios() if s.id == "cli-models:wiki-pages")
    assert scenario.setup.chat is ChatMode.CITED
    assert {"cli:wiki generate", "cli:wiki synthesize"} <= scenario.covers


def test_a_fixture_data_folder_is_accepted() -> None:
    scenario = parse_scenario(_raw(setup={"data": "fixture:notes", "env": {"A": 1}}), SOURCE)
    assert scenario.setup.data == "fixture:notes"
    assert scenario.setup.env == {"A": "1"}


def test_serve_and_http_steps_and_role_checks_parse_with_their_fields() -> None:
    steps = [
        {
            **CLI_STEP,
            "json": True,
            "timeout": 7,
            "expect": {
                "roles": [ROLE],
                "json": [{"path": "r", "op": "includes", "value": {"source": "a.pdf"}}],
            },
        },
        {"kind": "serve", "port": 18000, "timeout": 5},
        {
            **HTTP_STEP,
            "method": "POST",
            "body": {"question": "q"},
            "timeout": 9,
            "expect": {"status": 404, "json": [{"path": "answer", "op": "filled"}]},
        },
        HTTP_STEP,
    ]
    cli, serve, post, get = parse_scenario(_raw(steps=steps), SOURCE).steps
    assert (cli.timeout, [(r.role, r.engine, r.model) for r in cli.role_checks]) == (
        7.0,
        [("chat", "llama.cpp", "m")],
    )
    assert cli.json_checks[0].op is JsonOp.INCLUDES
    assert cli.json_checks[0].value == {"source": "a.pdf"}
    assert (serve.kind, serve.port, serve.timeout) == (StepKind.SERVE, 18000, 5.0)
    assert (post.kind, post.method, post.route, post.body) == (
        StepKind.HTTP,
        "POST",
        "/api/ask",
        {"question": "q"},
    )
    assert (post.status, post.timeout, post.json_checks[0].op) == (404, 9.0, JsonOp.FILLED)
    assert (get.method, get.body, get.status, get.timeout) == ("GET", None, 200, 30.0)


def test_a_serve_step_takes_texts_for_its_log() -> None:
    step = {"kind": "serve", "port": 18000, "expect": {"log_contains": ["running on"]}}
    parsed = parse_scenario(_raw(steps=[CLI_STEP, step]), SOURCE).steps[1]
    assert parsed.log_contains == ("running on",)


def test_a_serve_step_refuses_an_unknown_expectation() -> None:
    step = {"kind": "serve", "port": 18000, "expect": {"rc": 1}}
    with pytest.raises(ScenarioError, match=r"steps\[1\]\.expect: unknown key 'rc'"):
        parse_scenario(_raw(steps=[CLI_STEP, step]), SOURCE)


def test_a_write_step_names_a_file_and_its_text() -> None:
    step = {"kind": "write", "path": "documents/a.txt", "text": "lamp"}
    parsed = parse_scenario(_raw(steps=[step, CLI_STEP]), SOURCE).steps[0]
    assert (parsed.kind, parsed.path, parsed.text) == (StepKind.WRITE, "documents/a.txt", "lamp")


@pytest.mark.parametrize(
    ("step", "message"),
    [
        ({"kind": "write", "path": "../a.txt"}, "path must be a relative path inside"),
        ({"kind": "write", "path": "/etc/a.txt"}, "path must be a relative path inside"),
        ({"kind": "write"}, "path must be a relative path inside"),
        ({"kind": "write", "path": "a.txt", "argv": ["x"]}, "unknown key 'argv'"),
    ],
)
def test_a_write_step_refuses_a_path_outside_the_data_folder(
    step: dict[str, Any], message: str
) -> None:
    with pytest.raises(ScenarioError, match=message):
        parse_scenario(_raw(steps=[step, CLI_STEP]), SOURCE)


def test_a_cli_step_takes_a_stderr_check() -> None:
    step = {**CLI_STEP, "expect": {"stderr_contains": ["oops"]}}
    assert parse_scenario(_raw(steps=[step]), SOURCE).steps[0].stderr_contains == ("oops",)


def test_a_cli_step_takes_stdin_text() -> None:
    step = {**CLI_STEP, "stdin": "line\n"}
    assert parse_scenario(_raw(steps=[step]), SOURCE).steps[0].stdin == "line\n"
    assert parse_scenario(_raw(), SOURCE).steps[0].stdin == ""


def test_a_cli_step_holds_stdin_open_until_the_output_shows_a_text() -> None:
    step = {**CLI_STEP, "stdin": "line\n", "stdin_until": "agentInfo"}
    assert parse_scenario(_raw(steps=[step]), SOURCE).steps[0].stdin_until == "agentInfo"
    assert parse_scenario(_raw(), SOURCE).steps[0].stdin_until == ""


def test_stdin_until_needs_stdin_text() -> None:
    step = {**CLI_STEP, "stdin_until": "agentInfo"}
    with pytest.raises(ScenarioError, match="stdin_until needs stdin"):
        parse_scenario(_raw(steps=[step]), SOURCE)


def test_a_cli_step_takes_a_watch_on_a_host_command() -> None:
    watch = {"argv": ["pmset", "-g", "assertions"], "contains": ["lilbee"]}
    step = parse_scenario(_raw(steps=[{**CLI_STEP, "watch": watch}]), SOURCE).steps[0]
    assert step.watch == Watch(("pmset", "-g", "assertions"), ("lilbee",))
    assert parse_scenario(_raw(), SOURCE).steps[0].watch is None


@pytest.mark.parametrize(
    ("watch", "stdin", "message"),
    [
        ("pmset", "", "watch must be a table"),
        ({"argv": ["x"], "contains": ["y"], "every": 1}, "", "unknown key 'every'"),
        ({"argv": [], "contains": ["y"]}, "", "a watch needs argv and contains"),
        ({"argv": ["x"], "contains": []}, "", "a watch needs argv and contains"),
        ({"argv": ["x"], "contains": ["y"]}, "text", "a watched step takes no stdin"),
    ],
)
def test_a_bad_watch_is_refused(watch: Any, stdin: str, message: str) -> None:
    step = {**CLI_STEP, "watch": watch, "stdin": stdin}
    with pytest.raises(ScenarioError, match=message):
        parse_scenario(_raw(steps=[step]), SOURCE)


def test_every_shipped_host_names_a_host_kind() -> None:
    hosts = {s.host for s in load_scenarios() if s.host is not None}
    assert hosts
    assert hosts <= {kind.value for kind in HostKind}


def test_a_cli_step_takes_file_checks() -> None:
    files = [{"path": "a/b.txt", "contains": ["x"]}, {"path": "c.txt", "absent": True}]
    step = {**CLI_STEP, "expect": {"files": files}}
    checks = parse_scenario(_raw(steps=[step]), SOURCE).steps[0].file_checks
    assert checks == (FileCheck("a/b.txt", ("x",)), FileCheck("c.txt", absent=True))


@pytest.mark.parametrize(
    "check",
    [
        {"path": "/etc/passwd"},
        {"path": "C:\\Windows\\win.ini"},
        {"path": "C:win.ini"},
        {"path": "\\etc\\passwd"},
        {"path": "a\\..\\..\\outside.txt"},
        {"path": "../outside.txt"},
        {"path": ""},
        {"path": "a.txt", "absent": True, "contains": ["x"]},
        {"path": "a.txt", "mode": "r"},
    ],
)
def test_a_file_check_must_stay_inside_the_data_folder(check: dict[str, Any]) -> None:
    step = {**CLI_STEP, "expect": {"files": [check]}}
    with pytest.raises(ScenarioError):
        parse_scenario(_raw(steps=[step]), SOURCE)


def test_a_cli_step_waits_two_minutes_unless_it_names_its_timeout() -> None:
    assert parse_scenario(_raw(), SOURCE).steps[0].timeout == 120.0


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
