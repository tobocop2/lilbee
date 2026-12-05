"""The engine-cell recipe expands every matrix scenario into the six paths of the issue."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.e2e.cells import (
    CORPUS,
    ENGINE_PICKER_ORDER,
    QUESTION_SOURCE,
    SERVE_PORT,
    CellPathName,
    engine_choices,
    expand,
    host_selected,
)
from tests.e2e.scenarios import (
    CORPUS_DIR,
    JsonOp,
    Scenario,
    ScenarioError,
    StepKind,
    load_scenarios,
)

PATH_ORDER = [
    "config-start",
    "env-start",
    "tui-pick",
    "restart",
    "sync-answer",
    "ask-serve",
]


def _cells() -> list[Scenario]:
    return [s for s in load_scenarios() if s.recipe]


def _cell() -> Scenario:
    return next(s for s in _cells() if s.id == "linux-cpu:ik_llama.cpp:cpu:chat")


def test_every_cell_of_the_matrix_expands_into_the_six_paths_in_order() -> None:
    cells = _cells()
    assert len(cells) == 106
    for scenario in cells:
        assert [str(p.name) for p in expand(scenario)] == PATH_ORDER


def test_every_path_has_steps_and_the_corpus_folder_holds_the_three_files() -> None:
    for path in expand(_cell()):
        assert path.steps, path.name
    assert {f.name for f in CORPUS} == {p.name for p in CORPUS_DIR.iterdir()}
    assert len(CORPUS) == 3


def test_config_start_writes_the_models_and_the_engine_of_each_model() -> None:
    scenario = _cell()
    path = expand(scenario)[0]
    assert path.name is CellPathName.CONFIG_START
    assert path.setup.config["chat_model"] == scenario.models["chat"]
    assert path.setup.config["engine_choices"][scenario.models["chat"]] == "ik_llama.cpp"
    assert path.setup.config["engine_choices"][scenario.models["embed"]] == "llama.cpp"
    assert path.setup.env == {}
    kinds = [s.kind for s in path.steps]
    assert kinds == [StepKind.TUI, StepKind.TUI, StepKind.CLI, StepKind.TUI]


def test_env_start_names_the_models_in_environment_variables_and_keeps_only_the_engines() -> None:
    scenario = _cell()
    path = expand(scenario)[1]
    assert path.setup.env == {
        "LILBEE_CHAT_MODEL": scenario.models["chat"],
        "LILBEE_EMBEDDING_MODEL": scenario.models["embed"],
        "LILBEE_RERANKER_MODEL": scenario.models["rerank"],
    }
    assert set(path.setup.config) == {"engine_choices"}


def test_a_vision_cell_names_the_vision_model_in_every_start() -> None:
    vision = next(s for s in _cells() if "vision" in s.engines)
    config_start, env_start = expand(vision)[:2]
    assert config_start.setup.config["vision_model"] == vision.models["vision"]
    assert env_start.setup.env["LILBEE_VISION_MODEL"] == vision.models["vision"]


def test_the_panel_step_waits_for_the_first_engine_and_holds_each_engine_and_device() -> None:
    panel = expand(_cell())[0].steps[1]
    assert panel.wait_for == "ik_llama.cpp"
    assert set(panel.screen_contains) == {"ik_llama.cpp", "llama.cpp", "CPU"}
    assert len(panel.screen_contains) == 3


def test_the_roles_step_expects_the_engine_and_model_of_each_role() -> None:
    scenario = _cell()
    roles = expand(scenario)[0].steps[2]
    assert roles.argv == ("--json", "engine", "roles")
    assert {(c.role, c.engine, c.model) for c in roles.role_checks} == {
        (role, scenario.engines[role], scenario.models[role]) for role in scenario.engines
    }


def test_tui_pick_sets_the_chat_model_in_the_picker_and_the_rest_with_the_engine_command() -> None:
    scenario = _cell()
    path = expand(scenario)[2]
    assert path.setup.config == {
        "embedding_model": scenario.models["embed"],
        "reranker_model": scenario.models["rerank"],
    }
    keys = [key for step in path.steps for key in step.keys]
    assert "literal:/model" in keys
    assert "literal:Qwen3-1.7B-GGUF" in keys
    picks = [s.keys for s in path.steps if "Down" in s.keys]
    assert picks == [("Down", "Down", "Enter")]
    assert ENGINE_PICKER_ORDER.index("ik_llama.cpp") == 1
    embed_use = f"literal:/engine use embed {scenario.models['embed']} llama.cpp --yes"
    assert embed_use in keys
    assert path.steps[-1].exited


def test_restart_continues_the_data_folder_of_the_pick() -> None:
    paths = expand(_cell())
    assert [p.continues for p in paths] == [False, False, False, True, False, False]
    assert paths[3].steps == paths[0].steps


def test_the_corpus_paths_sync_search_each_file_and_ask() -> None:
    sync_answer, ask_serve = expand(_cell())[4:]
    assert sync_answer.setup.files == tuple(f.name for f in CORPUS)
    assert sync_answer.setup.config["chat_model"]
    assert sync_answer.steps[0].argv == ("--json", "sync")
    searched = [s for s in sync_answer.steps if "search" in s.argv]
    assert [s.json_checks[0].value for s in searched] == [{"source": f.name} for f in CORPUS]
    ask = sync_answer.steps[-1]
    assert [c.op for c in ask.json_checks] == [JsonOp.FILLED, JsonOp.INCLUDES, JsonOp.EXISTS]
    assert ask.json_checks[1].value == {"source": QUESTION_SOURCE}
    kinds = [s.kind for s in ask_serve.steps]
    assert kinds == [StepKind.CLI, StepKind.CLI, StepKind.SERVE, StepKind.HTTP]
    assert ask_serve.steps[2].port == SERVE_PORT
    assert ask_serve.steps[3].route == "/api/ask"


def test_a_cell_without_a_required_role_or_with_a_model_missing_is_refused() -> None:
    cell = _cell()
    no_embed = {k: v for k, v in cell.engines.items() if k != "embed"}
    with pytest.raises(ScenarioError, match="needs an engine and a model for embed"):
        expand(replace(cell, engines=no_embed))
    no_model = {k: v for k, v in cell.models.items() if k != "chat"}
    with pytest.raises(ScenarioError, match="needs an engine and a model for chat"):
        expand(replace(cell, models=no_model))
    with pytest.raises(ScenarioError, match="role 'oracle' has no model or is not a role"):
        expand(replace(cell, engines={**cell.engines, "oracle": "tei"}))
    unmodelled = {**cell.engines, "vision": "llama.cpp"}
    with pytest.raises(ScenarioError, match="role 'vision' has no model or is not a role"):
        expand(replace(cell, engines=unmodelled))


def test_two_engines_for_one_model_are_refused() -> None:
    cell = _cell()
    same = {**cell.models, "embed": cell.models["chat"]}
    with pytest.raises(ScenarioError, match="is asked to run on two engines"):
        engine_choices(replace(cell, models=same))


def test_no_cell_of_the_matrix_asks_one_model_to_run_on_two_engines() -> None:
    cells = _cells()
    assert cells
    for scenario in cells:
        assert set(engine_choices(scenario)) == set(scenario.models.values())


def test_every_engine_of_the_matrix_has_a_row_in_the_engine_picker_order() -> None:
    engines = {e for s in _cells() for e in s.engines.values()}
    assert engines
    assert engines <= set(ENGINE_PICKER_ORDER)


def test_a_scenario_runs_on_its_own_host_and_a_scenario_without_a_host_runs_anywhere() -> None:
    cell = _cell()
    assert host_selected(cell, "linux-cpu")
    assert not host_selected(cell, "macos-m3")
    assert not host_selected(cell, None)
    smoke = next(s for s in load_scenarios() if s.host is None)
    assert host_selected(smoke, None)
    assert host_selected(smoke, "macos-m3")


def test_one_host_selects_only_its_own_cells() -> None:
    cells = _cells()
    assert sum(1 for s in cells if host_selected(s, "linux-cpu")) == 29
    assert sum(1 for s in cells if host_selected(s, None)) == 0
