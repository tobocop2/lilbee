"""The engine-cell recipe expands every matrix scenario into the six paths of the issue."""

from __future__ import annotations

import json
from dataclasses import replace
from fnmatch import fnmatchcase
from types import SimpleNamespace
from typing import Any

import pytest

from lilbee.app import engine_service
from lilbee.providers.fleet.engines import proof
from lilbee.providers.fleet.engines.base import EngineName
from tests.e2e import cells, picker_rows
from tests.e2e.cells import (
    CORPUS,
    QUESTION_SOURCE,
    SERVE_PORT,
    CellPathName,
    engine_choices,
    expand,
    model_ref,
)
from tests.e2e.engine_matrix import SERVED, build_cells, build_mixed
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


REAL_PICKER_ROWS = cells._picker_rows


@pytest.fixture(autouse=True)
def every_engine_loads_every_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The picker rows depend on the host that runs the test; give each cell a fixed listing."""
    _rows_are(monkeypatch, [e.value for e in EngineName])


def _rows_are(monkeypatch: pytest.MonkeyPatch, rows: list[str]) -> None:
    monkeypatch.setattr(cells, "_picker_rows", lambda ref: [(name, True) for name in rows])


def _cells() -> list[Scenario]:
    return [s for s in load_scenarios() if s.recipe]


def _cell() -> Scenario:
    return next(s for s in _cells() if s.id == "linux-cpu:ik_llama.cpp:cpu:chat")


def test_every_cell_of_the_matrix_expands_into_the_six_paths_in_order() -> None:
    cells = _cells()
    wanted = {c.id for c in build_cells(proof.coverage(), SERVED)}
    wanted |= {m.id for m in build_mixed(proof.coverage(), SERVED)}
    assert wanted
    assert {s.id for s in cells} == wanted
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
    assert kinds == [StepKind.TUI, StepKind.CLI, StepKind.CLI, StepKind.TUI]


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


def test_a_start_checks_the_cards_of_the_placement_json_by_polling() -> None:
    placement = expand(_cell())[0].steps[2]
    assert placement.argv == ("--json", "placement", "show")
    assert placement.poll > 0
    assert [(c.path, c.op, c.value) for c in placement.json_checks] == [("gpus", JsonOp.EQUALS, [])]


@pytest.mark.parametrize(
    ("scenario_id", "has_checks"),
    [
        ("linux-nvidia:llama.cpp:cuda:chat", True),
        ("macos-m3:mlx:metal:chat", True),
        ("linux-intel:openvino:intel-igpu:chat", False),
    ],
)
def test_the_card_check_follows_the_device_of_the_cell(scenario_id: str, has_checks: bool) -> None:
    scenario = next(s for s in _cells() if s.id == scenario_id)
    steps = expand(scenario)[0].steps
    placed = [s for s in steps if s.argv[-2:] == ("placement", "show")]
    assert bool(placed) is has_checks
    if placed:
        assert placed[0].json_checks[0].op is JsonOp.FILLED


def test_the_roles_step_polls_for_the_engine_and_model_of_each_role() -> None:
    scenario = _cell()
    roles = expand(scenario)[0].steps[1]
    assert roles.argv == ("--json", "engine", "roles")
    assert roles.poll > 0
    assert {(c.role, c.engine, c.model) for c in roles.role_checks} == {
        (role, scenario.engines[role], scenario.models[role]) for role in scenario.engines
    }


def test_no_path_reads_a_toast_a_title_or_a_notice_from_the_screen() -> None:
    waits = {
        step.wait_for
        for scenario in _cells()
        for path in expand(scenario)
        for step in path.steps
        if step.kind is StepKind.TUI and step.wait_for
    }
    assert waits == {cells.TUI_READY}
    assert not any(step.screen_contains for path in expand(_cell()) for step in path.steps)


def test_tui_pick_sets_the_chat_model_in_the_picker_and_the_rest_with_the_engine_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _rows_are(monkeypatch, ["llama.cpp", "ik_llama.cpp", "mistral.rs"])
    scenario = _cell()
    path = expand(scenario)[2]
    assert path.setup.config == {
        "chat_model": scenario.models["chat"],
        "embedding_model": scenario.models["embed"],
        "reranker_model": scenario.models["rerank"],
    }
    tui_keys = [step.keys for step in path.steps if step.kind is StepKind.TUI and step.keys]
    assert tui_keys == [
        ("F6", "Enter"),
        ("literal:/", "literal:Qwen3-1.7B-GGUF"),
        ("Enter",),
        # The picker lists llama.cpp first after auto, so ik_llama.cpp is the second Down.
        ("Down", "Down", "Enter"),
        ("C-c",),
    ]
    assert path.steps[0].wait_for == cells.TUI_READY
    saved = [step.argv for step in path.steps if step.argv[:3] == ("--json", "engine", "use")]
    assert saved == [
        ("--json", "engine", "use", "embed", scenario.models["embed"], "llama.cpp", "--yes"),
        ("--json", "engine", "use", "rerank", scenario.models["rerank"], "llama.cpp", "--yes"),
    ]
    assert path.steps[-1].argv == ("--json", "engine", "roles")
    assert path.steps[-1].poll > 0
    chat_poll = next(s for s in path.steps if s.argv == ("--json", "engine", "roles"))
    assert [(c.role, c.engine) for c in chat_poll.role_checks] == [("chat", "ik_llama.cpp")]


def test_the_down_count_follows_the_rows_the_picker_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    scenario = next(s for s in _cells() if s.id == "linux-intel:openvino:intel-igpu:chat")
    _rows_are(monkeypatch, ["llama.cpp", "ik_llama.cpp", "mistral.rs", "openvino"])
    keys = [s.keys for s in expand(scenario)[2].steps if "Down" in s.keys]
    assert keys == [("Down",) * 4 + ("Enter",)]


def test_the_down_count_skips_a_row_the_picker_cursor_cannot_stop_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [("llama.cpp", True), ("ik_llama.cpp", False), ("mistral.rs", True)]
    monkeypatch.setattr(cells, "_picker_rows", lambda ref: rows)
    scenario = next(s for s in _cells() if s.id == "macos-m3:mistral.rs:metal:chat")
    keys = [s.keys for s in expand(scenario)[2].steps if "Down" in s.keys]
    assert keys == [("Down", "Down", "Enter")]


def test_an_engine_the_picker_cursor_cannot_stop_on_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [("llama.cpp", True), ("ik_llama.cpp", False), ("mistral.rs", True)]
    monkeypatch.setattr(cells, "_picker_rows", lambda ref: rows)
    with pytest.raises(ScenarioError, match=r"the engine picker for .* stops on"):
        expand(_cell())


def test_a_format_with_one_engine_skips_the_engine_picker(monkeypatch: pytest.MonkeyPatch) -> None:
    scenario = next(s for s in _cells() if s.id == "macos-m3:mlx:metal:chat")
    _rows_are(monkeypatch, ["mlx"])
    steps = expand(scenario)[2].steps
    assert not [s for s in steps if "Down" in s.keys]
    chat = scenario.models["chat"]
    use = ("--json", "engine", "use", "chat", f"{chat}#mlx", "mlx", "--yes")
    assert use in [s.argv for s in steps]


def test_an_engine_the_picker_does_not_list_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _rows_are(monkeypatch, ["llama.cpp", "mistral.rs"])
    with pytest.raises(ScenarioError, match=r"the engine picker for .* lists"):
        expand(_cell())


@pytest.mark.parametrize(
    ("listed", "selectable", "picks"),
    [
        (["llama.cpp", "ik_llama.cpp"], ["llama.cpp", "ik_llama.cpp"], True),
        (["llama.cpp", "ik_llama.cpp"], ["llama.cpp"], False),
        (["llama.cpp", "mistral.rs"], ["llama.cpp", "mistral.rs"], False),
        (["mlx"], ["mlx"], True),
    ],
)
def test_a_host_picks_the_chat_engine_of_a_cell_the_picker_lets_it_stop_on(
    monkeypatch: pytest.MonkeyPatch, listed: list[str], selectable: list[str], picks: bool
) -> None:
    rows = [(name, name in selectable) for name in listed]
    monkeypatch.setattr(cells, "_picker_rows", lambda ref: rows)
    assert cells.host_picks_chat_engine(_cell()) is picks


def test_the_cells_a_host_expands_leave_out_an_engine_the_picker_will_not_stop_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cells, "_picker_rows", lambda ref: [("llama.cpp", True), ("ik_llama.cpp", False)]
    )
    found = list(cells.host_cells(_cells()))
    assert found
    assert {s.engines["chat"] for s in found} == {"llama.cpp"}
    assert _cell() not in found


def test_each_picker_is_read_once_per_call_and_once_per_chat_model_for_many_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads: list[str] = []

    def rows(ref: str) -> list[tuple[str, bool]]:
        reads.append(ref)
        return [("llama.cpp", True), ("ik_llama.cpp", True)]

    monkeypatch.setattr(cells, "_picker_rows", rows)
    assert cells.host_picks_chat_engine(_cell())
    assert len(reads) == 1
    reads.clear()
    expand(_cell())
    assert len(reads) == 1
    reads.clear()
    listed = list(cells.host_cells(_cells()))
    assert len(reads) == len(set(reads))
    assert len(listed) > len(reads) > 0


def test_a_model_ref_names_the_format_of_an_engine_that_loads_no_gguf() -> None:
    assert model_ref("llama.cpp", "org/Repo") == "org/Repo"
    assert model_ref("openvino", "org/Repo") == "org/Repo"
    assert model_ref("mlx", "org/Repo") == "org/Repo#mlx"
    assert model_ref("ovms", "org/Repo") == "org/Repo#openvino"


@pytest.mark.parametrize(
    ("repo", "ref"),
    [
        ("Qwen/Qwen3-1.7B-GGUF", "Qwen/Qwen3-1.7B-GGUF"),
        ("Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-0.6B#safetensors"),
        ("HuggingFaceTB/SmolVLM-256M-Instruct", "HuggingFaceTB/SmolVLM-256M-Instruct#safetensors"),
    ],
)
def test_mistral_rs_pulls_the_safetensors_repos_of_its_table_with_their_format(
    repo: str, ref: str
) -> None:
    assert model_ref("mistral.rs", repo) == ref


def test_the_picker_rows_script_prints_the_engines_the_product_lists_after_auto(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    no_build = engine_service.EngineOption(
        "ik_llama.cpp", installed=False, route=engine_service.InstallRoute.NO_PACK
    )
    listing = [engine_service.EngineOption("auto"), engine_service.EngineOption("llama.cpp")]
    monkeypatch.setattr(engine_service, "engine_options", lambda ref: [*listing, no_build])
    picker_rows.main("org/Repo")
    assert json.loads(capsys.readouterr().out) == [["llama.cpp", True], ["ik_llama.cpp", False]]


def test_the_rows_come_from_a_fresh_interpreter_that_runs_the_script() -> None:
    rows = REAL_PICKER_ROWS("org/Repo-GGUF")
    assert rows
    assert all(isinstance(name, str) and isinstance(flag, bool) for name, flag in rows)
    assert len({name for name, _ in rows}) == len(rows)


def test_the_fresh_interpreter_gets_no_coverage_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, str] = {}

    def run(argv: list[str], **kwargs: Any) -> SimpleNamespace:
        seen.update(kwargs["env"])
        return SimpleNamespace(stdout="[]")

    monkeypatch.setenv("COV_CORE_SOURCE", "x")
    monkeypatch.setenv("KEEP_ME", "1")
    monkeypatch.setattr(cells.subprocess, "run", run)
    assert REAL_PICKER_ROWS("org/Repo") == []
    assert seen["KEEP_ME"] == "1"
    assert not [key for key in seen if key.startswith("COV_CORE")]


def test_a_cell_installs_each_engine_that_does_not_ship_with_lilbee_and_pulls_each_model() -> None:
    plan = cells.provision_plan(_cell())
    assert plan.engines == ("ik_llama.cpp",)
    scenario = _cell()
    assert plan.models == tuple(dict.fromkeys(scenario.models.values()))
    mixed = next(s for s in _cells() if s.id.endswith("chat=llama.cpp+embed=tei+rerank=llama.cpp"))
    assert cells.provision_plan(mixed).engines == ("tei",)
    ovms = next(s for s in _cells() if s.id == "linux-cpu:ovms:cpu:chat")
    assert cells.provision_plan(ovms).models[0].endswith("#openvino")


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
        refs = {model_ref(e, scenario.models[r]) for r, e in scenario.engines.items()}
        assert set(engine_choices(scenario)) == refs


def test_the_host_prefix_of_the_scenario_id_selects_one_host() -> None:
    chosen = [s for s in _cells() if fnmatchcase(s.id, "linux-cpu:*")]
    assert chosen
    assert {s.host for s in chosen} == {"linux-cpu"}
