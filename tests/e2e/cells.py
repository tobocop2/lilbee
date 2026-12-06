"""Expands an engine-matrix scenario into the six paths of an engine cell, as ordinary steps.

Texts and rows that a screen shows come from the product's own source. Keys that only a real
screen can confirm are constants here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from lilbee.app import engine_service
from lilbee.catalog.refs import ModelRef
from lilbee.catalog.types import ModelFormat
from lilbee.cli.tui import messages as msg
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS, AUTO
from tests.e2e.scenarios import (
    JsonCheck,
    JsonOp,
    RoleCheck,
    Scenario,
    ScenarioError,
    Setup,
    Step,
    StepKind,
)

SERVE_PORT = 18642
START_TIMEOUT = 90.0
PICK_TIMEOUT = 60.0
ENGINE_TIMEOUT = 300.0
ANSWER_TIMEOUT = 900.0
SYNC_TIMEOUT = 1800.0
QUIT_TIMEOUT = 30.0
CELL_SIZE = (200, 50)
# The prompt of the Chat screen: the screen shows it once the chat model is installed and loads.
TUI_READY = msg.CHAT_INPUT_PLACEHOLDER_DEFAULT
FLEET_KEY = "C-g"
QUIT_KEY = "C-c"
# F6 puts the cursor on the first pill of the model bar; Enter on a pill opens its picker.
MODEL_BAR_KEYS = ("F6", "Enter")
SEARCH_KEY = "literal:/"
MODEL_PICKER_TITLE = msg.MODEL_PICKER_TITLE_CHAT
ENGINE_PICKER_TITLE = msg.MODEL_INFO_PICKER_TITLE
FLEET_TITLE = msg.FLEET_TITLE
CHAT_QUESTION = "Add seventeen and twenty-five. Reply with digits only."
CHAT_ANSWER = "42"
# The text of the fleet panel for the device of a cell. A card row starts with the name that the
# backend gives the card (a piece-3 hardware run confirms each name); a host with no card says so.
DEVICE_ROWS = {
    "cpu": msg.FLEET_NO_GPUS,
    "cuda": "CUDA0",
    "metal": "MTL0",
    "vulkan": "Vulkan0",
}
ROLE_FIELDS = {
    "chat": "chat_model",
    "embed": "embedding_model",
    "rerank": "reranker_model",
    "vision": "vision_model",
}
REQUIRED_ROLES = ("chat", "embed", "rerank")


class CellPathName(StrEnum):
    """The six paths of the engine-cell recipe."""

    CONFIG_START = "config-start"
    ENV_START = "env-start"
    TUI_PICK = "tui-pick"
    RESTART = "restart"
    SYNC_ANSWER = "sync-answer"
    ASK_SERVE = "ask-serve"


@dataclass(frozen=True)
class CellPath:
    """One path of a cell: where it starts and what it runs.

    `continues` runs the path on the data folder of the path before it.
    """

    name: CellPathName
    setup: Setup
    steps: tuple[Step, ...]
    continues: bool = False


@dataclass(frozen=True)
class CorpusFile:
    """A corpus file and a query that finds it."""

    name: str
    query: str


CORPUS = (
    CorpusFile("lighthouse-log.pdf", "Marlowe lighthouse keeper ships"),
    CorpusFile("orchard-ledger.docx", "Pellam orchard quince crates"),
    CorpusFile("heron-sign.png", "COPPER HERON"),
)
# A question that asks for a count goes to the structured-records route and cites no source.
QUESTION = "What does the log of the Marlowe lighthouse keeper say about ships?"
QUESTION_SOURCE = "lighthouse-log.pdf"


def model_ref(engine: str, repo: str) -> str:
    """The ref that names `repo` in the format `engine` loads; GGUF stays a bare repo."""
    formats = ADAPTERS[EngineName(engine)].formats
    if ModelFormat.GGUF in formats:
        return repo
    return ModelRef(repo, "", sorted(formats)[0]).canonical


@dataclass(frozen=True)
class Provision:
    """What a cell needs on the host before its paths run."""

    engines: tuple[str, ...]
    models: tuple[str, ...]


def provision_plan(scenario: Scenario) -> Provision:
    """The engines to install and the models to pull, each once, in the order of the roles.

    An engine that ships with lilbee needs no install.
    """
    engines = dict.fromkeys(
        engine for engine in scenario.engines.values() if not ADAPTERS[EngineName(engine)].bundled
    )
    return Provision(tuple(engines), tuple(dict.fromkeys(_models(scenario).values())))


def picker_engines(ref: str) -> list[str]:
    """The engines the engine picker lists for `ref` on this host, in row order after auto."""
    return [option.name for option in engine_service.engine_options(ref) if option.name != AUTO]


def _models(scenario: Scenario) -> dict[str, str]:
    """The model ref of each role of a cell, checked against the roles the recipe knows."""
    for role in REQUIRED_ROLES:
        if role not in scenario.engines or role not in scenario.models:
            raise ScenarioError(f"{scenario.id}: a cell needs an engine and a model for {role}")
    for role in scenario.engines:
        if role not in ROLE_FIELDS or role not in scenario.models:
            raise ScenarioError(f"{scenario.id}: role {role!r} has no model or is not a role")
    return {
        role: model_ref(engine, scenario.models[role]) for role, engine in scenario.engines.items()
    }


def engine_choices(scenario: Scenario) -> dict[str, str]:
    """The engine of each model, as the engine_choices setting holds it."""
    chosen: dict[str, str] = {}
    for role, model in _models(scenario).items():
        engine = scenario.engines[role]
        if chosen.setdefault(model, engine) != engine:
            raise ScenarioError(f"{scenario.id}: model {model} is asked to run on two engines")
    return chosen


def _model_config(scenario: Scenario, roles: tuple[str, ...]) -> dict[str, Any]:
    models = _models(scenario)
    return {ROLE_FIELDS[role]: models[role] for role in roles if role in models}


def _roles_step(scenario: Scenario) -> Step:
    checks = tuple(
        RoleCheck(role=role, engine=scenario.engines[role], model=model)
        for role, model in _models(scenario).items()
    )
    argv = ("--json", "engine", "roles")
    return Step(kind=StepKind.CLI, argv=argv, json=True, role_checks=checks)


def _start() -> Step:
    return Step(kind=StepKind.TUI, wait_for=TUI_READY, timeout=START_TIMEOUT, size=CELL_SIZE)


def _quit() -> Step:
    return Step(kind=StepKind.TUI, keys=(QUIT_KEY,), exited=True, timeout=QUIT_TIMEOUT)


def _panel(scenario: Scenario) -> tuple[Step, ...]:
    """Open the fleet drawer, then wait for the device row and check the engine names.

    The drawer shows "probing GPUs..." until the probe ends, and the model bar names the engines
    from the start, so the wait is for the device row. The drawer text shows an engine name, so
    llama.cpp and ik_llama.cpp look alike on it. The engine roles step that follows tells them
    apart.
    """
    engines = tuple(dict.fromkeys(scenario.engines.values()))
    device = DEVICE_ROWS.get(scenario.device or "")
    return (
        Step(kind=StepKind.TUI, keys=(FLEET_KEY,), wait_for=FLEET_TITLE, timeout=ENGINE_TIMEOUT),
        Step(
            kind=StepKind.TUI,
            wait_for=device or scenario.engines["chat"],
            timeout=ENGINE_TIMEOUT,
            screen_contains=engines,
        ),
    )


def _start_and_check(scenario: Scenario) -> tuple[Step, ...]:
    return (_start(), *_panel(scenario), _roles_step(scenario), _quit())


def _full_config(scenario: Scenario) -> dict[str, Any]:
    """The models of every role and the engine of each model."""
    return {
        **_model_config(scenario, tuple(ROLE_FIELDS)),
        "engine_choices": engine_choices(scenario),
    }


def _config_start(scenario: Scenario) -> CellPath:
    setup = Setup(config=_full_config(scenario))
    return CellPath(CellPathName.CONFIG_START, setup, _start_and_check(scenario))


def _env_start(scenario: Scenario) -> CellPath:
    env = {
        f"LILBEE_{field.upper()}": value
        for field, value in _model_config(scenario, tuple(ROLE_FIELDS)).items()
    }
    setup = Setup(env=env, config={"engine_choices": engine_choices(scenario)})
    return CellPath(CellPathName.ENV_START, setup, _start_and_check(scenario))


def _use_engine(scenario: Scenario, role: str) -> Step:
    """Save the engine of a role with the slash command; wait for the line that it prints."""
    model, engine = _models(scenario)[role], scenario.engines[role]
    return Step(
        kind=StepKind.TUI,
        keys=(f"literal:/engine use {role} {model} {engine} --yes", "Enter"),
        # The notice wraps in its toast, so the wait is for its first words, which name the role.
        wait_for=f"{role} model",
        timeout=ENGINE_TIMEOUT,
    )


def _pick_chat(scenario: Scenario) -> list[Step]:
    """Pick the chat model in the model picker, and its engine in the engine picker.

    The engine picker lists only the engines that load the format of the model, and it does not
    open for fewer than two. With fewer than two, Enter picks the model and the slash command
    saves the engine. With more, the engine of the cell must be one of the rows.
    """
    ref, engine = _models(scenario)["chat"], scenario.engines["chat"]
    search = scenario.models["chat"].rsplit("/", maxsplit=1)[-1]
    rows = picker_engines(ref)
    steps = [
        _start(),
        Step(
            kind=StepKind.TUI,
            keys=MODEL_BAR_KEYS,
            wait_for=MODEL_PICKER_TITLE,
            timeout=PICK_TIMEOUT,
        ),
        Step(kind=StepKind.TUI, keys=(SEARCH_KEY, f"literal:{search}"), screen_contains=(search,)),
    ]
    if len(rows) >= 2:
        if engine not in rows:
            raise ScenarioError(f"{scenario.id}: the engine picker for {ref} lists {rows}")
        downs = ("Down",) * (1 + rows.index(engine))
        steps += [
            Step(
                kind=StepKind.TUI,
                keys=("Enter",),
                wait_for=ENGINE_PICKER_TITLE,
                timeout=PICK_TIMEOUT,
            ),
            Step(
                kind=StepKind.TUI,
                keys=(*downs, "Enter"),
                # The notice "Model <file> uses engine <engine>." sits in a toast of about 60
                # columns, and it wraps at spaces. The engine name with its full stop is a
                # token that no wrap splits and no other text of the screen holds.
                wait_for=f"{engine}.",
                timeout=ENGINE_TIMEOUT,
            ),
        ]
    else:
        steps += [
            Step(kind=StepKind.TUI, keys=("Enter",), timeout=ENGINE_TIMEOUT),
            _use_engine(scenario, "chat"),
        ]
    return steps


def _tui_pick(scenario: Scenario) -> CellPath:
    steps = _pick_chat(scenario)
    steps += [_use_engine(scenario, role) for role in _models(scenario) if role != "chat"]
    steps += [
        Step(
            kind=StepKind.TUI,
            keys=(f"literal:{CHAT_QUESTION}", "Enter"),
            wait_for=CHAT_ANSWER,
            timeout=ANSWER_TIMEOUT,
        ),
        _roles_step(scenario),
        _quit(),
    ]
    # The chat model is set, so the app opens on the Chat screen; the picker then picks it again
    # with the engine of the cell. No engine is saved before the picker does.
    setup = Setup(config=_model_config(scenario, tuple(ROLE_FIELDS)))
    return CellPath(CellPathName.TUI_PICK, setup, tuple(steps))


def _restart(scenario: Scenario) -> CellPath:
    return CellPath(CellPathName.RESTART, Setup(), _start_and_check(scenario), continues=True)


def _corpus_setup(scenario: Scenario) -> Setup:
    return Setup(config=_full_config(scenario), files=tuple(f.name for f in CORPUS))


def _sync() -> Step:
    return Step(
        kind=StepKind.CLI,
        argv=("--json", "sync"),
        json=True,
        json_checks=(JsonCheck("command", JsonOp.EQUALS, "sync"),),
        timeout=SYNC_TIMEOUT,
    )


def _ask() -> Step:
    return Step(
        kind=StepKind.CLI,
        argv=("--json", "ask", QUESTION),
        json=True,
        json_checks=(
            JsonCheck("answer", JsonOp.FILLED),
            JsonCheck("sources", JsonOp.INCLUDES, {"source": QUESTION_SOURCE}),
            JsonCheck("cited_sources", JsonOp.EXISTS),
        ),
        timeout=ANSWER_TIMEOUT,
    )


def _sync_answer(scenario: Scenario) -> CellPath:
    searches = tuple(
        Step(
            kind=StepKind.CLI,
            argv=("--json", "search", file.query),
            json=True,
            json_checks=(JsonCheck("results", JsonOp.INCLUDES, {"source": file.name}),),
            timeout=ANSWER_TIMEOUT,
        )
        for file in CORPUS
    )
    return CellPath(CellPathName.SYNC_ANSWER, _corpus_setup(scenario), (_sync(), *searches, _ask()))


def _ask_serve(scenario: Scenario) -> CellPath:
    served = (
        Step(kind=StepKind.SERVE, port=SERVE_PORT, timeout=ENGINE_TIMEOUT),
        Step(
            kind=StepKind.HTTP,
            method="POST",
            route="/api/ask",
            body={"question": QUESTION},
            json_checks=(
                JsonCheck("answer", JsonOp.FILLED),
                JsonCheck("sources", JsonOp.INCLUDES, {"source": QUESTION_SOURCE}),
            ),
            timeout=ANSWER_TIMEOUT,
        ),
    )
    return CellPath(CellPathName.ASK_SERVE, _corpus_setup(scenario), (_sync(), _ask(), *served))


def expand(scenario: Scenario) -> tuple[CellPath, ...]:
    """The six paths of an engine cell, in the order the issue lists them."""
    return (
        _config_start(scenario),
        _env_start(scenario),
        _tui_pick(scenario),
        _restart(scenario),
        _sync_answer(scenario),
        _ask_serve(scenario),
    )
