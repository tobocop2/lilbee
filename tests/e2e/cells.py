"""Expands an engine-matrix scenario into the six paths of an engine cell, as ordinary steps.

Each key, label and wait text that only a real screen can confirm is a constant here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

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

HOST_ENV = "LILBEE_E2E_HOST"
SERVE_PORT = 18642
START_TIMEOUT = 90.0
PICK_TIMEOUT = 60.0
ENGINE_TIMEOUT = 300.0
ANSWER_TIMEOUT = 900.0
SYNC_TIMEOUT = 1800.0
QUIT_TIMEOUT = 30.0
TUI_READY = "Catalog"
FLEET_KEY = "C-g"
QUIT_KEY = "C-c"
MODEL_COMMAND = "/model"
MODEL_PICKER_TITLE = "Pick a chat model"
ENGINE_PICKER_TITLE = "Engine for this model"
ENGINE_USED_TEXT = "uses engine {engine}."
CHAT_QUESTION = "Add seventeen and twenty-five. Reply with digits only."
CHAT_ANSWER = "42"
# The rows of the engine picker after `auto`, in the order the engine registry lists them.
ENGINE_PICKER_ORDER = (
    "llama.cpp",
    "ik_llama.cpp",
    "mistral.rs",
    "tei",
    "mlx",
    "openvino",
    "lemonade",
    "ovms",
)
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
QUESTION = "How many ships did the Marlowe lighthouse keeper log?"
QUESTION_SOURCE = "lighthouse-log.pdf"


def host_selected(scenario: Scenario, host: str | None) -> bool:
    """True when a scenario runs on this host: one without a host runs anywhere."""
    return scenario.host is None or scenario.host == host


def _models(scenario: Scenario) -> dict[str, str]:
    """The model of each role of a cell, checked against the roles the recipe knows."""
    for role in REQUIRED_ROLES:
        if role not in scenario.engines or role not in scenario.models:
            raise ScenarioError(f"{scenario.id}: a cell needs an engine and a model for {role}")
    for role in scenario.engines:
        if role not in ROLE_FIELDS or role not in scenario.models:
            raise ScenarioError(f"{scenario.id}: role {role!r} has no model or is not a role")
    return {role: scenario.models[role] for role in scenario.engines}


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
    return Step(kind=StepKind.TUI, wait_for=TUI_READY, timeout=START_TIMEOUT)


def _quit() -> Step:
    return Step(kind=StepKind.TUI, keys=(QUIT_KEY,), exited=True, timeout=QUIT_TIMEOUT)


def _panel(scenario: Scenario) -> Step:
    """Open the fleet panel and wait until it names the engine of the first role."""
    rows = scenario.expect.get("panel", [])
    texts = tuple(dict.fromkeys(t for row in rows for t in (row["engine"], row["device"])))
    first = rows[0]["engine"] if rows else scenario.engines["chat"]
    return Step(
        kind=StepKind.TUI,
        keys=(FLEET_KEY,),
        wait_for=first,
        timeout=ENGINE_TIMEOUT,
        screen_contains=texts,
    )


def _start_and_check(scenario: Scenario) -> tuple[Step, ...]:
    return (_start(), _panel(scenario), _roles_step(scenario), _quit())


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


def _tui_pick(scenario: Scenario) -> CellPath:
    models = _models(scenario)
    chat_engine = scenario.engines["chat"]
    search = models["chat"].rsplit("/", maxsplit=1)[-1]
    downs = ("Down",) * (1 + ENGINE_PICKER_ORDER.index(chat_engine))
    steps = [
        _start(),
        Step(
            kind=StepKind.TUI,
            keys=(f"literal:{MODEL_COMMAND}", "Enter"),
            wait_for=MODEL_PICKER_TITLE,
            timeout=PICK_TIMEOUT,
        ),
        Step(kind=StepKind.TUI, keys=(f"literal:{search}",), screen_contains=(search,)),
        Step(
            kind=StepKind.TUI, keys=("Enter",), wait_for=ENGINE_PICKER_TITLE, timeout=PICK_TIMEOUT
        ),
        Step(kind=StepKind.TUI, keys=(*downs, "Enter"), timeout=ENGINE_TIMEOUT),
    ]
    for role, model in models.items():
        if role == "chat":
            continue
        command = f"literal:/engine use {role} {model} {scenario.engines[role]} --yes"
        steps.append(
            Step(
                kind=StepKind.TUI,
                keys=(command, "Enter"),
                wait_for=ENGINE_USED_TEXT.format(engine=scenario.engines[role]),
                timeout=ENGINE_TIMEOUT,
            )
        )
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
    setup = Setup(config=_model_config(scenario, tuple(r for r in ROLE_FIELDS if r != "chat")))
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
