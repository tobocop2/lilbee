"""Expands an engine-matrix scenario into the five paths of an engine cell, as ordinary steps.

The terminal starts the TUI and sends the quit key; every model and engine choice comes from the
config file or the environment. Every check reads a stable fact of the product: `engine roles`
and `placement show`, each polled with a timeout. The one text that the terminal must show is the
prompt of the Chat screen, because the TUI exposes no other signal that it is ready for keys.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from lilbee.catalog.refs import ModelRef
from lilbee.catalog.types import ModelFormat
from lilbee.cli.tui import messages as msg
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from tests.e2e.engine_matrix import small_model_format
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
POLL_TIMEOUT = 300.0
ENGINE_TIMEOUT = 300.0
ANSWER_TIMEOUT = 900.0
SYNC_TIMEOUT = 1800.0
QUIT_TIMEOUT = 30.0
CELL_SIZE = (200, 50)
# The prompt of the Chat screen: the screen shows it once the chat model is installed and loads.
TUI_READY = msg.CHAT_INPUT_PLACEHOLDER_DEFAULT
QUIT_KEY = "C-c"
# Whether `placement show` lists a card for the device of a cell. The intel-igpu device is left
# out: no run has shown how the probe reports an integrated card.
DEVICE_HAS_GPU = {"cpu": False, "cuda": True, "metal": True, "vulkan": True}
ROLE_FIELDS = {
    "chat": "chat_model",
    "embed": "embedding_model",
    "rerank": "reranker_model",
    "vision": "vision_model",
}
REQUIRED_ROLES = ("chat", "embed", "rerank")


class CellPathName(StrEnum):
    """The five paths of the engine-cell recipe."""

    CONFIG_START = "config-start"
    ENV_START = "env-start"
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
    """The ref that names `repo` in the format `engine` loads; GGUF stays a bare repo.

    An engine that loads more than one format runs the format its table of small models holds
    for `repo`: mistral.rs embeds with a safetensors repo, which a bare ref cannot pull.
    """
    formats = ADAPTERS[EngineName(engine)].formats
    stored = small_model_format(engine, repo)
    if stored is ModelFormat.SAFETENSORS and stored in formats:
        return ModelRef(repo, "", stored).canonical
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


def _roles_step(scenario: Scenario, roles: tuple[str, ...] | None = None) -> Step:
    """Poll `engine roles` until each role runs the model and the engine of the cell."""
    models = _models(scenario)
    checks = tuple(
        RoleCheck(role=role, engine=scenario.engines[role], model=models[role])
        for role in (roles or tuple(models))
    )
    argv = ("--json", "engine", "roles")
    return Step(kind=StepKind.CLI, argv=argv, json=True, role_checks=checks, poll=POLL_TIMEOUT)


def _placement_step(scenario: Scenario) -> tuple[Step, ...]:
    """Poll `placement show` until the card list matches the device of the cell."""
    has_gpu = DEVICE_HAS_GPU.get(scenario.device or "")
    if has_gpu is None:
        return ()
    check = JsonCheck("gpus", JsonOp.FILLED) if has_gpu else JsonCheck("gpus", JsonOp.EQUALS, [])
    argv = ("--json", "placement", "show")
    step = Step(kind=StepKind.CLI, argv=argv, json=True, json_checks=(check,), poll=POLL_TIMEOUT)
    return (step,)


def _start() -> Step:
    return Step(kind=StepKind.TUI, wait_for=TUI_READY, timeout=START_TIMEOUT, size=CELL_SIZE)


def _quit() -> Step:
    return Step(kind=StepKind.TUI, keys=(QUIT_KEY,), exited=True, timeout=QUIT_TIMEOUT)


def _start_and_check(scenario: Scenario) -> tuple[Step, ...]:
    return (_start(), _roles_step(scenario), *_placement_step(scenario), _quit())


def _full_config(scenario: Scenario) -> dict[str, Any]:
    """The models of every role and the engine of each model."""
    return {
        **_model_config(scenario, tuple(ROLE_FIELDS)),
        "engine_choices": engine_choices(scenario),
    }


def _config_start(scenario: Scenario) -> CellPath:
    setup = Setup(config=_full_config(scenario))
    return CellPath(CellPathName.CONFIG_START, setup, _start_and_check(scenario))


def _model_env(scenario: Scenario) -> dict[str, str]:
    """The model of each role as an environment variable, the way a shell exports them."""
    return {
        f"LILBEE_{field.upper()}": value
        for field, value in _model_config(scenario, tuple(ROLE_FIELDS)).items()
    }


def _env_start(scenario: Scenario) -> CellPath:
    setup = Setup(env=_model_env(scenario), config={"engine_choices": engine_choices(scenario)})
    return CellPath(CellPathName.ENV_START, setup, _start_and_check(scenario))


def _restart(scenario: Scenario) -> CellPath:
    """Restart on the data folder of the start before it, with the same environment.

    A restart hands the app the shell it left: the data folder that start wrote and the
    variables its model fields came from. The roles poll reads what survived the restart.
    """
    return CellPath(
        CellPathName.RESTART,
        Setup(env=_model_env(scenario)),
        _start_and_check(scenario),
        continues=True,
    )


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
    """The five paths of an engine cell, in the order the recipe lists them."""
    return (
        _config_start(scenario),
        _env_start(scenario),
        _restart(scenario),
        _sync_answer(scenario),
        _ask_serve(scenario),
    )
