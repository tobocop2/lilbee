"""Expands an engine-matrix scenario into the six paths of an engine cell, as ordinary steps.

The terminal carries keys only: the start of the TUI and the keys of the model picker. Every
check reads a stable fact of the product: `engine roles`, `engine use` and `placement show`, each
polled with a timeout. The one text that the terminal must show is the prompt of the Chat screen,
because the TUI exposes no other signal that it is ready for keys.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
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

REPO_ROOT = Path(__file__).resolve().parents[2]
ROWS_TIMEOUT = 120.0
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
# F6 puts the cursor on the first pill of the model bar; Enter on a pill opens its picker.
MODEL_BAR_KEYS = ("F6", "Enter")
SEARCH_KEY = "literal:/"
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


def _picker_rows(ref: str) -> list[tuple[str, bool]]:
    """The name and selectable flag of each engine row the picker lists for `ref`, after auto.

    A fresh interpreter reads them: the test process runs with a fake host and data folder,
    which list other engines than the product lists on the real host. The coverage variables
    stay out of its environment: it would write statement data that cannot combine with ours.
    """
    env = {key: value for key, value in os.environ.items() if not key.startswith("COV_CORE")}
    done = subprocess.run(
        [sys.executable, "-m", "tests.e2e.picker_rows", ref],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        encoding="utf-8",
        check=True,
        timeout=ROWS_TIMEOUT,
    )
    return [(name, selectable) for name, selectable in json.loads(done.stdout)]


def _stops(rows: list[tuple[str, bool]]) -> list[str]:
    """The engines the picker cursor stops on, in row order; a disabled row is skipped."""
    return [name for name, selectable in rows if selectable]


def _lets_pick(engine: str, rows: list[tuple[str, bool]]) -> bool:
    """True when a picker with `rows` lets a user pick `engine`.

    A host with no pack of the engine lists its row, and the cursor does not stop on it.
    """
    return len(rows) < 2 or engine in _stops(rows)


def host_picks_chat_engine(scenario: Scenario) -> bool:
    """True when the engine picker of this host lets a user pick the chat engine of the cell."""
    rows = _picker_rows(_models(scenario)["chat"])
    return _lets_pick(scenario.engines["chat"], rows)


def host_cells(scenarios: Iterable[Scenario]) -> Iterator[Scenario]:
    """The cells whose chat engine the picker of this host lets a user pick, in matrix order.

    Each chat model is read from the picker once, however many cells share it.
    """
    read: dict[str, list[tuple[str, bool]]] = {}
    for scenario in scenarios:
        if not scenario.recipe:
            continue
        ref = _models(scenario)["chat"]
        if ref not in read:
            read[ref] = _picker_rows(ref)
        if _lets_pick(scenario.engines["chat"], read[ref]):
            yield scenario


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


def _env_start(scenario: Scenario) -> CellPath:
    env = {
        f"LILBEE_{field.upper()}": value
        for field, value in _model_config(scenario, tuple(ROLE_FIELDS)).items()
    }
    setup = Setup(env=env, config={"engine_choices": engine_choices(scenario)})
    return CellPath(CellPathName.ENV_START, setup, _start_and_check(scenario))


def _use_engine(scenario: Scenario, role: str) -> Step:
    """Save the engine of a role with `engine use`; the JSON it prints names the engine."""
    model, engine = _models(scenario)[role], scenario.engines[role]
    return Step(
        kind=StepKind.CLI,
        argv=("--json", "engine", "use", role, model, engine, "--yes"),
        json=True,
        json_checks=(JsonCheck("engine", JsonOp.EQUALS, engine),),
        timeout=ENGINE_TIMEOUT,
    )


def _keys(*keys: str) -> Step:
    """Send keys to the TUI and let the screen settle; nothing reads the screen."""
    return Step(kind=StepKind.TUI, keys=keys, timeout=ENGINE_TIMEOUT)


def _pick_chat(scenario: Scenario) -> list[Step]:
    """Pick the chat model in the model picker, and its engine in the engine picker.

    The keys are the only thing that the terminal proves. The engine picker lists only the
    engines that load the format of the model, and it does not open for fewer than two. With
    fewer than two, Enter picks the model and `engine use` saves the engine. With more, the
    engine of the cell must be a row that the cursor stops on: Down skips a row that is not
    installed and has no download. The roles poll that follows reads the result.
    """
    ref, engine = _models(scenario)["chat"], scenario.engines["chat"]
    search = scenario.models["chat"].rsplit("/", maxsplit=1)[-1]
    steps = [
        _start(),
        _keys(*MODEL_BAR_KEYS),
        _keys(SEARCH_KEY, f"literal:{search}"),
        _keys("Enter"),
    ]
    rows = _picker_rows(ref)
    opens = len(rows) >= 2
    if opens:
        stops = _stops(rows)
        if not _lets_pick(engine, rows):
            raise ScenarioError(
                f"{scenario.id}: the engine picker for {ref} lists {[name for name, _ in rows]} "
                f"and stops on {stops}"
            )
        downs = ("Down",) * (1 + stops.index(engine))
        steps.append(_keys(*downs, "Enter"))
    steps.append(_roles_step(scenario, ("chat",)))
    steps.append(_quit())
    if not opens:
        steps.append(_use_engine(scenario, "chat"))
    return steps


def _tui_pick(scenario: Scenario) -> CellPath:
    steps = _pick_chat(scenario)
    steps += [_use_engine(scenario, role) for role in _models(scenario) if role != "chat"]
    steps.append(_roles_step(scenario))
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
