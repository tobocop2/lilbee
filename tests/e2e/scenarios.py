"""Loads and checks the scenario files and the waiver file of the end-to-end harness."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cache
from pathlib import Path, PureWindowsPath
from typing import Any

import typer.main
from textual import events
from textual._xterm_parser import XTermParser
from typer.core import TyperGroup

from tests.e2e.inventory import Kind, surface_id
from tests.e2e.scripted_chat import ChatMode
from tests.e2e.terminal import LITERAL_PREFIX, StepFailure, key_bytes

HERE = Path(__file__).parent
SCENARIO_DIR = HERE / "scenarios"
WAIVER_FILE = HERE / "waivers.toml"
CORPUS_DIR = HERE / "fixtures" / "corpus"
FIXTURE_DIR = HERE / "fixtures" / "data"
ISSUE_REF = re.compile(r"#[1-9]\d*")
ENGINE_CELL_RECIPE = "engine-cell"
RECIPES = frozenset({ENGINE_CELL_RECIPE})
SETUP_KEYS = frozenset({"data", "config", "env", "files", "chat", "hub", "broken_model"})
SCENARIO_KEYS = frozenset(
    {
        "id",
        "title",
        "frame",
        "host",
        "device",
        "engines",
        "models",
        "expect",
        "covers",
        "setup",
        "steps",
        "recipe",
    }
)
CLI_STEP_KEYS = frozenset(
    {"kind", "argv", "stdin", "stdin_until", "json", "timeout", "expect", "watch"}
)
WATCH_KEYS = frozenset({"argv", "contains"})
TUI_STEP_KEYS = frozenset(
    {
        "kind",
        "name",
        "argv",
        "keys",
        "wait_for",
        "first_card",
        "wait_gone",
        "until_gone",
        "no_effect",
        "timeout",
        "size",
        "expect",
        "known_gap",
    }
)
SERVE_STEP_KEYS = frozenset({"kind", "port", "timeout", "args", "expect"})
SERVE_EXPECT_KEYS = frozenset({"log_contains"})
WRITE_STEP_KEYS = frozenset({"kind", "path", "text"})
HTTP_STEP_KEYS = frozenset({"kind", "method", "route", "body", "timeout", "expect"})
CLI_EXPECT_KEYS = frozenset(
    {"rc", "stdout_contains", "stdout_not_contains", "stderr_contains", "json", "roles", "files"}
)
FILE_CHECK_KEYS = frozenset({"path", "contains", "absent"})
TUI_EXPECT_KEYS = frozenset({"screen_contains", "screen_not_contains", "exited", "exit_rc"})
HTTP_EXPECT_KEYS = frozenset({"status", "json"})
JSON_CHECK_KEYS = frozenset({"path", "op", "value"})
ROLE_CHECK_KEYS = frozenset({"role", "engine", "model"})
DEFAULT_TIMEOUT = 30.0
CLI_TIMEOUT = 120.0
HTTP_METHODS = frozenset({"GET", "POST"})
DEFAULT_SIZE = (120, 40)
FRAMES = range(1, 11)
ROOT_OWNER = "lilbee"
# The name that Typer gives the source of an option that the command line set.
COMMAND_LINE_SOURCE = "COMMANDLINE"
TUI_KINDS = frozenset({Kind.TUI_SCREEN, Kind.TUI_SLASH, Kind.TUI_KEY})


class ScenarioError(ValueError):
    """A scenario or waiver file that breaks the schema."""


class StepKind(StrEnum):
    """What a step drives."""

    CLI = "cli"
    TUI = "tui"
    SERVE = "serve"
    HTTP = "http"
    WRITE = "write"


class HubSource(StrEnum):
    """Where the Hub requests of a scenario go."""

    RECORDED = "recorded"
    # The real Hub: a scenario that pulls model weights, which no recording holds.
    LIVE = "live"


class JsonOp(StrEnum):
    """How a JSON check compares the value at its path."""

    EQUALS = "eq"
    CONTAINS = "contains"
    EXISTS = "exists"
    FILLED = "filled"
    INCLUDES = "includes"


@dataclass(frozen=True)
class JsonCheck:
    """One check on a value inside the JSON a CLI step prints."""

    path: str
    op: JsonOp
    value: Any = None


@dataclass(frozen=True)
class RoleCheck:
    """The engine and model that `lilbee engine roles` must report for one role."""

    role: str
    engine: str
    model: str


@dataclass(frozen=True)
class FileCheck:
    """A file in the data folder after a CLI step: it holds the texts, or it is gone."""

    path: str
    contains: tuple[str, ...] = ()
    absent: bool = False


@dataclass(frozen=True)
class Watch:
    """A host command that runs again and again while a CLI step runs, and what it must show."""

    argv: tuple[str, ...]
    contains: tuple[str, ...]


@dataclass(frozen=True)
class Step:
    """One CLI call, one run of keys on the TUI, a server start, or one HTTP request."""

    kind: StepKind
    # The words after `lilbee`. A TUI step with argv runs that command in the terminal.
    argv: tuple[str, ...] = ()
    # Text that a CLI step writes to the standard input of the command, then closes it.
    stdin: str = ""
    # Keep stdin open after the text, until stdout shows this text; empty closes stdin at once.
    stdin_until: str = ""
    json: bool = False
    rc: int = 0
    stdout_contains: tuple[str, ...] = ()
    stdout_not_contains: tuple[str, ...] = ()
    stderr_contains: tuple[str, ...] = ()
    file_checks: tuple[FileCheck, ...] = ()
    json_checks: tuple[JsonCheck, ...] = ()
    role_checks: tuple[RoleCheck, ...] = ()
    # Seconds in which to repeat a CLI call until its checks hold; 0 runs it once.
    poll: float = 0.0
    # A host command to watch while the CLI command runs; the step fails unless it shows the texts.
    watch: Watch | None = None
    port: int = 0
    # Texts that the log of the server of a serve step must show.
    log_contains: tuple[str, ...] = ()
    # The file that a write step makes in the data folder, and its text.
    path: str = ""
    text: str = ""
    method: str = "GET"
    route: str = ""
    body: dict[str, Any] | None = None
    status: int = 200
    # What the step does, said in its failure.
    name: str = ""
    keys: tuple[str, ...] = ()
    wait_for: str = ""
    # The chip that the first model card must show while the cursor is on that card.
    first_card: str = ""
    # Send the keys only once `wait_for` is off the screen: an earlier notice holds the same text.
    wait_gone: bool = False
    # A text of the screen before the keys that the keys take away.
    until_gone: str = ""
    # Why the keys change no screen text, for a step that states no other evidence.
    no_effect: str = ""
    timeout: float = DEFAULT_TIMEOUT
    size: tuple[int, int] = DEFAULT_SIZE
    screen_contains: tuple[str, ...] = ()
    screen_not_contains: tuple[str, ...] = ()
    exited: bool = False
    # The exit status that the program of an exited step ends with; None leaves it unchecked.
    exit_rc: int | None = None
    # An open issue that this step shows: the step must fail until the issue is fixed.
    known_gap: str = ""


@dataclass(frozen=True)
class Setup:
    """The state a scenario starts from."""

    data: str = "clean"
    config: dict[str, Any] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    files: tuple[str, ...] = ()
    # Start the scripted chat server and point the chat model at it.
    chat: ChatMode | None = None
    hub: HubSource = HubSource.RECORDED
    # The repository whose model files the engine refuses; it needs the recorded Hub, and an
    # engine: the install's own, or for a source install the one LILBEE_LLAMA_SERVER_PATH names.
    broken_model: str = ""


@dataclass(frozen=True)
class Scenario:
    """One end-to-end scenario: steps to drive, or a named recipe."""

    id: str
    source: Path
    title: str = ""
    frame: int | None = None
    host: str | None = None
    device: str | None = None
    engines: dict[str, str] = field(default_factory=dict)
    models: dict[str, str] = field(default_factory=dict)
    expect: dict[str, Any] = field(default_factory=dict)
    declared_covers: tuple[str, ...] = ()
    setup: Setup = field(default_factory=Setup)
    steps: tuple[Step, ...] = ()
    recipe: str | None = None

    @property
    def covers(self) -> frozenset[str]:
        """The declared surfaces, plus one engine surface for each engine the scenario runs."""
        engines = {surface_id(Kind.ENGINE, name) for name in self.engines.values()}
        return frozenset(self.declared_covers) | engines


@dataclass(frozen=True)
class Waiver:
    """A surface that has no scenario yet, with the reason; the id is matched whole."""

    surface: str
    issue: str | None = None
    ruling: str | None = None

    def matches(self, surface: str) -> bool:
        """True when the waiver names this surface id."""
        return surface == self.surface


def _reject_unknown(table: dict[str, Any], allowed: frozenset[str], where: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ScenarioError(f"{where}: unknown key {unknown[0]!r}")


def _strings(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ScenarioError(f"{where}: must be a list of strings")
    return tuple(value)


def _inside_path(raw: dict[str, Any], where: str) -> str:
    path = str(raw.get("path", ""))
    # PureWindowsPath reads "/" and "\" alike on every OS; its anchor is a drive or a root.
    windows_path = PureWindowsPath(path)
    if not path or windows_path.anchor or ".." in windows_path.parts:
        raise ScenarioError(f"{where}: path must be a relative path inside the data folder")
    return path


def _file_check(raw: dict[str, Any], where: str) -> FileCheck:
    _reject_unknown(raw, FILE_CHECK_KEYS, where)
    path = _inside_path(raw, where)
    contains = _strings(raw.get("contains", []), where)
    absent = bool(raw.get("absent", False))
    if absent and contains:
        raise ScenarioError(f"{where}: a file that must be absent cannot hold text")
    return FileCheck(path=path, contains=contains, absent=absent)


def _json_check(raw: dict[str, Any], where: str) -> JsonCheck:
    _reject_unknown(raw, JSON_CHECK_KEYS, where)
    try:
        op = JsonOp(raw["op"])
        path = str(raw["path"])
    except (KeyError, ValueError) as exc:
        raise ScenarioError(
            f"{where}: needs a path and an op of eq, contains, exists, filled or includes"
        ) from exc
    value = raw.get("value")
    if op is JsonOp.INCLUDES and not isinstance(value, dict):
        raise ScenarioError(f"{where}: includes needs a table of fields as its value")
    return JsonCheck(path=path, op=op, value=value)


def _role_check(raw: dict[str, Any], where: str) -> RoleCheck:
    _reject_unknown(raw, ROLE_CHECK_KEYS, where)
    try:
        return RoleCheck(role=str(raw["role"]), engine=str(raw["engine"]), model=str(raw["model"]))
    except KeyError as exc:
        raise ScenarioError(f"{where}: needs a role, an engine and a model") from exc


def _size(raw: Any, where: str) -> tuple[int, int]:
    if not (isinstance(raw, list) and len(raw) == 2 and all(isinstance(n, int) for n in raw)):
        raise ScenarioError(f"{where}: size must be [columns, rows]")
    return (raw[0], raw[1])


def _watch(raw: Any, where: str) -> Watch | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ScenarioError(f"{where}: watch must be a table")
    _reject_unknown(raw, WATCH_KEYS, f"{where}.watch")
    argv = _strings(raw.get("argv", []), f"{where}.watch.argv")
    contains = _strings(raw.get("contains", []), f"{where}.watch.contains")
    if not argv or not contains:
        raise ScenarioError(f"{where}: a watch needs argv and contains")
    return Watch(argv=argv, contains=contains)


def _cli_step(raw: dict[str, Any], where: str) -> Step:
    _reject_unknown(raw, CLI_STEP_KEYS, where)
    expect = raw.get("expect", {})
    _reject_unknown(expect, CLI_EXPECT_KEYS, f"{where}.expect")
    argv = _strings(raw.get("argv", []), f"{where}.argv")
    if not argv:
        raise ScenarioError(f"{where}: a cli step needs argv")
    if expect.get("roles") and not raw.get("json", False):
        raise ScenarioError(f"{where}: a roles check needs json = true")
    watch = _watch(raw.get("watch"), where)
    if watch and raw.get("stdin"):
        raise ScenarioError(f"{where}: a watched step takes no stdin")
    if raw.get("stdin_until") and not raw.get("stdin"):
        raise ScenarioError(f"{where}: stdin_until needs stdin")
    return Step(
        kind=StepKind.CLI,
        argv=argv,
        json=bool(raw.get("json", False)),
        rc=int(expect.get("rc", 0)),
        stdout_contains=_strings(expect.get("stdout_contains", []), f"{where}.expect"),
        stdout_not_contains=_strings(expect.get("stdout_not_contains", []), f"{where}.expect"),
        stderr_contains=_strings(expect.get("stderr_contains", []), f"{where}.expect"),
        file_checks=tuple(_file_check(c, f"{where}.expect.files") for c in expect.get("files", [])),
        json_checks=tuple(_json_check(c, f"{where}.expect.json") for c in expect.get("json", [])),
        role_checks=tuple(_role_check(r, f"{where}.expect.roles") for r in expect.get("roles", [])),
        stdin=str(raw.get("stdin", "")),
        stdin_until=str(raw.get("stdin_until", "")),
        timeout=float(raw.get("timeout", CLI_TIMEOUT)),
        watch=watch,
    )


def _tui_step(raw: dict[str, Any], where: str) -> Step:
    _reject_unknown(raw, TUI_STEP_KEYS, where)
    expect = raw.get("expect", {})
    _reject_unknown(expect, TUI_EXPECT_KEYS, f"{where}.expect")
    keys = _strings(raw.get("keys", []), f"{where}.keys")
    for key in keys:
        try:
            key_bytes(key)
        except StepFailure as exc:
            raise ScenarioError(f"{where}.keys: {exc}") from exc
    wait_for = str(raw.get("wait_for", ""))
    first_card = str(raw.get("first_card", ""))
    if not (keys or wait_for or first_card):
        raise ScenarioError(f"{where}: a tui step needs keys, wait_for or first_card")
    wait_gone = bool(raw.get("wait_gone", False))
    if wait_gone and not (keys and wait_for):
        raise ScenarioError(f"{where}: wait_gone needs keys and wait_for")
    until_gone = str(raw.get("until_gone", ""))
    if until_gone and not keys:
        raise ScenarioError(f"{where}: until_gone needs keys")
    exited = bool(expect.get("exited", False))
    no_effect = str(raw.get("no_effect", ""))
    if no_effect and (wait_for or until_gone or not keys or exited):
        raise ScenarioError(f"{where}: no_effect is for keys with no other evidence")
    if keys and not (exited or wait_for or until_gone or no_effect):
        raise ScenarioError(
            f"{where}: a step with keys needs wait_for, until_gone, no_effect or exited"
        )
    forbidden = _strings(expect.get("screen_not_contains", []), f"{where}.expect")
    if forbidden and len(keys) > 1:
        raise ScenarioError(
            f"{where}: a step with screen_not_contains sends one key or one typed text"
        )
    return Step(
        kind=StepKind.TUI,
        name=str(raw.get("name", "")),
        argv=_strings(raw.get("argv", []), f"{where}.argv"),
        keys=keys,
        wait_for=wait_for,
        first_card=first_card,
        wait_gone=wait_gone,
        until_gone=until_gone,
        no_effect=no_effect,
        timeout=float(raw.get("timeout", DEFAULT_TIMEOUT)),
        size=_size(raw["size"], where) if "size" in raw else DEFAULT_SIZE,
        screen_contains=_strings(expect.get("screen_contains", []), f"{where}.expect"),
        screen_not_contains=forbidden,
        exited=exited,
        exit_rc=int(expect["exit_rc"]) if "exit_rc" in expect else None,
        known_gap=str(raw.get("known_gap", "")),
    )


def _serve_step(raw: dict[str, Any], where: str) -> Step:
    _reject_unknown(raw, SERVE_STEP_KEYS, where)
    port = raw.get("port")
    if not isinstance(port, int) or isinstance(port, bool) or not 0 < port < 65536:
        raise ScenarioError(f"{where}: a serve step needs a port from 1 to 65535")
    args = _strings(raw.get("args", []), f"{where}.args")
    expect = raw.get("expect", {})
    _reject_unknown(expect, SERVE_EXPECT_KEYS, f"{where}.expect")
    return Step(
        kind=StepKind.SERVE,
        argv=("serve", "--port", str(port), *args),
        port=port,
        log_contains=_strings(expect.get("log_contains", []), f"{where}.expect"),
        timeout=float(raw.get("timeout", DEFAULT_TIMEOUT)),
    )


def _write_step(raw: dict[str, Any], where: str) -> Step:
    _reject_unknown(raw, WRITE_STEP_KEYS, where)
    return Step(kind=StepKind.WRITE, path=_inside_path(raw, where), text=str(raw.get("text", "")))


def _http_step(raw: dict[str, Any], where: str) -> Step:
    _reject_unknown(raw, HTTP_STEP_KEYS, where)
    expect = raw.get("expect", {})
    _reject_unknown(expect, HTTP_EXPECT_KEYS, f"{where}.expect")
    method = str(raw.get("method", "GET"))
    if method not in HTTP_METHODS:
        raise ScenarioError(f"{where}: method must be GET or POST")
    route = str(raw.get("route", ""))
    if not route.startswith("/"):
        raise ScenarioError(f"{where}: an http step needs a route that starts with /")
    body = raw.get("body")
    if body is not None and not isinstance(body, dict):
        raise ScenarioError(f"{where}: body must be a table")
    return Step(
        kind=StepKind.HTTP,
        method=method,
        route=route,
        body=body,
        status=int(expect.get("status", 200)),
        json_checks=tuple(_json_check(c, f"{where}.expect.json") for c in expect.get("json", [])),
        timeout=float(raw.get("timeout", DEFAULT_TIMEOUT)),
    )


_STEP_PARSERS: dict[StepKind, Callable[[dict[str, Any], str], Step]] = {
    StepKind.CLI: _cli_step,
    StepKind.TUI: _tui_step,
    StepKind.SERVE: _serve_step,
    StepKind.HTTP: _http_step,
    StepKind.WRITE: _write_step,
}


def _step(raw: dict[str, Any], where: str) -> Step:
    try:
        kind = StepKind(raw.get("kind"))
    except ValueError as exc:
        raise ScenarioError(f"{where}: kind must be cli, tui, serve, http or write") from exc
    return _STEP_PARSERS[kind](raw, where)


def _setup(raw: dict[str, Any], where: str) -> Setup:
    _reject_unknown(raw, SETUP_KEYS, where)
    data = str(raw.get("data", "clean"))
    if data != "clean" and not data.startswith("fixture:"):
        raise ScenarioError(f"{where}: data must be 'clean' or 'fixture:<name>'")
    files = _strings(raw.get("files", []), f"{where}.files")
    names = [*files, *([data.removeprefix("fixture:")] if data != "clean" else [])]
    for name in names:
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ScenarioError(f"{where}: {name!r} must be a file or folder name, not a path")
    try:
        chat = ChatMode(raw["chat"]) if "chat" in raw else None
    except ValueError as exc:
        raise ScenarioError(f"{where}: chat must be cited or uncited") from exc
    try:
        hub = HubSource(raw.get("hub", HubSource.RECORDED))
    except ValueError as exc:
        raise ScenarioError(f"{where}: hub must be recorded or live") from exc
    broken_model = str(raw.get("broken_model", ""))
    if broken_model and hub is HubSource.LIVE:
        raise ScenarioError(f"{where}: broken_model needs the recorded hub")
    return Setup(
        data=data,
        config=dict(raw.get("config", {})),
        env={str(k): str(v) for k, v in raw.get("env", {}).items()},
        files=files,
        chat=chat,
        hub=hub,
        broken_model=broken_model,
    )


def _has_words(argv: tuple[str, ...], words: list[str]) -> bool:
    """True when the command words appear one after the other among the non-flag arguments."""
    positional = [a for a in argv if not a.startswith("-")]
    size = len(words)
    return any(positional[i : i + size] == words for i in range(len(positional) - size + 1))


@cache
def app_command() -> Any:
    """The root command of the lilbee CLI, as Typer builds it."""
    from lilbee.cli import app

    return typer.main.get_command(app)


@cache
def given_options(argv: tuple[str, ...]) -> dict[str, frozenset[str]]:
    """The options that the command line of the argv sets, for each command of the CLI."""
    return options_given(app_command(), argv)


def options_given(command: Any, argv: tuple[str, ...]) -> dict[str, frozenset[str]]:
    """The options that Typer reads from the argv, for each command of the argv.

    Typer parses the argv with the parser that runs the CLI, without calling any command. The
    key is the command path (`lilbee` for the root); the value holds each spelling of each option
    that the argv gave to that command. A flag before the command words belongs to the root.
    """
    args = list(argv)
    name = ROOT_OWNER
    context: Any = None
    path: list[str] = []
    given: dict[str, frozenset[str]] = {}
    while True:
        # Typer's parser consumes the list it gets, so each call gets its own copy.
        context = command.make_context(name, list(args), parent=context, resilient_parsing=True)
        given[" ".join(path) or ROOT_OWNER] = frozenset(
            spelling
            for param in command.params
            if param.name and _from_command_line(context, param.name)
            for spelling in param.opts
        )
        if not isinstance(command, TyperGroup):
            return given
        _, rest, _ = command.make_parser(context).parse_args(args=list(args))
        if not rest:
            return given
        name, sub, args = command.resolve_command(context, rest)
        if sub is None:
            return given
        path.append(sub.name or name)
        command = sub


def _from_command_line(context: Any, name: str) -> bool:
    source = context.get_parameter_source(name)
    return source is not None and source.name == COMMAND_LINE_SOURCE


def _gives_option(argv: tuple[str, ...], owner: str, flag: str) -> bool:
    """True when the argv gives the flag to the command `owner`, as Typer parses it.

    The owner is the whole command: a step for `model list` does not give an option of `model`.
    """
    return flag in given_options(argv).get(owner, frozenset())


@cache
def _decoded_names(key: str) -> frozenset[str]:
    """The names that Textual's own decoder gives the key event that the bytes of `key` make."""
    parser = XTermParser()
    text = key_bytes(key).decode("utf-8")
    pressed = [e for e in (*parser.feed(text), *parser.feed("")) if isinstance(e, events.Key)]
    return frozenset(pressed[0].aliases) if len(pressed) == 1 else frozenset()


def _sends_key(step: Step, binding_key: str) -> bool:
    """True when a key of the step reaches the TUI as a press of the binding."""
    return any(binding_key in _decoded_names(key) for key in step.keys)


def _sends_slash_command(step: Step, name: str) -> bool:
    literals = (key for key in step.keys if key.startswith(LITERAL_PREFIX))
    typed = (key.removeprefix(LITERAL_PREFIX) for key in literals)
    return any(text == name or text.startswith(f"{name} ") for text in typed)


def _reads_effect(step: Step) -> bool:
    """True when a step checks a result that its call changed: a text, a file, a JSON field.

    The exit code alone, and a text that must be absent, can hold for a call that did nothing.
    """
    if step.kind is StepKind.CLI:
        return bool(
            step.stdout_contains
            or step.stderr_contains
            or step.json_checks
            or step.role_checks
            or step.file_checks
            or step.watch
        )
    if step.kind is StepKind.TUI:
        return bool(step.screen_contains or step.exited)
    if step.kind is StepKind.SERVE:
        return True  # the step fails unless the port of the server accepts a connection
    return bool(step.json_checks)


def _reads_screen(step: Step) -> bool:
    """True when a terminal step checks the screen text, not only the exit."""
    return bool(step.screen_contains)


def _drive_problem(cover: str, steps: tuple[Step, ...]) -> str | None:
    """Why no step drives the surface and reads its effect, or None when one does."""
    kind, _, rest = cover.partition(":")
    terminal = [s for s in steps if s.kind in {StepKind.CLI, StepKind.TUI}]
    argvs = [s.argv for s in terminal]
    if kind == Kind.CLI_OPTION:
        terminal = [*terminal, *(s for s in steps if s.kind is StepKind.SERVE)]
    if kind == Kind.CLI_COMMAND:
        starts_server = rest == "serve" and any(s.kind is StepKind.SERVE for s in steps)
        driven = starts_server or any(_has_words(argv, rest.split()) for argv in argvs)
        return None if driven else "no step drives it"
    if kind == Kind.CLI_OPTION:
        owner, _, flag = rest.rpartition(":")
        drivers = [s for s in terminal if _gives_option(s.argv, owner, flag)]
        if not drivers:
            return "no step drives it"
        return None if any(_reads_effect(s) for s in drivers) else "no step reads its effect"
    # A step with no_effect proves nothing about its keys.
    typing = [s for s in steps if s.kind is StepKind.TUI and s.keys and not s.no_effect]
    if kind == Kind.TUI_SLASH:
        typing = [s for s in typing if _sends_slash_command(s, rest)]
    elif kind == Kind.TUI_KEY:
        typing = [s for s in typing if _sends_key(s, rest.split(":")[-2])]
    if kind in TUI_KINDS:
        if not typing:
            return "no step drives it"
        reads = _reads_screen if kind == Kind.TUI_SCREEN else _reads_effect
        return None if any(reads(s) for s in typing) else "no step reads its effect"
    return None


def parse_scenario(raw: dict[str, Any], source: Path) -> Scenario:
    """Check one `[[scenario]]` table and build it."""
    scenario_id = raw.get("id")
    if not isinstance(scenario_id, str) or not scenario_id:
        raise ScenarioError(f"{source.name}: a scenario has no id")
    where = f"{source.name}:{scenario_id}"
    _reject_unknown(raw, SCENARIO_KEYS, where)
    steps = tuple(_step(s, f"{where}.steps[{i}]") for i, s in enumerate(raw.get("steps", [])))
    engines = dict(raw.get("engines", {}))
    recipe = raw.get("recipe", ENGINE_CELL_RECIPE if engines and not steps else None)
    if recipe is not None and recipe not in RECIPES:
        raise ScenarioError(f"{where}: unknown recipe {recipe!r}")
    if bool(steps) == (recipe is not None):
        raise ScenarioError(f"{where}: give steps or a recipe, one of the two")
    terminal = [step for step in steps if step.kind is StepKind.TUI]
    if any(step.argv for step in terminal[1:]):
        raise ScenarioError(f"{where}: only the first tui step may have argv")
    frame = raw.get("frame")
    if frame is not None and frame not in FRAMES:
        raise ScenarioError(f"{where}: frame must be 1 to 10")
    covers = _strings(raw.get("covers", []), f"{where}.covers")
    if not covers and not engines:
        raise ScenarioError(f"{where}: covers names no surface")
    for cover in covers:
        if problem := _drive_problem(cover, steps):
            raise ScenarioError(f"{where}: covers {cover!r}, but {problem}")
    return Scenario(
        id=scenario_id,
        source=source,
        title=str(raw.get("title", "")),
        frame=frame,
        host=raw.get("host"),
        device=raw.get("device"),
        engines=engines,
        models=dict(raw.get("models", {})),
        expect=dict(raw.get("expect", {})),
        declared_covers=covers,
        setup=_setup(raw.get("setup", {}), f"{where}.setup"),
        steps=steps,
        recipe=recipe,
    )


def load_scenarios(directory: Path = SCENARIO_DIR) -> list[Scenario]:
    """Every scenario in the `*.toml` files of a folder; ids are unique across files."""
    found: dict[str, Scenario] = {}
    for path in sorted(directory.glob("*.toml")):
        table = tomllib.loads(path.read_text(encoding="utf-8"))
        for raw in table.get("scenario", []):
            scenario = parse_scenario(raw, path)
            if scenario.id in found:
                other = found[scenario.id].source.name
                raise ScenarioError(f"{path.name}: id {scenario.id!r} is also in {other}")
            found[scenario.id] = scenario
    return list(found.values())


def load_waivers(path: Path = WAIVER_FILE) -> list[Waiver]:
    """Every waiver in the file; each names an issue number or a ruling file."""
    table = tomllib.loads(path.read_text(encoding="utf-8"))
    waivers: list[Waiver] = []
    for raw in table.get("waiver", []):
        _reject_unknown(raw, frozenset({"surface", "issue", "ruling"}), "waiver")
        surface = raw.get("surface")
        issue = raw.get("issue")
        ruling = raw.get("ruling")
        if not isinstance(surface, str) or not surface:
            raise ScenarioError("waiver: no surface")
        if (issue is None) == (ruling is None):
            raise ScenarioError(f"waiver {surface!r}: give an issue or a ruling, one of the two")
        if issue is not None and not ISSUE_REF.fullmatch(str(issue)):
            raise ScenarioError(f"waiver {surface!r}: issue {issue!r} is not like #123")
        if ruling is not None and not str(ruling).strip():
            raise ScenarioError(f"waiver {surface!r}: the ruling is empty")
        if surface in {w.surface for w in waivers}:
            raise ScenarioError(f"waiver {surface!r}: listed twice")
        waivers.append(Waiver(surface=surface, issue=issue, ruling=ruling))
    return waivers
