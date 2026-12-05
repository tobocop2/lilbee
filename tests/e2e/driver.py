"""Runs end-to-end scenarios on an installed lilbee: the CLI by subprocess, the TUI over tmux."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import libtmux

from tests.e2e.scenarios import (
    ENGINE_CELL_RECIPE,
    JsonCheck,
    JsonOp,
    Scenario,
    Step,
    StepKind,
)

CLI_TIMEOUT = 120.0
KEY_PAUSE = 0.2
POLL_PAUSE = 0.25
SETTLE_PAUSE = 0.5
LITERAL_PREFIX = "literal:"
DATA_ENV = "LILBEE_DATA"
TUI_TERM = "xterm-256color"
NO_COLOR = "NO_COLOR"
TUI_ENV_KEYS = (
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "HF_HOME",
)
SESSION = "e2e"
RAW_REPR = re.compile(r"<[\w.]+ object at ")
GUARDS = {
    "the word None": re.compile(r"\bNone\b"),
    "a traceback": re.compile(r"Traceback"),
    "a raw object repr": RAW_REPR,
}


class Target(StrEnum):
    """Which build of lilbee a run drives."""

    SOURCE = "source"
    FROZEN = "frozen"


class StepFailure(AssertionError):
    """A step whose result broke an expectation; the message names the evidence folder."""


class NotSupportedYet(StepFailure):
    """A scenario that uses a setup key or recipe the driver does not run yet."""


@dataclass(frozen=True)
class Install:
    """The lilbee executable under test."""

    target: Target
    executable: Path

    @classmethod
    def source(cls) -> Install:
        """The entry point of the virtual environment that runs this process."""
        return cls(Target.SOURCE, Path(sys.executable).parent / "lilbee")

    @classmethod
    def frozen(cls, executable: Path) -> Install:
        """A release executable."""
        return cls(Target.FROZEN, executable)


@dataclass(frozen=True)
class CliResult:
    """What one CLI call printed and returned."""

    rc: int
    stdout: str
    stderr: str
    parsed: Any = None


class Cli:
    """Runs lilbee commands as subprocesses on one data folder."""

    def __init__(self, install: Install, data: Path, env: dict[str, str]) -> None:
        self._install = install
        self._env = {**process_env(data), **env}

    def run(self, argv: tuple[str, ...], *, json_output: bool = False) -> CliResult:
        """Run one command; parse stdout as JSON when `json_output` is set."""
        done = subprocess.run(
            [str(self._install.executable), *argv],
            env=self._env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=CLI_TIMEOUT,
            check=False,
            stdin=subprocess.DEVNULL,
        )
        parsed = None
        if json_output:
            try:
                parsed = json.loads(done.stdout)
            except json.JSONDecodeError:
                parsed = None
        return CliResult(done.returncode, done.stdout, done.stderr, parsed)


def process_env(data: Path) -> dict[str, str]:
    """The environment of a CLI process: the parent's, with the data folder.

    NO_COLOR stays unset: the TUI crashes at start with it (#2084).
    """
    kept = {key: value for key, value in os.environ.items() if key != NO_COLOR}
    return {**kept, DATA_ENV: str(data)}


def tui_env(data: Path) -> dict[str, str]:
    """The environment of the TUI: only the variables it needs, never NO_COLOR."""
    kept = {key: os.environ[key] for key in TUI_ENV_KEYS if key in os.environ}
    return {**kept, DATA_ENV: str(data), "TERM": TUI_TERM}


class Tui:
    """One lilbee TUI in a private tmux server, read through its screen text."""

    def __init__(self, install: Install, data: Path, env: dict[str, str], name: str) -> None:
        self._install = install
        merged = {**tui_env(data), **env}
        self._env = {key: value for key, value in merged.items() if key != NO_COLOR}
        self._server = libtmux.Server(socket_name=f"lilbee-e2e-{name}-{uuid.uuid4().hex[:12]}")
        self._pane: libtmux.Pane | None = None

    def start(self, size: tuple[int, int]) -> None:
        """Open the TUI in a new session of the given columns and rows."""
        assigns = [f"{key}={value}" for key, value in self._env.items()]
        # `env -i` drops what the tmux server inherited from this process, so the allowlist
        # in `self._env` is the whole environment of the pane (NO_COLOR crashes the TUI, #2084).
        command = shlex.join(["env", "-i", *assigns, str(self._install.executable)])
        session = self._server.new_session(
            session_name=SESSION,
            window_command=command,
            x=size[0],
            y=size[1],
            kill_session=True,
            attach=False,
        )
        self._pane = session.active_window.active_pane

    @property
    def pane(self) -> libtmux.Pane:
        """The pane that runs the TUI."""
        if self._pane is None:
            raise StepFailure("the TUI is not started")
        return self._pane

    def send(self, keys: tuple[str, ...]) -> None:
        """Send tmux key names; a `literal:` entry sends its text as typed characters."""
        for key in keys:
            if key.startswith(LITERAL_PREFIX):
                self.pane.send_keys(key[len(LITERAL_PREFIX) :], enter=False, literal=True)
            else:
                self.pane.send_keys(key, enter=False)
            time.sleep(KEY_PAUSE)

    def screen(self) -> str:
        """The text of the screen now."""
        return "\n".join(self.pane.capture_pane())

    def settled_screen(self, timeout: float) -> str:
        """The screen once two captures half a second apart are equal."""
        deadline = time.monotonic() + timeout
        last = self.screen()
        while time.monotonic() < deadline:
            time.sleep(SETTLE_PAUSE)
            current = self.screen()
            if current == last:
                return current
            last = current
        raise StepFailure(f"the screen did not settle within {timeout:g} s:\n{last}")

    def wait_for(self, text: str, timeout: float) -> str:
        """The settled screen once it holds `text`."""
        deadline = time.monotonic() + timeout
        screen = self.screen()
        while text not in screen:
            if time.monotonic() >= deadline:
                raise StepFailure(f"{text!r} is not on the screen after {timeout:g} s:\n{screen}")
            time.sleep(POLL_PAUSE)
            screen = self.screen()
        return self.settled_screen(max(deadline - time.monotonic(), 2 * SETTLE_PAUSE))

    def has_exited(self, timeout: float) -> bool:
        """True once the session has ended, within the timeout."""
        deadline = time.monotonic() + timeout
        while self._server.has_session(SESSION):
            if time.monotonic() >= deadline:
                return False
            time.sleep(POLL_PAUSE)
        return True

    def quit(self) -> None:
        """Stop the tmux server and the TUI in it."""
        if self._server.is_alive():
            self._server.kill()


def guard_violations(screen: str) -> list[str]:
    """The global guards that a screen breaks."""
    return [f"the screen shows {name}" for name, found in GUARDS.items() if found.search(screen)]


def _lookup(document: Any, path: str) -> Any:
    """The value at a dotted path of keys and list indexes."""
    value = document
    for part in path.split("."):
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def json_problem(document: Any, check: JsonCheck) -> str | None:
    """Why a JSON check fails, or None when it holds."""
    try:
        value = _lookup(document, check.path)
    except (KeyError, IndexError, ValueError, TypeError):
        return f"json path {check.path} is missing"
    if check.op is JsonOp.EXISTS:
        return None
    if check.op is JsonOp.EQUALS:
        wrong = f"json {check.path} is {value!r}, not {check.value!r}"
        return None if value == check.value else wrong
    missing = f"json {check.path} does not contain {check.value!r}"
    return None if check.value in value else missing


def cli_problems(step: Step, result: CliResult) -> list[str]:
    """What a CLI result gets wrong against the step's expectations."""
    problems: list[str] = []
    if result.rc != step.rc:
        problems.append(f"rc is {result.rc}, expected {step.rc}")
    problems += [f"stdout lacks {t!r}" for t in step.stdout_contains if t not in result.stdout]
    problems += [f"stdout holds {t!r}" for t in step.stdout_not_contains if t in result.stdout]
    if step.json:
        if result.parsed is None:
            problems.append("stdout is not JSON")
        else:
            problems += [p for c in step.json_checks if (p := json_problem(result.parsed, c))]
    return problems


def screen_problems(step: Step, screen: str) -> list[str]:
    """What a TUI screen gets wrong against the step's expectations and the global guards."""
    problems = guard_violations(screen)
    problems += [f"screen lacks {t!r}" for t in step.screen_contains if t not in screen]
    problems += [f"screen holds {t!r}" for t in step.screen_not_contains if t in screen]
    return problems


class Run:
    """The state of one scenario run: data folder, evidence folder, and the TUI once started."""

    def __init__(self, scenario: Scenario, install: Install, out: Path) -> None:
        self.scenario = scenario
        self.install = install
        self.evidence = out / re.sub(r"[^\w.-]", "_", scenario.id)
        self.evidence.mkdir(parents=True, exist_ok=True)
        self.data = Path(tempfile.mkdtemp(prefix="lilbee-e2e-"))
        self.cli = Cli(install, self.data, scenario.setup.env)
        self.tui = Tui(install, self.data, scenario.setup.env, name=self.evidence.name)
        self.tui_started = False

    def fail(self, index: int, problems: list[str]) -> StepFailure:
        """A failure that names the step, the problems and the evidence folder."""
        head = f"{self.scenario.id} step {index}: {'; '.join(problems)}"
        return StepFailure(f"{head} (evidence: {self.evidence})")

    def write(self, index: int, name: str, text: str) -> None:
        """Keep one piece of evidence for a step."""
        (self.evidence / f"{index}.{name}").write_text(text, encoding="utf-8")

    def cli_step(self, index: int, step: Step) -> None:
        """Run a CLI step and check it."""
        self.write(index, "cmd", shlex.join([str(self.install.executable), *step.argv]))
        result = self.cli.run(step.argv, json_output=step.json)
        self.write(index, "stdout", result.stdout)
        self.write(index, "stderr", result.stderr)
        problems = cli_problems(step, result)
        self.write(index, "result.json", json.dumps({"rc": result.rc, "problems": problems}))
        if problems:
            raise self.fail(index, problems)

    def tui_step(self, index: int, step: Step) -> None:
        """Run a TUI step: send keys, wait, and check the settled screen."""
        if not self.tui_started:
            self.tui.start(step.size)
            self.tui_started = True
        self.write(index, "cmd", " ".join(step.keys))
        self.tui.send(step.keys)
        if step.exited:
            gone = self.tui.has_exited(step.timeout)
            self.write(index, "result.json", json.dumps({"exited": gone}))
            if not gone:
                raise self.fail(index, [f"the TUI is still running after {step.timeout:g} s"])
            return
        try:
            screen = (
                self.tui.wait_for(step.wait_for, step.timeout)
                if step.wait_for
                else self.tui.settled_screen(step.timeout)
            )
        except StepFailure as exc:
            self.write(index, "screen.txt", str(exc))
            raise self.fail(index, [str(exc).splitlines()[0]]) from exc
        self.write(index, "screen.txt", screen)
        problems = screen_problems(step, screen)
        self.write(index, "result.json", json.dumps({"problems": problems}))
        if problems:
            raise self.fail(index, problems)

    def close(self) -> None:
        """Stop the TUI if it runs."""
        if self.tui_started:
            self.tui.quit()


def run_scenario(scenario: Scenario, install: Install, out: Path) -> None:
    """Run every step of a scenario; raise a failure that names the evidence folder."""
    if scenario.recipe == ENGINE_CELL_RECIPE:
        raise NotSupportedYet(f"{scenario.id}: the {ENGINE_CELL_RECIPE} recipe has no driver yet")
    if scenario.setup.config or scenario.setup.files or scenario.setup.data != "clean":
        raise NotSupportedYet(f"{scenario.id}: only a clean data folder and env are supported")
    run = Run(scenario, install, out)
    try:
        for index, step in enumerate(scenario.steps, start=1):
            if step.kind is StepKind.CLI:
                run.cli_step(index, step)
            else:
                run.tui_step(index, step)
    finally:
        run.close()
