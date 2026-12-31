"""Runs end-to-end scenarios on an installed lilbee: the CLI by subprocess, the TUI by terminal."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import partial
from itertools import dropwhile, islice
from pathlib import Path
from typing import IO, Any

import httpx
import tomli_w

from lilbee.cli.tui import messages as msg
from lilbee.runtime.progress.types import SseErrorCode
from tests.e2e.cells import CellPathName, expand, provision_plan
from tests.e2e.engine_matrix import HOSTS, HostKind
from tests.e2e.scenarios import (
    CLI_TIMEOUT,
    CORPUS_DIR,
    ENGINE_CELL_RECIPE,
    FIXTURE_DIR,
    HERE,
    JsonCheck,
    JsonOp,
    RoleCheck,
    Scenario,
    ScenarioError,
    Setup,
    Step,
    StepKind,
    Watch,
)
from tests.e2e.scripted_chat import LOG_NAME, ScriptedChat
from tests.e2e.terminal import (
    NO_COLOR,
    POLL_PAUSE,
    TUI_TERM,
    StepFailure,
    open_terminal,
    runs_windows_cells,
    terminal_kind,
)

HEAD_ENV = "LILBEE_E2E_HEAD"
INSTALL_TIMEOUT = 1800.0
PULL_TIMEOUT = 3600.0
CELL_FILE = "cell.json"
SERVE_LOG = "serve.log"
TUI_LOG = Path("logs") / "tui.log"
LOOPBACK = "127.0.0.1"
SERVER_STOP_TIMEOUT = 30.0
TOKEN_FILE = Path("data") / "server.json"
EXECUTABLE_SUFFIX = ".exe" if os.name == "nt" else ""
# How `sys.platform` and `platform.machine()` name the operating systems and chips of a host kind.
PLATFORM_OS = {"darwin": "macos", "linux": "linux", "win32": "windows"}
MACHINE_ARCH = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "x86_64", "amd64": "x86_64"}
WATCH_PAUSE = 0.1
WATCH_TIMEOUT = 30.0
DATA_ENV = "LILBEE_DATA"
SMALL_DISK_ENV = "LILBEE_E2E_SMALL_DISK"
SMALL_DISK_TOKEN = "{small_disk}"
# In a key of a TUI step: the corpus folder.
CORPUS_TOKEN = "{corpus}"
SMALL_DISK_MAX_FREE = 300 * 1024 * 1024
# Each one changes the colour or the width of the text that a command writes to a pipe.
OUTPUT_STYLE_ENV = frozenset(
    {
        NO_COLOR,
        "COLUMNS",
        "FORCE_COLOR",
        "GITHUB_ACTIONS",
        "PY_COLORS",
        "TERMINAL_WIDTH",
        "TTY_COMPATIBLE",
    }
)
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
    # Lifts the anonymous rate limit of the live Hub.
    "HF_TOKEN",
    # A Windows process needs these to start and to find its folders.
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "TEMP",
    "TMP",
    "USERNAME",
)
# What the TUI draws while a view is still being filled or its engine still loads.
LOADING_TEXTS = (
    msg.CATALOG_LOADING,
    msg.CATALOG_LIST_LOADING_MORE,
    msg.CATALOG_GRID_LOADING_MORE,
    msg.STATUS_LOADING,
    msg.MODEL_INFO_DESCRIPTION_LOADING,
    msg.CHAT_INPUT_RELOADING,
    msg.CHAT_INPUT_ENGINE_LOADING,
    msg.ENGINE_ALMOST_READY,
    msg.TASKBAR_WARM_LOADING,
    msg.SYNC_ENGINE_LOAD,
    msg.IMPORT_STATUS_LOADING,
)
# The fixed end of each text, after the spinner frame or the count.
LOADING_MARKS = tuple(text.rpartition("}")[2].strip() for text in LOADING_TEXTS)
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


class CellSkipped(Exception):
    """A cell that the host cannot run; the message is the notice of the product."""


class NotSupportedYet(StepFailure):
    """A scenario for a host kind that this machine cannot run."""


@dataclass(frozen=True)
class Install:
    """The lilbee executable under test."""

    target: Target
    executable: Path

    @classmethod
    def source(cls) -> Install:
        """The entry point of the virtual environment that runs this process."""
        return cls(Target.SOURCE, Path(sys.executable).parent / f"lilbee{EXECUTABLE_SUFFIX}")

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
    # The poll of the watch command that the step keeps; empty for a step with no watch.
    watched: str = ""


class Cli:
    """Runs lilbee commands as subprocesses; the data folder is also their working folder."""

    def __init__(self, install: Install, data: Path, env: dict[str, str]) -> None:
        self._install = install
        self._data = data
        self._env = {**process_env(data), **env}

    def run(
        self,
        argv: tuple[str, ...],
        *,
        json_output: bool = False,
        timeout: float = CLI_TIMEOUT,
        stdin: str = "",
        stdin_until: str = "",
        watch: Watch | None = None,
    ) -> CliResult:
        """Run one command; parse stdout as JSON when `json_output` is set.

        A non-empty `stdin_until` keeps stdin open after the text is written, until stdout
        shows that text, as an editor does with an agent: a closed stdin ends some commands
        before they answer.
        """
        command = [str(self._install.executable), *argv]
        watched = ""
        if stdin_until:
            rc, stdout, stderr = self._run_held(command, timeout, stdin, stdin_until)
        elif watch is None:
            done = subprocess.run(
                command,
                env=self._env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout,
                check=False,
                input=stdin,
                cwd=self._data,
            )
            rc, stdout, stderr = done.returncode, done.stdout, done.stderr
        else:
            rc, stdout, stderr, watched = self._run_watched(command, timeout, watch)
        parsed = None
        if json_output:
            try:
                parsed = json.loads(stdout)
            except json.JSONDecodeError:
                parsed = None
        return CliResult(rc, stdout, stderr, parsed, watched)

    def _run_held(
        self, command: list[str], timeout: float, stdin: str, until: str
    ) -> tuple[int, str, str]:
        """Write stdin, close it once stdout shows `until` (or the command ends), then wait."""
        deadline = time.monotonic() + timeout
        shown = threading.Event()
        lines: dict[str, list[str]] = {"out": [], "err": []}

        def pump(stream: IO[str], name: str) -> None:
            for line in stream:
                lines[name].append(line)
                if name == "out" and until in "".join(lines["out"]):
                    shown.set()
            if name == "out":
                shown.set()

        process = subprocess.Popen(
            command,
            env=self._env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=self._data,
        )
        assert process.stdin and process.stdout and process.stderr
        pumps = [
            threading.Thread(target=pump, args=(process.stdout, "out"), daemon=True),
            threading.Thread(target=pump, args=(process.stderr, "err"), daemon=True),
        ]
        for thread in pumps:
            thread.start()
        try:
            with contextlib.suppress(OSError):
                process.stdin.write(stdin)
                process.stdin.flush()
            if not shown.wait(timeout):
                raise subprocess.TimeoutExpired(command, timeout)
            with contextlib.suppress(OSError):
                process.stdin.close()
            process.wait(timeout=max(deadline - time.monotonic(), 0))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            for thread in pumps:
                thread.join()
        return process.returncode, "".join(lines["out"]), "".join(lines["err"])

    def _run_watched(
        self, command: list[str], timeout: float, watch: Watch
    ) -> tuple[int, str, str, str]:
        """Run a command with the watch command beside it; keep the best poll of the watch.

        The best poll is the first one that shows every text of the watch, else the last one.
        """
        seen = ""
        deadline = time.monotonic() + timeout
        with (
            tempfile.TemporaryFile("w+", encoding="utf-8") as out,
            tempfile.TemporaryFile("w+", encoding="utf-8") as err,
        ):
            process = subprocess.Popen(
                command,
                env=self._env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                cwd=self._data,
            )
            try:
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(command, timeout)
                    if not all(text in seen for text in watch.contains):
                        seen = _poll(watch)
                    time.sleep(WATCH_PAUSE)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
            out.seek(0)
            err.seek(0)
            return process.returncode, out.read(), err.read(), seen


def _poll(watch: Watch) -> str:
    """The output of the watch command, once."""
    done = subprocess.run(
        list(watch.argv),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=WATCH_TIMEOUT,
        check=False,
    )
    return done.stdout


def process_env(data: Path) -> dict[str, str]:
    """The environment of a CLI process: the parent's, with the data folder.

    No variable of OUTPUT_STYLE_ENV reaches a command from the parent, so its text is plain on
    every machine.
    """
    kept = {key: value for key, value in os.environ.items() if key not in OUTPUT_STYLE_ENV}
    return {**kept, DATA_ENV: str(data)}


def tui_env(data: Path) -> dict[str, str]:
    """The environment of the TUI: only the variables it needs, never NO_COLOR."""
    kept = {key: os.environ[key] for key in TUI_ENV_KEYS if key in os.environ}
    return {**kept, DATA_ENV: str(data), "TERM": TUI_TERM}


def terminal_env(data: Path, scenario_env: dict[str, str]) -> dict[str, str]:
    """The whole environment of the terminal: the allowlist and the scenario's, never NO_COLOR."""
    merged = {**tui_env(data), **scenario_env}
    return {key: value for key, value in merged.items() if key != NO_COLOR}


def _listening(port: int) -> bool:
    """True when something accepts a connection on the port of this host."""
    try:
        socket.create_connection((LOOPBACK, port), timeout=1).close()
    except OSError:
        return False
    return True


class Server:
    """One `lilbee serve` child on a fixed port, asked over HTTP with its data folder's token."""

    def __init__(self, install: Install, data: Path, env: dict[str, str], log: Path) -> None:
        self._install = install
        self._data = data
        self._env = {**process_env(data), **env}
        self._log = log
        self._process: subprocess.Popen[bytes] | None = None
        self.port = 0

    def start(self, port: int, timeout: float, args: tuple[str, ...] = ()) -> None:
        """Start the server with the given options and wait until its port accepts a connection."""
        self.port = port
        with self._log.open("wb") as sink:
            self._process = subprocess.Popen(
                [str(self._install.executable), "serve", "--port", str(port), *args],
                env=self._env,
                cwd=self._data,
                stdin=subprocess.DEVNULL,
                stdout=sink,
                stderr=subprocess.STDOUT,
            )
        deadline = time.monotonic() + timeout
        while True:
            code = self._process.poll()
            if code is not None:
                raise StepFailure(f"the server exited with rc {code} before it took port {port}")
            if _listening(port):
                return
            if time.monotonic() >= deadline:
                raise StepFailure(f"the server did not take port {port} within {timeout:g} s")
            time.sleep(POLL_PAUSE)

    def ask(self, step: Step) -> httpx.Response:
        """Send the request of an HTTP step with the bearer token of the data folder."""
        if self._process is None:
            raise StepFailure("an http step needs a serve step before it")
        try:
            token = json.loads((self._data / TOKEN_FILE).read_text(encoding="utf-8"))["token"]
        except (OSError, ValueError, KeyError) as exc:
            raise StepFailure(f"the server token is not in {self._data / TOKEN_FILE}") from exc
        try:
            return httpx.request(
                step.method,
                f"http://{LOOPBACK}:{self.port}{step.route}",
                json=step.body,
                headers={"Authorization": f"Bearer {token}"},
                timeout=step.timeout,
                trust_env=False,
            )
        except httpx.HTTPError as exc:
            raise StepFailure(f"{step.method} {step.route} failed: {exc!r}") from exc

    def stop(self) -> None:
        """Stop the server if it runs."""
        if self._process is None:
            return
        self._process.terminate()
        try:
            self._process.wait(timeout=SERVER_STOP_TIMEOUT)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()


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
    if check.op is JsonOp.FILLED:
        return None if value else f"json {check.path} is empty"
    if check.op is JsonOp.INCLUDES:
        wanted: dict[str, Any] = check.value
        found = isinstance(value, list) and any(
            isinstance(item, dict) and all(item.get(k) == v for k, v in wanted.items())
            for item in value
        )
        return None if found else f"json {check.path} has no item with {wanted!r}"
    if check.op is JsonOp.EQUALS:
        wrong = f"json {check.path} is {value!r}, not {check.value!r}"
        return None if value == check.value else wrong
    missing = f"json {check.path} does not contain {check.value!r}"
    return None if check.value in value else missing


def observed_roles(parsed: Any) -> dict[str, dict[str, Any]]:
    """The engine and model of each role, as `lilbee --json engine roles` printed them."""
    rows = parsed.get("roles", []) if isinstance(parsed, dict) else []
    return {
        str(row["role"]): {"engine": row.get("engine"), "model": row.get("model")}
        for row in rows
        if isinstance(row, dict) and "role" in row
    }


def role_problems(checks: tuple[RoleCheck, ...], parsed: Any) -> list[str]:
    """Where the observed roles differ from the engine and model a step expects."""
    seen = observed_roles(parsed)
    problems: list[str] = []
    for check in checks:
        got = seen.get(check.role)
        if got is None:
            problems.append(f"role {check.role} is missing from the engine roles")
            continue
        if got["engine"] != check.engine:
            problems.append(f"role {check.role} runs on {got['engine']}, not {check.engine}")
        # The model picker saves the file of a repo that it lists: "repo/file.gguf" for "repo".
        if got["model"] != check.model and not got["model"].startswith(f"{check.model}/"):
            problems.append(f"role {check.role} model is {got['model']}, not {check.model}")
    return problems


def cli_problems(step: Step, result: CliResult) -> list[str]:
    """What a CLI result gets wrong against the step's expectations."""
    problems: list[str] = []
    if result.rc != step.rc:
        problems.append(f"rc is {result.rc}, expected {step.rc}")
    problems += [f"stdout lacks {t!r}" for t in step.stdout_contains if t not in result.stdout]
    problems += [f"stdout holds {t!r}" for t in step.stdout_not_contains if t in result.stdout]
    problems += [f"stderr lacks {t!r}" for t in step.stderr_contains if t not in result.stderr]
    if step.watch:
        problems += [
            f"the watch command never showed {t!r} while the command ran"
            for t in step.watch.contains
            if t not in result.watched
        ]
    if step.json:
        if result.parsed is None:
            problems.append("stdout is not JSON")
        else:
            problems += [p for c in step.json_checks if (p := json_problem(result.parsed, c))]
            problems += role_problems(step.role_checks, result.parsed)
    return problems


def file_problems(step: Step, data: Path) -> list[str]:
    """What the data folder gets wrong against the step's file checks."""
    problems: list[str] = []
    for check in step.file_checks:
        path = data / check.path
        if check.absent:
            if path.exists():
                problems.append(f"file {check.path} exists")
        elif not path.is_file():
            problems.append(f"file {check.path} is missing")
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
            problems += [f"file {check.path} lacks {t!r}" for t in check.contains if t not in text]
    return problems


def http_problems(step: Step, status: int, document: Any) -> list[str]:
    """What an HTTP answer gets wrong against the step's expectations."""
    problems: list[str] = []
    if status != step.status:
        problems.append(f"status is {status}, expected {step.status}")
    if step.json_checks and document is None:
        problems.append("the body is not JSON")
    elif document is not None:
        problems += [p for c in step.json_checks if (p := json_problem(document, c))]
    return problems


def screen_problems(step: Step, screen: str) -> list[str]:
    """What a TUI screen gets wrong against the step's expectations and the global guards."""
    problems = guard_violations(screen)
    problems += [f"screen lacks {t!r}" for t in step.screen_contains if t not in screen]
    problems += [f"screen holds {t!r}" for t in step.screen_not_contains if t in screen]
    return problems


def loading_problem(step: Step, screen: str) -> str:
    """The loading mark on the screen that the step does not ask for, as a problem."""
    asked = (step.wait_for, *step.screen_contains)
    for mark in LOADING_MARKS:
        if mark in screen and not any(mark in text for text in asked):
            return f"{mark!r} is still on the screen"
    return ""


def first_card_lines(screen: str) -> list[str]:
    """The lines inside the first model card on the screen, top to bottom."""
    lines: list[str] = []
    rows = dropwhile(lambda row: not row.lstrip().startswith("╭"), screen.splitlines())
    for row in islice(rows, 1, None):
        if not row.lstrip().startswith("│"):
            break
        lines.append(row.split("│")[1].strip())
    return lines


def first_card_problem(chip: str, screen: str) -> str:
    """What keeps the first card from showing *chip* under the cursor; empty once it does."""
    lines = first_card_lines(screen)
    if chip in lines and msg.CATALOG_INFO_HINT in lines:
        return ""
    return f"the first card does not show {chip!r} under the cursor"


def evidence_problem(step: Step, before: str, screen: str) -> str:
    """What keeps a screen from showing the effect of a step's keys; empty once it does.

    `before` is the screen that the keys were sent to. The screens between several keys belong
    to the step, so such a step also waits for all of its expectations.

    Accepted limits: a text that leaves by its own timer counts as gone through the keys, an
    error that shows after the settled screen is not seen by its step, and a screen that is
    slower than the timeout fails a step that is right.
    """
    if loading := loading_problem(step, screen):
        return loading
    if step.until_gone and step.until_gone in screen:
        return f"{step.until_gone!r} is still on the screen"
    # A text that leaves is the change; without one, the awaited text must appear once more.
    old = before.count(step.wait_for) if step.keys and not step.until_gone else 0
    if step.wait_for and screen.count(step.wait_for) <= old:
        return f"{step.wait_for!r} is not on the screen"
    if step.first_card and (unfit := first_card_problem(step.first_card, screen)):
        return unfit
    unmet = screen_problems(step, screen) if len(step.keys) > 1 else []
    return next(iter(unmet), "")


class Flashes:
    """The guards and forbidden texts that any capture after the keys shows.

    A forbidden text of the screen before the keys counts only once it has left and come back.
    The loader gives a step with a forbidden text one key, so no capture is between two keys.
    """

    def __init__(self, step: Step, before: str) -> None:
        self._forbidden = step.screen_not_contains
        self._still_old = {text for text in self._forbidden if text in before}
        self.problems: dict[str, None] = {}

    def watch(self, screen: str) -> None:
        """Take in one capture."""
        self._still_old = {text for text in self._still_old if text in screen}
        shown = [t for t in self._forbidden if t in screen and t not in self._still_old]
        for problem in [*guard_violations(screen), *(f"screen holds {t!r}" for t in shown)]:
            self.problems[problem] = None


def other_case(step: Step, screen: str) -> str:
    """Why a known-gap step can never pass: the screen holds its text in another case."""
    folded = screen.casefold()
    for text in (step.wait_for, *step.screen_contains):
        if text and text not in screen and text.casefold() in folded:
            return (
                f"known gap {step.known_gap} waits for {text!r}, "
                "which the screen shows in another case"
            )
    return ""


class Run:
    """The state of one run of steps: data folder, evidence folder, the TUI and the server.

    A run on the data folder of an earlier run (`data`) keeps that folder as it is. A run on a
    new folder applies the setup to it first.
    """

    def __init__(
        self,
        scenario: Scenario,
        install: Install,
        evidence: Path,
        setup: Setup,
        *,
        data: Path | None = None,
        fixtures: Path = FIXTURE_DIR,
        corpus: Path = CORPUS_DIR,
        process_extra: dict[str, str] | None = None,
    ) -> None:
        self.scenario = scenario
        self.install = install
        self.evidence = evidence
        self.evidence.mkdir(parents=True, exist_ok=True)
        self.chat: ScriptedChat | None = None
        if data is None:
            # Resolved: a child process reads its cwd resolved, and macOS keeps its temp root
            # behind a symlink, so an unresolved folder would differ from the cwd of a command.
            data = Path(tempfile.mkdtemp(prefix="lilbee-e2e-")).resolve()
            if setup.chat is not None:
                self.chat = ScriptedChat(data / "inbox", data / LOG_NAME, setup.chat)
                self.chat.start()
                setup = replace(setup, config={**setup.config, **self.chat.config})
            try:
                apply_setup(setup, data, fixtures, corpus)
            except StepFailure:
                if self.chat is not None:
                    self.chat.stop()
                raise
        self.data = data
        self.corpus = corpus
        self.step_name = ""
        scenario_env = {key: expand_env_value(value, data) for key, value in setup.env.items()}
        env = {**(process_extra or {}), **scenario_env}
        self.cli = Cli(install, self.data, env)
        self.tui = open_terminal(
            install.executable,
            terminal_env(self.data, env),
            scenario_folder_name(scenario),
            self.data,
        )
        self.server = Server(install, self.data, env, self.evidence / SERVE_LOG)
        self.tui_started = False
        self.observed_roles: dict[str, dict[str, Any]] = {}
        self.last_screen = ""

    def fail(self, index: int, problems: list[str]) -> StepFailure:
        """A failure that names the step, the problems and the evidence folder."""
        step = f"{index} ({self.step_name})" if self.step_name else str(index)
        head = f"{self.scenario.id} step {step}: {'; '.join(problems)}"
        return StepFailure(f"{head} (evidence: {self.evidence})")

    def write(self, index: int, name: str, text: str) -> None:
        """Keep one piece of evidence for a step."""
        (self.evidence / f"{index}.{name}").write_text(text, encoding="utf-8")

    def cli_step(self, index: int, step: Step) -> None:
        """Run a CLI step and check it; a polled step repeats until its checks hold."""
        self.write(index, "cmd", shlex.join([str(self.install.executable), *step.argv]))
        deadline = time.monotonic() + step.poll
        while True:
            try:
                result = self.cli.run(
                    step.argv,
                    json_output=step.json,
                    timeout=step.timeout,
                    stdin=step.stdin,
                    stdin_until=step.stdin_until,
                    watch=step.watch,
                )
            except subprocess.TimeoutExpired as exc:
                raise self.fail(index, [f"the command ran past {step.timeout:g} s"]) from exc
            self.write(index, "stdout", result.stdout)
            self.write(index, "stderr", result.stderr)
            if step.watch:
                self.write(index, "watch", result.watched)
            problems = [*cli_problems(step, result), *file_problems(step, self.data)]
            self.write(index, "result.json", json.dumps({"rc": result.rc, "problems": problems}))
            if step.role_checks:
                self.observed_roles = observed_roles(result.parsed) or self.observed_roles
            if not problems:
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(POLL_PAUSE)
        if step.poll:
            last = (result.stdout.strip() or result.stderr.strip())[-300:]
            problems = [*problems, f"after {step.poll:g} s of polling; last output: {last}"]
        raise self.fail(index, problems)

    def serve_step(self, index: int, step: Step) -> None:
        """Start the server of this run and wait for its port."""
        self.write(index, "cmd", f"{self.install.executable} {' '.join(step.argv)}")
        try:
            self.server.start(step.port, step.timeout, step.argv[3:])
        except StepFailure as exc:
            raise self.fail(index, [str(exc)]) from exc
        deadline = time.monotonic() + step.timeout
        while True:
            log = (self.evidence / SERVE_LOG).read_text(encoding="utf-8", errors="replace")
            missing = [f"the server log lacks {t!r}" for t in step.log_contains if t not in log]
            if not missing:
                return
            if time.monotonic() >= deadline:
                raise self.fail(index, missing)
            time.sleep(POLL_PAUSE)

    def write_step(self, index: int, step: Step) -> None:
        """Write the text of a write step to its file in the data folder."""
        self.write(index, "cmd", f"write {step.path}")
        target = self.data / step.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(step.text, encoding="utf-8")

    def http_step(self, index: int, step: Step) -> None:
        """Send one request to the server of this run and check the answer."""
        self.write(index, "cmd", f"{step.method} {step.route} {json.dumps(step.body)}")
        try:
            answer = self.server.ask(step)
        except StepFailure as exc:
            raise self.fail(index, [str(exc)]) from exc
        self.write(index, "response", answer.text)
        try:
            document = answer.json()
        except ValueError:
            document = None
        problems = http_problems(step, answer.status_code, document)
        outcome = {"status": answer.status_code, "problems": problems}
        self.write(index, "result.json", json.dumps(outcome))
        if problems:
            raise self.fail(index, problems)

    def run_steps(self, steps: tuple[Step, ...]) -> None:
        """Run the steps in order; the first failure stops the run."""
        for index, step in enumerate(steps, start=1):
            self.step_name = step.name
            if step.kind is StepKind.CLI:
                self.cli_step(index, step)
            elif step.kind is StepKind.TUI and step.known_gap:
                self.known_gap_step(index, step)
            elif step.kind is StepKind.TUI:
                self.tui_step(index, step)
            elif step.kind is StepKind.SERVE:
                self.serve_step(index, step)
            elif step.kind is StepKind.WRITE:
                self.write_step(index, step)
            else:
                self.http_step(index, step)

    def check_exit_status(self, index: int, expected: int) -> None:
        """Fail the step unless the ended TUI program exited with the expected status."""
        try:
            status = self.tui.exit_status()
        except StepFailure as exc:
            raise self.fail(index, [str(exc)]) from exc
        self.write(index, "exit_status", str(status))
        if status != expected:
            raise self.fail(index, [f"exit status is {status}, expected {expected}"])

    def known_gap_step(self, index: int, step: Step) -> None:
        """Run a step that shows an open issue: it must fail, and a pass means the fix landed."""
        try:
            self.tui_step(index, step)
        except StepFailure as gap:
            self.write(index, "known_gap", f"{step.known_gap}: {gap}")
            unmatchable = other_case(step, self.tui.screen())
            if unmatchable:
                raise self.fail(index, [unmatchable]) from gap
            return
        raise self.fail(index, [f"known gap {step.known_gap} is fixed: remove known_gap"])

    def tui_step(self, index: int, step: Step) -> None:
        """Run a TUI step: send keys, wait, and check the settled screen."""
        if not self.tui_started:
            self.write(index, "terminal", shlex.join([str(self.install.executable), *step.argv]))
            self.tui.start(step.size, step.argv)
            self.tui_started = True
        keys = tuple(key.replace(CORPUS_TOKEN, str(self.corpus)) for key in step.keys)
        self.write(index, "cmd", " ".join(keys))
        if step.wait_gone:
            try:
                self.tui.wait_gone(step.wait_for, step.timeout)
            except StepFailure as exc:
                self.write(index, "screen.txt", str(exc))
                raise self.fail(index, [str(exc).splitlines()[0]]) from exc
        before = self.screen_before_keys(index, step)
        self.tui.send(keys)
        if step.exited:
            gone = self.tui.has_exited(step.timeout)
            self.write(index, "result.json", json.dumps({"exited": gone}))
            if not gone:
                self.write(index, "screen.txt", self.tui.screen())
                raise self.fail(index, [f"the TUI is still running after {step.timeout:g} s"])
            if step.exit_rc is not None:
                self.check_exit_status(index, step.exit_rc)
            self.tui.quit()
            self.tui_started = False
            return
        flashes = Flashes(step, before)
        try:
            screen = self.screen_after_keys(step, before, flashes)
        except StepFailure as exc:
            self.write(index, "screen.txt", str(exc))
            raise self.fail(index, [str(exc).splitlines()[0], *flashes.problems]) from exc
        self.write(index, "screen.txt", screen)
        self.last_screen = screen
        problems = list(dict.fromkeys([*screen_problems(step, screen), *flashes.problems]))
        self.write(index, "result.json", json.dumps({"problems": problems}))
        if problems:
            raise self.fail(index, problems)

    def screen_before_keys(self, index: int, step: Step) -> str:
        """The settled screen to type into: no loading mark, and the text that is to leave."""
        if not step.keys:
            return self.tui.screen()
        try:
            screen = self.tui.wait_until(partial(loading_problem, step), step.timeout)
        except StepFailure as exc:
            self.write(index, "screen.txt", str(exc))
            raise self.fail(index, [f"before the keys, {str(exc).splitlines()[0]}"]) from exc
        if step.until_gone and step.until_gone not in screen:
            self.write(index, "screen.txt", screen)
            problem = f"{step.until_gone!r} is not on the screen before the keys"
            raise self.fail(index, [f"{problem}, so its absence proves nothing"])
        return screen

    def screen_after_keys(self, step: Step, before: str, flashes: Flashes) -> str:
        """The first settled screen that shows the effect of the step's keys, judged once."""
        missing = partial(evidence_problem, step, before)
        return self.tui.wait_until(missing, step.timeout, flashes.watch)

    def close(self) -> None:
        """Stop the server, the scripted chat and the TUI if they run, and keep the TUI's log."""
        self.server.stop()
        if self.chat is not None:
            self.chat.stop()
        if self.tui_started:
            self.tui.quit()
        self.keep_tui_log()

    def keep_tui_log(self) -> None:
        """Copy the log of the TUI, its rotated parts included, into the evidence folder."""
        log = self.data / TUI_LOG
        for part in log.parent.glob(f"{log.name}*"):
            shutil.copyfile(part, self.evidence / part.name)


def scenario_folder_name(scenario: Scenario) -> str:
    """The folder name of a scenario's evidence: its id with every odd character as `_`."""
    return re.sub(r"[^\w.-]", "_", scenario.id)


def expand_env_value(value: str, data: Path) -> str:
    """An env value with {data}, {path} and {small_disk} replaced.

    {data} is the data folder, {path} the PATH of this process, and {small_disk} the folder
    that LILBEE_E2E_SMALL_DISK names: a mount that a few megabytes fill.
    """
    expanded = value.replace("{data}", str(data)).replace("{path}", os.environ.get("PATH", ""))
    if SMALL_DISK_TOKEN not in expanded:
        return expanded
    small_disk = os.environ.get(SMALL_DISK_ENV)
    if not small_disk:
        raise StepFailure(
            f"{SMALL_DISK_TOKEN} needs {SMALL_DISK_ENV} to name a folder on a small file system"
        )
    require_small_disk(small_disk)
    return expanded.replace(SMALL_DISK_TOKEN, small_disk)


def require_small_disk(folder: str) -> None:
    """Fail unless the folder that LILBEE_E2E_SMALL_DISK names exists on a small file system."""
    try:
        free = shutil.disk_usage(folder).free
    except OSError as exc:
        raise StepFailure(f"{SMALL_DISK_ENV} names {folder}, which cannot be read: {exc}") from exc
    if free >= SMALL_DISK_MAX_FREE:
        raise StepFailure(
            f"{SMALL_DISK_ENV} names {folder}, which has {free // 2**20} MB free; "
            f"the folder must be on a file system with under {SMALL_DISK_MAX_FREE // 2**20} MB free"
        )


def apply_setup(setup: Setup, data: Path, fixtures: Path, corpus: Path) -> None:
    """Fill a new data folder: the fixture data, then the corpus files, then config.toml."""
    if setup.data != "clean":
        name = setup.data.removeprefix("fixture:")
        if not (fixtures / name).is_dir():
            raise StepFailure(f"the fixture {name!r} is not a folder of {fixtures}")
        shutil.copytree(fixtures / name, data, dirs_exist_ok=True)
    documents = data / "documents"
    for name in setup.files:
        if not (corpus / name).is_file():
            raise StepFailure(f"the corpus file {name!r} is not in {corpus}")
        documents.mkdir(exist_ok=True)
        shutil.copy2(corpus / name, documents / name)
    if setup.config:
        (data / "config.toml").write_text(tomli_w.dumps(setup.config), encoding="utf-8")


def head_ref(install: Install) -> str:
    """The commit of the lilbee under test: LILBEE_E2E_HEAD, else the checkout of a source install.

    A frozen build holds no checkout, so it needs LILBEE_E2E_HEAD.
    """
    given = os.environ.get(HEAD_ENV)
    if given:
        return given
    if install.target is Target.FROZEN:
        raise StepFailure(f"set {HEAD_ENV}: a frozen build does not name its commit")
    done = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=HERE,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=CLI_TIMEOUT,
    )
    if done.returncode != 0:
        raise StepFailure(f"set {HEAD_ENV}: this checkout has no commit to name")
    return done.stdout.strip()


def installed_version(install: Install, data: Path | None) -> str:
    """The version the installed lilbee reports, or an empty string when it reports none."""
    if data is None:
        return ""
    done = Cli(install, data, {}).run(("--json", "version"), json_output=True)
    document = done.parsed
    return str(document.get("version", "")) if isinstance(document, dict) else ""


def _tail(done: CliResult) -> str:
    """The end of what a failed command printed; the JSON mode prints its error on stdout."""
    return (done.stderr.strip() or done.stdout.strip())[-300:]


def provision(scenario: Scenario, install: Install, folder: Path) -> None:
    """Install the engines and pull the models of a cell through the commands of the product.

    The engines folder and the models folder are shared by every data folder, so a second cell
    finds what the first one installed. The product refuses an engine that has no pack for this
    host, or that the host cannot run; that refusal skips the cell with the product's own words.
    """
    plan = provision_plan(scenario)
    data = folder / "provision-data"
    data.mkdir(parents=True, exist_ok=True)
    cli = Cli(install, data, {})
    for engine in plan.engines:
        argv = ("--json", "engine", "install", engine)
        done = cli.run(argv, json_output=True, timeout=INSTALL_TIMEOUT)
        if done.rc == 0:
            continue
        refused = isinstance(done.parsed, dict) and done.parsed.get("code") == str(
            SseErrorCode.ENGINE_INSTALL_REFUSED
        )
        if refused:
            raise CellSkipped(str(done.parsed.get("error", "")))
        raise StepFailure(f"engine install {engine}: rc is {done.rc}: {_tail(done)}")
    for model in plan.models:
        done = cli.run(("--json", "model", "pull", model), timeout=PULL_TIMEOUT)
        if done.rc != 0:
            raise StepFailure(f"model pull {model}: rc is {done.rc}: {_tail(done)}")


def run_cell(scenario: Scenario, install: Install, out: Path, fixtures: Path, corpus: Path) -> None:
    """Run the paths of an engine cell, write its cell.json, and fail when a path failed."""
    folder = out / scenario_folder_name(scenario)
    paths: dict[str, str] = {}
    failures: dict[str, str] = {}
    roles: dict[str, dict[str, Any]] = {}
    screen_hash = ""
    data: Path | None = None
    folder.mkdir(parents=True, exist_ok=True)
    try:
        cell_paths = expand(scenario)
        provision(scenario, install, folder)
    except ScenarioError as error:
        cell_paths = ()
        failures["expand"] = str(error)
    except CellSkipped as skipped:
        names = [str(path.name) for path in expand(scenario)]
        cell = {
            "id": scenario.id,
            "head": head_ref(install),
            "host_kind": scenario.host,
            "terminal": terminal_kind(),
            "paths": dict.fromkeys(names, "skip"),
            "skipped": str(skipped),
        }
        (folder / CELL_FILE).write_text(json.dumps(cell, indent=2), encoding="utf-8")
        raise
    except StepFailure as failure:
        cell_paths = ()
        failures["provision"] = str(failure)
    for cell_path in cell_paths:
        run: Run | None = None
        try:
            run = Run(
                scenario,
                install,
                folder / cell_path.name,
                cell_path.setup,
                data=data if cell_path.continues else None,
                fixtures=fixtures,
                corpus=corpus,
            )
            data = run.data
            run.run_steps(cell_path.steps)
            paths[cell_path.name] = "pass"
        except StepFailure as failure:
            paths[cell_path.name] = "fail"
            failures[cell_path.name] = str(failure)
        finally:
            if run is not None:
                run.close()
        if run is None:
            continue
        roles = run.observed_roles or roles
        if cell_path.name is CellPathName.CONFIG_START:
            screen_hash = hashlib.sha256(run.last_screen.encode("utf-8")).hexdigest()
    cell = {
        "id": scenario.id,
        "head": head_ref(install),
        "version": installed_version(install, data),
        "host_kind": scenario.host,
        "terminal": terminal_kind(),
        "roles": roles,
        "paths": paths,
        "failures": failures,
        "screen_hash": screen_hash,
    }
    (folder / CELL_FILE).write_text(json.dumps(cell, indent=2), encoding="utf-8")
    if failures:
        raise StepFailure(f"{scenario.id}: {'; '.join(f'{n}: {m}' for n, m in failures.items())}")


def this_host() -> tuple[str, str]:
    """The operating system and chip of this machine, named as the host kinds name them."""
    chip = platform.machine().lower()
    return PLATFORM_OS.get(sys.platform, sys.platform), MACHINE_ARCH.get(chip, chip)


def run_scenario(
    scenario: Scenario,
    install: Install,
    out: Path,
    fixtures: Path = FIXTURE_DIR,
    corpus: Path = CORPUS_DIR,
    process_extra: dict[str, str] | None = None,
) -> None:
    """Run every step of a scenario; raise a failure that names the evidence folder.

    `process_extra` is added to the environment of every lilbee process; the scenario's own wins.
    """
    if scenario.host == HostKind.WINDOWS_NVIDIA and not runs_windows_cells():
        raise NotSupportedYet(
            f"{scenario.id}: the {HostKind.WINDOWS_NVIDIA} cells run on a Windows host"
        )
    if scenario.recipe == ENGINE_CELL_RECIPE:
        run_cell(scenario, install, out, fixtures, corpus)
        return
    if scenario.host is not None:
        spec = HOSTS[HostKind(scenario.host)]
        if this_host() != (spec.os, spec.arch):
            raise CellSkipped(f"{scenario.id}: this scenario runs on {spec.machine}")
    run = Run(
        scenario,
        install,
        out / scenario_folder_name(scenario),
        scenario.setup,
        fixtures=fixtures,
        corpus=corpus,
        process_extra=process_extra,
    )
    try:
        run.run_steps(scenario.steps)
    finally:
        run.close()
