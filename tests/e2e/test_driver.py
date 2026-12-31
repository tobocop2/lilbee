"""The driver's checks, its CLI runner and its tmux screen reader, tested on stand-in programs."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.log_routing import tui_log_path
from lilbee.core.config import cfg
from tests._reserved_port import reserved_port
from tests.e2e import driver
from tests.e2e.cells import expand
from tests.e2e.driver import (
    TUI_ENV_KEYS,
    CellSkipped,
    Cli,
    CliResult,
    Install,
    NotSupportedYet,
    Run,
    Server,
    StepFailure,
    Target,
    apply_setup,
    cli_problems,
    guard_violations,
    head_ref,
    http_problems,
    json_problem,
    observed_roles,
    process_env,
    role_problems,
    run_scenario,
    screen_problems,
    terminal_env,
    this_host,
    tui_env,
)
from tests.e2e.engine_matrix import HostKind
from tests.e2e.fake_install import fake_install
from tests.e2e.scenarios import (
    CORPUS_DIR,
    FileCheck,
    JsonCheck,
    JsonOp,
    RoleCheck,
    Scenario,
    ScenarioError,
    Setup,
    Step,
    StepKind,
    Watch,
    load_scenarios,
)
from tests.e2e.scripted_chat import LOG_NAME, ChatMode, ScriptedChat
from tests.e2e.terminal import Terminal, runs_windows_cells

needs_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
needs_terminal = pytest.mark.skipif(
    not runs_windows_cells() and shutil.which("tmux") is None, reason="tmux is not installed"
)
CAT = shutil.which("cat") or "cat"


def _recipe_cell() -> Scenario:
    """A cell with a recipe from a host kind that this machine runs."""
    return next(
        s
        for s in load_scenarios()
        if s.recipe and (s.host == HostKind.WINDOWS_NVIDIA) == runs_windows_cells()
    )


def _cli_step(**changes: Any) -> Step:
    return Step(kind=StepKind.CLI, argv=("x",), **changes)


def _tui_step(**changes: Any) -> Step:
    return Step(kind=StepKind.TUI, keys=("a",), **changes)


@pytest.mark.parametrize(
    "screen",
    ["value is None", "Traceback (most recent call last)", "<Thing object at 0x10>"],
)
def test_a_guard_catches_a_bad_screen(screen: str) -> None:
    assert len(guard_violations(screen)) == 1


@pytest.mark.parametrize("screen", ["Embed none, pick one", "NoneOfThat", "a <tag> only"])
def test_a_guard_passes_a_clean_screen(screen: str) -> None:
    assert guard_violations(screen) == []


def test_screen_problems_list_missing_and_forbidden_text() -> None:
    step = _tui_step(screen_contains=("yes",), screen_not_contains=("no",))
    assert screen_problems(step, "no") == ["screen lacks 'yes'", "screen holds 'no'"]
    assert screen_problems(step, "yes") == []


def test_json_checks() -> None:
    doc = {"a": {"b": [1, {"c": "text"}]}, "n": 0}
    assert json_problem(doc, JsonCheck("a.b.1.c", JsonOp.EQUALS, "text")) is None
    assert json_problem(doc, JsonCheck("a.b.1.c", JsonOp.CONTAINS, "ex")) is None
    assert json_problem(doc, JsonCheck("n", JsonOp.EXISTS)) is None
    assert json_problem(doc, JsonCheck("a.b.1.c", JsonOp.EQUALS, "other")) == (
        "json a.b.1.c is 'text', not 'other'"
    )
    assert json_problem(doc, JsonCheck("a.b.1.c", JsonOp.CONTAINS, "zz")) == (
        "json a.b.1.c does not contain 'zz'"
    )
    assert json_problem(doc, JsonCheck("a.z", JsonOp.EXISTS)) == "json path a.z is missing"
    assert json_problem(doc, JsonCheck("a.b.9", JsonOp.EXISTS)) == "json path a.b.9 is missing"
    assert json_problem(doc, JsonCheck("a.b.x", JsonOp.EXISTS)) == "json path a.b.x is missing"


def test_cli_problems() -> None:
    step = _cli_step(rc=2, stdout_contains=("ok",), stdout_not_contains=("bad",), json=True)
    ok = CliResult(2, "ok", "", {"k": 1})
    assert cli_problems(step, ok) == []
    worse = CliResult(0, "bad", "", None)
    assert cli_problems(step, worse) == [
        "rc is 0, expected 2",
        "stdout lacks 'ok'",
        "stdout holds 'bad'",
        "stdout is not JSON",
    ]


def test_cli_problems_run_the_json_checks() -> None:
    step = _cli_step(json=True, json_checks=(JsonCheck("k", JsonOp.EQUALS, 2),))
    assert cli_problems(step, CliResult(0, "{}", "", {"k": 1})) == ["json k is 1, not 2"]


def test_cli_runs_a_program_and_parses_its_json(tmp_path: Path) -> None:
    cli = Cli(Install(Target.SOURCE, Path(sys.executable)), tmp_path, {"E2E_PROBE": "1"})
    script = (
        "import json, os; "
        "print(json.dumps({'data': os.environ['LILBEE_DATA'], 'probe': os.environ['E2E_PROBE']}))"
    )
    result = cli.run(("-c", script), json_output=True)
    assert result.rc == 0
    assert result.parsed == {"data": str(tmp_path), "probe": "1"}


def test_cli_problems_check_stderr() -> None:
    step = _cli_step(stderr_contains=("no engine",))
    assert cli_problems(step, CliResult(0, "", "no engine here", None)) == []
    assert cli_problems(step, CliResult(0, "no engine", "", None)) == ["stderr lacks 'no engine'"]


def test_cli_runs_in_the_data_folder(tmp_path: Path) -> None:
    cli = Cli(Install(Target.SOURCE, Path(sys.executable)), tmp_path, {})
    result = cli.run(("-c", "import os; print(os.getcwd())"))
    assert Path(result.stdout.strip()).resolve() == tmp_path.resolve()


def test_cli_writes_the_stdin_text_and_then_closes_it(tmp_path: Path) -> None:
    cli = Cli(Install(Target.SOURCE, Path(sys.executable)), tmp_path, {})
    script = "import sys; print(sys.stdin.read().upper())"
    assert cli.run(("-c", script), stdin="abc").stdout.strip() == "ABC"
    assert cli.run(("-c", script)).stdout.strip() == ""


HELD_ANSWER = (
    "import sys, threading, time\n"
    "sys.stdin.readline()\n"
    "ends = threading.Thread(target=sys.stdin.read, daemon=True)\n"
    "ends.start()\n"
    "time.sleep(0.8)\n"
    "print('answer' if ends.is_alive() else 'stdin closed early', flush=True)\n"
    "ends.join()\n"
    "print('end of stdin')\n"
)


def test_cli_holds_stdin_open_until_the_output_shows_the_text(tmp_path: Path) -> None:
    cli = Cli(Install(Target.SOURCE, Path(sys.executable)), tmp_path, {})
    result = cli.run(("-c", HELD_ANSWER), stdin="ask\n", stdin_until="answer")
    assert (result.rc, result.stdout.split()) == (0, ["answer", "end", "of", "stdin"])


def test_cli_stdin_until_runs_past_a_command_that_exits_without_the_text(tmp_path: Path) -> None:
    cli = Cli(Install(Target.SOURCE, Path(sys.executable)), tmp_path, {})
    result = cli.run(
        ("-c", "print('bye'); import sys; sys.exit(4)"), stdin="x", stdin_until="never"
    )
    assert (result.rc, result.stdout.strip()) == (4, "bye")


def test_cli_stdin_until_fails_on_the_timeout_when_the_text_never_comes(tmp_path: Path) -> None:
    cli = Cli(Install(Target.SOURCE, Path(sys.executable)), tmp_path, {})
    with pytest.raises(subprocess.TimeoutExpired):
        cli.run(("-c", "import sys; sys.stdin.read()"), stdin="x", stdin_until="never", timeout=1)


def test_cli_stdin_until_fails_on_the_timeout_when_the_command_does_not_end(tmp_path: Path) -> None:
    cli = Cli(Install(Target.SOURCE, Path(sys.executable)), tmp_path, {})
    script = "import time; print('answer', flush=True); time.sleep(30)"
    with pytest.raises(subprocess.TimeoutExpired):
        cli.run(("-c", script), stdin="x", stdin_until="answer", timeout=2)


def test_cli_leaves_unparsable_output_unparsed(tmp_path: Path) -> None:
    cli = Cli(Install(Target.SOURCE, Path(sys.executable)), tmp_path, {})
    result = cli.run(("-c", "import sys; print('plain'); sys.exit(3)"), json_output=True)
    assert (result.rc, result.stdout.strip(), result.parsed) == (3, "plain", None)


HOLD = "import time; open('held.txt', 'w').write('lamp lit'); time.sleep(1.5)"


def test_cli_keeps_the_poll_of_the_watch_that_shows_the_text(tmp_path: Path) -> None:
    cli = Cli(Install(Target.SOURCE, Path(sys.executable)), tmp_path, {})
    watch = Watch((CAT, str(tmp_path / "held.txt")), ("lamp",))
    result = cli.run(("-c", HOLD + "; print('done')"), watch=watch)
    assert (result.rc, result.stdout.strip(), result.watched) == (0, "done", "lamp lit")


def test_cli_keeps_the_last_poll_of_a_watch_that_never_shows_the_text(tmp_path: Path) -> None:
    cli = Cli(Install(Target.SOURCE, Path(sys.executable)), tmp_path, {})
    watch = Watch((sys.executable, "-c", "print('quiet')"), ("lamp",))
    result = cli.run(("-c", "import time; time.sleep(0.5)"), watch=watch)
    assert result.watched.strip() == "quiet"
    step = _cli_step(watch=watch)
    assert cli_problems(step, result) == [
        "the watch command never showed 'lamp' while the command ran"
    ]
    assert cli_problems(step, CliResult(0, "", "", None, "a lamp")) == []


def test_a_watched_command_that_runs_past_its_timeout_is_a_failure(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    watch = Watch((CAT, str(tmp_path / "none")), ("lamp",))
    step = Step(
        kind=StepKind.CLI, argv=("-c", "import time; time.sleep(30)"), timeout=1, watch=watch
    )
    with pytest.raises(StepFailure, match=r"step 1: the command ran past 1 s"):
        run_scenario(_scenario(step), install, tmp_path / "out")


def test_a_watched_step_writes_the_poll_as_evidence(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    watch = Watch((sys.executable, "-c", "print('seen lamp')"), ("lamp",))
    step = Step(kind=StepKind.CLI, argv=("-c", "import time; time.sleep(0.5)"), watch=watch)
    run_scenario(_scenario(step), install, tmp_path)
    assert (tmp_path / "unit_driver" / "1.watch").read_text(encoding="utf-8").strip() == "seen lamp"


def test_a_step_with_stdin_until_runs_the_scenario_with_stdin_held_open(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    step = Step(
        kind=StepKind.CLI,
        argv=("-c", HELD_ANSWER),
        stdin="ask\n",
        stdin_until="answer",
        stdout_contains=("answer",),
        stdout_not_contains=("closed early",),
    )
    run_scenario(_scenario(step), install, tmp_path)


def _on(monkeypatch: pytest.MonkeyPatch, host_os: str, arch: str) -> None:
    monkeypatch.setattr(driver, "this_host", lambda: (host_os, arch))


@pytest.mark.parametrize(("host_os", "arch"), [("linux", "x86_64"), ("macos", "x86_64")])
def test_a_scenario_for_the_m3_is_skipped_on_any_other_machine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, host_os: str, arch: str
) -> None:
    _on(monkeypatch, host_os, arch)
    step = Step(kind=StepKind.CLI, argv=("-c", "raise SystemExit(9)"))
    scenario = replace(_scenario(step), host="macos-m3")
    with pytest.raises(CellSkipped, match=r"runs on the owner's M3"):
        run_scenario(scenario, Install(Target.SOURCE, Path(sys.executable)), tmp_path)


def test_a_scenario_for_the_m3_runs_on_the_m3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _on(monkeypatch, "macos", "arm64")
    step = Step(kind=StepKind.CLI, argv=("-c", "print('lamp')"), stdout_contains=("lamp",))
    scenario = replace(_scenario(step), host="macos-m3")
    run_scenario(scenario, Install(Target.SOURCE, Path(sys.executable)), tmp_path)


def test_this_host_names_the_system_and_chip_of_a_host_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(driver.sys, "platform", "darwin")
    monkeypatch.setattr(driver.platform, "machine", lambda: "arm64")
    assert this_host() == ("macos", "arm64")
    monkeypatch.setattr(driver.sys, "platform", "win32")
    monkeypatch.setattr(driver.platform, "machine", lambda: "AMD64")
    assert this_host() == ("windows", "x86_64")


def test_the_source_install_points_next_to_the_interpreter() -> None:
    suffix = ".exe" if sys.platform == "win32" else ""
    assert Install.source().executable == Path(sys.executable).parent / f"lilbee{suffix}"
    assert Install.frozen(Path("/x/lilbee")).target is Target.FROZEN


@pytest.mark.skipif(sys.platform == "win32", reason="a Windows machine runs these cells")
def test_a_cell_for_a_windows_host_is_refused_on_another_machine(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    windows = next(s for s in load_scenarios() if s.host == HostKind.WINDOWS_NVIDIA)
    with pytest.raises(NotSupportedYet, match="windows-nvidia cells run on a Windows host"):
        run_scenario(windows, install, tmp_path)


def test_a_scenario_cannot_put_no_color_on_the_terminal(tmp_path: Path) -> None:
    env = terminal_env(tmp_path, {"NO_COLOR": "1", "A": "b"})
    assert env["A"] == "b"
    assert env["LILBEE_DATA"] == str(tmp_path)
    assert "NO_COLOR" not in env


def test_the_terminal_environment_keeps_the_windows_variables_that_a_process_needs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SYSTEMROOT", "C:\\Windows")
    monkeypatch.setenv("LOCALAPPDATA", "C:\\Users\\e2e\\AppData\\Local")
    env = tui_env(tmp_path)
    assert (env["SYSTEMROOT"], env["LOCALAPPDATA"]) == (
        "C:\\Windows",
        "C:\\Users\\e2e\\AppData\\Local",
    )


def test_the_terminal_environment_passes_the_hub_token_only_when_one_is_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_unit")
    assert tui_env(tmp_path)["HF_TOKEN"] == "hf_unit"
    monkeypatch.delenv("HF_TOKEN")
    assert "HF_TOKEN" not in tui_env(tmp_path)


@needs_tmux
def test_a_wait_text_that_was_already_on_the_screen_does_not_end_the_wait(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(CAT))
    shown = Step(kind=StepKind.TUI, keys=("literal:done", "Enter"), wait_for="done", timeout=10)
    again = Step(kind=StepKind.TUI, keys=("literal:other",), wait_for="done", timeout=2)
    with pytest.raises(StepFailure, match="'done' is not on the screen after 2 s"):
        run_scenario(_scenario(shown, again), install, tmp_path)


class FrameTerminal(Terminal):
    """A terminal that shows the given frames one capture after the other, then the last one."""

    def __init__(self, *frames: str) -> None:
        super().__init__(Path("unused"), {}, "frames")
        self._frames = list(frames)

    def screen(self) -> str:
        return self._frames.pop(0) if len(self._frames) > 1 else self._frames[0]

    def start(self, size: tuple[int, int], argv: tuple[str, ...] = ()) -> None:
        raise NotImplementedError

    def _type(self, key: str) -> None:
        raise NotImplementedError

    def has_exited(self, timeout: float) -> bool:
        raise NotImplementedError

    def exit_status(self) -> int:
        raise NotImplementedError

    def quit(self) -> None:
        raise NotImplementedError


def test_a_wait_returns_a_settled_screen_that_still_shows_its_text() -> None:
    terminal = FrameTerminal("rows", "", "", "rows")
    assert terminal.wait_for("rows", timeout=10) == "rows"


def _judged(terminal: Terminal, step: Step, before: str) -> tuple[str, list[str]]:
    """The screen that the runner judges after the keys, and what flashed on the way."""
    flashes = driver.Flashes(step, before)
    screen = driver.Run.screen_after_keys(SimpleNamespace(tui=terminal), step, before, flashes)
    return screen, list(flashes.problems)


def test_a_wait_reads_the_settled_screen_and_not_the_first_that_shows_its_text() -> None:
    terminal = FrameTerminal("row", "row row", "row row")
    assert terminal.wait_until(lambda screen: "" if "row" in screen else "none", 10) == "row row"


LOADING_WORD = re.compile(r"\b(re)?loading\b", re.IGNORECASE)
# The product texts with the word that need no mark, each with its reason.
NO_LOADING_MARK = {
    "CHAT_ENGINE_LOADING": "answers a prompt sent while CHAT_INPUT_ENGINE_LOADING, a mark, shows",
    "FLEET_RELOADING": "answers a prompt sent while CHAT_INPUT_RELOADING, a mark, shows",
    "COMPAT_MODAL_BODY": "asks about a later download; nothing loads",
}
PRODUCT_LOADING_TEXTS = {
    name: text
    for name, text in vars(msg).items()
    if isinstance(text, str) and name.isupper() and LOADING_WORD.search(text)
}


def _marks_in(text: str) -> list[str]:
    """The loading marks that a product text shows once its fields are filled."""
    shown = re.sub(r"\{\w+\}", "7", text)
    return [mark for mark in driver.LOADING_MARKS if mark in shown]


@pytest.mark.parametrize("name", sorted(PRODUCT_LOADING_TEXTS))
def test_each_loading_text_of_the_product_shows_a_mark_or_has_a_reason(name: str) -> None:
    assert bool(_marks_in(PRODUCT_LOADING_TEXTS[name])) is (name not in NO_LOADING_MARK)


def test_the_loading_marks_and_their_exceptions_name_product_texts() -> None:
    assert "" not in driver.LOADING_MARKS
    assert set(driver.LOADING_TEXTS) <= set(PRODUCT_LOADING_TEXTS.values())
    assert set(NO_LOADING_MARK) <= set(PRODUCT_LOADING_TEXTS)


@pytest.mark.parametrize("mark", driver.LOADING_MARKS)
def test_a_screen_with_a_loading_mark_is_never_judged(mark: str) -> None:
    # The awaited text and the mark hold still together before the list is filled.
    terminal = FrameTerminal(*[f"tabs {mark}"] * 4, "tabs listed")
    step = Step(kind=StepKind.TUI, keys=("m",), wait_for="tabs", timeout=10)
    assert _judged(terminal, step, "chat") == ("tabs listed", [])


def test_a_step_that_asks_for_the_loading_mark_is_judged_on_it() -> None:
    mark = driver.LOADING_MARKS[-1]
    step = Step(kind=StepKind.TUI, keys=("n",), wait_for=mark, timeout=10)
    assert _judged(FrameTerminal(mark), step, "rows") == (mark, [])


def _stub_run(terminal: Terminal) -> SimpleNamespace:
    run = SimpleNamespace(
        tui=terminal,
        tui_started=True,
        corpus=CORPUS_DIR,
        last_screen="",
        write=lambda *args: None,
        fail=lambda index, problems: StepFailure("; ".join(problems)),
    )
    run.screen_before_keys = partial(Run.screen_before_keys, run)
    run.screen_after_keys = partial(Run.screen_after_keys, run)
    return run


class KeyTerminal(FrameTerminal):
    """Shows the frames `before`, and from the first key on the frames `after`."""

    def __init__(self, before: tuple[str, ...], after: tuple[str, ...]) -> None:
        super().__init__(*before)
        self._after = after

    def _type(self, key: str) -> None:
        self._frames = list(self._after)


def _run_keys(step: Step, before: tuple[str, ...], after: tuple[str, ...]) -> str:
    """Run a whole key step of the runner; the screen that it judged."""
    run = _stub_run(KeyTerminal(before, after))
    Run.tui_step(run, 1, step)
    return str(run.last_screen)


def test_a_key_step_judges_the_screen_that_its_key_made() -> None:
    step = Step(kind=StepKind.TUI, keys=("x",), wait_for="saved", timeout=10)
    assert _run_keys(step, ("menu",), ("menu", "saved")) == "saved"


@pytest.mark.parametrize(
    "before",
    [
        pytest.param(("tabs", "tabs row"), id="caught-while-it-draws"),
        pytest.param(("tabs loading…", "tabs loading…", "tabs row"), id="caught-while-it-loads"),
    ],
)
def test_a_row_that_was_still_to_come_is_no_effect_of_a_dead_key(before: tuple[str, ...]) -> None:
    step = Step(kind=StepKind.TUI, keys=("x",), wait_for="row", timeout=2)
    with pytest.raises(StepFailure, match="'row' is not on the screen after 2 s"):
        _run_keys(step, before, (before[-1],))


def test_a_key_step_fails_on_a_forbidden_text_that_shows_and_leaves() -> None:
    step = Step(
        kind=StepKind.TUI,
        keys=("x",),
        wait_for="saved",
        screen_not_contains=("error",),
        timeout=10,
    )
    with pytest.raises(StepFailure, match="screen holds 'error'"):
        _run_keys(step, ("menu",), ("error", "saved"))


def test_a_step_with_no_key_does_not_wait_before_it_reads() -> None:
    step = Step(kind=StepKind.TUI, wait_for="rows", timeout=1)
    terminal = FrameTerminal("rows loading…", "rows")
    assert driver.Run.screen_before_keys(_stub_run(terminal), 1, step) == "rows loading…"


def test_keys_are_not_typed_into_a_screen_with_a_loading_mark() -> None:
    terminal = FrameTerminal("rows loading…", "rows loading…", "rows")
    step = Step(kind=StepKind.TUI, keys=("Enter",), wait_for="done", timeout=10)
    assert driver.Run.screen_before_keys(_stub_run(terminal), 1, step) == "rows"


@pytest.mark.parametrize(
    ("step", "message"),
    [
        pytest.param(
            Step(kind=StepKind.TUI, keys=("Enter",), wait_for="rows", timeout=1),
            "before the keys, 'loading…' is still on the screen after 1 s",
            id="still-loading",
        ),
        pytest.param(
            Step(kind=StepKind.TUI, keys=("Escape",), until_gone="modal", timeout=1),
            "'modal' is not on the screen before the keys, so its absence proves nothing",
            id="nothing-to-leave",
        ),
    ],
)
def test_keys_are_refused_on_a_screen_that_can_prove_nothing(step: Step, message: str) -> None:
    frame = "rows loading…" if step.wait_for else "rows"
    with pytest.raises(StepFailure, match=message):
        driver.Run.screen_before_keys(_stub_run(FrameTerminal(frame)), 1, step)


@pytest.mark.parametrize(
    ("step", "frames"),
    [
        pytest.param(
            Step(kind=StepKind.TUI, keys=("x",), wait_for="row", timeout=10),
            ("row",) * 4 + ("row row",),
            id="one-more-of-a-text",
        ),
        pytest.param(
            Step(kind=StepKind.TUI, keys=("x",), until_gone="menu", timeout=10),
            ("menu",) * 4 + ("chat",),
            id="a-text-that-leaves",
        ),
    ],
)
def test_the_screen_from_before_the_keys_is_never_judged(
    step: Step, frames: tuple[str, ...]
) -> None:
    assert _judged(FrameTerminal(*frames), step, frames[0]) == (frames[-1], [])


def _grid(columns: int, width: int, chips: tuple[str, ...], cursor: int = 0) -> str:
    """The Chat tab with one card for each chip, *columns* cards in a row."""
    rows = ["│ 1 Discover │ 2 Chat │", "   ★ Picks", " " + "─" * 70]
    for start in range(0, len(chips), columns):
        cards = [
            ("Model", " pick   chat", f" {chip}", "Q8_0 · 1 GB", "", hint)
            for index, chip in enumerate(chips[start : start + columns], start)
            for hint in [msg.CATALOG_INFO_HINT if index == cursor else ""]
        ]
        rows.append("  " + " ".join(f"╭{'─' * width}╮" for _ in cards))
        for cells in zip(*cards, strict=True):
            rows.append("  " + " ".join(f"│{cell:<{width}}│" for cell in cells))
        rows.append("  " + " ".join(f"╰{'─' * width}╯" for _ in cards))
    return "\n".join(rows)


@pytest.mark.parametrize(
    ("columns", "width"),
    [pytest.param(2, 34, id="80x24"), pytest.param(3, 35, id="120x40")],
)
def test_the_first_card_step_ends_on_the_chip_of_the_first_card_under_the_cursor(
    columns: int, width: int
) -> None:
    grid = partial(_grid, columns, width)
    later = ("not checked",) * (columns - 1)
    refused = grid(("won't run", *later, "fits"))
    cursor_on_a_later_row = grid(("fits", *later, "fits"), cursor=columns)
    fits = grid(("fits", *later, "not checked"))
    step = Step(kind=StepKind.TUI, first_card="fits", timeout=10)
    frames = (refused,) * 3 + (cursor_on_a_later_row,) * 3 + (fits,)
    assert _judged(FrameTerminal(*frames), step, "") == (fits, [])


@pytest.mark.parametrize("screen", ["no cards", _grid(2, 34, ("not checked", "fits"))])
def test_the_first_card_step_fails_while_the_first_card_has_another_chip(screen: str) -> None:
    step = Step(kind=StepKind.TUI, first_card="fits", timeout=1)
    with pytest.raises(StepFailure, match="the first card does not show 'fits' under the cursor"):
        _judged(FrameTerminal(screen), step, "")


@pytest.mark.parametrize(
    ("before", "frames", "problems"),
    [
        pytest.param("menu", ("error", "saved"), ["screen holds 'error'"], id="shows-and-leaves"),
        pytest.param(
            "error", ("menu", "error", "saved"), ["screen holds 'error'"], id="comes-back"
        ),
        pytest.param("error", ("error", "saved"), [], id="old-screen-leaves"),
        pytest.param(
            "menu", ("None", "saved"), ["the screen shows the word None"], id="guard-that-leaves"
        ),
    ],
)
def test_a_forbidden_text_that_shows_after_the_keys_fails_the_step(
    before: str, frames: tuple[str, ...], problems: list[str]
) -> None:
    step = Step(
        kind=StepKind.TUI,
        keys=("x",),
        wait_for="saved",
        screen_not_contains=("error",),
        timeout=10,
    )
    assert _judged(FrameTerminal(*frames), step, before) == ("saved", problems)


def test_the_first_screen_that_shows_the_evidence_is_judged_once() -> None:
    # A later redraw would correct the screen: the runner does not read again for it.
    terminal = FrameTerminal(*["saved wrong"] * 3, "saved right")
    step = Step(
        kind=StepKind.TUI, keys=("x",), wait_for="saved", screen_contains=("right",), timeout=10
    )
    screen, _ = _judged(terminal, step, "menu")
    assert driver.screen_problems(step, screen) == ["screen lacks 'right'"]


def test_the_screen_between_two_keys_is_not_judged() -> None:
    step = Step(
        kind=StepKind.TUI,
        keys=("o", "r"),
        wait_for="saved",
        screen_contains=("right",),
        timeout=10,
    )
    terminal = FrameTerminal(*["saved"] * 4, "saved right")
    assert _judged(terminal, step, "menu") == ("saved right", [])


NOTICE_PROGRAM = (
    "import time\n"
    "print('saved', flush=True)\n"
    "{until_cleared}\n"
    "print('\\x1b[2J\\x1b[H', end='', flush=True)\n"
    "{until_shown_again}\n"
    "print('saved', flush=True)\n"
    "input()\n"
)


@needs_tmux
def test_a_step_waits_for_an_earlier_notice_to_leave_before_it_sends_its_keys(
    tmp_path: Path,
) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    again = Step(kind=StepKind.TUI, keys=("Enter",), wait_for="saved", timeout=8)

    def first(until_cleared: str, until_shown_again: str) -> Step:
        program = NOTICE_PROGRAM.format(
            until_cleared=until_cleared, until_shown_again=until_shown_again
        )
        return Step(kind=StepKind.TUI, argv=("-c", program), wait_for="saved", timeout=20)

    # The key replaces the first notice with the second, so the count never grows.
    with pytest.raises(StepFailure, match="'saved' is not on the screen after 8 s"):
        run_scenario(_scenario(first("input()", "pass"), again), install, tmp_path / "counted")
    # The first notice leaves by itself, and the key shows the second.
    gone = _scenario(first("time.sleep(3)", "input()"), replace(again, wait_gone=True))
    run_scenario(gone, install, tmp_path / "gone")
    stays = replace(again, wait_gone=True, wait_for="=", timeout=1)
    program = Step(kind=StepKind.TUI, argv=("-c", "print('='); input()"), wait_for="=", timeout=20)
    with pytest.raises(StepFailure, match="'=' is still on the screen after 1 s"):
        run_scenario(_scenario(program, stays), install, tmp_path / "stays")


TERMINAL_PROGRAM = (
    "import sys; print('terminal', sys.stdin.isatty() and sys.stdout.isatty(), 6 * 7); input()"
)


@needs_tmux
def test_a_terminal_runs_the_command_that_its_step_names_with_a_tty(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    start = Step(
        kind=StepKind.TUI,
        argv=("-c", TERMINAL_PROGRAM),
        wait_for="terminal True 42",
        screen_contains=("terminal True 42",),
        timeout=20,
    )
    end = Step(kind=StepKind.TUI, keys=("Enter",), exited=True, timeout=20)
    run_scenario(_scenario(start, end), install, tmp_path)
    folder = tmp_path / "unit_driver"
    shown = (folder / "1.terminal").read_text(encoding="utf-8")
    assert shown.startswith(f"{sys.executable} -c ")
    assert "6 * 7" in shown
    assert "terminal True 42" in (folder / "1.screen.txt").read_text(encoding="utf-8")


@needs_tmux
def test_a_terminal_command_that_prints_other_text_fails_the_wait(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    step = Step(
        kind=StepKind.TUI,
        argv=("-c", "print('nothing useful'); input()"),
        wait_for="answer",
        timeout=2,
    )
    with pytest.raises(StepFailure, match="'answer' is not on the screen"):
        run_scenario(_scenario(step), install, tmp_path)


def test_the_cli_environment_drops_no_color(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("E2E_KEPT", "yes")
    env = process_env(tmp_path)
    assert "NO_COLOR" not in env
    assert env["E2E_KEPT"] == "yes"
    assert env["LILBEE_DATA"] == str(tmp_path)


OPTION_ERROR = "Cannot use --global with --data-dir"
FAILS_WITH_AN_OPTION_ERROR = f"""
import typer
app = typer.Typer()
@app.command()
def main() -> None:
    raise typer.BadParameter({OPTION_ERROR!r})
app()
"""


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("COLUMNS", "30"),
        ("FORCE_COLOR", "1"),
        ("GITHUB_ACTIONS", "true"),
        ("PY_COLORS", "1"),
        ("TERMINAL_WIDTH", "30"),
        ("TTY_COMPATIBLE", "1"),
    ],
)
def test_a_command_writes_the_same_plain_error_on_every_machine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, value: str
) -> None:
    for variable in driver.OUTPUT_STYLE_ENV:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv(name, value)
    install = Install(Target.SOURCE, Path(sys.executable))
    done = Cli(install, tmp_path, {}).run(("-c", FAILS_WITH_AN_OPTION_ERROR))
    assert done.rc == 2
    assert OPTION_ERROR in done.stderr
    # A value that the scenario itself sets still reaches the command.
    print_value = ("-c", f"import os; print(os.environ.get({name!r}))")
    shown = Cli(install, tmp_path, {name: value}).run(print_value)
    assert shown.rc == 0
    assert shown.stdout.strip() == value


def test_the_tui_environment_holds_only_what_it_needs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("E2E_SECRET_TOKEN", "hunter2")
    monkeypatch.setenv("HOME", "/home/e2e")
    env = tui_env(tmp_path)
    assert env["HOME"] == "/home/e2e"
    assert env["TERM"] == "xterm-256color"
    assert env["LILBEE_DATA"] == str(tmp_path)
    assert "NO_COLOR" not in env
    assert "E2E_SECRET_TOKEN" not in env
    assert set(env) <= {*TUI_ENV_KEYS, "LILBEE_DATA", "TERM"}


def _scenario(*steps: Step, setup: Setup | None = None) -> Scenario:
    return Scenario(
        id="unit:driver",
        source=Path("t.toml"),
        declared_covers=("cli:version",),
        steps=steps,
        setup=setup or Setup(),
    )


COUNTER = (
    "import json, os, pathlib; "
    "p = pathlib.Path(os.environ['LILBEE_DATA'], 'n'); "
    "n = int(p.read_text()) + 1 if p.exists() else 1; p.write_text(str(n)); "
    "print(json.dumps({'n': n}))"
)


WRITE_FILE = "open('note.txt', 'w').write('lamp')"


def _file_step(*checks: FileCheck, code: str = WRITE_FILE) -> Step:
    return Step(kind=StepKind.CLI, argv=("-c", code), file_checks=checks)


@pytest.mark.parametrize(
    ("check", "message"),
    [
        (FileCheck("note.txt", ("lamp",)), None),
        (FileCheck("gone.txt", absent=True), None),
        (FileCheck("note.txt", ("bell",)), "file note.txt lacks 'bell'"),
        (FileCheck("missing.txt"), "file missing.txt is missing"),
        (FileCheck("note.txt", absent=True), "file note.txt exists"),
    ],
)
def test_a_file_check_reads_the_data_folder_after_the_step(
    tmp_path: Path, check: FileCheck, message: str | None
) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    if message is None:
        run_scenario(_scenario(_file_step(check)), install, tmp_path)
        return
    with pytest.raises(StepFailure, match=re.escape(message)):
        run_scenario(_scenario(_file_step(check)), install, tmp_path)


def test_data_in_a_scenario_env_value_is_the_data_folder(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    code = "import os; print(os.environ['E2E_WHERE'] == os.getcwd() + '/moved')"
    step = Step(kind=StepKind.CLI, argv=("-c", code), stdout_contains=("True",))
    run_scenario(_scenario(step, setup=Setup(env={"E2E_WHERE": "{data}/moved"})), install, tmp_path)


def test_small_disk_in_a_scenario_env_value_is_the_folder_the_host_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(driver.SMALL_DISK_ENV, str(tmp_path))
    monkeypatch.setattr(driver.shutil, "disk_usage", lambda _: SimpleNamespace(free=4 * 2**20))
    assert driver.expand_env_value("{small_disk}/models", tmp_path) == f"{tmp_path}/models"


def test_small_disk_on_a_big_file_system_fails_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(driver.SMALL_DISK_ENV, str(tmp_path))
    free = driver.SMALL_DISK_MAX_FREE
    monkeypatch.setattr(driver.shutil, "disk_usage", lambda _: SimpleNamespace(free=free))
    folder = re.escape(str(tmp_path))
    expected = rf"LILBEE_E2E_SMALL_DISK names {folder}, which has 300 MB free"
    with pytest.raises(StepFailure, match=expected):
        driver.expand_env_value("{small_disk}/models", tmp_path)


def test_small_disk_that_does_not_exist_fails_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gone = tmp_path / "no-such-mount"
    monkeypatch.setenv(driver.SMALL_DISK_ENV, str(gone))
    expected = rf"LILBEE_E2E_SMALL_DISK names {re.escape(str(gone))}, which cannot be read"
    with pytest.raises(StepFailure, match=expected):
        driver.expand_env_value("{small_disk}/models", tmp_path)


def test_small_disk_without_a_named_folder_fails_the_scenario(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(driver.SMALL_DISK_ENV, raising=False)
    with pytest.raises(StepFailure, match="LILBEE_E2E_SMALL_DISK to name a folder"):
        driver.expand_env_value("{small_disk}/models", tmp_path)


def test_path_in_a_scenario_env_value_is_the_path_of_this_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PATH", f"{os.environ['PATH']}{os.pathsep}/marker-tail")
    install = Install(Target.SOURCE, Path(sys.executable))
    code = (
        "import os; "
        "print(os.environ['E2E_PATH'] == os.getcwd() + '/bin:' + os.environ['PATH'] "
        "and os.environ['PATH'].endswith('/marker-tail'))"
    )
    step = Step(kind=StepKind.CLI, argv=("-c", code), stdout_contains=("True",))
    setup = Setup(env={"E2E_PATH": "{data}/bin:{path}"})
    run_scenario(_scenario(step, setup=setup), install, tmp_path)


def test_a_write_step_makes_a_file_in_the_data_folder_for_the_next_step(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    write = Step(kind=StepKind.WRITE, path="sub/note.txt", text="lamp at dusk")
    read = _file_step(FileCheck("sub/note.txt", ("lamp at dusk",)), code="pass")
    run_scenario(_scenario(write, read), install, tmp_path)


def test_a_file_that_no_write_step_made_is_missing_for_the_next_step(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    read = _file_step(FileCheck("sub/note.txt", ("lamp at dusk",)), code="pass")
    with pytest.raises(StepFailure, match=re.escape("file sub/note.txt is missing")):
        run_scenario(_scenario(read), install, tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="a symlink needs a privilege on Windows")
def test_the_data_folder_env_value_names_the_folder_under_a_symlinked_temp_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """macOS keeps its temp root behind a symlink, and a child process reads its cwd resolved."""
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    monkeypatch.setattr(tempfile, "tempdir", str(link))
    install = Install(Target.SOURCE, Path(sys.executable))
    code = "import os; print(os.environ['E2E_WHERE'] == os.getcwd() + '/moved')"
    step = Step(kind=StepKind.CLI, argv=("-c", code), stdout_contains=("True",))
    setup = Setup(env={"E2E_WHERE": "{data}/moved"})
    run_scenario(_scenario(step, setup=setup), install, tmp_path / "out")


def test_a_polled_step_repeats_until_its_checks_hold(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    reached = JsonCheck("n", JsonOp.EQUALS, 3)
    step = Step(kind=StepKind.CLI, argv=("-c", COUNTER), json=True, json_checks=(reached,), poll=20)
    run_scenario(_scenario(step), install, tmp_path)
    assert (tmp_path / "unit_driver" / "1.stdout").read_text(encoding="utf-8").strip() == '{"n": 3}'


def test_a_polled_step_that_never_holds_fails_with_its_last_output(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    never = JsonCheck("n", JsonOp.EQUALS, 999)
    step = Step(kind=StepKind.CLI, argv=("-c", COUNTER), json=True, json_checks=(never,), poll=1)
    with pytest.raises(StepFailure, match=r"after 1 s of polling; last output: \{\"n\": \d+\}"):
        run_scenario(_scenario(step), install, tmp_path)


def test_a_step_without_polling_runs_once(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    never = JsonCheck("n", JsonOp.EQUALS, 999)
    step = Step(kind=StepKind.CLI, argv=("-c", COUNTER), json=True, json_checks=(never,))
    with pytest.raises(StepFailure, match=r"json n is 1, not 999") as failure:
        run_scenario(_scenario(step), install, tmp_path)
    assert "s of polling" not in str(failure.value)


def test_a_scenario_run_keeps_evidence_and_names_it_on_failure(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    step = Step(kind=StepKind.CLI, argv=("-c", "print('hi')"), stdout_contains=("hi",))
    run_scenario(_scenario(step), install, tmp_path)
    folder = tmp_path / "unit_driver"
    assert (folder / "1.stdout").read_text(encoding="utf-8").strip() == "hi"
    assert (folder / "1.cmd").is_file()

    wrong = Step(kind=StepKind.CLI, argv=("-c", "print('hi')"), stdout_contains=("bye",))
    expected = r"unit:driver step 1: stdout lacks 'bye' \(evidence: .*unit_driver\)"
    with pytest.raises(StepFailure, match=expected):
        run_scenario(_scenario(wrong), install, tmp_path)


@needs_tmux
def test_a_scenario_run_drives_a_tui_step_to_the_end(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(CAT))
    steps = (
        Step(kind=StepKind.TUI, keys=("literal:shown", "Enter"), wait_for="shown", timeout=10),
        Step(kind=StepKind.TUI, keys=("C-d",), exited=True, timeout=10),
    )
    run_scenario(_scenario(*steps), install, tmp_path)
    assert "shown" in (tmp_path / "unit_driver" / "1.screen.txt").read_text(encoding="utf-8")


@needs_tmux
def test_a_tui_step_that_fails_a_guard_or_a_wait_or_an_exit_is_a_failure(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(CAT))
    keys = ("literal:value None", "Enter")
    bad = Step(kind=StepKind.TUI, keys=keys, wait_for="value", timeout=10)
    with pytest.raises(StepFailure, match="the screen shows the word None"):
        run_scenario(_scenario(bad), install, tmp_path)
    missing = Step(kind=StepKind.TUI, keys=("literal:x",), wait_for="never", timeout=1)
    with pytest.raises(StepFailure, match="'never' is not on the screen"):
        run_scenario(_scenario(missing), install, tmp_path)
    stays = Step(kind=StepKind.TUI, keys=("literal:y",), exited=True, timeout=1)
    with pytest.raises(StepFailure, match="the TUI is still running after 1 s"):
        run_scenario(_scenario(stays), install, tmp_path)
    settle = Step(kind=StepKind.TUI, keys=("literal:z",), timeout=5)
    run_scenario(_scenario(settle), install, tmp_path)


@needs_terminal
def test_an_exited_tui_step_checks_the_exit_status_of_the_program(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    argv = ("-c", "input(); raise SystemExit(130)")
    end = Step(kind=StepKind.TUI, argv=argv, keys=("Enter",), exited=True, exit_rc=130, timeout=10)
    run_scenario(_scenario(end), install, tmp_path / "ok")
    wrong = replace(end, exit_rc=0)
    with pytest.raises(StepFailure, match="step 1: exit status is 130, expected 0"):
        run_scenario(_scenario(wrong), install, tmp_path / "wrong")


@needs_tmux
def test_a_known_gap_step_passes_while_it_fails_and_fails_once_it_passes(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(CAT))
    shows = Step(kind=StepKind.TUI, keys=("literal:shown", "Enter"), wait_for="shown", timeout=10)
    gap = Step(kind=StepKind.TUI, wait_for="never", timeout=1, known_gap="#1")
    end = Step(kind=StepKind.TUI, keys=("C-d",), exited=True, timeout=10)
    run_scenario(_scenario(shows, gap, end), install, tmp_path / "open")
    note = (tmp_path / "open" / "unit_driver" / "2.known_gap").read_text(encoding="utf-8")
    assert note.startswith("#1: unit:driver step 2: ")
    fixed = replace(gap, wait_for="shown")
    with pytest.raises(StepFailure, match="step 2: known gap #1 is fixed: remove known_gap"):
        run_scenario(_scenario(shows, fixed, end), install, tmp_path / "fixed")


@needs_tmux
def test_a_known_gap_step_whose_text_shows_in_another_case_fails(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(CAT))
    shows = Step(kind=StepKind.TUI, keys=("literal:Cancelled", "Enter"), wait_for="Cancelled")
    gap = Step(kind=StepKind.TUI, wait_for="cancelled", timeout=1, known_gap="#1")
    end = Step(kind=StepKind.TUI, keys=("C-d",), exited=True, timeout=10)
    message = "known gap #1 waits for 'cancelled', which the screen shows in another case"
    with pytest.raises(StepFailure, match=message):
        run_scenario(_scenario(shows, gap, end), install, tmp_path / "case")
    in_the_check = replace(gap, wait_for="", keys=("Enter",), screen_contains=("CANCELLED",))
    with pytest.raises(StepFailure, match="waits for 'CANCELLED'"):
        run_scenario(_scenario(shows, in_the_check, end), install, tmp_path / "checked")


@needs_terminal
def test_a_step_after_an_exit_starts_the_program_again(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    argv = ("-c", "while (line := input()) != 'q': print(line)")
    typed = Step(kind=StepKind.TUI, argv=argv, keys=("literal:before", "Enter"), wait_for="before")
    end = Step(kind=StepKind.TUI, keys=("literal:q", "Enter"), exited=True, exit_rc=0, timeout=10)
    again = Step(
        kind=StepKind.TUI,
        argv=argv,
        keys=("literal:after", "Enter"),
        wait_for="after",
        screen_not_contains=("before",),
        timeout=10,
    )
    run_scenario(_scenario(typed, end, again), install, tmp_path)
    shown = (tmp_path / "unit_driver" / "3.screen.txt").read_text(encoding="utf-8")
    assert "after" in shown


@needs_tmux
def test_a_failed_step_names_itself_and_keeps_the_last_screen(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(CAT))
    missing = Step(
        kind=StepKind.TUI, name="add-pdf", keys=("literal:x",), wait_for="never", timeout=1
    )
    with pytest.raises(StepFailure, match=r"step 1 \(add-pdf\): 'never' is not on the screen"):
        run_scenario(_scenario(missing), install, tmp_path / "wait")
    stays = Step(kind=StepKind.TUI, name="quit", keys=("literal:shown",), exited=True, timeout=1)
    with pytest.raises(StepFailure, match=r"step 1 \(quit\): the TUI is still running"):
        run_scenario(_scenario(stays), install, tmp_path / "exit")
    kept = (tmp_path / "exit" / "unit_driver" / "1.screen.txt").read_text(encoding="utf-8")
    assert "shown" in kept


@needs_tmux
def test_a_key_of_a_tui_step_names_the_corpus_folder(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(CAT))
    corpus = tmp_path / "docs"
    corpus.mkdir()
    step = Step(
        kind=StepKind.TUI,
        keys=("literal:typed {corpus}/a.pdf", "Enter"),
        wait_for="typed",
        timeout=10,
    )
    run_scenario(_scenario(step), install, tmp_path / "out", corpus=corpus)
    evidence = tmp_path / "out" / "unit_driver"
    sent = (evidence / "1.cmd").read_text(encoding="utf-8")
    assert sent == f"literal:typed {corpus}/a.pdf Enter"
    # A long path wraps at the screen width.
    screen = (evidence / "1.screen.txt").read_text(encoding="utf-8").replace("\n", "")
    assert f"{corpus}/a.pdf" in screen


CARD_PROGRAM = (
    "import time\n"
    "print('grid', flush=True)\n"
    "print('close line', flush=True)\n"
    "input()\n"
    "time.sleep(2)\n"
    "{clear}\n"
    "input()\n"
)


@needs_tmux
def test_a_step_waits_for_a_text_to_leave_the_screen_after_its_keys(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))

    def steps(clear: str) -> Scenario:
        start = Step(
            kind=StepKind.TUI,
            argv=("-c", CARD_PROGRAM.format(clear=clear)),
            wait_for="close line",
            timeout=20,
        )
        close = Step(
            kind=StepKind.TUI,
            keys=("Enter",),
            until_gone="close line",
            screen_not_contains=("close line",),
            timeout=8,
        )
        return _scenario(start, close)

    closes = "print('\\x1b[2J\\x1b[H', end='', flush=True)"
    run_scenario(steps(closes), install, tmp_path / "closes")
    with pytest.raises(StepFailure, match="'close line' is still on the screen after 8 s"):
        run_scenario(steps("pass"), install, tmp_path / "stays")


# Shows its tabs with a loading mark after Enter, and the list two seconds later.
LOADING_PROGRAM = (
    "import time\n"
    "print('ready')\n"
    "input()\n"
    "print('\\x1b[2J\\x1b[Htabs loading\\u2026', flush=True)\n"
    "time.sleep(2)\n"
    "print('\\x1b[2J\\x1b[Htabs listed', flush=True)\n"
    "input()\n"
)


@needs_tmux
def test_a_step_is_judged_after_the_loading_mark_leaves_the_terminal(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    start = Step(kind=StepKind.TUI, argv=("-c", LOADING_PROGRAM), wait_for="ready", timeout=20)
    open_list = Step(
        kind=StepKind.TUI,
        keys=("Enter",),
        wait_for="tabs",
        screen_contains=("tabs listed",),
        timeout=20,
    )
    run_scenario(_scenario(start, open_list), install, tmp_path)


@needs_tmux
def test_the_extra_environment_reaches_the_program_and_the_scenario_wins(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    program = "import os; print(os.environ['A'], os.environ['B']); input()"
    step = Step(kind=StepKind.TUI, argv=("-c", program), wait_for="extra scenario", timeout=20)
    scenario = replace(_scenario(step), setup=Setup(env={"B": "scenario"}))
    run_scenario(scenario, install, tmp_path, process_extra={"A": "extra", "B": "extra"})


def test_the_json_ops_filled_and_includes() -> None:
    doc = {"answer": "text", "empty": "", "none": [], "rows": [{"a": 1, "b": 2}, {"a": 3}]}
    assert json_problem(doc, JsonCheck("answer", JsonOp.FILLED)) is None
    assert json_problem(doc, JsonCheck("empty", JsonOp.FILLED)) == "json empty is empty"
    assert json_problem(doc, JsonCheck("none", JsonOp.FILLED)) == "json none is empty"
    assert json_problem(doc, JsonCheck("rows", JsonOp.INCLUDES, {"a": 3})) is None
    assert json_problem(doc, JsonCheck("rows", JsonOp.INCLUDES, {"a": 1, "b": 2})) is None
    expected = "json rows has no item with {'a': 1, 'b': 9}"
    assert json_problem(doc, JsonCheck("rows", JsonOp.INCLUDES, {"a": 1, "b": 9})) == expected
    not_a_list = json_problem(doc, JsonCheck("answer", JsonOp.INCLUDES, {"a": 1}))
    assert not_a_list == "json answer has no item with {'a': 1}"


def test_observed_roles_reads_each_role_and_ignores_a_document_without_them() -> None:
    document = {"roles": [{"role": "chat", "engine": "tei", "model": "m", "format": "gguf"}, {}, 3]}
    assert observed_roles(document) == {"chat": {"engine": "tei", "model": "m"}}
    assert observed_roles({"roles": [{"role": "chat"}]}) == {
        "chat": {"engine": None, "model": None}
    }
    assert observed_roles({"other": 1}) == {}
    assert observed_roles(["not", "a", "document"]) == {}


def test_role_problems_name_the_role_the_engine_and_the_model() -> None:
    document = {"roles": [{"role": "chat", "engine": "llama.cpp", "model": "a"}]}
    assert role_problems((RoleCheck("chat", "llama.cpp", "a"),), document) == []
    wrong = (RoleCheck("chat", "tei", "b"), RoleCheck("embed", "tei", "c"))
    assert role_problems(wrong, document) == [
        "role chat runs on llama.cpp, not tei",
        "role chat model is a, not b",
        "role embed is missing from the engine roles",
    ]


def test_a_role_model_may_be_a_file_of_the_repo_that_the_cell_names() -> None:
    document = {"roles": [{"role": "chat", "engine": "llama.cpp", "model": "r/m/f.gguf"}]}
    assert role_problems((RoleCheck("chat", "llama.cpp", "r/m"),), document) == []
    other = (RoleCheck("chat", "llama.cpp", "r/mm"),)
    assert role_problems(other, document) == ["role chat model is r/m/f.gguf, not r/mm"]


def test_a_cli_step_runs_the_role_checks_on_its_json() -> None:
    step = _cli_step(json=True, role_checks=(RoleCheck("chat", "tei", "m"),))
    doc = {"roles": [{"role": "chat", "engine": "llama.cpp", "model": "m"}]}
    problems = cli_problems(step, CliResult(0, "{}", "", doc))
    assert problems == ["role chat runs on llama.cpp, not tei"]


def test_http_problems() -> None:
    step = Step(
        kind=StepKind.HTTP, route="/x", status=200, json_checks=(JsonCheck("a", JsonOp.EXISTS),)
    )
    assert http_problems(step, 200, {"a": 1}) == []
    assert http_problems(step, 500, {"a": 1}) == ["status is 500, expected 200"]
    assert http_problems(step, 200, {"b": 1}) == ["json path a is missing"]
    assert http_problems(step, 200, None) == ["the body is not JSON"]
    bare = Step(kind=StepKind.HTTP, route="/x", status=204)
    assert http_problems(bare, 204, None) == []


def test_a_setup_writes_config_toml_copies_the_corpus_and_copies_fixture_data(
    tmp_path: Path,
) -> None:
    fixtures = tmp_path / "fixtures"
    (fixtures / "notes" / "documents").mkdir(parents=True)
    (fixtures / "notes" / "documents" / "a.txt").write_text("a", encoding="utf-8")
    (fixtures / "notes" / "config.toml").write_text("top_k = 1\n", encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    config = {"chat_model": "org/m", "engine_choices": {"org/m": "tei"}}
    setup = Setup(data="fixture:notes", config=config, files=("lighthouse-log.pdf",))
    apply_setup(setup, data, fixtures, CORPUS_DIR)
    assert tomllib.loads((data / "config.toml").read_text(encoding="utf-8")) == config
    assert (data / "documents" / "a.txt").read_text(encoding="utf-8") == "a"
    shipped = (CORPUS_DIR / "lighthouse-log.pdf").read_bytes()
    assert (data / "documents" / "lighthouse-log.pdf").read_bytes() == shipped


def test_a_clean_setup_leaves_the_data_folder_empty(tmp_path: Path) -> None:
    apply_setup(Setup(), tmp_path, tmp_path, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_setup_that_names_a_missing_fixture_or_corpus_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(StepFailure, match="the fixture 'nope' is not a folder of"):
        apply_setup(Setup(data="fixture:nope"), tmp_path, tmp_path, tmp_path)
    with pytest.raises(StepFailure, match=r"the corpus file 'gone.pdf' is not in"):
        apply_setup(Setup(files=("gone.pdf",)), tmp_path, tmp_path, tmp_path)


def test_a_cell_whose_setup_fails_still_writes_its_cell_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _a_failed_setup_writes_its_cell_json(monkeypatch, tmp_path)


def _a_cell_this_host_expands() -> Scenario:
    """The first engine cell that does not need a Windows terminal."""
    return next(s for s in load_scenarios() if s.recipe and s.host != "windows-nvidia")


def _a_failed_setup_writes_its_cell_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LILBEE_E2E_HEAD", "abc")
    cell = _a_cell_this_host_expands()
    corpus_path = [p for p in expand(cell) if p.name == "sync-answer"]
    monkeypatch.setattr(driver, "expand", lambda scenario: tuple(corpus_path))
    monkeypatch.setattr(driver, "provision", lambda *args: None)
    empty = tmp_path / "empty"
    empty.mkdir()
    install = Install(Target.SOURCE, Path(CAT))
    with pytest.raises(StepFailure, match=r"the corpus file 'lighthouse-log.pdf' is not in"):
        run_scenario(cell, install, tmp_path / "out", corpus=empty)
    document = json.loads(
        (tmp_path / "out" / cell.id.replace(":", "_") / "cell.json").read_text(encoding="utf-8")
    )
    assert document["head"] == "abc"
    assert document["version"] == ""
    assert document["paths"]["sync-answer"] == "fail"
    assert "the corpus file" in document["failures"]["sync-answer"]


def _cell_of(scenario_id: str) -> Scenario:
    return next(s for s in load_scenarios() if s.id == scenario_id)


def test_provision_installs_the_engines_and_pulls_the_models_of_a_cell(tmp_path: Path) -> None:
    scenario = _cell_of("linux-cpu:tei:cpu:embed")
    install = fake_install(tmp_path, scenario)
    driver.provision(scenario, install, tmp_path / "cell")
    state_file = tmp_path / "cell" / "provision-data" / "fake-state.json"
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert sorted(state["pulled"]) == [
        "Qwen/Qwen3-1.7B-GGUF",
        "Qwen/Qwen3-Embedding-0.6B#safetensors",
        "gpustack/bge-reranker-v2-m3-GGUF",
    ]


def test_an_engine_that_the_product_refuses_skips_the_cell_with_its_notice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LILBEE_E2E_HEAD", "abc")
    scenario = _cell_of("linux-cpu:ovms:cpu:chat")
    install = fake_install(tmp_path, scenario, no_pack=["ovms"])
    with pytest.raises(driver.CellSkipped, match=r"No pack of ovms is published yet"):
        run_scenario(scenario, install, tmp_path / "out")
    document = json.loads(
        (tmp_path / "out" / scenario.id.replace(":", "_") / "cell.json").read_text(encoding="utf-8")
    )
    assert set(document["paths"].values()) == {"skip"}
    assert "No pack of ovms" in document["skipped"]


def test_an_install_that_fails_for_another_reason_is_a_failure(tmp_path: Path) -> None:
    scenario = _cell_of("linux-cpu:ik_llama.cpp:cpu:chat")
    install = Install(Target.SOURCE, Path(CAT))
    with pytest.raises(StepFailure, match=r"engine install ik_llama.cpp: rc is"):
        driver.provision(scenario, install, tmp_path / "cell")


def test_a_cell_whose_expansion_fails_still_writes_its_cell_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LILBEE_E2E_HEAD", "abc")
    cell = _recipe_cell()

    def refuse(scenario: Scenario) -> tuple[Any, ...]:
        raise ScenarioError(f"{scenario.id}: the cell has no model for a role")

    monkeypatch.setattr(driver, "expand", refuse)
    monkeypatch.setattr(driver, "provision", lambda *args: None)
    install = Install(Target.SOURCE, Path(CAT))
    with pytest.raises(StepFailure, match=r"the cell has no model for a role"):
        run_scenario(cell, install, tmp_path / "out", corpus=tmp_path)
    document = json.loads(
        (tmp_path / "out" / cell.id.replace(":", "_") / "cell.json").read_text(encoding="utf-8")
    )
    assert document["paths"] == {}
    assert "the cell has no model for a role" in document["failures"]["expand"]


def test_a_scenario_run_applies_its_setup_to_the_data_folder_the_command_sees(
    tmp_path: Path,
) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    script = (
        "import os, pathlib; root = pathlib.Path(os.environ['LILBEE_DATA']); "
        "print(sorted(p.name for p in (root / 'documents').iterdir()), "
        "(root / 'config.toml').read_text())"
    )
    step = Step(
        kind=StepKind.CLI,
        argv=("-c", script),
        stdout_contains=("['heron-sign.png']", "chat_model"),
    )
    setup = Setup(config={"chat_model": "m"}, files=("heron-sign.png",))
    run_scenario(_scenario(step, setup=setup), install, tmp_path)


def test_a_cli_step_that_runs_past_its_timeout_is_a_failure(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    step = Step(kind=StepKind.CLI, argv=("-c", "import time; time.sleep(30)"), timeout=1)
    with pytest.raises(StepFailure, match=r"step 1: the command ran past 1 s"):
        run_scenario(_scenario(step), install, tmp_path)


@pytest.fixture
def free_port() -> Iterator[Callable[[], int]]:
    """Loopback ports that stay reserved until the test ends."""
    with ExitStack() as held:
        yield lambda: held.enter_context(reserved_port())


posix_only = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in lilbee is a script")


@posix_only
def test_a_serve_step_and_an_http_step_ask_the_server_with_the_token_of_the_data_folder(
    tmp_path: Path, free_port: Callable[[], int]
) -> None:
    install = fake_install(tmp_path)
    steps = (
        Step(kind=StepKind.CLI, argv=("--json", "sync"), json=True),
        Step(kind=StepKind.SERVE, port=free_port(), timeout=30),
        Step(
            kind=StepKind.HTTP,
            method="POST",
            route="/api/ask",
            body={"question": "Marlowe"},
            json_checks=(
                JsonCheck("answer", JsonOp.FILLED),
                JsonCheck("sources", JsonOp.INCLUDES, {"source": "lighthouse-log.pdf"}),
            ),
            timeout=30,
        ),
    )
    setup = Setup(files=("lighthouse-log.pdf",))
    run_scenario(_scenario(*steps, setup=setup), install, tmp_path / "out")
    answer = (tmp_path / "out" / "unit_driver" / "3.response").read_text(encoding="utf-8")
    assert "lighthouse-log.pdf" in answer


@posix_only
def test_an_http_answer_that_breaks_the_expectation_fails_the_step_and_stops_the_server(
    tmp_path: Path, free_port: Callable[[], int]
) -> None:
    install = fake_install(tmp_path)
    port = free_port()
    steps = (
        Step(kind=StepKind.SERVE, port=port, timeout=30),
        Step(kind=StepKind.HTTP, method="POST", route="/api/other", body={"question": "q"}),
    )
    with pytest.raises(StepFailure, match="step 2: status is 404, expected 200"):
        run_scenario(_scenario(*steps), install, tmp_path / "out")
    # macOS does not answer a connect to a held port that nobody listens on.
    with pytest.raises(OSError, match=r"refused|Connection|timed out"):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()


@posix_only
def test_an_http_step_without_a_serve_step_or_a_token_is_a_failure(tmp_path: Path) -> None:
    install = fake_install(tmp_path)
    ask = Step(kind=StepKind.HTTP, route="/api/ask", body={"question": "q"})
    with pytest.raises(StepFailure, match="step 1: an http step needs a serve step before it"):
        run_scenario(_scenario(ask), install, tmp_path / "out")
    idle = tmp_path / "idle"
    idle.write_text("#!/bin/sh\nexec sleep 60\n", encoding="utf-8")
    idle.chmod(0o755)
    server = Server(Install(Target.SOURCE, idle), tmp_path, {}, tmp_path / "serve.log")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = int(listener.getsockname()[1])
        server.start(port, 30)
        try:
            with pytest.raises(StepFailure, match="the server token is not in"):
                server.ask(ask)
        finally:
            server.stop()


@posix_only
def test_a_server_that_exits_or_never_listens_is_a_failure(
    tmp_path: Path, free_port: Callable[[], int]
) -> None:
    exits = tmp_path / "exits"
    exits.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    exits.chmod(0o755)
    dead = Server(Install(Target.SOURCE, exits), tmp_path, {}, tmp_path / "dead.log")
    with pytest.raises(StepFailure, match="the server exited with rc 3 before it took port"):
        dead.start(free_port(), 30)
    sleeps = tmp_path / "sleeps"
    sleeps.write_text("#!/bin/sh\nexec sleep 60\n", encoding="utf-8")
    sleeps.chmod(0o755)
    silent = Server(Install(Target.SOURCE, sleeps), tmp_path, {}, tmp_path / "silent.log")
    try:
        with pytest.raises(StepFailure, match=r"the server did not take port .* within 1 s"):
            silent.start(free_port(), 1)
    finally:
        silent.stop()
    step = Step(kind=StepKind.SERVE, port=free_port(), timeout=30)
    with pytest.raises(StepFailure, match="step 1: the server exited with rc 3"):
        run_scenario(_scenario(step), Install(Target.SOURCE, exits), tmp_path / "out")


@posix_only
def test_a_server_that_ignores_the_stop_signal_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(driver, "SERVER_STOP_TIMEOUT", 1.0)
    stubborn = tmp_path / "stubborn"
    stubborn.write_text("#!/bin/sh\ntrap '' TERM\nwhile true; do sleep 1; done\n", encoding="utf-8")
    stubborn.chmod(0o755)
    server = Server(Install(Target.SOURCE, stubborn), tmp_path, {}, tmp_path / "s.log")
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = int(listener.getsockname()[1])
    try:
        server.start(port, 30)
        server.stop()
        assert server._process is not None
        assert server._process.returncode is not None
    finally:
        listener.close()


def test_stopping_a_server_that_never_started_does_nothing(tmp_path: Path) -> None:
    Server(Install(Target.SOURCE, Path(CAT)), tmp_path, {}, tmp_path / "x.log").stop()


def test_the_head_comes_from_the_environment_or_from_the_checkout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    install = Install(Target.SOURCE, Path(CAT))
    monkeypatch.setenv("LILBEE_E2E_HEAD", "abc")
    assert head_ref(install) == "abc"
    monkeypatch.delenv("LILBEE_E2E_HEAD")
    assert re.fullmatch(r"[0-9a-f]{40}", head_ref(install))
    monkeypatch.setattr(driver, "HERE", tmp_path)
    with pytest.raises(StepFailure, match="set LILBEE_E2E_HEAD"):
        head_ref(install)


def test_a_frozen_build_names_its_head_in_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frozen = Install(Target.FROZEN, Path(CAT))
    monkeypatch.delenv("LILBEE_E2E_HEAD", raising=False)
    with pytest.raises(StepFailure, match="a frozen build does not name its commit"):
        head_ref(frozen)
    monkeypatch.setenv("LILBEE_E2E_HEAD", "def")
    assert head_ref(frozen) == "def"


def _chat_url(data: Path) -> str:
    config = tomllib.loads((data / "config.toml").read_text(encoding="utf-8"))
    return str(config["lm_studio_base_url"])


def test_a_run_with_a_scripted_chat_points_the_config_at_a_server_that_close_stops(
    tmp_path: Path,
) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    setup = Setup(chat=ChatMode.CITED, config={"top_k": 3})
    run = Run(_scenario(setup=setup), install, tmp_path / "evidence", setup)
    url = _chat_url(run.data)
    try:
        config = tomllib.loads((run.data / "config.toml").read_text(encoding="utf-8"))
        assert config["top_k"] == 3
        assert config["chat_model"] == "lm_studio/scripted-writer"
        assert httpx.get(f"{url}/models").status_code == 200
    finally:
        run.close()
    with pytest.raises(httpx.ConnectError):
        httpx.get(f"{url}/models")


def _pier_page(run: Run) -> str:
    """The page the scripted chat of *run* writes for one inbox file."""
    (run.data / "inbox").mkdir(exist_ok=True)
    (run.data / "inbox" / "a.md").write_text("The pier opens at dawn.", encoding="utf-8")
    prompt = (
        "Subject: Pier\nSources:\n- a.md\n\n"
        "Chunks:\n[Chunk 1]:\nThe pier opens at dawn.\n\nWrite the page."
    )
    body = {"messages": [{"role": "user", "content": prompt}]}
    reply = httpx.post(f"{_chat_url(run.data)}/chat/completions", json=body)
    return str(reply.json()["choices"][0]["message"]["content"])


def test_a_scripted_chat_cites_the_files_of_the_inbox_and_logs_in_the_data_folder(
    tmp_path: Path,
) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    setup = Setup(chat=ChatMode.CITED)
    run = Run(_scenario(setup=setup), install, tmp_path / "evidence", setup)
    try:
        assert "The pier opens at dawn. [^src1]" in _pier_page(run)
        log = (run.data / LOG_NAME).read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["label"] for line in log] == ["Pier"]
        assert not (tmp_path / "evidence" / LOG_NAME).exists()
    finally:
        run.close()


def test_a_scripted_chat_of_the_uncited_mode_cites_nothing(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    setup = Setup(chat=ChatMode.UNCITED)
    run = Run(_scenario(setup=setup), install, tmp_path / "evidence", setup)
    try:
        page = _pier_page(run)
        assert "The pier opens at dawn." in page
        assert "[^src" not in page
    finally:
        run.close()


def test_a_run_without_a_scripted_chat_starts_no_server(tmp_path: Path) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    run = Run(_scenario(), install, tmp_path / "evidence", Setup())
    try:
        assert run.chat is None
    finally:
        run.close()


def test_a_closed_run_keeps_every_part_of_the_tui_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    install = Install(Target.SOURCE, Path(sys.executable))
    run = Run(_scenario(), install, tmp_path / "evidence", Setup())
    monkeypatch.setattr(cfg, "data_root", run.data)
    log = tui_log_path()
    log.parent.mkdir()
    log.write_text("new", encoding="utf-8")
    log.with_name(f"{log.name}.1").write_text("old", encoding="utf-8")

    run.close()

    kept = {part.name: part.read_text(encoding="utf-8") for part in run.evidence.iterdir()}
    assert kept == {"tui.log": "new", "tui.log.1": "old"}


def test_a_run_whose_setup_fails_stops_the_scripted_chat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    started: list[ScriptedChat] = []

    class Recorded(ScriptedChat):
        def __init__(self, *args: Any) -> None:
            super().__init__(*args)
            started.append(self)

    monkeypatch.setattr(driver, "ScriptedChat", Recorded)
    install = Install(Target.SOURCE, Path(sys.executable))
    setup = Setup(data="fixture:nope", chat=ChatMode.CITED)
    with pytest.raises(StepFailure, match="the fixture 'nope' is not a folder of"):
        Run(_scenario(setup=setup), install, tmp_path / "evidence", setup, fixtures=tmp_path)
    assert len(started) == 1
    with pytest.raises(httpx.ConnectError):
        httpx.get(f"{started[0].config['lm_studio_base_url']}/models")


@posix_only
def test_the_server_starts_in_the_data_folder_so_a_relative_data_dir_lands_there(
    tmp_path: Path, free_port: Callable[[], int]
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    probe = tmp_path / "probe"
    probe.write_text('#!/bin/sh\npwd > "$LILBEE_DATA/cwd.txt"\nexit 3\n', encoding="utf-8")
    probe.chmod(0o755)
    server = Server(Install(Target.SOURCE, probe), data, {}, tmp_path / "probe.log")
    with pytest.raises(StepFailure, match="the server exited with rc 3"):
        server.start(free_port(), 30)
    assert Path((data / "cwd.txt").read_text(encoding="utf-8").strip()).resolve() == data.resolve()


def _arg_recorder(tmp_path: Path) -> tuple[Path, Path]:
    """A stand-in lilbee that writes its arguments to a file, one on each line, then exits."""
    record = tmp_path / "args.txt"
    script = tmp_path / "record-args"
    script.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$@\" > {record}\nexit 3\n", encoding="utf-8")
    script.chmod(0o755)
    return script, record


@posix_only
def test_the_server_starts_with_the_options_that_the_step_gives_it(
    tmp_path: Path, free_port: Callable[[], int]
) -> None:
    script, record = _arg_recorder(tmp_path)
    server = Server(Install(Target.SOURCE, script), tmp_path, {}, tmp_path / "args.log")
    with pytest.raises(StepFailure, match="the server exited with rc 3"):
        server.start(free_port(), 30, ("--host", "127.0.0.1", "--global"))
    given = record.read_text(encoding="utf-8").splitlines()
    assert given[0] == "serve"
    assert given[3:] == ["--host", "127.0.0.1", "--global"]


@posix_only
def test_a_serve_step_passes_its_options_to_the_server(
    tmp_path: Path, free_port: Callable[[], int]
) -> None:
    script, record = _arg_recorder(tmp_path)
    port = free_port()
    step = Step(
        kind=StepKind.SERVE,
        argv=("serve", "--port", str(port), "--host", "127.0.0.1"),
        port=port,
        timeout=30,
    )
    with pytest.raises(StepFailure, match="step 1: the server exited with rc 3"):
        run_scenario(_scenario(step), Install(Target.SOURCE, script), tmp_path / "out")
    assert record.read_text(encoding="utf-8").splitlines() == [
        "serve",
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
    ]


def _announcing_server(tmp_path: Path) -> Path:
    """A stand-in lilbee that logs where it runs, then listens on the port of its arguments."""
    script = tmp_path / "announce"
    script.write_text(
        f"#!{sys.executable}\n"
        "import socket, sys, time\n"
        "print('Uvicorn running on http://0.0.0.0:' + sys.argv[3], flush=True)\n"
        "s = socket.socket()\n"
        "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)\n"
        "s.bind(('127.0.0.1', int(sys.argv[3])))\n"
        "s.listen()\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


@posix_only
def test_a_serve_step_passes_when_the_log_shows_its_texts(
    tmp_path: Path, free_port: Callable[[], int]
) -> None:
    step = Step(
        kind=StepKind.SERVE,
        port=free_port(),
        log_contains=("Uvicorn running on http://0.0.0.0:",),
        timeout=30,
    )
    install = Install(Target.SOURCE, _announcing_server(tmp_path))
    run_scenario(_scenario(step), install, tmp_path / "out")


@posix_only
def test_a_serve_step_fails_when_the_log_lacks_a_text(
    tmp_path: Path, free_port: Callable[[], int]
) -> None:
    step = Step(
        kind=StepKind.SERVE,
        port=free_port(),
        log_contains=("Uvicorn running on http://127.0.0.1:",),
        timeout=3,
    )
    install = Install(Target.SOURCE, _announcing_server(tmp_path))
    with pytest.raises(StepFailure, match=r"the server log lacks 'Uvicorn running on http://127"):
        run_scenario(_scenario(step), install, tmp_path / "out")
