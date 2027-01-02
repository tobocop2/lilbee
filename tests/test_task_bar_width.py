"""At 80 columns the task bar shows no half line and no half hint."""

from __future__ import annotations

from collections.abc import Callable
from unittest import mock

import pytest
from textual.app import ComposeResult
from textual.pilot import Pilot
from textual.widgets import Input

from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.widgets import task_bar
from lilbee.cli.tui.widgets.task_bar import TaskBar
from lilbee.cli.tui.widgets.task_bar_controller import TaskBarController
from lilbee.providers.warm_progress import WarmPhase, WarmProgress
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost

_LONG = "Qwen3 Coder Next 80B Thinking Instruct Heretic Abliterated Uncensored"
_SHORT_REF = "ollama/gemma-3"
_LONG_REF = f"ollama/{_LONG}"
_PHASES = {
    WarmPhase.STARTING: msg.TASKBAR_WARM_STARTING,
    WarmPhase.LOADING_ENGINE: msg.TASKBAR_WARM_LOADING,
    WarmPhase.READING_WEIGHTS: msg.TASKBAR_WARM_READING.format(pct=0),
}


class _BarApp(LilbeeAppHost):
    def __init__(self) -> None:
        super().__init__()
        self.task_bar = TaskBarController(self)

    def compose(self) -> ComposeResult:
        yield Input()
        yield TaskBar(id="task-bar")


def _row_text(app: _BarApp) -> str:
    bar = app.query_one(TaskBar)
    strip = app.screen._compositor.render_strips()[bar.region.y]
    return "".join(segment.text for segment in strip).rstrip()


def _composed_for_its_width(app: _BarApp) -> bool:
    """Whether the bar's line is the one it composed, and cut, for the width it has."""
    bar = app.query_one(TaskBar)
    composed = bar._last_render_fingerprint
    return composed is not None and bar.size.width > 0 and composed[-1] == bar.size.width


async def _drawn(app: _BarApp, pilot: Pilot, ready: Callable[[str], bool]) -> str:
    app.query_one(Input).focus()

    def shown() -> bool:
        # The row holds its words before the bar has a width; only the later line is cut.
        return _composed_for_its_width(app) and ready(_row_text(app))

    assert await wait_until(pilot, shown, timeout=30), _row_text(app)
    return _row_text(app)


async def _warm_row(columns: int, ref: str, phase: WarmPhase) -> str:
    progress = WarmProgress(phase=phase, model_ref=ref, bytes_total=100)
    with (
        mock.patch("lilbee.app.placement.active_chat_warm_snapshot", return_value=progress),
        mock.patch("lilbee.app.placement.chat_engine_ready", return_value=False),
    ):
        app = _BarApp()
        async with app.run_test(size=(columns, 24)) as pilot:
            app.query_one(TaskBar)._refresh_display()
            ends = (_PHASES[phase], msg.TASKBAR_HINT_INPUT)
            return await _drawn(app, pilot, lambda row: row.endswith(ends))


@pytest.mark.parametrize("phase", list(_PHASES))
@pytest.mark.parametrize("ref", [_SHORT_REF, _LONG_REF])
async def test_the_warm_line_keeps_its_phase_and_never_half_a_hint(
    ref: str, phase: WarmPhase
) -> None:
    row = await _warm_row(80, ref, phase)

    assert _PHASES[phase] in row, row
    # The hint follows the phase when the whole of it fits, and is absent when it does not.
    assert row.endswith((_PHASES[phase], msg.TASKBAR_HINT_INPUT)), row
    assert ("…" in row) is (ref == _LONG_REF)


async def test_a_wide_terminal_keeps_the_whole_warm_line_and_the_hint() -> None:
    row = await _warm_row(160, _LONG_REF, WarmPhase.LOADING_ENGINE)

    assert _LONG in row
    assert row.endswith(msg.TASKBAR_HINT_INPUT)


@pytest.mark.parametrize("queued", [0, 1])
async def test_a_long_task_name_is_cut_before_the_hint_is(queued: int) -> None:
    app = _BarApp()
    async with app.run_test(size=(80, 24)) as pilot:
        bar = app.query_one(TaskBar)
        for number in range(1 + queued):
            bar.add_task(f"Downloading {_LONG} {number}", "download")
        bar.queue.advance()
        bar._refresh_display()
        row = await _drawn(app, pilot, lambda row: msg.TASKBAR_HINT_INPUT in row)

    assert row.endswith(msg.TASKBAR_HINT_INPUT), row
    assert "Downloading" in row and "…" in row


async def test_cancelled_tasks_past_the_width_drop_the_hint_whole() -> None:
    app = _BarApp()
    async with app.run_test(size=(80, 24)) as pilot:
        bar = app.query_one(TaskBar)
        with mock.patch.object(TaskBarController, "cancelling_tasks") as cancelling:
            task_id = bar.add_task(f"Downloading {_LONG[:30]}", "download")
            bar.queue.advance()
            task = bar.queue.active_tasks[0]
            cancelling.return_value = [task, task]
            bar._refresh_display()
            row = await _drawn(app, pilot, lambda row: msg.TASKBAR_CANCELLING in row)

    assert task_id
    assert row.endswith("…"), row
    assert "Tasks" not in row.split(msg.TASKBAR_CANCELLING)[-1]


async def test_an_upgrade_line_as_wide_as_the_bar_shows_no_half_hint() -> None:
    line = "Tables done: 1 of 6 · adding ids to search chunks · 12 s"
    with mock.patch.object(TaskBarController, "library_upgrade_line", return_value=line):
        app = _BarApp()
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one(TaskBar)._refresh_display()
            row = await _drawn(app, pilot, lambda row: row.endswith(line))

    assert row.endswith(line), row


async def test_a_bar_that_appears_is_cut_to_its_width_without_waiting_for_a_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(task_bar, "_POLL_INTERVAL_IDLE_S", 3600.0)
    monkeypatch.setattr(task_bar, "_POLL_INTERVAL_ACTIVE_S", 3600.0)
    app = _BarApp()
    async with app.run_test(size=(80, 24)) as pilot:
        bar = app.query_one(TaskBar)
        bar.add_task(f"Downloading {_LONG}", "download")
        bar.queue.advance()
        bar._refresh_display()
        row = await _drawn(app, pilot, lambda row: row.endswith(msg.TASKBAR_HINT_INPUT))

    assert "…" in row, row


_BRACKETS = "Wiki [/x] [red]draft"


async def _task_row(
    columns: int,
    name: str,
    *,
    others: int = 0,
    cancelling: bool = False,
    indeterminate: bool = False,
    running: int = 1,
) -> str:
    """The row for a first task called *name*, with *others* queued or running beside it."""
    app = _BarApp()
    with mock.patch.object(TaskBarController, "cancelling_tasks", return_value=[]) as cancelled:
        async with app.run_test(size=(columns, 24)) as pilot:
            app.query_one(Input).focus()
            await pilot.pause()
            bar = app.query_one(TaskBar)
            first = bar.add_task(name, "download", indeterminate=indeterminate)
            kinds = ("sync", "crawl")
            for number in range(others):
                bar.add_task(f"other {number}", kinds[number])
            bar.queue.advance("download")
            if running == 2:
                bar.queue.advance("sync")
            if not indeterminate:
                bar.update_task(first, 47.3)
            if cancelling:
                cancelled.return_value = list(bar.queue.active_tasks[:1])
            bar._refresh_display()
            # A bar that was hidden has its width, and its second composition, one pause later.
            await pilot.pause()
            await pilot.pause()
            marks = ("1 task", "2 tasks", "47.3%", "…", name)
            return await _drawn(app, pilot, lambda row: any(mark in row for mark in marks))


@pytest.mark.parametrize(
    ("columns", "shown", "hint"),
    [
        (42, "abcdefghijk…", True),
        (41, "abcdefghijklmnopqrstuvwxyz", False),
    ],
)
async def test_the_hint_stays_only_while_the_name_keeps_twelve_columns(
    columns: int, shown: str, hint: bool
) -> None:
    row = await _task_row(columns, "abcdefghijklmnopqrstuvwxyz", indeterminate=True)

    assert shown in row, row
    assert row.endswith(msg.TASKBAR_HINT_INPUT) is hint, row


@pytest.mark.parametrize("columns", [40, 60])
async def test_a_short_name_is_never_cut_to_keep_the_hint(columns: int) -> None:
    row = await _task_row(columns, "gemma-3")

    assert "gemma-3  47.3%" in row, row
    assert "…" not in row, row


async def test_a_queued_count_keeps_a_short_name_whole_where_the_line_fits() -> None:
    row = await _task_row(60, "gemma-3", others=1)

    assert row.endswith("1 task running  ·  gemma-3  ·  1 queued"), row


@pytest.mark.parametrize(
    ("columns", "shown"),
    [(42, "·  gem…  ·  1 queued"), (41, "·  ge…  ·  1 queued"), (40, "·  gemma-3  ·  1 …")],
)
async def test_a_name_gives_way_to_the_queued_count_down_to_three_columns(
    columns: int, shown: str
) -> None:
    row = await _task_row(columns, "gemma-3", others=1)

    assert row.endswith(shown), row


async def test_a_long_name_that_loses_the_hint_keeps_the_queued_count() -> None:
    row = await _task_row(60, _LONG, others=1)

    assert "·  Qwen3 Coder Next 80B " in row, row
    assert row.endswith("…  ·  1 queued"), row


async def test_two_running_tasks_keep_a_short_name() -> None:
    row = await _task_row(40, "gemma-3", others=1, running=2)

    assert row.endswith("2 tasks running  ·  gemma-3"), row


async def test_a_cancelled_task_past_the_width_keeps_the_running_name() -> None:
    row = await _task_row(40, "gemma-3", cancelling=True)

    assert "gemma-3  47.3%" in row, row
    assert msg.TASKBAR_CANCELLING in row and row.endswith("…"), row


async def test_a_long_running_name_is_whole_when_only_the_cancelled_one_overflows() -> None:
    row = await _task_row(100, _LONG, cancelling=True)

    assert f"{_LONG}  47.3%" in row, row
    assert row.endswith("…"), row


@pytest.mark.parametrize("columns", [40, 80])
async def test_a_long_running_name_is_cut_to_keep_its_percentage(columns: int) -> None:
    row = await _task_row(columns, f"{_LONG} {_LONG}", cancelling=True)

    assert "Qwen3 Coder" in row, row
    assert "…  47.3%" in row, row


async def test_a_clipped_name_shows_its_square_brackets_as_text() -> None:
    row = await _task_row(80, f"{_BRACKETS} {_LONG}")

    assert f"{_BRACKETS} " in row and "…" in row, row
