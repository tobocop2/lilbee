"""The bottom task bar shows a running library upgrade, clipped to its width."""

from __future__ import annotations

from unittest import mock

from textual.app import ComposeResult
from textual.pilot import Pilot
from textual.widgets import Label

from lilbee.cli.tui.widgets.task_bar import TaskBar
from lilbee.cli.tui.widgets.task_bar_controller import TaskBarController
from lilbee.runtime.progress import (
    LibraryUpgradeEvent,
    TableWork,
    UpgradePhase,
    UpgradeTable,
)
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost


class _BarApp(LilbeeAppHost):
    def __init__(self) -> None:
        super().__init__()
        self.task_bar = TaskBarController(self)

    def compose(self) -> ComposeResult:
        yield TaskBar(id="task-bar")


def _running(seconds: float = 12.0) -> LibraryUpgradeEvent:
    return LibraryUpgradeEvent(
        phase=UpgradePhase.TABLE,
        work=TableWork.ADDING_IDS,
        table=UpgradeTable.CHUNKS,
        tables_done=1,
        tables_total=6,
        elapsed_s=seconds,
    )


async def _show_running_on_a_laid_out_bar(app: _BarApp, pilot: Pilot) -> TaskBar:
    """Show a running upgrade, then wait until the bar has a width."""
    bar = app.query_one(TaskBar)
    app.task_bar.show_library_upgrade(_running())
    bar._refresh_display()
    bar.styles.height = 1
    bar.styles.width = "100%"
    assert await wait_until(pilot, lambda: bar.size.width > 0)
    return bar


def _label_text(bar: TaskBar) -> str:
    return str(bar.query_one("#task-status-label", Label)._Static__content)  # type: ignore[attr-defined]


async def test_the_upgrade_line_outranks_a_running_task_and_the_name_returns_after() -> None:
    app = _BarApp()
    async with app.run_test(size=(120, 24)) as pilot:
        await pilot.pause()
        bar = app.query_one(TaskBar)
        bar.add_task("Sync docs", "sync")
        bar.queue.advance()
        app.task_bar.show_library_upgrade(_running())
        bar._refresh_display()
        during = _label_text(bar)
        app.task_bar.show_library_upgrade(LibraryUpgradeEvent(phase=UpgradePhase.DONE))
        bar._refresh_display()
        after = _label_text(bar)

    assert "Tables done: 1 of 6 · adding ids to search chunks · 12 s" in during
    assert "Sync docs" not in during
    assert "Sync docs" in after
    assert "Tables done" not in after


async def test_a_line_longer_than_the_bar_is_clipped_and_keeps_its_seconds() -> None:
    app = _BarApp()
    async with app.run_test(size=(50, 24)) as pilot:
        await pilot.pause()
        bar = await _show_running_on_a_laid_out_bar(app, pilot)
        clipped = bar._upgrade_line()
        room = bar.size.width - 4

    assert clipped is not None
    assert len(clipped) == room
    assert clipped.startswith("Tables done: 1 of 6 · adding ids to")
    assert clipped.endswith("… · 12 s")


async def test_a_line_that_fits_the_bar_is_shown_whole() -> None:
    app = _BarApp()
    async with app.run_test(size=(120, 24)) as pilot:
        await pilot.pause()
        bar = await _show_running_on_a_laid_out_bar(app, pilot)

        assert bar._upgrade_line() == "Tables done: 1 of 6 · adding ids to search chunks · 12 s"


async def test_no_upgrade_leaves_the_bar_without_a_line() -> None:
    app = _BarApp()
    async with app.run_test(size=(120, 24)) as pilot:
        await pilot.pause()
        bar = app.query_one(TaskBar)

        assert bar._upgrade_line() is None
        assert app.task_bar.library_upgrade_line() is None


async def test_a_bar_with_no_width_yet_keeps_the_whole_line() -> None:
    app = _BarApp()
    async with app.run_test(size=(120, 24)) as pilot:
        await pilot.pause()
        bar = app.query_one(TaskBar)
        app.task_bar.show_library_upgrade(_running())
        with mock.patch.object(TaskBar, "size", new=mock.Mock(width=0)):
            whole = bar._upgrade_line()

    assert whole is not None
    assert "…" not in whole


async def test_a_bar_narrower_than_the_seconds_keeps_only_the_seconds() -> None:
    app = _BarApp()
    async with app.run_test(size=(120, 24)) as pilot:
        await pilot.pause()
        bar = app.query_one(TaskBar)
        app.task_bar.show_library_upgrade(_running())
        with mock.patch.object(TaskBar, "size", new=mock.Mock(width=10)):
            narrow = bar._upgrade_line()

    assert narrow == "… · 12 s"


async def test_the_upgrade_line_outranks_the_chat_warm_line() -> None:
    app = _BarApp()
    async with app.run_test(size=(120, 24)) as pilot:
        await pilot.pause()
        bar = app.query_one(TaskBar)
        app.task_bar.show_library_upgrade(_running())
        with mock.patch.object(TaskBar, "_warm_line", return_value="warming up chat"):
            bar._refresh_display()
            shown = _label_text(bar)

    assert "Tables done: 1 of 6" in shown
    assert "warming up chat" not in shown


async def test_a_line_exactly_as_wide_as_the_room_is_shown_whole() -> None:
    app = _BarApp()
    async with app.run_test(size=(120, 24)) as pilot:
        await pilot.pause()
        bar = app.query_one(TaskBar)
        app.task_bar.show_library_upgrade(_running())
        whole = app.task_bar.library_upgrade_line()
        assert whole is not None
        with mock.patch.object(TaskBar, "size", new=mock.Mock(width=len(whole) + 4)):
            fitted = bar._upgrade_line()

    assert fitted == whole


async def test_the_upgrade_line_is_drawn_in_the_primary_colour() -> None:
    app = _BarApp()
    async with app.run_test(size=(120, 24)) as pilot:
        await pilot.pause()
        bar = app.query_one(TaskBar)
        dot_color, summary = bar._status_line(
            [], [], [], 0, "warming up chat", "Tables done: 1 of 6", idle=True
        )

    assert dot_color == "$primary"
    assert summary.plain == "Tables done: 1 of 6"


def test_the_controller_times_the_line_to_now_from_the_event() -> None:
    controller = TaskBarController(mock.MagicMock())
    with mock.patch(
        "lilbee.cli.tui.widgets.task_bar_controller.time.monotonic", side_effect=[100.0, 103.0]
    ):
        controller.show_library_upgrade(_running(12.0))
        line = controller.library_upgrade_line()

    assert line is not None
    assert line.endswith("· 15 s")
