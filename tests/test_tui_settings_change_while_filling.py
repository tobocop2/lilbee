"""A setting that changes while a Settings tab fills still reaches the tab's rows."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator
from unittest.mock import patch

import pytest
from textual.app import App
from textual.widget import Widget
from textual.widgets import Select, Static, TabbedContent
from textual.widgets._select import SelectCurrent

from lilbee.app.themes import DARK_THEMES
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.settings import SettingsScreen, _LazyGroupBody
from lilbee.cli.tui.screens.settings_widgets import SettingRow
from lilbee.core.config import cfg
from tests._async_wait import subtree_mounted, wait_until
from tests._lilbee_app_test_host import settle_workers
from tests._settings_test_app import LazySettingsTestApp
from tests._tui_screen_fixtures import (  # noqa: F401
    _isolated_cfg,
    _patch_chat_setup,
    _settings_gates_open,
    mock_svc,
)

_PANE = "settings-tab-display"
# The longest a widget stays unfinished while the test waits for the screen to act.
_ACT_S = 30.0
# The longest a test waits for its held widget. It outlasts _ACT_S and ends before the test limit.
_REACH_S = 40.0
# How long a widget stays unfinished after an exit starts.
_HOLD_S = 2.0
# The widget whose compose is held, and how to tell it is the theme's own.
_HELD = {
    "row has no editor yet": (SettingRow, lambda widget: widget.id == "row-theme"),
    "dropdown has no label yet": (SelectCurrent, lambda widget: widget.parent.name == "theme"),
}


def _other_theme() -> str:
    return next(theme for theme in DARK_THEMES if theme != cfg.theme)


async def _until_the_screen_acts(app: App, acted: asyncio.Event) -> None:
    # The bound only ends a test whose screen never acts.
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(acted.wait(), _ACT_S)


async def _within_reach(event: asyncio.Event) -> None:
    try:
        await asyncio.wait_for(event.wait(), _REACH_S)
    except TimeoutError:
        pytest.fail("the held widget never composed, so the test never got its turn")


@contextlib.contextmanager
def _held_compose(
    widget_type: type[Widget], is_target, on_held, hold=_until_the_screen_acts
) -> Iterator[asyncio.Event]:
    """Run *on_held* as the target widget composes, and stall it as long as *hold* does.

    Yields the event, also given to *hold*, that is set when the screen repaints
    the rows or starts to wait for the fill.
    """
    compose = widget_type._compose
    refresh = SettingsScreen._refresh_changed_rows
    wait_filled = _LazyGroupBody.wait_filled
    acted = asyncio.Event()
    held = False

    async def run(widget: Widget) -> None:
        nonlocal held
        if not held and is_target(widget):
            held = True
            acted.clear()
            on_held(widget.app)
            await hold(widget.app, acted)
        await compose(widget)

    def note_and_refresh(screen: SettingsScreen) -> None:
        acted.set()
        refresh(screen)

    async def note_and_wait(body: _LazyGroupBody) -> None:
        acted.set()
        await wait_filled(body)

    with (
        patch.object(widget_type, "_compose", run),
        patch.object(SettingsScreen, "_refresh_changed_rows", note_and_refresh),
        patch.object(_LazyGroupBody, "wait_filled", note_and_wait),
    ):
        yield acted


@pytest.mark.parametrize("held", list(_HELD))
async def test_a_change_while_a_tab_fills_reaches_its_rows(held: str) -> None:
    widget_type, is_target = _HELD[held]
    theme = _other_theme()
    app = LazySettingsTestApp()

    def change(host) -> None:
        host.call_later(host.set_setting, "theme", theme)

    with _held_compose(widget_type, is_target, change) as acted:
        async with app.run_test(size=(120, 40)) as pilot:
            await settle_workers(pilot)
            screen = app.screen
            # Only the held tab fills: a walk over the other tabs costs seconds on a loaded host.
            screen.query_one("#settings-tabs", TabbedContent).active = _PANE
            await _within_reach(acted)
            await settle_workers(pilot)

            def shows_the_change() -> bool:
                if not subtree_mounted(screen) or not screen.query("#ed-theme"):
                    return False
                title = screen.query_one("#row-theme .setting-title", Static)
                return screen.query_one(
                    "#ed-theme", Select
                ).value == theme and msg.SETTINGS_SOURCE_USER_PILL in str(title.render())

            assert await wait_until(pilot, shows_the_change)


async def test_an_exit_while_a_changed_tab_fills_is_clean() -> None:
    widget_type, is_target = _HELD["dropdown has no label yet"]
    theme = _other_theme()
    app = LazySettingsTestApp()
    exited = asyncio.Event()

    def change(host) -> None:
        host.call_later(host.set_setting, "theme", theme)

    async def exit_once_the_screen_acts(host: App, acted: asyncio.Event) -> None:
        await _until_the_screen_acts(host, acted)
        host.exit()
        exited.set()
        # The exit must find the widget still unfinished.
        await asyncio.sleep(_HOLD_S)

    with _held_compose(widget_type, is_target, change, exit_once_the_screen_acts):
        async with app.run_test(size=(120, 40)) as pilot:
            await settle_workers(pilot)
            tabs = app.screen.query_one("#settings-tabs", TabbedContent)
            tabs.active = _PANE
            await _within_reach(exited)
            assert await wait_until(pilot, lambda: not app.is_running)
    assert app.return_code == 0
