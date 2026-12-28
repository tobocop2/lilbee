"""A setting that changes while a Settings tab fills still reaches the tab's rows."""

from __future__ import annotations

import asyncio
import contextlib
from unittest.mock import patch

import pytest
from textual.widget import Widget
from textual.widgets import Select, Static, TabbedContent
from textual.widgets._select import SelectCurrent

from lilbee.app.themes import DARK_THEMES
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.settings import SettingsScreen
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
# The longest a widget stays unfinished while the test waits for the screen's refresh.
_HOLD_S = 2.0
_EXIT_AFTER_S = 0.1
# The widget whose compose is held, and how to tell it is the theme's own.
_HELD = {
    "row has no editor yet": (SettingRow, lambda widget: widget.id == "row-theme"),
    "dropdown has no label yet": (SelectCurrent, lambda widget: widget.parent.name == "theme"),
}


def _other_theme() -> str:
    return next(theme for theme in DARK_THEMES if theme != cfg.theme)


@contextlib.contextmanager
def _held_compose(widget_type: type[Widget], is_target, on_held):
    """Run *on_held* as the target widget composes, and stall it until the screen refreshes."""
    compose = widget_type._compose
    refresh = SettingsScreen._refresh_changed_rows
    refreshed = asyncio.Event()
    held = False

    async def run(widget: Widget) -> None:
        nonlocal held
        if not held and is_target(widget):
            held = True
            refreshed.clear()
            on_held(widget.app)
            # A screen that waits for the fill cannot refresh yet, so the hold then times out.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(refreshed.wait(), _HOLD_S)
        await compose(widget)

    def note_and_refresh(screen: SettingsScreen) -> None:
        refreshed.set()
        refresh(screen)

    with (
        patch.object(widget_type, "_compose", run),
        patch.object(SettingsScreen, "_refresh_changed_rows", note_and_refresh),
    ):
        yield


async def _press_to_display_tab(pilot) -> None:
    tabs = pilot.app.screen.query_one("#settings-tabs", TabbedContent)
    for _ in range(tabs.tab_count):
        if tabs.active == _PANE:
            return
        await pilot.press("greater_than_sign")
        await settle_workers(pilot)
    raise AssertionError(f"no key reached {_PANE}")


@pytest.mark.parametrize("held", list(_HELD))
async def test_a_change_while_a_tab_fills_reaches_its_rows(held: str) -> None:
    widget_type, is_target = _HELD[held]
    theme = _other_theme()
    app = LazySettingsTestApp()

    def change(host) -> None:
        host.call_later(host.set_setting, "theme", theme)

    with _held_compose(widget_type, is_target, change):
        async with app.run_test(size=(120, 40)) as pilot:
            await settle_workers(pilot)
            screen = app.screen
            await _press_to_display_tab(pilot)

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

    def change_then_exit(host) -> None:
        host.call_later(host.set_setting, "theme", theme)
        asyncio.get_running_loop().call_later(_EXIT_AFTER_S, host.exit)

    with _held_compose(widget_type, is_target, change_then_exit):
        async with app.run_test(size=(120, 40)) as pilot:
            await settle_workers(pilot)
            tabs = app.screen.query_one("#settings-tabs", TabbedContent)
            tabs.active = _PANE
            assert await wait_until(pilot, lambda: not app.is_running)
    assert app.return_code == 0
