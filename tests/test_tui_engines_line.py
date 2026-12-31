"""The catalog's one line about engines, and the key and click that lead to them."""

from __future__ import annotations

import pytest
from textual.app import ComposeResult
from textual.widgets import DataTable, Static, TabbedContent

from _async_wait import wait_until
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.settings import SettingsScreen
from lilbee.cli.tui.screens.settings_engines import ENGINES_PANE_ID, TABLE_ID
from tests._lilbee_app_test_host import LilbeeAppHost

SIZES = [(80, 24), (120, 40)]
LINE = "More engines run more models. Click here for Settings > Engines."


class _App(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield Static("host")


def _on_engines(app: _App) -> bool:
    screen = app.screen
    return (
        isinstance(screen, SettingsScreen)
        and bool(screen.query("#settings-tabs"))
        and screen.query_one("#settings-tabs", TabbedContent).active == ENGINES_PANE_ID
        and isinstance(app.focused, DataTable)
        and app.focused.id == TABLE_ID
    )


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("way", ["key", "click"])
async def test_the_catalog_line_leads_to_the_engines(size: tuple[int, int], way: str) -> None:
    app = _App()
    async with app.run_test(size=size) as pilot:
        screen = CatalogScreen()
        await app.push_screen(screen)
        line = screen.query_one("#catalog-engines", Static)
        assert str(line.render()) == LINE
        assert line.region.height == 1
        assert line.region.width >= len(LINE)
        assert line.content_region.x == 1
        # The cards load after the first paint and move the line.
        await app.workers.wait_for_complete()
        await pilot.pause()
        if way == "key":
            await pilot.press("e")
        else:
            await pilot.click("#catalog-engines", offset=(3, 0))
        assert await wait_until(pilot, lambda: _on_engines(app), timeout=10.0)
