"""With NO_COLOR set the TUI draws the model grid, whose blank lines carry no style of their own."""

from __future__ import annotations

import pytest
from textual.app import App, ComposeResult

from lilbee.cli.tui.screens.catalog_utils import LocalCatalogRow
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from tests._async_wait import wait_until


def _row(name: str) -> LocalCatalogRow:
    return LocalCatalogRow(
        name=name,
        task="chat",
        params="--",
        size="--",
        quant="--",
        downloads="--",
        featured=False,
        installed=False,
        sort_downloads=0,
        sort_size=0.0,
        ref=name,
        backend="native",
    )


class GridApp(App[None]):
    def compose(self) -> ComposeResult:
        grid = ModelGrid([_row("first-model"), _row("second-model")])
        grid.styles.height = "1fr"
        yield grid


@pytest.mark.parametrize("size", [(80, 24), (160, 48)], ids=["narrow", "wide"])
async def test_the_model_grid_draws_under_no_color(monkeypatch, size) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    app = GridApp()
    assert app.no_color is True
    async with app.run_test(size=size) as pilot:
        grid = app.query_one(ModelGrid)
        await wait_until(pilot, lambda: grid.size.width > 0)
        screen_text = "\n".join(strip.text for strip in app.screen._compositor.render_strips())
        assert "first-model" in screen_text
        assert grid.render_line(30).text.strip() == ""
