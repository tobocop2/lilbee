"""A click on a card of a model grid that holds no focus selects that card.

The grids sit in a scrolling pane. A grid taller than the pane used to scroll to
its first card when the mouse-down gave it focus, so the click landed on the
card that the scroll had moved under the pointer.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Input

from lilbee.cli.tui.screens.catalog_utils import LocalCatalogRow
from lilbee.cli.tui.widgets import model_grid as mg
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from tests._async_wait import laid_out, wait_until
from tests._lilbee_app_test_host import LilbeeAppHost

SCREEN_SIZE = (80, 24)
# Thirteen cards in two columns: seven rows, the last with one empty slot.
CARD_COUNT = 13


def _row(index: int) -> LocalCatalogRow:
    return LocalCatalogRow(
        name=f"model-{index}",
        task="chat",
        params="",
        size="",
        quant="",
        downloads="",
        featured=False,
        installed=True,
        sort_downloads=0,
        sort_size=0.0,
        ref=f"org/model-{index}",
    )


class _GridApp(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield Input(id="other")
        with VerticalScroll(id="pane"):
            yield ModelGrid([_row(i) for i in range(CARD_COUNT)], name="Installed")


async def _scrolled_to_the_end(pilot, app: _GridApp) -> tuple[ModelGrid, VerticalScroll]:
    """Return the grid and its pane, with the pane at its end and the grid unfocused."""
    grid = await laid_out(pilot, app.query_one(ModelGrid))
    pane = app.query_one("#pane", VerticalScroll)
    app.query_one("#other", Input).focus()
    pane.scroll_end(animate=False)
    # The offset is set before the layout moves the grid under it.
    assert await wait_until(
        pilot,
        lambda: pane.scroll_y == pane.max_scroll_y > 0 and grid.region.bottom <= pane.region.bottom,
    )
    assert not grid.has_focus
    assert grid.size.height > pane.size.height, "the grid must be taller than its pane"
    return grid, pane


def _cell_centre(grid: ModelGrid, index: int) -> tuple[int, int]:
    """Return the screen point at the centre of card *index* at the current scroll."""
    cols = grid.columns_per_row
    col_width = grid.size.width // cols
    row, col = divmod(index, cols)
    return (
        grid.region.x + col * col_width + col_width // 2,
        grid.region.y + row * mg._ROW_HEIGHT + mg._CARD_HEIGHT // 2,
    )


async def test_click_on_a_lower_card_of_an_unfocused_tall_grid_selects_that_card() -> None:
    app = _GridApp()
    async with app.run_test(size=SCREEN_SIZE) as pilot:
        grid, pane = await _scrolled_to_the_end(pilot, app)
        target = CARD_COUNT - 2
        point = _cell_centre(grid, target)
        assert point[1] < SCREEN_SIZE[1], "the aimed card must be on screen before the click"
        await pilot.click(offset=point)
        assert await wait_until(pilot, lambda: grid.highlighted is not None)
        assert grid.highlighted == target
        assert await wait_until(pilot, lambda: grid.has_focus)
        await pilot.pause()  # let a focus-time scroll, if any, run before the assertion
        assert grid.highlighted == target
        assert pane.scroll_y > 0, "the click must not scroll the pane to the first card"


async def test_click_in_the_empty_slot_of_the_last_row_focuses_the_grid_without_a_card() -> None:
    app = _GridApp()
    async with app.run_test(size=SCREEN_SIZE) as pilot:
        grid, _ = await _scrolled_to_the_end(pilot, app)
        await pilot.click(offset=_cell_centre(grid, CARD_COUNT))
        assert await wait_until(pilot, lambda: grid.has_focus)
        assert grid.highlighted is not None


async def test_focus_by_key_still_scrolls_the_first_card_into_view() -> None:
    app = _GridApp()
    async with app.run_test(size=SCREEN_SIZE) as pilot:
        grid, pane = await _scrolled_to_the_end(pilot, app)
        grid.focus()
        assert await wait_until(pilot, lambda: pane.scroll_y == 0)
        assert grid.highlighted == 0
