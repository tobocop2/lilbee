"""The card grid over a resize that changes its column count: the first frame, the cursor, focus."""

from __future__ import annotations

import pytest
from textual.app import ComposeResult
from textual.containers import VerticalScroll

from lilbee.cli.tui.screens.catalog_utils import LocalCatalogRow
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost

WIDE = (140, 40)
NARROW = (50, 40)
WIDE_COLUMNS = 4
NARROW_COLUMNS = 1
CARD_COUNT = 10
CARD_CORNER = "╭"


def _row(index: int) -> LocalCatalogRow:
    return LocalCatalogRow(
        name=f"model-{index}",
        task="chat",
        params="--",
        size="--",
        quant="--",
        downloads="--",
        featured=False,
        installed=False,
        sort_downloads=0,
        sort_size=0.0,
        ref=f"model-{index}",
        backend="native",
    )


class _GridHost(LilbeeAppHost):
    CSS = "ModelGrid { height: auto; }"

    def __init__(self) -> None:
        super().__init__()
        self.grid = ModelGrid([_row(index) for index in range(CARD_COUNT)])
        self.painted: list[tuple[int, list[str]]] = []

    def compose(self) -> ComposeResult:
        yield VerticalScroll(self.grid)

    def record_frames(self) -> None:
        """Keep the grid width and the screen text of every layout, at the moment it is painted."""
        self.screen.screen_layout_refresh_signal.subscribe(self.grid, self._record, immediate=True)

    def _record(self, _screen: object) -> None:
        strips = self.screen._compositor.render_strips()
        self.painted.append((self.grid.size.width, [strip.text for strip in strips]))


@pytest.mark.parametrize(
    ("before", "after", "columns"),
    [(WIDE, NARROW, NARROW_COLUMNS), (NARROW, WIDE, WIDE_COLUMNS)],
)
async def test_every_frame_at_a_new_width_has_the_columns_of_that_width(
    before: tuple[int, int], after: tuple[int, int], columns: int
) -> None:
    app = _GridHost()
    async with app.run_test(size=before) as pilot:
        await pilot.pause()
        old_width = app.grid.size.width
        app.record_frames()

        await pilot.resize_terminal(*after)
        assert await wait_until(pilot, lambda: app.grid.size.width != old_width)
        await pilot.pause()

        frames = [text for width, text in app.painted if width != old_width]
        assert frames
        tops = [next(line for line in text if CARD_CORNER in line) for text in frames]
        assert [top.count(CARD_CORNER) for top in tops] == [columns] * len(frames)


async def test_the_cursor_moves_by_the_columns_of_the_new_width() -> None:
    app = _GridHost()
    async with app.run_test(size=WIDE) as pilot:
        app.grid.focus()
        await pilot.press("down", "right")
        assert app.grid.columns_per_row == WIDE_COLUMNS
        assert app.grid.highlighted == WIDE_COLUMNS + 1

        await pilot.resize_terminal(*NARROW)
        assert await wait_until(pilot, lambda: app.grid.columns_per_row == NARROW_COLUMNS)
        assert app.grid.has_focus
        assert app.grid.highlighted == WIDE_COLUMNS + 1

        await pilot.press("down")
        assert app.grid.highlighted == WIDE_COLUMNS + 2
        await pilot.press("up", "up")
        assert app.grid.highlighted == WIDE_COLUMNS

        await pilot.resize_terminal(*WIDE)
        assert await wait_until(pilot, lambda: app.grid.columns_per_row == WIDE_COLUMNS)
        assert app.grid.has_focus
        await pilot.press("up")
        assert app.grid.highlighted == 0
