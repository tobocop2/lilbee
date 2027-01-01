"""The info mark of a catalog card or row: when it shows, and what a click on it does."""

from __future__ import annotations

import pytest
from textual import on
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.geometry import Offset, Region

from _async_wait import laid_out, wait_until
from lilbee.catalog.models import CatalogResult
from lilbee.catalog.types import KeyStatus
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_utils import FrontierCatalogRow, LocalCatalogRow
from lilbee.cli.tui.screens.model_info import ModelInfoModal
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from lilbee.cli.tui.widgets.model_list import ModelList, ModelListSection
from tests._lilbee_app_test_host import LilbeeAppHost, shown_footer_keys

MARK = msg.CATALOG_INFO_MARK
LONG_NAME = "An Unusually Long Model Name That Is Cut"
# A grid 80 columns wide holds two cards of 40; the mark ends the first body line.
MARK_AT = (37, 1)
CARD_AT = (10, 3)


def _row(name: str, *, installed: bool = False) -> LocalCatalogRow:
    return LocalCatalogRow(
        name=name,
        task="chat",
        params="--",
        size="--",
        quant="--",
        downloads="--",
        featured=False,
        installed=installed,
        sort_downloads=0,
        sort_size=0.0,
        ref=name,
        backend="native",
    )


def _cloud_row() -> FrontierCatalogRow:
    return FrontierCatalogRow(
        name="cloud-model",
        task="chat",
        ref="openai/cloud-model",
        provider="OpenAI",
        provider_id="openai",
        key_status=KeyStatus.READY,
    )


class _GridHost(LilbeeAppHost):
    CSS = "ModelGrid { height: auto; width: 80; }"

    def __init__(self, rows: list) -> None:
        super().__init__()
        self.grid = ModelGrid(rows)
        self.info: list[str] = []
        self.installs: list[str] = []

    def compose(self) -> ComposeResult:
        yield VerticalScroll(self.grid)

    @on(ModelGrid.InfoRequested)
    def _info(self, event: ModelGrid.InfoRequested) -> None:
        self.info.append(event.row.name)

    @on(ModelGrid.Selected)
    def _install(self, event: ModelGrid.Selected) -> None:
        self.installs.append(event.row.name)


def _grid_text(grid: ModelGrid) -> list[str]:
    return ["".join(segment.text for segment in grid.render_line(y)) for y in range(8)]


def _drawn_mark(grid: ModelGrid) -> Offset | None:
    """The place of the info mark within *grid*, once the screen shows it there."""
    if not grid.region.size:
        return None
    for y, line in enumerate(_grid_text(grid)):
        if MARK in line:
            place = Offset(line.index(MARK), y)
            x, screen_y = grid.region.offset + place
            frame = grid.screen._compositor.render_strips()
            shown = 0 <= screen_y < len(frame) and frame[screen_y].crop(x, x + 1).text == MARK
            return place if shown else None
    return None


async def _aim_at_mark(pilot, grid: ModelGrid) -> Offset:
    """Return the place of the mark within *grid*, once two frames in a row show it there."""
    seen: list[tuple[Region, Offset | None]] = []

    def steady() -> bool:
        seen.append((grid.region, _drawn_mark(grid)))
        return seen[-1][1] is not None and seen[-1:] == seen[-2:-1]

    assert await wait_until(pilot, steady, timeout=10.0), (
        f"the grid at {grid.region} never showed its mark in one place"
    )
    place = seen[-1][1]
    assert place is not None
    return place


async def test_a_card_at_rest_has_no_mark_and_hover_shows_it_without_moving_anything() -> None:
    app = _GridHost([_row(LONG_NAME), _row("second")])
    async with app.run_test(size=(100, 30)) as pilot:
        await laid_out(pilot, app.grid)
        resting = _grid_text(app.grid)
        assert not any(MARK in line for line in resting)

        await pilot.hover(app.grid, offset=CARD_AT)
        hovered = _grid_text(app.grid)

        assert hovered[1].count(MARK) == 1
        assert hovered[1].index(MARK) == MARK_AT[0]
        assert hovered[1].replace(MARK, " ") == resting[1]
        assert msg.CATALOG_INFO_HINT in "".join(hovered)
        assert len(hovered) == len(resting)
        assert app.grid.highlighted is None


async def test_the_mark_leaves_with_the_mouse() -> None:
    app = _GridHost([_row("first"), _row("second")])
    async with app.run_test(size=(100, 30)) as pilot:
        await laid_out(pilot, app.grid)
        await pilot.hover(app.grid, offset=CARD_AT)
        await pilot.hover(offset=(90, 25))
        assert not any(MARK in line for line in _grid_text(app.grid))


@pytest.mark.parametrize("wheel", ["on_mouse_scroll_down", "on_mouse_scroll_up"])
async def test_a_wheel_turn_drops_the_hover_mark(wheel: str) -> None:
    app = _GridHost([_row("first")])
    async with app.run_test(size=(100, 30)) as pilot:
        await laid_out(pilot, app.grid)
        await pilot.hover(app.grid, offset=CARD_AT)
        getattr(app.grid, wheel)()
        assert not any(MARK in line for line in _grid_text(app.grid))


async def test_the_selected_card_shows_the_mark_and_an_installed_one_names_both_keys() -> None:
    app = _GridHost([_row("first", installed=True)])
    async with app.run_test(size=(100, 30)) as pilot:
        await laid_out(pilot, app.grid)
        app.grid.focus()
        await wait_until(pilot, lambda: MARK in "".join(_grid_text(app.grid)), timeout=10)
        text = "".join(_grid_text(app.grid))
        assert MARK in text
        assert msg.CATALOG_INSTALLED_INFO_HINT in text


@pytest.mark.parametrize("clicks", [1, 2])
async def test_a_click_on_the_mark_asks_for_details_and_installs_nothing(clicks: int) -> None:
    app = _GridHost([_row("first"), _row("second")])
    async with app.run_test(size=(100, 30)) as pilot:
        await laid_out(pilot, app.grid)
        await pilot.click(app.grid, offset=MARK_AT, times=clicks)
        await pilot.pause()
        assert app.info == ["first"] * clicks
        assert app.installs == []
        assert app.grid.highlighted == 0


async def test_the_mark_of_a_second_card_asks_for_that_card_only_on_its_line() -> None:
    app = _GridHost([_row("first"), _row("second")])
    async with app.run_test(size=(100, 30)) as pilot:
        await laid_out(pilot, app.grid)
        app.grid.focus()
        await pilot.press("right")
        await pilot.pause()
        column = _grid_text(app.grid)[1].index(MARK)
        assert column > MARK_AT[0]
        await pilot.click(app.grid, offset=(column, MARK_AT[1] + 1))
        await pilot.pause()
        assert app.info == []
        await pilot.click(app.grid, offset=(column, MARK_AT[1]))
        await pilot.pause()
        assert app.info == ["second"]


async def test_a_double_click_elsewhere_on_the_card_still_installs() -> None:
    app = _GridHost([_row("first")])
    async with app.run_test(size=(100, 30)) as pilot:
        await laid_out(pilot, app.grid)
        await pilot.click(app.grid, offset=CARD_AT, times=2)
        await pilot.pause()
        assert app.installs == ["first"]
        assert app.info == []


async def test_the_tooltip_shows_only_over_the_mark() -> None:
    app = _GridHost([_row("first")])
    async with app.run_test(size=(100, 30)) as pilot:
        await laid_out(pilot, app.grid)
        await pilot.hover(app.grid, offset=MARK_AT)
        assert app.grid.tooltip == msg.CATALOG_INFO_TOOLTIP
        await pilot.hover(app.grid, offset=CARD_AT)
        assert app.grid.tooltip is None


async def test_a_cloud_card_has_no_mark() -> None:
    app = _GridHost([_cloud_row()])
    async with app.run_test(size=(100, 30)) as pilot:
        await laid_out(pilot, app.grid)
        await pilot.hover(app.grid, offset=CARD_AT)
        assert not any(MARK in line for line in _grid_text(app.grid))
        await pilot.click(app.grid, offset=MARK_AT)
        assert app.info == []


class _ListHost(LilbeeAppHost):
    CSS = "ModelList { height: 20; width: 80; }"

    def __init__(self, rows: list, *, info_mark: bool = True) -> None:
        super().__init__()
        self.list = ModelList(info_mark=info_mark)
        self.rows = rows
        self.info: list[str] = []
        self.installs: list[str] = []

    def compose(self) -> ComposeResult:
        yield self.list

    def on_mount(self) -> None:
        self.list.set_rows([ModelListSection("Installed", self.rows)])

    @on(ModelList.InfoRequested)
    def _info(self, event: ModelList.InfoRequested) -> None:
        self.info.append(event.row.name)

    @on(ModelList.Selected)
    def _install(self, event: ModelList.Selected) -> None:
        self.installs.append(event.row.name)


def _list_text(widget: ModelList) -> list[str]:
    height = widget.scrollable_content_region.height
    return ["".join(segment.text for segment in widget.render_line(y)) for y in range(height)]


def _line_of(widget: ModelList, name: str) -> int:
    return next(y for y, line in enumerate(_list_text(widget)) if name in line)


def _mark_column(widget: ModelList) -> int:
    return widget.scrollable_content_region.width - 2


def _at(widget: ModelList, column: int, line: int) -> tuple[int, int]:
    """The pointer offset over *column* and *line* of the drawn text, past border and padding."""
    return column + widget.gutter.left, line + widget.gutter.top


async def _hover_row(pilot, widget: ModelList, name: str) -> int:
    await wait_until(pilot, lambda: any(name in line for line in _list_text(widget)))
    line = _line_of(widget, name)
    await pilot.hover(widget, offset=_at(widget, 10, line))
    return line


@pytest.mark.parametrize("installed", [False, True])
async def test_a_hovered_row_shows_the_mark_and_hint_and_keeps_its_text(installed: bool) -> None:
    app = _ListHost([_row("first"), _row("second", installed=installed)])
    async with app.run_test(size=(100, 30)) as pilot:
        await wait_until(pilot, lambda: any("second" in line for line in _list_text(app.list)))
        resting = _list_text(app.list)
        line = _line_of(app.list, "second")
        assert MARK not in resting[line]

        await _hover_row(pilot, app.list, "second")
        hovered = _list_text(app.list)

        assert hovered[line].index(MARK) == _mark_column(app.list)
        assert hovered[line].replace(MARK, " ").rstrip() == resting[line].rstrip()
        hint = msg.CATALOG_INSTALLED_INFO_HINT if installed else msg.CATALOG_INFO_HINT
        assert hint in hovered[line + 2]
        assert hovered[line + 1] == resting[line + 1]
        assert len(hovered) == len(resting)


@pytest.mark.parametrize("wheel", ["on_mouse_scroll_down", "on_mouse_scroll_up", "on_leave"])
async def test_the_list_mark_leaves_with_the_wheel_or_the_mouse(wheel: str) -> None:
    app = _ListHost([_row("first"), _row("second")])
    async with app.run_test(size=(100, 30)) as pilot:
        line = await _hover_row(pilot, app.list, "second")
        getattr(app.list, wheel)()
        assert MARK not in _list_text(app.list)[line]


async def test_the_highlighted_row_shows_the_mark() -> None:
    app = _ListHost([_row("first"), _row("second")])
    async with app.run_test(size=(100, 30)) as pilot:
        assert await wait_until(
            pilot, lambda: any("second" in line for line in _list_text(app.list)), timeout=10
        )
        app.list.focus()
        await pilot.press("end")
        assert MARK in _list_text(app.list)[_line_of(app.list, "second")]
        assert MARK not in _list_text(app.list)[_line_of(app.list, "first")]


class _NarrowListHost(_ListHost):
    CSS = "ModelList { height: 20; width: 20; }"


async def test_a_row_too_narrow_for_the_hint_shows_the_mark_alone() -> None:
    app = _NarrowListHost([_row("first")])
    async with app.run_test(size=(100, 30)) as pilot:
        await wait_until(pilot, lambda: any("first" in line for line in _list_text(app.list)))
        app.list.focus()
        await pilot.press("end")

        text = _list_text(app.list)

        assert text[_line_of(app.list, "first")].index(MARK) == _mark_column(app.list)
        assert not any("info" in line for line in text)


async def test_a_click_on_the_row_mark_asks_for_details_and_activates_nothing() -> None:
    app = _ListHost([_row("first"), _row("second")])
    async with app.run_test(size=(100, 30)) as pilot:
        line = await _hover_row(pilot, app.list, "second")
        column = _mark_column(app.list) + 1
        await pilot.hover(app.list, offset=_at(app.list, column, line))
        assert app.list.tooltip == msg.CATALOG_INFO_TOOLTIP
        app.list.focus()
        await pilot.press("home")
        await pilot.click(app.list, offset=_at(app.list, column, line))
        await pilot.pause()
        assert app.info == ["second"]
        assert app.installs == []
        app.list.on_leave()
        assert MARK in _list_text(app.list)[line]
        assert MARK not in _list_text(app.list)[_line_of(app.list, "first")]


async def test_a_click_elsewhere_on_a_row_still_activates_it() -> None:
    app = _ListHost([_row("first")])
    async with app.run_test(size=(100, 30)) as pilot:
        line = await _hover_row(pilot, app.list, "first")
        await pilot.click(app.list, offset=_at(app.list, 10, line))
        await pilot.pause()
        assert app.installs == ["first"]
        assert app.info == []


async def test_only_the_columns_of_a_row_mark_ask_for_details() -> None:
    app = _ListHost([_row("first")])
    async with app.run_test(size=(100, 30)) as pilot:
        line = await _hover_row(pilot, app.list, "first")
        mark = _mark_column(app.list)
        asked = []
        for column in range(mark - 4, mark + 2):
            app.info.clear()
            await pilot.click(app.list, offset=_at(app.list, column, line))
            await pilot.pause()
            if app.info:
                asked.append(column)
        assert asked == [mark - 1, mark, mark + 1]


async def test_the_list_tooltip_is_only_on_the_mark() -> None:
    app = _ListHost([_row("first")])
    async with app.run_test(size=(100, 30)) as pilot:
        line = await _hover_row(pilot, app.list, "first")
        mark = _mark_column(app.list)
        for column, row_line in [(10, line), (mark, line + 1)]:
            await pilot.hover(app.list, offset=_at(app.list, mark, line))
            assert app.list.tooltip == msg.CATALOG_INFO_TOOLTIP
            await pilot.hover(app.list, offset=_at(app.list, column, row_line))
            assert app.list.tooltip is None


async def test_the_pointer_on_the_frame_of_the_list_shows_and_asks_nothing() -> None:
    app = _ListHost([_row("first")])
    async with app.run_test(size=(100, 30)) as pilot:
        await _hover_row(pilot, app.list, "first")
        assert app.list.gutter.left > 0
        await pilot.hover(app.list, offset=(0, app.list.gutter.top))
        assert app.list.tooltip is None
        await pilot.click(app.list, offset=(0, app.list.gutter.top))
        await pilot.pause()
        assert app.info == []


@pytest.mark.parametrize("row", [_cloud_row(), _row("plain")], ids=["cloud", "picker"])
async def test_a_cloud_row_and_a_list_without_the_mark_show_none(row) -> None:
    app = _ListHost([row], info_mark=row.name == "cloud-model")
    async with app.run_test(size=(100, 30)) as pilot:
        line = await _hover_row(pilot, app.list, row.name)
        assert not any(MARK in text for text in _list_text(app.list))
        await pilot.click(app.list, offset=_at(app.list, _mark_column(app.list) + 1, line))
        await pilot.pause()
        assert app.info == []
        assert app.installs == [row.name]


class _CatalogHost(LilbeeAppHost):
    def on_mount(self) -> None:
        self.push_screen(CatalogScreen())


@pytest.fixture
def _no_listing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "lilbee.cli.tui.screens.catalog.get_catalog",
        lambda *a, **k: CatalogResult(total=0, limit=0, offset=0, models=[], has_more=False),
    )
    monkeypatch.setattr("lilbee.cli.tui.screens.catalog.classify_all_remote_models", lambda: [])
    monkeypatch.setattr("lilbee.modelhub.model_manager.discover_api_model_groups", lambda: [])


async def _focused_card(pilot) -> ModelGrid:
    screen = pilot.app.screen
    await wait_until(pilot, lambda: screen._activation_settled)
    await wait_until(pilot, lambda: isinstance(screen.focused, ModelGrid))
    await pilot.pause()
    grid = screen.focused
    assert isinstance(grid, ModelGrid)
    return grid


@pytest.mark.parametrize("width", [80, 112, 160])
@pytest.mark.parametrize("view", [(), ("v",)], ids=["grid", "list"])
async def test_the_footer_names_the_info_key(
    _no_listing, width: int, view: tuple[str, ...]
) -> None:
    async with _CatalogHost().run_test(size=(width, 40)) as pilot:
        await _focused_card(pilot)
        await pilot.press(*view)
        screen = pilot.app.screen
        if view:
            assert await wait_until(
                pilot, lambda: isinstance(screen.focused, ModelList), timeout=10
            )
        footer = screen.query_one("Footer")

        def drawn() -> list:
            return [k for k in footer.query("FooterKey") if k.key == "i" and k.region.width > 0]

        assert await wait_until(pilot, lambda: bool(drawn()), timeout=10.0)
        assert "i" in shown_footer_keys(pilot.app)
        assert drawn()[0].region.right <= width


async def test_a_click_on_a_card_mark_opens_the_details(_no_listing) -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        grid = await _focused_card(pilot)
        place = await _aim_at_mark(pilot, grid)
        region = grid.region
        point = region.offset + place
        landed = await pilot.click(grid, offset=place)
        opened = await wait_until(pilot, lambda: isinstance(pilot.app.screen, ModelInfoModal))
        assert opened, (
            f"no details after a click at {point}, on the grid: {landed}; "
            f"the grid was at {region}, is at {grid.region}; "
            f"under the click now: {pilot.app.screen.get_widget_at(*point)[0]}"
        )


async def test_a_click_on_a_row_mark_opens_the_details(_no_listing) -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        await _focused_card(pilot)
        await pilot.press("v")
        screen = pilot.app.screen
        await wait_until(pilot, lambda: isinstance(screen.focused, ModelList))
        widget = screen.focused
        assert isinstance(widget, ModelList)
        await wait_until(pilot, lambda: any(MARK in line for line in _list_text(widget)))
        line = next(y for y, text in enumerate(_list_text(widget)) if MARK in text)
        await pilot.click(widget, offset=_at(widget, _mark_column(widget) + 1, line))
        await wait_until(pilot, lambda: isinstance(pilot.app.screen, ModelInfoModal))
        assert isinstance(pilot.app.screen, ModelInfoModal)


async def test_a_highlighted_cloud_row_has_no_mark() -> None:
    app = _ListHost([_cloud_row()])
    async with app.run_test(size=(100, 30)) as pilot:
        name = _cloud_row().name
        await wait_until(pilot, lambda: any(name in line for line in _list_text(app.list)))
        app.list.focus()
        await pilot.press("down")
        await pilot.pause()
        assert app.list.highlighted is not None
        assert not any(MARK in text for text in _list_text(app.list))


async def test_a_long_name_leaves_the_mark_column_free() -> None:
    name = "long " * 60
    app = _ListHost([_row(name)])
    async with app.run_test(size=(100, 30)) as pilot:
        await wait_until(pilot, lambda: any("long" in line for line in _list_text(app.list)))
        free = _mark_column(app.list) - 1
        assert all(not text[free:].strip() for text in _list_text(app.list) if MARK not in text)


@pytest.mark.parametrize("width", range(28, 35))
async def test_a_long_name_does_not_move_when_the_card_mark_shows(width: int) -> None:
    app = _GridHost([_row("long" * 30)])
    async with app.run_test(size=(100, 30)) as pilot:
        app.grid.styles.width = width
        assert await wait_until(pilot, lambda: app.grid.size.width == width)
        resting = _grid_text(app.grid)[1]
        await pilot.hover(app.grid, offset=CARD_AT)
        hovered = _grid_text(app.grid)[1]
        assert "…" in resting
        assert MARK in hovered
        assert hovered.replace(MARK, " ") == resting


@pytest.mark.parametrize("width", [80, 83])
async def test_only_the_columns_of_a_card_mark_ask_for_details(width: int) -> None:
    app = _GridHost([_row("first"), _row("second")])
    async with app.run_test(size=(100, 30)) as pilot:
        app.grid.styles.width = width
        assert await wait_until(pilot, lambda: app.grid.size.width == width)
        column = app.grid.size.width // app.grid.columns_per_row
        for card, name in enumerate(["first", "second"]):
            start = card * column
            await pilot.hover(app.grid, offset=(start + CARD_AT[0], 1))
            mark = _grid_text(app.grid)[1].index(MARK, start)
            asked = []
            for x in range(start, start + column):
                app.info.clear()
                await pilot.click(app.grid, offset=(x, 1))
                await pilot.pause()
                if app.info:
                    assert app.info == [name]
                    asked.append(x)
            assert asked == [mark - 1, mark]


async def test_a_cloud_row_opens_no_details(_no_listing) -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        await _focused_card(pilot)
        notes: list[str] = []
        screen = pilot.app.screen
        screen.notify = lambda message, **_: notes.append(message)
        screen.post_message(ModelList.InfoRequested(_cloud_row()))
        await pilot.pause()
        assert notes == [msg.CATALOG_FRONTIER_NO_INFO]
        assert pilot.app.screen is screen
