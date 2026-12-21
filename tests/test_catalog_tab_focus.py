"""A tab switch leaves the cursor on the first row, so d and g act at once."""

from __future__ import annotations

import threading

import pytest
from textual.app import ComposeResult
from textual.widgets import Input, TabbedContent

from lilbee.catalog.models import CatalogResult
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_utils import LocalCatalogRow, row_delete_id
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from lilbee.cli.tui.widgets.model_list import ModelList, ModelListSection
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost


@pytest.fixture(autouse=True)
def _hermetic_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "lilbee.cli.tui.screens.catalog.get_catalog",
        lambda *a, **k: CatalogResult(total=0, limit=0, offset=0, models=[], has_more=False),
    )
    monkeypatch.setattr("lilbee.cli.tui.screens.catalog.classify_all_remote_models", lambda: [])
    monkeypatch.setattr("lilbee.modelhub.model_manager.discover_api_model_groups", lambda: [])


class _CatalogHost(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield CatalogScreen()


async def _open_chat(pilot) -> CatalogScreen:
    """Wait until the catalog has settled on Chat with its first card focused."""
    screen = pilot.app.query_one(CatalogScreen)
    await wait_until(pilot, lambda: screen._activation_settled)
    await wait_until(pilot, lambda: isinstance(screen.focused, ModelGrid))
    # The open-time focus callback must run before a key clears focus.
    await pilot.pause()
    assert isinstance(screen.focused, ModelGrid)
    return screen


async def _switch_to(pilot, screen: CatalogScreen, key: str, tab_id: str) -> None:
    await pilot.press(key)
    tabs = screen.query_one("#catalog-tabs", TabbedContent)
    await wait_until(pilot, lambda: tabs.active == tab_id)
    assert tabs.active == tab_id


def _first_card_is_focused(screen: CatalogScreen) -> bool:
    focused = screen.focused
    return isinstance(focused, ModelGrid) and focused.highlighted == 0 and bool(focused.rows)


async def test_revisited_tab_gets_its_first_card_back() -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        await _switch_to(pilot, screen, "3", "embed")
        await wait_until(pilot, lambda: _first_card_is_focused(screen))
        await _switch_to(pilot, screen, "2", "chat")
        await wait_until(pilot, lambda: _first_card_is_focused(screen))
        assert _first_card_is_focused(screen)
        assert screen.focused in screen._grid_for_tab("chat").query(ModelGrid)


async def test_previous_tab_key_onto_a_visited_tab_focuses_its_first_card() -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        await _switch_to(pilot, screen, "3", "embed")
        await wait_until(pilot, lambda: _first_card_is_focused(screen))
        await _switch_to(pilot, screen, "less_than_sign", "chat")
        await wait_until(pilot, lambda: _first_card_is_focused(screen))
        assert screen.focused in screen._grid_for_tab("chat").query(ModelGrid)


async def test_d_on_the_library_tab_asks_to_confirm() -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        first = screen.focused
        assert isinstance(first, ModelGrid)
        name = row_delete_id(first.rows[0])
        assert name is not None
        screen._installed_names.add(name)
        screen._family_rows_cache = None
        await _switch_to(pilot, screen, "6", "library")
        await _switch_to(pilot, screen, "2", "chat")
        await _switch_to(pilot, screen, "6", "library")
        await wait_until(pilot, lambda: _first_card_is_focused(screen))
        assert screen.focused in screen._grid_for_tab("library").query(ModelGrid)
        await pilot.press("d")
        assert screen._pending_delete == name


async def test_discover_tab_keeps_focus_cleared() -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        await _switch_to(pilot, screen, "1", "discover")
        await pilot.pause()
        assert screen.focused is None


def _mark_first_card_installed(screen: CatalogScreen) -> str:
    grid = screen.focused
    assert isinstance(grid, ModelGrid)
    name = row_delete_id(grid.rows[0])
    assert name is not None
    screen._installed_names.add(name)
    screen._family_rows_cache = None
    return name


def _highlighted_list_row(screen: CatalogScreen) -> str | None:
    focused = screen.focused
    if not isinstance(focused, ModelList):
        return None
    row = focused.highlighted_row()
    return row_delete_id(row) if row is not None else None


@pytest.mark.parametrize("keys", [("v", "6"), ("v", "6", "6"), ("6", "6")])
async def test_d_asks_to_confirm_in_either_view_and_on_the_shown_tab(
    keys: tuple[str, ...],
) -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        name = _mark_first_card_installed(screen)
        for key in keys:
            await pilot.press(key)
        await wait_until(
            pilot,
            lambda: _highlighted_list_row(screen) == name or _first_card_is_focused(screen),
        )
        await pilot.press("d")
        assert screen._pending_delete == name


async def test_the_shown_tabs_number_keeps_the_cursor() -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        first = screen.focused
        await pilot.press("down")
        await wait_until(pilot, lambda: screen.focused is not first)
        grid = screen.focused
        assert isinstance(grid, ModelGrid)
        card = grid.highlighted
        await pilot.press("2")
        await pilot.pause()
        assert screen.focused is grid
        assert grid.highlighted == card


async def test_list_cursor_survives_the_fetch_landing(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = threading.Event()
    gate.set()

    def gated_catalog(*args: object, **kwargs: object) -> CatalogResult:
        gate.wait(10)
        return CatalogResult(total=0, limit=0, offset=0, models=[], has_more=False)

    monkeypatch.setattr("lilbee.cli.tui.screens.catalog.get_catalog", gated_catalog)
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        await pilot.press("v")
        await pilot.app.workers.wait_for_complete()
        gate.clear()
        await _switch_to(pilot, screen, "3", "embed")
        await wait_until(pilot, lambda: _highlighted_list_row(screen) is not None)
        await pilot.press("down")
        chosen = _highlighted_list_row(screen)
        assert chosen is not None
        version = screen._data_version
        gate.set()
        await wait_until(pilot, lambda: screen._data_version > version)
        await pilot.pause()
        assert _highlighted_list_row(screen) == chosen


@pytest.mark.parametrize("tab_id", ["embed", "library"])
async def test_a_tab_activation_leaves_the_focused_filter_alone(tab_id: str) -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        # An installed model gives the Library tab a row that could take focus.
        _mark_first_card_installed(screen)
        await pilot.press("slash")
        search = screen.focused
        assert isinstance(search, Input)
        # Every tab key types into the focused filter, so activate the tab directly.
        screen.query_one("#catalog-tabs", TabbedContent).active = tab_id
        await pilot.pause()
        await pilot.pause()
        assert screen.focused is search


@pytest.mark.parametrize("keys", [(), ("v",)], ids=["grid", "list"])
async def test_the_filter_keeps_focus_when_it_opens_after_the_tab_cursor(
    keys: tuple[str, ...],
) -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        for key in keys:
            await pilot.press(key)
        await pilot.pause()
        # A key press drains the queue, so run both steps directly to keep them adjacent.
        screen._focus_tab_cursor()
        screen.action_focus_search()
        await pilot.pause()
        assert screen.focused is screen.query_one("#catalog-search", Input)


async def test_empty_library_in_list_view_keeps_focus_cleared() -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        await pilot.press("v")
        await _switch_to(pilot, screen, "6", "library")
        await pilot.pause()
        assert screen.focused is None


def _installed_row(name: str) -> LocalCatalogRow:
    return LocalCatalogRow(
        name=name,
        task="chat",
        params="--",
        size="--",
        quant="--",
        downloads="--",
        featured=False,
        installed=True,
        sort_downloads=0,
        sort_size=0.0,
        ref=f"{name}-ref",
        backend="native",
    )


class _ListHost(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield ModelList()


def _installed_section(names: list[str]) -> list[ModelListSection]:
    return [ModelListSection("Installed", [_installed_row(name) for name in names])]


@pytest.mark.parametrize(
    ("rebuilt", "expected"),
    [(["a", "c", "b"], "b"), (["c", "a"], "c")],
    ids=["row-moved", "row-gone"],
)
async def test_list_rebuild_follows_the_highlighted_row(rebuilt: list[str], expected: str) -> None:
    async with _ListHost().run_test() as pilot:
        ml = pilot.app.query_one(ModelList)
        ml.set_rows(_installed_section(["a", "b"]))
        ml.focus()
        await pilot.press("end")
        ml.set_rows(_installed_section(rebuilt))
        row = ml.highlighted_row()
        assert row is not None
        assert row.name == expected
