"""A tab switch leaves the cursor on the first row, so d and g act at once."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from functools import partial

import pytest
from textual import events
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.widget import Widget
from textual.widgets import Footer, Input, TabbedContent, Tabs

from lilbee.catalog.models import CatalogModel, CatalogResult
from lilbee.catalog.types import KeyStatus, ModelTask
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_grouping import GridSection
from lilbee.cli.tui.screens.catalog_utils import (
    ALL_TAB_IDS,
    LocalCatalogRow,
    row_delete_id,
)
from lilbee.cli.tui.widgets.grid_list_toggle import GridListToggle
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from lilbee.cli.tui.widgets.model_list import ModelList, ModelListSection
from lilbee.cli.tui.widgets.status_bar import ViewTab
from lilbee.modelhub.model_manager.types import ApiModelGroup, RemoteModel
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
    def on_mount(self) -> None:
        self.push_screen(CatalogScreen())


async def _open_chat(pilot) -> CatalogScreen:
    """Wait until the catalog has settled on Chat with its first card focused."""
    screen = pilot.app.screen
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


@pytest.mark.parametrize("by_click", [False, True], ids=["key-on-strip", "click"])
@pytest.mark.parametrize(
    ("number", "tab_id", "strip_key"),
    [("3", "embed", "right"), ("6", "library", "6")],
    ids=["embed", "library"],
)
async def test_a_tab_picked_from_the_strip_gets_its_first_card(
    number: str, tab_id: str, strip_key: str, by_click: bool
) -> None:
    """The tab strip holds the focus, and it is outside the shown pane."""
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        # An installed model gives the Library tab a row that can take focus.
        _mark_first_card_installed(screen)
        # The tab is built already, so no grid rebuild places a cursor on the way back.
        await _switch_to(pilot, screen, number, tab_id)
        await wait_until(pilot, lambda: _first_card_is_focused(screen))
        await _switch_to(pilot, screen, "2", "chat")
        await wait_until(pilot, lambda: _first_card_is_focused(screen))
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        if by_click:
            await pilot.click(tabs.get_tab(tab_id))
            assert await wait_until(pilot, lambda: tabs.active == tab_id)
        else:
            strip = tabs.query_one(Tabs)
            strip.focus()
            assert await wait_until(pilot, lambda: screen.focused is strip)
            await _switch_to(pilot, screen, strip_key, tab_id)
        assert await wait_until(pilot, lambda: _first_card_is_focused(screen))
        assert screen.focused in screen._grid_for_tab(tab_id).query(ModelGrid)


@pytest.mark.parametrize("key", ["3", "6"], ids=["task-tab", "library"])
async def test_a_late_first_cursor_leaves_the_tab_strip_focused(
    key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cursor step runs after a refresh, so the user can reach the strip first."""
    held: list[Callable[[], None]] = []
    place_first_cursor = CatalogScreen._focus_tab_cursor
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        _mark_first_card_installed(screen)
        monkeypatch.setattr(
            CatalogScreen,
            "_focus_tab_cursor",
            lambda shown, *args: held.append(partial(place_first_cursor, shown, *args)),
        )
        await pilot.press(key)
        assert await wait_until(pilot, lambda: bool(held))
        strip = screen.query_one(Tabs)
        strip.focus()
        assert await wait_until(pilot, lambda: screen.focused is strip)
        for step in held:
            step()
        await pilot.pause()
        assert screen.focused is strip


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
        first = _highlighted_list_row(screen)
        await pilot.press("down")
        # The key can reach the list after the press returns.
        assert await wait_until(pilot, lambda: _highlighted_list_row(screen) != first)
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
        screen._focus_tab_cursor(screen.focused)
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


class _PickHost(_ListHost):
    def __init__(self) -> None:
        super().__init__()
        self.picked: list[str] = []

    def on_model_list_selected(self, event: ModelList.Selected) -> None:
        self.picked.append(event.row.name)


async def test_a_rebuild_right_after_enter_leaves_the_picked_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The list is rebuilt after the key and before its message lands."""
    select = ModelList.action_select

    def select_then_rebuild(shown: ModelList) -> None:
        select(shown)
        shown.set_rows(_installed_section(["new", "a", "b"]))

    monkeypatch.setattr(ModelList, "action_select", select_then_rebuild)
    app = _PickHost()
    async with app.run_test() as pilot:
        ml = app.query_one(ModelList)
        ml.set_rows(_installed_section(["a", "b"]))
        ml.focus()
        await pilot.press("end", "enter")
        assert await wait_until(pilot, lambda: bool(app.picked))
        assert app.picked == ["b"]


@pytest.mark.parametrize("view", [(), ("v",)], ids=["grid", "list"])
@pytest.mark.parametrize("key", ["3", "4", "6"])
async def test_discover_picked_at_once_after_a_tab_key_stays_unfocused(
    view: tuple[str, ...], key: str
) -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        _mark_first_card_installed(screen)
        for toggle in view:
            await pilot.press(toggle)
        await pilot.pause()
        # Queue both keys before the screen can handle the first one.
        for queued in (key, "1"):
            pilot.app.post_message(events.Key(queued, queued))
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        await wait_until(pilot, lambda: tabs.active == "discover")
        await pilot.pause()
        await pilot.pause()
        assert tabs.active == "discover"
        assert screen.focused is None


async def _open_library_list(pilot, monkeypatch: pytest.MonkeyPatch) -> ModelList:
    """Show the Library list with two headed sections and the cursor on its first row."""
    screen = await _open_chat(pilot)
    _mark_first_card_installed(screen)
    await pilot.press("v")
    await _switch_to(pilot, screen, "6", "library")
    await wait_until(pilot, lambda: _highlighted_list_row(screen) is not None)
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()
    library = screen.focused
    assert isinstance(library, ModelList)
    # A late fit check paints the screen's own rows over the rows below.
    monkeypatch.setattr(screen, "_populate_library_list", lambda: None)
    library.set_rows([*_installed_section(["a", "b"]), *_installed_section(["c"])])
    library.action_first()
    return library


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (("g",), "a"),
        (("k",), "a"),
        (("j", "j"), "c"),
        (("j", "j", "k"), "b"),
        (("j", "j", "j"), "c"),
        (("G", "ctrl+u"), "a"),
    ],
    ids=["g", "k-at-top", "j-down", "k-up", "j-at-end", "page-up"],
)
async def test_list_cursor_keys_never_land_on_a_heading(
    keys: tuple[str, ...], expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        library = await _open_library_list(pilot, monkeypatch)
        for key in keys:
            await pilot.press(key)
        row = library.highlighted_row()
        assert row is not None
        assert row.name == expected


async def test_page_down_counts_rows_and_steps_over_a_heading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        library = await _open_library_list(pilot, monkeypatch)
        first_section = [f"a{index}" for index in range(10)]
        library.set_rows([*_installed_section(first_section), *_installed_section(["b0", "b1"])])
        library.action_first()
        # The test host leaves the app focus on a view tab, which takes space.
        await pilot.press("ctrl+d")
        row = library.highlighted_row()
        assert row is not None
        assert row.name == "b0"


async def test_the_cursor_skips_a_section_that_is_being_removed() -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        container = screen._grid_for_tab("chat")
        sections = [GridSection(g.name or "", list(g.rows)) for g in container.query(ModelGrid)]
        screen._remount_grid_sections(sections, 0)
        screen.set_focus(None)
        screen._focus_first_result()
        assert screen.focused in container.displayed_children


class _PushedCatalogHost(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield Footer()


async def _push_catalog(pilot) -> CatalogScreen:
    """Push the catalog as the app does, and wait for its first focused card."""
    screen = CatalogScreen()
    await pilot.app.push_screen(screen)
    assert await wait_until(pilot, lambda: screen._activation_settled)
    assert await wait_until(pilot, lambda: isinstance(screen.focused, ModelGrid))
    await pilot.pause()
    return screen


@pytest.mark.parametrize("focus_on", ["cards", "tab-strip", "list"])
async def test_each_number_key_selects_its_tab(focus_on: str) -> None:
    async with _PushedCatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _push_catalog(pilot)
        if focus_on == "list":
            await pilot.press("v")
            await pilot.pause()
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        for key, tab_id in zip("123456", ALL_TAB_IDS, strict=True):
            if focus_on == "tab-strip":
                screen.query_one(Tabs).focus()
                await pilot.pause()
                assert isinstance(screen.focused, Tabs)
            await _switch_to(pilot, screen, key, tab_id)
            await pilot.pause()
        for key in "789":
            await pilot.press(key)
            await pilot.pause()
            assert tabs.active == ALL_TAB_IDS[-1]


async def test_number_keys_type_into_the_focused_search_field() -> None:
    async with _PushedCatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _push_catalog(pilot)
        await pilot.press("slash")
        assert await wait_until(pilot, lambda: isinstance(screen.focused, Input))
        search = screen.query_one("#catalog-search", Input)
        await pilot.press(*"123456789")
        await pilot.pause()
        assert search.value == "123456789"
        assert screen.query_one("#catalog-tabs", TabbedContent).active == "chat"


_CONTROLS: dict[str, type[Widget]] = {
    "view-toggle": GridListToggle,
    "tab-strip": Tabs,
    "card-pane": VerticalScroll,
    "view-tab": ViewTab,
}


async def _shift_tab_to(pilot, screen: CatalogScreen, control: str) -> Widget:
    """Walk the focus back with shift+tab until *control* has it."""
    for _ in screen.focus_chain:
        await pilot.press("shift+tab")
        if isinstance(screen.focused, _CONTROLS[control]):
            break
    focused = screen.focused
    assert isinstance(focused, _CONTROLS[control])
    return focused


def _sections(screen: CatalogScreen, tab_id: str) -> list[str]:
    grids = screen._grid_for_tab(tab_id).displayed_children
    return [grid.name or "" for grid in grids if isinstance(grid, ModelGrid)]


def _hub_listing(repo: str) -> CatalogResult:
    model = CatalogModel(
        hf_repo=repo,
        gguf_filename="model.Q4_K_M.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=1,
        task=ModelTask.CHAT,
    )
    return CatalogResult(total=1, limit=1, offset=0, models=[model], has_more=False)


@pytest.fixture
def held_hub_fetch(monkeypatch: pytest.MonkeyPatch) -> Iterator[threading.Event]:
    """A hub fetch that waits for the event, then lands a row for a new section."""
    landing = threading.Event()

    def fetch(*args: object, **kwargs: object) -> CatalogResult:
        landing.wait(30)
        return _hub_listing("acme/fetched-GGUF")

    monkeypatch.setattr("lilbee.cli.tui.screens.catalog.get_catalog", fetch)
    yield landing
    landing.set()


async def _land_section(
    pilot, screen: CatalogScreen, tab_id: str, landing: threading.Event
) -> None:
    before = _sections(screen, tab_id)
    landing.set()
    assert await wait_until(pilot, lambda: len(_sections(screen, tab_id)) > len(before))
    await pilot.pause()


@pytest.mark.parametrize("control", list(_CONTROLS))
async def test_fetched_rows_leave_the_focus_on_a_control(
    control: str, held_hub_fetch: threading.Event
) -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        focused = await _shift_tab_to(pilot, screen, control)
        await _land_section(pilot, screen, "chat", held_hub_fetch)
        assert screen.focused is focused


async def test_enter_after_fetched_rows_flips_the_focused_view_toggle(
    held_hub_fetch: threading.Event,
) -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        await _shift_tab_to(pilot, screen, "view-toggle")
        await _land_section(pilot, screen, "chat", held_hub_fetch)
        await pilot.press("enter")
        assert await wait_until(pilot, lambda: screen.has_class("-list-view"))


async def test_fetched_rows_keep_the_cursor_on_its_card(
    held_hub_fetch: threading.Event,
) -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        await pilot.press("right")
        grid = screen.focused
        assert isinstance(grid, ModelGrid)
        card = grid.highlighted
        assert card
        await _land_section(pilot, screen, "chat", held_hub_fetch)
        focused = screen.focused
        assert isinstance(focused, ModelGrid)
        assert focused is not grid
        assert (focused.name, focused.highlighted) == (grid.name, card)


@pytest.mark.parametrize("lands_in", ["grid", "list"])
async def test_the_grid_view_key_focuses_a_card_of_several_sections(
    lands_in: str, held_hub_fetch: threading.Event
) -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        if lands_in == "grid":
            await _land_section(pilot, screen, "chat", held_hub_fetch)
        await pilot.press("v")
        assert await wait_until(pilot, lambda: isinstance(screen.focused, ModelList))
        if lands_in == "list":
            version = screen._data_version
            held_hub_fetch.set()
            assert await wait_until(pilot, lambda: screen._data_version > version)
        await pilot.press("v")
        assert await wait_until(pilot, lambda: isinstance(screen.focused, ModelGrid))
        assert len(_sections(screen, "chat")) > 1


async def test_a_card_is_focused_again_after_a_source_with_no_cards() -> None:
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        await pilot.press("o")
        assert await wait_until(pilot, lambda: not _sections(screen, "chat"))
        await pilot.press("o")
        assert await wait_until(pilot, lambda: bool(_sections(screen, "chat")))
        await pilot.pause()
        assert isinstance(screen.focused, ModelGrid)


@pytest.mark.parametrize("control", ["view-toggle", "tab-strip"])
async def test_cloud_rows_leave_the_library_focus_on_a_control(
    control: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    landing = threading.Event()

    def discover() -> list[ApiModelGroup]:
        landing.wait(30)
        model = RemoteModel("openai/gpt-test", ModelTask.CHAT, "gpt", "")
        return [ApiModelGroup("openai", "OpenAI", KeyStatus.READY, [model])]

    monkeypatch.setattr("lilbee.modelhub.model_manager.discover_api_model_groups", discover)
    async with _CatalogHost().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        _mark_first_card_installed(screen)
        await _switch_to(pilot, screen, "6", "library")
        assert await wait_until(pilot, lambda: _first_card_is_focused(screen))
        focused = await _shift_tab_to(pilot, screen, control)
        await _land_section(pilot, screen, "library", landing)
        assert screen.focused is focused
