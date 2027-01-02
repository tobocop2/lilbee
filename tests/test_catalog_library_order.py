"""Every build path gives the catalog Library tab the same rows in one order."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from functools import partial
from threading import Event
from unittest.mock import MagicMock

import pytest
from textual.pilot import Pilot
from textual.widgets import Static, TabbedContent

from lilbee.app.services import set_services
from lilbee.catalog.models import CatalogModel, CatalogResult, ModelFamily, ModelVariant
from lilbee.catalog.refs import first_file_ref
from lilbee.catalog.types import KeyStatus, ModelSource, ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.catalog import (
    CatalogScreen,
    _shown_children,
    _shown_sections,
)
from lilbee.cli.tui.screens.catalog_grouping import PICKS_SECTION_HEADING, sort_installed
from lilbee.cli.tui.screens.catalog_utils import (
    TAB_CHAT,
    TAB_LIBRARY,
    CatalogRowKind,
    LocalCatalogRow,
)
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from lilbee.cli.tui.widgets.model_list import ModelList
from lilbee.modelhub.model_manager import RemoteModel
from lilbee.modelhub.model_manager.types import ApiModelGroup
from lilbee.modelhub.registry import RemovedModel
from tests._async_wait import close_filter, open_filter, wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.conftest import make_mock_services, make_test_catalog_model

_CATALOG = "lilbee.cli.tui.screens.catalog"
# No source order is the name order, and the one featured model sorts last.
_HF_NAMES = ("echo", "charlie", "alpha")
_REMOTE_NAMES = ("delta", "bravo")
_REMOTE_NAMES_SORTED = sorted(_REMOTE_NAMES)
_ORDER = ["Alpha", "bravo", "Charlie", "delta", "Echo", "Zulu 1B"]
_FAMILY = ModelFamily(
    slug="zulu",
    name="Zulu",
    task=ModelTask.CHAT,
    description="",
    variants=(
        ModelVariant(
            hf_repo="test/zulu-GGUF",
            filename="zulu-Q4_K_M.gguf",
            param_count="1B",
            quant="Q4_K_M",
            size_mb=500,
        ),
    ),
)


class _App(LilbeeAppHost):
    """Host the catalog as a pushed screen, so keys reach it as they do in the product."""

    def on_mount(self) -> None:
        self.push_screen(CatalogScreen())


def _hf_model(name: str) -> CatalogModel:
    return make_test_catalog_model(
        name=name, hf_repo=f"test/{name}-GGUF", gguf_filename=f"{name}-Q4_K_M.gguf"
    )


@pytest.fixture
def manager(monkeypatch: pytest.MonkeyPatch) -> Iterator[MagicMock]:
    """A model manager with a featured, three Hugging Face and two remote models installed."""
    models = [_hf_model(name) for name in _HF_NAMES]
    identities = [m.ref for m in models] + [_FAMILY.variants[0].hf_repo]
    mm = MagicMock()
    mm.list_native_identities.side_effect = lambda: list(identities)
    mm.is_installed.side_effect = lambda name, source: source is not ModelSource.REMOTE

    def _remove(ref: str, source: ModelSource | None = None) -> RemovedModel:
        identities.remove(first_file_ref(ref, identities) or ref)
        return RemovedModel(0)

    mm.remove.side_effect = _remove
    listing = CatalogResult(total=len(models), limit=len(models), offset=0, models=models)
    monkeypatch.setattr(f"{_CATALOG}.get_catalog", lambda **kwargs: listing)
    monkeypatch.setattr(f"{_CATALOG}.get_families", lambda **kwargs: [_FAMILY])
    monkeypatch.setattr(
        f"{_CATALOG}.classify_all_remote_models",
        lambda: [RemoteModel(n, ModelTask.CHAT, "", "", "ollama") for n in _REMOTE_NAMES],
    )
    monkeypatch.setattr("lilbee.modelhub.model_manager.discover_api_model_groups", lambda: [])
    set_services(make_mock_services(model_manager=mm))
    yield mm
    set_services(None)


def _grid_names(screen: CatalogScreen) -> list[str]:
    grids, _headings = _shown_sections(screen._grid_for_tab(TAB_LIBRARY))
    rows = (r for g in grids for r in g.rows)
    return [r.name for r in rows if r.kind == CatalogRowKind.LOCAL and r.installed]


def _list_names(screen: CatalogScreen) -> list[str]:
    ml = screen.query_one(f"#list-{TAB_LIBRARY}", ModelList)
    rows = (ml.row_at(o.id) for o in ml.options if o.id is not None)
    local = (r for r in rows if r is not None and r.kind == CatalogRowKind.LOCAL)
    return [r.name for r in local if r.installed]


@asynccontextmanager
async def _library(
    *, list_view: bool, rows_landed: Event | None = None
) -> AsyncIterator[tuple[Pilot, CatalogScreen]]:
    """The Library tab; *rows_landed* is set once the local rows are on the screen."""
    async with _App().run_test(size=(120, 40)) as pilot:
        assert await wait_until(pilot, lambda: isinstance(pilot.app.screen, CatalogScreen))
        screen = pilot.app.screen
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        assert await wait_until(
            pilot,
            lambda: bool(screen._hf_models and screen._remote_models) and tabs.active == TAB_CHAT,
            timeout=10.0,
        )
        if rows_landed is not None:
            rows_landed.set()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        if list_view:
            await pilot.press("v")
        assert screen._grid_view is not list_view
        await pilot.press("6")
        assert await wait_until(pilot, lambda: tabs.active == TAB_LIBRARY, timeout=10.0)
        await pilot.pause()
        assert len(_grid_names(screen)) == len(_ORDER)
        yield pilot, screen


@pytest.mark.parametrize("list_view", [False, True], ids=["grid", "list"])
async def test_library_order_holds_from_first_render_to_filter(manager, list_view) -> None:
    names = _list_names if list_view else _grid_names
    async with _library(list_view=list_view) as (pilot, screen):
        assert names(screen) == _ORDER
        # "l" drops only Echo: the other names or backends contain it.
        kept = [name for name in _ORDER if name != "Echo"]
        await open_filter(pilot)
        await pilot.press("l")
        assert await wait_until(pilot, lambda: names(screen) == kept, timeout=10.0), (
            names(screen),
            screen._get_search_text(),
        )


@pytest.mark.parametrize("list_view", [False, True], ids=["grid", "list"])
async def test_library_order_holds_after_a_delete_refreshes_it(manager, list_view) -> None:
    """``g`` then ``d`` acts on the first name, and the refreshed tab keeps the order."""
    names = _list_names if list_view else _grid_names
    async with _library(list_view=list_view) as (pilot, screen):
        # The list jumps to its first row; the grid takes the cursor from a move key.
        await pilot.press(*(("g",) if list_view else ("j", "g")))
        await pilot.press("d", "d")
        assert await wait_until(pilot, lambda: names(screen) == _ORDER[1:], timeout=10.0), names(
            screen
        )
        manager.remove.assert_called_once_with("test/alpha-GGUF", source=None)


def _cloud_group(*names: str) -> ApiModelGroup:
    models = [RemoteModel(n, ModelTask.CHAT, "", "", "openai") for n in names]
    return ApiModelGroup("openai", "OpenAI", KeyStatus.READY, models)


@pytest.fixture
def cloud(manager: MagicMock, monkeypatch: pytest.MonkeyPatch) -> list[list[ApiModelGroup]]:
    """Add one never-installed catalog model and one cloud model.

    Item 0 is what the next cloud discovery returns. Each discovery appends one item.
    """
    state = [[_cloud_group("gpt-4o")]]
    models = [_hf_model(name) for name in (*_HF_NAMES, "kilo")]
    listing = CatalogResult(total=len(models), limit=len(models), offset=0, models=models)
    monkeypatch.setattr(f"{_CATALOG}.get_catalog", lambda **kwargs: listing)

    def _discover() -> list[ApiModelGroup]:
        state.append(state[0])
        return state[0]

    monkeypatch.setattr("lilbee.modelhub.model_manager.discover_api_model_groups", _discover)
    return state


@pytest.fixture
def held_cloud(cloud: list[list[ApiModelGroup]], monkeypatch: pytest.MonkeyPatch) -> Event:
    """Hold the cloud listing until the event is set, so the local rows land first.

    A cloud listing that lands first makes the tab build its sections and focus one.
    """
    rows_landed = Event()

    def _discover() -> list[ApiModelGroup]:
        rows_landed.wait(timeout=60.0)
        return cloud[0]

    monkeypatch.setattr("lilbee.modelhub.model_manager.discover_api_model_groups", _discover)
    return rows_landed


def _grid_rows(screen: CatalogScreen) -> list[str]:
    """Every heading and row name of the Library grid, top to bottom."""
    shown: list[str] = []
    for child in _shown_children(screen._grid_for_tab(TAB_LIBRARY)):
        if isinstance(child, ModelGrid):
            shown.extend(r.name for r in child.rows)
        elif child.has_class("section-heading"):
            assert isinstance(child, Static)
            shown.append(f"# {child.render()}")
    return shown


def _list_rows(screen: CatalogScreen) -> list[str]:
    """Every heading and row name of the Library list, top to bottom."""
    ml = screen.query_one(f"#list-{TAB_LIBRARY}", ModelList)
    shown: list[str] = []
    for option in ml.options:
        row = ml.row_at(option.id) if option.id is not None else None
        shown.append(row.name if row is not None else f"# {option.prompt}")
    return shown


async def _refresh_cloud(pilot: Pilot, state: list[list[ApiModelGroup]]) -> None:
    """Refresh the catalog the way a changed API key does, and wait for it to land."""
    runs = len(state)
    pilot.app.provider_availability_changed_signal.publish(("openai_api_key", "sk-test"))
    assert await wait_until(pilot, lambda: len(state) > runs, timeout=10.0)
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()


@pytest.mark.parametrize("list_view", [False, True], ids=["grid", "list"])
async def test_library_first_render_has_installed_and_cloud_rows_only(cloud, list_view) -> None:
    rows = _list_rows if list_view else _grid_rows
    async with _library(list_view=list_view) as (_pilot, screen):
        names = [name for name in rows(screen) if not name.startswith("# ")]
        assert names == [*_ORDER, "gpt-4o"]


@pytest.mark.parametrize("list_view", [False, True], ids=["grid", "list"])
async def test_library_rows_hold_after_a_refresh(cloud, list_view) -> None:
    rows = _list_rows if list_view else _grid_rows
    async with _library(list_view=list_view) as (pilot, screen):
        before = rows(screen)
        await _refresh_cloud(pilot, cloud)
        assert rows(screen) == before


@pytest.mark.parametrize("list_view", [False, True], ids=["grid", "list"])
async def test_library_rows_hold_after_a_delete(cloud, manager, list_view) -> None:
    rows = _list_rows if list_view else _grid_rows
    async with _library(list_view=list_view) as (pilot, screen):
        expected = [name for name in rows(screen) if name != "Alpha"]
        await pilot.press(*(("g",) if list_view else ("j", "g")))
        await pilot.press("d", "d")
        assert await wait_until(pilot, lambda: manager.remove.called, timeout=10.0)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert rows(screen) == expected


@pytest.mark.parametrize("list_view", [False, True], ids=["grid", "list"])
async def test_library_rows_hold_after_the_tab_is_opened_again(cloud, list_view) -> None:
    rows = _list_rows if list_view else _grid_rows
    async with _library(list_view=list_view) as (pilot, screen):
        before = rows(screen)
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        await pilot.press("2")
        assert await wait_until(pilot, lambda: tabs.active == TAB_CHAT, timeout=10.0)
        await pilot.press("6")
        assert await wait_until(pilot, lambda: tabs.active == TAB_LIBRARY, timeout=10.0)
        await pilot.pause()
        assert rows(screen) == before


@pytest.mark.parametrize(
    "newly_installed", [[], ["aardvark"]], ids=["section_only", "model_sorts_first"]
)
async def test_library_grid_cursor_stays_on_its_card_when_a_section_appears(
    cloud, manager, monkeypatch: pytest.MonkeyPatch, newly_installed: list[str]
) -> None:
    models = [_hf_model(name) for name in (*_HF_NAMES, "aardvark")]
    listing = CatalogResult(total=len(models), limit=len(models), offset=0, models=models)
    monkeypatch.setattr(f"{_CATALOG}.get_catalog", lambda **kwargs: listing)
    cloud[0] = []
    async with _library(list_view=False) as (pilot, screen):
        await pilot.press("j", "g", "right")
        assert _cursor_name(screen) == "bravo"
        identities = manager.list_native_identities()
        added = [_hf_model(name).ref for name in newly_installed]
        manager.list_native_identities.side_effect = lambda: [*identities, *added]
        # The install marks a delete re-reads; the cloud refresh then rebuilds the grid.
        screen._fetch_installed_names()
        cloud[0] = [_cloud_group("gpt-4o")]
        await _refresh_cloud(pilot, cloud)
        installed = [name.title() for name in newly_installed] + _ORDER
        expected = ["# Installed", *installed, "# Cloud", "gpt-4o"]
        assert await wait_until(pilot, lambda: _grid_rows(screen) == expected, timeout=10.0), (
            _grid_rows(screen)
        )
        await pilot.pause()
        assert _cursor_name(screen) == "bravo"


@pytest.mark.parametrize("list_view", [False, True], ids=["grid", "list"])
@pytest.mark.parametrize("cloud_before", [[], ["gpt-4o"]], ids=["section_appears", "in_place"])
async def test_library_cursor_stays_on_the_second_of_two_cards_with_one_name(
    cloud, monkeypatch: pytest.MonkeyPatch, cloud_before: list[str], list_view: bool
) -> None:
    monkeypatch.setattr(
        f"{_CATALOG}.classify_all_remote_models",
        lambda: [
            RemoteModel("bravo", ModelTask.CHAT, "", "", provider)
            for provider in ("ollama", "LM Studio")
        ],
    )
    cloud[0] = [_cloud_group(*cloud_before)] if cloud_before else []
    async with _library(list_view=list_view) as (pilot, screen):
        await pilot.press(*(("g",) if list_view else ("j", "g")))
        await pilot.press(*(("down" if list_view else "right",) * 2))
        second = _cursor_ref(screen, list_view=list_view)
        assert second in ("ollama/bravo", "lm_studio/bravo")
        cloud[0] = [_cloud_group("gpt-4o", "gpt-4")]
        await _refresh_cloud(pilot, cloud)
        rows = _list_rows if list_view else _grid_rows
        assert await wait_until(pilot, lambda: "gpt-4" in rows(screen), timeout=10.0), rows(screen)
        await pilot.pause()
        assert _cursor_ref(screen, list_view=list_view) == second


def _cursor_ref(screen: CatalogScreen, *, list_view: bool) -> str:
    """Ref of the row under the Library cursor."""
    if list_view:
        row = screen.query_one(f"#list-{TAB_LIBRARY}", ModelList).highlighted_row()
    else:
        grid = screen.focused
        assert isinstance(grid, ModelGrid)
        assert grid.highlighted is not None
        row = grid.rows[grid.highlighted]
    assert row is not None
    return row.ref


def _cursor_name(screen: CatalogScreen) -> str:
    """Name of the card under the grid cursor."""
    grid = screen.focused
    assert isinstance(grid, ModelGrid)
    assert grid.highlighted is not None
    return grid.rows[grid.highlighted].name


async def test_library_grid_shows_rows_that_land_while_it_empties(manager) -> None:
    """Rows go to a new grid, not to the one that is being removed."""
    async with _library(list_view=False) as (pilot, screen):
        grids, _headings = _shown_sections(screen._grid_for_tab(TAB_LIBRARY))
        rows = [row for grid in grids for row in grid.rows]
        screen._render_library_grid([], [])
        screen._render_library_grid(rows, [])
        await pilot.pause()
        assert _grid_rows(screen) == ["# Installed", *_ORDER]


async def test_library_shows_a_model_once_when_a_search_and_a_page_both_return_it(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The search starts before the first page lands, so both results hold the same repos."""
    manager.list_native_identities.side_effect = lambda: []
    searching, page, hits = Event(), Event(), Event()
    models = [_hf_model(name) for name in _HF_NAMES]
    listing = CatalogResult(total=len(models), limit=len(models), offset=0, models=models)

    def _catalog(**kwargs: object) -> CatalogResult:
        if kwargs.get("search"):
            searching.set()
            hits.wait(timeout=60.0)
        else:
            page.wait(timeout=60.0)
        return listing

    monkeypatch.setattr(f"{_CATALOG}.get_catalog", _catalog)
    async with _App().run_test(size=(120, 40)) as pilot:
        assert await wait_until(pilot, lambda: isinstance(pilot.app.screen, CatalogScreen))
        screen = pilot.app.screen
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        assert await wait_until(pilot, lambda: tabs.active == TAB_CHAT, timeout=10.0)
        # "h" is in "charlie", "echo" and "alpha".
        await open_filter(pilot)
        await pilot.press("h")
        assert await wait_until(pilot, searching.is_set, timeout=10.0)
        page.set()
        assert await wait_until(pilot, lambda: bool(screen._hf_models), timeout=10.0)
        hits.set()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await close_filter(pilot)
        await pilot.press("v")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        ml = screen.query_one(f"#list-{TAB_CHAT}", ModelList)
        rows = (ml.row_at(o.id) for o in ml.options if o.id is not None)
        shown = [r.name for r in rows if r is not None]
        assert {"Alpha", "Charlie", "Echo"} <= set(shown), shown
        assert len(shown) == len(set(shown)), shown


async def test_list_view_adds_only_new_models_when_more_load(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later page that repeats a held repo adds a row for its new repo only."""
    chat_pages: list[object] = []

    def _catalog(**kwargs: object) -> CatalogResult:
        # By call order, not offset: a prefetch can move the offset before the first fetch reads it.
        names = _HF_NAMES
        if kwargs.get("task") == ModelTask.CHAT:
            chat_pages.append(kwargs)
            if len(chat_pages) > 1:
                names = ("alpha", "kilo")
        models = [_hf_model(name) for name in names]
        return CatalogResult(total=100, limit=50, offset=0, models=models, has_more=True)

    monkeypatch.setattr(f"{_CATALOG}.get_catalog", _catalog)
    async with _App().run_test(size=(120, 40)) as pilot:
        assert await wait_until(pilot, lambda: isinstance(pilot.app.screen, CatalogScreen))
        screen = pilot.app.screen
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        assert await wait_until(
            pilot,
            lambda: bool(screen._hf_models) and tabs.active == TAB_CHAT,
            timeout=10.0,
        )
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await pilot.press("v")
        await pilot.pause()

        def _listed() -> list[str]:
            ml = screen.query_one(f"#list-{TAB_CHAT}", ModelList)
            rows = (ml.row_at(o.id) for o in ml.options if o.id is not None)
            return [r.name for r in rows if r is not None]

        # A scroll prefetch can load a later page before this key does.
        asked = len(chat_pages)
        await pilot.press("n")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert len(chat_pages) > asked
        assert sorted(_listed()) == sorted([*_ORDER, "Kilo"]), _listed()


async def test_library_grid_keeps_focus_when_a_refresh_removes_a_section(cloud) -> None:
    async with _library(list_view=False) as (pilot, screen):
        await pilot.press("j", "g")
        assert isinstance(screen.focused, ModelGrid)
        cloud[0] = []
        await _refresh_cloud(pilot, cloud)
        assert "gpt-4o" not in _grid_rows(screen)
        assert isinstance(screen.focused, ModelGrid)
        assert screen.focused.is_attached
        assert screen.focused.highlighted == 0


async def test_library_grid_keeps_the_focused_section_when_one_appears_above(
    cloud, manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server listing lands late, so Installed mounts above the focused Cloud section."""
    cloud[0] = [_cloud_group("gpt-4o", "o3")]
    listed = Event()

    def _listing() -> list[RemoteModel]:
        listed.wait(timeout=60.0)
        return [RemoteModel(n, ModelTask.CHAT, "", "", "ollama") for n in _REMOTE_NAMES]

    manager.list_native_identities.side_effect = lambda: []
    monkeypatch.setattr(f"{_CATALOG}.classify_all_remote_models", _listing)
    async with _App().run_test(size=(120, 40)) as pilot:
        assert await wait_until(pilot, lambda: isinstance(pilot.app.screen, CatalogScreen))
        screen = pilot.app.screen
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        assert await wait_until(
            pilot,
            lambda: bool(screen._hf_models) and tabs.active == TAB_CHAT,
            timeout=10.0,
        )
        # Every load but the held listing lands first, or the initial focus can pull Chat back.
        assert await wait_until(pilot, lambda: len(pilot.app.workers) == 1, timeout=10.0)
        await pilot.pause()
        await pilot.press("6")
        only_cloud = ["# Cloud", "gpt-4o", "o3"]
        assert await wait_until(
            pilot,
            lambda: tabs.active == TAB_LIBRARY and _grid_rows(screen) == only_cloud,
            timeout=10.0,
        )
        await pilot.press("j")
        grid = screen.focused
        assert isinstance(grid, ModelGrid)
        # A press can return before the grid handles it, so wait for the cursor.
        await pilot.press("right")
        assert await wait_until(pilot, lambda: grid.highlighted == 1, timeout=30)
        assert screen.focused is grid
        listed.set()
        both = ["# Installed", *_REMOTE_NAMES_SORTED, *only_cloud]
        assert await wait_until(pilot, lambda: _grid_rows(screen) == both, timeout=10.0)
        await pilot.pause()
        assert isinstance(screen.focused, ModelGrid)
        assert screen.focused.name == "Cloud"
        assert screen.focused.highlighted == 1


@pytest.mark.parametrize(
    "list_view, keys", [(False, ("j", "right")), (True, ("j", "j"))], ids=["grid", "list"]
)
async def test_library_keeps_a_cursor_moved_before_the_tab_places_its_own(
    held_cloud, monkeypatch: pytest.MonkeyPatch, list_view, keys
) -> None:
    """The tab places its first cursor after a refresh, so keys can reach the pane first."""
    held: list[Callable[[], None]] = []
    place_first_cursor = CatalogScreen._focus_tab_cursor
    monkeypatch.setattr(
        CatalogScreen,
        "_focus_tab_cursor",
        lambda screen, before: held.append(partial(place_first_cursor, screen, before)),
    )
    async with _library(list_view=list_view, rows_landed=held_cloud) as (pilot, screen):
        assert await wait_until(pilot, lambda: bool(held), timeout=10.0)
        assert screen.focused is None
        await pilot.press(keys[0])
        first = _cursor_ref(screen, list_view=list_view)
        await pilot.press(keys[1])
        moved = _cursor_ref(screen, list_view=list_view)
        assert moved != first
        held[-1]()
        await pilot.pause()
        assert _cursor_ref(screen, list_view=list_view) == moved


async def test_list_sort_places_its_cursor_before_the_next_key(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _App().run_test(size=(120, 40)) as pilot:
        assert await wait_until(pilot, lambda: isinstance(pilot.app.screen, CatalogScreen))
        screen = pilot.app.screen
        assert await wait_until(pilot, lambda: bool(screen._hf_models), timeout=10.0)
        await pilot.app.workers.wait_for_complete()
        await pilot.press("v")
        await pilot.pause()
        ml = screen.query_one(f"#list-{TAB_CHAT}", ModelList)

        def names() -> list[str]:
            rows = (ml.row_at(option.id) for option in ml.options if not option.disabled)
            return [row.name for row in rows if row is not None]

        await pilot.press("j", "j")
        unsorted = names()
        assert ml.highlighted != ml.selectable_index(0)
        later: list[Callable[[], object]] = []
        monkeypatch.setattr(
            screen, "call_after_refresh", lambda call, *args: later.append(partial(call, *args))
        )
        await pilot.press("s")
        assert names() != unsorted
        assert ml.highlighted == ml.selectable_index(0)
        await pilot.press("j")
        for call in later:
            call()
        await pilot.pause()
        assert ml.highlighted == ml.selectable_index(0, 1)


@pytest.mark.parametrize(
    "move, key",
    [(CatalogScreen.action_cursor_down, "j"), (CatalogScreen.action_cursor_up, "k")],
    ids=["down", "up"],
)
async def test_library_grid_cursor_key_focuses_the_grid_at_once(
    held_cloud, monkeypatch: pytest.MonkeyPatch, move, key
) -> None:
    """The first cursor step can run before a queued focus lands."""
    held: list[Callable[[], None]] = []
    place_first_cursor = CatalogScreen._focus_tab_cursor
    monkeypatch.setattr(
        CatalogScreen,
        "_focus_tab_cursor",
        lambda screen, before: held.append(partial(place_first_cursor, screen, before)),
    )
    seen: list[tuple[object, ModelGrid, int | None, int | None]] = []

    def two_moves_then_the_first_cursor(screen: CatalogScreen) -> None:
        move(screen)
        move(screen)
        grid = screen._first_grid_or_none()
        assert grid is not None
        focused, moved = screen.focused, grid.highlighted
        held[-1]()
        seen.append((focused, grid, moved, grid.highlighted))

    monkeypatch.setattr(CatalogScreen, move.__name__, two_moves_then_the_first_cursor)
    async with _library(list_view=False, rows_landed=held_cloud) as (pilot, screen):
        assert await wait_until(pilot, lambda: bool(held), timeout=10.0)
        assert screen.focused is None
        await pilot.press(key)
        [(focused, grid, moved, after)] = seen
        assert after == moved
        assert focused is grid


@asynccontextmanager
async def _library_before_its_rows(
    manager: MagicMock, monkeypatch: pytest.MonkeyPatch, *, list_view: bool
) -> AsyncIterator[tuple[Pilot, CatalogScreen, Event]]:
    """The empty Library tab, with the one listing of its rows held until the event is set."""
    listed = Event()

    def _remote() -> list[RemoteModel]:
        listed.wait(timeout=60.0)
        return [RemoteModel(n, ModelTask.CHAT, "", "", "ollama") for n in _REMOTE_NAMES]

    manager.list_native_identities.side_effect = lambda: []
    monkeypatch.setattr(f"{_CATALOG}.classify_all_remote_models", _remote)
    async with _App().run_test(size=(120, 40)) as pilot:
        assert await wait_until(pilot, lambda: isinstance(pilot.app.screen, CatalogScreen))
        screen = pilot.app.screen
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        assert await wait_until(
            pilot,
            lambda: bool(screen._hf_models) and tabs.active == TAB_CHAT,
            timeout=10.0,
        )
        assert await wait_until(pilot, lambda: len(pilot.app.workers) == 1, timeout=10.0)
        await pilot.pause()
        if list_view:
            await pilot.press("v")
        await pilot.press("6")
        assert await wait_until(pilot, lambda: tabs.active == TAB_LIBRARY, timeout=10.0)
        await pilot.pause()
        assert _grid_rows(screen) == []
        try:
            yield pilot, screen, listed
        finally:
            listed.set()


async def _land_rows(pilot: Pilot, screen: CatalogScreen, listed: Event) -> None:
    listed.set()
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()
    assert _grid_rows(screen) == ["# Installed", *_REMOTE_NAMES_SORTED]


async def test_library_grid_focuses_its_first_rows_when_they_land(manager, monkeypatch) -> None:
    async with _library_before_its_rows(manager, monkeypatch, list_view=False) as held:
        pilot, screen, listed = held
        await _land_rows(pilot, screen, listed)
        assert isinstance(screen.focused, ModelGrid)
        assert screen.focused.name == "Installed"
        assert screen.focused.highlighted == 0


async def test_library_rows_that_land_leave_the_search_focused(manager, monkeypatch) -> None:
    async with _library_before_its_rows(manager, monkeypatch, list_view=False) as held:
        pilot, screen, listed = held
        await open_filter(pilot)
        search = screen.focused
        assert search is screen._search_input
        await _land_rows(pilot, screen, listed)
        assert screen.focused is search


async def test_library_rows_that_land_in_list_view_focus_no_grid(manager, monkeypatch) -> None:
    async with _library_before_its_rows(manager, monkeypatch, list_view=True) as held:
        pilot, screen, listed = held
        await _land_rows(pilot, screen, listed)
        assert not isinstance(screen.focused, ModelGrid)


def _cursor_heading(screen: CatalogScreen) -> str | None:
    """The heading of the focused grid that has a highlighted card."""
    grid = screen.focused
    if not isinstance(grid, ModelGrid) or grid.highlighted is None:
        return None
    return grid.name


async def test_library_refresh_leaves_another_tab_on_screen(cloud) -> None:
    async with _library(list_view=False) as (pilot, screen):
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        await pilot.press("2")
        assert await wait_until(pilot, lambda: tabs.active == TAB_CHAT, timeout=10.0)
        # The tab takes its cursor after the key press, and "j" leaves the one-card grid by
        # a message and a queued focus.
        assert await wait_until(
            pilot, lambda: _cursor_heading(screen) == PICKS_SECTION_HEADING, timeout=10.0
        )
        await pilot.press("j")
        assert await wait_until(
            pilot, lambda: _cursor_heading(screen) == msg.HEADING_INSTALLED, timeout=10.0
        )
        focused = screen.focused
        cloud[0] = []
        await _refresh_cloud(pilot, cloud)
        assert "gpt-4o" not in _grid_rows(screen)
        assert tabs.active == TAB_CHAT
        assert screen.focused is focused


async def test_library_cloud_count_follows_a_refresh(cloud) -> None:
    async with _library(list_view=False) as (pilot, screen):
        label = screen.query_one("#sort-label", Static)
        summary = msg.CATALOG_FRONTIER_SUMMARY
        assert str(label.render()) == summary.format(count=1, providers=1)
        cloud[0] = [_cloud_group("gpt-4o", "o3")]
        await _refresh_cloud(pilot, cloud)
        assert str(label.render()) == summary.format(count=2, providers=1)


def _row(name: str, *, ref: str, installed: bool = True) -> LocalCatalogRow:
    return LocalCatalogRow(
        name=name,
        task=ModelTask.CHAT,
        params="--",
        size="--",
        quant="--",
        downloads="--",
        featured=False,
        installed=installed,
        sort_downloads=0,
        sort_size=0.0,
        ref=ref,
    )


def test_sort_installed_breaks_a_name_tie_by_ref() -> None:
    rows = [_row("Same", ref="ollama/same"), _row("same", ref="lm_studio/same")]
    assert [r.ref for r in sort_installed(rows)] == ["lm_studio/same", "ollama/same"]


def test_sort_installed_leaves_every_other_row_in_its_place() -> None:
    rows = [
        _row("zulu", ref="z"),
        _row("yankee", ref="y", installed=False),
        _row("alpha", ref="a"),
        _row("bravo", ref="b", installed=False),
    ]
    assert [r.name for r in sort_installed(rows)] == ["alpha", "yankee", "zulu", "bravo"]
