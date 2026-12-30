"""A callback the catalog queued does nothing once the catalog is closed."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Iterator
from unittest.mock import patch

import pytest
from textual.app import ComposeResult
from textual.pilot import Pilot
from textual.screen import ModalScreen
from textual.widgets import Footer, TabbedContent

from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_utils import TAB_CHAT, TAB_LIBRARY
from tests._async_wait import wait_until
from tests._held_callbacks import HeldCallbacks
from tests._lilbee_app_test_host import LilbeeAppHost

_CATALOG_FETCHES = (
    "_fetch_remote_models",
    "_fetch_frontier_models",
    "_fetch_installed_names",
    "_fetch_families",
    "_ensure_task_initial_fetch",
)


class _Host(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield Footer()


@pytest.fixture(autouse=True)
def _no_fetches() -> Iterator[None]:
    with contextlib.ExitStack() as stack:
        for name in _CATALOG_FETCHES:
            stack.enter_context(patch.object(CatalogScreen, name))
        yield


@contextlib.asynccontextmanager
async def _settled_catalog() -> AsyncIterator[tuple[_Host, CatalogScreen, Pilot[None]]]:
    app = _Host()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await app.push_screen(screen)
        assert await wait_until(pilot, lambda: TAB_CHAT in screen._grid_cache_keys)
        await pilot.pause()
        yield app, screen, pilot


async def _close(app: _Host, pilot: Pilot[None], screen: CatalogScreen) -> None:
    await pilot.press("q")
    assert await wait_until(pilot, lambda: not screen.is_attached)
    assert not screen.query("#catalog-tabs"), "the closed catalog still has its tabs"


async def test_closing_before_the_first_tab_is_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _Host()
    async with app.run_test(size=(120, 40)) as pilot:
        held = HeldCallbacks(monkeypatch, CatalogScreen)
        screen = CatalogScreen()
        await app.push_screen(screen)
        assert await wait_until(pilot, lambda: "_activate_initial_tab" in held.names)
        assert await wait_until(pilot, lambda: "_refresh" in held.names)
        await _close(app, pilot, screen)
        await held.run(app, pilot)
        assert app.return_code is None


@pytest.mark.parametrize(
    ("view_key", "key", "callback"),
    [
        (None, "6", "_focus_tab_cursor"),
        (None, "3", "_focus_tab_cursor"),
        ("v", "6", "_focus_tab_cursor"),
    ],
    ids=["library-tab", "task-tab", "list-view-tab"],
)
async def test_closing_after_a_key_queued_a_cursor_move(
    monkeypatch: pytest.MonkeyPatch, view_key: str | None, key: str, callback: str
) -> None:
    async with _settled_catalog() as (app, screen, pilot):
        if view_key is not None:
            await pilot.press(view_key)
            await pilot.pause()
        held = HeldCallbacks(monkeypatch, CatalogScreen)
        await pilot.press(key)
        assert await wait_until(pilot, lambda: callback in held.names)
        await _close(app, pilot, screen)
        await held.run(app, pilot)
        assert app.return_code is None


@pytest.mark.parametrize("covered", [False, True], ids=["shown", "under-a-dialog"])
async def test_an_open_catalog_runs_its_cursor_move(
    monkeypatch: pytest.MonkeyPatch, covered: bool
) -> None:
    async with _settled_catalog() as (app, screen, pilot):
        held = HeldCallbacks(monkeypatch, CatalogScreen)
        await pilot.press("6")
        assert await wait_until(pilot, lambda: "_focus_tab_cursor" in held.names)
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        assert tabs.active == TAB_LIBRARY
        if covered:
            await app.push_screen(ModalScreen())
        moved: list[bool] = []
        monkeypatch.setattr(screen, "_focus_first_result", lambda: moved.append(True))
        await held.run(app, pilot)
        assert moved == [True]


async def test_a_closed_catalog_has_no_rows_to_judge() -> None:
    async with _settled_catalog() as (app, screen, pilot):
        await _close(app, pilot, screen)
        assert screen._active_grids() == []
        assert screen._rows_in_front() == []
        assert screen._held_rows() == frozenset()
