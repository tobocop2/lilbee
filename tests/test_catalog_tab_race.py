"""The tab the user picks stays shown while the previous tab's rows land (issue #2374)."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from unittest.mock import MagicMock

import pytest
from textual.pilot import Pilot
from textual.widgets import Input, TabbedContent

from lilbee.app.services import set_services
from lilbee.catalog.models import CatalogModel, CatalogResult
from lilbee.catalog.types import ModelTask
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from tests._async_wait import comes, wait_until
from tests._lilbee_app_test_host import LilbeeAppHost, send_key_burst
from tests.conftest import make_mock_services

# The oracle: the tab strip as the screen help states it, not the screen's own id table.
_STRIP = ("discover", "chat", "embed", "vision", "rerank", "library")
_LOADING = ("chat", "embed", "vision", "rerank")
_TASKS = {
    "chat": ModelTask.CHAT,
    "embed": ModelTask.EMBEDDING,
    "vision": ModelTask.VISION,
    "rerank": ModelTask.RERANK,
}
_Gates = dict[ModelTask, threading.Event]


def _key_for(tab: str) -> str:
    return str(_STRIP.index(tab) + 1)


def _late_model(task: ModelTask) -> CatalogModel:
    return CatalogModel(
        hf_repo=f"acme/late-{task.value}-GGUF",
        gguf_filename="late-Q4_K_M.gguf",
        size_gb=0.5,
        min_ram_gb=1.0,
        description="",
        featured=False,
        downloads=1,
        task=task,
    )


@pytest.fixture
def gates(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Gates]:
    """One gate for each task's listing; the listing returns when its gate opens."""
    opened = {task: threading.Event() for task in _TASKS.values()}

    def listing(*args: object, task: ModelTask, **kwargs: object) -> CatalogResult:
        opened[task].wait(30)
        models = [_late_model(task)]
        return CatalogResult(total=1, limit=1, offset=0, models=models, has_more=False)

    monkeypatch.setattr("lilbee.cli.tui.screens.catalog.get_catalog", listing)
    monkeypatch.setattr("lilbee.cli.tui.screens.catalog.classify_all_remote_models", lambda: [])
    monkeypatch.setattr("lilbee.modelhub.model_manager.discover_api_model_groups", lambda: [])
    yield opened
    _open_all(opened)


def _open_all(gates: _Gates) -> None:
    for gate in gates.values():
        gate.set()


def _old_task(old: str) -> ModelTask:
    """The listing in flight on *old*; a tab with none of its own waits on Chat's."""
    return _TASKS.get(old, ModelTask.CHAT)


def _install_late_models() -> None:
    """Mark every late row installed, so Library mounts a grid when a listing lands."""
    manager = MagicMock()
    manager.list_native_identities.return_value = [_late_model(t).ref for t in _TASKS.values()]
    set_services(make_mock_services(model_manager=manager))


@asynccontextmanager
async def _catalog(gates: _Gates, old: str) -> AsyncIterator[tuple[Pilot, CatalogScreen]]:
    """The catalog on *old* with its first rows painted and its listing still held."""
    if old == "library":
        _install_late_models()
    async with LilbeeAppHost().run_test(size=(120, 40)) as pilot:
        try:
            screen = CatalogScreen()
            await pilot.app.push_screen(screen)
            await wait_until(pilot, lambda: screen._activation_settled)
            await wait_until(pilot, lambda: isinstance(screen.focused, ModelGrid))
            await pilot.pause()
            if old != "chat":
                await pilot.press(_key_for(old))
            tabs = screen.query_one("#catalog-tabs", TabbedContent)
            await wait_until(pilot, lambda: tabs.active == old)
            for _ in range(3):
                await pilot.pause()
            assert tabs.active == old
            yield pilot, screen
        finally:
            # A held listing keeps its worker thread alive past the app's exit.
            _open_all(gates)
            set_services(None)


def _watch_tabs(screen: CatalogScreen) -> list[str]:
    """Record every tab the strip shows from now on."""
    shown: list[str] = []
    tabs = screen.query_one("#catalog-tabs", TabbedContent)

    def record(tab: str) -> None:
        shown.append(tab)

    screen.watch(tabs, "active", record, init=False)
    return shown


async def _land_until_focus_moves(screen: CatalogScreen, gate: threading.Event) -> None:
    """Open *gate* and return on the loop turn that focuses a grid the landing mounted."""
    before = set(screen.query(ModelGrid))
    gate.set()
    for _ in range(2_000_000):
        if isinstance(screen.focused, ModelGrid) and screen.focused not in before:
            return
        await asyncio.sleep(0)
    raise AssertionError("the landing never focused a new grid")


async def _land_until_rails_fill(screen: CatalogScreen, gate: threading.Event) -> None:
    """Open *gate* and return on the loop turn that puts its row on a Discover rail."""
    late = _late_model(ModelTask.CHAT).ref
    rails = screen.query_one("#discover-rails")
    gate.set()
    for _ in range(2_000_000):
        if any(row.ref == late for grid in rails.query(ModelGrid) for row in grid.rows):
            return
        await asyncio.sleep(0)
    raise AssertionError("the landing never reached the rails")


async def _assert_only_shows(
    pilot: Pilot, screen: CatalogScreen, shown: list[str], target: str
) -> None:
    await comes(pilot, lambda: shown != [target])
    assert shown == [target], f"the {target!r} tab was picked, the strip showed {shown}"
    assert screen._active_tab_id_cache == target


_NUMBER_CELLS = [(old, new) for old in _STRIP for new in _STRIP if new != old]
_NUMBER_IDS = [f"{old}-to-{new}" for old, new in _NUMBER_CELLS]


_RACE_CELLS = [(old, new) for old, new in _NUMBER_CELLS if old != "discover"]
_RACE_IDS = [f"{old}-to-{new}" for old, new in _RACE_CELLS]


@pytest.mark.parametrize(("old", "new"), _RACE_CELLS, ids=_RACE_IDS)
async def test_number_key_during_a_load_wins(gates: _Gates, old: str, new: str) -> None:
    async with _catalog(gates, old) as (pilot, screen):
        await _land_until_focus_moves(screen, gates[_old_task(old)])
        shown = _watch_tabs(screen)
        await pilot.press(_key_for(new))
        await _assert_only_shows(pilot, screen, shown, new)


_CYCLE_CELLS = [(old, key) for old in _LOADING for key in ("less_than_sign", "greater_than_sign")]
_CYCLE_IDS = [f"{old}-{key}" for old, key in _CYCLE_CELLS]


@pytest.mark.parametrize(("old", "key"), _CYCLE_CELLS, ids=_CYCLE_IDS)
async def test_cycle_key_during_a_load_wins(gates: _Gates, old: str, key: str) -> None:
    step = -1 if key == "less_than_sign" else 1
    new = _STRIP[(_STRIP.index(old) + step) % len(_STRIP)]
    async with _catalog(gates, old) as (pilot, screen):
        await _land_until_focus_moves(screen, gates[_TASKS[old]])
        shown = _watch_tabs(screen)
        await pilot.press(key)
        await _assert_only_shows(pilot, screen, shown, new)


@pytest.mark.parametrize("old", _LOADING)
async def test_two_keys_in_one_burst_during_a_load_win(gates: _Gates, old: str) -> None:
    """A terminal delivers ``66`` as one read, so both keys queue before anything drains."""
    async with _catalog(gates, old) as (pilot, screen):
        await _land_until_focus_moves(screen, gates[_TASKS[old]])
        shown = _watch_tabs(screen)
        send_key_burst(pilot.app, "6", "6")
        await wait_until(pilot, lambda: bool(shown))
        await _assert_only_shows(pilot, screen, shown, "library")


# Rows below hold at the base and must hold at the head.


@pytest.mark.parametrize("new", [tab for tab in _STRIP if tab != "discover"])
async def test_number_key_from_discover_as_rows_land_switches(gates: _Gates, new: str) -> None:
    """A landing on Discover fills the rails and moves no focus."""
    async with _catalog(gates, "discover") as (pilot, screen):
        await _land_until_rails_fill(screen, gates[ModelTask.CHAT])
        shown = _watch_tabs(screen)
        await pilot.press(_key_for(new))
        await _assert_only_shows(pilot, screen, shown, new)


@pytest.mark.parametrize("old", _LOADING)
async def test_second_press_after_a_load_switches(gates: _Gates, old: str) -> None:
    async with _catalog(gates, old) as (pilot, screen):
        await _land_until_focus_moves(screen, gates[_TASKS[old]])
        await pilot.press("6", "6")
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        await wait_until(pilot, lambda: tabs.active == "library")
        await comes(pilot, lambda: tabs.active != "library")
        assert tabs.active == "library"


@pytest.mark.parametrize(("old", "new"), _NUMBER_CELLS, ids=_NUMBER_IDS)
async def test_number_key_with_no_landing_switches(gates: _Gates, old: str, new: str) -> None:
    async with _catalog(gates, old) as (pilot, screen):
        shown = _watch_tabs(screen)
        await pilot.press(_key_for(new))
        await _assert_only_shows(pilot, screen, shown, new)


@pytest.mark.parametrize("old", _LOADING)
async def test_landing_after_the_switch_leaves_the_new_tab(gates: _Gates, old: str) -> None:
    async with _catalog(gates, old) as (pilot, screen):
        shown = _watch_tabs(screen)
        await pilot.press("6")
        gates[_TASKS[old]].set()
        await pilot.app.workers.wait_for_complete()
        await _assert_only_shows(pilot, screen, shown, "library")


@pytest.mark.parametrize("old", _LOADING)
async def test_list_view_number_key_during_a_load_wins(gates: _Gates, old: str) -> None:
    async with _catalog(gates, old) as (pilot, screen):
        await pilot.press("v")
        await wait_until(pilot, lambda: not screen._grid_view)
        shown = _watch_tabs(screen)
        gates[_TASKS[old]].set()
        await pilot.press("6")
        await _assert_only_shows(pilot, screen, shown, "library")


async def test_digit_in_the_filter_does_not_switch(gates: _Gates) -> None:
    async with _catalog(gates, "chat") as (pilot, screen):
        await pilot.press("slash")
        await wait_until(pilot, lambda: isinstance(screen.focused, Input))
        shown = _watch_tabs(screen)
        await pilot.press("6")
        await comes(pilot, lambda: shown != [])
        assert shown == []
