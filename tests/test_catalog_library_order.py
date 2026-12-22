"""The installed rows of the catalog Library tab keep one order on every build path."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from unittest.mock import MagicMock

import pytest
from textual.pilot import Pilot
from textual.widgets import TabbedContent

from lilbee.app.services import set_services
from lilbee.catalog.models import CatalogModel, CatalogResult, ModelFamily, ModelVariant
from lilbee.catalog.types import ModelSource, ModelTask
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_grouping import sort_installed
from lilbee.cli.tui.screens.catalog_utils import TAB_CHAT, TAB_LIBRARY, LocalCatalogRow
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from lilbee.cli.tui.widgets.model_list import ModelList
from lilbee.modelhub.model_manager import RemoteModel
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.conftest import make_mock_services, make_test_catalog_model

_CATALOG = "lilbee.cli.tui.screens.catalog"
# No source order is the name order, and the one featured model sorts last.
_HF_NAMES = ("echo", "charlie", "alpha")
_REMOTE_NAMES = ("delta", "bravo")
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

    def _remove(ref: str) -> bool:
        identities.remove(ref)
        return True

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
    grids = screen._grid_for_tab(TAB_LIBRARY).query(ModelGrid)
    return [r.name for g in grids for r in g.rows if r.installed]


def _list_names(screen: CatalogScreen) -> list[str]:
    ml = screen.query_one(f"#list-{TAB_LIBRARY}", ModelList)
    rows = (ml.row_at(o.id) for o in ml.options if o.id is not None)
    return [r.name for r in rows if r is not None and r.installed]


@asynccontextmanager
async def _library(*, list_view: bool) -> AsyncIterator[tuple[Pilot, CatalogScreen]]:
    async with _App().run_test(size=(120, 40)) as pilot:
        assert await wait_until(pilot, lambda: isinstance(pilot.app.screen, CatalogScreen))
        screen = pilot.app.screen
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        assert await wait_until(
            pilot,
            lambda: bool(screen._hf_models and screen._remote_models) and tabs.active == TAB_CHAT,
            timeout=10.0,
        )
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
        await pilot.press("slash", "l")
        assert await wait_until(pilot, lambda: names(screen) == kept, timeout=10.0), (
            names(screen),
            screen._get_search_text(),
        )


@pytest.mark.parametrize("list_view", [False, True], ids=["grid", "list"])
async def test_library_order_holds_after_a_delete_refreshes_it(manager, list_view) -> None:
    """``g`` then ``d`` acts on the first name, and the refreshed tab keeps the order."""
    names = _list_names if list_view else _grid_names
    async with _library(list_view=list_view) as (pilot, screen):
        # The list starts with a heading; the grid takes the cursor from a move key.
        await pilot.press(*(("g", "j") if list_view else ("j", "g")))
        await pilot.press("d", "d")
        assert await wait_until(pilot, lambda: names(screen) == _ORDER[1:], timeout=10.0), names(
            screen
        )
        manager.remove.assert_called_once_with("test/alpha-GGUF")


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
