"""Installed models stay listed when the Hugging Face Hub refuses every request."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import httpx
import pytest
from textual.pilot import Pilot
from textual.widgets import TabbedContent

from lilbee import mcp_server
from lilbee.app.services import get_services, set_services
from lilbee.catalog.hf_client import HfClient, HfPage
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.query import get_catalog
from lilbee.catalog.types import CatalogSize, ModelTask
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_utils import TAB_CHAT, TAB_DISCOVER, TAB_LIBRARY
from lilbee.cli.tui.widgets.discover_rails import DiscoverRails
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from lilbee.cli.tui.widgets.model_list import ModelList
from lilbee.core.config import cfg
from lilbee.modelhub.model_manager import ModelManager
from lilbee.modelhub.registry import ModelRegistry
from lilbee.server.handlers.models import models_catalog
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.conftest import (
    SAMPLE_PICKS,
    install_fake_model,
    make_hf_client,
    make_mock_services,
    make_test_catalog_model,
)

# Two unrelated models that are in no pick list and no engine list.
_CHAT_REPO = "acme/Aurora-8B-GGUF"
_EMBED_REPO = "lantern/Harbor-Embed-GGUF"


def _refuse_429(url: str, **_kwargs: object) -> httpx.Response:
    return httpx.Response(429, request=httpx.Request("GET", url))


def _refuse_connection(url: str, **_kwargs: object) -> httpx.Response:
    raise httpx.ConnectError("refused", request=httpx.Request("GET", url))


@pytest.fixture(params=[_refuse_429, _refuse_connection], ids=["429", "refused"])
def hub_down(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "get", request.param)
    monkeypatch.setattr("lilbee.modelhub.model_manager.discover_api_model_groups", lambda: [])


@pytest.fixture
def manager(tmp_path) -> Iterator[ModelManager]:
    """A real manager over a registry that holds two installed models, two quants of one."""
    cfg.models_dir = tmp_path / "models"
    install_fake_model(_CHAT_REPO, "aurora-8b-Q4_K_M.gguf", ModelTask.CHAT)
    install_fake_model(_CHAT_REPO, "aurora-8b-Q8_0.gguf", ModelTask.CHAT)
    install_fake_model(_EMBED_REPO, "harbor-Q4_K_M.gguf", ModelTask.EMBEDDING)
    hf_client = make_hf_client(cfg)
    mm = ModelManager(cfg.models_dir, cfg, hf_client=hf_client)
    set_services(
        make_mock_services(
            model_manager=mm, hf_client=hf_client, registry=ModelRegistry(cfg.models_dir)
        )
    )
    yield mm
    set_services(None)


def _listed(manager: ModelManager, **filters: object) -> list[str]:
    result = get_catalog(hf_client=get_services().hf_client, model_manager=manager, **filters)
    return [m.hf_repo for m in result.models]


@pytest.mark.parametrize("installed", [None, True])
@pytest.mark.parametrize("featured", [None, False])
def test_catalog_lists_each_installed_repo_once(hub_down, manager, installed, featured) -> None:
    listed = _listed(manager, installed=installed, featured=featured, limit=100)
    assert listed.count(_CHAT_REPO) == 1
    assert listed.count(_EMBED_REPO) == 1


def test_installed_rows_obey_the_other_filters(hub_down, manager) -> None:
    assert _listed(manager, installed=True, task=ModelTask.EMBEDDING) == [_EMBED_REPO]
    assert _listed(manager, installed=True, search="aurora") == [_CHAT_REPO]
    assert _listed(manager, installed=True, size=CatalogSize.MEDIUM) == [_CHAT_REPO]
    assert _CHAT_REPO not in _listed(manager, installed=False, limit=100)
    assert _CHAT_REPO not in _listed(manager, featured=True, limit=100)


def test_installed_rows_page_without_repeats(hub_down, manager) -> None:
    pages = [_listed(manager, installed=True, limit=1, offset=i) for i in range(3)]
    assert sorted(repo for page in pages for repo in page) == [_CHAT_REPO, _EMBED_REPO]


def test_rest_listing_shows_installed_models(hub_down, manager) -> None:
    response = asyncio.run(models_catalog(installed=True))
    rows = {row.hf_repo: row for row in response.models}
    assert set(rows) == {_CHAT_REPO, _EMBED_REPO}
    assert all(row.installed for row in rows.values())
    assert rows[_CHAT_REPO].gguf_filename == "aurora-8b-Q4_K_M.gguf"


def test_mcp_listing_shows_installed_models(hub_down, manager) -> None:
    result = mcp_server.catalog_browse(installed=True)
    assert {row["ref"] for row in result["models"]} == {_CHAT_REPO, _EMBED_REPO}


def _hub_row() -> CatalogModel:
    return make_test_catalog_model(name="Aurora", hf_repo=_CHAT_REPO)


@pytest.fixture
def hub_lists_the_installed_model(monkeypatch: pytest.MonkeyPatch) -> None:
    page = HfPage(models=[_hub_row()], next_cursor=None)
    monkeypatch.setattr(HfClient, "fetch_models", lambda self, **_kwargs: page)
    monkeypatch.setattr("lilbee.modelhub.model_manager.discover_api_model_groups", lambda: [])
    monkeypatch.setattr(httpx, "get", _refuse_connection)


def test_the_hub_row_of_an_installed_model_is_not_listed_twice(
    hub_lists_the_installed_model, manager
) -> None:
    result = get_catalog(
        hf_client=get_services().hf_client, model_manager=manager, task=ModelTask.CHAT, limit=100
    )
    rows = [m for m in result.models if m.hf_repo == _CHAT_REPO]
    assert [m.gguf_filename for m in rows] == ["aurora-8b-Q4_K_M.gguf"]


def test_an_engine_listed_row_stands_for_its_installed_model(
    hub_down, manager, monkeypatch
) -> None:
    listed = _hub_row()
    monkeypatch.setattr("lilbee.catalog.query._engine_rows", lambda offers, **_kwargs: [listed])
    result = get_catalog(
        hf_client=get_services().hf_client, model_manager=manager, task=ModelTask.CHAT, limit=100
    )
    rows = [m for m in result.models if m.hf_repo == _CHAT_REPO]
    assert rows == [listed]


def test_a_manifest_of_an_unknown_task_gets_no_row(tmp_path) -> None:
    cfg.models_dir = tmp_path / "models"
    install_fake_model(_CHAT_REPO, "aurora-8b-Q4_K_M.gguf", "hologram")
    mm = ModelManager(cfg.models_dir, cfg, hf_client=make_hf_client(cfg))
    assert mm.installed_entries() == []


class _App(LilbeeAppHost):
    def on_mount(self) -> None:
        self.push_screen(CatalogScreen())


def _grid_refs(screen: CatalogScreen, tab: str) -> list[str]:
    return [r.ref for g in screen._grid_for_tab(tab).query(ModelGrid) for r in g.rows]


def _list_refs(screen: CatalogScreen, tab: str) -> list[str]:
    ml = screen.query_one(f"#list-{tab}", ModelList)
    rows = (ml.row_at(o.id) for o in ml.options if o.id is not None)
    return [r.ref for r in rows if r is not None]


async def _open_chat(pilot: Pilot) -> CatalogScreen:
    assert await wait_until(pilot, lambda: isinstance(pilot.app.screen, CatalogScreen))
    screen = pilot.app.screen
    tabs = screen.query_one("#catalog-tabs", TabbedContent)
    assert await wait_until(pilot, lambda: tabs.active == TAB_CHAT, timeout=10.0)
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()
    return screen


@pytest.mark.parametrize("list_view", [False, True], ids=["grid", "list"])
async def test_chat_and_library_tabs_show_installed_models(hub_down, manager, list_view) -> None:
    refs = _list_refs if list_view else _grid_refs
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        if list_view:
            await pilot.press("v")
        assert await wait_until(pilot, lambda: _CHAT_REPO in refs(screen, TAB_CHAT))
        assert refs(screen, TAB_CHAT).count(_CHAT_REPO) == 1
        assert _EMBED_REPO not in refs(screen, TAB_CHAT)
        await pilot.press("6")
        assert await wait_until(pilot, lambda: _EMBED_REPO in refs(screen, TAB_LIBRARY))
        assert refs(screen, TAB_LIBRARY).count(_CHAT_REPO) == 1


async def test_the_tabs_list_an_installed_model_once_when_the_hub_lists_it(
    hub_lists_the_installed_model, manager
) -> None:
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        assert await wait_until(pilot, lambda: bool(screen._hf_models))
        assert _grid_refs(screen, TAB_CHAT).count(_CHAT_REPO) == 1


async def test_delete_removes_an_installed_row_while_the_hub_is_down(hub_down, manager) -> None:
    # One quant per repo, so a single delete removes the whole row.
    assert manager.remove(f"{_CHAT_REPO}/aurora-8b-Q8_0.gguf")
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        await pilot.press("6")
        assert await wait_until(pilot, lambda: _CHAT_REPO in _grid_refs(screen, TAB_LIBRARY))
        await pilot.press("j", "g", "d", "d")
        assert await wait_until(pilot, lambda: len(manager.installed_entries()) == 1)
        gone = {_CHAT_REPO, _EMBED_REPO} - {m.hf_repo for m in manager.installed_entries()}
        assert await wait_until(pilot, lambda: not gone & set(_grid_refs(screen, TAB_LIBRARY)))


async def test_an_installed_pick_is_listed_once(hub_down, manager) -> None:
    pick = SAMPLE_PICKS[0].hf_repo
    install_fake_model(pick, "tiny-Q4_K_M.gguf", ModelTask.CHAT)
    assert _listed(manager, limit=100).count(pick) == 1
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        await pilot.press("6")
        assert await wait_until(pilot, lambda: _EMBED_REPO in _grid_refs(screen, TAB_LIBRARY))
        assert _grid_refs(screen, TAB_LIBRARY).count(pick) == 1


async def test_search_and_discover_show_installed_models(hub_down, manager) -> None:
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        await pilot.press("slash", *"aurora")
        assert await wait_until(pilot, lambda: _grid_refs(screen, TAB_CHAT) == [_CHAT_REPO])
        await pilot.press("escape", "1")
        rails = screen.query_one(DiscoverRails)
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        assert await wait_until(pilot, lambda: tabs.active == TAB_DISCOVER)
        assert await wait_until(
            pilot,
            lambda: _CHAT_REPO in [r.ref for g in rails.query(ModelGrid) for r in g.rows],
        )
