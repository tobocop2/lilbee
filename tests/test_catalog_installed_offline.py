"""Installed models stay listed when the Hugging Face Hub refuses every request."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from dataclasses import replace
from unittest import mock

import httpx
import pytest
from huggingface_hub import HfApi
from huggingface_hub.hf_api import ModelInfo
from textual.pilot import Pilot
from textual.widgets import TabbedContent

from lilbee import mcp_server
from lilbee.app.services import get_services, set_services
from lilbee.catalog.formatting import parse_param_count
from lilbee.catalog.hf_client import HF_API_URL
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.query import get_catalog
from lilbee.catalog.runnable import EngineOffer, EngineState, Hidden, HiddenReason
from lilbee.catalog.types import CatalogSize, ModelCompat, ModelFormat, ModelTask
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_utils import TAB_CHAT, TAB_DISCOVER, TAB_LIBRARY
from lilbee.cli.tui.widgets.discover_rails import DiscoverRails
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from lilbee.cli.tui.widgets.model_list import ModelList
from lilbee.core.config import cfg
from lilbee.modelhub.model_manager import ModelManager
from lilbee.modelhub.registry import ModelManifest, ModelRegistry
from lilbee.providers.fleet.engines import LLAMA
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
# Each test stubs the transport itself, so the real listing code runs.
pytestmark = pytest.mark.real_hf_client

_CHAT_REPO = "acme/Aurora-8B-GGUF"
_OTHER_CHAT_REPO = "lantern/Quill-3B-GGUF"
_EMBED_REPO = "lantern/Harbor-Embed-GGUF"


def _refuse_429(url: str, **_kwargs: object) -> httpx.Response:
    return httpx.Response(429, request=httpx.Request("GET", url))


def _refuse_connection(url: str, **_kwargs: object) -> httpx.Response:
    raise httpx.ConnectError("refused", request=httpx.Request("GET", url))


def _no_model_info(_api: HfApi, repo: str, **_kwargs: object) -> ModelInfo:
    raise OSError(f"refused: {repo}")


@pytest.fixture(params=[_refuse_429, _refuse_connection], ids=["429", "refused"])
def hub_down(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "get", request.param)
    monkeypatch.setattr(HfApi, "model_info", _no_model_info)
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


def _repo_payload(repo: str) -> dict[str, object]:
    return {
        "id": repo,
        "pipeline_tag": "text-generation",
        "downloads": 4321,
        "tags": ["gguf", "abliterated"],
        "cardData": {"description": "A model card."},
        "gguf": {"total": 8_000_000_000, "architecture": "llama"},
        "siblings": [{"rfilename": "aurora-8b-Q4_K_M.gguf"}],
    }


def _serve(monkeypatch: pytest.MonkeyPatch, *payloads: dict[str, object]) -> list[str]:
    """A Hub that lists *payloads* and resolves each id in any letter case; returns the reads."""
    by_key = {str(p["id"]).lower(): p for p in payloads}
    reads: list[str] = []

    def _listing(url: str, **_kwargs: object) -> httpx.Response:
        request = httpx.Request("GET", url)
        if url == HF_API_URL:
            return httpx.Response(200, json=list(payloads), request=request)
        # A plain GET of one repo: the Hub redirects another spelling, which is not followed.
        repo = url.removeprefix(f"{HF_API_URL}/")
        exact = [p for p in payloads if p["id"] == repo]
        if exact:
            return httpx.Response(200, json=exact[0], request=request)
        return httpx.Response(307, request=request)

    def _model_info(_api: HfApi, repo: str, **_kwargs: object) -> ModelInfo:
        reads.append(repo)
        if repo.lower() not in by_key:
            raise OSError(f"no such repo: {repo}")
        return ModelInfo(**by_key[repo.lower()])

    monkeypatch.setattr("lilbee.modelhub.model_manager.discover_api_model_groups", lambda: [])
    monkeypatch.setattr(httpx, "get", _listing)
    monkeypatch.setattr(HfApi, "model_info", _model_info)
    return reads


@pytest.fixture
def hub_lists_the_installed_model(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    return _serve(monkeypatch, _repo_payload(_CHAT_REPO))


def test_the_hub_row_of_an_installed_model_is_not_listed_twice(
    hub_lists_the_installed_model, manager
) -> None:
    result = get_catalog(
        hf_client=get_services().hf_client, model_manager=manager, task=ModelTask.CHAT, limit=100
    )
    rows = [m for m in result.models if m.hf_repo == _CHAT_REPO]
    assert [m.gguf_filename for m in rows] == ["aurora-8b-Q4_K_M.gguf"]


def test_an_installed_row_carries_what_the_hub_says(hub_lists_the_installed_model, manager) -> None:
    rows = {r.hf_repo: r for r in asyncio.run(models_catalog(installed=True)).models}
    hub = rows[_CHAT_REPO]
    assert (hub.safety_stripped, hub.architecture, hub.downloads) == (True, "llama", 4321)
    assert hub.description == "A model card."
    # The Hub does not know the embedding model, so its manifest stands.
    assert (rows[_EMBED_REPO].downloads, rows[_EMBED_REPO].safety_stripped) == (0, False)


def test_an_installed_row_keeps_its_local_data_while_the_hub_is_down(hub_down, manager) -> None:
    (row,) = [
        m
        for m in get_catalog(
            hf_client=get_services().hf_client, model_manager=manager, installed=True
        ).models
        if m.hf_repo == _CHAT_REPO
    ]
    (entry,) = [m for m in manager.installed_entries() if m.hf_repo == _CHAT_REPO]
    assert row == entry
    assert (row.size_gb > 0, row.description, row.downloads) == (True, "", 0)
    assert row.gguf_filename == "aurora-8b-Q4_K_M.gguf"


def test_an_installed_row_is_supported_while_the_hub_is_down(hub_down, manager) -> None:
    result = get_catalog(hf_client=get_services().hf_client, model_manager=manager, installed=True)
    assert {m.hf_repo: m.compat for m in result.models} == {
        _CHAT_REPO: ModelCompat.SUPPORTED,
        _EMBED_REPO: ModelCompat.SUPPORTED,
    }


@pytest.mark.parametrize(
    ("arch", "compat"),
    [("llama", ModelCompat.SUPPORTED), ("no-such-arch", ModelCompat.UNSUPPORTED)],
)
def test_an_installed_row_carries_the_verdict_of_the_engines(
    monkeypatch, manager, arch, compat
) -> None:
    offers = [EngineOffer(LLAMA, EngineState.INSTALLED)]
    monkeypatch.setattr("lilbee.catalog.query.default_offers", lambda: offers)
    _serve(monkeypatch, _repo_payload(_CHAT_REPO) | {"gguf": {"total": 8, "architecture": arch}})
    result = get_catalog(
        hf_client=get_services().hf_client, model_manager=manager, task=ModelTask.CHAT, limit=100
    )
    rows = [m for m in result.models if m.hf_repo == _CHAT_REPO]
    assert [m.compat for m in rows] == [compat]
    assert _CHAT_REPO not in [h.hf_repo for h in result.hidden]


def test_a_pick_of_an_unlisted_architecture_stays_when_installed_in_another_letter_case(
    hub_down, manager, monkeypatch
) -> None:
    pick = SAMPLE_PICKS[0]
    install_fake_model(pick.hf_repo.lower(), "tiny-1b-Q4_K_M.gguf", pick.task)
    monkeypatch.setattr(
        "lilbee.catalog.runnable.judged",
        lambda model, *_args: replace(model, compat=ModelCompat.UNSUPPORTED),
    )
    result = get_catalog(
        hf_client=get_services().hf_client, model_manager=manager, task=pick.task, featured=True
    )
    assert [m.hf_repo for m in result.models] == [pick.hf_repo]


def test_a_repo_read_states_the_architecture_of_its_config(monkeypatch) -> None:
    config = {"model_type": "tidal", "architectures": ["TidalForCausalLM"]}
    _serve(monkeypatch, _repo_payload(_CHAT_REPO) | {"config": config})
    row = make_hf_client(cfg).fetch_model(_CHAT_REPO, ModelFormat.GGUF)
    assert row is not None
    assert (row.model_type, row.classes) == ("tidal", ("TidalForCausalLM",))


def test_a_repo_read_is_cached(hub_lists_the_installed_model) -> None:
    client = make_hf_client(cfg)
    first = client.fetch_model(_CHAT_REPO, ModelFormat.GGUF)
    assert first is not None
    assert client.fetch_model(_CHAT_REPO, ModelFormat.GGUF) == first
    assert hub_lists_the_installed_model == [_CHAT_REPO]


def test_an_installed_safetensors_model_keeps_its_parameter_count(monkeypatch, manager) -> None:
    repo = "acme/Tidal-7B"
    manifest = ModelManifest(
        hf_repo=repo,
        gguf_filename="model.safetensors",
        size_bytes=1,
        task=ModelTask.CHAT,
        downloaded_at="2026-05-15T00:00:00+00:00",
        blob="",
        format=ModelFormat.SAFETENSORS,
    )
    monkeypatch.setattr(ModelRegistry, "list_installed", lambda _self: [manifest])
    payload = {
        "id": repo,
        "pipeline_tag": "text-generation",
        "cardData": {"description": "A tide table model."},
        "safetensors": {"parameters": {"BF16": 7_000_000_000}, "total": 7_000_000_000},
        "siblings": [{"rfilename": "model.safetensors"}],
    }
    _serve(monkeypatch, payload)
    result = get_catalog(hf_client=get_services().hf_client, model_manager=manager, installed=True)
    (row,) = result.models
    assert (row.params, row.size_gb, row.description) == (7e9, 13.0, "A tide table model.")


def test_each_installed_repo_gets_its_own_hub_row(monkeypatch, manager) -> None:
    embed = _repo_payload(_EMBED_REPO) | {"downloads": 7}
    embed["siblings"] = [{"rfilename": "harbor-Q4_K_M.gguf"}]
    _serve(monkeypatch, _repo_payload(_CHAT_REPO), embed)
    rows = {r.hf_repo: r for r in asyncio.run(models_catalog(installed=True)).models}
    assert (rows[_CHAT_REPO].downloads, rows[_EMBED_REPO].downloads) == (4321, 7)


def test_an_installed_row_keeps_the_task_it_is_installed_for(monkeypatch, manager) -> None:
    _serve(monkeypatch, _repo_payload(_CHAT_REPO) | {"pipeline_tag": "feature-extraction"})
    rows = {r.hf_repo: r for r in asyncio.run(models_catalog(installed=True)).models}
    assert (rows[_CHAT_REPO].task, rows[_CHAT_REPO].downloads) == (ModelTask.CHAT, 4321)


def test_an_installed_row_lists_only_formats_this_host_runs(monkeypatch, manager) -> None:
    payload = _repo_payload(_CHAT_REPO) | {"tags": ["gguf", "mlx"]}
    _serve(monkeypatch, payload)
    monkeypatch.setattr(
        "lilbee.catalog.query.runnable_formats",
        lambda formats, *_args: frozenset(formats) - {ModelFormat.MLX},
    )
    result = get_catalog(hf_client=get_services().hf_client, model_manager=manager, installed=True)
    (row,) = [m for m in result.models if m.hf_repo == _CHAT_REPO]
    assert row.formats == frozenset({ModelFormat.GGUF})


@pytest.mark.parametrize("installed", [None, True])
def test_a_ref_in_another_letter_case_is_one_row_with_hub_data(
    monkeypatch, manager, installed
) -> None:
    typed = _OTHER_CHAT_REPO.lower()
    install_fake_model(typed, "quill-Q4_K_M.gguf", ModelTask.CHAT)
    _serve(monkeypatch, _repo_payload(_OTHER_CHAT_REPO))
    response = asyncio.run(models_catalog(installed=installed, limit=100))
    (row,) = [r for r in response.models if r.hf_repo.lower() == typed]
    assert (row.hf_repo, row.installed, row.downloads) == (_OTHER_CHAT_REPO, True, 4321)


def test_a_pick_installed_in_another_letter_case_is_listed_once(hub_down, manager) -> None:
    pick = SAMPLE_PICKS[0].hf_repo
    install_fake_model(pick.lower(), "tiny-1b-Q4_K_M.gguf", ModelTask.CHAT)
    response = asyncio.run(models_catalog(installed=True))
    (row,) = [r for r in response.models if r.hf_repo.lower() == pick.lower()]
    assert (row.hf_repo, row.installed) == (pick, True)


def test_a_local_row_keeps_the_format_of_its_manifest(monkeypatch, manager) -> None:
    manifest = ModelManifest(
        hf_repo=_OTHER_CHAT_REPO,
        gguf_filename="model.safetensors",
        size_bytes=1,
        task=ModelTask.CHAT,
        downloaded_at="2026-05-15T00:00:00+00:00",
        blob="",
        format=ModelFormat.SAFETENSORS,
    )
    monkeypatch.setattr(ModelRegistry, "list_installed", lambda _self: [manifest])
    (row,) = manager.installed_entries()
    assert (row.format, row.formats) == (
        ModelFormat.SAFETENSORS,
        frozenset({ModelFormat.SAFETENSORS}),
    )


@pytest.mark.parametrize(
    ("name", "count"),
    [
        ("SmolLM2 135M", 135_000_000),
        ("Aurora 8B", 8_000_000_000),
        ("Harbor 0.6b", 600_000_000),
        ("Lantern Q4_K_M", 0),
    ],
)
def test_the_parameter_count_of_a_name(name: str, count: int) -> None:
    assert parse_param_count(name) == count


def test_an_installed_model_named_in_millions_passes_the_small_size_filter(
    hub_down, manager
) -> None:
    install_fake_model("lantern/Pebble-135M-GGUF", "pebble-Q4_K_M.gguf", ModelTask.CHAT)
    assert "lantern/Pebble-135M-GGUF" in _listed(manager, installed=True, size=CatalogSize.SMALL)


def test_an_installed_pick_the_host_refuses_is_not_also_listed_as_hidden(
    hub_down, manager, monkeypatch
) -> None:
    pick = SAMPLE_PICKS[0]
    install_fake_model(pick.hf_repo, "tiny-1b-Q4_K_M.gguf", pick.task)
    refusal = Hidden(HiddenReason.NO_ENGINE, "no engine")
    monkeypatch.setattr("lilbee.catalog.query.explain", lambda *_args: refusal)
    result = get_catalog(
        hf_client=get_services().hf_client, model_manager=manager, task=pick.task, limit=100
    )
    hidden = [h.hf_repo for h in result.hidden]
    assert hidden, "the other picks of the task stay hidden"
    assert pick.hf_repo not in hidden
    assert pick.hf_repo in [m.hf_repo for m in result.models]


def test_an_engine_listed_row_stands_for_its_installed_model(
    hub_down, manager, monkeypatch
) -> None:
    listed = replace(_hub_row(), compat=ModelCompat.UNKNOWN)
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


async def test_the_tabs_carry_what_the_hub_says_about_an_installed_model(
    hub_lists_the_installed_model, manager
) -> None:
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        assert await wait_until(
            pilot,
            lambda: (
                [
                    r.safety_stripped
                    for g in screen._grid_for_tab(TAB_CHAT).query(ModelGrid)
                    for r in g.rows
                    if r.ref == _CHAT_REPO
                ]
                == [True]
            ),
        )


async def test_a_later_hub_page_does_not_repeat_an_installed_model(hub_down, manager) -> None:
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        await pilot.press("v")
        assert await wait_until(pilot, lambda: _CHAT_REPO in _list_refs(screen, TAB_CHAT))
        screen._append_more_hf_to_list(
            [_hub_row(), make_test_catalog_model(name="Other", hf_repo="lantern/Other-GGUF")]
        )
        refs = _list_refs(screen, TAB_CHAT)
        assert "lantern/Other-GGUF" in refs
        assert refs.count(_CHAT_REPO) == 1


async def test_the_for_you_rail_offers_an_installed_model(hub_down, manager, monkeypatch) -> None:
    monkeypatch.setattr("lilbee.catalog.picks._resolve_picks", lambda **_: ())
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        await pilot.press("1")
        rails = screen.query_one(DiscoverRails)
        assert await wait_until(
            pilot,
            lambda: (
                _CHAT_REPO
                in [r.ref for r in rails.query_one("#discover-grid-for-you", ModelGrid).rows]
            ),
        )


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


async def test_the_tabs_delete_a_pick_installed_in_another_letter_case(hub_down, manager) -> None:
    pick = SAMPLE_PICKS[0].hf_repo
    install_fake_model(pick.lower(), "tiny-1b-Q4_K_M.gguf", ModelTask.CHAT)
    assert manager.remove(f"{_CHAT_REPO}/aurora-8b-Q4_K_M.gguf")
    assert manager.remove(f"{_CHAT_REPO}/aurora-8b-Q8_0.gguf")
    assert manager.remove(f"{_EMBED_REPO}/harbor-Q4_K_M.gguf")
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        await pilot.press("6")
        assert await wait_until(pilot, lambda: _grid_refs(screen, TAB_LIBRARY) == [pick])
        await pilot.press("j", "g", "d", "d")
        assert await wait_until(pilot, lambda: not manager.installed_entries())


async def test_search_and_discover_show_installed_models(hub_down, manager) -> None:
    install_fake_model(_OTHER_CHAT_REPO, "quill-Q4_K_M.gguf", ModelTask.CHAT)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _open_chat(pilot)
        assert _OTHER_CHAT_REPO in _grid_refs(screen, TAB_CHAT)
        await pilot.press("slash")
        assert await wait_until(pilot, lambda: screen._search_focused, timeout=10.0)
        await pilot.press(*"aurora")
        assert await wait_until(pilot, lambda: _grid_refs(screen, TAB_CHAT) == [_CHAT_REPO])
        await pilot.press("escape")
        assert await wait_until(pilot, lambda: not screen._search_focused, timeout=10.0)
        await pilot.press("1")
        rails = screen.query_one(DiscoverRails)
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        assert await wait_until(pilot, lambda: tabs.active == TAB_DISCOVER)
        assert await wait_until(
            pilot,
            lambda: _CHAT_REPO in [r.ref for g in rails.query(ModelGrid) for r in g.rows],
        )


def _row_of_a_silent_hub(hub: CatalogModel, local: CatalogModel) -> CatalogModel:
    """The catalog row of an installed model that the Hub describes as *hub*."""
    manager = mock.Mock()
    manager.installed_entries.return_value = [local]
    manager.list_installed.return_value = [local.pull_ref]
    hf_client = make_hf_client(cfg)
    with mock.patch.object(type(hf_client), "fetch_model", return_value=hub):
        rows = get_catalog(hf_client=hf_client, model_manager=manager, installed=True).models
    (row,) = [m for m in rows if m.hf_repo.lower() == local.hf_repo.lower()]
    return row


@pytest.mark.parametrize("repo", [_CHAT_REPO, SAMPLE_PICKS[0].hf_repo], ids=["listed", "pick"])
def test_a_row_takes_each_figure_the_hub_does_not_state_from_the_install(
    hub_down, repo: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = replace(
        make_test_catalog_model(hf_repo=repo.lower(), size_gb=3.5, min_ram_gb=5.0), params=8 * 10**9
    )
    silent = replace(
        make_test_catalog_model(hf_repo=repo, size_gb=0.0, min_ram_gb=2.0), params=0, downloads=77
    )
    if repo != _CHAT_REPO:
        pick = replace(silent, featured=True, formats=frozenset({ModelFormat.GGUF}))
        monkeypatch.setattr("lilbee.catalog.query.get_picks", lambda **_kw: (pick,))
    row = _row_of_a_silent_hub(silent, local)
    assert (row.hf_repo, row.downloads) == (repo, 77)
    assert (row.params, row.size_gb, row.min_ram_gb) == (8 * 10**9, 3.5, 5.0)


def test_an_installed_row_of_a_renamed_repo_keeps_its_local_id(hub_down) -> None:
    local = make_test_catalog_model(hf_repo=_CHAT_REPO)
    renamed = replace(make_test_catalog_model(hf_repo="acme/Borealis-8B-GGUF"), downloads=77)
    row = _row_of_a_silent_hub(renamed, local)
    assert (row.hf_repo, row.downloads) == (_CHAT_REPO, 77)


def test_an_installed_row_names_its_format_on_a_host_that_does_not_run_it(
    hub_down, monkeypatch
) -> None:
    both = frozenset({ModelFormat.GGUF, ModelFormat.MLX})
    monkeypatch.setattr(
        "lilbee.catalog.query.runnable_formats",
        lambda formats, *_args: frozenset(formats) - {ModelFormat.MLX},
    )
    hub = replace(make_test_catalog_model(hf_repo=_CHAT_REPO), format=ModelFormat.MLX, formats=both)
    local = replace(hub, formats=frozenset({ModelFormat.MLX}))
    assert _row_of_a_silent_hub(hub, local).formats == both


def test_both_sizes_come_from_the_hub_when_it_states_one(hub_down) -> None:
    local = make_test_catalog_model(hf_repo=_CHAT_REPO, size_gb=3.5, min_ram_gb=5.0)
    hub = make_test_catalog_model(hf_repo=_CHAT_REPO, size_gb=4.0, min_ram_gb=0.0)
    row = _row_of_a_silent_hub(hub, local)
    assert (row.size_gb, row.min_ram_gb) == (4.0, 0.0)
