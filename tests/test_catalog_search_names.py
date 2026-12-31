"""Every name of a model finds it, and an empty search says why and what to do."""

from __future__ import annotations

from dataclasses import replace

import pytest
from textual.app import ComposeResult
from textual.widgets import Footer

from lilbee.app.services import get_services
from lilbee.catalog import query as _query
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.query import get_catalog
from lilbee.catalog.runnable import EngineOffer, EngineState
from lilbee.catalog.types import KeyStatus, ModelCompat, ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_utils import (
    TAB_CHAT,
    FrontierCatalogRow,
    SourceMode,
    catalog_to_row,
    matches_search,
)
from lilbee.providers.fleet.engines import LLAMA
from tests._async_wait import open_filter, wait_until
from tests._lilbee_app_test_host import LilbeeAppHost, settle_workers
from tests.conftest import stub_hf_listing

# Repo, the name on Hugging Face, and the name on the card.
_MODELS = [
    ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "Qwen2.5-0.5B-Instruct", "Qwen2.5 0.5B"),
    ("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it", "Gemma 4 E4B"),
    ("sentence-transformers/all-MiniLM-L6-v2", "all-MiniLM-L6-v2", "All MiniLM L6 v2"),
    ("meta-llama/Meta-Llama-3-8B-Instruct", "Meta-Llama-3-8B-Instruct", "Llama 3 8B"),
    ("unsloth/embeddinggemma-300m-qat-GGUF", "embeddinggemma-300m-qat", "Embeddinggemma 300M"),
    ("nomic-ai/nomic-embed-text-v1.5-GGUF", "nomic-embed-text-v1.5", "Nomic Text v1.5"),
    ("Qwen/Qwen3-Embedding-0.6B-GGUF", "Qwen3-Embedding-0.6B", "Qwen3 0.6B"),
    ("mistralai/Mistral-7B-Instruct-v0.3", "Mistral-7B-Instruct-v0.3", "Mistral 7B v0.3"),
    ("BAAI/bge-reranker-v2-m3", "bge-reranker-v2-m3", "Bge Reranker v2 m3"),
    ("ggml-org/SmolVLM-500M-Instruct-GGUF", "SmolVLM-500M-Instruct", "SmolVLM 500M"),
]

# Ends a wait for a screen that never shows its text; a search can take seconds.
_SCREEN_TIMEOUT = 30.0


def _row(repo: str) -> CatalogModel:
    return CatalogModel(
        hf_repo=repo,
        gguf_filename="*.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=10,
        task=ModelTask.CHAT,
        architecture="llama",
        compat=ModelCompat.SUPPORTED,
    )


def _names() -> list[tuple[str, str]]:
    return [
        (repo, name)
        for repo, hub_name, card in _MODELS
        for name in (hub_name, repo, card, _row(repo).display_name)
    ]


@pytest.mark.parametrize(("repo", "name"), _names())
def test_the_terminal_filter_finds_a_model_by_every_name(repo: str, name: str) -> None:
    assert matches_search(catalog_to_row(_row(repo), installed=False), name)


@pytest.mark.parametrize(("repo", "name"), _names())
def test_the_catalog_search_finds_a_model_by_every_name(monkeypatch, repo, name) -> None:
    monkeypatch.setattr(
        _query, "default_offers", lambda: [EngineOffer(LLAMA, EngineState.INSTALLED)]
    )
    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    stub_hf_listing(monkeypatch, {"text-generation": [_row(repo)]})

    result = get_catalog(task=ModelTask.CHAT, search=name, hf_client=get_services().hf_client)

    assert [m.hf_repo for m in result.models] == [repo]


@pytest.mark.parametrize("name", ["qwen2.5 0.5b instruct", "Qwen2.5_0.5B_Instruct"])
def test_the_catalog_search_reads_spaces_and_underscores_as_hyphens(monkeypatch, name) -> None:
    repo = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
    monkeypatch.setattr(
        _query, "default_offers", lambda: [EngineOffer(LLAMA, EngineState.INSTALLED)]
    )
    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    stub_hf_listing(monkeypatch, {"text-generation": [_row(repo)]})

    result = get_catalog(task=ModelTask.CHAT, search=name, hf_client=get_services().hf_client)

    assert [m.hf_repo for m in result.models] == [repo]


class _App(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield Footer()


def _screen_text(screen: CatalogScreen) -> str:
    return "\n".join(
        "".join(segment.text for segment in screen.app.screen._compositor.render_strips()[y])
        for y in range(screen.app.size.height)
    )


def _listing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _query, "default_offers", lambda: [EngineOffer(LLAMA, EngineState.INSTALLED)]
    )
    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    stub_hf_listing(
        monkeypatch,
        {
            "text-generation": [
                replace(_row("a/zebra-helper-GGUF"), helper=True),
                replace(_row("a/other-helper-GGUF"), helper=True),
            ]
        },
    )


@pytest.mark.parametrize("view_key", [None, "v"])
async def test_a_search_with_no_rows_says_so_and_the_key_lists_the_hidden(
    monkeypatch, view_key
) -> None:
    _listing(monkeypatch)
    async with _App().run_test(size=(200, 45)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await pilot.press("2")
        if view_key:
            await pilot.press(view_key)
        await open_filter(pilot)
        await pilot.press(*"zebra")
        note = msg.CATALOG_NO_MATCH.format(query="zebra")
        shown = await wait_until(
            pilot,
            lambda: note in _screen_text(screen) and bool(screen._hidden_matches()),
            timeout=_SCREEN_TIMEOUT,
        )
        assert shown, _screen_text(screen)
        assert "hidden" not in _screen_text(screen)

        await pilot.press("ctrl+r")
        await pilot.pause()

        (toast,) = [n for n in pilot.app._notifications if n.title == msg.CATALOG_HIDDEN_TITLE]
        assert toast.message.startswith("a/zebra-helper-GGUF: ")
        assert "other-helper" not in toast.message


def test_a_repo_that_an_exact_name_search_offered_is_not_counted_as_hidden() -> None:
    screen = CatalogScreen()
    screen._get_search_text = lambda: ""  # type: ignore[method-assign]
    screen._hidden_texts = {"a/checked-GGUF": "why", "a/other-GGUF": "why"}
    screen._hf_models = [_row("a/checked-GGUF")]

    assert screen._hidden_matches() == {"a/other-GGUF": "why"}


async def test_the_hidden_list_is_cut_and_says_how_many_are_left(monkeypatch) -> None:
    _listing(monkeypatch)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await settle_workers(pilot)
        screen._hidden_texts = {f"a/m{i:02}": "why" for i in range(12)}

        await pilot.press("ctrl+r")
        await pilot.pause()

        (toast,) = [n for n in pilot.app._notifications if n.title == msg.CATALOG_HIDDEN_TITLE]
        assert toast.message.splitlines()[-1] == msg.CATALOG_HIDDEN_MORE.format(count=2)


@pytest.mark.parametrize("view_key", [None, "v"])
@pytest.mark.parametrize("typed", ["[/zz]", "[/zz", "[bold", "zz\\[x"])
async def test_a_search_with_brackets_is_shown_as_typed(monkeypatch, view_key, typed) -> None:
    _listing(monkeypatch)
    async with _App().run_test(size=(200, 45)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await pilot.press("2")
        if view_key:
            await pilot.press(view_key)
        await open_filter(pilot)
        await pilot.press(*typed)
        note = msg.CATALOG_NO_MATCH.format(query=typed)

        shown = await wait_until(
            pilot, lambda: note in _screen_text(screen), timeout=_SCREEN_TIMEOUT
        )

        assert shown, _screen_text(screen)


async def test_the_hidden_list_shows_brackets_as_text(monkeypatch) -> None:
    _listing(monkeypatch)
    async with _App().run_test(size=(120, 40), notifications=True) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await settle_workers(pilot)
        screen._hidden_texts = {"a/m": "needs [bold]npu"}

        await pilot.press("ctrl+r")

        shown = await wait_until(
            pilot,
            lambda: "a/m: needs [bold]npu" in _screen_text(screen),
            timeout=_SCREEN_TIMEOUT,
        )
        assert shown, _screen_text(screen)


async def test_the_key_says_so_when_nothing_is_hidden(monkeypatch) -> None:
    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    stub_hf_listing(monkeypatch, {})
    async with _App().run_test(size=(120, 40)) as pilot:
        await pilot.app.push_screen(CatalogScreen())

        await pilot.press("ctrl+r")
        await pilot.pause()

        assert msg.CATALOG_NOTHING_HIDDEN in [n.message for n in pilot.app._notifications]


@pytest.mark.parametrize(("search", "says_none"), [("gemini", False), ("zzz", True)])
def test_a_cloud_row_counts_as_a_match(search: str, says_none: bool) -> None:
    screen = CatalogScreen()
    screen._active_tab_id_cache = TAB_CHAT
    screen._source_modes[TAB_CHAT] = SourceMode.CLOUD
    screen._frontier_rows = [
        FrontierCatalogRow(
            name="Gemini 3 Flash",
            ref="gemini/gemini-3-flash",
            task=ModelTask.CHAT,
            provider="Gemini",
            provider_id="gemini",
            key_status=KeyStatus.READY,
        )
    ]
    screen._get_search_text = lambda: search  # type: ignore[method-assign]

    expected = msg.CATALOG_NO_MATCH.format(query=search) if says_none else ""
    assert screen._no_match_note() == expected


async def test_a_search_whose_only_match_is_installed_claims_no_loaded_count(monkeypatch) -> None:
    _listing(monkeypatch)
    repo = "a/zebra-GGUF"
    # Installed, and in no HuggingFace answer, so the only match is the installed row.
    stub_hf_listing(monkeypatch, {})
    manager = get_services().model_manager
    monkeypatch.setattr(manager, "list_native_identities", lambda: frozenset({repo}))
    monkeypatch.setattr(manager, "installed_entries", lambda: [_row(repo)])
    # Tall enough that a banner above the grid does not push the search prompt out of view.
    async with _App().run_test(size=(80, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await pilot.press("2")
        await open_filter(pilot)
        await pilot.press(*"zebra")
        cta = msg.CATALOG_SEARCH_HF_CTA.format(query="zebra")
        shown = await wait_until(
            pilot,
            lambda: cta in _screen_text(screen) and "installed" in _screen_text(screen),
            timeout=_SCREEN_TIMEOUT,
        )
        assert shown, _screen_text(screen)
        await settle_workers(pilot)
        assert "models loaded" not in _screen_text(screen)
        # No empty box stands where the count line would be.
        assert not screen._grid_container.query(".scroll-hint")
