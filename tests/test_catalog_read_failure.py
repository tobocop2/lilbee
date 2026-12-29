"""A failed HuggingFace read is an error with a retry key, not a search with no match."""

from __future__ import annotations

from unittest import mock

import httpx
import pytest
from litestar.testing import create_test_client
from textual.app import ComposeResult
from textual.widgets import Footer

from lilbee._hub_load import hub_load
from lilbee.catalog import query as _query
from lilbee.catalog.query import get_catalog
from lilbee.catalog.runnable import EngineOffer, EngineState
from lilbee.catalog.types import READ_FAILURE_TEXT, HubReadError, ModelTask, ReadFailure
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.mcp_server import catalog_browse
from lilbee.providers.fleet.engines import LLAMA
from lilbee.server.handlers.models import models_catalog
from lilbee.server.routes.models import models_catalog_route as route
from tests._async_wait import open_filter, wait_until
from tests._lilbee_app_test_host import LilbeeAppHost, settle_workers
from tests.conftest import make_hf_client


class _App(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield Footer()


pytestmark = pytest.mark.real_hf_client

_HTTP_GET = "lilbee.catalog.hf_client.httpx.get"


def _offline(*_args: object, **_kwargs: object) -> httpx.Response:
    raise httpx.ConnectError("no route")


def _status(code: int):
    def get(url: str, **_kwargs: object) -> httpx.Response:
        return httpx.Response(code, json=[], request=httpx.Request("GET", url))

    return get


@pytest.fixture(autouse=True)
def engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _query, "default_offers", lambda: [EngineOffer(LLAMA, EngineState.INSTALLED)]
    )
    monkeypatch.setattr(_query, "get_picks", lambda **_: [])


@pytest.mark.parametrize(
    ("get", "failure"),
    [
        (_offline, ReadFailure.UNREACHABLE),
        (_status(429), ReadFailure.REFUSED),
        (_status(503), ReadFailure.UNREACHABLE),
        (_status(200), None),
    ],
)
def test_a_listing_says_whether_the_read_failed(get, failure) -> None:
    with mock.patch(_HTTP_GET, side_effect=get):
        result = get_catalog(task=ModelTask.CHAT, search="x", hf_client=make_hf_client())

    assert result.read_failure == failure


async def test_the_rest_catalog_answers_a_dead_hub_with_an_error() -> None:
    with mock.patch(_HTTP_GET, side_effect=_offline), pytest.raises(HubReadError) as raised:
        await models_catalog(search="zebra", source="native")

    assert str(raised.value) == READ_FAILURE_TEXT[ReadFailure.UNREACHABLE]


def test_the_rest_route_turns_the_error_into_a_502() -> None:
    with mock.patch(_HTTP_GET, side_effect=_status(429)), create_test_client([route]) as client:
        response = client.get("/api/models/catalog?search=zebra&source=native")

    assert response.status_code == 502
    assert response.json()["detail"] == READ_FAILURE_TEXT[ReadFailure.REFUSED]


def test_the_mcp_catalog_answers_a_dead_hub_with_an_error() -> None:
    with mock.patch(_HTTP_GET, side_effect=_offline):
        answer = catalog_browse(search="zebra")

    assert answer == {"error": READ_FAILURE_TEXT[ReadFailure.UNREACHABLE]}


_REFUSAL = "HF_ENDPOINT is set to 'http://[::1'. Set it to a web address, or unset it."


@pytest.fixture
def refused_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """The process state after a load that refused a setting."""
    monkeypatch.setattr(hub_load, "refusal", _REFUSAL)
    monkeypatch.setattr("huggingface_hub.constants.ENDPOINT", "refused-hub://hub")


@pytest.mark.usefixtures("refused_setting")
async def test_the_rest_catalog_names_the_refused_setting() -> None:
    with pytest.raises(HubReadError) as raised:
        await models_catalog(search="zebra", source="native")

    assert str(raised.value) == _REFUSAL


@pytest.mark.usefixtures("refused_setting")
def test_the_mcp_catalog_names_the_refused_setting() -> None:
    assert catalog_browse(search="zebra") == {"error": _REFUSAL}


def test_a_retry_reads_again_after_a_failed_read() -> None:
    client = make_hf_client()
    with mock.patch(_HTTP_GET, side_effect=_offline):
        client.fetch_models(search="x")
    with mock.patch(_HTTP_GET, side_effect=_status(200)) as get:
        page = client.fetch_models(search="x")

    assert get.called
    assert page.failure is None


@pytest.mark.parametrize(
    ("get", "text"),
    [(_offline, msg.CATALOG_HUB_UNREACHABLE), (_status(429), msg.CATALOG_HUB_REFUSED)],
)
async def test_the_screen_says_so_and_the_key_retries(get, text) -> None:
    async with _App().run_test(size=(200, 45)) as pilot:
        screen = CatalogScreen()
        with mock.patch(_HTTP_GET, side_effect=get):
            await pilot.app.push_screen(screen)
            await pilot.press("2")
            await open_filter(pilot)
            await pilot.press(*"zebra")

            def shown() -> str:
                return "\n".join(
                    "".join(s.text for s in strip)
                    for strip in pilot.app.screen._compositor.render_strips()
                )

            assert await wait_until(pilot, lambda: text in shown(), timeout=30.0), shown()
            assert msg.CATALOG_NO_MATCH.format(query="zebra") not in shown()
            # A search for the first letters can fail first; the whole word follows it.
            assert await wait_until(
                pilot,
                lambda: screen._searched_query == "zebra" and not screen._search_in_flight,
                timeout=30.0,
            )

        with mock.patch(_HTTP_GET, side_effect=_status(200)) as get:
            await pilot.press("ctrl+y")

            assert await wait_until(pilot, lambda: get.called, timeout=30.0)
            # The old note leaves before the new one is on the screen.
            no_match = msg.CATALOG_NO_MATCH.format(query="zebra")
            assert await wait_until(pilot, lambda: no_match in shown(), timeout=30.0), shown()
            assert text not in shown()


@pytest.mark.parametrize("tab", ["1", "2"])
async def test_the_retry_key_without_a_search_reads_the_tab_again(tab) -> None:
    async with _App().run_test(size=(200, 45)) as pilot:
        screen = CatalogScreen()
        with mock.patch(_HTTP_GET, side_effect=_offline):
            await pilot.app.push_screen(screen)
            await pilot.press(tab)
            await settle_workers(pilot)
        with mock.patch(_HTTP_GET, side_effect=_status(200)) as get:
            await pilot.press("ctrl+y")
            await settle_workers(pilot)

        assert get.called == (tab == "2")


async def test_the_retry_key_does_nothing_after_a_read_that_worked() -> None:
    async with _App().run_test(size=(200, 45)) as pilot:
        with mock.patch(_HTTP_GET, side_effect=_status(200)) as get:
            await pilot.app.push_screen(CatalogScreen())
            await pilot.press("2")
            await settle_workers(pilot)
            reads = get.call_count
            await pilot.press("ctrl+y")
            await settle_workers(pilot)

        assert get.call_count == reads


async def test_a_search_with_no_match_says_so_on_the_library_tab() -> None:
    async with _App().run_test(size=(200, 45)) as pilot:
        screen = CatalogScreen()
        with mock.patch(_HTTP_GET, side_effect=_status(200)):
            await pilot.app.push_screen(screen)
            await pilot.press("6")
            await open_filter(pilot)
            await pilot.press(*"zebra")
            text = msg.CATALOG_NO_MATCH.format(query="zebra")

            assert await wait_until(pilot, lambda: screen._no_match_note() == text, timeout=30.0)


@pytest.mark.usefixtures("refused_setting")
async def test_the_screen_shows_the_refused_setting() -> None:
    async with _App().run_test(size=(200, 45)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await pilot.press("2")

        assert await wait_until(pilot, lambda: screen._no_match_note() == _REFUSAL, timeout=30.0)
