"""First download of a role becomes the active model; the welcome banner points there."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from textual.app import ComposeResult
from textual.widgets import Static

from lilbee.app import engine_service
from lilbee.app.settings import SettingsUpdateResult
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.types import ModelCompat, ModelFormat, ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp
from lilbee.core.config import cfg
from tests._lilbee_app_test_host import LilbeeAppHost


class _App(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield Static("host")


_CONTROLLER = "lilbee.cli.tui.widgets.task_bar_controller"


@pytest.fixture(autouse=True)
def engine():
    """A chat model start that succeeds; tests set the return values they need."""
    with (
        patch(f"{_CONTROLLER}.get_services") as services,
        patch(f"{_CONTROLLER}.request_engine_warm") as warm,
        patch(f"{_CONTROLLER}.wait_chat_ready", return_value=True) as ready,
        patch(f"{_CONTROLLER}.chat_warm_error", return_value=None) as error,
    ):
        yield SimpleNamespace(services=services, warm=warm, ready=ready, error=error)


def _chat_model(repo: str = "acme/llama-GGUF") -> CatalogModel:
    return CatalogModel(
        hf_repo=repo,
        gguf_filename="*.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=0,
        task=ModelTask.CHAT,
        architecture="llama",
        compat=ModelCompat.SUPPORTED,
    )


async def test_first_chat_download_becomes_active_and_toasts() -> None:
    original = cfg.chat_model
    cfg.chat_model = ""
    try:
        async with _App().run_test(size=(120, 40)) as pilot:
            model = _chat_model()

            with (
                patch.object(
                    LilbeeApp,
                    "set_active_model",
                    return_value=SettingsUpdateResult(updated=[], reindex_required=False),
                ) as set_active,
                patch.object(pilot.app, "notify") as notify,
            ):
                pilot.app.task_bar._adopt_download(model)
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()
            set_active.assert_called_once_with("chat_model", model.ref)
            texts = [str(c.args[0]) for c in notify.call_args_list if c.args]
            assert "Llama is ready to chat. Press c." in texts
    finally:
        cfg.chat_model = original or ""


@pytest.mark.parametrize(
    ("warm_error", "raised", "reason"),
    [
        ("dflash requires ctx_other", None, "dflash requires ctx_other"),
        (None, RuntimeError("the engine stopped"), "the engine stopped"),
    ],
)
async def test_a_first_model_that_does_not_start_is_named(
    engine, warm_error, raised, reason
) -> None:
    original = cfg.chat_model
    cfg.chat_model = ""
    engine.ready.return_value = False
    engine.error.return_value = warm_error
    engine.ready.side_effect = raised
    try:
        async with _App().run_test(size=(120, 40)) as pilot:
            with (
                patch.object(LilbeeApp, "set_active_model"),
                patch.object(pilot.app, "notify") as notify,
            ):
                pilot.app.task_bar._adopt_download(_chat_model())
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()
            texts = [str(c.args[0]) for c in notify.call_args_list if c.args]
            assert msg.CHAT_READY_TOAST.format(name="Llama") not in texts
            assert msg.CHAT_START_FAILED.format(name="Llama", error=reason) in texts
    finally:
        cfg.chat_model = original or ""


async def test_a_second_pick_during_the_first_start_is_not_reported_for_it(engine) -> None:
    original = cfg.chat_model
    cfg.chat_model = ""
    engine.ready.return_value = False
    engine.error.return_value = "boom"

    def picked_another() -> bool:
        cfg.chat_model = "owner/second-GGUF/second.gguf"
        return False

    engine.ready.side_effect = picked_another

    def write(_field: str, ref: str) -> SettingsUpdateResult:
        cfg.chat_model = ref
        return SettingsUpdateResult(updated=[], reindex_required=False)

    try:
        async with _App().run_test(size=(120, 40)) as pilot:
            with (
                patch.object(LilbeeApp, "set_active_model", side_effect=write),
                patch.object(pilot.app, "notify") as notify,
            ):
                pilot.app.task_bar._adopt_download(_chat_model())
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()
            texts = [str(c.args[0]) for c in notify.call_args_list if c.args]
            assert not [t for t in texts if "Llama" in t]
    finally:
        cfg.chat_model = original or ""


async def test_a_start_with_neither_ready_nor_an_error_says_so(engine) -> None:
    original = cfg.chat_model
    cfg.chat_model = ""
    engine.ready.return_value = False
    try:
        async with _App().run_test(size=(120, 40)) as pilot:
            with (
                patch.object(LilbeeApp, "set_active_model"),
                patch.object(pilot.app, "notify") as notify,
            ):
                pilot.app.task_bar._adopt_download(_chat_model())
                await pilot.app.workers.wait_for_complete()
                await pilot.pause()
            texts = [str(c.args[0]) for c in notify.call_args_list if c.args]
            assert msg.CHAT_START_UNKNOWN.format(name="Llama") in texts
            assert msg.CHAT_READY_TOAST.format(name="Llama") not in texts
            assert not [t for t in texts if "did not start" in t]
    finally:
        cfg.chat_model = original or ""


async def test_first_download_of_another_format_adopts_the_pull_reference() -> None:
    original = cfg.chat_model
    cfg.chat_model = ""
    try:
        async with _App().run_test(size=(120, 40)) as pilot:
            model = replace(_chat_model(), format=ModelFormat.SAFETENSORS)

            with (
                patch.object(LilbeeApp, "set_active_model") as set_active,
                patch.object(engine_service, "engine_to_install", return_value=None),
            ):
                pilot.app.task_bar._adopt_download(model)
                await pilot.pause()
            # The bare repo would resolve to the GGUF file the user did not download.
            assert model.ref == "acme/llama-GGUF"
            set_active.assert_called_once_with("chat_model", "acme/llama-GGUF#safetensors")
    finally:
        cfg.chat_model = original or ""


async def test_a_later_download_does_not_steal_the_role() -> None:
    original = cfg.chat_model
    cfg.chat_model = "owner/existing-GGUF/existing.Q4_K_M.gguf"
    try:
        async with _App().run_test(size=(120, 40)) as pilot:
            model = _chat_model()

            with patch.object(LilbeeApp, "set_active_model") as set_active:
                pilot.app.task_bar._adopt_download(model)
                await pilot.pause()
            set_active.assert_not_called()
    finally:
        cfg.chat_model = original or ""


async def test_welcome_banner_follows_chat_readiness() -> None:
    from lilbee.cli.tui.screens.catalog import CatalogScreen

    async with _App().run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await pilot.pause()
        banner = screen.query_one("#catalog-welcome", Static)

        pilot.app.chat_is_ready = False
        await pilot.pause()
        assert banner.display

        pilot.app.chat_is_ready = True
        await pilot.pause()
        assert not banner.display
