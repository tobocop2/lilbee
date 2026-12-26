"""First download of a role becomes the active model; the welcome banner points there."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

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
                await pilot.pause()
            set_active.assert_called_once_with("chat_model", model.ref)
            assert any(
                msg.CHAT_READY_TOAST in str(c.args[0]) for c in notify.call_args_list if c.args
            )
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
