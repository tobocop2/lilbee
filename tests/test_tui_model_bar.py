"""Tests for the model bar and the shared apply_model_pick helper."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from lilbee.cli.tui.widgets.model_pick import (
    apply_model_pick,
    config_key_for_scope,
)
from lilbee.providers.roles import MODEL_FIELD_TO_ROLE, WorkerRole
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost, patch_model_write


def test_config_key_for_scope_round_trips_and_rejects_unknown() -> None:
    assert config_key_for_scope("chat") == "chat_model"
    assert config_key_for_scope("rerank") == "reranker_model"
    with pytest.raises(KeyError):
        config_key_for_scope("bogus")  # type: ignore[arg-type]


async def test_apply_model_pick_browse_unknown_key_is_noop() -> None:
    """An unknown key on the browse path logs and returns without navigating."""
    from lilbee.cli.tui.screens.model_picker import BROWSE_CATALOG_REF

    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as pilot:
        before = app.screen
        apply_model_pick(
            app.screen, key="not_a_model_key", ref=BROWSE_CATALOG_REF, on_done=lambda: None
        )
        await pilot.pause()
        assert app.screen is before  # no CatalogScreen pushed


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("chat_model", WorkerRole.CHAT),
        ("embedding_model", WorkerRole.EMBED),
        ("vision_model", WorkerRole.VISION),
        ("reranker_model", WorkerRole.RERANK),
    ],
)
def test_model_key_to_worker_role_covers_all_four(key: str, expected: WorkerRole) -> None:
    # model_pick reuses the canonical roles map rather than a private copy.
    assert MODEL_FIELD_TO_ROLE[key] is expected


async def test_apply_model_pick_persists_and_reloads_vision() -> None:
    """A vision pick writes the new ref and respawns the vision worker off-thread."""
    services_mock = MagicMock()
    services_mock.store.has_chunks.return_value = False
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as pilot:
        with (
            patch_model_write() as mock_apply,
            patch(
                "lilbee.cli.tui.widgets.model_pick.get_services",
                return_value=services_mock,
            ),
        ):
            apply_model_pick(
                app.screen, key="vision_model", ref="hf:org/vlm-q4", on_done=lambda: None
            )
            # The reload runs in a thread worker so the UI never freezes; await it.
            await app.workers.wait_for_complete()
            await pilot.pause()
            mock_apply.assert_called_once()
            assert mock_apply.call_args.args[1:] == ("vision_model", "hf:org/vlm-q4")
            services_mock.reload_role.assert_called_once_with(WorkerRole.VISION, wait=True)


async def test_apply_model_pick_reload_failure_shows_error_toast() -> None:
    """A reload failure in the worker surfaces an error toast, never crashes."""
    services_mock = MagicMock()
    services_mock.store.has_chunks.return_value = False
    services_mock.reload_role.side_effect = RuntimeError("boom")
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as pilot:
        with (
            patch_model_write(),
            patch(
                "lilbee.cli.tui.widgets.model_pick.get_services",
                return_value=services_mock,
            ),
            patch.object(app, "notify") as mock_notify,
        ):
            apply_model_pick(
                app.screen, key="vision_model", ref="hf:org/vlm-q4", on_done=lambda: None
            )
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert any(
                "Could not switch model" in str(call.args[0]) for call in mock_notify.call_args_list
            ), mock_notify.call_args_list


async def test_apply_model_pick_none_is_cancel() -> None:
    """``ref is None`` is the Esc/cancel path: nothing persists, on_done never runs."""
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as _pilot:
        done = MagicMock()
        with patch_model_write() as mock_apply:
            apply_model_pick(app.screen, key="vision_model", ref=None, on_done=done)
        mock_apply.assert_not_called()
        done.assert_not_called()


async def test_apply_model_pick_empty_clears_nullable_field() -> None:
    """``ref=""`` for a nullable field (vision/rerank) writes the empty string."""
    services_mock = MagicMock()
    services_mock.store.has_chunks.return_value = False
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as pilot:
        with (
            patch_model_write() as mock_apply,
            patch(
                "lilbee.cli.tui.widgets.model_pick.get_services",
                return_value=services_mock,
            ),
        ):
            apply_model_pick(app.screen, key="reranker_model", ref="", on_done=lambda: None)
            await app.workers.wait_for_complete()
            await pilot.pause()
            mock_apply.assert_called_once()
            assert mock_apply.call_args.args[1:] == ("reranker_model", "")


async def test_apply_model_pick_empty_ignored_for_non_nullable() -> None:
    """``ref=""`` for a non-nullable field (chat) is treated as an invalid no-op."""
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as _pilot:
        with patch_model_write() as mock_apply:
            apply_model_pick(app.screen, key="chat_model", ref="", on_done=lambda: None)
        mock_apply.assert_not_called()


async def test_picker_always_appends_browse_catalog_row() -> None:
    """Every picker (populated or empty) ends with a 'Browse catalog' row."""
    from lilbee.cli.tui.screens.model_picker import BROWSE_CATALOG_REF, _PickerOptions
    from lilbee.cli.tui.widgets.model_bar import ModelOption

    empty = _PickerOptions(options=[]).to_sections(search="")
    assert len(empty) == 1 and len(empty[0].rows) == 1
    assert empty[0].rows[-1].ref == BROWSE_CATALOG_REF

    populated = _PickerOptions(options=[ModelOption(label="model-a", ref="hf:org/a")]).to_sections(
        search=""
    )
    assert populated[0].rows[-1].ref == BROWSE_CATALOG_REF
    assert populated[0].rows[0].ref == "hf:org/a"


async def test_apply_model_pick_browse_ref_opens_catalog_for_vision() -> None:
    """Selecting the browse-catalog sentinel pushes CatalogScreen on Vision tab."""
    from textual.widgets import TabbedContent

    from lilbee.cli.tui.screens.catalog import CatalogScreen
    from lilbee.cli.tui.screens.catalog_utils import TAB_VISION
    from lilbee.cli.tui.screens.model_picker import BROWSE_CATALOG_REF

    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        done = MagicMock()
        with patch_model_write() as mock_apply:
            apply_model_pick(app.screen, key="vision_model", ref=BROWSE_CATALOG_REF, on_done=done)
            await pilot.pause()
            await pilot.pause()
        mock_apply.assert_not_called()
        done.assert_not_called()
        assert isinstance(app.screen, CatalogScreen)
        assert app.screen.query_one("#catalog-tabs", TabbedContent).active == TAB_VISION


async def test_catalog_opens_focused_on_vision_tab() -> None:
    """CatalogScreen(focus_task=TAB_VISION) lands on the Vision tab, not Chat."""
    from textual.widgets import TabbedContent

    from lilbee.cli.tui.screens.catalog import CatalogScreen
    from lilbee.cli.tui.screens.catalog_utils import TAB_VISION

    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        app.push_screen(CatalogScreen(focus_task=TAB_VISION))
        await pilot.pause()
        # call_after_refresh schedules the activation; let one more frame settle.
        await pilot.pause()
        assert app.screen.query_one("#catalog-tabs", TabbedContent).active == TAB_VISION


class _BarTestApp(LilbeeAppHost):
    """Minimal host that pushes only the model bar (no full chat screen)."""

    CSS = ""

    def compose(self):
        from textual.widgets import Footer

        from lilbee.cli.tui.widgets.model_bar import ModelBar

        yield ModelBar(id="bar-host")
        yield Footer()


async def test_bar_renders_four_roles_with_optional_off_by_default(monkeypatch) -> None:
    """A fresh bar has Chat/Embed active and Vision/Rerank in the off state."""
    from lilbee.cli.tui.widgets.model_bar import ModelBar, RoleRow
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "chat_model", "fake/chat-model")
    monkeypatch.setattr(cfg, "embedding_model", "fake/embed-model")
    monkeypatch.setattr(cfg, "vision_model", "")
    monkeypatch.setattr(cfg, "reranker_model", "")

    app = _BarTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        bar = app.screen.query_one(ModelBar)
        rows = {row.scope: row for row in bar.query(RoleRow)}
        assert set(rows) == {"chat", "embed", "vision", "rerank"}
        assert rows["chat"].is_active
        assert rows["embed"].is_active
        assert not rows["vision"].is_active
        assert not rows["rerank"].is_active
        # The off rows carry the muted class and the hollow dot.
        assert rows["vision"].has_class("-off")
        assert rows["rerank"].has_class("-off")


async def test_bar_optional_row_lights_up_when_config_changes(monkeypatch) -> None:
    """Assigning a vision_model via the settings signal flips the row to active."""
    from lilbee.cli.tui.widgets.model_bar import ModelBar, RoleRow
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "vision_model", "")
    app = _BarTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        bar = app.screen.query_one(ModelBar)
        vision = next(r for r in bar.query(RoleRow) if r.scope == "vision")
        assert not vision.is_active

        monkeypatch.setattr(cfg, "vision_model", "hf:org/vlm-q4")
        app.settings_changed_signal.publish(("vision_model", "hf:org/vlm-q4"))
        assert await wait_until(pilot, lambda: vision.has_class("-active"))
        assert vision.is_active


async def test_bar_flags_a_configured_but_never_installed_model(monkeypatch) -> None:
    """The chat row says the model is not installed instead of posing as active."""
    from lilbee.cli.tui.widgets.model_bar import ModelPickerButton
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "chat_model", "org/Ghost-GGUF/ghost-Q4_K_M.gguf")
    app = _BarTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        with patch("lilbee.cli.tui.widgets.model_bar.is_model_installed", return_value=False):
            btn = app.screen.query_one("#model-pick-chat", ModelPickerButton)
            btn.repaint()
            await wait_until(pilot, lambda: btn.has_class("-missing"))
            assert btn.has_class("-missing")
            assert "not installed" in str(btn.render())
            assert "not installed" in str(btn.tooltip)


async def test_bar_shows_a_bracketed_model_name_as_written(monkeypatch) -> None:
    """A hand-edited model ref can carry ``[/x]``; the pill must not parse it as a tag."""
    from lilbee.cli.tui.widgets.model_bar import ModelPickerButton
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "chat_model", "ollama/odd[/x]")
    app = _BarTestApp()
    async with app.run_test(size=(160, 40)) as pilot:
        with patch("lilbee.cli.tui.widgets.model_bar.is_model_installed", return_value=True):
            btn = app.screen.query_one("#model-pick-chat", ModelPickerButton)
            btn.repaint()
            await pilot.pause()
            assert "[/x]" in str(btn.render())


async def test_bar_installed_model_is_not_flagged(monkeypatch) -> None:
    from lilbee.cli.tui.widgets.model_bar import ModelPickerButton
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "chat_model", "org/Real-GGUF/real-Q4_K_M.gguf")
    app = _BarTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        with patch("lilbee.cli.tui.widgets.model_bar.is_model_installed", return_value=True):
            btn = app.screen.query_one("#model-pick-chat", ModelPickerButton)
            btn.repaint()
            await pilot.pause()
            assert not btn.has_class("-missing")
            assert "not installed" not in str(btn.render())


async def test_bar_cloud_model_is_never_flagged_as_not_installed(monkeypatch) -> None:
    """Cloud refs resolve through the SDK at call time; 'installed' does not apply."""
    from lilbee.cli.tui.widgets.model_bar import ModelPickerButton
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "chat_model", "openai/gpt-4o-mini")
    app = _BarTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        with patch("lilbee.cli.tui.widgets.model_bar.is_model_installed", return_value=False):
            btn = app.screen.query_one("#model-pick-chat", ModelPickerButton)
            btn.repaint()
            await pilot.pause()
            assert not btn.has_class("-missing")


async def test_bar_vision_picker_has_no_disable_row(monkeypatch) -> None:
    """The bar's picker no longer offers a pickable '(none)' / disable pseudo-model."""
    from lilbee.cli.tui import messages as msg
    from lilbee.cli.tui.screens.model_picker import ModelPickerModal
    from lilbee.cli.tui.widgets.model_bar import ModelPickerButton
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "vision_model", "")
    app = _BarTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        vision_btn = app.screen.query_one("#model-pick-vision", ModelPickerButton)
        vision_btn.open_picker()
        await pilot.pause()
        modal = app.screen
        assert isinstance(modal, ModelPickerModal)
        labels = [o.label for o in modal._options.options]
        assert msg.MODEL_PICKER_DISABLE_LABEL not in labels
        assert msg.MODEL_VALUE_NONE not in labels


async def test_bar_active_optional_picker_offers_turn_off(monkeypatch) -> None:
    """An active optional role's picker includes a 'Turn off' action that disables it."""
    from lilbee.cli.tui import messages as msg
    from lilbee.cli.tui.screens.model_picker import ModelPickerModal
    from lilbee.cli.tui.widgets.model_bar import ModelPickerButton
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "vision_model", "hf:org/vlm-q4")
    app = _BarTestApp()
    async with app.run_test(size=(160, 40)) as pilot:
        await pilot.pause()
        vision_btn = app.screen.query_one("#model-pick-vision", ModelPickerButton)
        vision_btn.open_picker()
        await pilot.pause()
        modal = app.screen
        assert isinstance(modal, ModelPickerModal)
        turn_off = [o for o in modal._options.options if o.label == msg.MODEL_PICKER_TURN_OFF]
        assert len(turn_off) == 1 and turn_off[0].ref == ""

        services_mock = MagicMock()
        with (
            patch_model_write() as mock_apply,
            patch("lilbee.cli.tui.widgets.model_pick.get_services", return_value=services_mock),
        ):
            vision_btn._on_picker_dismissed("")
            await pilot.pause()
        mock_apply.assert_called_once()
        assert mock_apply.call_args.args[1:] == ("vision_model", "")


async def test_bar_disabled_optional_shows_disabled_label(monkeypatch) -> None:
    """An off optional role's button reads 'disabled', not '(none)'."""
    from lilbee.cli.tui import messages as msg
    from lilbee.cli.tui.widgets.model_bar import ModelPickerButton
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "vision_model", "")
    app = _BarTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        vision_btn = app.screen.query_one("#model-pick-vision", ModelPickerButton)
        rendered = str(vision_btn.render())
        assert msg.MODEL_BAR_DISABLED in rendered
        assert msg.MODEL_VALUE_NONE not in rendered


async def test_bar_pill_click_opens_picker_for_non_optional(monkeypatch) -> None:
    """Clicking a non-optional role's pill opens the picker (no disable for chat/embed)."""
    from lilbee.cli.tui.screens.model_picker import ModelPickerModal
    from lilbee.cli.tui.widgets.model_bar import RoleRow
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "chat_model", "fake/chat-model")
    app = _BarTestApp()
    async with app.run_test(size=(160, 40)) as pilot:
        await pilot.pause()
        chat_row = next(r for r in app.screen.query(RoleRow) if r.scope == "chat")
        await pilot.click(chat_row.query_one(".model-bar-pill"))
        await pilot.pause()
        assert isinstance(app.screen, ModelPickerModal)


async def test_bar_pill_click_disables_active_optional(monkeypatch) -> None:
    """Clicking an active optional role's pill turns it off (clears the config)."""
    from lilbee.cli.tui.widgets.model_bar import RoleRow
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "vision_model", "hf:org/vlm-q4")
    services_mock = MagicMock()
    app = _BarTestApp()
    async with app.run_test(size=(160, 40)) as pilot:
        await pilot.pause()
        vision_row = next(r for r in app.screen.query(RoleRow) if r.scope == "vision")
        assert vision_row.is_active
        with (
            patch_model_write() as mock_apply,
            patch("lilbee.cli.tui.widgets.model_pick.get_services", return_value=services_mock),
        ):
            await pilot.click(vision_row.query_one(".model-bar-pill"))
            await pilot.pause()
        mock_apply.assert_called_once()
        assert mock_apply.call_args.args[1:] == ("vision_model", "")


async def test_bar_shows_cloud_warning_for_cloud_chat_model(monkeypatch) -> None:
    """A cloud-routed chat model lights the bar's cloud-provider warning."""
    from lilbee.cli.tui.widgets.model_bar import _CLOUD_WARNING_ID, ModelBar
    from lilbee.core.config import cfg

    # Pick a real provider-prefixed ref so _cloud_provider_label resolves a label.
    monkeypatch.setattr(cfg, "chat_model", "gemini/gemini-2.0-flash")
    app = _BarTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        from textual.widgets import Static

        warning = app.screen.query_one(ModelBar).query_one(f"#{_CLOUD_WARNING_ID}", Static)
        assert warning.has_class("-visible")


async def test_bar_ignores_non_model_settings_signal() -> None:
    """A signal for a non-model key (e.g. chat_mode) is a no-op for the bar rows."""
    from lilbee.cli.tui.widgets.model_bar import ModelBar, RoleRow

    app = _BarTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        bar = app.screen.query_one(ModelBar)
        # Should not raise and should not change any row state.
        bar._on_settings_changed(("chat_mode", "search"))
        await pilot.pause()
        assert {r.scope for r in bar.query(RoleRow)} == {"chat", "embed", "vision", "rerank"}


class _ChatTestApp(LilbeeAppHost):
    """Test fixture that pushes the chat screen so the bar mounts in context."""

    CSS = ""

    def on_mount(self) -> None:
        from lilbee.cli.tui.screens.chat import ChatScreen

        self.push_screen(ChatScreen())


@pytest.fixture
def _seeded_models(monkeypatch):
    """Pre-populate chat/embedding and pin readiness so the bar is reachable."""
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "chat_model", "fake/chat-model")
    monkeypatch.setattr(cfg, "embedding_model", "fake/embed-model")
    monkeypatch.setattr(cfg, "vision_model", "")
    monkeypatch.setattr(cfg, "reranker_model", "")
    from lilbee.cli.tui import app as app_mod

    monkeypatch.setattr(app_mod, "chat_ready", lambda: True)
    monkeypatch.setattr(app_mod, "embedding_ready", lambda: True)


async def test_chat_screen_mounts_with_bar_present(_seeded_models) -> None:
    """ChatScreen.compose places the bar below the input."""
    from lilbee.cli.tui.screens.chat import ChatScreen
    from lilbee.cli.tui.widgets.model_bar import ModelBar

    app = _ChatTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        chat_screen = next(s for s in app.screen_stack if isinstance(s, ChatScreen))
        bar = chat_screen.query_one("#model-bar", ModelBar)
        assert bar.display is True


async def test_apply_model_pick_embed_with_chunks_pushes_confirm() -> None:
    """Embed swap against a populated store pushes ConfirmDialog before writing."""
    from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog

    services_mock = MagicMock()
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as pilot:
        with (
            patch_model_write() as mock_apply,
            patch(
                "lilbee.cli.tui.widgets.model_pick.get_services",
                return_value=services_mock,
            ),
            patch("lilbee.cli.tui.widgets.model_pick.index_has_chunks", return_value=True),
            patch(
                "lilbee.cli.tui.widgets.model_pick.embed_pick_needs_rebuild",
                return_value=True,
            ),
        ):
            apply_model_pick(
                app.screen,
                key="embedding_model",
                ref="hf:org/new-embed",
                on_done=lambda: None,
            )
            await pilot.pause()
            assert isinstance(app.screen, ConfirmDialog)
            mock_apply.assert_not_called()


async def test_picker_enter_selects_first_row_and_arrows_reach_the_list() -> None:
    """Open -> arrows -> Enter works from the auto-focused search input."""
    from lilbee.cli.tui.screens.model_picker import ModelPickerModal
    from lilbee.cli.tui.widgets.model_bar import ModelOption
    from lilbee.cli.tui.widgets.model_list import ModelList

    app = LilbeeAppHost()
    async with app.run_test(size=(90, 30)) as pilot:
        picked: list[str | None] = []
        modal = ModelPickerModal(
            scope="chat",
            options=[
                ModelOption(label="model-a", ref="hf:org/a"),
                ModelOption(label="model-b", ref="hf:org/b"),
            ],
            pick_later=picked.append,
        )
        app.push_screen(modal, picked.append)
        await pilot.pause()
        ml = modal.query_one("#picker-list", ModelList)
        assert ml.highlighted == 0  # default highlight: Enter is never a no-op
        await pilot.press("down")
        assert ml.highlighted == 1
        await pilot.press("up")
        assert ml.highlighted == 0
        await pilot.press("enter")
        await pilot.pause()
        assert picked == ["hf:org/a"]


async def test_painting_the_bar_never_builds_services() -> None:
    """A repaint must not construct the services container.

    A cold ``get_services()`` builds the whole container and eager-starts the
    worker pool, so a paint-path call spawns engine processes as a side effect;
    on CI that hung and killed xdist workers. The installed check reads the
    registry instead.
    """
    from lilbee.app import services as services_mod
    from lilbee.cli.tui.widgets.model_bar import ModelPickerButton
    from lilbee.core.config import cfg

    services_mod.set_services(None)
    services_mod._state.singleton = None
    cfg.chat_model = "org/Ghost-GGUF/ghost-Q4_K_M.gguf"
    app = _BarTestApp()
    with patch.object(services_mod, "build_services", side_effect=AssertionError("built!")):
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.screen.query_one("#model-pick-chat", ModelPickerButton).repaint()
            await pilot.pause()
    assert services_mod._state.singleton is None


class TestSearchReadinessOfARemoteEmbedder:
    """A remote embedder reads ready only after a provider lists it."""

    _REMOTE_REF = "ollama/nomic-embed-text:latest"

    def _ready(self, monkeypatch, services) -> bool:
        from lilbee.cli.tui.widgets.model_bar import ChatModeToggle
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "embedding_model", self._REMOTE_REF)
        monkeypatch.setattr("lilbee.cli.tui.widgets.model_bar.peek_services", lambda: services)
        return ChatModeToggle()._embedding_ready()

    def test_a_remote_ref_is_not_ready_before_any_provider_is_built(self, monkeypatch) -> None:
        with patch("lilbee.cli.tui.widgets.model_bar.is_model_installed", return_value=True):
            assert self._ready(monkeypatch, None) is False

    def test_a_remote_ref_is_ready_once_a_provider_lists_it(self, monkeypatch) -> None:
        services = MagicMock()
        services.provider.list_models.return_value = ["nomic-embed-text:latest"]
        assert self._ready(monkeypatch, services) is True

    def test_a_remote_ref_is_not_ready_when_the_provider_lists_other_models(
        self, monkeypatch
    ) -> None:
        services = MagicMock()
        services.provider.list_models.return_value = ["llama3:8b"]
        assert self._ready(monkeypatch, services) is False

    @pytest.mark.parametrize(("installed", "expected"), [(True, True), (False, False)])
    def test_a_local_ref_before_any_provider_follows_the_registry(
        self, monkeypatch, installed, expected
    ) -> None:
        from lilbee.cli.tui.widgets.model_bar import ChatModeToggle
        from lilbee.core.config import cfg

        ref = "org/Embed-GGUF/embed-Q4_K_M.gguf"
        monkeypatch.setattr(cfg, "embedding_model", ref)
        monkeypatch.setattr("lilbee.cli.tui.widgets.model_bar.peek_services", lambda: None)
        with patch(
            "lilbee.cli.tui.widgets.model_bar.is_model_installed", return_value=installed
        ) as probe:
            assert ChatModeToggle()._embedding_ready() is expected
        probe.assert_called_once_with(ref)

    def test_an_empty_ref_before_any_provider_is_not_ready(self, monkeypatch) -> None:
        from lilbee.cli.tui.widgets.model_bar import ChatModeToggle
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "embedding_model", "")
        monkeypatch.setattr("lilbee.cli.tui.widgets.model_bar.peek_services", lambda: None)
        assert ChatModeToggle()._embedding_ready() is False

    def test_a_late_answer_before_the_pills_exist_is_kept_without_a_repaint(self) -> None:
        from lilbee.cli.tui.widgets.model_bar import ChatModeToggle

        toggle = ChatModeToggle()
        toggle._apply_search_ready(True)
        assert toggle._search_ready is True
        assert toggle._search_pill is None

    def test_a_flip_to_search_before_the_first_probe_answers_changes_nothing(
        self, monkeypatch
    ) -> None:
        from lilbee.cli.tui.widgets.model_bar import ChatModeToggle
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "chat_mode", "chat")
        toggle = ChatModeToggle()
        assert toggle._search_ready is None
        assert toggle.set_mode("search") is False
        assert cfg.chat_mode == "chat"


class _LazyBuildApp(_BarTestApp):
    """A bar host wired as the real app is: a build of the services container repaints it."""

    def on_mount(self) -> None:
        self._wire_worker_pool_notifications()


def _lazy_build(monkeypatch, listed: list[str]):
    """Make the next ``get_services`` build a container whose provider lists *listed*."""
    from lilbee.app import services as services_mod
    from lilbee.core.config import cfg
    from tests.conftest import make_mock_services

    provider = MagicMock()
    provider.list_models.return_value = listed
    monkeypatch.setattr(
        services_mod, "build_services", lambda config, **_kw: make_mock_services(provider=provider)
    )
    monkeypatch.setattr("lilbee.app.settings.reconcile_embedding_dim", lambda registry: None)
    monkeypatch.setattr(cfg, "worker_pool_eager_start", False)
    services_mod.set_services(None)


@pytest.mark.parametrize("size", [(80, 24), (160, 40)])
async def test_the_bar_repaints_search_ready_when_the_services_are_built(monkeypatch, size) -> None:
    """A remote embedder reads not ready with no container, then ready once one is built."""
    from lilbee.app import services as services_mod
    from lilbee.cli.tui import messages as msg
    from lilbee.cli.tui.widgets.model_bar import ChatModePill, ChatModeToggle
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "embedding_model", "ollama/nomic-embed-text:latest")
    _lazy_build(monkeypatch, ["nomic-embed-text:latest"])
    app = _LazyBuildApp()
    try:
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            toggle = app.query_one(ChatModeToggle)
            search = toggle.query_one("#chat-mode-search", ChatModePill)
            await wait_until(pilot, lambda: toggle._search_ready is False)
            assert "-disabled" in toggle.classes
            assert "-disabled" in search.classes
            assert toggle.tooltip == msg.CHAT_MODE_TOGGLE_DISABLED_TOOLTIP

            services_mod.get_services()
            await wait_until(pilot, lambda: "-disabled" not in toggle.classes)

            assert "-disabled" not in toggle.classes
            assert "-disabled" not in search.classes
            assert toggle.tooltip == msg.CHAT_MODE_TOGGLE_TOOLTIP
    finally:
        services_mod.set_services(None)


async def test_the_bar_repaints_when_a_worker_thread_builds_the_services(monkeypatch) -> None:
    """A build on a worker thread (a chat prompt's stream) repaints the bar on the UI thread."""
    import asyncio

    from lilbee.app import services as services_mod
    from lilbee.cli.tui.widgets.model_bar import ChatModeToggle
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "embedding_model", "ollama/nomic-embed-text:latest")
    _lazy_build(monkeypatch, ["nomic-embed-text:latest"])
    app = _LazyBuildApp()
    try:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            toggle = app.query_one(ChatModeToggle)
            await wait_until(pilot, lambda: toggle._search_ready is False)
            assert "-disabled" in toggle.classes

            await asyncio.to_thread(services_mod.get_services)
            await wait_until(pilot, lambda: "-disabled" not in toggle.classes)

            assert "-disabled" not in toggle.classes
    finally:
        services_mod.set_services(None)


async def test_search_is_accepted_after_the_services_are_built_lazily(monkeypatch) -> None:
    """The Search flip that was refused with no container goes through once one is built."""
    from lilbee.app import services as services_mod
    from lilbee.cli.tui.widgets.model_bar import ChatModeToggle
    from lilbee.core.config import cfg
    from lilbee.core.config.enums import ChatMode

    monkeypatch.setattr(cfg, "embedding_model", "ollama/nomic-embed-text:latest")
    monkeypatch.setattr(cfg, "chat_mode", ChatMode.CHAT.value)
    _lazy_build(monkeypatch, ["nomic-embed-text:latest"])
    app = _LazyBuildApp()
    try:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            toggle = app.query_one(ChatModeToggle)
            await wait_until(pilot, lambda: toggle._search_ready is False)
            with (
                patch.object(app, "notify") as notify,
                patch("lilbee.cli.tui.widgets.model_pick._open_catalog_for_key") as catalog,
            ):
                assert toggle.set_mode(ChatMode.SEARCH.value) is False
                notify.assert_called_once()
                catalog.assert_called_once()
            services_mod.get_services()
            await wait_until(pilot, lambda: toggle._search_ready)
            with patch(
                "lilbee.cli.tui.widgets.model_bar.apply_setting", return_value=True
            ) as applied:
                assert toggle.set_mode(ChatMode.SEARCH.value) is True
            applied.assert_called_once_with(app, "chat_mode", ChatMode.SEARCH.value)
    finally:
        services_mod.set_services(None)


async def test_search_refusal_routes_to_the_embedding_catalog() -> None:
    """Flipping to Search with no embedder lands somewhere actionable, not a dead toggle."""
    from textual.widgets import TabbedContent

    from lilbee.cli.tui import messages as msg
    from lilbee.cli.tui.screens.catalog import CatalogScreen
    from lilbee.cli.tui.screens.catalog_utils import TAB_EMBED
    from lilbee.cli.tui.widgets.model_bar import ChatModeToggle
    from lilbee.core.config import cfg
    from lilbee.core.config.enums import ChatMode

    original_embed, original_mode = cfg.embedding_model, cfg.chat_mode
    cfg.embedding_model = ""
    cfg.chat_mode = ChatMode.CHAT.value
    try:
        app = _BarTestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            toggle = app.query_one(ChatModeToggle)
            with patch.object(app, "notify") as notify:
                changed = toggle.set_mode(ChatMode.SEARCH.value)
                await pilot.pause()
                await pilot.pause()
            assert changed is False
            assert cfg.chat_mode == ChatMode.CHAT.value
            assert isinstance(app.screen, CatalogScreen)
            assert app.screen.query_one("#catalog-tabs", TabbedContent).active == TAB_EMBED
            assert any(
                msg.SEARCH_NEEDS_EMBEDDER in str(c.args[0]) for c in notify.call_args_list if c.args
            )
    finally:
        cfg.embedding_model = original_embed or ""
        cfg.chat_mode = original_mode


async def test_bar_unconfigured_chat_reads_pick_one(monkeypatch) -> None:
    """An empty chat/embed ref reads as a route to picking, not as 'disabled'."""
    from lilbee.cli.tui import messages as msg
    from lilbee.cli.tui.widgets.model_bar import ModelPickerButton
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "chat_model", "")
    app = _BarTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        chat_btn = app.screen.query_one("#model-pick-chat", ModelPickerButton)
        rendered = str(chat_btn.render())
        assert msg.MODEL_BAR_NONE in rendered
        assert msg.MODEL_BAR_DISABLED not in rendered


async def test_bar_unconfigured_embed_reads_pick_one(monkeypatch) -> None:
    """The embed role reads as a route to picking when empty, as the chat role does."""
    from lilbee.cli.tui import messages as msg
    from lilbee.cli.tui.widgets.model_bar import ModelPickerButton
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "embedding_model", "")
    app = _BarTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        embed_btn = app.screen.query_one("#model-pick-embed", ModelPickerButton)
        rendered = str(embed_btn.render())
        assert msg.MODEL_BAR_NONE in rendered
        assert msg.MODEL_BAR_DISABLED not in rendered


def test_model_bar_leaves_out_a_provider_whose_key_is_rejected(monkeypatch) -> None:
    import httpx

    from lilbee.app import services as svc_mod
    from lilbee.catalog.types import ModelTask
    from lilbee.cli.tui.widgets.model_bar import ModelOption, _collect_api_models
    from lilbee.core.config import cfg
    from lilbee.providers import key_check
    from tests.conftest import make_mock_services

    def _gemini_rejects(url: str, *, headers: dict[str, str]) -> httpx.Response:
        status = 401 if "x-goog-api-key" in headers else 200
        return httpx.Response(status, request=httpx.Request("GET", url))

    monkeypatch.setattr(key_check, "_http_get", _gemini_rejects)
    for env in key_check.PROVIDER_API_KEY_ENV.values():
        monkeypatch.delenv(env, raising=False)
    cfg.gemini_api_key = "rejected-gemini-key"
    cfg.openai_api_key = "sk-openai"
    services = make_mock_services()
    catalog = {"gemini": ["gemini-2.0-flash"], "openai": ["gpt-4o"]}
    services.provider.list_chat_models.side_effect = lambda prov: catalog.get(prov, [])
    svc_mod.set_services(services)
    buckets: dict[ModelTask, list[ModelOption]] = {task: [] for task in ModelTask}
    try:
        _collect_api_models(buckets, set())
    finally:
        svc_mod.set_services(None)
    assert [option.ref for option in buckets[ModelTask.CHAT]] == ["openai/gpt-4o"]
