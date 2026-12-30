"""The model picker shows the engine of each model and asks for it when a model is picked."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, ClassVar
from unittest import mock

import pytest
from textual.app import ComposeResult
from textual.widgets import Checkbox, DataTable, Input, OptionList, Static, TabbedContent

from lilbee.app import engine_service
from lilbee.app.engine_service import EngineRow, EngineState
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.engine_picker import EnginePickerModal
from lilbee.cli.tui.screens.model_picker import (
    BROWSE_CATALOG_REF,
    ModelPickerModal,
)
from lilbee.cli.tui.screens.settings import SettingsScreen
from lilbee.cli.tui.screens.settings_engines import (
    CHOOSE_ID,
    ENGINES_PANE_ID,
    TABLE_ID,
)
from lilbee.cli.tui.task_queue import TaskStatus
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.cli.tui.widgets.model_bar import ModelBar, ModelOption, ModelPickerButton
from lilbee.cli.tui.widgets.model_list import ModelList
from lilbee.core import settings
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting
from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.roles import WorkerRole
from tests._async_wait import subtree_mounted, wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests._toasts import posted_toasts
from tests.conformance.fake_adapter import BundledFakeAdapter

GGUF_REF = "org/repo/file.gguf"
OTHER_REF = "org/other/other.gguf"
MLX_REF = "org/repo#mlx"
REMOTE_REF = "openai/gpt-4o"
OPENVINO_ROW = 2


class _Gguf(BundledFakeAdapter):
    name = "llama.cpp"
    formats = frozenset({"gguf"})
    architectures = frozenset({"gguf_arch"})
    served_roles = frozenset(WorkerRole)


class _Openvino(BundledFakeAdapter):
    name = "openvino"
    formats = frozenset({"gguf"})
    architectures = frozenset({"gguf_arch"})


class _Mlx(BundledFakeAdapter):
    name = "mlx"
    formats = frozenset({"mlx"})
    architectures = frozenset({"mlx_arch"})


class _PickerApp(LilbeeAppHost):
    """Opens the model picker over the host and records what it returns."""

    options: ClassVar[list[ModelOption]] = []

    def __init__(self) -> None:
        super().__init__()
        self.results: list[str | None] = []
        self.later: list[str] = []

    def on_mount(self) -> None:
        self.push_screen(
            ModelPickerModal(
                scope="chat", options=list(self.options), pick_later=self.later.append
            ),
            self.results.append,
        )


class _SettingsApp(LilbeeAppHost):
    def on_mount(self) -> None:
        self.push_screen(SettingsScreen())


@pytest.fixture(autouse=True)
def _engines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    snapshot = cfg.model_copy()
    monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
    cfg.data_root = tmp_path
    cfg.chat_model = GGUF_REF
    cfg.embedding_model = ""
    cfg.vision_model = ""
    cfg.reranker_model = ""
    cfg.preferred_engine = EngineSetting.AUTO
    cfg.engine_choices = None
    cfg.choose_engine_on_pick = True
    fakes = (
        (EngineName.LLAMA, _Gguf()),
        (EngineName.OPENVINO, _Openvino()),
        (EngineName.MLX, _Mlx()),
    )
    for name in set(choice.ADAPTERS) - {name for name, _ in fakes}:
        monkeypatch.delitem(choice.ADAPTERS, name)  # type: ignore[attr-defined]
    for name, adapter in fakes:
        monkeypatch.setitem(choice.ADAPTERS, name, adapter)  # type: ignore[arg-type]
    monkeypatch.setattr(engine_service, "pack_backend", lambda _host: "metal")
    _PickerApp.options = [ModelOption("Gemma", GGUF_REF), ModelOption("Other", OTHER_REF)]
    yield
    for field in type(snapshot).model_fields:
        setattr(cfg, field, getattr(snapshot, field))


def _toasts() -> list[str]:
    return [n.message for n in posted_toasts()]


def _rows(modal: ModelPickerModal) -> list[str]:
    """The text of each row of the model list."""
    ml = modal.query_one("#picker-list", ModelList)
    return [str(ml.get_option_at_index(i).prompt) for i in range(ml.option_count)]


async def _open(app: _PickerApp, pilot) -> ModelPickerModal:
    await pilot.pause()
    modal = app.screen
    assert isinstance(modal, ModelPickerModal)
    assert await wait_until(pilot, lambda: modal.query_one("#picker-list", ModelList).row_count > 0)
    return modal


async def _engine_step(app: LilbeeAppHost, pilot) -> EnginePickerModal:
    assert await wait_until(pilot, lambda: isinstance(app.screen, EnginePickerModal))
    modal = app.screen
    assert isinstance(modal, EnginePickerModal)
    return modal


async def _back_on_list(app: LilbeeAppHost, pilot) -> None:
    assert await wait_until(pilot, lambda: isinstance(app.screen, ModelPickerModal))


def _stored() -> dict[str, str]:
    return json.loads(cfg.engine_choices) if cfg.engine_choices else {}


async def test_a_row_names_its_engine_and_says_when_lilbee_chose_it() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot)
        first, second, browse = _rows(modal)
        assert "Gemma" in first and "engine:  ■ llama.cpp  (auto)" in first
        assert "Other" in second and "engine:  ■ llama.cpp  (auto)" in second
        assert "engine:" not in browse


async def test_a_saved_engine_shows_without_the_auto_tag() -> None:
    cfg.engine_choices = json.dumps({GGUF_REF: "openvino"})
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        first = _rows(await _open(app, pilot))[0]
        assert "engine:  ■ openvino" in first
        assert "(auto)" not in first


async def test_a_preferred_engine_is_a_choice_so_it_shows_without_the_auto_tag() -> None:
    cfg.preferred_engine = EngineSetting.OPENVINO
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        first = _rows(await _open(app, pilot))[0]
        assert "engine:  ■ openvino" in first
        assert "(auto)" not in first


async def test_a_model_that_no_engine_loads_says_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(choice.ADAPTERS, EngineName.MLX)
    _PickerApp.options = [ModelOption("Gemma", MLX_REF)]
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        assert "engine: none installed can load it" in _rows(await _open(app, pilot))[0]


async def test_a_model_whose_installed_engine_is_not_chosen_says_to_choose_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(choice.ADAPTERS, EngineName.MLX)
    monkeypatch.setattr(_Openvino, "formats", frozenset({"gguf", "mlx"}))
    _PickerApp.options = [ModelOption("Gemma", MLX_REF)]
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        assert "engine: none chosen, press ctrl+l" in _rows(await _open(app, pilot))[0]


async def test_a_remote_model_shows_no_engine_and_skips_the_engine_step() -> None:
    _PickerApp.options = [ModelOption("GPT", REMOTE_REF)]
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot)
        assert "engine:" not in _rows(modal)[0]
        await pilot.press("enter")
        assert await wait_until(pilot, lambda: app.results == [REMOTE_REF])
        assert not isinstance(app.screen, EnginePickerModal)


async def test_one_model_in_two_formats_gives_two_rows_that_differ_in_text() -> None:
    _PickerApp.options = [
        ModelOption("Gemma", GGUF_REF),
        ModelOption("Gemma", MLX_REF),
        ModelOption("Other", OTHER_REF),
    ]
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        rows = _rows(await _open(app, pilot))
        assert "Gemma (gguf)" in rows[0]
        assert "Gemma (mlx)" in rows[1]
        assert "Other (" not in rows[2]


async def test_the_key_line_names_enter_and_both_engine_keys() -> None:
    app = _PickerApp()
    async with app.run_test(size=(80, 20)) as pilot:
        modal = await _open(app, pilot)
        hint_widget = modal.query_one("#picker-hint")
        hint = str(hint_widget.render())
        assert "Enter use model" in hint and "e or ctrl+l engine" in hint
        assert hint_widget.region.height == 1
        assert len(hint) <= hint_widget.content_region.width


async def test_enter_opens_the_engine_step_with_auto_highlighted_when_nothing_is_saved() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _open(app, pilot)
        await pilot.press("enter")
        step = await _engine_step(app, pilot)
        assert step.query_one(OptionList).highlighted == 0
        assert app.results == []


async def test_enter_enter_keeps_the_choice_the_user_saved() -> None:
    cfg.engine_choices = json.dumps({GGUF_REF: "openvino"})
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _open(app, pilot)
        await pilot.press("enter")
        step = await _engine_step(app, pilot)
        assert step.query_one(OptionList).highlighted == OPENVINO_ROW
        with mock.patch("lilbee.cli.tui.screens.model_picker.choose_for_model") as save:
            await pilot.press("enter")
            assert await wait_until(pilot, lambda: app.results == [GGUF_REF])
        save.assert_not_called()
        assert _stored() == {GGUF_REF: "openvino"}


async def test_enter_enter_with_no_saved_engine_saves_nothing() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _open(app, pilot)
        await pilot.press("enter")
        await _engine_step(app, pilot)
        with mock.patch("lilbee.cli.tui.screens.model_picker.choose_for_model") as save:
            await pilot.press("enter")
            assert await wait_until(pilot, lambda: app.results == [GGUF_REF])
        save.assert_not_called()
        assert cfg.engine_choices is None


async def test_another_engine_closes_the_picker_and_the_model_follows_the_save() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _open(app, pilot)
        await pilot.press("enter")
        step = await _engine_step(app, pilot)
        step.query_one(OptionList).highlighted = OPENVINO_ROW
        await pilot.press("enter")
        assert await wait_until(pilot, lambda: app.results == [None])
        assert not isinstance(app.screen, ModelPickerModal | EnginePickerModal)
        assert await wait_until(pilot, lambda: app.later == [GGUF_REF])
        assert _stored() == {GGUF_REF: "openvino"}
        assert app.results == [None]


class _BarApp(LilbeeAppHost):
    """The model bar alone: a chat pick saves the role with no chat screen to reload."""

    def compose(self) -> ComposeResult:
        yield ModelBar()


async def test_picking_a_chat_model_and_an_engine_saves_the_roles() -> None:
    """A chat model and its engine picked in the picker land in the settings and the roles.

    Every readiness wait reads app state: the mounted widgets of a picker, the saved
    settings once a write lands. No wait reads the screen.
    """
    app = _BarApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        button = app.query_one("#model-pick-chat", ModelPickerButton)
        button.set_options([ModelOption("Gemma", GGUF_REF), ModelOption("Other", OTHER_REF)])
        button.focus()
        await pilot.press("enter")
        modal = app.screen
        assert isinstance(modal, ModelPickerModal)
        assert await wait_until(pilot, lambda: subtree_mounted(modal))
        models = modal.query_one("#picker-list", ModelList)
        assert await wait_until(pilot, lambda: models.option_count > 0)
        await pilot.press("down")
        assert await wait_until(pilot, lambda: models.highlighted == 1)
        await pilot.press("enter")
        assert await wait_until(
            pilot, lambda: isinstance(app.screen, EnginePickerModal) and subtree_mounted(app.screen)
        )
        await pilot.press("down", "down", "enter")
        assert await wait_until(
            pilot, lambda: not isinstance(app.screen, ModelPickerModal | EnginePickerModal)
        )
        assert await wait_until(pilot, lambda: _stored() == {OTHER_REF: "openvino"})
        assert await wait_until(pilot, lambda: cfg.chat_model == OTHER_REF)
        saved = settings.load(cfg.data_root)
        assert saved["chat_model"] == OTHER_REF
        assert json.loads(str(saved["engine_choices"])) == {OTHER_REF: "openvino"}
        chat = next(view for view in engine_service.roles() if view.role is WorkerRole.CHAT)
        assert (chat.model, chat.engine) == (OTHER_REF, "openvino")


async def test_escape_in_the_engine_step_returns_to_the_model_list_and_changes_nothing() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _open(app, pilot)
        await pilot.press("enter")
        await _engine_step(app, pilot)
        await pilot.press("escape")
        await _back_on_list(app, pilot)
        assert app.results == []
        assert cfg.engine_choices is None


async def test_the_step_is_skipped_when_only_one_engine_can_load_the_file() -> None:
    _PickerApp.options = [ModelOption("Gemma", MLX_REF)]
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _open(app, pilot)
        await pilot.press("enter")
        assert await wait_until(pilot, lambda: app.results == [MLX_REF])
        assert cfg.engine_choices is None


async def test_with_the_setting_off_enter_returns_the_model_at_once() -> None:
    cfg.choose_engine_on_pick = False
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _open(app, pilot)
        await pilot.press("enter")
        assert await wait_until(pilot, lambda: app.results == [GGUF_REF])
        assert cfg.engine_choices is None


async def test_the_browse_row_returns_its_ref_without_the_engine_step() -> None:
    _PickerApp.options = []
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot)
        modal.query_one("#picker-list", ModelList).highlighted = 0
        modal.query_one("#picker-list", ModelList).action_select()
        assert await wait_until(pilot, lambda: app.results == [BROWSE_CATALOG_REF])


async def test_e_opens_the_engine_step_and_saves_without_picking_the_model() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot)
        await pilot.press("down")
        await pilot.press("up")
        assert app.focused is modal.query_one("#picker-list", ModelList)
        await pilot.press("e")
        step = await _engine_step(app, pilot)
        step.query_one(OptionList).highlighted = OPENVINO_ROW
        await pilot.press("enter")
        assert await wait_until(pilot, lambda: _stored() == {GGUF_REF: "openvino"})
        await _back_on_list(app, pilot)
        assert await wait_until(pilot, lambda: "engine:  ■ openvino" in _rows(modal)[0])
        assert app.results == []
        assert modal.query_one("#picker-list", ModelList).highlighted == 0


async def test_the_arrow_keys_move_the_highlight_and_hand_focus_to_the_list() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot)
        ml = modal.query_one("#picker-list", ModelList)
        await pilot.press("down")
        assert ml.highlighted == 1
        assert app.focused is ml
        await pilot.press("slash")
        assert app.focused is modal.query_one("#picker-search", Input)
        assert modal.query_one("#picker-search", Input).value == ""
        await pilot.press("up")
        assert ml.highlighted == 0
        assert app.focused is ml


async def test_e_keeps_the_highlight_on_the_row_it_changed() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot)
        await pilot.press("down")
        await pilot.press("e")
        step = await _engine_step(app, pilot)
        step.query_one(OptionList).highlighted = OPENVINO_ROW
        await pilot.press("enter")
        assert await wait_until(pilot, lambda: _stored() == {OTHER_REF: "openvino"})
        await _back_on_list(app, pilot)
        assert await wait_until(pilot, lambda: "engine:  ■ openvino" in _rows(modal)[1])
        assert modal.query_one("#picker-list", ModelList).highlighted == 1


async def test_ctrl_l_opens_the_engine_step_from_the_search_field() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot)
        assert app.focused is modal.query_one("#picker-search", Input)
        await pilot.press("ctrl+l")
        await _engine_step(app, pilot)


async def test_ctrl_l_opens_the_engine_step_for_the_match_after_a_search() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot)
        await pilot.press("o", "t", "h")
        assert await wait_until(pilot, lambda: len(_rows(modal)) == 2)
        await pilot.press("ctrl+l")
        step = await _engine_step(app, pilot)
        assert step._subtitle == "Other"


async def test_ctrl_e_in_the_search_field_moves_the_cursor_to_the_end() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot)
        search = modal.query_one("#picker-search", Input)
        await pilot.press("g", "e", "m", "home")
        assert search.cursor_position == 0
        await pilot.press("ctrl+e")
        await pilot.pause()
        assert search.cursor_position == len("gem")
        assert isinstance(app.screen, ModelPickerModal)


async def test_a_letter_typed_on_the_list_goes_on_into_the_search() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot)
        search = modal.query_one("#picker-search", Input)
        await pilot.press("g", "down")
        assert app.focused is modal.query_one("#picker-list", ModelList)
        await pilot.press("m")
        assert search.value == "gm"
        assert app.focused is search
        await pilot.press("a")
        assert search.value == "gma"


async def test_e_on_the_list_is_a_letter_of_the_search_after_the_user_started_typing() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot)
        await pilot.press("g", "down", "e")
        await pilot.pause()
        assert modal.query_one("#picker-search", Input).value == "ge"
        assert isinstance(app.screen, ModelPickerModal)


async def test_e_with_the_saved_engine_picked_again_takes_the_normal_save_path() -> None:
    cfg.engine_choices = json.dumps({GGUF_REF: "openvino"})
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _open(app, pilot)
        await pilot.press("ctrl+l")
        await _engine_step(app, pilot)
        with mock.patch("lilbee.cli.tui.screens.model_picker.choose_for_model") as save:
            await pilot.press("enter")
            await _back_on_list(app, pilot)
        save.assert_called_once()
        assert save.call_args.args[1] == GGUF_REF
        assert save.call_args.args[2].name == "openvino"


async def test_e_opens_the_picker_with_the_model_label_and_marks_the_saved_engine() -> None:
    cfg.engine_choices = json.dumps({GGUF_REF: "openvino"})
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _open(app, pilot)
        await pilot.press("ctrl+l")
        step = await _engine_step(app, pilot)
        assert await wait_until(pilot, lambda: bool(step.query("#engine-picker-model")))
        subtitle = step.query_one("#engine-picker-model", Static)
        assert str(subtitle.content) == "Gemma"
        options = step.query_one(OptionList)
        labels = {
            str(options.get_option_at_index(i).id): str(options.get_option_at_index(i).prompt)
            for i in range(options.option_count)
        }
        assert "(now)" in labels["openvino"]
        assert "(now)" not in labels["llama.cpp"]


async def test_e_saves_the_one_engine_that_loads_the_model() -> None:
    _PickerApp.options = [ModelOption("Gemma", MLX_REF)]
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot)
        await pilot.press("ctrl+l")
        assert await wait_until(
            pilot, lambda: any(t.endswith("uses engine mlx.") for t in _toasts())
        )
        assert isinstance(app.screen, ModelPickerModal)
        assert msg.MODEL_INFO_NO_ENGINE_CHOICE not in _toasts()
        modal.query_one("#picker-list", ModelList).highlighted = None
        await pilot.press("ctrl+l")
        assert await wait_until(pilot, lambda: msg.MODEL_INFO_NO_ENGINE_CHOICE in _toasts())
        assert not isinstance(app.screen, EnginePickerModal)


async def test_a_repaint_after_the_picker_closed_does_nothing() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot)
        await pilot.press("escape")
        assert await wait_until(pilot, lambda: app.results == [None])
        modal._repaint()
        await pilot.pause()
        assert app.results == [None]
        assert app.later == []


def _offer_openvino_for_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine step offers openvino as an engine that needs a download."""
    monkeypatch.setattr(
        engine_service,
        "engine_options",
        lambda _model, role=None, declared=None: [
            engine_service.EngineOption("auto", auto_now="llama.cpp"),
            engine_service.EngineOption("llama.cpp", bundled=True, backend="metal"),
            engine_service.EngineOption(
                "openvino", installed=False, backend="cpu", download_bytes=180_000_000
            ),
        ],
    )


async def _pick_openvino_and_confirm_the_download(app: _PickerApp, pilot) -> None:
    await _open(app, pilot)
    await pilot.press("enter")
    step = await _engine_step(app, pilot)
    step.query_one(OptionList).highlighted = OPENVINO_ROW
    await pilot.press("enter")
    assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
    await pilot.press("y")


def _engine_tasks(app: LilbeeAppHost) -> list[Any]:
    queue = app.task_bar.queue
    return [t for t in [*queue.active_tasks, *queue.history] if t.task_type == "engine"]


async def test_an_engine_download_closes_the_picker_and_the_model_follows_the_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _offer_openvino_for_download(monkeypatch)
    release = threading.Event()

    def install(_name: str, **_kw: Any) -> engine_service.InstalledBuild:
        assert release.wait(30)
        return engine_service.InstalledBuild("openvino", "1", "cpu")

    monkeypatch.setattr(engine_service, "install", install)
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _pick_openvino_and_confirm_the_download(app, pilot)
        assert await wait_until(pilot, lambda: len(_engine_tasks(app)) == 1)
        assert app.results == [None]
        assert not any(isinstance(s, ModelPickerModal) for s in app.screen_stack)
        assert app.later == []
        assert cfg.engine_choices is None
        # The user opens the picker again while the install runs: the late finish leaves it.
        reopened = ModelPickerModal(
            scope="chat", options=list(_PickerApp.options), pick_later=app.later.append
        )
        app.push_screen(reopened)
        assert await wait_until(pilot, lambda: app.screen is reopened)
        stack = list(app.screen_stack)
        release.set()
        assert await wait_until(pilot, lambda: app.later == [GGUF_REF])
        assert _stored() == {GGUF_REF: "openvino"}
        await pilot.pause()
        assert list(app.screen_stack) == stack
        assert app.results == [None]


async def test_a_failed_engine_install_leaves_the_role_and_fails_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _offer_openvino_for_download(monkeypatch)

    def install(_name: str, **_kw: Any) -> None:
        raise engine_service.EngineInstallRefusedError("No pack of openvino is published yet.")

    monkeypatch.setattr(engine_service, "install", install)
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _pick_openvino_and_confirm_the_download(app, pilot)
        assert await wait_until(
            pilot, lambda: any(t.status is TaskStatus.FAILED for t in _engine_tasks(app))
        )
        assert _engine_tasks(app)[0].detail == "No pack of openvino is published yet."
        await pilot.pause()
        assert app.results == [None]
        assert app.later == []
        assert cfg.engine_choices is None


async def _open_engines(app: _SettingsApp, pilot) -> Checkbox:
    screen = app.screen
    assert isinstance(screen, SettingsScreen)
    screen.query_one("#settings-tabs", TabbedContent).active = ENGINES_PANE_ID
    table = screen.query_one(f"#{TABLE_ID}", DataTable)
    assert await wait_until(pilot, lambda: table.row_count == 1)
    return screen.query_one(f"#{CHOOSE_ID}", Checkbox)


@pytest.fixture
def one_engine_row(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [EngineRow("llama.cpp", EngineState.BUNDLED, backend="metal")]
    monkeypatch.setattr(engine_service, "engine_rows", lambda *_a, **_k: list(rows))


async def test_the_engines_tab_holds_the_setting_and_it_defaults_to_on(
    one_engine_row: None,
) -> None:
    app = _SettingsApp()
    async with app.run_test(size=(140, 50)) as pilot:
        box = await _open_engines(app, pilot)
        assert box.value is True
        assert str(box.label) == msg.ENGINES_CHOOSE_ON_PICK_LABEL


async def test_the_engines_tab_saves_the_setting(one_engine_row: None) -> None:
    app = _SettingsApp()
    async with app.run_test(size=(140, 50)) as pilot:
        box = await _open_engines(app, pilot)
        box.value = False
        assert await wait_until(pilot, lambda: cfg.choose_engine_on_pick is False)
        stored = (cfg.data_root / "config.toml").read_text(encoding="utf-8")
        assert "choose_engine_on_pick = false" in stored


async def test_a_refused_write_puts_the_box_back(one_engine_row: None) -> None:
    app = _SettingsApp()
    async with app.run_test(size=(140, 50)) as pilot:
        box = await _open_engines(app, pilot)
        with mock.patch.object(app, "set_setting", return_value=False):
            box.value = False
            assert await wait_until(pilot, lambda: box.value is True)
        assert cfg.choose_engine_on_pick is True


def test_the_setting_is_on_by_default() -> None:
    assert type(cfg).model_fields["choose_engine_on_pick"].default is True


async def test_the_box_follows_the_stored_value_on_reload(one_engine_row: None) -> None:
    cfg.choose_engine_on_pick = False
    app = _SettingsApp()
    async with app.run_test(size=(140, 50)) as pilot:
        box = await _open_engines(app, pilot)
        assert box.value is False


async def test_the_setting_is_hidden_from_the_models_tab(one_engine_row: None) -> None:
    from lilbee.cli.tui.screens.settings_widgets import group_settings

    keys = [key for items in group_settings().values() for key, _ in items]
    assert "choose_engine_on_pick" not in keys
