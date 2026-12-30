"""The model picker shows the engine of each model; Enter uses the model and never asks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar
from unittest import mock

import pytest
from textual.app import ComposeResult
from textual.widgets import DataTable, Input, OptionList, Static, TabbedContent

from lilbee.app import engine_service
from lilbee.app.engine_service import EngineRow, EngineState
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.engine_picker import EnginePickerModal
from lilbee.cli.tui.screens.model_picker import (
    BROWSE_CATALOG_REF,
    ModelPickerModal,
)
from lilbee.cli.tui.screens.settings import SettingsScreen
from lilbee.cli.tui.screens.settings_engines import ENGINES_PANE_ID, TABLE_ID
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

    def on_mount(self) -> None:
        self.push_screen(
            ModelPickerModal(scope="chat", options=list(self.options)),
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


async def test_a_row_with_no_saved_engine_says_default() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = await _open(app, pilot)
        first, second, browse = _rows(modal)
        assert "Gemma" in first and "engine:  ■ llama.cpp  (default)" in first
        assert "Other" in second and "engine:  ■ llama.cpp  (default)" in second
        assert "engine:" not in browse


async def test_a_saved_engine_other_than_the_default_says_your_pick() -> None:
    cfg.engine_choices = json.dumps({GGUF_REF: "openvino"})
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        first = _rows(await _open(app, pilot))[0]
        assert "engine:  ■ openvino  (your pick)" in first
        assert "(default)" not in first


async def test_a_saved_engine_equal_to_the_default_says_default() -> None:
    cfg.engine_choices = json.dumps({GGUF_REF: "llama.cpp"})
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        first = _rows(await _open(app, pilot))[0]
        assert "engine:  ■ llama.cpp  (default)" in first


async def test_a_saved_engine_of_a_model_with_no_default_says_your_pick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(choice.ADAPTERS, EngineName.MLX)
    monkeypatch.setattr(_Openvino, "formats", frozenset({"gguf", "mlx"}))
    cfg.engine_choices = json.dumps({MLX_REF: "openvino"})
    _PickerApp.options = [ModelOption("Gemma", MLX_REF)]
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        assert "engine:  ■ openvino  (your pick)" in _rows(await _open(app, pilot))[0]


async def test_a_preferred_engine_is_a_choice_so_it_shows_with_no_word() -> None:
    cfg.preferred_engine = EngineSetting.OPENVINO
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        first = _rows(await _open(app, pilot))[0]
        assert "engine:  ■ openvino" in first
        assert "(default)" not in first and "(your pick)" not in first


@pytest.mark.parametrize(
    ("preferred", "words"),
    [(EngineSetting.AUTO, "  (default)"), (EngineSetting.OPENVINO, "")],
    ids=["no-preference", "preferred-openvino"],
)
async def test_an_engine_lilbee_uses_instead_of_the_saved_one_is_not_your_pick(
    preferred: EngineSetting, words: str
) -> None:
    cfg.preferred_engine = preferred
    cfg.engine_choices = json.dumps({GGUF_REF: "ik_llama"})
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        first = _rows(await _open(app, pilot))[0]
        assert f"engine:  ■ llama.cpp{words}" in first
        assert "(your pick)" not in first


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


async def test_a_remote_model_shows_no_engine_and_is_used_at_once() -> None:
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
        assert "Enter use" in hint and "e or ctrl+l change engine" in hint
        assert hint_widget.region.height == 1
        assert len(hint) <= hint_widget.content_region.width


@pytest.mark.parametrize("saved", [None, {GGUF_REF: "openvino"}], ids=["unsaved", "saved"])
async def test_enter_uses_the_model_and_never_asks_for_an_engine(
    saved: dict[str, str] | None,
) -> None:
    cfg.engine_choices = json.dumps(saved) if saved else None
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _open(app, pilot)
        with mock.patch("lilbee.cli.tui.screens.model_picker.choose_for_model") as save:
            await pilot.press("enter")
            assert await wait_until(pilot, lambda: app.results == [GGUF_REF])
        assert not isinstance(app.screen, EnginePickerModal)
        save.assert_not_called()
        assert _stored() == (saved or {})


class _BarApp(LilbeeAppHost):
    """The model bar alone: a chat pick saves the role with no chat screen to reload."""

    def compose(self) -> ComposeResult:
        yield ModelBar()


async def test_enter_in_the_model_bar_saves_the_chat_model_and_no_engine() -> None:
    """A chat model picked with Enter lands in the settings and the role; no engine is saved."""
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
        assert await wait_until(pilot, lambda: cfg.chat_model == OTHER_REF)
        assert not isinstance(app.screen, ModelPickerModal | EnginePickerModal)
        saved = settings.load(cfg.data_root)
        assert saved["chat_model"] == OTHER_REF
        assert "engine_choices" not in saved
        chat = next(view for view in engine_service.roles() if view.role is WorkerRole.CHAT)
        assert (chat.model, chat.engine) == (OTHER_REF, "llama.cpp")


async def test_escape_in_the_engine_step_returns_to_the_model_list_and_changes_nothing() -> None:
    app = _PickerApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _open(app, pilot)
        await pilot.press("ctrl+l")
        await _engine_step(app, pilot)
        await pilot.press("escape")
        await _back_on_list(app, pilot)
        assert app.results == []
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


def _engine_tasks(app: LilbeeAppHost) -> list[Any]:
    queue = app.task_bar.queue
    return [t for t in [*queue.active_tasks, *queue.history] if t.task_type == "engine"]


async def _open_engines(app: _SettingsApp, pilot) -> None:
    screen = app.screen
    assert isinstance(screen, SettingsScreen)
    screen.query_one("#settings-tabs", TabbedContent).active = ENGINES_PANE_ID
    table = screen.query_one(f"#{TABLE_ID}", DataTable)
    assert await wait_until(pilot, lambda: table.row_count == 1)


async def test_the_engines_tab_holds_no_checkbox(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [EngineRow("llama.cpp", EngineState.BUNDLED, backend="metal")]
    monkeypatch.setattr(engine_service, "engine_rows", lambda *_a, **_k: list(rows))
    app = _SettingsApp()
    async with app.run_test(size=(140, 50)) as pilot:
        await _open_engines(app, pilot)
        assert not app.screen.query(f"#{ENGINES_PANE_ID} Checkbox")
        assert app.screen.query_one(f"#{TABLE_ID}", DataTable).row_count == 1
