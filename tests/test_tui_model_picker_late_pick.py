"""A pick that waits on an engine download loses to a newer pick of its role."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any
from unittest import mock

import pytest
from textual.app import ComposeResult

from lilbee.app import engine_service
from lilbee.app.settings import SettingsUpdateResult
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.pick_order import PickOrder
from lilbee.cli.tui.screens import model_picker
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.cli.tui.screens.engine_picker import EnginePickerModal
from lilbee.cli.tui.screens.model_picker import ModelPickerModal
from lilbee.cli.tui.screens.settings import SettingsScreen
from lilbee.cli.tui.task_queue import TaskStatus
from lilbee.cli.tui.widgets import model_pick
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.cli.tui.widgets.model_bar import ModelOption, ModelPickerButton, RoleRow
from lilbee.cli.tui.widgets.model_list import ModelList
from lilbee.core.config import cfg
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.test_tui_model_picker_engine import (  # noqa: F401 - _engines is the autouse fixture
    GGUF_REF,
    OTHER_REF,
    _engine_tasks,
    _engines,
    _SettingsApp,
    _toasts,
)

THIRD_REF = "org/third/third.gguf"
OPTIONS = [
    ModelOption("Gemma", GGUF_REF),
    ModelOption("Other", OTHER_REF),
    ModelOption("Third", THIRD_REF),
]
SKIPPED = msg.MODEL_PICKER_LATE_PICK_SKIPPED.format(model=OTHER_REF)
OPENVINO = engine_service.EngineOption(
    "openvino", installed=False, backend="cpu", download_bytes=180_000_000
)


class _BarApp(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield ModelPickerButton(scope="chat", button_id="late-bar")


class _VisionBarApp(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield ModelPickerButton(scope="vision", button_id="late-bar")


def _store(values: dict[str, Any], **_: Any) -> SettingsUpdateResult:
    """A stand-in for the config write under the real model write: cfg takes the values."""
    for key, value in values.items():
        setattr(cfg, key, value)
    return SettingsUpdateResult(updated=list(values), reindex_required=False)


@pytest.fixture(autouse=True)
def _write_to_cfg() -> Iterator[None]:
    with (
        mock.patch("lilbee.cli.tui.app.apply_settings_update", _store),
        mock.patch("lilbee.cli.tui.widgets.model_pick.get_services"),
    ):
        yield


class _Downloads:
    """openvino is missing for the models of *refs* until an install of it ends.

    Each install waits on its own gate, in the order the installs start.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *refs: str) -> None:
        self.gates = [threading.Event(), threading.Event()]
        self.started = 0
        self.installed = False
        monkeypatch.setattr(
            engine_service,
            "engine_to_install",
            lambda ref, _role, declared=None: (
                OPENVINO if ref in refs and not self.installed else None
            ),
        )
        monkeypatch.setattr(engine_service, "install", self._install)

    def _install(self, _name: str, **_kw: Any) -> engine_service.InstalledBuild:
        gate = self.gates[self.started]
        self.started += 1
        assert gate.wait(30)
        self.installed = True
        return engine_service.InstalledBuild("openvino", "1", "cpu")


def _no_picker(app: LilbeeAppHost) -> bool:
    return not any(isinstance(s, ModelPickerModal | EnginePickerModal) for s in app.screen_stack)


async def _search_and_pick(app: LilbeeAppHost, pilot, word: str) -> None:
    """Type *word* into the open picker and press Enter on its match."""
    assert await wait_until(pilot, lambda: isinstance(app.screen, ModelPickerModal))
    modal = app.screen
    assert await wait_until(pilot, lambda: bool(modal.query("#picker-list")))
    ml = modal.query_one("#picker-list", ModelList)
    assert await wait_until(pilot, lambda: ml.option_count > 0)
    await pilot.press(*word)

    def matched() -> bool:
        row = ml.highlighted_row()
        return row is not None and word in row.ref

    assert await wait_until(pilot, matched)
    await pilot.press("enter")


async def _confirm_the_download(app: LilbeeAppHost, pilot) -> None:
    assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
    await pilot.press("y")


async def _open_bar_picker(app: LilbeeAppHost, pilot) -> None:
    await pilot.pause()
    bar = app.query_one("#late-bar", ModelPickerButton)
    bar.set_options(list(OPTIONS))
    bar.open_picker()


async def _open_settings_picker(app: LilbeeAppHost, pilot) -> None:
    assert await wait_until(pilot, lambda: isinstance(app.screen, SettingsScreen))
    screen = app.screen
    assert isinstance(screen, SettingsScreen)
    screen._push_model_picker("chat_model", "chat", list(OPTIONS))


CALLERS = [
    pytest.param(_BarApp, _open_bar_picker, id="model-bar"),
    pytest.param(_SettingsApp, _open_settings_picker, id="settings"),
]


async def _start_the_download(app: LilbeeAppHost, pilot, open_picker: Any, word: str) -> None:
    """Pick the model of *word* and confirm the engine download it needs."""
    await open_picker(app, pilot)
    await _search_and_pick(app, pilot, word)
    await _confirm_the_download(app, pilot)


@pytest.mark.parametrize(("app_type", "open_picker"), CALLERS)
async def test_enter_asks_to_download_the_missing_engine_and_the_role_follows_the_install(
    monkeypatch: pytest.MonkeyPatch, app_type: Any, open_picker: Any
) -> None:
    cfg.chat_model = GGUF_REF
    downloads = _Downloads(monkeypatch, OTHER_REF)
    app = app_type()
    async with app.run_test(size=(140, 50)) as pilot:
        await open_picker(app, pilot)
        await _search_and_pick(app, pilot, "oth")
        assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
        assert _no_picker(app)
        assert "openvino" in str(app.screen.query_one("#confirm-message").render())
        await pilot.press("y")
        assert await wait_until(pilot, lambda: len(_engine_tasks(app)) == 1)
        assert cfg.chat_model == GGUF_REF
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: cfg.chat_model == OTHER_REF)


async def test_a_declined_download_keeps_the_role(monkeypatch: pytest.MonkeyPatch) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF)
    app = _BarApp()
    async with app.run_test(size=(140, 50)) as pilot:
        await _open_bar_picker(app, pilot)
        await _search_and_pick(app, pilot, "oth")
        assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
        await pilot.press("n")
        assert await wait_until(pilot, lambda: not isinstance(app.screen, ConfirmDialog))
        await pilot.pause()
        assert downloads.started == 0
        assert cfg.chat_model == GGUF_REF


async def test_a_failed_engine_install_leaves_the_role_and_fails_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Downloads(monkeypatch, OTHER_REF)

    def install(_name: str, **_kw: Any) -> None:
        raise engine_service.EngineInstallRefusedError("No pack of openvino is published yet.")

    monkeypatch.setattr(engine_service, "install", install)
    app = _BarApp()
    async with app.run_test(size=(140, 50)) as pilot:
        await _start_the_download(app, pilot, _open_bar_picker, "oth")
        assert await wait_until(
            pilot, lambda: any(t.status is TaskStatus.FAILED for t in _engine_tasks(app))
        )
        assert _engine_tasks(app)[0].detail.startswith("No pack of openvino is published yet.")
        await pilot.pause()
        assert cfg.chat_model == GGUF_REF


@pytest.mark.parametrize(("app_type", "open_picker"), CALLERS)
async def test_a_late_pick_does_not_undo_a_newer_pick(
    monkeypatch: pytest.MonkeyPatch, app_type: Any, open_picker: Any
) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF)
    app = app_type()
    async with app.run_test(size=(140, 50)) as pilot:
        await _start_the_download(app, pilot, open_picker, "oth")
        assert await wait_until(pilot, lambda: len(_engine_tasks(app)) == 1)
        await open_picker(app, pilot)
        await _search_and_pick(app, pilot, "thi")
        assert await wait_until(pilot, lambda: cfg.chat_model == THIRD_REF)
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: SKIPPED in _toasts())
        assert cfg.chat_model == THIRD_REF


@pytest.mark.parametrize(("app_type", "open_picker"), CALLERS)
async def test_a_late_pick_loses_to_a_pick_of_the_model_the_role_holds(
    monkeypatch: pytest.MonkeyPatch, app_type: Any, open_picker: Any
) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF)
    app = app_type()
    async with app.run_test(size=(140, 50)) as pilot:
        await _start_the_download(app, pilot, open_picker, "oth")
        assert await wait_until(pilot, lambda: len(_engine_tasks(app)) == 1)
        await open_picker(app, pilot)
        await _search_and_pick(app, pilot, "fil")
        assert await wait_until(pilot, lambda: _no_picker(app))
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: SKIPPED in _toasts())
        assert cfg.chat_model == GGUF_REF


@pytest.mark.parametrize(("app_type", "open_picker"), CALLERS)
async def test_the_newer_of_two_late_picks_wins(
    monkeypatch: pytest.MonkeyPatch, app_type: Any, open_picker: Any
) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF, THIRD_REF)
    app = app_type()
    async with app.run_test(size=(140, 50)) as pilot:
        await _start_the_download(app, pilot, open_picker, "oth")
        await _start_the_download(app, pilot, open_picker, "thi")
        assert await wait_until(pilot, lambda: downloads.started >= 1)
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: SKIPPED in _toasts())
        assert cfg.chat_model == GGUF_REF
        downloads.gates[1].set()
        assert await wait_until(pilot, lambda: cfg.chat_model == THIRD_REF)
        assert msg.MODEL_PICKER_LATE_PICK_SKIPPED.format(model=THIRD_REF) not in _toasts()


async def _a_model_write_beats_the_late_pick(
    monkeypatch: pytest.MonkeyPatch, app: LilbeeAppHost, key: str, write: Any, written: str
) -> None:
    """Pick a model whose engine installs, run *write*, then let the install end."""
    setattr(cfg, key, GGUF_REF)
    downloads = _Downloads(monkeypatch, OTHER_REF)
    async with app.run_test(size=(140, 50)) as pilot:
        await _start_the_download(app, pilot, _open_bar_picker, "oth")
        assert await wait_until(pilot, lambda: len(_engine_tasks(app)) == 1)
        write(app)
        assert await wait_until(pilot, lambda: getattr(cfg, key) == written)
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: SKIPPED in _toasts())
        assert getattr(cfg, key) == written


async def test_a_late_pick_loses_to_a_model_command_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def write(app: LilbeeAppHost) -> None:
        ChatScreen._cmd_model(mock.Mock(app=app), THIRD_REF)

    await _a_model_write_beats_the_late_pick(monkeypatch, _BarApp(), "chat_model", write, THIRD_REF)


async def test_a_late_pick_loses_to_a_catalog_use_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def write(app: LilbeeAppHost) -> None:
        CatalogScreen._activate(mock.Mock(app=app), "chat_model", THIRD_REF, "Using Third")

    await _a_model_write_beats_the_late_pick(monkeypatch, _BarApp(), "chat_model", write, THIRD_REF)


async def test_a_late_pick_loses_to_the_turn_off_pill_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def write(app: LilbeeAppHost) -> None:
        RoleRow.on_click(mock.Mock(app=app, _key="vision_model"), mock.Mock())

    await _a_model_write_beats_the_late_pick(
        monkeypatch, _VisionBarApp(), "vision_model", write, ""
    )


def _app_with_picks() -> tuple[mock.Mock, PickOrder]:
    app = mock.Mock()
    app.model_picks = PickOrder()
    return app, app.model_picks


def _picker_on(app: mock.Mock, scope: str) -> mock.Mock:
    """A stand-in for a picker of *scope*."""
    return mock.Mock(app=app, _scope=scope)


def test_the_late_pick_runs_while_it_is_the_newest_pick_of_the_role() -> None:
    (app, picks), then = _app_with_picks(), mock.Mock()
    number = picks.take("chat_model", OTHER_REF)
    picks.take("embedding_model", THIRD_REF)
    model_pick._run_if_newest(app, "chat_model", number, OTHER_REF, then)
    then.assert_called_once_with()
    app.notify.assert_not_called()


def test_a_direct_pick_records_its_model_for_the_role() -> None:
    (app, picks), then = _app_with_picks(), mock.Mock()
    number = picks.take("chat_model", OTHER_REF)
    picker = _picker_on(app, "chat")
    ModelPickerModal._pick_now(picker, OTHER_REF)
    picker.dismiss.assert_called_once_with(OTHER_REF)
    model_pick._run_if_newest(app, "chat_model", number, OTHER_REF, then)
    then.assert_not_called()
    app.notify.assert_not_called()


def test_a_direct_pick_in_another_role_takes_the_number_of_that_role() -> None:
    app, picks = _app_with_picks()
    number = picks.take("embedding_model", OTHER_REF)
    ModelPickerModal._pick_now(_picker_on(app, "embed"), THIRD_REF)
    assert not picks.is_newest("embedding_model", number)
    assert picks.newest_ref("embedding_model") == THIRD_REF


def test_browse_catalog_does_not_invalidate_a_pending_late_pick() -> None:
    (app, picks), then = _app_with_picks(), mock.Mock()
    number = picks.take("chat_model", OTHER_REF)
    picker = _picker_on(app, "chat")
    ModelPickerModal._pick_now(picker, model_picker.BROWSE_CATALOG_REF)
    picker.dismiss.assert_called_once_with(model_picker.BROWSE_CATALOG_REF)
    model_pick._run_if_newest(app, "chat_model", number, OTHER_REF, then)
    then.assert_called_once_with()
    app.notify.assert_not_called()


def test_a_settings_change_records_its_model_for_the_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (app, picks), then = _app_with_picks(), mock.Mock()
    number = picks.take("chat_model", OTHER_REF)
    monkeypatch.setattr(cfg, "chat_model", THIRD_REF)
    LilbeeApp.publish_settings(app, ["chat_model"])
    assert picks.newest_ref("chat_model") == THIRD_REF
    monkeypatch.setattr(cfg, "chat_model", OTHER_REF)
    LilbeeApp.publish_settings(app, ["chat_model"])
    model_pick._run_if_newest(app, "chat_model", number, OTHER_REF, then)
    then.assert_not_called()
    app.notify.assert_not_called()


def test_the_late_pick_says_nothing_when_the_newer_pick_is_the_same_model() -> None:
    (app, picks), then = _app_with_picks(), mock.Mock()
    number = picks.take("chat_model", OTHER_REF)
    picks.take("chat_model", OTHER_REF)
    model_pick._run_if_newest(app, "chat_model", number, OTHER_REF, then)
    then.assert_not_called()
    app.notify.assert_not_called()
