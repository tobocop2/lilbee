"""The newest pick of the user wins over a pick that waits on an engine download."""

from __future__ import annotations

import threading
from collections.abc import Awaitable, Callable, Iterator
from typing import Any
from unittest import mock

import pytest
from textual.app import ComposeResult

from lilbee.app import engine_service
from lilbee.app.settings import SettingsUpdateResult
from lilbee.catalog.types import ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.commands import LilbeeCommandProvider
from lilbee.cli.tui.pick_order import PickOrder, Turn
from lilbee.cli.tui.screens import catalog as catalog_screen
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.cli.tui.screens.engine_picker import EnginePickerModal
from lilbee.cli.tui.screens.model_picker import ModelPickerModal
from lilbee.cli.tui.screens.settings import SettingsScreen
from lilbee.cli.tui.task_queue import TaskStatus
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.cli.tui.widgets.model_bar import ModelOption, ModelPickerButton, RoleRow
from lilbee.cli.tui.widgets.model_list import ModelList
from lilbee.core.config import cfg
from lilbee.providers.roles import WorkerRole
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
WORDS = {"oth": OTHER_REF, "thi": THIRD_REF, "fil": GGUF_REF}
OPENVINO = engine_service.EngineOption(
    "openvino", installed=False, backend="cpu", download_bytes=180_000_000
)


def _skipped(ref: str) -> str:
    return msg.MODEL_PICKER_LATE_PICK_SKIPPED.format(model=ref)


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
def services() -> Iterator[mock.MagicMock]:
    cfg.worker_pool_eager_start = False
    with (
        mock.patch("lilbee.cli.tui.app.apply_settings_update", _store),
        mock.patch("lilbee.cli.tui.widgets.model_pick.get_services") as get_services,
    ):
        yield get_services


class _Downloads:
    """openvino is missing for the models of *refs* until an install of it ends.

    Each install waits on its own gate, in the order the installs start, and the
    install number *failing* refuses.
    """

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, *refs: str, failing: int | None = None
    ) -> None:
        self.gates = [threading.Event() for _ in range(3)]
        self.started = 0
        self.failing = failing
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
        number = self.started
        self.started += 1
        assert self.gates[number].wait(30)
        if number == self.failing:
            raise engine_service.EngineInstallRefusedError("No pack of openvino is published.")
        self.installed = True
        return engine_service.InstalledBuild("openvino", "1", "cpu")


def _no_picker(app: LilbeeAppHost) -> bool:
    return not any(isinstance(s, ModelPickerModal | EnginePickerModal) for s in app.screen_stack)


def _failed_tasks(app: LilbeeAppHost) -> list[Any]:
    return [t for t in _engine_tasks(app) if t.status is TaskStatus.FAILED]


def _done_tasks(app: LilbeeAppHost) -> list[Any]:
    return [t for t in _engine_tasks(app) if t.status is TaskStatus.DONE]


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


Pick = Callable[[LilbeeAppHost, Any, str, str], Awaitable[None]]


async def _bar_pick(app: LilbeeAppHost, pilot, key: str, word: str) -> None:
    await pilot.pause()
    bar = app.query_one("#late-bar", ModelPickerButton)
    bar.set_options(list(OPTIONS))
    bar.open_picker()
    await _search_and_pick(app, pilot, word)


async def _settings_pick(app: LilbeeAppHost, pilot, key: str, word: str) -> None:
    assert await wait_until(pilot, lambda: isinstance(app.screen, SettingsScreen))
    screen = app.screen
    assert isinstance(screen, SettingsScreen)
    screen._push_model_picker(key, "vision" if key == "vision_model" else "chat", list(OPTIONS))
    await _search_and_pick(app, pilot, word)


def _catalog_model(key: str, word: str) -> mock.Mock:
    task = ModelTask.VISION if key == "vision_model" else ModelTask.CHAT
    return mock.Mock(task=task, pull_ref=WORDS[word], display_name=word)


async def _use_installed_pick(app: LilbeeAppHost, pilot, key: str, word: str) -> None:
    catalog_screen._use_installed(app, _catalog_model(key, word))


async def _activate_pick(app: LilbeeAppHost, pilot, key: str, word: str) -> None:
    CatalogScreen._activate(mock.Mock(app=app), key, WORDS[word], f"Using {word}")


def _caller(app_type: Any, pick: Pick, name: str) -> Any:
    return pytest.param(app_type, pick, id=name)


CHAT_CALLERS = [
    _caller(_BarApp, _bar_pick, "model-bar"),
    _caller(_SettingsApp, _settings_pick, "settings"),
    _caller(_BarApp, _use_installed_pick, "catalog-use-installed"),
    _caller(_BarApp, _activate_pick, "catalog-activate"),
]
# The vision role reloads its worker, so these callers also show a rollback.
VISION_CALLERS = [
    _caller(_VisionBarApp, _bar_pick, "model-bar"),
    _caller(_SettingsApp, _settings_pick, "settings"),
    _caller(_BarApp, _use_installed_pick, "catalog-use-installed"),
]


async def _confirm(app: LilbeeAppHost, pilot, key: str = "y") -> None:
    assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
    await pilot.press(key)
    assert await wait_until(pilot, lambda: not isinstance(app.screen, ConfirmDialog))


async def _pick_and_download(
    app: LilbeeAppHost, pilot, pick: Pick, word: str, key: str = "chat_model"
) -> None:
    """Pick the model of *word* and confirm the engine download it needs."""
    await pick(app, pilot, key, word)
    await _confirm(app, pilot)


@pytest.mark.parametrize(("app_type", "pick"), CHAT_CALLERS)
async def test_the_role_follows_the_install_of_the_missing_engine(
    monkeypatch: pytest.MonkeyPatch, app_type: Any, pick: Pick
) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF)
    app = app_type()
    async with app.run_test(size=(140, 50)) as pilot:
        await pick(app, pilot, "chat_model", "oth")
        assert await wait_until(pilot, lambda: bool(app.screen.query("#confirm-message")))
        assert isinstance(app.screen, ConfirmDialog)
        assert _no_picker(app)
        assert "openvino" in str(app.screen.query_one("#confirm-message").render())
        await pilot.press("y")
        assert await wait_until(pilot, lambda: len(_engine_tasks(app)) == 1)
        assert cfg.chat_model == GGUF_REF
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: cfg.chat_model == OTHER_REF)


@pytest.mark.parametrize("answer", ["n", "escape"])
async def test_a_declined_download_keeps_the_role(
    monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF)
    app = _BarApp()
    async with app.run_test(size=(140, 50)) as pilot:
        await _bar_pick(app, pilot, "chat_model", "oth")
        await _confirm(app, pilot, answer)
        await pilot.pause()
        assert downloads.started == 0
        assert cfg.chat_model == GGUF_REF


async def test_a_failed_engine_install_leaves_the_role_and_fails_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF, failing=0)
    app = _BarApp()
    async with app.run_test(size=(140, 50)) as pilot:
        await _pick_and_download(app, pilot, _bar_pick, "oth")
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: bool(_failed_tasks(app)))
        assert _failed_tasks(app)[0].detail.endswith(msg.ENGINE_PICK_NOT_SAVED)
        await pilot.pause()
        assert cfg.chat_model == GGUF_REF


@pytest.mark.parametrize(("app_type", "pick"), CHAT_CALLERS)
async def test_a_late_pick_does_not_undo_a_newer_pick(
    monkeypatch: pytest.MonkeyPatch, app_type: Any, pick: Pick
) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF)
    app = app_type()
    async with app.run_test(size=(140, 50)) as pilot:
        await _pick_and_download(app, pilot, pick, "oth")
        await pick(app, pilot, "chat_model", "thi")
        assert await wait_until(pilot, lambda: cfg.chat_model == THIRD_REF)
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: _skipped(OTHER_REF) in _toasts())
        assert cfg.chat_model == THIRD_REF


@pytest.mark.parametrize(("app_type", "pick"), CHAT_CALLERS)
async def test_a_late_pick_loses_to_a_pick_of_the_model_the_role_holds(
    monkeypatch: pytest.MonkeyPatch, app_type: Any, pick: Pick
) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF)
    app = app_type()
    async with app.run_test(size=(140, 50)) as pilot:
        await _pick_and_download(app, pilot, pick, "oth")
        await pick(app, pilot, "chat_model", "fil")
        assert await wait_until(pilot, lambda: _no_picker(app))
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: _skipped(OTHER_REF) in _toasts())
        assert cfg.chat_model == GGUF_REF


@pytest.mark.parametrize(("app_type", "pick"), CHAT_CALLERS)
async def test_two_waiting_picks_apply_in_the_order_the_user_made_them(
    monkeypatch: pytest.MonkeyPatch, app_type: Any, pick: Pick
) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF, THIRD_REF)
    app = app_type()
    async with app.run_test(size=(140, 50)) as pilot:
        await _pick_and_download(app, pilot, pick, "oth")
        await _pick_and_download(app, pilot, pick, "thi")
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: cfg.chat_model == OTHER_REF)
        downloads.gates[1].set()
        assert await wait_until(pilot, lambda: cfg.chat_model == THIRD_REF)
        assert _skipped(OTHER_REF) not in _toasts()


@pytest.mark.parametrize(("app_type", "pick"), CHAT_CALLERS)
@pytest.mark.parametrize("answer", ["n", "escape"])
@pytest.mark.parametrize("second", ["oth", "thi"], ids=["same-model", "another-model"])
async def test_a_declined_second_pick_leaves_the_first_one_waiting(
    monkeypatch: pytest.MonkeyPatch, app_type: Any, pick: Pick, answer: str, second: str
) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF, THIRD_REF)
    app = app_type()
    async with app.run_test(size=(140, 50)) as pilot:
        await _pick_and_download(app, pilot, pick, "oth")
        await pick(app, pilot, "chat_model", second)
        await _confirm(app, pilot, answer)
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: cfg.chat_model == OTHER_REF)
        assert _skipped(OTHER_REF) not in _toasts()


@pytest.mark.parametrize(("app_type", "pick"), CHAT_CALLERS)
@pytest.mark.parametrize("second", ["oth", "thi"], ids=["same-model", "another-model"])
async def test_a_failed_second_install_leaves_the_first_pick(
    monkeypatch: pytest.MonkeyPatch, app_type: Any, pick: Pick, second: str
) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF, THIRD_REF, failing=1)
    app = app_type()
    async with app.run_test(size=(140, 50)) as pilot:
        await _pick_and_download(app, pilot, pick, "oth")
        await _pick_and_download(app, pilot, pick, second)
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: cfg.chat_model == OTHER_REF)
        downloads.gates[1].set()
        assert await wait_until(pilot, lambda: bool(_failed_tasks(app)))
        await pilot.pause()
        assert cfg.chat_model == OTHER_REF


async def test_a_pick_made_again_after_the_install_is_written_once_and_says_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF)
    writes: list[dict[str, Any]] = []

    def store(values: dict[str, Any], **kwargs: Any) -> SettingsUpdateResult:
        writes.append(values)
        return _store(values, **kwargs)

    app = _BarApp()
    async with app.run_test(size=(140, 50)) as pilot:
        with mock.patch("lilbee.cli.tui.app.apply_settings_update", store):
            await _pick_and_download(app, pilot, _bar_pick, "oth")
            downloads.installed = True
            await _bar_pick(app, pilot, "chat_model", "oth")
            assert await wait_until(pilot, lambda: cfg.chat_model == OTHER_REF)
            downloads.gates[0].set()
            assert await wait_until(pilot, lambda: bool(_done_tasks(app)))
            await pilot.pause()
        assert writes == [{"chat_model": OTHER_REF}]
        assert _skipped(OTHER_REF) not in _toasts()


def _downloaded(ref: str) -> mock.Mock:
    return mock.Mock(task=ModelTask.VISION, pull_ref=ref, display_name="Third")


@pytest.mark.parametrize(("app_type", "pick"), VISION_CALLERS)
async def test_a_finished_download_does_not_drop_the_waiting_pick(
    monkeypatch: pytest.MonkeyPatch, app_type: Any, pick: Pick
) -> None:
    cfg.vision_model = ""
    downloads = _Downloads(monkeypatch, OTHER_REF)
    app = app_type()
    async with app.run_test(size=(140, 50)) as pilot:
        await _pick_and_download(app, pilot, pick, "oth", "vision_model")
        app.task_bar._adopt_download(_downloaded(THIRD_REF))
        assert await wait_until(pilot, lambda: cfg.vision_model == THIRD_REF)
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: cfg.vision_model == OTHER_REF)
        assert _skipped(OTHER_REF) not in _toasts()


async def test_a_downloaded_model_waits_for_its_engine_and_fills_the_empty_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg.vision_model = ""
    downloads = _Downloads(monkeypatch, THIRD_REF)
    app = _VisionBarApp()
    async with app.run_test(size=(140, 50)) as pilot:
        app.task_bar._adopt_download(_downloaded(THIRD_REF))
        await _confirm(app, pilot)
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: cfg.vision_model == THIRD_REF)


async def test_a_downloaded_model_never_beats_a_pick_made_while_its_engine_installs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg.vision_model = ""
    downloads = _Downloads(monkeypatch, THIRD_REF)
    app = _VisionBarApp()
    async with app.run_test(size=(140, 50)) as pilot:
        app.task_bar._adopt_download(_downloaded(THIRD_REF))
        await _confirm(app, pilot)
        await _bar_pick(app, pilot, "vision_model", "fil")
        assert await wait_until(pilot, lambda: cfg.vision_model == GGUF_REF)
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: bool(_done_tasks(app)))
        await pilot.pause()
        assert cfg.vision_model == GGUF_REF
        assert _skipped(THIRD_REF) not in _toasts()


async def test_the_pick_after_an_install_reloads_the_worker_and_reports_done(
    monkeypatch: pytest.MonkeyPatch, services: mock.MagicMock
) -> None:
    cfg.vision_model = GGUF_REF
    downloads = _Downloads(monkeypatch, OTHER_REF)
    app = _BarApp()
    reload_role = services.return_value.reload_role
    async with app.run_test(size=(140, 50)) as pilot:
        await _pick_and_download(app, pilot, _use_installed_pick, "oth", "vision_model")
        reload_role.assert_not_called()
        downloads.gates[0].set()
        done = msg.CATALOG_USING_INSTALLED.format(name="oth")
        assert await wait_until(pilot, lambda: done in _toasts())
        reload_role.assert_called_once_with(WorkerRole.VISION, wait=True)
        assert cfg.vision_model == OTHER_REF


def _slash_model(app: LilbeeAppHost, screen: ChatScreen, ref: str) -> None:
    screen._cmd_model(ref)


def _palette(app: LilbeeAppHost, screen: ChatScreen, ref: str) -> None:
    LilbeeCommandProvider(app.screen, match_style=None)._set_model("chat_model", ref)


def _resume(app: LilbeeAppHost, screen: ChatScreen, ref: str) -> None:
    with mock.patch("lilbee.cli.tui.screens.chat.get_services"):
        screen._restore_session_model(ref)


def _other_process(app: LilbeeAppHost, screen: ChatScreen, ref: str) -> None:
    cfg.chat_model = ref
    app._show_taken_settings(SettingsUpdateResult(updated=["chat_model"], reindex_required=False))


async def _chat_screen(app: LilbeeAppHost, pilot) -> ChatScreen:
    await pilot.pause()
    screen = ChatScreen()
    await app.push_screen(screen)
    await pilot.pause()
    return screen


@pytest.mark.parametrize(
    "write",
    [_slash_model, _palette, _resume, _other_process],
    ids=["model-command", "palette", "session-resume", "another-process"],
)
async def test_a_late_pick_loses_to_a_newer_model_from_the_chat_screen(
    monkeypatch: pytest.MonkeyPatch, write: Callable[[LilbeeAppHost, ChatScreen, str], None]
) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF)
    # The reload of the chat worker builds a real fleet.
    monkeypatch.setattr(ChatScreen, "apply_model_change", lambda _screen: None)
    app = LilbeeAppHost()
    async with app.run_test(size=(140, 50)) as pilot:
        screen = await _chat_screen(app, pilot)
        _slash_model(app, screen, OTHER_REF)
        await _confirm(app, pilot)
        write(app, screen, THIRD_REF)
        assert await wait_until(pilot, lambda: cfg.chat_model == THIRD_REF)
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: _skipped(OTHER_REF) in _toasts())
        assert cfg.chat_model == THIRD_REF


@pytest.mark.parametrize("write", [_slash_model, _palette], ids=["model-command", "palette"])
async def test_a_late_model_command_does_not_overwrite_a_newer_pick(
    monkeypatch: pytest.MonkeyPatch, write: Callable[[LilbeeAppHost, ChatScreen, str], None]
) -> None:
    downloads = _Downloads(monkeypatch, OTHER_REF)
    app = LilbeeAppHost()
    async with app.run_test(size=(140, 50)) as pilot:
        screen = await _chat_screen(app, pilot)
        write(app, screen, OTHER_REF)
        await _confirm(app, pilot)
        CatalogScreen._activate(mock.Mock(app=app), "chat_model", THIRD_REF, "Using thi")
        assert await wait_until(pilot, lambda: cfg.chat_model == THIRD_REF)
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: _skipped(OTHER_REF) in _toasts())
        assert cfg.chat_model == THIRD_REF


async def test_a_late_pick_loses_to_a_set_command_that_turns_the_role_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg.vision_model = GGUF_REF
    downloads = _Downloads(monkeypatch, OTHER_REF)
    app = LilbeeAppHost()
    async with app.run_test(size=(140, 50)) as pilot:
        screen = await _chat_screen(app, pilot)
        CatalogScreen._activate(mock.Mock(app=app), "vision_model", OTHER_REF, "Using oth")
        await _confirm(app, pilot)
        screen._cmd_set("vision_model none")
        assert await wait_until(pilot, lambda: cfg.vision_model == "")
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: _skipped(OTHER_REF) in _toasts())
        assert cfg.vision_model == ""


async def test_a_late_pick_loses_to_the_turn_off_pill_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg.vision_model = GGUF_REF
    downloads = _Downloads(monkeypatch, OTHER_REF)
    app = _VisionBarApp()
    async with app.run_test(size=(140, 50)) as pilot:
        await _pick_and_download(app, pilot, _bar_pick, "oth", "vision_model")
        RoleRow.on_click(mock.Mock(app=app, _key="vision_model"), mock.Mock())
        assert await wait_until(pilot, lambda: cfg.vision_model == "")
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: _skipped(OTHER_REF) in _toasts())
        assert cfg.vision_model == ""


@pytest.mark.parametrize("answer", ["y", "n"])
async def test_the_rebuild_question_of_a_late_embedder_pick_checks_again(
    monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    monkeypatch.setattr("lilbee.cli.tui.widgets.model_pick.index_has_chunks", lambda: True)
    monkeypatch.setattr(
        "lilbee.cli.tui.widgets.model_pick.embed_pick_needs_rebuild", lambda _ref: True
    )
    cfg.embedding_model = GGUF_REF
    app = _BarApp()
    async with app.run_test(size=(140, 50)) as pilot:
        CatalogScreen._activate(mock.Mock(app=app), "embedding_model", OTHER_REF, "Using oth")
        assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
        app.model_picks.set_at_once("embedding_model")
        await pilot.press(answer)
        assert await wait_until(pilot, lambda: not isinstance(app.screen, ConfirmDialog))
        await pilot.pause()
        assert cfg.embedding_model == GGUF_REF
        assert (_skipped(OTHER_REF) in _toasts()) is (answer == "y")


async def test_a_late_pick_says_nothing_when_the_role_holds_another_spelling_of_its_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    downloads = _Downloads(monkeypatch, f"{OTHER_REF}#gguf")
    app = _BarApp()
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        CatalogScreen._activate(mock.Mock(app=app), "chat_model", f"{OTHER_REF}#gguf", "Using oth")
        await _confirm(app, pilot)
        await _bar_pick(app, pilot, "chat_model", "oth")
        assert await wait_until(pilot, lambda: cfg.chat_model == OTHER_REF)
        downloads.gates[0].set()
        assert await wait_until(pilot, lambda: bool(_done_tasks(app)))
        await pilot.pause()
        assert not any("is not used" in toast for toast in _toasts())


def test_a_pick_in_one_role_says_nothing_about_another() -> None:
    picks = PickOrder()
    pick = picks.add("embedding_model")
    picks.set_at_once("chat_model")
    assert picks.turn(pick, lambda: None) is Turn.NOW
