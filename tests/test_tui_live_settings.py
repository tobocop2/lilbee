"""Settings > Models, Settings > Engines and Status show a change made anywhere else."""

from __future__ import annotations

import threading
from collections.abc import Awaitable, Callable, Iterator
from typing import Any
from unittest.mock import patch

import pytest
from textual import events
from textual.screen import Screen
from textual.widgets import Button, DataTable, Static, TabbedContent

from lilbee.app import engine_service
from lilbee.app.engine_service import EngineRow, EngineState
from lilbee.app.settings import SettingsUpdateResult
from lilbee.app.status import ServingStatus
from lilbee.catalog.formatting import display_label_for_ref
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.engine_commands import EngineCommandResult
from lilbee.cli.tui.engine_install_flow import choose_for_model
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.cli.tui.screens.settings import SettingsScreen
from lilbee.cli.tui.screens.settings_engines import ENGINES_PANE_ID, TABLE_ID
from lilbee.cli.tui.screens.settings_widgets import MODEL_PICKER_BUTTON_PREFIX
from lilbee.cli.tui.screens.status import StatusScreen
from lilbee.cli.tui.screens.task_center import TaskCenter
from lilbee.cli.tui.widgets.model_bar import ModelBar, ModelPickerButton
from lilbee.core import settings as persistent_settings
from lilbee.core.config import cfg
from lilbee.modelhub.model_info import ModelArchInfo
from lilbee.providers.roles import WorkerRole
from tests._async_wait import comes, wait_until
from tests._lilbee_app_test_host import LilbeeAppHost, ready_services

SIZE = (140, 40)
OLD = "ollama/old-model:latest"
NEW = "ollama/new-model:latest"
NEW_CHOICES = {NEW: "tei", OLD: "tei"}
MODELS_PANE = "settings-tab-models"
NEUTRAL_VIEW = "Tasks"
WAIT_S = 5.0

Way = Callable[[LilbeeAppHost, Any], Awaitable[None]]


def _engine() -> str:
    """The engine the fake world serves the chat model with."""
    return "tei" if cfg.engine_choices else "llama.cpp"


def _fact() -> str:
    return f"{cfg.chat_model}@{_engine()}"


def _rows(*_args: object, **_kwargs: object) -> list[EngineRow]:
    return [EngineRow("llama.cpp", EngineState.BUNDLED, backend="cpu", roles=(_fact(),))]


def _serving() -> list[ServingStatus]:
    served = ServingStatus(
        role=WorkerRole.CHAT, model=cfg.chat_model, engine=_engine(), version="1.0"
    )
    return [served]


def _write(updates: dict[str, object], **_: object) -> SettingsUpdateResult:
    for key, value in updates.items():
        setattr(cfg, key, value)
    return SettingsUpdateResult(updated=list(updates), reindex_required=False)


def _choose(model: str, name: str, _confirmed: bool) -> EngineCommandResult:
    cfg.engine_choices = {model: name}
    return EngineCommandResult(ok=True, text="chosen", changed="engine_choices")


@pytest.fixture(autouse=True)
def world(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(cfg, "chat_model", OLD)
    monkeypatch.setattr(cfg, "engine_choices", None)
    listed = engine_service.engine_list()
    monkeypatch.setattr(engine_service, "engine_list", lambda *_a, **_k: listed)
    monkeypatch.setattr(engine_service, "engine_rows", _rows)
    monkeypatch.setattr("lilbee.cli.tui.screens.status.serving_roles", _serving)
    monkeypatch.setattr("lilbee.cli.tui.screens.status.provider_chat_context", lambda: None)
    monkeypatch.setattr("lilbee.cli.tui.screens.status.get_model_architecture", ModelArchInfo)
    with (
        ready_services(),
        patch("lilbee.cli.tui.app.apply_settings_update", side_effect=_write),
        patch("lilbee.cli.tui.engine_install_flow.choose_engine_for_model", side_effect=_choose),
        patch.object(ChatScreen, "apply_model_change"),
    ):
        yield


async def _start(app: LilbeeAppHost) -> None:
    """Put a screen on the host's default one, so the app can switch views from it."""
    await app.push_screen(Screen())


async def _view(app: LilbeeAppHost, pilot: Any, name: str, screen: type[Screen]) -> Screen:
    app.switch_view(name)
    assert await wait_until(pilot, lambda: isinstance(app.screen, screen), timeout=WAIT_S)
    await pilot.pause()
    return app.screen


async def _tab(app: LilbeeAppHost, pilot: Any, pane: str, selector: str) -> Screen:
    screen = await _view(app, pilot, "Settings", SettingsScreen)
    screen.query_one("#settings-tabs", TabbedContent).active = pane
    assert await wait_until(pilot, lambda: bool(screen.query(selector)), timeout=WAIT_S)
    return screen


async def _settings_models(app: LilbeeAppHost, pilot: Any) -> Callable[[], tuple[str, str]]:
    button_id = f"#{MODEL_PICKER_BUTTON_PREFIX}chat_model"
    screen = await _tab(app, pilot, MODELS_PANE, button_id)
    button = screen.query_one(button_id, Button)
    return lambda: (str(button.label), display_label_for_ref(cfg.chat_model))


async def _settings_engines(app: LilbeeAppHost, pilot: Any) -> Callable[[], tuple[str, str]]:
    screen = await _tab(app, pilot, ENGINES_PANE_ID, f"#{TABLE_ID}")
    table = screen.query_one(f"#{TABLE_ID}", DataTable)
    assert await wait_until(pilot, lambda: table.row_count > 0, timeout=WAIT_S)
    return lambda: (str(table.get_row_at(0)[5]), msg.ENGINES_USED_BY.format(roles=_fact()))


async def _status(app: LilbeeAppHost, pilot: Any) -> Callable[[], tuple[str, str]]:
    screen = await _view(app, pilot, "Status", StatusScreen)

    def read() -> tuple[str, str]:
        text = str(screen.query_one("#config-info", Static).render())
        shown = [part for part in (cfg.chat_model, _engine()) if part in text]
        return " ".join(shown), f"{cfg.chat_model} {_engine()}"

    return read


async def _chat_bar(app: LilbeeAppHost, pilot: Any) -> None:
    screen: Screen[None] = Screen()
    await app.push_screen(screen)
    await screen.mount(ModelBar())
    assert await wait_until(pilot, lambda: bool(screen.query(ModelPickerButton)), timeout=WAIT_S)
    chat = next(b for b in screen.query(ModelPickerButton) if b._key == "chat_model")
    chat._apply_pick(NEW)
    assert await wait_until(pilot, lambda: cfg.chat_model == NEW, timeout=WAIT_S)
    await app.pop_screen()


async def _catalog(app: LilbeeAppHost, pilot: Any) -> None:
    screen = CatalogScreen()
    await app.push_screen(screen)
    await pilot.pause()
    screen._activate("chat_model", NEW, "using it")
    assert await wait_until(pilot, lambda: cfg.chat_model == NEW, timeout=WAIT_S)
    await app.pop_screen()


async def _slash_model(app: LilbeeAppHost, pilot: Any) -> None:
    screen = ChatScreen()
    await app.push_screen(screen)
    await pilot.pause()
    screen._cmd_model(NEW)
    assert await wait_until(pilot, lambda: cfg.chat_model == NEW, timeout=WAIT_S)
    await app.pop_screen()


async def _engine_picker(app: LilbeeAppHost, pilot: Any) -> None:
    option = engine_service.EngineOption(name="tei", installed=True)
    choose_for_model(app, cfg.chat_model, option)
    assert await wait_until(pilot, lambda: _engine() == "tei", timeout=WAIT_S)


async def _settings_itself(app: LilbeeAppHost, pilot: Any) -> None:
    button_id = f"#{MODEL_PICKER_BUTTON_PREFIX}chat_model"
    screen = await _tab(app, pilot, MODELS_PANE, button_id)
    assert isinstance(screen, SettingsScreen)
    screen._on_model_picker_dismissed("chat_model", NEW)
    assert await wait_until(pilot, lambda: cfg.chat_model == NEW, timeout=WAIT_S)


async def _other_process(app: LilbeeAppHost, pilot: Any) -> None:
    persistent_settings.update_values(cfg.data_root, {"chat_model": NEW})


WAYS: dict[str, Way] = {
    "chat-bar": _chat_bar,
    "catalog": _catalog,
    "slash-model": _slash_model,
    "engine-picker": _engine_picker,
    "settings": _settings_itself,
    "other-process": _other_process,
}
SCREENS = {
    "settings-models": _settings_models,
    "settings-engines": _settings_engines,
    "status": _status,
}


@pytest.mark.parametrize("visit", ["first", "return"])
@pytest.mark.parametrize("screen", SCREENS)
@pytest.mark.parametrize("way", WAYS)
async def test_a_change_made_anywhere_shows_on_each_screen(
    way: str, screen: str, visit: str
) -> None:
    app = LilbeeAppHost()
    async with app.run_test(size=SIZE) as pilot:
        await _start(app)
        if visit == "return":
            read = await SCREENS[screen](app, pilot)
            await wait_until(pilot, lambda: read()[0] == read()[1], timeout=WAIT_S)
            assert read()[0] == read()[1], "the first visit shows the old value"
        await _view(app, pilot, NEUTRAL_VIEW, TaskCenter)
        before = (cfg.chat_model, _engine())
        await WAYS[way](app, pilot)
        if way == "settings":
            await _view(app, pilot, NEUTRAL_VIEW, TaskCenter)
        read = await SCREENS[screen](app, pilot)
        await wait_until(pilot, lambda: read()[0] == read()[1], timeout=WAIT_S)
        shown, current = read()
        assert shown == current
        assert (cfg.chat_model, _engine()) != before, "the way changed nothing"


async def test_status_reads_the_model_details_again_after_a_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "lilbee.cli.tui.screens.status.get_model_architecture",
        lambda: ModelArchInfo(chat_arch=f"arch-of-{cfg.chat_model}"),
    )
    app = LilbeeAppHost()
    async with app.run_test(size=SIZE) as pilot:
        await _start(app)
        screen = await _view(app, pilot, "Status", StatusScreen)

        def details() -> str:
            found = screen.query("#arch-info").results(Static)
            return "".join(str(part.render()) for part in found)

        assert await wait_until(pilot, lambda: f"arch-of-{OLD}" in details(), timeout=WAIT_S)
        persistent_settings.update_values(cfg.data_root, {"chat_model": NEW})
        app.post_message(events.AppFocus())
        assert await wait_until(pilot, lambda: f"arch-of-{NEW}" in details(), timeout=WAIT_S)


async def test_an_open_status_screen_takes_a_value_another_process_wrote() -> None:
    app = LilbeeAppHost()
    async with app.run_test(size=SIZE) as pilot:
        await _start(app)
        read = await _status(app, pilot)
        persistent_settings.update_values(cfg.data_root, {"chat_model": NEW})
        app.post_message(events.AppFocus())
        assert await wait_until(pilot, lambda: NEW in read()[0], timeout=WAIT_S), read()


SLOW_READS = [
    ("get_model_architecture", "#arch-info", lambda m: ModelArchInfo(chat_arch=f"read-{m}")),
    ("provider_chat_context", "#config-info", lambda m: (1111 if m == OLD else 2222, ())),
]


@pytest.mark.parametrize(
    ("reader", "shown_in", "answer"), SLOW_READS, ids=["model-details", "roles"]
)
async def test_a_slow_read_of_the_old_model_does_not_overwrite_the_new_one(
    monkeypatch: pytest.MonkeyPatch,
    reader: str,
    shown_in: str,
    answer: Callable[[str], Any],
) -> None:
    hold, started, release, finished = (threading.Event() for _ in range(4))

    def slow_read() -> Any:
        model = cfg.chat_model
        if model == OLD and hold.is_set() and not started.is_set():
            started.set()
            release.wait(WAIT_S)
            finished.set()
        return answer(model)

    monkeypatch.setattr(f"lilbee.cli.tui.screens.status.{reader}", slow_read)
    app = LilbeeAppHost()
    async with app.run_test(size=SIZE) as pilot:
        await _start(app)
        screen = await _view(app, pilot, "Status", StatusScreen)

        def shown() -> str:
            found = screen.query(shown_in).results(Static)
            return "".join(str(part.render()) for part in found)

        new_text = f"read-{NEW}" if shown_in == "#arch-info" else "2222 tokens"
        hold.set()
        app.settings_changed_signal.publish(("chat_model", OLD))
        assert await wait_until(pilot, started.is_set, timeout=WAIT_S)
        persistent_settings.update_values(cfg.data_root, {"chat_model": NEW})
        app.post_message(events.AppFocus())
        assert await wait_until(pilot, lambda: new_text in shown(), timeout=WAIT_S), shown()
        release.set()
        assert await wait_until(pilot, finished.is_set, timeout=WAIT_S)
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert new_text in shown(), shown()


async def test_a_hidden_status_screen_reads_no_role(monkeypatch: pytest.MonkeyPatch) -> None:
    reads: list[str] = []
    monkeypatch.setattr(
        "lilbee.cli.tui.screens.status.provider_chat_context", lambda: reads.append("read")
    )
    monkeypatch.setattr("lilbee.cli.tui.screens.status._ROLE_READ_INTERVAL_S", 0.1)
    app = LilbeeAppHost()
    async with app.run_test(size=SIZE) as pilot:
        await _start(app)
        await _view(app, pilot, "Status", StatusScreen)
        await _view(app, pilot, NEUTRAL_VIEW, TaskCenter)
        assert await wait_until(
            pilot, lambda: all(worker.is_finished for worker in app.workers), timeout=WAIT_S
        )
        before = len(reads)
        app.settings_changed_signal.publish(("chat_model", OLD))
        assert not await comes(pilot, lambda: len(reads) > before)
