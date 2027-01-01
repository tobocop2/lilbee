"""An open engine question stays open and on top, and a restore does not ask it twice."""

from __future__ import annotations

import pytest
from textual.widgets import DataTable, TabbedContent

from lilbee.app import engine_service
from lilbee.app.engine_service import EngineOption, EngineRow, EngineState
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.engine_install_flow import choose_for_model
from lilbee.cli.tui.screens.settings import SettingsScreen
from lilbee.cli.tui.screens.settings_engines import ENGINES_PANE_ID, TABLE_ID
from lilbee.cli.tui.task_queue import TaskType
from lilbee.cli.tui.widgets.fleet_drawer import FleetDrawer
from lilbee.cli.tui.widgets.model_bar import ModelPickerButton
from lilbee.cli.tui.widgets.model_pick import apply_model_pick
from lilbee.cli.tui.widgets.sessions_drawer import SessionsDrawer
from lilbee.providers.roles import WorkerRole
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import await_chat
from tests.test_tui_restore_engine import (
    CHATTER,
    _asking,
    _Installs,
    _patch_chat_setup,  # noqa: F401  (autouse fixture)
    _resume_from_drawer,
    _seed,
    _services,  # noqa: F401  (autouse fixture)
    _shown,
    engines,  # noqa: F401  (fixture)
    installs,  # noqa: F401  (fixture)
)


@pytest.mark.parametrize(
    "key",
    ["ctrl+o", "ctrl+g", "t", "m", "c", "slash", "right_square_bracket", "ctrl+p", "S"],
)
async def test_a_key_leaves_the_engine_question_on_top(
    installs: _Installs,  # noqa: F811
    key: str,
) -> None:
    _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _resume_from_drawer(app, pilot)
        assert await wait_until(pilot, lambda: _asking(app))
        dialog = app.screen
        await pilot.press(key)
        await pilot.pause()
        await pilot.pause()
        assert app.screen is dialog
        assert not dialog.query(SessionsDrawer)
        assert not dialog.query(FleetDrawer)
        await pilot.press("y")
        assert await wait_until(pilot, lambda: installs.names == ["mistral.rs"])


def _engine_tasks(app: LilbeeApp) -> int:
    queue = app.task_bar.queue
    tasks = [*queue.active_tasks, *queue.queued_tasks, *queue.history]
    return sum(task.task_type == TaskType.ENGINE for task in tasks)


async def test_a_restore_during_the_download_does_not_ask_again(
    installs: _Installs,  # noqa: F811
) -> None:
    _seed()
    installs.gate.clear()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        try:
            await _resume_from_drawer(app, pilot)
            assert await wait_until(pilot, lambda: _asking(app))
            await pilot.press("y")
            assert await wait_until(pilot, lambda: installs.names == ["mistral.rs"])
            await pilot.press("ctrl+o")
            assert await wait_until(pilot, lambda: bool(app.screen.query(SessionsDrawer)))
            await pilot.press("enter")
            assert await wait_until(pilot, lambda: not app.screen.query(SessionsDrawer))
            assert await wait_until(pilot, lambda: _shown(app))
            await pilot.pause()
            await pilot.pause()
            assert not _asking(app)
            assert _engine_tasks(app) == 1
        finally:
            installs.gate.set()
        await app.workers.wait_for_complete()


_ANOTHER = "org/another#safetensors"
_MISSING = EngineOption("mistral.rs", installed=False, backend="cpu", download_bytes=1)


async def _download_from_settings(app: LilbeeApp, pilot, engine: str) -> None:  # type: ignore[no-untyped-def]
    """Install *engine* from the Engines tab, then go back to Chat."""
    app.switch_view("Settings")
    assert await wait_until(pilot, lambda: isinstance(app.screen, SettingsScreen))
    screen = app.screen
    assert await wait_until(pilot, lambda: bool(screen.query(f"#{TABLE_ID}")))
    screen.query_one("#settings-tabs", TabbedContent).active = ENGINES_PANE_ID
    table = screen.query_one(f"#{TABLE_ID}", DataTable)
    assert await wait_until(pilot, lambda: table.row_count == 1)
    table.focus()
    await pilot.pause()
    await pilot.press("enter")
    assert await wait_until(pilot, lambda: _asking(app))
    await pilot.press("y")
    assert await wait_until(pilot, lambda: _engine_tasks(app) == 1)
    app.switch_view(msg.DEFAULT_VIEW)
    await await_chat(app, pilot)


async def _restore(app: LilbeeApp, pilot) -> None:  # type: ignore[no-untyped-def]
    await pilot.press("ctrl+o")
    assert await wait_until(pilot, lambda: bool(app.screen.query(SessionsDrawer)))
    await pilot.press("enter")
    assert await wait_until(pilot, lambda: not app.screen.query(SessionsDrawer))
    assert await wait_until(pilot, lambda: _asking(app) or _shown(app))
    await pilot.pause()
    await pilot.pause()


@pytest.mark.parametrize("engine", ["mistral.rs", "ik_llama.cpp"], ids=["same", "another"])
async def test_a_restore_during_a_download_from_settings_asks(
    installs: _Installs,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
) -> None:
    row = EngineRow(engine, EngineState.NOT_INSTALLED, backend="cpu", download_bytes=1)
    monkeypatch.setattr(engine_service, "engine_rows", lambda *_a, **_k: [row])
    _seed()
    installs.gate.clear()
    app = LilbeeApp()
    async with app.run_test(size=(140, 40)) as pilot:
        await await_chat(app, pilot)
        try:
            await _download_from_settings(app, pilot, engine)
            await _restore(app, pilot)
            assert _asking(app)
            await pilot.press("n")
        finally:
            installs.gate.set()
        await app.workers.wait_for_complete()


def _pick_this_model(app: LilbeeApp) -> None:
    chat = app.chat_screen()
    assert chat is not None
    apply_model_pick(chat, key="chat_model", ref=CHATTER, on_done=lambda: None)


def _choose_for_this_model(app: LilbeeApp) -> None:
    choose_for_model(app, CHATTER, _MISSING)


def _choose_for_the_chat_role(app: LilbeeApp) -> None:
    chat = app.chat_screen()
    assert chat is not None
    chat.query(ModelPickerButton).first()._on_engine_picked(WorkerRole.CHAT, CHATTER, _MISSING)


def _choose_for_another_model(app: LilbeeApp) -> None:
    choose_for_model(app, _ANOTHER, _MISSING)


@pytest.mark.parametrize(
    ("start", "asks"),
    [
        (_pick_this_model, False),
        (_choose_for_this_model, False),
        (_choose_for_the_chat_role, False),
        (_choose_for_another_model, True),
    ],
    ids=["pick", "engine-choice", "role-choice", "another-model"],
)
async def test_a_restore_asks_unless_the_running_download_reloads_its_model(
    installs: _Installs,  # noqa: F811
    start,  # type: ignore[no-untyped-def]
    asks: bool,
) -> None:
    _seed()
    installs.gate.clear()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await await_chat(app, pilot)
        try:
            start(app)
            assert await wait_until(pilot, lambda: _asking(app))
            await pilot.press("y")
            assert await wait_until(pilot, lambda: _engine_tasks(app) == 1)
            await _restore(app, pilot)
            assert _asking(app) is asks
            if asks:
                await pilot.press("n")
        finally:
            installs.gate.set()
        await app.workers.wait_for_complete()
