"""A restored chat whose model needs a missing engine offers to download that engine."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from lilbee.app import engine_choice, engine_service
from lilbee.app.services import get_services, set_services
from lilbee.catalog import runnable
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.screens.sessions import SessionsScreen
from lilbee.cli.tui.task_queue import TaskStatus
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.cli.tui.widgets.message import UserMessage
from lilbee.cli.tui.widgets.sessions_drawer import SessionsDrawer
from lilbee.core import settings as persistent_settings
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.host_caps import collect
from lilbee.providers.roles import WorkerRole
from lilbee.sessions import MessageRole, SessionMessage, TitleSource
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import await_chat
from tests._toasts import posted_toasts
from tests.conftest import make_mock_services

CHATTER = "org/chatter#safetensors"
OTHER = "org/Model-GGUF/m-Q4_K_M.gguf"
LINUX = collect(
    system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"], "brand_raw": "Xeon"}, nvidia=None
)


@pytest.fixture(autouse=True)
def _services():
    set_services(make_mock_services())
    yield
    set_services(None)


@pytest.fixture(autouse=True)
def _patch_chat_setup():
    with (
        patch("lilbee.cli.tui.app.chat_ready", return_value=True),
        patch("lilbee.cli.tui.app.embedding_ready", return_value=True),
        patch("lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready", return_value=False),
        patch("lilbee.cli.tui.widgets.model_bar.ModelBar.on_mount"),
    ):
        yield


@pytest.fixture
def engines(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> set[EngineName]:
    """A Linux host with llama.cpp only, so nothing runs the folder model."""
    installed = {EngineName.LLAMA}
    monkeypatch.setattr(runnable, "session_host", lambda: LINUX)
    for module in (engine_choice, engine_service):
        monkeypatch.setattr(
            module,
            "installed_engines",
            lambda: {name: ADAPTERS[name].formats for name in installed},
        )
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(cfg, "preferred_engine", EngineSetting.AUTO)
    monkeypatch.setattr(cfg, "engine_choices", json.dumps({CHATTER: "mistral.rs"}))
    monkeypatch.setattr(cfg, "chat_model", CHATTER)
    return installed


class _Installs:
    """The download of an engine: counts the calls and can fail or wait."""

    def __init__(self, engines: set[EngineName]) -> None:
        self.engines = engines
        self.names: list[str] = []
        self.failure: Exception | None = None
        self.gate = threading.Event()
        self.gate.set()

    def __call__(self, name: str, **_kwargs: Any) -> engine_service.InstalledBuild:
        self.names.append(name)
        assert self.gate.wait(30)
        if self.failure is not None:
            raise self.failure
        self.engines.add(EngineName(name))
        return engine_service.InstalledBuild(name, "1", "cpu")


@pytest.fixture
def installs(monkeypatch: pytest.MonkeyPatch, engines: set[EngineName]) -> _Installs:
    calls = _Installs(engines)
    monkeypatch.setattr(engine_service, "install", calls)
    return calls


def _seed(model: str = CHATTER) -> str:
    store = get_services().session_store
    session_id = store.create(model_ref=model, scope="both")
    store.set_title(session_id, "Torque specs", TitleSource.AUTO)
    store.add_message(session_id, SessionMessage(role=MessageRole.USER, content="torque?"))
    return session_id


def _shown(app: LilbeeApp) -> bool:
    chat = app.chat_screen()
    assert chat is not None
    return len(chat.query(UserMessage)) == 1


def _asking(app: LilbeeApp) -> bool:
    return isinstance(app.screen, ConfirmDialog)


async def _resume_from_drawer(app: LilbeeApp, pilot: Any) -> None:
    await await_chat(app, pilot)
    await app.action_toggle_sessions()
    assert await wait_until(pilot, lambda: bool(app.screen.query(SessionsDrawer)))
    await pilot.press("enter")


async def test_a_restore_offers_the_saved_engine_that_was_removed(
    installs: _Installs,
) -> None:
    session_id = _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _resume_from_drawer(app, pilot)
        assert await wait_until(pilot, lambda: _asking(app))
        await pilot.press("y")
        assert await wait_until(pilot, lambda: EngineName.MISTRAL in installs.engines)
        assert await wait_until(pilot, lambda: _shown(app))
        assert app.chat_screen().session_id == session_id
        assert installs.names == ["mistral.rs"]
        assert cfg.chat_model == CHATTER


async def test_a_restore_that_changes_the_model_offers_its_engine(
    installs: _Installs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cfg, "chat_model", OTHER)
    _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _resume_from_drawer(app, pilot)
        assert await wait_until(pilot, lambda: _asking(app))
        assert cfg.chat_model == CHATTER


async def test_a_restore_from_the_sessions_tab_keeps_its_offer(installs: _Installs) -> None:
    _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await await_chat(app, pilot)
        app.switch_view("Sessions")
        assert await wait_until(pilot, lambda: isinstance(app.screen, SessionsScreen))
        await pilot.press("enter")
        assert await wait_until(pilot, lambda: _asking(app))
        await pilot.press("n")
        assert await wait_until(pilot, lambda: not _asking(app))
        assert _shown(app)


async def test_a_fork_offers_the_engine(installs: _Installs) -> None:
    session_id = _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        chat = await await_chat(app, pilot)
        source = get_services().session_store.get(session_id)
        chat._on_fork_picked(source, 1)
        assert await wait_until(pilot, lambda: _asking(app))


async def test_a_refused_offer_keeps_the_model_and_does_not_come_back(
    installs: _Installs,
) -> None:
    _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _resume_from_drawer(app, pilot)
        assert await wait_until(pilot, lambda: _asking(app))
        await pilot.press("n")
        assert await wait_until(pilot, lambda: not _asking(app))
        await pilot.press("a", "b", "escape")
        app.switch_view("Status")
        await pilot.pause()
        app.switch_view(msg.DEFAULT_VIEW)
        await pilot.pause()
        assert not _asking(app)
        assert _shown(app)
        assert (cfg.chat_model, installs.names) == (CHATTER, [])


async def test_a_second_restore_offers_once_more(installs: _Installs) -> None:
    _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _resume_from_drawer(app, pilot)
        assert await wait_until(pilot, lambda: _asking(app))
        await pilot.press("n")
        assert await wait_until(pilot, lambda: not _asking(app))
        await _resume_from_drawer(app, pilot)
        assert await wait_until(pilot, lambda: _asking(app))
        assert sum(isinstance(screen, ConfirmDialog) for screen in app.screen_stack) == 1
        await pilot.press("n")
        assert await wait_until(pilot, lambda: not _asking(app))
        assert _shown(app)


@pytest.mark.parametrize(
    "failure",
    [
        engine_service.EngineRefusedError("The download failed."),
        engine_service.EngineRefusedError("Could not reach the network."),
    ],
)
async def test_a_failed_download_leaves_the_chat_and_the_model(
    installs: _Installs, failure: Exception
) -> None:
    installs.failure = failure
    _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _resume_from_drawer(app, pilot)
        assert await wait_until(pilot, lambda: _asking(app))
        await pilot.press("y")
        assert await wait_until(
            pilot,
            lambda: [t.status for t in app.task_bar.queue.history] == [TaskStatus.FAILED],
        )
        detail = app.task_bar.queue.history[0].detail
        assert str(failure) in detail
        assert msg.ENGINE_PICK_NOT_SAVED not in detail
        assert _shown(app)
        assert cfg.chat_model == CHATTER
        assert not _asking(app)


async def test_a_download_saves_the_engine_of_a_model_with_no_saved_one(
    installs: _Installs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cfg, "engine_choices", None)
    _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _resume_from_drawer(app, pilot)
        assert await wait_until(pilot, lambda: _asking(app))
        repainted: list[str] = []
        app.settings_changed_signal.subscribe(app, lambda change: repainted.append(change[0]))
        await pilot.press("y")
        assert await wait_until(
            pilot, lambda: json.loads(cfg.engine_choices or "{}") == {CHATTER: "mistral.rs"}
        )
        assert await wait_until(pilot, lambda: "chat_model" in repainted)
        get_services().provider.reload_role.assert_called_once_with(WorkerRole.CHAT, wait=False)


async def test_a_download_that_ends_after_another_pick_leaves_that_pick(
    installs: _Installs,
) -> None:
    installs.gate.clear()
    _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _resume_from_drawer(app, pilot)
        assert await wait_until(pilot, lambda: _asking(app))
        await pilot.press("y")
        assert await wait_until(pilot, lambda: installs.names == ["mistral.rs"])
        app.set_active_model("chat_model", OTHER)
        installs.gate.set()
        assert await wait_until(
            pilot,
            lambda: [t.status for t in app.task_bar.queue.history] == [TaskStatus.DONE],
        )
        await pilot.pause()
        assert cfg.chat_model == OTHER


async def test_a_model_another_process_set_during_the_download_stays(
    installs: _Installs,
) -> None:
    installs.gate.clear()
    persistent_settings.update_values(cfg.data_root, {"chat_model": CHATTER})
    _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _resume_from_drawer(app, pilot)
        assert await wait_until(pilot, lambda: _asking(app))
        await pilot.press("y")
        assert await wait_until(pilot, lambda: installs.names == ["mistral.rs"])
        persistent_settings.update_values(cfg.data_root, {"chat_model": OTHER})
        installs.gate.set()
        assert await wait_until(pilot, lambda: get_services().provider.reload_role.called)
        await app.workers.wait_for_complete()
        assert persistent_settings.load(cfg.data_root)["chat_model"] == OTHER


@pytest.mark.parametrize(
    ("failure", "severity"),
    [
        (engine_service.EngineNotSavedError("The engine choice was not saved."), "error"),
        (engine_service.EngineNotAppliedError("The server did not apply it."), "warning"),
    ],
)
async def test_a_save_that_fails_says_so_and_keeps_the_model(
    installs: _Installs, monkeypatch: pytest.MonkeyPatch, failure: Exception, severity: str
) -> None:
    def refuse(*_args: Any) -> None:
        raise failure

    monkeypatch.setattr(engine_service, "save_pick", refuse)
    _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _resume_from_drawer(app, pilot)
        assert await wait_until(pilot, lambda: _asking(app))
        await pilot.press("y")
        expected = (str(failure), severity)
        assert await wait_until(
            pilot, lambda: expected in [(t.message, t.severity) for t in posted_toasts()]
        )
        assert cfg.chat_model == CHATTER


async def test_a_restore_of_the_current_model_that_is_not_installed_asks_nothing(
    installs: _Installs,
) -> None:
    get_services().registry.is_installed.return_value = False
    _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _resume_from_drawer(app, pilot)
        assert await wait_until(pilot, lambda: _shown(app))
        await pilot.pause()
        assert not _asking(app)


async def test_a_restore_whose_model_switch_is_refused_asks_nothing(
    installs: _Installs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cfg, "chat_model", OTHER)
    monkeypatch.setattr(LilbeeApp, "set_active_model", lambda _app, _key, _value: None)
    _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _resume_from_drawer(app, pilot)
        assert await wait_until(pilot, lambda: _shown(app))
        await pilot.pause()
        assert not _asking(app)
        assert cfg.chat_model == OTHER


async def test_a_restore_with_the_engine_installed_asks_nothing(
    installs: _Installs,
) -> None:
    installs.engines.add(EngineName.MISTRAL)
    _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _resume_from_drawer(app, pilot)
        assert await wait_until(pilot, lambda: _shown(app))
        assert not _asking(app)


async def test_a_restore_of_a_model_that_is_not_installed_asks_nothing(
    installs: _Installs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cfg, "chat_model", OTHER)
    get_services().registry.is_installed.return_value = False
    _seed()
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _resume_from_drawer(app, pilot)
        expected = msg.SESSIONS_MODEL_UNAVAILABLE.format(model=CHATTER, current=OTHER)
        assert await wait_until(pilot, lambda: expected in [t.message for t in posted_toasts()])
        assert not _asking(app)
        assert cfg.chat_model == OTHER
        assert _shown(app)


def test_a_removed_saved_engine_is_offered_and_kept(engines: set[EngineName]) -> None:
    offered = engine_service.engine_to_install(CHATTER, WorkerRole.CHAT)
    assert offered is not None and offered.name == "mistral.rs"
    assert json.loads(cfg.engine_choices or "{}") == {CHATTER: "mistral.rs"}


def test_a_saved_engine_that_cannot_run_here_is_not_offered(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cfg, "engine_choices", json.dumps({CHATTER: "mlx"}))
    assert engine_service.engine_to_install(CHATTER, WorkerRole.CHAT) is None


def test_no_offer_when_another_installed_engine_runs_the_model(
    engines: set[EngineName],
) -> None:
    engines.add(EngineName.TEI)
    assert engine_service.engine_to_install(CHATTER, WorkerRole.EMBED) is None


def test_a_removed_saved_engine_is_offered_when_the_installed_one_cannot_serve_the_role(
    engines: set[EngineName],
) -> None:
    engines.add(EngineName.TEI)
    offered = engine_service.engine_to_install(CHATTER, WorkerRole.CHAT)
    assert offered is not None and offered.name == "mistral.rs"
