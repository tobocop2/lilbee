"""The provider says where each role stands, and Status shows it."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from textual.widgets import Static, TabbedContent

from lilbee.app.services import set_services
from lilbee.app.status import ServingStatus, serving_roles
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.cli.tui.screens.settings import SettingsScreen
from lilbee.cli.tui.screens.settings_engines import ENGINES_PANE_ID
from lilbee.cli.tui.screens.status import StatusScreen
from lilbee.core.config import cfg
from lilbee.data.store import SourceSummary
from lilbee.providers.base import LLMProvider
from lilbee.providers.fleet.engines.choice import EngineAssignment, NoEngineError
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.fleet.swap_manager import SwapManager, SwapState
from lilbee.providers.roles import RoleState, WorkerRole
from lilbee.providers.routing_provider import RoutingProvider
from lilbee.providers.serving import UNKNOWN_ENGINE, UNKNOWN_VERSION
from lilbee.providers.warm_progress import WarmLease, WarmPhase
from tests._async_wait import wait_for_widget, wait_until
from tests._lilbee_app_test_host import LilbeeAppHost, await_chat, ready_services
from tests.conftest import make_mock_services

NATIVE = "org/repo/model.gguf"
REMOTE = "openai/gpt-4o"
ROLE = WorkerRole.CHAT


@pytest.fixture(autouse=True)
def _chat_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg, "chat_model", NATIVE)
    monkeypatch.setattr(cfg, "embedding_model", "")
    monkeypatch.setattr(cfg, "reranker_model", "")
    monkeypatch.setattr(cfg, "vision_model", "")


def _no_engine(_assignment: EngineAssignment, _role: WorkerRole) -> None:
    raise NoEngineError("no installed engine loads this model")


def _any_engine(_assignment: EngineAssignment, _role: WorkerRole) -> None:
    return None


def _swap(*, ready: bool = False, live: bool = True) -> MagicMock:
    swap = MagicMock()
    swap.role_ready.return_value = ready
    swap.is_live.return_value = live
    swap.answers.return_value = live
    return swap


def _fleet(swap: MagicMock | None = None) -> FleetProvider:
    provider = FleetProvider()
    if swap is not None:
        provider._role_group[ROLE] = SwapGroup.CHAT
        provider._swaps[SwapGroup.CHAT] = swap
    return provider


@pytest.mark.parametrize(
    ("ready", "state"), [(True, RoleState.RUNNING), (False, RoleState.NOT_STARTED)]
)
def test_a_provider_without_servers_of_its_own_answers_from_readiness(
    ready: bool, state: RoleState
) -> None:
    provider = MagicMock()
    provider.role_ready.return_value = ready
    assert LLMProvider.role_state(provider, ROLE) is state
    provider.role_ready.assert_called_once_with(ROLE)


def test_a_remote_model_is_running(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg, "chat_model", REMOTE)
    monkeypatch.setattr(EngineAssignment, "for_role", _no_engine)
    assert RoutingProvider().role_state(ROLE) is RoleState.REMOTE


def test_a_model_ref_the_config_rejects_has_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(cfg.__dict__, "chat_model", "nosuchengine")
    provider = RoutingProvider()
    assert provider.role_state(ROLE) is RoleState.FAILED
    assert provider._local is None


def test_a_model_with_no_engine_has_none_and_builds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(EngineAssignment, "for_role", _no_engine)
    provider = RoutingProvider()
    assert provider.role_state(ROLE) is RoleState.NO_ENGINE
    assert provider._local is None


def test_an_unbuilt_local_engine_is_not_started(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(EngineAssignment, "for_role", _any_engine)
    provider = RoutingProvider()
    assert provider.role_state(ROLE) is RoleState.NOT_STARTED
    assert provider._local is None


def test_a_built_local_engine_answers_for_its_role(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(EngineAssignment, "for_role", _any_engine)
    provider = RoutingProvider()
    provider._local = MagicMock()
    provider._local.role_state.return_value = RoleState.FAILED
    assert provider.role_state(ROLE) is RoleState.FAILED


@pytest.mark.parametrize(
    ("swap", "state"),
    [
        (None, RoleState.NOT_STARTED),
        (_swap(ready=True), RoleState.RUNNING),
        (_swap(), RoleState.NOT_STARTED),
        (_swap(live=False), RoleState.FAILED),
    ],
    ids=["no-server", "ready", "not-loaded", "dead"],
)
def test_the_fleet_reads_a_role_from_its_server(swap: MagicMock | None, state: RoleState) -> None:
    assert _fleet(swap).role_state(ROLE) is state


def test_the_fleet_asks_its_server_about_the_role_in_question() -> None:
    swap = _swap(ready=True)
    _fleet(swap).role_state(ROLE)
    swap.role_ready.assert_called_once_with(ROLE)


def test_a_new_chat_model_keeps_the_report_of_a_load_that_is_running() -> None:
    provider = _fleet()
    lease = WarmLease()
    provider._warm_tracker.begin(lease, NATIVE)
    provider.reload_role(ROLE)
    snapshot = provider._warm_tracker.snapshot()
    assert snapshot is not None
    assert snapshot.phase is WarmPhase.STARTING


def test_a_new_model_of_another_role_keeps_the_failed_chat_load() -> None:
    provider = _fleet()
    with pytest.raises(RuntimeError), provider._lazy_warm_scope():
        raise RuntimeError("no memory")
    provider.reload_role(WorkerRole.EMBED)
    assert provider.role_state(ROLE) is RoleState.FAILED


def test_a_server_the_fleet_is_restarting_is_not_failed() -> None:
    provider = _fleet(_swap(live=False))
    provider._reload_owed = {ROLE}
    assert provider.role_state(ROLE) is RoleState.NOT_STARTED


def _record(provider: FleetProvider, record: str) -> None:
    if record == "start":
        provider._failed_starts[ROLE] = RuntimeError("no memory")
    elif record == "warm":
        provider._warm_errors[ROLE] = "no memory"
    elif record == "refused":
        provider._refused_roles[ROLE] = "too large"
    elif record == "missing":
        provider._skipped_not_installed[ROLE] = NATIVE
    else:
        provider._engine_refusal = "engines in use"


@pytest.mark.parametrize("record", ["start", "warm", "refused", "missing", "engines"])
def test_a_recorded_failure_shows_until_the_role_is_ready(record: str) -> None:
    provider = _fleet()
    _record(provider, record)
    assert provider.role_state(ROLE) is RoleState.FAILED


@pytest.mark.parametrize("record", ["start", "warm", "refused", "missing"])
def test_a_new_model_drops_what_was_recorded_against_the_old_one(record: str) -> None:
    provider = _fleet()
    _record(provider, record)
    provider.reload_role(ROLE)
    assert provider.role_state(ROLE) is RoleState.NOT_STARTED


class _StatusApp(LilbeeAppHost):
    CSS = ""

    def on_mount(self) -> None:
        self.push_screen(StatusScreen())


@pytest.fixture
def real_provider() -> Iterator[Any]:
    store = MagicMock()
    store.get_sources.return_value = []
    store.count_sources.return_value = 0
    store.source_summary.return_value = SourceSummary(0, 0, {}, [])
    store.partly_read_sources.return_value = ({}, 0)
    provider = RoutingProvider()
    set_services(make_mock_services(provider=provider, store=store))
    yield provider
    set_services(None)


@pytest.mark.parametrize("size", [(80, 24), (140, 40)])
async def test_status_names_a_model_with_no_engine_and_how_to_get_one(
    real_provider: RoutingProvider,
    monkeypatch: pytest.MonkeyPatch,
    size: tuple[int, int],
) -> None:
    monkeypatch.setattr(EngineAssignment, "for_role", _no_engine)
    app = _StatusApp()
    async with app.run_test(size=size) as pilot:
        assert await wait_until(pilot, lambda: isinstance(app.screen, StatusScreen), timeout=5)
        info = app.screen.query_one("#config-info", Static)

        def shown() -> str:
            return " ".join(str(info.render()).split())

        assert await wait_until(pilot, lambda: msg.STATUS_ROLE_NO_ENGINE in shown(), timeout=5)
        assert f"Chat engine {msg.STATUS_NO_ENGINE_HINT}" in shown()
        assert "unknown" not in shown()
        assert "loaded" not in shown()
        assert real_provider._local is None, "reading the state must not build the engine"


async def test_the_keys_on_the_no_engine_line_reach_the_engines_tab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(EngineAssignment, "for_role", _no_engine)
    with ready_services() as services:
        services.provider = RoutingProvider()
        app = LilbeeApp()
        async with app.run_test(size=(140, 40)) as pilot:
            await await_chat(app, pilot)
            app.switch_view("Status")
            assert await wait_until(pilot, lambda: isinstance(app.screen, StatusScreen), timeout=5)
            info = await wait_for_widget(pilot, app, "#config-info", Static)
            assert await wait_until(pilot, lambda: "/settings" in str(info.render()), timeout=5)

            await pilot.press("slash")
            assert await wait_until(pilot, lambda: isinstance(app.screen, ChatScreen), timeout=5)
            await pilot.pause()
            await pilot.press(*"settings", "enter")
            assert await wait_until(
                pilot, lambda: isinstance(app.screen, SettingsScreen), timeout=5
            )
            await pilot.pause()
            tabs = app.screen.query_one("#settings-tabs", TabbedContent)
            for _ in range(tabs.tab_count):
                if tabs.active == ENGINES_PANE_ID:
                    break
                await pilot.press("right")
            assert tabs.active == ENGINES_PANE_ID


OLD_MODEL = "org/repo/before.gguf"


@pytest.mark.parametrize(
    ("answers", "state"), [(True, RoleState.NOT_STARTED), (False, RoleState.FAILED)]
)
def test_an_engine_of_another_process_has_failed_only_when_it_does_not_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, answers: bool, state: RoleState
) -> None:
    manager = SwapManager(tmp_path, SwapGroup.CHAT)
    monkeypatch.setattr(manager, "_proxy_answers", lambda: True)
    record = SwapState(pid=1, pgid=None, proxy_port=1, member_ports=[], launches=[])
    assert manager.bind(record)
    monkeypatch.setattr(manager, "_proxy_answers", lambda: answers)
    monkeypatch.setattr(manager, "role_ready", lambda role: False)
    assert _fleet(manager).role_state(ROLE) is state


def _serving(model: str) -> FleetProvider:
    provider = _fleet(_swap(ready=True))
    launch = InstanceLaunch(role=ROLE, argv=[], env_overrides={}, model=model)
    provider._launches[SwapGroup.CHAT] = (launch,)
    return provider


@pytest.mark.parametrize(
    ("served", "state"), [(NATIVE, RoleState.RUNNING), (OLD_MODEL, RoleState.NOT_STARTED)]
)
def test_a_role_runs_only_when_its_server_has_the_configured_model(
    served: str, state: RoleState
) -> None:
    assert _serving(served).role_state(ROLE) is state


def test_a_new_model_that_did_not_load_is_failed_beside_the_old_server() -> None:
    provider = _serving(OLD_MODEL)
    provider._warm_errors[ROLE] = "no memory"
    assert provider.role_state(ROLE) is RoleState.FAILED


def test_a_switch_that_kept_the_old_chat_model_is_failed() -> None:
    provider = _serving(OLD_MODEL)
    provider._after_write.kept = MagicMock()
    assert provider.role_state(ROLE) is RoleState.FAILED


def test_a_first_request_that_fails_is_failed_until_the_model_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _fleet()
    told: list[WorkerRole] = []
    provider.add_spawn_listener(on_spawned=told.append)
    with pytest.raises(RuntimeError), provider._lazy_warm_scope():
        raise RuntimeError("no memory")
    assert provider.role_state(ROLE) is RoleState.FAILED
    assert told == [ROLE]
    monkeypatch.setattr(cfg, "chat_model", OLD_MODEL)
    assert provider.role_state(ROLE) is RoleState.NOT_STARTED


@pytest.mark.parametrize("served", [False, True], ids=["no-server", "served"])
def test_fleet_work_that_ends_tells_of_each_configured_role(served: bool) -> None:
    provider = _fleet()
    told: list[WorkerRole] = []
    provider.add_spawn_listener(on_spawned=told.append)
    if served:
        provider._clients[ROLE] = [MagicMock()]
    provider._run_fleet_work()
    assert told == [ROLE]


def test_fleet_work_tells_nothing_after_shutdown() -> None:
    provider = _fleet()
    told: list[WorkerRole] = []
    provider.add_spawn_listener(on_spawned=told.append)
    provider._shut_down = True
    provider._tell_configured_roles()
    provider._tell_answered(ROLE)
    assert told == []


async def test_an_open_status_screen_follows_a_server(
    real_provider: RoutingProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(EngineAssignment, "for_role", _any_engine)
    served = ServingStatus(role=ROLE, model=NATIVE, engine="llama.cpp", version="1.0")
    monkeypatch.setattr("lilbee.cli.tui.screens.status.serving_roles", lambda: [served])
    local = MagicMock()
    local.role_state.return_value = RoleState.NOT_STARTED
    local.served_chat_ctx.return_value = None
    real_provider._local = local
    app = _StatusApp()
    async with app.run_test(size=(140, 40)) as pilot:
        assert await wait_until(pilot, lambda: isinstance(app.screen, StatusScreen), timeout=5)
        info = app.screen.query_one("#config-info", Static)
        app.task_bar.mark_role_spawning(ROLE.value)

        def shown() -> str:
            return str(info.render())

        for state, word in (
            (RoleState.NOT_STARTED, msg.STATUS_ROLE_NOT_STARTED),
            (RoleState.RUNNING, msg.STATUS_ROLE_RUNNING),
            (RoleState.FAILED, msg.STATUS_ROLE_FAILED),
        ):
            local.role_state.return_value = state
            if state is not RoleState.NOT_STARTED:
                app._on_worker_spawned(ROLE)
            assert await wait_until(pilot, lambda w=word: w in shown(), timeout=5), shown()
        assert ROLE.value not in app.task_bar.spawning_roles


def test_an_engine_of_this_process_answers_only_while_it_lives(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manager = SwapManager(tmp_path, SwapGroup.CHAT)
    monkeypatch.setattr(manager, "_proxy_answers", lambda: True)
    assert not manager.answers()


def test_a_request_that_fails_after_the_model_loaded_tells_the_listeners() -> None:
    provider = _fleet(_swap())
    swap = provider._swaps[SwapGroup.CHAT]
    told: list[WorkerRole] = []
    provider.add_spawn_listener(on_spawned=told.append)
    with pytest.raises(RuntimeError), provider._lazy_warm_scope():
        swap.role_ready.return_value = True
        raise RuntimeError("bad request")
    assert told == [ROLE]


def test_a_warm_that_raises_still_tells_the_listeners(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _fleet()
    monkeypatch.setattr(provider, "_warm_chat_role", MagicMock(side_effect=RuntimeError("no")))
    told: list[WorkerRole] = []
    provider.add_spawn_listener(on_spawned=told.append)
    provider._clients[ROLE] = [MagicMock()]
    with pytest.raises(RuntimeError):
        provider._preload_roles()
    assert told == [ROLE]


def test_a_switch_away_and_back_drops_the_failed_load() -> None:
    provider = _fleet()
    with pytest.raises(RuntimeError), provider._lazy_warm_scope():
        raise RuntimeError("no memory")
    provider.reload_role(ROLE)
    assert provider.role_state(ROLE) is RoleState.NOT_STARTED


def test_an_engine_folder_that_cannot_be_read_shows_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(role: WorkerRole) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr("lilbee.providers.serving.role_engine", refuse)
    rows = serving_roles()
    assert [(row.role, row.engine, row.version) for row in rows] == [
        (ROLE, UNKNOWN_ENGINE, UNKNOWN_VERSION)
    ]


async def test_one_role_that_cannot_be_read_leaves_the_engine_lines(
    real_provider: RoutingProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(role: WorkerRole) -> RoleState:
        raise RuntimeError("no answer")

    monkeypatch.setattr(real_provider, "role_state", refuse)
    app = _StatusApp()
    async with app.run_test(size=(140, 40)) as pilot:
        assert await wait_until(pilot, lambda: isinstance(app.screen, StatusScreen), timeout=5)
        info = app.screen.query_one("#config-info", Static)
        assert await wait_until(pilot, lambda: "Chat engine" in str(info.render()), timeout=5)
