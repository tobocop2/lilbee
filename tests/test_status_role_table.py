"""An open Status screen says what a newly opened one says, after each thing the fleet does."""

from __future__ import annotations

import asyncio
import dataclasses
import threading
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest
from textual.widgets import Static

from lilbee.app.services import set_services
from lilbee.app.status import ServingStatus
from lilbee.cli.tui.screens.status import StatusScreen
from lilbee.core.config import cfg
from lilbee.data.store import SourceSummary
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.engines.choice import EngineAssignment
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from lilbee.providers.routing_provider import RoutingProvider
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.conftest import make_mock_services

_GROUPS = {
    WorkerRole.CHAT: SwapGroup.CHAT,
    WorkerRole.EMBED: SwapGroup.EMBED,
    WorkerRole.RERANK: SwapGroup.EMBED,
    WorkerRole.VISION: SwapGroup.CHAT,
}
_MODELS = {role: f"org/repo/{role.value}.gguf" for role in _GROUPS}


class _Engines:
    """A real provider over stand-in engines; a model is ready once something loaded it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.provider = FleetProvider()
        self.loaded: set[WorkerRole] = set()
        self.alive = True
        self.fails = False
        self.announced: list[WorkerRole] = []
        self.clients = {role: MagicMock(in_flight=0, healthy=True) for role in _GROUPS}
        monkeypatch.setattr(self.provider, "_acquire_engine", self._acquire)
        monkeypatch.setattr(self.provider, "_read_reports", lambda role, clients: None)
        monkeypatch.setattr(self.provider, "_warm_chat_role", self._load_chat)
        monkeypatch.setattr(self.provider, "_warm_role_clients", self._load)
        self.provider.add_spawn_listener(on_spawned=self.announced.append)

    def _swap(self) -> MagicMock:
        swap = MagicMock()
        swap.role_ready.side_effect = lambda role: self.alive and role in self.loaded
        swap.is_live.side_effect = lambda: self.alive
        swap.answers.side_effect = lambda: self.alive
        return swap

    def _acquire(self, _root: object) -> bool:
        if self.fails:
            for role in _GROUPS:
                self.provider._failed_starts[role] = RuntimeError("no memory")
            raise RuntimeError("no memory")
        swaps = {group: self._swap() for group in set(_GROUPS.values())}
        with self.provider._lock:
            self.alive = True
            self.provider._swaps.update(swaps)
            self.provider._role_group.update(_GROUPS)
            self.provider._clients.update({r: [c] for r, c in self.clients.items()})
        return True

    def _load(self, role: WorkerRole, _clients: object) -> bool:
        self.loaded.add(role)
        return True

    def _load_chat(self, _clients: object) -> bool:
        return self._load(WorkerRole.CHAT, _clients)

    def work(self) -> None:
        """Run one piece of fleet work to its end."""
        with self.provider._lock:
            self.provider._build_wanted = True
            work = self.provider._start_fleet_work()
        try:
            work.result()
        except RuntimeError:
            assert self.fails

    def ask(self, role: WorkerRole) -> None:
        """One answered request of *role*, through the role's own pool."""

        def answer(_client: object) -> None:
            self.loaded.add(role)

        if role is WorkerRole.VISION:
            pool = dataclasses.replace(self.provider._live_vision_pool(None), wait=lambda: None)
            prov_mod._dispatch_vision(pool, answer)
            return
        pool = dataclasses.replace(self.provider._live_pool(role), wait=lambda: None)
        send = prov_mod._call_reserved if role is WorkerRole.CHAT else prov_mod._call_with_failover
        send(pool, answer)

    def ask_each(self) -> None:
        for role in _GROUPS:
            self.ask(role)

    def lose(self) -> None:
        self.alive = False
        self.loaded.clear()

    def replace_lost(self) -> None:
        lost = RuntimeError("connection refused")
        work = self.provider._replace_lost_fleet(lost, WorkerRole.EMBED, [])
        assert work is not None
        work.result()

    def evict(self) -> None:
        def drop_vision(**_kwargs: object) -> None:
            with self.provider._lock:
                self.provider._clients.pop(WorkerRole.VISION, None)
                self.provider._role_group.pop(WorkerRole.VISION, None)
                self.loaded.discard(WorkerRole.VISION)

        self.provider._reload_pass = drop_vision  # type: ignore[method-assign]
        self.provider._writes_wanted += 1
        with self.provider._lock:
            work = self.provider._start_fleet_work()
        work.result()


def _start(engines: _Engines) -> None:
    engines.work()
    engines.provider._preload_roles()


def _start_then_requests(engines: _Engines) -> None:
    engines.work()
    engines.ask_each()


def _rebuild(engines: _Engines) -> None:
    engines.lose()
    engines.replace_lost()


def _eviction(engines: _Engines) -> None:
    engines.evict()


def _failed_start(engines: _Engines) -> None:
    engines.fails = True
    engines.work()


def _other_lilbee(engines: _Engines) -> None:
    engines.loaded.update(_GROUPS)
    engines.work()


def _requests(engines: _Engines) -> None:
    engines.ask_each()


def _nothing(_engines: _Engines) -> None:
    return None


def _loaded_then_unloaded(engines: _Engines) -> None:
    """Fleet work, one answer of each role, then an idle unload, all before Status opens."""
    engines.work()
    engines.ask_each()
    engines.loaded.clear()


# What happens before Status opens, then each step the open screen reads after.
_CASES = [
    pytest.param(_nothing, (_start,), "running", id="start-with-preload"),
    pytest.param(_nothing, (_start_then_requests,), "running", id="start-then-requests"),
    pytest.param(_start, (_rebuild, _requests), "running", id="rebuild-after-a-loss"),
    pytest.param(_start, (_eviction,), "not started", id="eviction"),
    pytest.param(_nothing, (_failed_start,), "failed", id="failed-start"),
    pytest.param(_nothing, (_other_lilbee,), "running", id="server-of-another-lilbee"),
    pytest.param(_loaded_then_unloaded, (_requests,), "running", id="requests-after-idle-unload"),
]


class _StatusApp(LilbeeAppHost):
    CSS = ""

    def on_mount(self) -> None:
        self.push_screen(StatusScreen())


@pytest.fixture
def engines(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Engines]:
    for field, role in (
        ("chat_model", WorkerRole.CHAT),
        ("embedding_model", WorkerRole.EMBED),
        ("reranker_model", WorkerRole.RERANK),
        ("vision_model", WorkerRole.VISION),
    ):
        monkeypatch.setattr(cfg, field, _MODELS[role])
    served = [
        ServingStatus(role=role, model=model, engine="llama.cpp", version="1.0")
        for role, model in _MODELS.items()
    ]
    monkeypatch.setattr("lilbee.cli.tui.screens.status.serving_roles", lambda: served)
    monkeypatch.setattr(EngineAssignment, "for_role", lambda self, role: None)
    store = MagicMock()
    store.get_sources.return_value = []
    store.count_sources.return_value = 0
    store.source_summary.return_value = SourceSummary(0, 0, {}, [])
    store.partly_read_sources.return_value = ({}, 0)
    stand_in = _Engines(monkeypatch)
    router = RoutingProvider()
    router._local = stand_in.provider
    set_services(make_mock_services(provider=router, store=store))
    yield stand_in
    set_services(None)


def _lines(app: LilbeeAppHost) -> list[str]:
    text = str(app.screen.query_one("#config-info", Static).render())
    return [" ".join(line.split()) for line in text.splitlines() if line.strip()]


def _count_repaints(app: LilbeeAppHost) -> list[object]:
    """Every later repaint of the open screen's configuration block."""
    info = app.screen.query_one("#config-info", Static)
    painted: list[object] = []
    update = info.update

    def counted(content: Any = "") -> None:
        painted.append(content)
        update(content)

    info.update = counted  # type: ignore[method-assign]
    return painted


async def _read(pilot: Any, app: LilbeeAppHost) -> list[str]:
    await app.workers.wait_for_complete()
    assert await wait_until(pilot, lambda: bool(_lines(app)), timeout=10)
    await pilot.pause()
    await app.workers.wait_for_complete()
    await pilot.pause()
    return _lines(app)


@pytest.mark.parametrize(("before", "steps", "expected"), _CASES)
async def test_an_open_status_screen_says_what_a_new_one_says(
    engines: _Engines, request: pytest.FixtureRequest, before: Any, steps: Any, expected: str
) -> None:
    await asyncio.to_thread(before, engines)
    app = _StatusApp()
    async with app.run_test(size=(160, 50)) as pilot:
        assert await wait_until(pilot, lambda: isinstance(app.screen, StatusScreen), timeout=5)
        await _read(pilot, app)
        engines.provider.add_spawn_listener(on_spawned=app._on_worker_spawned)
        engines.announced.clear()

        repaints = _count_repaints(app)
        for step in steps:
            await asyncio.to_thread(step, engines)
            await pilot.pause()
            shown = await _read(pilot, app)
        case = request.node.callspec.id
        print(f"CASE {case} announced={len(engines.announced)} repaints={len(repaints)}")

        await app.switch_screen(StatusScreen())
        fresh = await _read(pilot, app)
        for old, new in zip(shown, fresh, strict=False):
            if old != new:
                print(f"WRONG {case}: open [{old}] fresh [{new}]")
        assert shown == fresh
        assert any(expected in line for line in fresh)


def test_requests_of_a_running_role_announce_it_once(engines: _Engines) -> None:
    engines.work()
    engines.announced.clear()
    for _ in range(3):
        engines.ask(WorkerRole.EMBED)
    assert engines.announced == [WorkerRole.EMBED]


def test_two_requests_at_once_after_a_rebuild_announce_the_role_once(
    engines: _Engines,
) -> None:
    engines.work()
    engines.provider.role_state(WorkerRole.EMBED)
    engines.lose()
    engines.replace_lost()
    engines.provider.role_state(WorkerRole.EMBED)
    engines.announced.clear()
    both = threading.Barrier(2)

    def request() -> None:
        both.wait(timeout=5)
        engines.ask(WorkerRole.EMBED)

    threads = [threading.Thread(target=request) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert engines.announced == [WorkerRole.EMBED]


def test_the_read_of_one_provider_does_not_silence_another(
    engines: _Engines, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = _Engines(monkeypatch)
    engines.work()
    library.work()
    engines.ask(WorkerRole.EMBED)
    library.announced.clear()
    library.ask(WorkerRole.EMBED)
    assert library.announced == [WorkerRole.EMBED]


def test_a_read_that_says_not_running_makes_the_next_answer_announce(engines: _Engines) -> None:
    engines.work()
    engines.ask(WorkerRole.EMBED)
    engines.loaded.clear()
    engines.provider.role_state(WorkerRole.EMBED)
    engines.announced.clear()
    engines.ask(WorkerRole.EMBED)
    assert engines.announced == [WorkerRole.EMBED]
