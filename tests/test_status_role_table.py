"""What an open Status screen says about each role, after each thing the engines do."""

from __future__ import annotations

import asyncio
import io
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image
from textual.pilot import Pilot
from textual.widgets import Static

from lilbee.app.services import set_services
from lilbee.app.status import ServingStatus
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens import status
from lilbee.cli.tui.screens.settings import SettingsScreen
from lilbee.cli.tui.screens.status import StatusScreen
from lilbee.core.config import cfg
from lilbee.data.store import SourceSummary
from lilbee.modelhub.model_info import ModelArchInfo
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.engines.choice import EngineAssignment
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from lilbee.providers.routing_provider import RoutingProvider
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.conftest import make_mock_services

CHAT, EMBED = WorkerRole.CHAT, WorkerRole.EMBED
RERANK, VISION = WorkerRole.RERANK, WorkerRole.VISION
ROLES = (CHAT, EMBED, RERANK, VISION)
FIELDS = {
    CHAT: "chat_model",
    EMBED: "embedding_model",
    RERANK: "reranker_model",
    VISION: "vision_model",
}
GROUPS = {
    CHAT: SwapGroup.CHAT,
    EMBED: SwapGroup.EMBED,
    RERANK: SwapGroup.EMBED,
    VISION: SwapGroup.CHAT,
}
MODELS = {role: f"org/{role.value}repo/{role.value}weights.gguf" for role in ROLES}
RUN, OFF, BAD = msg.STATUS_ROLE_RUNNING, msg.STATUS_ROLE_NOT_STARTED, msg.STATUS_ROLE_FAILED

# The screen reads the roles this often here, in place of every 2 s.
INTERVAL_S = 0.1
SETTLE_S = 5 * INTERVAL_S
WAIT_S = 10.0

Shown = dict[WorkerRole, str]


def _png() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (8, 8)).save(out, "PNG")
    return out.getvalue()


class Engines:
    """A real FleetProvider over stand-in servers; a model is ready once something loads it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.provider = FleetProvider()
        self.monkeypatch = monkeypatch
        self.loaded: set[WorkerRole] = set()
        self.broken = False
        self.alive = True
        self.no_start = False
        self.probe_s = 0.0
        self.clients = {role: self._client(role) for role in ROLES}
        monkeypatch.setattr(self.provider, "_acquire_engine", self._acquire)
        monkeypatch.setattr(self.provider, "_read_reports", lambda role, clients: None)
        monkeypatch.setattr(self.provider, "embed_train_window", lambda: None)
        monkeypatch.setattr(self.provider, "_prewarm_chat_weights", lambda: None)
        monkeypatch.setattr(self.provider, "_serve_vision_on_request", lambda: None)
        monkeypatch.setattr(prov_mod, "_warm_role", self._warm)
        monkeypatch.setattr(prov_mod, "_vision_call", lambda *a, **k: self._load(VISION, "text"))

    def _client(self, role: WorkerRole) -> MagicMock:
        client = MagicMock(in_flight=0, healthy=True, restart_message=None, model_ref=MODELS[role])
        client.embed.side_effect = lambda *a, **k: self._load(role, [[0.0]])
        client.rerank.side_effect = lambda *a, **k: self._load(role, [0.5])
        client.count_tokens.side_effect = lambda *a, **k: self._load(role, 1)
        return client

    def _load(self, role: WorkerRole, answer: Any) -> Any:
        if self.broken:
            raise RuntimeError("the model did not load")
        self.loaded.add(role)
        self.provider._load_answered(role, MODELS[role])  # as the real client reports it
        return answer

    def _warm(self, role: WorkerRole, _client: object) -> None:
        if role is not VISION:  # vision loads on its first page
            self._load(role, None)

    def _ready(self, role: WorkerRole) -> bool:
        time.sleep(self.probe_s)
        return self.alive and role in self.loaded

    def _swap(self) -> MagicMock:
        swap = MagicMock(bound=False)
        swap.role_ready.side_effect = self._ready
        swap.is_live.side_effect = lambda: self.alive
        swap.answers.side_effect = lambda: self.alive
        return swap

    def _acquire(self, _root: object) -> bool:
        if self.no_start:
            for role in ROLES:
                self.provider._failed_starts[role] = RuntimeError("no memory")
            raise RuntimeError("no memory")
        swaps = {group: self._swap() for group in set(GROUPS.values())}
        with self.provider._lock:
            self.alive = True
            self.provider._swaps.update(swaps)
            self.provider._role_group.update(GROUPS)
            self.provider._clients.update({role: [c] for role, c in self.clients.items()})
        return True

    def build(self) -> None:
        with self.provider._lock:
            self.provider._build_wanted = True
            work = self.provider._start_fleet_work()
        if self.no_start:
            with pytest.raises(RuntimeError, match="no memory"):
                work.result()
        else:
            work.result()

    def preload(self) -> None:
        self.provider._preload_roles()

    def start(self) -> None:
        self.build()
        self.preload()

    def all_run(self) -> None:
        self.start()
        self.ask(VISION)

    def warm_breaks(self) -> None:
        self.broken = True
        self.start()

    def start_fails(self) -> None:
        self.no_start = True
        self.build()

    def ask(self, role: WorkerRole) -> None:
        """One request of *role*; it fails while the engines are broken."""
        if self.broken:
            with pytest.raises(RuntimeError, match="did not load"):
                self._send(role)
        else:
            self._send(role)

    def _send(self, role: WorkerRole) -> None:
        if role is EMBED:
            self.provider.embed(["hi"])
        elif role is RERANK:
            self.provider.rerank("q", ["a"])
        elif role is VISION:
            self.provider.vision_ocr(_png(), str(cfg.vision_model))
        else:
            with self.provider._lazy_warm_scope():
                pool = self.provider._live_pool(CHAT)
                prov_mod._call_reserved(pool, lambda client: self._load(CHAT, "ok"))

    def ask_each(self) -> None:
        for role in ROLES:
            self.ask(role)

    def broken_requests(self) -> None:
        """Each role fails its first request; the engines are good again after it."""
        self.build()
        self.broken = True
        self.ask_each()
        self.broken = False

    def repaired(self) -> None:
        self.broken_requests()
        self.ask_each()

    def repaired_after_a_failed_warm(self) -> None:
        self.warm_breaks()
        self.broken = False
        self.ask_each()

    def broken_after_the_build(self) -> None:
        self.build()
        self.broken = True

    def idle_unload(self) -> None:
        self.loaded.clear()

    def all_run_then_unload(self) -> None:
        self.all_run()
        self.idle_unload()

    def chat_server_dies(self) -> None:
        self.loaded.discard(CHAT)

    def router_dies(self) -> None:
        self.alive = False
        self.loaded.clear()

    def router_dies_after_all_ran(self) -> None:
        self.all_run()
        self.router_dies()

    def replaced(self) -> None:
        work = self.provider._replace_lost_fleet(RuntimeError("refused"), EMBED, [])
        assert work is not None
        work.result()

    def _step(self, step: Callable[[], None]) -> None:
        """Run *step* as the one step of a piece of fleet work, with no settings change."""
        steps = iter([step])
        with self.monkeypatch.context() as patch:
            patch.setattr(self.provider, "_next_fleet_step", lambda: next(steps, None))
            self.provider._run_fleet_work()

    def evict_vision(self) -> None:
        def drop() -> None:
            with self.provider._lock:
                self.provider._clients.pop(VISION, None)
                self.provider._role_group.pop(VISION, None)
            self.loaded.discard(VISION)

        self._step(drop)

    def stop(self) -> None:
        def drop() -> None:
            self.provider._drop_swap_refs()
            self.loaded.clear()

        self._step(drop)

    def loaded_by_another_lilbee(self) -> None:
        self.loaded.update(ROLES)
        self.build()


Event = Callable[[Engines], None]


def _nothing(_engines: Engines) -> None:
    return None


def _ask(role: WorkerRole) -> Event:
    return lambda engines: engines.ask(role)


def _all(word: str) -> Shown:
    return dict.fromkeys(ROLES, word)


def _each(word: str, before: str) -> list[tuple[Event, Shown]]:
    """One request of each role in turn: its word becomes *word*, the later roles wait."""
    steps, now = [], _all(before)
    for role in ROLES:
        now = {**now, role: word}
        steps.append((_ask(role), now))
    return steps


E = Engines
WARM = {**_all(RUN), VISION: OFF}
# What happens before Status opens, then each event of the open screen with the words it shows.
CASES: dict[str, tuple[Event, list[tuple[Event, Shown]]]] = {
    "start-then-preload": (_nothing, [(E.build, _all(OFF)), (E.preload, WARM)]),
    "start-then-requests": (_nothing, [(E.build, _all(OFF)), *_each(RUN, OFF)]),
    "warm-fails": (_nothing, [(E.warm_breaks, {**_all(BAD), VISION: OFF})]),
    "first-request-fails": (E.broken_after_the_build, _each(BAD, OFF)),
    "answer-after-a-failure": (E.broken_requests, _each(RUN, BAD)),
    "unload-after-a-repair": (E.repaired, [(E.idle_unload, _all(OFF))]),
    "unload-after-a-failed-warm": (
        E.repaired_after_a_failed_warm,
        [(E.idle_unload, _all(OFF))],
    ),
    "rebuild-after-a-loss": (
        E.router_dies_after_all_ran,
        [(E.replaced, _all(OFF)), *_each(RUN, OFF)],
    ),
    "eviction": (E.all_run, [(E.evict_vision, WARM)]),
    "stop": (E.all_run, [(E.stop, _all(OFF))]),
    "failed-start": (_nothing, [(E.start_fails, _all(BAD))]),
    "server-of-another-lilbee": (_nothing, [(E.loaded_by_another_lilbee, _all(RUN))]),
    "requests-after-an-unload": (E.all_run_then_unload, _each(RUN, OFF)),
    "idle-unload": (E.all_run, [(E.idle_unload, _all(OFF))]),
    "chat-server-dies": (E.all_run, [(E.chat_server_dies, {**_all(RUN), CHAT: OFF})]),
    "router-dies": (E.all_run, [(E.router_dies, _all(BAD))]),
}


class _StatusApp(LilbeeAppHost):
    CSS = ""

    def on_mount(self) -> None:
        self.push_screen(StatusScreen())


@pytest.fixture
def engines(monkeypatch: pytest.MonkeyPatch) -> Iterator[Engines]:
    for role in ROLES:
        monkeypatch.setattr(cfg, FIELDS[role], MODELS[role])
    served = [
        ServingStatus(role=role, model=model, engine="llama.cpp", version="1.0")
        for role, model in MODELS.items()
    ]
    monkeypatch.setattr(status, "serving_roles", lambda: served)
    monkeypatch.setattr(status, "_ROLE_READ_INTERVAL_S", INTERVAL_S)
    monkeypatch.setattr(EngineAssignment, "for_role", lambda self, role: None)
    store = MagicMock()
    store.get_sources.return_value = []
    store.count_sources.return_value = 0
    store.source_summary.return_value = SourceSummary(0, 0, {}, [])
    store.partly_read_sources.return_value = ({}, 0)
    stand_in = Engines(monkeypatch)
    router = RoutingProvider()
    router._local = stand_in.provider
    set_services(make_mock_services(provider=router, store=store))
    yield stand_in
    set_services(None)


def _shown(app: LilbeeAppHost) -> Shown:
    """The word of each role on the line that names its model."""
    lines = str(app.screen.query_one("#config-info", Static).render()).splitlines()
    shown: Shown = {}
    for role, model in MODELS.items():
        line = next((line for line in lines if model in line), "")
        shown[role] = next((word for word in (RUN, OFF, BAD) if word in line), "")
    return shown


async def _open(pilot: Pilot[Any], app: LilbeeAppHost, engines: Engines) -> None:
    """Wait for the first role read, then connect the app as its own start does."""
    assert await wait_until(pilot, lambda: isinstance(app.screen, StatusScreen), timeout=WAIT_S)
    assert await wait_until(pilot, lambda: all(_shown(app).values()), timeout=WAIT_S)
    engines.provider.add_spawn_listener(
        on_spawning=app._on_worker_spawning, on_spawned=app._on_worker_spawned
    )


async def _shows(pilot: Pilot[Any], app: LilbeeAppHost, want: Shown) -> None:
    """Wait for *want*, then see that later reads keep it."""
    await wait_until(pilot, lambda: _shown(app) == want, timeout=WAIT_S)
    assert _shown(app) == want
    await pilot.pause(SETTLE_S)
    assert _shown(app) == want


def _count_repaints(app: LilbeeAppHost, monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Every later repaint of the open screen's configuration block."""
    info = app.screen.query_one("#config-info", Static)
    painted: list[object] = []
    update = info.update

    def counted(content: Any = "") -> None:
        painted.append(content)
        update(content)

    monkeypatch.setattr(info, "update", counted)
    return painted


def _count_reads(monkeypatch: pytest.MonkeyPatch) -> list[WorkerRole]:
    """Every later role read of a screen."""
    reads: list[WorkerRole] = []
    read = RoutingProvider.role_state

    def counted(self: RoutingProvider, role: WorkerRole) -> Any:
        reads.append(role)
        return read(self, role)

    monkeypatch.setattr(RoutingProvider, "role_state", counted)
    return reads


@pytest.mark.parametrize("case", CASES)
async def test_an_open_status_screen_follows_each_event(engines: Engines, case: str) -> None:
    before, steps = CASES[case]
    await asyncio.to_thread(before, engines)
    app = _StatusApp()
    async with app.run_test(size=(160, 50)) as pilot:
        await _open(pilot, app, engines)
        for step, want in steps:
            await asyncio.to_thread(step, engines)
            await _shows(pilot, app, want)


async def test_a_probe_slower_than_the_interval_still_shows(engines: Engines) -> None:
    await asyncio.to_thread(engines.build)
    app = _StatusApp()
    async with app.run_test(size=(160, 50)) as pilot:
        await _open(pilot, app, engines)
        engines.probe_s = 1.5 * INTERVAL_S
        engines.loaded.update(ROLES)
        await _shows(pilot, app, _all(RUN))


async def test_a_slow_read_of_the_model_details_does_not_stop_the_role_reads(
    engines: Engines, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()

    def slow() -> ModelArchInfo:
        release.wait(WAIT_S * 2)
        return ModelArchInfo()

    monkeypatch.setattr(status, "get_model_architecture", slow)
    await asyncio.to_thread(engines.build)
    app = _StatusApp()
    async with app.run_test(size=(160, 50)) as pilot:
        try:
            await _open(pilot, app, engines)
            engines.loaded.update(ROLES)
            await _shows(pilot, app, _all(RUN))
            details = [w for w in app.screen.workers if w.name == status._WORKER_FETCH_ARCH]
            assert any(worker.is_running for worker in details)
        finally:
            release.set()


async def test_an_open_screen_reads_again_and_repaints_only_a_change(
    engines: Engines, monkeypatch: pytest.MonkeyPatch
) -> None:
    await asyncio.to_thread(engines.all_run)
    app = _StatusApp()
    async with app.run_test(size=(160, 50)) as pilot:
        await _open(pilot, app, engines)
        await _shows(pilot, app, _all(RUN))
        painted, reads = _count_repaints(app, monkeypatch), _count_reads(monkeypatch)
        for role in ROLES * 5:
            await asyncio.to_thread(engines.ask, role)
        assert await wait_until(pilot, lambda: len(reads) >= 3 * len(ROLES), timeout=WAIT_S)
        assert painted == []


async def test_a_hidden_screen_reads_nothing_and_reads_at_once_when_it_returns(
    engines: Engines, monkeypatch: pytest.MonkeyPatch
) -> None:
    await asyncio.to_thread(engines.all_run)
    app = _StatusApp()
    async with app.run_test(size=(160, 50)) as pilot:
        await _open(pilot, app, engines)
        await app.push_screen(SettingsScreen())
        await pilot.pause(SETTLE_S)  # a read that began before the push ends
        reads = _count_reads(monkeypatch)
        await pilot.pause(SETTLE_S)
        assert reads == []
        engines.idle_unload()
        app.pop_screen()
        await _shows(pilot, app, _all(OFF))


async def test_a_tick_while_the_app_closes_reads_nothing(
    engines: Engines, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _StatusApp()
    async with app.run_test(size=(160, 50)) as pilot:
        await _open(pilot, app, engines)
        await pilot.pause(SETTLE_S)
        screen = app.screen
        assert isinstance(screen, StatusScreen)
        fetch = MagicMock()
        with monkeypatch.context() as closing:
            closing.setattr(screen, "_fetch_runtime_worker", fetch)
            # A closing app takes every screen off its stack before the last timer stops.
            closing.setitem(app._screen_stacks, app.current_mode, [])
            screen._read_roles_again()
            screen._on_settings_changed(("chat_model", MODELS[CHAT]))
        fetch.assert_not_called()


async def test_the_loading_hint_stays_from_the_start_to_the_end_of_a_load(
    engines: Engines, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engines start and other roles answer while the chat model still loads."""
    loading, release = threading.Event(), threading.Event()

    def slow_load(_clients: object) -> bool:
        loading.set()
        return release.wait(WAIT_S)

    monkeypatch.setattr(engines.provider, "_warm_chat_role", slow_load)
    app = _StatusApp()
    async with app.run_test(size=(160, 50)) as pilot:
        await _open(pilot, app, engines)
        await asyncio.to_thread(engines.build)
        load = asyncio.create_task(asyncio.to_thread(engines.preload))
        try:
            assert await wait_until(pilot, loading.is_set, timeout=WAIT_S)
            await asyncio.to_thread(engines.build)
            await asyncio.to_thread(engines.ask, EMBED)
            await pilot.pause(SETTLE_S)
            assert CHAT.value in app.task_bar.spawning_roles
        finally:
            release.set()
            await load
        assert await wait_until(pilot, lambda: not app.task_bar.spawning_roles, timeout=WAIT_S)


async def test_a_load_that_raises_clears_the_loading_hint(
    engines: Engines, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        engines.provider, "_warm_chat_role", MagicMock(side_effect=RuntimeError("unexpected"))
    )
    app = _StatusApp()
    async with app.run_test(size=(160, 50)) as pilot:
        await _open(pilot, app, engines)
        hinted = MagicMock(wraps=app.task_bar.mark_role_spawning)
        monkeypatch.setattr(app.task_bar, "mark_role_spawning", hinted)
        await asyncio.to_thread(engines.build)
        with pytest.raises(RuntimeError, match="unexpected"):
            await asyncio.to_thread(engines.preload)
        hinted.assert_any_call(CHAT.value)
        assert await wait_until(pilot, lambda: not app.task_bar.spawning_roles, timeout=WAIT_S)


def test_only_a_load_calls_the_spawn_listeners(engines: Engines) -> None:
    told: list[WorkerRole] = []
    engines.provider.add_spawn_listener(on_spawning=told.append, on_spawned=told.append)
    engines.build()
    engines.ask_each()
    engines.idle_unload()
    engines.broken = True
    engines.ask_each()
    engines.evict_vision()
    assert told == []
    engines.broken = False
    engines.preload()
    assert sorted(told) == sorted([CHAT, EMBED, RERANK] * 2)
