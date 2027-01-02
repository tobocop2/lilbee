"""Tests for FleetProvider routing and llama-swap lifecycle."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import errno
import gc
import json
import logging
import os
import re
import socket
import struct
import threading
import time
from collections.abc import Callable, Coroutine, Generator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock
from unittest.mock import MagicMock

import httpx
import pytest

from lilbee.core.client_text import full_text
from lilbee.core.config import cfg
from lilbee.core.config.enums import OcrMode
from lilbee.data.extract.backends import tokenizer as tokenizer_module
from lilbee.providers.base import (
    VISION_PAGE_CUT_ERROR,
    VISION_PAGE_UNKNOWN_FINISH_ERROR,
    ChatResult,
    FinishReason,
    NoAnswerError,
    ProviderError,
    ProviderErrorKind,
)
from lilbee.providers.fleet import count_gate as count_gate_mod
from lilbee.providers.fleet import planning as planning_mod
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.client import LlamaServerClient, ModelRefusedError
from lilbee.providers.fleet.count_gate import ChatCountGate
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.llama import LlamaCppAdapter
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.launch import CtxLimit, CtxStep, InstanceLaunch
from lilbee.providers.fleet.placement import LowFreeMemory
from lilbee.providers.fleet.provider import FleetProvider, _least_in_flight
from lilbee.providers.fleet.rerank_pair import RerankPair
from lilbee.providers.fleet.swap_manager import EngineLifetime, EngineReadiness, MemberModels
from lilbee.providers.roles import RerankMode, WorkerRole
from lilbee.providers.routing_provider import RoutingProvider
from lilbee.providers.warm_progress import ModelAdvice, WarmLease, WarmPhase
from lilbee.providers.windowing import _CHARACTERS, _message_tokens, fit_chat_window
from lilbee.retrieval.query.compaction import compaction_due
from lilbee.runtime.daemon_call import DaemonCall
from tests._async_wait import poll_until
from tests._engine_users import as_other_process
from tests._exit_probe import assert_probe_exits
from tests._fleet_engines import engines_for_all_roles, stub_engine_book
from tests._prior_run import request_keep_warm_in_prior_run
from tests._recorded_waits import recording_limits
from tests._request_loop import run_queued_steps
from tests._router_release import ROUTER, router_reports
from tests.conformance.fake_adapter import FAKE

_GB = 1024**3
_real_plan_all_launches = planning_mod.plan_all_launches


@pytest.fixture(autouse=True)
def reaper_ensures(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Record each bind's reaper check; a real one would launch a reaper process."""
    asked: list[Path] = []

    def _ensure(engine_dir: Path) -> bool:
        asked.append(engine_dir)
        return True

    monkeypatch.setattr(prov_mod, "ensure_engine_reaper", _ensure)
    return asked


def _fake_client(in_flight: int = 0) -> MagicMock:
    client = MagicMock()
    client.in_flight = in_flight
    client.restart_message = None
    # A llama-server client: its engine names no device route, so a warm sends its load.
    client.needs_device_check = False
    # The fleet names each client by the model of its launch; an embed call checks the name.
    client.model_ref = cfg.embedding_model
    return client


def _page_reply(text: str) -> ChatResult:
    """A vision reply that ended on its own, as the abortable chat returns it."""
    return ChatResult(text=text, tool_calls=(), finish_reason=FinishReason.STOP)


def _pool(*members: object) -> prov_mod._LivePool:
    """A live pool over fixed *members*, the shape the routing helpers take."""
    return prov_mod._LivePool(threading.RLock(), lambda: list(members), lambda: None)


def _fake_launch(
    role: WorkerRole,
    *,
    model: str = "",
    slots: int = 1,
    ctx: int = 0,
    weights_bytes: int = 0,
    read_bytes_per_s: int = 0,
    replica: int = 0,
    built_ctx_target: int = 0,
) -> MagicMock:
    launch = MagicMock()
    launch.role = role
    launch.settings = ""
    launch.model = model or f"model-{role.value}"
    launch.slots = slots
    launch.ctx = ctx
    launch.weights_bytes = weights_bytes
    launch.read_bytes_per_s = read_bytes_per_s
    launch.replica = replica
    launch.built_ctx_target = built_ctx_target
    launch.token_cap = None
    return launch


class _FakeSwap:
    """A stand-in SwapManager recording lifecycle calls; ready roles are settable."""

    api_key: str | None = None

    def __init__(self) -> None:
        self.started: list[list] = []
        self.peers_given: list[object] = []  # the peers argument of each start
        self.reaps = 0
        self.reloads = 0
        self.shutdowns = 0
        self.ready: set[WorkerRole] = set()
        self.running = True
        self.ready_records = 0
        # Each report read: the ids it was given and the thread it ran on.
        self.claimed: list[tuple[list[str], str]] = []
        self.loaded_reads: list[tuple[list[str], str]] = []
        self.read_done = threading.Event()
        self.bound = False  # bound to a shared engine (set by the adopt/bind path)
        self.lifetime: EngineLifetime | None = None  # set by start()
        self.log_path = Path("/engine/logs/llama-swap-fake.log")

    def reap_stale(self) -> None:
        self.reaps += 1

    def start(self, launches: list, **kwargs: object) -> None:
        self.started.append(launches)
        self.peers_given.append(kwargs.get("peers"))
        self.lifetime = kwargs.get("lifetime")
        self.ttl_seconds = kwargs.get("ttl_seconds")
        self.origin = kwargs.get("origin")
        self.running = True

    def restamp(self, origin: object) -> None:
        self.origin = origin

    def endpoint(self) -> str:
        return "http://fake-endpoint"

    def is_live(self) -> bool:
        # Default: the fake swap is considered live so existing tests that have
        # an empty client pool still raise ProviderError, not trigger a rebuild.
        return True

    def role_ready(self, role: WorkerRole) -> bool:
        return role in self.ready

    def record_ready(self) -> None:
        self.ready_records += 1

    def claim_loaded(self, model_ids):
        ids = list(model_ids)
        self.claimed.append((ids, threading.current_thread().name))

        def read() -> None:
            self.loaded_reads.append((ids, threading.current_thread().name))
            self.read_done.set()

        return read

    def health_warnings(self) -> list:
        return []

    def reload(self, launches: list) -> None:
        self.reloads += 1

    def shutdown(self) -> None:
        self.shutdowns += 1
        self.running = False


_LOW_GIB = 1 << 30


@pytest.fixture(autouse=True)
def _no_real_probe(monkeypatch, tmp_path_factory):
    """No test in this module may probe real hardware, resolve real binaries, or
    touch the real per-user machine engine slot.

    capture_plan_probe and placeable_total_vram both resolve the engine binary
    and spawn device probes; on a host without the bundled engine (CI) they raise,
    and on a dev box they silently probe the real GPUs. refresh_plan_devices
    spawns one too when an earlier test in the worker left a snapshot behind, and
    that spawn never returns under a test that replaces threading.Thread.
    machine_engine_dir would otherwise let parallel tests collide on one real
    directory. Tests that exercise these override the stubs with their own
    recorders; placeability is stubbed true so a configured role is placeable
    unless a test says otherwise.
    """
    monkeypatch.setattr(planning_mod, "capture_plan_probe", lambda engine: {})
    monkeypatch.setattr(planning_mod, "refresh_plan_devices", lambda engine: None)
    monkeypatch.setattr(planning_mod, "assert_engine_probeable", lambda engine: None)
    monkeypatch.setattr(planning_mod, "placeable_total_vram", lambda engine: 0)
    monkeypatch.setattr(
        planning_mod, "role_model_placeable", lambda _role, _ref, _vram, *, engine: True
    )
    mslot = tmp_path_factory.mktemp("machine-slot")
    monkeypatch.setattr(prov_mod, "machine_engine_dir", lambda: mslot)
    # The suite's subject is fleet mechanics, not model selection: pin sample
    # refs so the chat/embed roles enroll in plans (defaults are unconfigured).
    monkeypatch.setattr(cfg, "chat_model", "owner/chat-GGUF/chat.Q4_K_M.gguf")
    monkeypatch.setattr(cfg, "embedding_model", "owner/embed-GGUF/embed.Q8_0.gguf")


def _install_engine(
    monkeypatch, tmp_path: Path, *, launches: list, swap: _FakeSwap | None = None
) -> _FakeSwap:
    """Patch the swap, client, planner, and ladder so _ensure_fleet builds fakes.

    The machine slot points at a fresh dir under the test's tmp_path, so tests
    never touch the real per-user engine slot and leave nothing behind, and
    stop_engine is inert (fakes own no processes).
    """
    import tempfile

    swap = swap or _FakeSwap()
    machine = Path(tempfile.mkdtemp(prefix="lilbee-test-slot-", dir=tmp_path))
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _data_dir, _group: swap)
    monkeypatch.setattr(prov_mod, "machine_engine_dir", lambda: machine)
    monkeypatch.setattr(prov_mod, "engine_pin", lambda: "test-pin")
    monkeypatch.setattr(prov_mod, "engine_readiness", lambda _s, *, now: EngineReadiness.READY)
    monkeypatch.setattr(prov_mod, "stop_engine", lambda _d: None)
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _data_dir, **_kw: None)
    monkeypatch.setattr(planning_mod, "capture_plan_probe", lambda engine: {})
    monkeypatch.setattr(
        prov_mod, "LlamaServerClient", lambda _endpoint, _model, **_kw: _fake_client()
    )
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(tuple(launches)),
    )
    return swap


@pytest.fixture
def engine_installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Plant a llama-server the conftest engine seal cannot hide.

    An empty pool means something different with and without an engine, so a test
    about the server state has to say which one it is standing in.
    """
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    monkeypatch.setattr(cfg, "llama_server_path", str(binary))
    return binary


def _run_work(p: FleetProvider) -> None:
    """Run the fleet work for one write on this thread, where its failure raises."""
    p._writes_wanted += 1
    p._run_fleet_work()


def _provider_with_clients(clients: dict[WorkerRole, list[MagicMock]]) -> FleetProvider:
    """A provider with a fake swap already up and a client pool per role (no real start)."""
    p = FleetProvider()
    # Non-empty so _ensure_fleet short-circuits; roles without clients still error.
    roles = list(clients) or [WorkerRole.CHAT]
    p._role_group = {role: SwapGroup(role.value) for role in roles}
    p._swaps = {SwapGroup(role.value): _FakeSwap() for role in roles}
    p._clients = {role: list(cs) for role, cs in clients.items() if cs}
    return p


def test_warm_up_pool_rechecks_warming_after_readiness_probe(monkeypatch) -> None:
    # The readiness probe runs off the lock; if a concurrent warm starts during
    # it, the re-check under the lock abandons this dispatch so no second warm
    # thread spawns.
    p = FleetProvider()
    group = SwapGroup(WorkerRole.CHAT.value)
    p._role_group = {WorkerRole.CHAT: group}
    p._asked_roles = set(WorkerRole)
    p._swaps = {group: _FakeSwap()}  # fleet up, role cold
    kicked = _stub_warm_thread(monkeypatch)

    def _probe_then_a_warm_wins_the_race() -> bool:
        p._eager_warm = _running_warm_thread()  # a sibling warm started while we were probing
        return False

    monkeypatch.setattr(p, "_roles_ready", _probe_then_a_warm_wins_the_race)
    p.warm_up_pool()

    assert not kicked, "the re-check must abandon this dispatch, not start a second warm"


def test_warm_up_pool_skips_the_readiness_probe_while_a_warm_thread_lives(monkeypatch) -> None:
    # The probe may reach the proxy, so a live warm thread ends the call before it runs.
    p = FleetProvider()
    group = SwapGroup(WorkerRole.CHAT.value)
    p._role_group = {WorkerRole.CHAT: group}
    p._asked_roles = set(WorkerRole)
    p._swaps = {group: _FakeSwap()}  # fleet up, role cold: only the guard stops a probe
    p._eager_warm = _running_warm_thread()
    kicked = _stub_warm_thread(monkeypatch)
    probes: list[bool] = []
    monkeypatch.setattr(p, "_roles_ready", lambda: probes.append(True) or False)

    p.warm_up_pool()

    assert probes == [], "a live warm thread must end the call before the readiness probe"
    assert not kicked


def _stub_warm_thread(monkeypatch) -> list[dict]:
    """Replace the warm-up daemon thread with a recorder; return the kicked list."""
    kicked: list[dict] = []

    def make(**kw):
        thread = SimpleNamespace(
            ident=None,
            join=lambda timeout=None: None,
            is_alive=lambda: thread.ident is not None,
        )

        def start() -> None:
            thread.ident = len(kicked) + 1
            kicked.append(kw)

        thread.start = start
        return thread

    monkeypatch.setattr(prov_mod.threading, "Thread", make)
    return kicked


def _running_warm_thread() -> SimpleNamespace:
    """A stand-in warm thread that reports itself alive."""
    return SimpleNamespace(ident=1, is_alive=lambda: True)


def test_warm_up_pool_rewarms_when_fleet_up_but_role_unloaded(monkeypatch) -> None:
    # llama-swap idle-unloads a model (ttl) by stopping only the llama-server
    # child; the swap handle stays in _swaps while the role goes cold. A prompt
    # sent into that gap must re-warm so llama-swap reloads on demand, not bounce
    # forever on a stale "swap exists therefore ready" assumption.
    p = FleetProvider()
    group = SwapGroup(WorkerRole.CHAT.value)
    p._role_group = {WorkerRole.CHAT: group}
    p._swaps = {group: _FakeSwap()}  # ready set empty -> role_ready False
    kicked = _stub_warm_thread(monkeypatch)

    p.warm_up_pool()

    assert kicked, "warm_up_pool must re-warm a cold role even while its swap is up"
    assert p.warm_pending() is True


def _thread_whose_start_raises_then_works(kicked: list[dict], failure: BaseException):
    starts = iter([failure, None])

    def make(**kw):
        def start() -> None:
            outcome = next(starts)
            if outcome is not None:
                raise outcome
            thread.ident = len(kicked) + 1
            kicked.append(kw)

        thread = SimpleNamespace(ident=None, is_alive=lambda: thread.ident is not None)
        thread.start = start
        return thread

    return make


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("can't start new thread"), KeyboardInterrupt(), SystemExit(1)],
    ids=["runtime-error", "keyboard-interrupt", "system-exit"],
)
def test_warm_up_pool_retries_after_the_warm_thread_fails_to_start(monkeypatch, failure) -> None:
    p = FleetProvider()
    kicked: list[dict] = []
    monkeypatch.setattr(
        prov_mod.threading, "Thread", _thread_whose_start_raises_then_works(kicked, failure)
    )

    with pytest.raises(type(failure)):
        p.warm_up_pool()
    assert p.warm_pending() is False

    p.warm_up_pool()

    assert len(kicked) == 1
    assert kicked[0]["daemon"] is True
    assert p.warm_pending() is True


def test_warm_up_pool_retries_after_a_failed_start_that_follows_an_earlier_warm(
    monkeypatch,
) -> None:
    p = FleetProvider()
    kicked: list[dict] = []
    starts = iter([None, RuntimeError("can't start new thread"), None])

    def make(**kw):
        thread = SimpleNamespace(
            ident=None, join=lambda timeout=None: None, is_alive=lambda: thread.ident is not None
        )

        def start() -> None:
            outcome = next(starts)
            if outcome is not None:
                raise outcome
            thread.ident = len(kicked) + 1
            kicked.append(kw)

        thread.start = start
        return thread

    monkeypatch.setattr(prov_mod.threading, "Thread", make)
    p.warm_up_pool()
    assert p._warm_thread is not None
    p._warm_thread.ident = None  # the first warm thread ended

    with pytest.raises(RuntimeError, match="can't start new thread"):
        p.warm_up_pool()
    assert p.warm_pending() is False

    p.warm_up_pool()

    assert len(kicked) == 2
    assert p.warm_pending() is True


def test_warm_up_pool_guards_the_next_call_when_the_thread_started_before_the_interrupt(
    monkeypatch,
) -> None:
    p = FleetProvider()
    kicked: list[dict] = []

    def make(**kw):
        thread = SimpleNamespace(ident=None, is_alive=lambda: thread.ident is not None)

        def start() -> None:
            thread.ident = 1234  # the thread is running when the interrupt lands
            kicked.append(kw)
            if len(kicked) == 1:
                raise KeyboardInterrupt

        thread.start = start
        return thread

    monkeypatch.setattr(prov_mod.threading, "Thread", make)

    with pytest.raises(KeyboardInterrupt):
        p.warm_up_pool()
    p.warm_up_pool()

    assert len(kicked) == 1, "a second warm thread started beside the running one"
    assert p.warm_pending() is True


def test_least_in_flight_picks_minimum() -> None:
    busy, idle = _fake_client(5), _fake_client(1)
    assert _least_in_flight([busy, idle]) is idle


def test_chat_resets_stale_tracker_after_eviction(monkeypatch) -> None:
    """after idle eviction, a chat request must reset the stale
    READY snapshot to STARTING, then mark READY once the response arrives."""
    from lilbee.providers.base import ChatResult, FinishReason
    from lilbee.providers.warm_progress import WarmPhase

    client = _fake_client()
    client.chat_result.return_value = ChatResult(
        text="ok", tool_calls=(), finish_reason=FinishReason.STOP
    )
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    # Simulate eviction: tracker holds a terminal READY for a different model,
    # role reports not loaded.
    p._warm_tracker.begin(WarmLease(), "stale-model")
    p._warm_tracker.ready()
    assert p._warm_tracker.snapshot().model_ref == "stale-model"
    # The fake swap reports the role as not ready (no `ready` set).
    assert not p.role_ready(WorkerRole.CHAT)

    # Spy on claim() so the test observes the reset directly: a stale snapshot
    # that the lazy-warm scope clears by claiming a fresh warm. Without the
    # reset, claim() is never called.
    claims: list[str] = []
    real_claim = p._warm_tracker.claim

    def _record_claim(lease, model_ref):
        claims.append(model_ref)
        return real_claim(lease, model_ref)

    monkeypatch.setattr(p._warm_tracker, "claim", _record_claim)

    p.chat([{"role": "user", "content": "hi"}])

    snap = p._warm_tracker.snapshot()
    assert snap is not None
    assert snap.phase is WarmPhase.READY
    # The reset fired: a fresh claim ran with the configured model ref, not
    # the stale one. Without the lazy-warm scope, claims stays empty.
    assert claims == [str(cfg.chat_model)]
    assert snap.model_ref == cfg.chat_model


def test_claim_lazy_warm_owns_a_fresh_warm_when_evicted() -> None:
    """_claim_lazy_warm stamps the warm under the lease when the role is unloaded."""
    from lilbee.providers.warm_progress import WarmPhase

    client = _fake_client()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    # Simulate eviction: terminal READY snapshot, role reports not loaded.
    p._warm_tracker.begin(WarmLease(), "stale-model")
    p._warm_tracker.ready()
    assert not p.role_ready(WorkerRole.CHAT)

    lease = WarmLease()

    assert p._claim_lazy_warm(lease)
    assert lease.held
    snap = p._warm_tracker.snapshot()
    assert snap is not None
    assert snap.phase is WarmPhase.STARTING


def test_chat_ends_the_lazy_warm_when_the_pool_check_refuses(monkeypatch) -> None:
    """A refusal before the engine call still ends the warm, with the refusal as the reason."""
    from lilbee.providers.base import ProviderError
    from lilbee.providers.warm_progress import WarmPhase

    p = _provider_with_clients({WorkerRole.CHAT: [_fake_client()]})
    p._warm_tracker.begin(WarmLease(), "stale-model")
    p._warm_tracker.ready()

    def _refuse(role):
        raise ProviderError("the planner refused the launch")

    monkeypatch.setattr(p, "_require_clients", _refuse)
    with pytest.raises(ProviderError, match="refused"):
        p.chat([{"role": "user", "content": "hi"}])

    snap = p._warm_tracker.snapshot()
    assert snap is not None
    assert snap.phase is WarmPhase.ERROR
    assert full_text(snap.error) == "the planner refused the launch"
    # The next request may begin a fresh warm instead of bailing on a leaked claim.
    assert p._claim_lazy_warm(WarmLease())


def test_chat_marks_tracker_ready_when_the_request_fails_but_the_role_loaded(
    monkeypatch,
) -> None:
    """A request-side error after a successful load is not a warm failure."""
    from lilbee.providers.base import ProviderError
    from lilbee.providers.warm_progress import WarmPhase

    client = _fake_client()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._warm_tracker.begin(WarmLease(), "stale-model")
    p._warm_tracker.ready()
    swap = next(iter(p._swaps.values()))

    def _load_then_reject(*args, **kwargs):
        swap.ready.add(WorkerRole.CHAT)
        raise ProviderError("bad tool schema")

    client.chat_result.side_effect = _load_then_reject
    with pytest.raises(ProviderError, match="bad tool schema"):
        p.chat([{"role": "user", "content": "hi"}])

    snap = p._warm_tracker.snapshot()
    assert snap is not None
    assert snap.phase is WarmPhase.READY


def test_claim_lazy_warm_skips_when_a_boot_warm_is_in_flight(monkeypatch) -> None:
    """A boot/reload warm thread that lives owns the warm, so the request claims nothing."""
    client = _fake_client()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._warm_tracker.begin(WarmLease(), "stale-model")
    p._warm_tracker.ready()
    p._eager_warm = _running_warm_thread()

    claims: list[str] = []
    real_claim = p._warm_tracker.claim

    def _record_claim(lease, model_ref):
        claims.append(model_ref)
        return real_claim(lease, model_ref)

    monkeypatch.setattr(p._warm_tracker, "claim", _record_claim)

    assert not p._claim_lazy_warm(WarmLease())

    assert claims == []


def test_chat_marks_tracker_failed_on_error(monkeypatch) -> None:
    """a failed lazy warm reports the reason via the tracker."""
    from lilbee.providers.warm_progress import WarmPhase

    client = _fake_client()
    client.chat_result.side_effect = RuntimeError("engine exploded")
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._warm_tracker.begin(WarmLease(), "old-model")
    p._warm_tracker.ready()

    with pytest.raises(RuntimeError, match="engine exploded"):
        p.chat([{"role": "user", "content": "hi"}])

    snap = p._warm_tracker.snapshot()
    assert snap is not None
    assert snap.phase is WarmPhase.ERROR
    assert full_text(snap.error) == "engine exploded"


def test_claim_lazy_warm_is_noop_when_role_ready() -> None:
    """no reset when the chat role is already loaded."""
    from lilbee.providers.warm_progress import WarmPhase

    p = FleetProvider()
    group = SwapGroup(WorkerRole.CHAT.value)
    p._role_group = {WorkerRole.CHAT: group}
    swap = _FakeSwap()
    swap.ready.add(WorkerRole.CHAT)  # role_ready returns True
    p._swaps = {group: swap}
    p._clients = {WorkerRole.CHAT: [_fake_client()]}
    p._warm_tracker.begin(WarmLease(), "m")
    p._warm_tracker.ready()

    assert not p._claim_lazy_warm(WarmLease())

    assert p._warm_tracker.snapshot().phase is WarmPhase.READY


def test_claim_lazy_warm_is_noop_when_warm_in_flight() -> None:
    """no reset when a warm is already active (boot/reload warm)."""
    from lilbee.providers.warm_progress import WarmPhase

    p = FleetProvider()
    group = SwapGroup(WorkerRole.CHAT.value)
    p._role_group = {WorkerRole.CHAT: group}
    p._swaps = {group: _FakeSwap()}  # role_ready False (empty ready set)
    p._clients = {WorkerRole.CHAT: [_fake_client()]}
    lease = WarmLease()
    p._warm_tracker.begin(lease, "m")
    p._warm_tracker.loading_engine()

    assert lease.held
    assert not p._claim_lazy_warm(WarmLease())

    # Tracker unchanged: still mid-warm, no second claim.
    assert p._warm_tracker.snapshot().phase is WarmPhase.LOADING_ENGINE


def test_chat_routes_to_chat_server() -> None:
    from lilbee.providers.base import ChatResult, FinishReason

    client = _fake_client()
    result = ChatResult(text="from-server", tool_calls=(), finish_reason=FinishReason.STOP)
    client.chat_result.return_value = result
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    assert p.chat([{"role": "user", "content": "hi"}]) == result
    client.chat_result.assert_called_once()


def test_vision_without_server_names_the_missing_projector(
    engine_installed: Path, monkeypatch
) -> None:
    monkeypatch.setattr(prov_mod, "_configured_model_for", lambda _role: "org/vlm/vlm.gguf")
    monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _ref: None)

    message = prov_mod._no_server_message(WorkerRole.VISION, None)

    assert "org/vlm/vlm.gguf has no mmproj" in message


def test_vision_without_server_keeps_the_generic_message_when_the_projector_exists(
    engine_installed: Path, monkeypatch
) -> None:
    monkeypatch.setattr(prov_mod, "_configured_model_for", lambda _role: "org/vlm/vlm.gguf")
    monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _ref: Path("/m/mmproj.gguf"))

    message = prov_mod._no_server_message(WorkerRole.VISION, None)

    assert "mmproj" not in message
    assert "No vision model server is running" in message


def test_chat_without_server_raises(engine_installed: Path) -> None:
    from lilbee.providers.base import ProviderError

    p = _provider_with_clients({})  # no chat client, no in-process fallback
    with pytest.raises(ProviderError, match="No chat model server is running"):
        p.chat([{"role": "user", "content": "hi"}])


def test_chat_translates_options_before_routing_to_server() -> None:
    # The engine must apply the same option translation as in-process: num_predict
    # -> max_tokens (the server doesn't read num_predict) and drop the load-only
    # num_ctx. A raw passthrough would silently ignore the generation length.
    from lilbee.providers.base import ChatResult, FinishReason

    client = _fake_client(0)
    client.chat_result.return_value = ChatResult(
        text="ok", tool_calls=(), finish_reason=FinishReason.STOP
    )
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p.chat(
        [{"role": "user", "content": "hi"}],
        options={"num_predict": 64, "temperature": 0.2, "num_ctx": 8192},
    )
    sent = client.chat_result.call_args.kwargs["options"]
    assert sent["max_tokens"] == 64
    assert sent["temperature"] == 0.2
    assert "num_predict" not in sent
    assert "num_ctx" not in sent


def test_embed_routes_to_server_when_present() -> None:
    client = _fake_client()
    client.embed.return_value = [[0.1]]
    p = _provider_with_clients({WorkerRole.EMBED: [client]})
    assert p.embed(["a"]) == [[0.1]]


def test_count_tokens_routes_to_embed_server() -> None:
    client = _fake_client()
    client.count_tokens.return_value = 9
    p = _provider_with_clients({WorkerRole.EMBED: [client]})
    assert p.count_tokens("hello") == 9
    client.count_tokens.assert_called_once_with("hello")


def test_count_chat_text_tokens_routes_to_chat_server() -> None:
    """Retrieval budgets with the chat model's tokenizer, not the embedder's."""
    chat, embed = _fake_client(), _fake_client()
    chat.count_chat_text_tokens.return_value = 13
    p = _provider_with_clients({WorkerRole.CHAT: [chat], WorkerRole.EMBED: [embed]})
    assert p.count_chat_text_tokens("hello") == 13
    chat.count_chat_text_tokens.assert_called_once_with("hello", None)
    embed.count_chat_text_tokens.assert_not_called()


def test_count_chat_text_tokens_is_none_when_the_chat_engine_has_no_route() -> None:
    chat = _fake_client()
    chat.count_chat_text_tokens.return_value = None
    p = _provider_with_clients({WorkerRole.CHAT: [chat]})
    assert p.count_chat_text_tokens("hello") is None


def test_estimate_chat_tokens_counts_utf8_bytes_without_a_server() -> None:
    """The estimate answers when the engine cannot render, so it calls no server."""
    client = _fake_client()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    assert p.estimate_chat_tokens("héllo", model="vendor/m") == len("héllo".encode())
    assert client.method_calls == []


_COUNT_MESSAGES = [{"role": "user", "content": "hello"}]


def test_count_chat_prompt_tokens_routes_to_chat_server() -> None:
    """A chat prompt count comes from the chat model's template, not the embedder's."""
    chat, embed = _fake_client(), _fake_client()
    chat.count_chat_prompt_tokens.return_value = 21
    p = _provider_with_clients({WorkerRole.CHAT: [chat], WorkerRole.EMBED: [embed]})
    assert p.count_chat_prompt_tokens(_COUNT_MESSAGES) == 21
    chat.count_chat_prompt_tokens.assert_called_once_with(
        _COUNT_MESSAGES, tools=None, tool_choice=None, options=None, cancel=None
    )
    embed.count_chat_prompt_tokens.assert_not_called()


def test_count_chat_prompt_tokens_translates_options_as_chat_does() -> None:
    """``think`` is a template argument, so it has to reach the render the same way."""
    chat = _fake_client()
    chat.count_chat_prompt_tokens.return_value = 21
    p = _provider_with_clients({WorkerRole.CHAT: [chat]})
    tools = [{"type": "function", "function": {"name": "search"}}]

    p.count_chat_prompt_tokens(
        _COUNT_MESSAGES, options={"think": False}, tools=tools, tool_choice="auto"
    )

    chat.count_chat_prompt_tokens.assert_called_once_with(
        _COUNT_MESSAGES,
        tools=tools,
        tool_choice="auto",
        options={"chat_template_kwargs": {"enable_thinking": False}},
        cancel=None,
    )


def test_count_chat_prompt_tokens_without_server_raises() -> None:
    from lilbee.providers.base import ProviderError

    p = _provider_with_clients({})
    with pytest.raises(ProviderError):
        p.count_chat_prompt_tokens(_COUNT_MESSAGES)


def test_count_tokens_without_server_raises() -> None:
    from lilbee.providers.base import ProviderError

    p = _provider_with_clients({})
    with pytest.raises(ProviderError):
        p.count_tokens("hello")


def test_count_tokens_connection_failure_rediscovers_once_and_recovers(
    monkeypatch, tmp_path: Path
) -> None:
    """A vanished engine rediscovers for a count as it does for an embedding."""
    _swap, _machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_embed_launch()])
    clients: list[MagicMock] = []

    def _client_factory(_endpoint, _model, **_kw):
        client = _fake_client()
        if not clients:
            client.count_tokens.side_effect = _connection_error()
        else:
            client.count_tokens.return_value = 7
        clients.append(client)
        return client

    monkeypatch.setattr(prov_mod, "LlamaServerClient", _client_factory)
    p = FleetProvider()
    assert p.count_tokens("hello") == 7
    assert len(clients) == 2  # first pool failed, rediscovery built a second


def test_a_client_with_the_key_of_an_earlier_start_recovers_with_the_new_key(
    monkeypatch, tmp_path: Path
) -> None:
    """The router refuses the old key; the retry binds again and sends the new one."""
    from lilbee.providers.fleet import client as client_mod

    keys = iter(["old-key", "new-key"])
    current = "new-key"

    class _Swap(_BindableSwap):
        def start(self, launches: list, **kwargs: object) -> None:
            super().start(launches, **kwargs)
            self.api_key = next(keys)

    launch = _embed_launch()
    _install_ladder(monkeypatch, tmp_path, launches=[launch], swap=_Swap())
    monkeypatch.setattr(
        prov_mod,
        "_configured_model_for",
        lambda role: launch.model if role is WorkerRole.EMBED else "",
    )
    monkeypatch.setattr(prov_mod, "LlamaServerClient", client_mod.LlamaServerClient)
    sent: list[str | None] = []
    real = httpx.Client

    def answer(request: httpx.Request) -> httpx.Response:
        given = request.headers.get("Authorization")
        sent.append(given)
        if given != f"Bearer {current}":
            return httpx.Response(401, json={"error": "unauthorized"})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": "AACAPw=="}]})

    def client(**given: Any) -> httpx.Client:
        return real(**{**given, "transport": httpx.MockTransport(answer)})

    monkeypatch.setattr(client_mod.httpx, "Client", client)
    assert FleetProvider().embed(["a"]) == [[1.0]]
    assert sent[0] == "Bearer old-key"
    assert sent[-1] == "Bearer new-key"


def test_a_count_with_the_engine_down_raises_the_not_responding_message(
    monkeypatch, tmp_path: Path
) -> None:
    """A count for chunk sizing fails with the message an embedding gets, not a transport error."""
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    _install_ladder(monkeypatch, tmp_path, launches=[_embed_launch()])

    def _client_factory(_endpoint, _model, **_kw):
        client = _fake_client()
        client.count_tokens.side_effect = httpx.ConnectError("router down")
        return client

    monkeypatch.setattr(prov_mod, "LlamaServerClient", _client_factory)

    with pytest.raises(ProviderError, match=r"^The model server is not responding") as err:
        FleetProvider().count_tokens("hello")
    assert err.value.kind is ProviderErrorKind.CONNECTION


def test_embed_routes_to_least_busy_replica() -> None:
    # Data-parallel replicas: a request goes to the idlest replica in the pool.
    busy, idle = _fake_client(5), _fake_client(1)
    idle.embed.return_value = [[0.2]]
    p = _provider_with_clients({WorkerRole.EMBED: [busy, idle]})
    assert p.embed(["a"]) == [[0.2]]
    idle.embed.assert_called_once()
    busy.embed.assert_not_called()


def test_adopt_group_builds_a_client_per_replica(monkeypatch, tmp_path: Path) -> None:
    launches = [_fake_launch(WorkerRole.EMBED), _fake_launch(WorkerRole.EMBED)]
    _install_engine(monkeypatch, tmp_path, launches=launches)
    p = FleetProvider()
    p._ensure_fleet(list(WorkerRole))
    assert len(p._clients[WorkerRole.EMBED]) == 2  # one client per replica launch


def test_ensure_fleet_records_skipped_not_installed_from_plan(monkeypatch, tmp_path: Path) -> None:
    # The plan reports a configured-but-missing chat model; _plan_and_spawn records
    # it so the warm finalizer can fail chat with a named reason. The installed embed
    # role still starts.
    _install_engine(monkeypatch, tmp_path, launches=[_fake_launch(WorkerRole.EMBED)])
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (_fake_launch(WorkerRole.EMBED),),
            skipped_not_installed={WorkerRole.CHAT: "org/repo/missing-chat.gguf"},
        ),
    )
    p = FleetProvider()
    p._ensure_fleet(list(WorkerRole))
    assert p._skipped_not_installed == {WorkerRole.CHAT: "org/repo/missing-chat.gguf"}


def test_acquire_engine_records_the_demand_plans_refusal(monkeypatch, tmp_path: Path) -> None:
    # A refused chat with nothing else to serve never reaches _plan_and_spawn, and
    # a bind reuses another process's engine; the reason still comes out of the
    # demand plan so the warm and request paths can name it.
    reason = "chat model serves only 512 tokens"
    monkeypatch.setattr(
        prov_mod,
        "_placeable_demand",
        lambda engine, engines, roles: prov_mod._EngineDemand(
            set(), 0, {}, {WorkerRole.CHAT: reason}
        ),
    )
    monkeypatch.setattr(prov_mod, "kernel_arbitrates_locks", lambda _d: True)
    p = FleetProvider()
    monkeypatch.setattr(p, "_acquire_in_dir", lambda *_a, **_k: False)
    assert p._acquire_engine(tmp_path) is False
    assert p._refused_roles == {WorkerRole.CHAT: reason}


def test_ensure_fleet_records_refused_roles_from_plan(monkeypatch, tmp_path: Path) -> None:
    # The plan refused a chat launch whose window cannot hold a grounded prompt;
    # _plan_and_spawn records the reason so the warm finalizer and the request
    # path can name it. The installed embed role still starts.
    _install_engine(monkeypatch, tmp_path, launches=[_fake_launch(WorkerRole.EMBED)])
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (_fake_launch(WorkerRole.EMBED),),
            refused_roles={WorkerRole.CHAT: "chat model serves only 512 tokens"},
        ),
    )
    p = FleetProvider()
    p._ensure_fleet(list(WorkerRole))
    assert p._refused_roles == {WorkerRole.CHAT: "chat model serves only 512 tokens"}


def test_a_first_build_records_both_the_refused_and_the_skipped_roles(
    monkeypatch, tmp_path: Path
) -> None:
    # One plan that both refuses chat and skips a missing rerank model: the build
    # records each against its own field, replacing the demand-time records.
    plan = planning_mod.FleetPlan(
        (_fake_launch(WorkerRole.EMBED),),
        skipped_not_installed={WorkerRole.RERANK: "org/repo/missing-rerank.gguf"},
        refused_roles={WorkerRole.CHAT: "chat model serves only 512 tokens"},
    )
    p = FleetProvider()
    p._skipped_not_installed = {WorkerRole.CHAT: "stale"}
    p._refused_roles = {WorkerRole.RERANK: "stale"}
    planned = prov_mod._PlannedFleet(plan, object(), {}, prov_mod._peer_loads([]), {})
    monkeypatch.setattr(p, "_plan_fleet", lambda _roles: planned)
    monkeypatch.setattr(p, "_spawn_planned", lambda _d, _planned: True)
    assert p._plan_and_spawn(tmp_path) is True
    assert p._skipped_not_installed == {WorkerRole.RERANK: "org/repo/missing-rerank.gguf"}
    assert p._refused_roles == {WorkerRole.CHAT: "chat model serves only 512 tokens"}


def test_reload_propagates_a_probe_failure_on_the_resurrect_path(monkeypatch) -> None:
    # A reload with nothing running recaptures the probe like a first build; a
    # wedged probe there must fail loud, not silently leave the box empty. The
    # raise lands before the stop phase, so no running group is torn down.
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)

    def _wedged(engine) -> None:
        raise ProviderError("device probe wedged", kind=ProviderErrorKind.CONNECTION)

    monkeypatch.setattr(planning_mod, "capture_plan_probe", _wedged)
    p = FleetProvider()  # no swaps: the resurrect path recaptures the probe
    with pytest.raises(ProviderError) as excinfo:
        p._reload_pass()
    assert excinfo.value.kind is ProviderErrorKind.CONNECTION


@pytest.mark.parametrize(("reaped", "kept"), [(True, False), (False, True)], ids=["reaped", "none"])
def test_a_reload_forgets_a_kept_device_reading_only_after_a_reap(
    monkeypatch, tmp_path: Path, reaped: bool, kept: bool
) -> None:
    from lilbee.providers.base import ProviderError

    binary = tmp_path / "engine"
    binary.write_bytes(b"v1")
    planning_mod.clear_read_device_cache()
    planning_mod._read_device_cache.remember(
        binary, planning_mod.DeviceReading([], planning_mod.EngineBackend.UNKNOWN)
    )
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: reaped)
    seen: list[bool] = []

    def _capture(_engines) -> None:
        seen.append(planning_mod._read_device_cache.recent_empty(binary) is not None)
        raise ProviderError("stop here")

    monkeypatch.setattr(planning_mod, "capture_plan_probe", _capture)
    with pytest.raises(ProviderError):
        FleetProvider()._reload_pass()
    planning_mod.clear_read_device_cache()
    assert seen == [kept]


def test_reload_fails_loud_when_the_engine_binary_is_missing(monkeypatch) -> None:
    # A reload that cannot find the engine binary did not apply the change, so it
    # raises; the caller of a write must not report success.
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)

    def _no_binary(engine) -> None:
        raise ProviderError("no engine binary", kind=ProviderErrorKind.NOT_FOUND)

    monkeypatch.setattr(planning_mod, "capture_plan_probe", _no_binary)
    p = FleetProvider()
    with pytest.raises(ProviderError, match="no engine binary"):
        p._reload_pass()
    assert p._swaps == {}


def test_drop_group_prunes_its_dir_entry() -> None:
    # A dir entry must not outlive its group: a stale entry makes _reload_dir see
    # two dirs and pick one arbitrarily, splitting the provider across dirs.
    p = FleetProvider()
    group = SwapGroup.CHAT
    p._swaps = {group: _FakeSwap()}
    p._group_dirs = {group: Path("/slot/a")}
    p._drop_group(group)
    assert group not in p._group_dirs


def test_drop_swap_refs_clears_the_dir_map() -> None:
    # A full teardown leaves no group, so it must leave no dir map either.
    p = FleetProvider()
    p._group_dirs = {SwapGroup.CHAT: Path("/slot/a"), SwapGroup.EMBED: Path("/slot/b")}
    p._drop_swap_refs()
    assert p._group_dirs == {}


def test_restart_engines_releases_and_prunes_holds(monkeypatch, tmp_path: Path) -> None:
    # A config-change restart must release membership and clear the hold map: a
    # stale hold would later evict a foreign engine that claimed the dir, and keep
    # it falsely live so its real last user could never reap it.
    from lilbee.runtime.engine_lock import hold_user_lock, live_users_exist

    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    p = FleetProvider()
    p._engine_holds = {tmp_path: hold_user_lock(tmp_path)}
    assert live_users_exist(tmp_path) is True  # we hold membership

    p._release_engines()

    assert p._engine_holds == {}  # hold map pruned
    assert live_users_exist(tmp_path) is False  # membership released, not left stale
    assert stopped == [tmp_path]  # the last user out stops the engine


def test_reload_of_a_bound_engine_reacquires_instead_of_duplicating(monkeypatch) -> None:
    # A provider bound to another process's engine owns none of its groups. A model
    # change must not restart the group "in place": a bound manager's shutdown only
    # detaches, so restarting spawns a SECOND full fleet into the shared slot, sized
    # blind against the incumbent's resident VRAM (an OOM on a small-VRAM box). The
    # binder must drop its binding and re-run the acquisition ladder instead.
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
    built: list = []

    def _record_manager(data_dir, group):
        built.append((data_dir, group))
        return _FakeSwap()

    monkeypatch.setattr(prov_mod, "SwapManager", _record_manager)
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (_fake_launch(WorkerRole.CHAT),)
        ),
    )
    reacquired: list[bool] = []

    def _fake_acquire(_root) -> bool:
        reacquired.append(True)
        return False  # rebound/overflowed off the shared slot; nothing to preload

    p = FleetProvider()
    monkeypatch.setattr(p, "_acquire_engine", _fake_acquire)
    bound_swap = _FakeSwap()
    bound_swap.bound = True
    group = SwapGroup.CHAT
    p._swaps = {group: bound_swap}
    p._role_group = {WorkerRole.CHAT: group}
    p._group_dirs = {group: prov_mod.machine_engine_dir()}

    p._reload_pass()

    assert reacquired == [True]  # re-acquired through the ladder, not restarted in place
    assert bound_swap.shutdowns == 1  # the binding was dropped (detached)
    assert built == []  # no duplicate fleet spawned into the shared slot


def test_reload_of_a_bound_engine_preloads_the_reacquired_roles(monkeypatch) -> None:
    # When the re-acquire lands (rebinds or overflows), the reload warms the roles
    # it now serves off-thread, just like an owned restart does.
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
    kicked = _stub_warm_thread(monkeypatch)

    def _fake_acquire(_root) -> bool:
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}  # ladder adopted the role
        return True

    p = FleetProvider()
    monkeypatch.setattr(p, "_acquire_engine", _fake_acquire)
    monkeypatch.setattr(p, "_release_engines", lambda: None)
    bound_swap = _FakeSwap()
    bound_swap.bound = True
    p._swaps = {SwapGroup.CHAT: bound_swap}
    p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}

    p._reload_pass()

    assert kicked and kicked[0]["name"] == "fleet-reload-warm"  # roles warmed off-thread


def test_a_reload_after_shutdown_starts_no_warm(monkeypatch) -> None:
    """A reload that lands after the shutdown latch leaves no warm to outlive the provider."""
    kicked = _stub_warm_thread(monkeypatch)
    p = FleetProvider()
    p._shut_down = True

    p._preload_restarted([WorkerRole.CHAT])

    assert kicked == []
    assert p._warm_thread is None


def test_a_second_warm_thread_waits_for_the_first(monkeypatch) -> None:
    """Two reload warms never overlap: the second starts its requests after the first ends."""
    p = FleetProvider()
    first_started = threading.Event()
    release_first = threading.Event()
    order: list[frozenset[WorkerRole]] = []

    def preload(roles: frozenset[WorkerRole]) -> None:
        if roles == {WorkerRole.CHAT}:
            first_started.set()
            release_first.wait(timeout=5.0)
        order.append(roles)

    monkeypatch.setattr(p, "_preload_roles", preload)
    p._preload_restarted([WorkerRole.CHAT])
    assert first_started.wait(timeout=5.0)
    p._preload_restarted([WorkerRole.EMBED])
    second = p._warm_thread
    assert second is not None

    second.join(timeout=0.2)
    assert second.is_alive()  # held behind the first warm
    release_first.set()
    second.join(timeout=5.0)

    assert order == [frozenset({WorkerRole.CHAT}), frozenset({WorkerRole.EMBED})]


def test_a_shutdown_warns_when_the_warm_outlives_its_wait(monkeypatch, caplog) -> None:
    """A warm still running at the bound is named in a warning, as the work wait is."""
    monkeypatch.setattr(prov_mod, "_SHUTDOWN_WORK_WAIT_S", 0.1)
    p = FleetProvider()
    started = threading.Event()
    release = threading.Event()

    def preload(roles: frozenset[WorkerRole]) -> None:
        started.set()
        release.wait(timeout=30.0)

    monkeypatch.setattr(p, "_preload_roles", preload)
    monkeypatch.setattr(p, "_release_engines", lambda: None)
    p._preload_restarted([WorkerRole.EMBED])
    warm = p._warm_thread
    assert warm is not None
    assert started.wait(timeout=5.0)

    try:
        with caplog.at_level(logging.WARNING, logger=prov_mod.log.name):
            p._shutdown_swap()
    finally:
        release.set()
        warm.join(timeout=5.0)

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == [
        "Model warm-up still in progress after 0s; shutting down without waiting for it."
    ]


@pytest.mark.timeout(10)
def test_a_shutdown_waits_for_the_boot_warm(monkeypatch) -> None:
    """The boot warm is the handle shutdown joins, so it has ended when shutdown returns."""
    monkeypatch.setattr(prov_mod, "_SHUTDOWN_WORK_WAIT_S", 5.0)
    p = FleetProvider()
    started = threading.Event()
    engines_stopped = threading.Event()
    ended = threading.Event()

    def boot_warm() -> None:
        started.set()
        engines_stopped.wait(timeout=30.0)  # the warm's read fails once the engine is gone
        time.sleep(0.2)  # work after the engines stop: shutdown must still wait for it
        ended.set()

    monkeypatch.setattr(p, "_warm_up_blocking", boot_warm)
    monkeypatch.setattr(p, "_release_engines", engines_stopped.set)
    p.warm_up_pool()
    warm = p._warm_thread
    assert warm is not None
    assert started.wait(timeout=5.0)

    try:
        p._shutdown_swap()
        warm_ended_at_return = ended.is_set()
        warm_alive_at_return = warm.is_alive()
    finally:
        engines_stopped.set()
        warm.join(timeout=5.0)

    assert warm_ended_at_return
    assert not warm_alive_at_return


@pytest.mark.timeout(10)
def test_a_boot_warm_that_outlives_the_shutdown_wait_is_named_in_a_warning(
    monkeypatch, caplog
) -> None:
    """A boot warm still running at the bound gets the same warning as a reload warm."""
    monkeypatch.setattr(prov_mod, "_SHUTDOWN_WORK_WAIT_S", 0.1)
    p = FleetProvider()
    started = threading.Event()
    release = threading.Event()

    def boot_warm() -> None:
        started.set()
        release.wait(timeout=30.0)

    monkeypatch.setattr(p, "_warm_up_blocking", boot_warm)
    monkeypatch.setattr(p, "_release_engines", lambda: None)
    p.warm_up_pool()
    warm = p._warm_thread
    assert warm is not None
    assert started.wait(timeout=5.0)

    try:
        with caplog.at_level(logging.WARNING, logger=prov_mod.log.name):
            p._shutdown_swap()
    finally:
        release.set()
        warm.join(timeout=5.0)

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == [
        "Model warm-up still in progress after 0s; shutting down without waiting for it."
    ]


def test_a_warm_up_after_shutdown_starts_no_thread(monkeypatch) -> None:
    """A warm-up that lands after the shutdown latch starts no thread."""
    kicked = _stub_warm_thread(monkeypatch)
    p = FleetProvider()
    p._shut_down = True

    p.warm_up_pool()

    assert kicked == []
    assert p._warm_thread is None
    assert not p.warm_pending()


@pytest.mark.timeout(10)
def test_a_reload_warm_waits_for_the_boot_warm(monkeypatch) -> None:
    """The boot and reload warms share one chain: the reload warm starts after the boot warm."""
    p = FleetProvider()
    boot_started = threading.Event()
    release_boot = threading.Event()
    order: list[str] = []

    def boot_warm() -> None:
        boot_started.set()
        release_boot.wait(timeout=5.0)
        order.append("boot")

    monkeypatch.setattr(p, "_warm_up_blocking", boot_warm)
    monkeypatch.setattr(p, "_preload_roles", lambda roles: order.append("reload"))
    p.warm_up_pool()
    boot = p._warm_thread
    assert boot is not None
    assert boot_started.wait(timeout=5.0)
    p._preload_restarted([WorkerRole.CHAT])
    reload_warm = p._warm_thread
    assert reload_warm is not None
    assert reload_warm is not boot

    reload_warm.join(timeout=0.2)
    assert reload_warm.is_alive()  # held behind the boot warm
    release_boot.set()
    reload_warm.join(timeout=5.0)

    assert order == ["boot", "reload"]


@pytest.mark.timeout(10)
def test_a_shutdown_between_the_two_lock_holds_of_a_warm_request_starts_no_thread(
    monkeypatch,
) -> None:
    """A shutdown that lands after the first lock hold and before the second starts no warm."""
    kicked = _stub_warm_thread(monkeypatch)
    p = FleetProvider()
    p._swaps = {WorkerRole.CHAT: MagicMock()}
    p._asked_roles = set(WorkerRole)

    def ready_after_shutdown_lands() -> bool:
        with p._lock:
            p._shut_down = True
        return False

    monkeypatch.setattr(p, "_roles_ready", ready_after_shutdown_lands)

    p.warm_up_pool()

    assert kicked == []
    assert p._warm_thread is None
    assert not p.warm_pending()


@pytest.mark.timeout(10)
def test_several_warm_requests_while_shutdown_lands_start_no_thread(monkeypatch) -> None:
    """Every concurrent warm request sees the shutdown that lands between its two lock holds."""
    real_thread = threading.Thread
    kicked = _stub_warm_thread(monkeypatch)
    p = FleetProvider()
    p._swaps = {WorkerRole.CHAT: MagicMock()}
    p._asked_roles = set(WorkerRole)
    requesters = 6
    first_hold_done = threading.Barrier(requesters)

    def ready_after_shutdown_lands() -> bool:
        first_hold_done.wait(timeout=5.0)
        with p._lock:
            p._shut_down = True
        return False

    monkeypatch.setattr(p, "_roles_ready", ready_after_shutdown_lands)
    threads = [real_thread(target=p.warm_up_pool) for _ in range(requesters)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert not any(t.is_alive() for t in threads)
    assert kicked == []
    assert p._warm_thread is None


@pytest.mark.timeout(10)
def test_a_warm_thread_that_fails_to_start_leaves_no_handle_for_shutdown(monkeypatch) -> None:
    """The handle is stored after start succeeds, so shutdown never joins an unstarted thread."""
    real_thread = threading.Thread

    class FailingThread(real_thread):  # type: ignore[misc]
        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(prov_mod.threading, "Thread", FailingThread)
    p = FleetProvider()
    monkeypatch.setattr(p, "_release_engines", lambda: None)

    with pytest.raises(RuntimeError, match="can't start new thread"):
        p._preload_restarted([WorkerRole.CHAT])
    assert p._warm_thread is None

    p._shutdown_swap()


@pytest.mark.timeout(10)
def test_a_warm_queued_behind_a_slow_warm_does_not_run_after_shutdown(monkeypatch) -> None:
    """A reload warm that waited out a shutdown ends without running its target."""
    monkeypatch.setattr(prov_mod, "_SHUTDOWN_WORK_WAIT_S", 0.1)
    p = FleetProvider()
    boot_started = threading.Event()
    release_boot = threading.Event()
    ran: list[str] = []

    def boot_warm() -> None:
        boot_started.set()
        release_boot.wait(timeout=5.0)

    monkeypatch.setattr(p, "_warm_up_blocking", boot_warm)
    monkeypatch.setattr(p, "_preload_roles", lambda roles: ran.append("reload"))
    monkeypatch.setattr(p, "_release_engines", lambda: None)
    p.warm_up_pool()
    assert boot_started.wait(timeout=5.0)
    p._preload_restarted([WorkerRole.CHAT])
    queued = p._warm_thread
    assert queued is not None

    p._shutdown_swap()
    release_boot.set()
    queued.join(timeout=5.0)

    assert not queued.is_alive()
    assert ran == []


def test_a_shutdown_stops_the_engines_before_it_waits_for_the_warm(monkeypatch, caplog) -> None:
    """A blocking warm read ends when its engine stops, so the engines stop before the join."""
    bound_s = 5.0
    monkeypatch.setattr(prov_mod, "_SHUTDOWN_WORK_WAIT_S", bound_s)
    p = FleetProvider()
    started = threading.Event()
    engines_stopped = threading.Event()

    def preload(roles: frozenset[WorkerRole]) -> None:
        started.set()
        engines_stopped.wait(timeout=30.0)  # the read fails once the engine is gone

    monkeypatch.setattr(p, "_preload_roles", preload)
    monkeypatch.setattr(p, "_release_engines", engines_stopped.set)
    p._preload_restarted([WorkerRole.EMBED])
    warm = p._warm_thread
    assert warm is not None
    assert started.wait(timeout=5.0)

    begin = time.monotonic()
    try:
        with caplog.at_level(logging.WARNING, logger=prov_mod.log.name):
            p._shutdown_swap()
    finally:
        engines_stopped.set()
        warm.join(timeout=5.0)
    elapsed = time.monotonic() - begin

    assert elapsed < bound_s, f"shutdown took {elapsed:.2f} s waiting on the warm"
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


def test_ensure_fleet_refused_after_shutdown(monkeypatch, tmp_path: Path) -> None:
    """bb-dpp source guard: once shut down (and likely discarded by reset_services),
    a lingering warm-up/reload thread's _ensure_fleet must not spawn a new llama-swap
    on the dead provider -- that is exactly the duplicate that leaks on teardown."""
    swap = _install_engine(monkeypatch, tmp_path, launches=[_fake_launch(WorkerRole.CHAT)])
    p = FleetProvider()
    p._shutdown_swap()  # latches _shut_down (and reaps via a fresh SwapManager)
    assert p._ensure_fleet(list(WorkerRole)) is False
    assert swap.started == []  # no swap started after shutdown


def test_adopt_group_retires_old_clients_without_closing(monkeypatch, tmp_path: Path) -> None:
    # Re-adopting (a reload) must not close old clients in place (a
    # reader may still hold one); they are retired for deferred close.
    launch = _fake_launch(WorkerRole.EMBED)
    swap = _install_engine(monkeypatch, tmp_path, launches=[launch])
    p = FleetProvider()
    old = [_fake_client(), _fake_client()]
    p._clients = {WorkerRole.EMBED: old}

    with p._lock:
        p._adopt_group(SwapGroup.EMBED, swap, [launch])

    assert p._retiring_clients == old  # retired, not closed yet
    for client in old:
        client.close.assert_not_called()
    assert p._clients[WorkerRole.EMBED][0] not in old  # fresh client adopted


def test_retire_closes_prior_idle_generation_at_next_reload() -> None:
    # The prior reload's clients are closed at the
    # next reload, by when their readers (in_flight==0) have finished.
    p = FleetProvider()
    prior = [_fake_client(in_flight=0), _fake_client(in_flight=0)]
    p._retiring_clients = list(prior)
    current_old = [_fake_client(in_flight=0)]

    with p._lock:
        p._retire_clients(current_old)

    for client in prior:
        client.close.assert_called_once_with()  # prior idle generation closed
    assert p._retiring_clients == current_old  # this reload's clients now pending


def test_retire_keeps_busy_prior_client_for_a_later_reload() -> None:
    p = FleetProvider()
    busy = _fake_client(in_flight=1)  # a reader is still mid-request on it
    p._retiring_clients = [busy]

    with p._lock:
        p._retire_clients([])

    busy.close.assert_not_called()  # not closed while in flight
    assert busy in p._retiring_clients  # retained for the next reload


def test_drop_swap_refs_closes_retiring_clients() -> None:
    p = FleetProvider()
    retiring = _fake_client(in_flight=1)  # even a busy one is closed at shutdown
    live = _fake_client()
    p._clients = {WorkerRole.EMBED: [live]}
    p._retiring_clients = [retiring]

    p._drop_swap_refs(close_all=True)

    live.close.assert_called_once_with()
    retiring.close.assert_called_once_with()
    assert p._retiring_clients == []


def test_adopt_group_threads_rerank_mode(monkeypatch) -> None:
    launch = _fake_launch(WorkerRole.RERANK)
    launch.rerank_mode = RerankMode.LLM
    captured: dict[str, object] = {}

    def _capture(_endpoint, _model, **kw):
        captured["rerank_mode"] = kw.get("rerank_mode")
        return _fake_client()

    monkeypatch.setattr(prov_mod, "SwapManager", lambda _data_dir, _group: _FakeSwap())
    monkeypatch.setattr(prov_mod, "LlamaServerClient", _capture)
    monkeypatch.setattr(
        prov_mod,
        "_configured_model_for",
        lambda role: "m-rerank" if role is WorkerRole.RERANK else "",
    )
    monkeypatch.setattr(
        planning_mod, "role_model_placeable", lambda _role, _ref, _vram, *, engine: True
    )
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan((launch,)),
    )
    FleetProvider()._ensure_fleet(list(WorkerRole))
    assert captured["rerank_mode"] is RerankMode.LLM


def test_adopt_group_threads_the_rerank_pair_layout(monkeypatch) -> None:
    launch = _fake_launch(WorkerRole.RERANK)
    launch.rerank_pair = RerankPair(head=(0,), middle=(2, 2), tail=(2,))
    captured: dict[str, object] = {}

    def _capture(_endpoint, _model, **kw):
        captured["rerank_pair"] = kw.get("rerank_pair")
        return _fake_client()

    monkeypatch.setattr(prov_mod, "SwapManager", lambda _data_dir, _group: _FakeSwap())
    monkeypatch.setattr(prov_mod, "LlamaServerClient", _capture)
    monkeypatch.setattr(
        prov_mod,
        "_configured_model_for",
        lambda role: "m-rerank" if role is WorkerRole.RERANK else "",
    )
    monkeypatch.setattr(
        planning_mod, "role_model_placeable", lambda _role, _ref, _vram, *, engine: True
    )
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan((launch,)),
    )
    FleetProvider()._ensure_fleet(list(WorkerRole))
    assert captured["rerank_pair"] == RerankPair(head=(0,), middle=(2, 2), tail=(2,))


def test_adopt_group_gives_each_client_its_engine_request_profile(monkeypatch) -> None:
    launch = _fake_launch(WorkerRole.EMBED)
    captured: dict[str, object] = {}

    def _capture(_endpoint, _model, **kw):
        captured["profile"] = kw.get("profile")
        return _fake_client()

    monkeypatch.setattr(prov_mod, "SwapManager", lambda _data_dir, _group: _FakeSwap())
    monkeypatch.setattr(prov_mod, "LlamaServerClient", _capture)
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m" if role is WorkerRole.EMBED else ""
    )
    monkeypatch.setattr(
        planning_mod, "role_model_placeable", lambda _role, _ref, _vram, *, engine: True
    )
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan((launch,)),
    )
    sentinel = dataclasses.replace(LLAMA.request_profile(WorkerRole.EMBED), label="sentinel")
    monkeypatch.setattr(type(LLAMA), "request_profile", lambda _self, _role: sentinel)
    FleetProvider()._ensure_fleet(list(WorkerRole))
    assert captured["profile"] is sentinel


def test_adopt_group_gives_a_chat_client_the_model_files_sampling(monkeypatch) -> None:
    launch = _fake_launch(WorkerRole.CHAT)
    captured: dict[str, object] = {}

    def _capture(_endpoint, _model, **kw):
        captured["file_sampling"] = kw.get("file_sampling")
        return _fake_client()

    monkeypatch.setattr(prov_mod, "SwapManager", lambda _data_dir, _group: _FakeSwap())
    monkeypatch.setattr(prov_mod, "LlamaServerClient", _capture)
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m" if role is WorkerRole.CHAT else ""
    )
    monkeypatch.setattr(
        planning_mod, "role_model_placeable", lambda _role, _ref, _vram, *, engine: True
    )
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan((launch,)),
    )
    monkeypatch.setattr(
        prov_mod, "_file_sampling_of", lambda _profile, _file: {"temperature": 0.05}
    )
    FleetProvider()._ensure_fleet(list(WorkerRole))
    assert captured["file_sampling"]() == {"temperature": 0.05}


def test_adopt_group_passes_the_launch_role_to_the_model_file_lookup(monkeypatch) -> None:
    launch = _fake_launch(WorkerRole.CHAT)
    seen: list[WorkerRole | None] = []
    real = prov_mod._chat_model_file

    def _spy(role, the_launch):
        seen.append(role)
        return real(role, the_launch)

    monkeypatch.setattr(prov_mod, "SwapManager", lambda _data_dir, _group: _FakeSwap())
    monkeypatch.setattr(
        prov_mod, "LlamaServerClient", lambda _endpoint, _model, **kw: _fake_client()
    )
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m" if role is WorkerRole.CHAT else ""
    )
    monkeypatch.setattr(
        planning_mod, "role_model_placeable", lambda _role, _ref, _vram, *, engine: True
    )
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan((launch,)),
    )
    monkeypatch.setattr(prov_mod, "_chat_model_file", _spy)
    FleetProvider()._ensure_fleet(list(WorkerRole))
    assert seen == [WorkerRole.CHAT]


def test_adopt_group_logs_the_embed_window_warning(monkeypatch) -> None:
    """Every serving process passes through adoption, so the window check fires there."""
    launch = _fake_launch(WorkerRole.EMBED)
    seen: list[object] = []
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _data_dir, _group: _FakeSwap())
    monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda *_a, **_kw: _fake_client())
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m" if role is WorkerRole.EMBED else ""
    )
    monkeypatch.setattr(
        planning_mod, "role_model_placeable", lambda _role, _ref, _vram, *, engine: True
    )
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan((launch,)),
    )
    monkeypatch.setattr(
        planning_mod,
        "warn_when_embed_window_below_chunk",
        lambda launch, **_: seen.append(launch),
    )
    FleetProvider()._ensure_fleet(list(WorkerRole))
    assert seen == [launch]


def test_embed_without_server_raises(engine_installed: Path) -> None:
    from lilbee.providers.base import ProviderError

    p = _provider_with_clients({})
    with pytest.raises(ProviderError, match="Make sure the embed model is installed"):
        p.embed(["a"])


def test_missing_engine_is_reported_as_a_missing_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no engine anywhere, the message must not send the reader to model config.

    Nothing is wrong with the model here, so a message about installing and
    configuring one costs the reader the whole search before they find the engine.
    """
    from lilbee.providers.base import ProviderError
    from lilbee.providers.fleet import first_use

    def no_network(*_args: object, **_kwargs: object) -> None:
        raise OSError("no network")

    monkeypatch.setattr(first_use, "fetch_frozen", no_network)
    p = _provider_with_clients({})
    with pytest.raises(ProviderError) as caught:
        p.embed(["a"])

    message = str(caught.value)
    assert "llama-server" in message
    assert "lilbee engine install" in message
    assert "Make sure the embed model is installed" not in message


def test_unusable_configured_engine_path_is_reported_as_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A LILBEE_LLAMA_SERVER_PATH pointing nowhere is an engine problem too."""
    from lilbee.providers.base import ProviderError

    monkeypatch.setattr(cfg, "llama_server_path", str(tmp_path / "gone"))
    p = _provider_with_clients({})
    with pytest.raises(ProviderError, match="LILBEE_LLAMA_SERVER_PATH is not a file"):
        p.embed(["a"])


def test_rerank_routes_to_engine() -> None:
    client = _fake_client()
    client.rerank.return_value = [0.9, 0.1]
    p = _provider_with_clients({WorkerRole.RERANK: [client]})
    assert p.rerank("q", ["a", "b"]) == [0.9, 0.1]
    client.rerank.assert_called_once_with("q", ["a", "b"])


def test_rerank_without_server_raises(engine_installed: Path) -> None:
    from lilbee.providers.base import ProviderError

    p = _provider_with_clients({})
    with pytest.raises(ProviderError, match="No rerank model server is running"):
        p.rerank("q", ["a"])


def test_fit_chat_context_passthrough_when_ctx_unknown() -> None:
    p = _provider_with_clients({WorkerRole.CHAT: [_fake_client()]})
    msgs = [{"role": "user", "content": "hi"}]
    # _chat_ctx is None until a chat launch is adopted: no windowing, same list.
    assert p._fit_chat_context(msgs, None, None, "m") is msgs


def test_fit_chat_context_windows_overlong_history() -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.return_value = 500
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2048
    msgs: list[dict] = [{"role": "system", "content": "s"}]
    for _ in range(30):
        msgs.append({"role": "user", "content": "x" * 500})
        msgs.append({"role": "assistant", "content": "y" * 500})
    msgs.append({"role": "user", "content": "final"})
    out = p._fit_chat_context(msgs, None, None, "m")
    assert len(out) < len(msgs)
    assert out[0]["role"] == "system"
    assert out[-1]["content"] == "final"


def test_fit_chat_context_raises_context_overflow_when_unfixable() -> None:
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    client = _fake_client()
    client.count_chat_prompt_tokens.return_value = 3000
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 64
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "x" * 9000}]
    with pytest.raises(ProviderError, match="Prompt of about 3017 tokens") as excinfo:
        p._fit_chat_context(msgs, None, None, "qwen")
    assert excinfo.value.kind is ProviderErrorKind.CONTEXT_OVERFLOW
    client.count_chat_prompt_tokens.assert_not_called()


def test_fit_chat_context_sends_a_prompt_the_engine_count_fits_and_the_estimate_does_not() -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.return_value = 500
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2048  # a prompt budget of 896 tokens
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "東京" * 200}]

    assert p._fit_chat_context(msgs, None, None, "m") == msgs
    client.count_chat_prompt_tokens.assert_called_once()


def test_fit_chat_context_counts_nothing_when_the_estimate_fits() -> None:
    client = _fake_client()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2048
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "x" * 900}]

    assert p._fit_chat_context(msgs, None, None, "m") == msgs
    client.count_chat_prompt_tokens.assert_not_called()


def test_fit_chat_context_overflow_names_the_floor_size_when_only_a_tool_result_fits() -> None:
    from lilbee.providers.base import ProviderError

    client = _fake_client()
    client.count_chat_prompt_tokens.side_effect = NotImplementedError("no render route")
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2048  # a prompt budget of 896 tokens
    system = {"role": "system", "content": "s"}
    call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c0", "type": "function", "function": {"name": "s", "arguments": "z" * 3000}}
        ],
    }
    result = {"role": "tool", "tool_call_id": "c0", "content": "ok"}
    question = {"role": "user", "content": "q"}
    msgs = [system, question, call, result]
    floor_size = sum(_message_tokens(m, _CHARACTERS) for m in msgs)

    with pytest.raises(ProviderError) as excinfo:
        p._fit_chat_context(msgs, None, None, "m")

    assert floor_size > 896
    assert f"Prompt of about {floor_size} tokens exceeds the 896-token" in str(excinfo.value)
    client.count_chat_prompt_tokens.assert_not_called()


def test_fit_chat_context_clamps_a_greedy_output_reservation() -> None:
    """A num_predict the window cannot honor shrinks to the floor, not an error.

    Agent clients reserve output from their own (under-counting) prompt
    estimate; a prompt that fits the window with the default generation room
    must be served, with llama-server stopping at the context edge if the
    generation runs long.
    """
    p = _provider_with_clients({WorkerRole.CHAT: [_fake_client()]})
    p._chat_ctx = 2000
    msgs = [{"role": "user", "content": "x" * 2000}]
    out = p._fit_chat_context(msgs, None, {"num_predict": 1900}, "m")
    assert out[-1]["content"] == "x" * 2000


def test_fit_chat_context_keeps_history_a_greedy_reservation_would_evict() -> None:
    """The clamp is a policy, not a rescue: it must fire before history is lost.

    An agent that reserves most of the window on every call left a prompt
    budget of a few dozen tokens. The final turn still squeezed in, so the fit
    "succeeded" and the reservation was honored verbatim -- silently dropping
    the entire conversation on exactly the clients the clamp exists for.
    """
    p = _provider_with_clients({WorkerRole.CHAT: [_fake_client()]})
    p._chat_ctx = 8192
    msgs: list[dict] = [{"role": "system", "content": "s"}]
    for i in range(10):
        msgs.append({"role": "user", "content": f"turn {i} " + "x" * 200})
        msgs.append({"role": "assistant", "content": "y" * 200})
    msgs.append({"role": "user", "content": "final"})

    greedy = p._fit_chat_context(msgs, None, {"num_predict": 8000}, "m")

    # The same history the default reservation preserves, not a bare final turn.
    assert greedy == p._fit_chat_context(msgs, None, None, "m")
    assert len(greedy) > 2


def test_fit_chat_context_honors_a_small_output_reservation() -> None:
    """Capping the reserve at the default must not shrink a modest request."""
    client = _fake_client()
    client.count_chat_prompt_tokens.return_value = 10
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 8192
    msgs: list[dict] = [{"role": "system", "content": "s"}]
    for i in range(200):
        msgs.append({"role": "user", "content": f"turn {i} " + "x" * 200})
        msgs.append({"role": "assistant", "content": "y" * 200})
    msgs.append({"role": "user", "content": "final"})

    # A caller wanting only 16 tokens out earns more prompt room, not less.
    small = p._fit_chat_context(msgs, None, {"num_predict": 16}, "m")
    default = p._fit_chat_context(msgs, None, None, "m")
    assert len(small) > len(default)


def test_fit_chat_context_raises_when_even_the_floor_cannot_fit() -> None:
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    client = _fake_client()
    client.count_chat_prompt_tokens.side_effect = NotImplementedError("no render route")
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2000
    # far beyond ctx minus the floor reserve: no reservation shrink can save it
    msgs = [{"role": "user", "content": "x" * 40_000}]
    with pytest.raises(ProviderError) as excinfo:
        p._fit_chat_context(msgs, None, {"num_predict": 1900}, "m")
    assert excinfo.value.kind is ProviderErrorKind.CONTEXT_OVERFLOW


_SEARCH_TOOL = {"type": "function", "function": {"name": "search", "parameters": {}}}


def _tool_convo() -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": "s"}]
    for _ in range(4):
        msgs.append({"role": "user", "content": "x" * 280})
        msgs.append({"role": "assistant", "content": "y" * 280})
    msgs.append({"role": "user", "content": "q"})
    return msgs


def _rendered_count(messages: list[dict], **_: object) -> int:
    """A stand-in engine count: a 300-token tool preamble the wire JSON does not show."""
    return 300 + sum(len(m["content"]) for m in messages) // 2


def _tool_convo_near_budget_provider(client: MagicMock) -> FleetProvider:
    """A provider whose 896-token budget the estimate of _tool_convo nearly fills (858)."""
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2048
    return p


def test_fit_chat_context_counts_tools_as_the_engine_renders_them() -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.side_effect = _rendered_count
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2048  # a prompt budget of 896 tokens
    msgs = _tool_convo()

    out = p._fit_chat_context(msgs, [_SEARCH_TOOL], None, "m")

    assert len(out) < len(msgs)
    assert _rendered_count(out) <= 896
    assert out[0]["role"] == "system"
    assert out[-1]["content"] == "q"


def test_fit_chat_context_sends_the_tool_choice_to_the_render() -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.return_value = 10
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2048

    p._fit_chat_context(_tool_convo(), [_SEARCH_TOOL], None, "m", "required")

    kwargs = client.count_chat_prompt_tokens.call_args.kwargs
    assert kwargs["tools"] == [_SEARCH_TOOL]
    assert kwargs["tool_choice"] == "required"


def test_fit_chat_context_raises_when_the_rendered_prompt_cannot_fit() -> None:
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    client = _fake_client()
    client.count_chat_prompt_tokens.return_value = 5000
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2048

    with pytest.raises(ProviderError, match="Prompt of about 5000 tokens") as excinfo:
        p._fit_chat_context(_tool_convo(), [_SEARCH_TOOL], None, "m")
    assert excinfo.value.kind is ProviderErrorKind.CONTEXT_OVERFLOW


def test_fit_chat_context_falls_back_to_the_estimate_with_no_render_route() -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.side_effect = NotImplementedError("no route")
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2048
    msgs = _tool_convo()

    assert p._fit_chat_context(msgs, [_SEARCH_TOOL], None, "m") == msgs


def test_fit_chat_context_keeps_the_most_turns_the_render_fits_by_bisection() -> None:
    """Eight turns at 140 rendered tokens each: four fit, found in 1 + log2(8) renders."""
    client = _fake_client()
    client.count_chat_prompt_tokens.side_effect = _rendered_count
    p = _tool_convo_near_budget_provider(client)

    out = p._fit_chat_context(_tool_convo(), [_SEARCH_TOOL], None, "m")

    assert out == [_tool_convo()[0], *_tool_convo()[5:]]
    assert client.count_chat_prompt_tokens.call_count == 4


def _packed_render(messages: list[dict], **_: object) -> int:
    """A stand-in engine count: a 300-token tool preamble, six chars per token."""
    return 300 + sum(4 + -(-len(m["content"]) // 6) for m in messages)


def test_fit_chat_context_keeps_every_turn_the_engine_count_fits() -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.side_effect = _packed_render
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2652  # a prompt budget of 1500 tokens
    msgs: list[dict] = [{"role": "system", "content": "s"}]
    for i in range(30):
        msgs.append({"role": ("user", "assistant")[i % 2], "content": "ab12" * 60})
    msgs.append({"role": "user", "content": "q"})
    fit = max(n for n in range(1, len(msgs)) if _packed_render([msgs[0], *msgs[-n:]]) <= 1500)
    estimated = fit_chat_window(msgs, [_SEARCH_TOOL], 1500, None)
    assert fit > len(estimated.messages) - 1

    out = p._fit_chat_context(msgs, [_SEARCH_TOOL], None, "m")

    assert out == [msgs[0], *msgs[-fit:]]
    assert _packed_render(out) <= 1500


def test_fit_chat_context_renders_once_far_under_the_budget() -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.side_effect = _rendered_count
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 16_384
    msgs = _tool_convo()

    assert p._fit_chat_context(msgs, [_SEARCH_TOOL], None, "m") == msgs
    assert client.count_chat_prompt_tokens.call_count == 1


def _short_tool_convo() -> list[dict]:
    """Two turns and a question: the estimate sits far under the 896 budget."""
    return [
        {"role": "system", "content": "s"},
        *_tool_convo()[1:5],
        {"role": "user", "content": "q"},
    ]


def test_fit_chat_context_refuses_a_tool_prompt_the_estimate_leaves_under_the_budget() -> None:
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    client = _fake_client()
    client.count_chat_prompt_tokens.return_value = 5000
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2048
    estimate = fit_chat_window(_short_tool_convo(), [_SEARCH_TOOL], 10**6, None).prompt_tokens
    assert estimate < 0.8 * 896  # under any 0.937 ratio gate

    with pytest.raises(ProviderError, match="Prompt of about 5000 tokens") as excinfo:
        p._fit_chat_context(_short_tool_convo(), [_SEARCH_TOOL], None, "m")
    assert excinfo.value.kind is ProviderErrorKind.CONTEXT_OVERFLOW


def test_fit_chat_context_does_not_render_an_empty_tool_list() -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.return_value = 10
    p = _tool_convo_near_budget_provider(client)

    p._fit_chat_context(_tool_convo(), [], None, "m")

    client.count_chat_prompt_tokens.assert_not_called()


def test_fit_chat_context_surfaces_a_render_error() -> None:
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    client = _fake_client()
    client.count_chat_prompt_tokens.side_effect = ProviderError(
        "render failed", kind=ProviderErrorKind.BAD_REQUEST
    )
    p = _tool_convo_near_budget_provider(client)

    with pytest.raises(ProviderError, match="render failed"):
        p._fit_chat_context(_tool_convo(), [_SEARCH_TOOL], None, "m")


def test_render_count_passes_the_options_the_chat_call_sends() -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.return_value = 10
    p = _tool_convo_near_budget_provider(client)

    p._fit_chat_context(_tool_convo(), [_SEARCH_TOOL], {"temperature": 0.25}, "m")

    assert client.count_chat_prompt_tokens.call_args.kwargs["options"] == {"temperature": 0.25}


def test_render_count_retries_through_the_chat_role(monkeypatch) -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.return_value = 10
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    roles: list[WorkerRole | None] = []
    real = p._with_rediscover

    def spy(call, *, role=None):
        roles.append(role)
        return real(call, role=role)

    monkeypatch.setattr(p, "_with_rediscover", spy)

    assert p._render_count(_tool_convo(), [_SEARCH_TOOL], None, None) == 10
    assert roles == [WorkerRole.CHAT]


def _no_route_client() -> MagicMock:
    client = _fake_client()
    client.profile = SimpleNamespace(tokenize_path=None)
    client.count_chat_prompt_tokens.side_effect = AssertionError("no tokenize route")
    return client


def test_chat_count_is_none_for_an_engine_with_no_tokenize_route() -> None:
    p = _provider_with_clients({WorkerRole.CHAT: [_no_route_client()]})
    assert p._chat_count([_SEARCH_TOOL], None, None) is None


def test_the_count_is_withheld_when_one_chat_client_has_no_tokenize_route() -> None:
    p = _provider_with_clients({WorkerRole.CHAT: [_fake_client(), _no_route_client()]})
    assert p._chat_count(None, None, None) is None


def test_the_count_is_offered_with_no_chat_client() -> None:
    p = _provider_with_clients({WorkerRole.CHAT: []})
    assert p._chat_count(None, None, None) is not None


def test_chat_count_asks_the_engine_for_its_rendered_count() -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.return_value = 42
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    count = p._chat_count([_SEARCH_TOOL], "auto", None)
    assert count is not None
    assert count(_tool_convo()) == 42
    assert client.count_chat_prompt_tokens.call_args.kwargs["tool_choice"] == "auto"


def test_a_no_count_engine_holds_a_tool_chat_by_the_bound_without_counting() -> None:
    p = _provider_with_clients({WorkerRole.CHAT: [_no_route_client()]})
    p._chat_ctx = 2048
    msgs = _tool_convo()
    assert p._fit_chat_context(msgs, [_SEARCH_TOOL], None, "m") == msgs


def test_an_oversize_floor_is_refused_before_any_engine_request() -> None:
    client = _fake_client()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2048
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "x" * 9000}]
    with pytest.raises(ProviderError) as excinfo:
        p._fit_chat_context(msgs, None, None, "m")
    assert excinfo.value.kind is ProviderErrorKind.CONTEXT_OVERFLOW
    client.count_chat_prompt_tokens.assert_not_called()


def test_an_oversize_floor_is_refused_with_no_engine_running(engine_installed: Path) -> None:
    p = _provider_with_clients({})
    p._chat_ctx = 2048
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "x" * 9000}]
    with pytest.raises(ProviderError) as excinfo:
        p._fit_chat_context(msgs, None, None, "m")
    assert excinfo.value.kind is ProviderErrorKind.CONTEXT_OVERFLOW


def test_fit_chat_context_does_not_render_a_prompt_without_tools() -> None:
    client = _fake_client()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2048

    p._fit_chat_context(_tool_convo(), None, None, "m")

    client.count_chat_prompt_tokens.assert_not_called()


def test_vision_ocr_routes_to_engine_for_configured_model(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    client = _fake_client()
    client.chat_abortable.return_value = _page_reply("ocr text")
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    assert p.vision_ocr(b"png", "org/repo/v.gguf") == "ocr text"


def test_vision_ocr_waiting_for_a_slot_stops_on_cancel(monkeypatch) -> None:
    # A page queued behind a full vision server gives up its wait once the run is
    # cancelled, instead of taking the slot and running a model call nobody wants.
    import threading

    from lilbee.runtime.cancellation import TaskCancelledError

    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    monkeypatch.setattr(cfg, "vision_ocr_concurrency", 1)
    client = _fake_client()
    client.chat_abortable.return_value = _page_reply("ocr text")
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    cancel = threading.Event()
    raised: list[BaseException] = []

    def _page() -> None:
        try:
            p.vision_ocr(b"png", "org/repo/v.gguf", cancel=cancel)
        except BaseException as exc:
            raised.append(exc)

    with prov_mod._VISION_DISPATCHER.slot(_pool(prov_mod._VisionReplica(client, 1))):
        waiter = threading.Thread(target=_page, daemon=True)
        waiter.start()
        waiter.join(timeout=0.3)
        assert waiter.is_alive()  # parked behind the held slot
        cancel.set()
        waiter.join(timeout=5.0)
        assert not waiter.is_alive()
    assert [type(exc) for exc in raised] == [TaskCancelledError]
    client.chat_abortable.assert_not_called()


_HELD_PAGE_BODY = b'data: {"choices":[{"delta":{"content":"page"}}]}\n\ndata: [DONE]\n\n'
_HELD_PAGE_RESPONSE = (
    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n"
    b"content-length: %d\r\n\r\n%s" % (len(_HELD_PAGE_BODY), _HELD_PAGE_BODY)
)


class _HeldHeadersServer:
    """A loopback server that holds a request's response headers for five seconds."""

    def __init__(self) -> None:
        import socket

        self.release = threading.Event()
        self.received = threading.Event()
        self.disconnected = threading.Event()
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}"
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        conn, _addr = self._listener.accept()
        with conn:
            conn.recv(1 << 20)  # the request; its body is not needed
            self.received.set()
            held_until = time.monotonic() + 5.0
            while not self.release.wait(0.05):
                if time.monotonic() >= held_until:
                    conn.settimeout(5.0)
                    conn.sendall(_HELD_PAGE_RESPONSE)
                    return
                conn.settimeout(0.0)
                try:
                    closed = conn.recv(1 << 16) == b""
                except BlockingIOError:
                    closed = False
                except ConnectionResetError:
                    closed = True
                if closed:
                    self.disconnected.set()
                    return

    def close(self) -> None:
        self.release.set()
        self._thread.join(timeout=5.0)
        self._listener.close()


@pytest.mark.parametrize("timeout", [300.0, 0.0], ids=["timed", "no-timeout"])
def test_vision_ocr_cancel_aborts_a_page_whose_headers_have_not_arrived(
    monkeypatch, timeout: float
) -> None:
    # A page sent to a server that is still holding its response headers (queued
    # behind other pages, or encoding the image) stops while the server holds them,
    # and its connection closes so the server can drop the request.
    from lilbee.runtime.cancellation import TaskCancelledError

    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    server = _HeldHeadersServer()
    try:
        client = LlamaServerClient(
            server.url, "vision-model", profile=LLAMA.request_profile(WorkerRole.CHAT)
        )
        p = _provider_with_clients({WorkerRole.VISION: [client]})
        cancel = threading.Event()

        def cancel_once_sent() -> None:
            server.received.wait(10.0)
            cancel.set()

        threading.Thread(target=cancel_once_sent, daemon=True).start()
        with pytest.raises(TaskCancelledError):
            p.vision_ocr(b"png", "org/repo/v.gguf", timeout=timeout, cancel=cancel)
        # Set only when the client closes before the server sends its headers.
        assert server.disconnected.wait(2.0)
        assert client.in_flight == 0
    finally:
        server.close()


def test_the_vision_role_still_refuses_a_named_model(monkeypatch) -> None:
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    p = _provider_with_clients({WorkerRole.VISION: [_fake_client()]})
    # override != the server's configured vision model -> hard error (no fallback)
    with pytest.raises(ProviderError, match="serves the configured vision model") as excinfo:
        p.vision_ocr(b"png", "org/repo/other.gguf")
    assert excinfo.value.kind is ProviderErrorKind.BAD_REQUEST


@pytest.mark.parametrize(("timeout", "deadline_s"), [(None, None), (0.0, None), (5.0, 5.0)])
def test_vision_call_streams_every_page_under_its_deadline(
    timeout: float | None, deadline_s: float | None
) -> None:
    # Every OCR timeout setting streams through the abortable call; 0 means no deadline.
    client = _fake_client()
    client.chat_abortable.return_value = _page_reply("OCR text")
    assert prov_mod._vision_call(client, [{"role": "user", "content": "x"}], timeout) == "OCR text"
    assert client.chat_abortable.call_args.kwargs["deadline_s"] == deadline_s
    client.chat.assert_not_called()


def test_a_vision_page_cut_at_the_token_cap_fails_on_its_replica(monkeypatch) -> None:
    """A page cut at the token cap fails as a page; the replica stays healthy."""
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    client = _fake_client()
    client.chat_abortable.return_value = ChatResult(
        text="half a page", tool_calls=(), finish_reason=FinishReason.LENGTH
    )
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    with pytest.raises(ProviderError, match=re.escape(VISION_PAGE_CUT_ERROR)) as raised:
        p.vision_ocr(b"png", "org/repo/v.gguf")
    assert str(raised.value) == (
        "Vision OCR stopped at the output token limit before the page ended."
    )
    assert client.chat_abortable.call_count == 1
    client.mark_unhealthy.assert_not_called()


def test_a_vision_page_with_an_unknown_finish_string_fails_on_its_replica(monkeypatch) -> None:
    """A page that ends with a finish string lilbee does not know fails as a page."""
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    client = _fake_client()
    client.chat_abortable.return_value = ChatResult(
        text="maybe half a page", tool_calls=(), finish_reason=FinishReason.coerce("eos_token")
    )
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    with pytest.raises(ProviderError, match=re.escape(VISION_PAGE_UNKNOWN_FINISH_ERROR)):
        p.vision_ocr(b"png", "org/repo/v.gguf")
    assert client.chat_abortable.call_count == 1
    client.mark_unhealthy.assert_not_called()


@pytest.mark.parametrize(
    "reason", [FinishReason.STOP, FinishReason.TOOL_CALLS, FinishReason.CONTENT_FILTER], ids=str
)
def test_a_vision_page_that_ended_for_any_other_reason_keeps_its_text(
    reason: FinishReason,
) -> None:
    """Only a stop at the token limit fails a page."""
    client = _fake_client()
    client.chat_abortable.return_value = ChatResult(
        text="page text", tool_calls=(), finish_reason=reason
    )
    assert prov_mod._vision_call(client, [{"role": "user", "content": "x"}], None) == "page text"


def _page_cut_after_a_frame(cause: httpx.TransportError) -> Exception:
    """The error of a vision page whose stream broke with *cause* after its first frame."""
    from lilbee.providers.fleet.client import StreamInterruptedError

    try:
        raise StreamInterruptedError() from cause
    except StreamInterruptedError as exc:
        return exc


@pytest.mark.parametrize(
    "cause", [httpx.ReadTimeout("silent"), httpx.RemoteProtocolError("closed")], ids=str
)
def test_a_vision_page_cut_after_a_frame_fails_with_the_transport_error(cause) -> None:
    """A page cut after a frame is a connection failure, as at the base, not a cut answer."""
    client = _fake_client()
    client.chat_abortable.side_effect = _page_cut_after_a_frame(cause)
    with pytest.raises(type(cause)) as caught:
        prov_mod._vision_call(client, [{"role": "user", "content": "x"}], None)
    assert caught.value is cause
    assert prov_mod.is_connection_failure(caught.value)


def test_a_vision_page_cut_after_a_frame_fails_over_to_another_replica() -> None:
    cut, alive = _fake_client(), _fake_client()
    cut.chat_abortable.side_effect = _page_cut_after_a_frame(httpx.ReadTimeout("silent"))
    alive.chat_abortable.return_value = _page_reply("ocr text")
    pool = _pool(prov_mod._VisionReplica(cut, 2), prov_mod._VisionReplica(alive, 1))
    page = [{"role": "user", "content": "x"}]
    result = prov_mod._dispatch_vision(pool, lambda c: prov_mod._vision_call(c, page, None))
    assert result == "ocr text"
    cut.mark_unhealthy.assert_called_once()
    alive.mark_healthy.assert_called_once()


def test_vision_ocr_hands_the_cancel_to_the_streamed_page(monkeypatch) -> None:
    # The page in flight on the server stops streaming when the run is cancelled.
    import threading

    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    client = _fake_client()
    client.chat_abortable.return_value = _page_reply("ocr text")
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    cancel = threading.Event()
    assert p.vision_ocr(b"png", "org/repo/v.gguf", timeout=30.0, cancel=cancel) == "ocr text"
    assert client.chat_abortable.call_args.kwargs["cancel"] is cancel


def test_vision_call_caps_output_tokens_and_sets_repeat_penalty(monkeypatch) -> None:
    # The repeat penalty stops a page looping one line; the token cap backstops it.
    monkeypatch.setattr(cfg, "vision_ocr_max_tokens", 4096)
    client = _fake_client()
    client.chat_abortable.return_value = _page_reply("OCR text")
    prov_mod._vision_call(client, [{"role": "user", "content": "x"}], None)
    assert client.chat_abortable.call_args.kwargs["options"] == {
        "max_tokens": 4096,
        "repeat_penalty": 1.1,
        "repeat_last_n": 64,
    }


def test_vision_ocr_timed_request_carries_repeat_penalty(monkeypatch) -> None:
    # The ingest path runs with ocr_timeout set; the options go out on the abortable call.
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    monkeypatch.setattr(cfg, "vision_ocr_max_tokens", 1024)
    client = _fake_client()
    client.chat_abortable.return_value = _page_reply("ocr text")
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    assert p.vision_ocr(b"png", "org/repo/v.gguf", timeout=300.0) == "ocr text"
    sent = client.chat_abortable.call_args.kwargs["options"]
    assert sent == {"max_tokens": 1024, "repeat_penalty": 1.1, "repeat_last_n": 64}


@pytest.mark.parametrize("timeout", [300.0, None, 0.0], ids=["timed-ingest", "untimed", "zero"])
def test_vision_ocr_request_body_carries_sampler_options(
    monkeypatch, timeout: float | None
) -> None:
    # A real client over a mock transport: the options must reach the posted JSON body.
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    monkeypatch.setattr(cfg, "vision_ocr_max_tokens", 1024)
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200, text='data: {"choices":[{"delta":{"content":"page"}}]}\n\ndata: [DONE]\n\n'
        )

    client = LlamaServerClient(
        "http://gpu",
        "vision-model",
        async_transport=httpx.MockTransport(handler),
        profile=LLAMA.request_profile(WorkerRole.CHAT),
    )
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    assert p.vision_ocr(b"png", "org/repo/v.gguf", timeout=timeout) == "page"
    (body,) = bodies
    assert body["stream"] is True  # llama-server stops generating only for a closed stream
    assert body["messages"]  # the page image and prompt are in the same body
    assert body["max_tokens"] == 1024
    assert body["repeat_penalty"] == 1.1
    assert body["repeat_last_n"] == 64


def test_vision_ocr_retries_a_gateway_error_then_succeeds(monkeypatch) -> None:
    # A 502 mid-ingest is a replica restarting; the vision path backs off and
    # retries so the page is ingested, not dropped.
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    gateway = ProviderError("HTTP 502", kind=ProviderErrorKind.SERVER)
    client = _fake_client()
    client.chat_abortable.side_effect = [gateway, gateway, _page_reply("ocr text")]
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    assert p.vision_ocr(b"png", "org/repo/v.gguf") == "ocr text"
    assert client.chat_abortable.call_count == 3


def test_vision_ocr_reports_a_429_after_one_request(monkeypatch) -> None:
    # A 429 is llama-swap's concurrency limit, sized for several processes at
    # full load, so the page fails with the busy error instead of adding to it.
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    monkeypatch.setattr("lilbee.providers.fleet.client.time.monotonic", lambda: 0.0)
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    busy = ProviderError("busy", kind=ProviderErrorKind.RATE_LIMIT)
    client = _fake_client()
    client.chat_abortable.side_effect = [busy, _page_reply("ocr text")]
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    with pytest.raises(ProviderError) as excinfo:
        p.vision_ocr(b"png", "org/repo/v.gguf", timeout=300.0)
    assert excinfo.value.kind is ProviderErrorKind.RATE_LIMIT
    assert client.chat_abortable.call_count == 1


def test_vision_ocr_retries_past_attempt_cap_until_deadline(monkeypatch) -> None:
    # A replica that restarts for longer than the fixed attempt budget: the
    # image keeps retrying until its own deadline rather than being dropped
    # after _VISION_GATEWAY_RETRIES attempts (bb-z34 regression).
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    monkeypatch.setattr("lilbee.providers.fleet.client.time.monotonic", lambda: 0.0)
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    gateway = ProviderError("HTTP 502", kind=ProviderErrorKind.SERVER)
    client = _fake_client()
    retries = prov_mod._VISION_GATEWAY_RETRIES
    client.chat_abortable.side_effect = [gateway] * (retries + 5) + [_page_reply("ocr text")]
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    assert p.vision_ocr(b"png", "org/repo/v.gguf", timeout=300.0) == "ocr text"
    assert client.chat_abortable.call_count == retries + 6


def test_vision_ocr_gives_up_when_deadline_passes(monkeypatch) -> None:
    # A replica that never comes back fails the page once its deadline passes.
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    clock = {"t": 0.0}
    monkeypatch.setattr("lilbee.providers.fleet.client.time.monotonic", lambda: clock["t"])
    monkeypatch.setattr("lilbee.providers.fleet.provider.time.monotonic", lambda: clock["t"])
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    monkeypatch.setattr(cfg, "vision_load_budget_s", 0.0)  # deadline == the 20s timeout

    def _gateway(*_a, **_k):
        clock["t"] += 5.0  # each attempt advances the clock toward the deadline
        raise ProviderError("HTTP 502", kind=ProviderErrorKind.SERVER)

    client = _fake_client()
    client.chat_abortable.side_effect = _gateway
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    with pytest.raises(ProviderError) as excinfo:
        p.vision_ocr(b"png", "org/repo/v.gguf", timeout=20.0)
    assert excinfo.value.kind is ProviderErrorKind.SERVER


def test_vision_ocr_deadline_passed_before_generation_raises_timeout(monkeypatch) -> None:
    # A slot that only frees after the image's deadline has already passed yields a
    # user-facing timeout, not the internal budget-exhausted signal.
    from lilbee.providers.base import ProviderError

    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    monkeypatch.setattr(cfg, "vision_load_budget_s", 0.0)  # deadline == the 20s timeout
    ticks = iter([0.0, 100.0])  # deadline computed at 0; the slot frees at 100 (past 20)
    monkeypatch.setattr("lilbee.providers.fleet.provider.time.monotonic", lambda: next(ticks))
    client = _fake_client()
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    with pytest.raises(ProviderError, match="timed out waiting for a free vision slot"):
        p.vision_ocr(b"png", "org/repo/v.gguf", timeout=20.0)
    client.chat_abortable.assert_not_called()  # the deadline lapsed before any generation ran


def test_vision_ocr_does_not_retry_non_busy_errors(monkeypatch) -> None:
    # A genuine extraction failure must surface immediately, not burn the budget.
    from lilbee.providers.base import ProviderError

    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    client = _fake_client()
    client.chat_abortable.side_effect = ProviderError("boom")
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    with pytest.raises(ProviderError, match="boom"):
        p.vision_ocr(b"png", "org/repo/v.gguf")
    assert client.chat_abortable.call_count == 1


def test_vision_pool_pairs_each_replica_with_its_fitted_slots(monkeypatch) -> None:
    # Dispatch admits per replica at the servers' fitted --parallel slots: planning
    # can fit fewer slots than vision_ocr_concurrency asks for, and admitting more
    # than the real slot count oversubscribes that server into a 429 storm.
    monkeypatch.setattr(cfg, "vision_ocr_concurrency", 16)
    first_client, second_client = _fake_client(), _fake_client()
    p = _provider_with_clients({WorkerRole.VISION: [first_client, second_client]})
    p._role_group[WorkerRole.VISION] = SwapGroup.VISION
    p._launches[SwapGroup.VISION] = (
        _fake_launch(WorkerRole.VISION, slots=3),
        _fake_launch(WorkerRole.VISION, slots=2, replica=1),
    )
    assert p._live_vision_pool(float("inf")).pick(list) == [
        prov_mod._VisionReplica(first_client, 3),
        prov_mod._VisionReplica(second_client, 2),
    ]


def test_vision_pool_falls_back_to_configured_slots(monkeypatch) -> None:
    # Without a launch snapshot (mid-reload) the configured per-server ceiling holds.
    monkeypatch.setattr(cfg, "vision_ocr_concurrency", 4)
    client = _fake_client()
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    assert p._live_vision_pool(float("inf")).pick(list) == [prov_mod._VisionReplica(client, 4)]


def test_vision_pool_falls_back_on_launch_client_mismatch(monkeypatch) -> None:
    # A launch snapshot that no longer matches the client pool (mid-reload race)
    # must not misassign slot counts; the configured ceiling applies instead.
    monkeypatch.setattr(cfg, "vision_ocr_concurrency", 4)
    clients = [_fake_client(), _fake_client()]
    p = _provider_with_clients({WorkerRole.VISION: clients})
    p._role_group[WorkerRole.VISION] = SwapGroup.VISION
    p._launches[SwapGroup.VISION] = (_fake_launch(WorkerRole.VISION, slots=3),)
    pool = p._live_vision_pool(float("inf"))
    assert [replica.slots for replica in pool.pick(list)] == [4, 4]


def test_vision_slot_capacity_sums_fitted_launch_slots() -> None:
    # The ingest fan-out sizes to this: the sum of the running servers' fitted slots.
    p = _provider_with_clients({WorkerRole.VISION: [_fake_client(), _fake_client()]})
    p._role_group[WorkerRole.VISION] = SwapGroup.VISION
    p._launches[SwapGroup.VISION] = (
        _fake_launch(WorkerRole.VISION, slots=3),
        _fake_launch(WorkerRole.VISION, slots=2, replica=1),
    )
    assert p.vision_slot_capacity() == 5


def test_vision_slot_capacity_none_before_fleet_up() -> None:
    # No launch snapshot yet: the fan-out keeps its own estimate.
    assert FleetProvider().vision_slot_capacity() is None


@pytest.fixture
def ocr_gated_engine(monkeypatch, tmp_path: Path):
    """An engine planned by the real plan_all_launches, one fake launch per enrolled role."""
    swap = _install_engine(monkeypatch, tmp_path, launches=[])
    by_role = {role: _fake_launch(role) for role in (WorkerRole.CHAT, WorkerRole.VISION)}
    plans: list[set[WorkerRole]] = []

    def _plan(roles, *_args, engines) -> planning_mod.FleetPlan:
        plans.append(set(roles))
        return planning_mod.FleetPlan(tuple(by_role[role] for role in by_role if role in roles))

    ocr_client = _fake_client()
    ocr_client.chat_abortable.return_value = _page_reply("ocr text")
    monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: ocr_client)
    monkeypatch.setattr(planning_mod, "plan_all_launches", _real_plan_all_launches)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.resolve_llama_server",
        lambda: Path("/bin/llama-server"),
    )
    monkeypatch.setattr(planning_mod, "_plan_devices", lambda _binary, engine: [])
    monkeypatch.setattr(planning_mod, "plan_launches", _plan)
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    yield SimpleNamespace(swap=swap, plans=plans)
    planning_mod.revoke_vision_on_request()


def _started_roles(swap: _FakeSwap) -> set[WorkerRole]:
    return {launch.role for launches in swap.started for launch in launches}


def _provider_without_preload(monkeypatch) -> FleetProvider:
    """A FleetProvider whose reloads load no model off-thread."""
    p = FleetProvider()
    monkeypatch.setattr(p, "_preload_restarted", lambda _restarted: None)
    return p


@pytest.mark.parametrize(("ocr_on", "vision_warmed"), [(False, False), (True, True)])
def test_warm_up_starts_and_warms_vision_only_when_ocr_is_on(
    monkeypatch, ocr_gated_engine, ocr_on: bool, vision_warmed: bool
) -> None:
    monkeypatch.setattr(cfg, "ocr", OcrMode.AUTO if ocr_on else OcrMode.OFF)
    warmed: list[WorkerRole] = []
    monkeypatch.setattr(prov_mod, "_warm_role", lambda role, _client: warmed.append(role))
    p = FleetProvider()
    monkeypatch.setattr(p, "_prewarm_chat_weights", lambda: None)
    p._warm_up_blocking()
    assert WorkerRole.CHAT in warmed  # the warm ran
    assert (WorkerRole.VISION in warmed) is vision_warmed
    assert (WorkerRole.VISION in _started_roles(ocr_gated_engine.swap)) is vision_warmed


@pytest.mark.parametrize("ocr_on", [False, True])
def test_toggling_ocr_at_runtime_replans_the_vision_role(
    monkeypatch, ocr_gated_engine, ocr_on: bool
) -> None:
    monkeypatch.setattr(cfg, "ocr", OcrMode.OFF if ocr_on else OcrMode.AUTO)
    p = _provider_without_preload(monkeypatch)
    p._ensure_fleet(list(WorkerRole))
    assert (WorkerRole.VISION in p._clients) is not ocr_on
    monkeypatch.setattr(cfg, "ocr", OcrMode.AUTO if ocr_on else OcrMode.OFF)
    p.reload_role(WorkerRole.VISION, wait=True)
    assert (WorkerRole.VISION in p._clients) is ocr_on
    assert WorkerRole.CHAT in p._clients


def test_vision_ocr_with_ocr_off_starts_vision_for_the_request(
    monkeypatch, ocr_gated_engine
) -> None:
    monkeypatch.setattr(cfg, "ocr", OcrMode.OFF)
    p = _provider_without_preload(monkeypatch)
    p._ensure_fleet(list(WorkerRole))
    assert WorkerRole.VISION not in p._clients
    assert p.vision_ocr(b"png", "org/repo/v.gguf") == "ocr text"
    assert p.vision_ocr(b"png", "org/repo/v.gguf") == "ocr text"
    assert WorkerRole.VISION in _started_roles(ocr_gated_engine.swap)
    assert len(ocr_gated_engine.plans) == 3  # demand, build, then one re-plan for vision


def test_vision_ocr_with_ocr_on_does_not_replan(monkeypatch, ocr_gated_engine) -> None:
    monkeypatch.setattr(cfg, "ocr", OcrMode.AUTO)
    p = FleetProvider()
    p._ensure_fleet(list(WorkerRole))
    plans_after_build = len(ocr_gated_engine.plans)
    assert p.vision_ocr(b"png", "org/repo/v.gguf") == "ocr text"
    assert len(ocr_gated_engine.plans) == plans_after_build


def test_vision_ocr_without_a_vision_model_does_not_replan(monkeypatch, ocr_gated_engine) -> None:
    from lilbee.providers.base import ProviderError

    monkeypatch.setattr(cfg, "vision_model", "")
    p = FleetProvider()
    p._ensure_fleet(list(WorkerRole))
    plans_after_build = len(ocr_gated_engine.plans)
    with pytest.raises(ProviderError):
        p.vision_ocr(b"png", "")
    assert len(ocr_gated_engine.plans) == plans_after_build
    assert WorkerRole.CHAT in p._clients  # the fleet came up without vision


def test_concurrent_vision_ocr_with_ocr_off_starts_vision_once(
    monkeypatch, ocr_gated_engine
) -> None:
    monkeypatch.setattr(cfg, "ocr", OcrMode.OFF)
    p = _provider_without_preload(monkeypatch)
    p._ensure_fleet(list(WorkerRole))
    pages = 4
    arrived = threading.Condition()
    arrivals = {"n": 0}
    serve = p._serve_vision_on_request

    def _counted_serve() -> None:
        with arrived:
            arrivals["n"] += 1
            arrived.notify_all()
        serve()

    plan = planning_mod.plan_launches

    def _held_plan(roles, *args, engines) -> planning_mod.FleetPlan:
        if WorkerRole.VISION in roles:
            # Hold the first vision re-plan until every page is inside the start.
            with arrived:
                assert arrived.wait_for(lambda: arrivals["n"] == pages, timeout=10)
        return plan(roles, *args, engines=engines)

    monkeypatch.setattr(p, "_serve_vision_on_request", _counted_serve)
    monkeypatch.setattr(planning_mod, "plan_launches", _held_plan)
    results: list[object] = []

    def _page() -> None:
        try:
            results.append(p.vision_ocr(b"png", "org/repo/v.gguf"))
        except Exception as exc:
            results.append(exc)

    workers = [threading.Thread(target=_page) for _ in range(pages)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=20)
    assert results == ["ocr text"] * pages
    assert sum(WorkerRole.VISION in plan for plan in ocr_gated_engine.plans) == 1


def test_a_failed_vision_start_lets_the_next_page_retry(monkeypatch, ocr_gated_engine) -> None:
    from lilbee.providers.base import ProviderError

    monkeypatch.setattr(cfg, "ocr", OcrMode.OFF)
    p = _provider_without_preload(monkeypatch)
    p._ensure_fleet(list(WorkerRole))
    reload_pass = p._reload_pass
    failures = iter([ProviderError("engine refused")])

    def _fail_once(*args, **kwargs) -> None:
        failure = next(failures, None)
        if failure is not None:
            raise failure
        reload_pass(*args, **kwargs)

    monkeypatch.setattr(p, "_reload_pass", _fail_once)
    with pytest.raises(ProviderError, match="engine refused"):
        p.vision_ocr(b"png", "org/repo/v.gguf")
    assert not planning_mod.vision_role_wanted("org/repo/v.gguf")  # the grant was dropped
    assert p.vision_ocr(b"png", "org/repo/v.gguf") == "ocr text"  # the next page retried


def test_a_vision_setting_reload_revokes_the_request_grant(monkeypatch, ocr_gated_engine) -> None:
    monkeypatch.setattr(cfg, "ocr", OcrMode.OFF)
    p = _provider_without_preload(monkeypatch)
    p._ensure_fleet(list(WorkerRole))
    p.vision_ocr(b"png", "org/repo/v.gguf")
    assert WorkerRole.VISION in p._clients
    p.reload_role(WorkerRole.VISION, wait=True)
    assert WorkerRole.VISION not in p._clients


def test_vision_dispatcher_caps_each_replica_at_its_slots() -> None:
    # The ingest fan-out can launch far more concurrent OCR requests than the
    # servers have slots; the dispatcher assigns a request to a replica only while
    # that replica has a free slot, so no server can ever be oversubscribed by
    # lilbee's own traffic. All callers still run.
    import threading
    import time

    dispatcher = prov_mod._VisionDispatcher()
    replica_a, replica_b = _fake_client(), _fake_client()
    pool = _pool(prov_mod._VisionReplica(replica_a, 2), prov_mod._VisionReplica(replica_b, 1))

    lock = threading.Lock()
    live: dict[int, int] = {}
    peaks: dict[int, int] = {}
    ran = 0

    def _hold() -> None:
        nonlocal ran
        with dispatcher.slot(pool) as client:
            key = id(client)
            with lock:
                live[key] = live.get(key, 0) + 1
                peaks[key] = max(peaks.get(key, 0), live[key])
            time.sleep(0.02)
            with lock:
                live[key] -= 1
                ran += 1

    threads = [threading.Thread(target=_hold) for _ in range(9)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert ran == 9  # every caller ran, queued in-process instead of 429ing
    assert peaks[id(replica_a)] <= 2 and peaks[id(replica_b)] <= 1  # per-replica cap
    assert set(peaks) == {id(replica_a), id(replica_b)}  # both replicas pulled work


def test_vision_dispatcher_blocks_on_a_full_pool_until_a_slot_frees() -> None:
    # Every slot held up front, so the waiter's first pick returns None and it
    # parks on the condition's timed re-poll; freeing a slot must wake it. Filling
    # the pool before the waiter starts makes the block deterministic rather than
    # relying on threads racing into a full pool.
    import threading

    dispatcher = prov_mod._VisionDispatcher()
    only = _fake_client()
    pool = _pool(prov_mod._VisionReplica(only, 1))

    acquired = threading.Event()

    def _wait_for_slot() -> None:
        with dispatcher.slot(pool):
            acquired.set()

    with dispatcher.slot(pool) as held:
        assert held is only  # the pool's one slot is now taken
        waiter = threading.Thread(target=_wait_for_slot)
        waiter.start()
        # The waiter cannot get in while the slot is held; it is parked in the
        # condition wait, not spinning on a busy pool.
        assert not acquired.wait(timeout=0.2)
    # Slot released here; release notifies the waiter, which wakes and acquires.
    assert acquired.wait(timeout=5.0)
    waiter.join(timeout=5.0)
    assert not waiter.is_alive()


def test_vision_dispatcher_prefers_replica_with_most_free_slots() -> None:
    # Balanced routing drains fastest: the next request goes to the replica with
    # the most free slots, not to whichever raced ahead.
    dispatcher = prov_mod._VisionDispatcher()
    roomy, tight = _fake_client(), _fake_client()
    pool = _pool(prov_mod._VisionReplica(tight, 1), prov_mod._VisionReplica(roomy, 3))
    with dispatcher.slot(pool) as first, dispatcher.slot(pool) as second:
        assert first is roomy  # 3 free beats 1
        assert second is roomy  # still 2 free vs 1
        with dispatcher.slot(pool) as third:
            assert third is tight  # 1 free each; the earlier pool entry wins the tie


def test_vision_dispatcher_skips_unhealthy_replica() -> None:
    # A replica marked unhealthy takes no new assignments; its slots are dead
    # weight until the half-open cooldown re-admits it.
    dispatcher = prov_mod._VisionDispatcher()
    dead, alive = _fake_client(), _fake_client()
    dead.healthy = False
    pool = _pool(prov_mod._VisionReplica(dead, 4), prov_mod._VisionReplica(alive, 1))
    with dispatcher.slot(pool) as client:
        assert client is alive


def test_vision_dispatcher_falls_back_when_all_unhealthy() -> None:
    # With every replica unhealthy the dispatcher still assigns (mirrors
    # _least_in_flight): the call surfaces the error instead of queueing forever,
    # and a success restores the replica.
    dispatcher = prov_mod._VisionDispatcher()
    dead = _fake_client()
    dead.healthy = False
    pool = _pool(prov_mod._VisionReplica(dead, 1))
    with dispatcher.slot(pool) as client:
        assert client is dead


def test_dispatch_vision_fails_over_and_marks_health() -> None:
    # A connection-dead replica is marked unhealthy and the request retries once
    # on another replica, mirroring _call_with_failover.
    import httpx as _httpx

    from lilbee.providers.base import ProviderError

    dead, alive = _fake_client(), _fake_client()
    dead.chat.side_effect = _httpx.ConnectError("refused")
    alive.chat.return_value = "ocr text"
    pool = _pool(prov_mod._VisionReplica(dead, 2), prov_mod._VisionReplica(alive, 1))
    result = prov_mod._dispatch_vision(pool, lambda c: c.chat([], options={}, stream=False))
    assert result == "ocr text"
    dead.mark_unhealthy.assert_called_once()
    alive.mark_healthy.assert_called_once()

    # With no other replica the failure surfaces as the no-replica error.
    lone = _fake_client()
    lone.chat.side_effect = _httpx.ConnectError("refused")
    with pytest.raises(ProviderError, match="no healthy replica"):
        prov_mod._dispatch_vision(
            _pool(prov_mod._VisionReplica(lone, 1)),
            lambda c: c.chat([], options={}, stream=False),
        )


def test_dispatch_vision_failover_wait_stops_on_cancel() -> None:
    # The failover waits for a slot on another replica; a cancel ends that wait too.
    import threading

    import httpx as _httpx

    from lilbee.runtime.cancellation import TaskCancelledError

    cancel = threading.Event()
    dead, busy = _fake_client(), _fake_client()

    def _refuse(*_args, **_kwargs):
        cancel.set()
        raise _httpx.ConnectError("refused")

    dead.chat.side_effect = _refuse
    pool = _pool(prov_mod._VisionReplica(dead, 2), prov_mod._VisionReplica(busy, 1))
    with (
        prov_mod._VISION_DISPATCHER.slot(_pool(prov_mod._VisionReplica(busy, 1))),
        pytest.raises(TaskCancelledError),
    ):
        prov_mod._dispatch_vision(pool, lambda c: c.chat([], options={}, stream=False), cancel)
    busy.chat.assert_not_called()


_EXITED_BODY = "llama-swap-error: [embed-0] upstream command exited prematurely"


_EXITED_MODEL = "acme/embed-GGUF/embed.gguf"


def _exited_embed_client(
    engine_log: Path | None, model_ref: str = _EXITED_MODEL
) -> LlamaServerClient:
    """A real client whose proxy answers every embed with llama-swap's exit body."""
    import httpx as _httpx

    def _handler(_request: _httpx.Request) -> _httpx.Response:
        return _httpx.Response(500, text=_EXITED_BODY)

    http = _httpx.Client(transport=_httpx.MockTransport(_handler), base_url="http://swap")
    return LlamaServerClient(
        "http://swap",
        "embed-0",
        http=http,
        model_ref=model_ref,
        engine_log=engine_log,
        rerank_pair=RerankPair(head=(1,), middle=(2,), tail=(2,)),
        profile=LLAMA.request_profile(WorkerRole.CHAT),
    )


def test_lone_replica_whose_engine_exited_names_the_death_and_the_log(
    monkeypatch, tmp_path: Path
) -> None:
    from lilbee.providers.base import ProviderError
    from lilbee.providers.fleet import client as client_mod

    monkeypatch.setattr(client_mod, "_fetch_log_tail", lambda _url, _headers: "")
    log = tmp_path / "llama-swap-embed.log"
    log.write_text("engine output\n", encoding="utf-8")
    client = _exited_embed_client(log)
    with pytest.raises(ProviderError) as info:
        prov_mod._call_with_failover(_pool(client), lambda c: c.embed(["a"]))
    assert str(info.value) == (
        f"The engine for {_EXITED_MODEL} stopped before it could answer (HTTP 500). "
        f"The full engine output is in {log}."
    )
    assert info.value.kind is ProviderErrorKind.CONNECTION


def test_exited_engine_without_a_known_log_still_names_the_death(monkeypatch) -> None:
    from lilbee.providers.base import ProviderError
    from lilbee.providers.fleet import client as client_mod

    monkeypatch.setattr(client_mod, "_fetch_log_tail", lambda _url, _headers: "")
    with pytest.raises(ProviderError) as info:
        prov_mod._call_with_failover(_pool(_exited_embed_client(None)), lambda c: c.embed(["a"]))
    assert str(info.value) == (
        f"The engine for {_EXITED_MODEL} stopped before it could answer (HTTP 500)."
    )


def test_lone_rerank_replica_whose_engine_exited_names_the_model_and_the_log(
    monkeypatch, tmp_path: Path
) -> None:
    from lilbee.providers.base import ProviderError
    from lilbee.providers.fleet import client as client_mod

    monkeypatch.setattr(client_mod, "_fetch_log_tail", lambda _url, _headers: "")
    log = tmp_path / "llama-swap-rerank.log"
    log.write_text("engine output\n", encoding="utf-8")
    client = _exited_embed_client(log)
    with pytest.raises(ProviderError) as info:
        prov_mod._call_with_failover(_pool(client), lambda c: c.rerank("q", ["a"]))
    assert str(info.value) == (
        f"The engine for {_EXITED_MODEL} stopped before it could answer (HTTP 500). "
        f"The full engine output is in {log}."
    )
    assert info.value.kind is ProviderErrorKind.CONNECTION


def test_lone_replica_whose_engine_exited_without_a_log_shows_what_it_printed(
    monkeypatch, tmp_path: Path
) -> None:
    from lilbee.providers.base import ProviderError
    from lilbee.providers.fleet import client as client_mod

    monkeypatch.setattr(
        client_mod, "_fetch_log_tail", lambda _url, _headers: "ggml_vulkan: no device\n"
    )
    log = tmp_path / "engine-embed-0.log"
    client = _exited_embed_client(log)
    with pytest.raises(ProviderError) as info:
        prov_mod._call_with_failover(_pool(client), lambda c: c.embed(["a"]))
    assert str(info.value) == (
        f"The engine for {_EXITED_MODEL} stopped before it could answer (HTTP 500). "
        f"The engine wrote no log to {log}. Its last output:\nggml_vulkan: no device"
    )


def test_lone_unreachable_replica_keeps_the_not_responding_text() -> None:
    import httpx as _httpx

    from lilbee.providers.base import ProviderError

    lone = _fake_client()
    lone.engine_log = Path("/engine/logs/llama-swap-embed.log")
    lone.embed.side_effect = _httpx.ConnectError("refused")
    with pytest.raises(ProviderError) as info:
        prov_mod._call_with_failover(_pool(lone), lambda c: c.embed(["a"]))
    assert str(info.value) == (
        "The model server is not responding and no healthy replica is available. "
        "It may be restarting; try again in a moment."
    )


def test_lone_vision_replica_whose_engine_exited_names_the_death(
    monkeypatch, tmp_path: Path
) -> None:
    from lilbee.providers.base import ProviderError
    from lilbee.providers.fleet import client as client_mod

    monkeypatch.setattr(client_mod, "_fetch_log_tail", lambda _url, _headers: "")
    log = tmp_path / "llama-swap-vision.log"
    log.write_text("engine output\n", encoding="utf-8")
    lone = _exited_embed_client(log)
    with pytest.raises(ProviderError) as info:
        prov_mod._dispatch_vision(
            _pool(prov_mod._VisionReplica(lone, 1)),
            lambda c: c.embed(["a"]),
        )
    assert str(info.value) == (
        f"The engine for {_EXITED_MODEL} stopped before it could answer (HTTP 500). "
        f"The full engine output is in {log}."
    )


@pytest.mark.parametrize(
    ("role", "model_id", "call"),
    [
        pytest.param(WorkerRole.EMBED, "embed-0", lambda p: p.embed(["a"]), id="embed"),
        pytest.param(WorkerRole.RERANK, "rerank-0", lambda p: p.rerank("q", ["a"]), id="rerank"),
    ],
)
def test_request_through_the_fleet_names_the_model_and_the_engine_own_log(
    engine_installed: Path, monkeypatch, tmp_path: Path, role: WorkerRole, model_id: str, call
) -> None:
    # The product path: the fleet builds the client from its swap group, so the
    # error a failed ingest or search records names that group's llama-swap log.
    from lilbee.providers.base import ProviderError
    from lilbee.providers.fleet import client as client_mod

    monkeypatch.setattr(client_mod, "_fetch_log_tail", lambda _url, _headers: "")
    launch = _fake_launch(role, weights_bytes=_GB)
    launch.model_id = model_id
    launch.rerank_mode = None
    swap = _FakeSwap()
    swap.log_path = tmp_path / "llama-swap-embed.log"
    (tmp_path / f"engine-{model_id}.log").write_text("engine output\n", encoding="utf-8")
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: swap)
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda r: launch.model if r is role else ""
    )
    monkeypatch.setattr(
        planning_mod, "role_model_placeable", lambda _role, _ref, _vram, *, engine: True
    )
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan((launch,)),
    )
    monkeypatch.setattr(
        prov_mod,
        "LlamaServerClient",
        lambda _endpoint, _model, **kwargs: _exited_embed_client(
            kwargs["engine_log"], kwargs["model_ref"]
        ),
    )
    with pytest.raises(ProviderError) as info:
        call(FleetProvider())
    assert str(info.value).startswith(f"The engine for {launch.model} stopped")
    assert str(info.value).endswith(
        f"The full engine output is in {swap.log_path.parent / f'engine-{model_id}.log'}."
    )


@pytest.mark.parametrize(
    ("role", "model_id", "call"),
    [
        pytest.param(WorkerRole.EMBED, "embed-0", lambda p: p.embed(["a"]), id="embed"),
        pytest.param(WorkerRole.RERANK, "rerank-0", lambda p: p.rerank("q", ["a"]), id="rerank"),
    ],
)
def test_request_through_the_fleet_with_no_engine_log_shows_what_it_printed(
    engine_installed: Path, monkeypatch, tmp_path: Path, role: WorkerRole, model_id: str, call
) -> None:
    # The product path with the engine's own log never written: the client the
    # fleet builds names the missing log and shows the output the swap kept.
    from lilbee.providers.base import ProviderError
    from lilbee.providers.fleet import client as client_mod

    monkeypatch.setattr(
        client_mod, "_fetch_log_tail", lambda _url, _headers: "ggml_vulkan: no device\n"
    )
    launch = _fake_launch(role, weights_bytes=_GB)
    launch.model_id = model_id
    launch.rerank_mode = None
    swap = _FakeSwap()
    swap.log_path = tmp_path / "llama-swap-embed.log"
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: swap)
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda r: launch.model if r is role else ""
    )
    monkeypatch.setattr(
        planning_mod, "role_model_placeable", lambda _role, _ref, _vram, *, engine: True
    )
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan((launch,)),
    )
    monkeypatch.setattr(
        prov_mod,
        "LlamaServerClient",
        lambda _endpoint, _model, **kwargs: _exited_embed_client(
            kwargs["engine_log"], kwargs["model_ref"]
        ),
    )
    with pytest.raises(ProviderError) as info:
        call(FleetProvider())
    assert str(info.value) == (
        f"The engine for {launch.model} stopped before it could answer (HTTP 500). "
        f"The engine wrote no log to {tmp_path / f'engine-{model_id}.log'}. "
        "Its last output:\nggml_vulkan: no device"
    )


def test_lone_rerank_replica_whose_engine_exited_without_a_log_shows_what_it_printed(
    monkeypatch, tmp_path: Path
) -> None:
    from lilbee.providers.base import ProviderError
    from lilbee.providers.fleet import client as client_mod

    monkeypatch.setattr(
        client_mod, "_fetch_log_tail", lambda _url, _headers: "ggml_vulkan: no device\n"
    )
    log = tmp_path / "engine-rerank-0.log"
    client = _exited_embed_client(log)
    with pytest.raises(ProviderError) as info:
        prov_mod._call_with_failover(_pool(client), lambda c: c.rerank("q", ["a"]))
    assert str(info.value) == (
        f"The engine for {_EXITED_MODEL} stopped before it could answer (HTTP 500). "
        f"The engine wrote no log to {log}. Its last output:\nggml_vulkan: no device"
    )


def test_lone_vision_replica_whose_engine_exited_without_a_log_shows_what_it_printed(
    monkeypatch, tmp_path: Path
) -> None:
    from lilbee.providers.base import ProviderError
    from lilbee.providers.fleet import client as client_mod

    monkeypatch.setattr(
        client_mod, "_fetch_log_tail", lambda _url, _headers: "ggml_vulkan: no device\n"
    )
    log = tmp_path / "engine-vision-0.log"
    lone = _exited_embed_client(log)
    with pytest.raises(ProviderError) as info:
        prov_mod._dispatch_vision(
            _pool(prov_mod._VisionReplica(lone, 1)),
            lambda c: c.embed(["a"]),
        )
    assert str(info.value) == (
        f"The engine for {_EXITED_MODEL} stopped before it could answer (HTTP 500). "
        f"The engine wrote no log to {log}. Its last output:\nggml_vulkan: no device"
    )


def test_dispatch_vision_marks_second_replica_unhealthy_on_retry_failure() -> None:
    # The failover leg stamps health too: a second dead replica is marked
    # unhealthy and the failure surfaces as the not-responding provider error.
    import httpx as _httpx

    dead_a, dead_b = _fake_client(), _fake_client()
    refused = _httpx.ConnectError("refused")
    dead_a.chat.side_effect = _httpx.ConnectError("refused")
    dead_b.chat.side_effect = refused
    pool = _pool(prov_mod._VisionReplica(dead_a, 2), prov_mod._VisionReplica(dead_b, 1))
    with pytest.raises(ProviderError, match="not responding") as caught:
        prov_mod._dispatch_vision(pool, lambda c: c.chat([], options={}, stream=False))
    assert caught.value.kind is ProviderErrorKind.CONNECTION
    assert caught.value.__cause__ is refused
    dead_a.mark_unhealthy.assert_called_once()
    dead_b.mark_unhealthy.assert_called_once()


def test_dispatch_vision_model_error_on_the_retry_replica_surfaces_unchanged() -> None:
    dead, other = _fake_client(), _fake_client()
    rejected = ProviderError("bad image", kind=ProviderErrorKind.BAD_REQUEST)
    dead.chat.side_effect = httpx.ConnectError("refused")
    other.chat.side_effect = rejected
    pool = _pool(prov_mod._VisionReplica(dead, 2), prov_mod._VisionReplica(other, 1))
    with pytest.raises(ProviderError) as caught:
        prov_mod._dispatch_vision(pool, lambda c: c.chat([], options={}, stream=False))
    assert caught.value is rejected
    other.mark_unhealthy.assert_not_called()


def test_chat_streams_from_server() -> None:
    client = _fake_client(0)
    client.chat_stream_items.return_value = _frames_of("a", "b")
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    assert list(p.chat([{"role": "user", "content": "hi"}], stream=True)) == ["a", "b"]
    client.chat_stream_items.assert_called_once()


def test_chat_stream_with_no_frames_yields_nothing() -> None:
    # Priming must pass an immediately-exhausted stream through, not error on it.
    client = _fake_client(0)
    client.chat_stream_items.return_value = _frames_of()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    assert list(p.chat([{"role": "user", "content": "hi"}], stream=True)) == []


def test_chat_stream_close_before_iteration_releases_the_request() -> None:
    closed: list[bool] = []

    def _frames():
        try:
            yield "a"
            yield "b"
        finally:
            closed.append(True)

    client = _fake_client(0)
    client.chat_stream_items.return_value = _frames()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    stream = p.chat([{"role": "user", "content": "hi"}], stream=True)
    stream.close()  # truncated before consuming anything
    assert closed == [True]  # the source stream (and its request slot) was released


def _frames_of(*frames: str) -> Generator[str]:
    """A closable frame stream, as the real client's chat_stream_items returns."""
    yield from frames


def _counting_client() -> MagicMock:
    """A fake client whose reserve and release move ``in_flight`` like the real one."""
    client = _fake_client(0)

    def _reserve() -> None:
        client.in_flight += 1

    def _release() -> None:
        client.in_flight -= 1

    client.reserve.side_effect = _reserve
    client.release.side_effect = _release
    return client


def _reload_twice_away_from(p: FleetProvider, old: MagicMock) -> None:
    """Two reloads in a row: the first retires *old*, the second closes idle retired clients."""
    p._clients = {WorkerRole.CHAT: [_counting_client()]}
    with p._lock:
        p._retire_clients([old])
        p._retire_clients([])


@pytest.mark.parametrize("streaming", [False, True])
def test_chat_client_is_not_closed_by_reloads_during_its_request(streaming: bool) -> None:
    from lilbee.providers.base import ChatResult, FinishReason

    client = _counting_client()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})

    def _request(*_args: object, **_kwargs: object) -> object:
        # The reloads land after the pick and before the call counts itself.
        _reload_twice_away_from(p, client)
        client.close.assert_not_called()
        if streaming:
            return _frames_of("a")
        return ChatResult(text="a", tool_calls=(), finish_reason=FinishReason.STOP)

    client.chat_stream_items.side_effect = _request
    client.chat_result.side_effect = _request
    if streaming:
        assert list(p.chat([{"role": "user", "content": "hi"}], stream=True)) == ["a"]
    else:
        result = p.chat([{"role": "user", "content": "hi"}])
        assert result.text == "a"
    assert client.in_flight == 0  # the reservation is given back


def test_chat_with_tools_client_is_not_closed_by_reloads_during_its_request() -> None:
    from lilbee.providers.base import ChatToolResult

    client = _counting_client()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})

    def _request(*_args: object, **_kwargs: object) -> object:
        _reload_twice_away_from(p, client)
        client.close.assert_not_called()
        return ChatToolResult(content="a", tool_calls=[])

    client.chat_tools.side_effect = _request
    p.chat_with_tools([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
    assert client.in_flight == 0


def test_chat_forwards_the_whole_request_to_the_reserved_client() -> None:
    from lilbee.providers.base import ChatResult, FinishReason

    client = _counting_client()
    client.chat_result.return_value = ChatResult(
        text="a", tool_calls=(), finish_reason=FinishReason.STOP
    )
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    messages = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function"}]
    p.chat(messages, tools=tools, tool_choice="auto", options={"temperature": 0.2})
    client.chat_result.assert_called_once_with(
        messages,
        tools=tools,
        tool_choice="auto",
        options={"temperature": 0.2},
        with_defaults=True,
        cancel=None,
    )


def test_chat_stream_forwards_the_whole_request_to_the_reserved_client() -> None:
    client = _counting_client()
    client.chat_stream_items.return_value = _frames_of("a")
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    messages = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function"}]
    stream = p.chat(
        messages, stream=True, tools=tools, tool_choice="auto", options={"temperature": 0.2}
    )
    assert list(stream) == ["a"]
    client.chat_stream_items.assert_called_once_with(
        messages,
        tools=tools,
        tool_choice="auto",
        options={"temperature": 0.2},
        with_defaults=True,
        cancel=None,
    )


def test_chat_with_tools_forwards_the_whole_request_to_the_reserved_client() -> None:
    from lilbee.providers.base import ChatToolResult

    client = _counting_client()
    client.chat_tools.return_value = ChatToolResult(content="a", tool_calls=[])
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    messages = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function"}]
    p.chat_with_tools(messages, tools=tools, tool_choice="auto", options={"temperature": 0.2})
    client.chat_tools.assert_called_once_with(
        messages,
        tools=tools,
        tool_choice="auto",
        options={"temperature": 0.2},
        with_defaults=True,
        cancel=None,
    )


_CHAT_MESSAGES = [{"role": "user", "content": "hi"}]
_CHAT_TOOLS = [{"type": "function"}]


@pytest.mark.parametrize(
    "invoke",
    [
        lambda p: p.chat(_CHAT_MESSAGES, tools=_CHAT_TOOLS, options={"temperature": 0.2}),
        lambda p: p.chat_with_tools(
            _CHAT_MESSAGES, tools=_CHAT_TOOLS, options={"temperature": 0.2}
        ),
    ],
    ids=["chat", "chat_with_tools"],
)
def test_chat_fits_the_context_to_the_configured_model(monkeypatch, invoke) -> None:
    monkeypatch.setattr(cfg, "chat_model", "org/repo/configured.gguf")
    p = _provider_with_clients({WorkerRole.CHAT: [_counting_client()]})
    seen: list[tuple[object, ...]] = []

    def _fit(*args: object) -> object:
        seen.append(args)
        return _CHAT_MESSAGES

    monkeypatch.setattr(p, "_fit_chat_context", _fit)
    invoke(p)
    assert seen == [
        (_CHAT_MESSAGES, _CHAT_TOOLS, {"temperature": 0.2}, "org/repo/configured.gguf", None, None)
    ]


@pytest.mark.parametrize(
    ("method", "invoke"),
    [
        ("chat_result", lambda p: p.chat(_CHAT_MESSAGES)),
        ("chat_stream_items", lambda p: p.chat(_CHAT_MESSAGES, stream=True)),
        ("chat_tools", lambda p: p.chat_with_tools(_CHAT_MESSAGES, tools=_CHAT_TOOLS)),
        ("count_chat_text_tokens", lambda p: p.count_chat_text_tokens("hi")),
        ("count_chat_prompt_tokens", lambda p: p.count_chat_prompt_tokens(_CHAT_MESSAGES)),
    ],
)
def test_chat_load_failure_rebuilds_the_chat_role(monkeypatch, method, invoke) -> None:
    client = _counting_client()
    getattr(client, method).side_effect = ProviderError("no room", kind=ProviderErrorKind.CAPACITY)
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    roles: list[WorkerRole] = []

    def _rebuilt(_call: object, role: WorkerRole, _err: BaseException) -> str:
        roles.append(role)
        return "rebuilt"

    monkeypatch.setattr(p, "_retry_rebuilt", _rebuilt)
    assert invoke(p) == "rebuilt"
    assert roles == [WorkerRole.CHAT]


_SERVED_CHAT_URL = "http://127.0.0.1:8080/v1/chat/completions"


def _timing_out_chat(monkeypatch, adapter: object, method: str, error: Exception):
    """A chat provider whose *method* fails with *error*, served by *adapter*."""
    client = _counting_client()
    client.profile = adapter.request_profile(WorkerRole.CHAT)
    client.sent.side_effect = lambda request: str(request.url) == _SERVED_CHAT_URL
    getattr(client, method).side_effect = error
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    monkeypatch.setattr(p, "_drop_swap_refs", lambda **_k: None)
    restarted: list[WorkerRole] = []
    monkeypatch.setattr(p, "_force_restart", lambda role, **_k: restarted.append(role))
    monkeypatch.setattr(p, "_rebuild_role", restarted.append)
    return p, client, restarted


_TIMED_CHATS = [
    ("chat_result", lambda p: p.chat(_CHAT_MESSAGES)),
    ("chat_tools", lambda p: p.chat_with_tools(_CHAT_MESSAGES, tools=_CHAT_TOOLS)),
]


@pytest.mark.parametrize(("method", "invoke"), _TIMED_CHATS)
def test_a_timeout_on_mlx_restarts_the_chat_server_and_sends_no_retry(
    monkeypatch, method, invoke
) -> None:
    from lilbee.providers.fleet.engines.mlx import MLX

    timeout = httpx.ReadTimeout("no answer", request=httpx.Request("POST", _SERVED_CHAT_URL))
    p, client, restarted = _timing_out_chat(monkeypatch, MLX, method, timeout)
    with pytest.raises(ProviderError, match="not responding") as caught:
        invoke(p)
    assert caught.value.__cause__ is timeout
    assert restarted == [WorkerRole.CHAT]
    assert getattr(client, method).call_count == 1


@pytest.mark.parametrize(("method", "invoke"), _TIMED_CHATS)
def test_a_timeout_on_llama_cpp_keeps_the_one_retry_and_no_restart(
    monkeypatch, method, invoke
) -> None:
    p, client, restarted = _timing_out_chat(monkeypatch, LLAMA, method, httpx.ReadTimeout("slow"))
    with pytest.raises(ProviderError, match="not responding"):
        invoke(p)
    assert restarted == []
    assert getattr(client, method).call_count == 2


# What the user reads after the retry: the model server and the wait.
_SILENT_MESSAGE = r"^The model server sent no answer for 120 s, so the request stopped\.$"


def _silent_stream() -> httpx.ReadTimeout:
    """The error of a chat stream that sent its headers and then no frame."""
    from lilbee.providers.fleet.client import StreamSilentError

    return StreamSilentError(120.0, request=httpx.Request("POST", _SERVED_CHAT_URL))


def test_a_silent_stream_on_llama_cpp_takes_the_one_retry_and_no_restart(monkeypatch) -> None:
    silent = _silent_stream()
    p, client, restarted = _timing_out_chat(monkeypatch, LLAMA, "chat_stream_items", silent)
    with pytest.raises(ProviderError, match=_SILENT_MESSAGE) as caught:
        p.chat(_CHAT_MESSAGES, stream=True)
    assert caught.value.__cause__ is silent
    assert restarted == []
    assert client.chat_stream_items.call_count == 2


def test_a_silent_stream_on_mlx_restarts_the_chat_server_and_sends_no_retry(monkeypatch) -> None:
    from lilbee.providers.fleet.engines.mlx import MLX

    silent = _silent_stream()
    p, client, restarted = _timing_out_chat(monkeypatch, MLX, "chat_stream_items", silent)
    with pytest.raises(ProviderError, match=_SILENT_MESSAGE) as caught:
        p.chat(_CHAT_MESSAGES, stream=True)
    assert caught.value.__cause__ is silent
    assert restarted == [WorkerRole.CHAT]
    assert client.chat_stream_items.call_count == 1


def test_a_timeout_on_llama_cpp_keeps_its_retry_when_the_engine_choice_is_gone(
    monkeypatch,
) -> None:
    p, client, restarted = _timing_out_chat(
        monkeypatch,
        LLAMA,
        "chat_result",
        httpx.ReadTimeout("slow", request=httpx.Request("POST", _SERVED_CHAT_URL)),
    )

    def gone(_role: WorkerRole) -> object:
        raise ProviderError("The engine is gone.")

    monkeypatch.setattr(p, "_adopt_engine", gone)
    with pytest.raises(ProviderError, match="not responding"):
        p.chat(_CHAT_MESSAGES)
    assert restarted == []
    assert client.chat_result.call_count == 2


def test_a_refused_connection_on_mlx_takes_the_retry_and_no_restart(monkeypatch) -> None:
    from lilbee.providers.fleet.engines.mlx import MLX

    refused = httpx.ConnectError("refused")
    p, client, restarted = _timing_out_chat(monkeypatch, MLX, "chat_result", refused)
    with pytest.raises(ProviderError, match="not responding"):
        p.chat(_CHAT_MESSAGES)
    assert restarted == []
    assert client.chat_result.call_count == 2


def test_vision_ocr_client_is_not_closed_by_reloads_during_its_request(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    client = _counting_client()
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    held: list[int] = []

    def _request(*_args: object, **_kwargs: object) -> ChatResult:
        _reload_twice_away_from(p, client)
        client.close.assert_not_called()
        held.append(client.in_flight)
        return _page_reply("ocr text")

    client.chat_abortable.side_effect = _request
    assert p.vision_ocr(b"png", "org/repo/v.gguf") == "ocr text"
    assert held == [1]  # reserved while the call ran
    assert client.in_flight == 0  # given back


def test_vision_ocr_gives_the_reservation_back_when_it_fails(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    client = _counting_client()
    client.chat_abortable.side_effect = ProviderError("boom")
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    with pytest.raises(ProviderError, match="boom"):
        p.vision_ocr(b"png", "org/repo/v.gguf")
    assert client.in_flight == 0


def test_vision_failover_reserves_each_replica_only_while_it_runs() -> None:
    failed, spare = _counting_client(), _counting_client()
    seen: list[tuple[int, int]] = []

    def _call(client: MagicMock) -> str:
        seen.append((failed.in_flight, spare.in_flight))
        if client is failed:
            raise httpx.ConnectError("refused")
        return "ok"

    pool = _pool(prov_mod._VisionReplica(failed, 1), prov_mod._VisionReplica(spare, 1))
    assert prov_mod._dispatch_vision(pool, _call) == "ok"
    assert seen == [(1, 0), (0, 1)]  # the failed replica is let go before the retry
    assert (failed.in_flight, spare.in_flight) == (0, 0)


def test_vision_ocr_cancelled_while_waiting_reserves_nothing(monkeypatch) -> None:
    from lilbee.runtime.cancellation import TaskCancelledError

    class _CancelAfterOneWait:
        """Not set on the first poll, so the request waits; set on the next."""

        def __init__(self) -> None:
            self.polls = 0

        def is_set(self) -> bool:
            self.polls += 1
            return self.polls > 1

    monkeypatch.setattr(prov_mod, "_DISPATCH_HEALTH_RECHECK_S", 0.01)
    busy, cancel = _counting_client(), _CancelAfterOneWait()
    pool = _pool(prov_mod._VisionReplica(busy, 1))
    with prov_mod._VISION_DISPATCHER.slot(pool):
        with pytest.raises(TaskCancelledError):
            prov_mod._dispatch_vision(pool, lambda c: "x", cancel)
        assert cancel.polls == 2  # it waited once, then saw the cancel
        assert busy.in_flight == 1  # only the slot holder's reservation
    assert busy.in_flight == 0


def _serving_client(served: list[bool]) -> MagicMock:
    """A counting client that records, at each call, whether a reload had closed it."""
    from lilbee.providers.base import ChatResult, FinishReason

    client = _counting_client()

    def _serve(result: object) -> Callable[..., object]:
        def _call(*_args: object, **_kwargs: object) -> object:
            served.append(client.close.called)
            return result

        return _call

    client.chat_result.side_effect = _serve(
        ChatResult(text="a", tool_calls=(), finish_reason=FinishReason.STOP)
    )
    client.chat_stream_items.side_effect = lambda *_a, **_k: _serve(_frames_of("a"))()
    client.embed.side_effect = _serve([[0.1]])
    return client


@pytest.mark.parametrize("route", ["chat", "stream", "embed"])
def test_a_pick_after_two_reloads_reserves_a_live_client(monkeypatch, route: str) -> None:
    # Each pool read is followed by two reloads: the first retires what the read
    # returned, the second closes it while idle. The pick must not land on it.
    role = WorkerRole.EMBED if route == "embed" else WorkerRole.CHAT
    served: list[bool] = []
    p = _provider_with_clients({role: [_serving_client(served)]})
    read = p._require_clients

    def _read_then_reload_twice(asked: WorkerRole) -> list[LlamaServerClient]:
        clients = read(asked)
        p._clients[role] = [_serving_client(served)]
        with p._lock:
            p._retire_clients(list(clients))
            p._retire_clients([])
        return clients

    monkeypatch.setattr(p, "_require_clients", _read_then_reload_twice)
    messages = [{"role": "user", "content": "hi"}]
    if route == "embed":
        assert p.embed(["x"]) == [[0.1]]
    elif route == "stream":
        assert list(p.chat(messages, stream=True)) == ["a"]
    else:
        assert p.chat(messages).text == "a"
    assert served == [False]  # one call, on a client no reload closed


def test_an_ocr_pick_after_two_reloads_in_its_slot_wait_reserves_a_live_client(
    monkeypatch,
) -> None:
    # Page one holds the only slot on the old client. Page two waits for a slot;
    # two reloads during that wait retire and close the old client. When the slot
    # frees, page two must run on the new client.
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    monkeypatch.setattr(cfg, "vision_ocr_concurrency", 1)
    old, new = _fake_client(), _fake_client()  # in_flight stays 0: the reload closes old
    entered, finish = threading.Event(), threading.Event()
    served: list[tuple[str, bool]] = []

    def _old_call(*_args: object, **_kwargs: object) -> ChatResult:
        served.append(("old", old.close.called))
        entered.set()
        finish.wait(10)
        return _page_reply("old text")

    old.chat_abortable.side_effect = _old_call
    new.chat_abortable.return_value = _page_reply("new text")
    p = _provider_with_clients({WorkerRole.VISION: [old]})

    class _SeesTheWait:
        """Never set; marks that page two found the pool full and waited at least once."""

        def __init__(self) -> None:
            self.polls = 0
            self.waiting = threading.Event()

        def is_set(self) -> bool:
            # Each pass polls twice, the dispatcher and then the pool's reload wait,
            # so a third poll comes after page two waited once on the full pool.
            self.polls += 1
            if self.polls >= 3:
                self.waiting.set()
            return False

    results: list[str] = []
    first = threading.Thread(target=lambda: results.append(p.vision_ocr(b"png", "")))
    first.start()
    assert entered.wait(10)
    probe = _SeesTheWait()
    second = threading.Thread(target=lambda: results.append(p.vision_ocr(b"png", "", cancel=probe)))
    second.start()
    assert probe.waiting.wait(10)
    p._clients[WorkerRole.VISION] = [new]
    with p._lock:
        p._retire_clients([old])
        p._retire_clients([])
    old.close.assert_called_once()  # the second reload closed the idle old client
    finish.set()
    first.join(10)
    second.join(10)
    assert sorted(results) == ["new text", "old text"]
    assert served == [("old", False)]  # only page one ran on old, before it closed


def test_vision_ocr_attempts_a_failing_fleet_check_once(monkeypatch) -> None:
    # A build that fails with a retryable kind surfaces at once, not after the
    # gateway retries: the fleet check runs once, outside the retry loop.
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    client = _fake_client()
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    checks: list[WorkerRole] = []

    def _engine_missing(role: WorkerRole) -> list[LlamaServerClient]:
        checks.append(role)
        raise ProviderError("the engine library is missing", kind=ProviderErrorKind.SERVER)

    monkeypatch.setattr(p, "_require_clients", _engine_missing)
    with pytest.raises(ProviderError, match="engine library is missing"):
        p.vision_ocr(b"png", "org/repo/v.gguf")
    assert checks == [WorkerRole.VISION]
    client.chat_abortable.assert_not_called()


def _start_vision_reload(p: FleetProvider, monkeypatch) -> None:
    """After the call's fleet check, a reload drops vision; *owed* says one brings it back."""
    check = p._require_clients

    def _check_then_drop(role: WorkerRole) -> list[LlamaServerClient]:
        clients = check(role)
        p._clients.pop(WorkerRole.VISION)
        p._reload_owed = frozenset({WorkerRole.VISION})
        return clients

    monkeypatch.setattr(p, "_require_clients", _check_then_drop)


def test_vision_ocr_sees_a_cancel_while_a_reload_owes_its_clients(monkeypatch) -> None:
    from lilbee.runtime.cancellation import TaskCancelledError

    class _CancelOnSecondPoll:
        """Not set on the dispatcher's first poll; set on the reload wait's poll."""

        def __init__(self) -> None:
            self.polls = 0

        def is_set(self) -> bool:
            self.polls += 1
            return self.polls > 1

    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    client = _fake_client()
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    _start_vision_reload(p, monkeypatch)
    cancel = _CancelOnSecondPoll()
    with pytest.raises(TaskCancelledError):
        p.vision_ocr(b"png", "org/repo/v.gguf", cancel=cancel)
    assert cancel.polls == 2  # the reload wait checked the cancel
    client.chat_abortable.assert_not_called()


def test_vision_ocr_waits_out_a_reload_and_runs_on_the_new_client(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    old, new = _fake_client(), _fake_client()
    new.chat_abortable.return_value = _page_reply("new text")
    p = _provider_with_clients({WorkerRole.VISION: [old]})
    _start_vision_reload(p, monkeypatch)

    class _CountedCondition(threading.Condition):
        """The reload condition; counts the wait slices that start on it."""

        waits = 0

        def wait(self, timeout: float | None = None) -> bool:
            self.waits += 1
            return super().wait(timeout)

    reload_done = _CountedCondition(p._lock)
    monkeypatch.setattr(p, "_reload_done", reload_done)
    results: list[str] = []
    page = threading.Thread(
        target=lambda: results.append(p.vision_ocr(b"png", "org/repo/v.gguf")), daemon=True
    )
    page.start()
    assert poll_until(lambda: reload_done.waits >= 2)  # one recheck passed, still owed
    with p._lock:
        p._clients[WorkerRole.VISION] = [new]
        p._reload_owed = frozenset()
        p._reload_done.notify_all()
    page.join(10)
    assert results == ["new text"]
    old.chat_abortable.assert_not_called()


def test_vision_ocr_raises_when_a_reload_left_no_vision_server(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    client = _fake_client()
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    _start_vision_reload(p, monkeypatch)
    check = p._require_clients

    def _check_then_drop_for_good(role: WorkerRole) -> list[LlamaServerClient]:
        clients = check(role)
        p._reload_owed = frozenset()  # the reload ended without vision
        return clients

    monkeypatch.setattr(p, "_require_clients", _check_then_drop_for_good)
    with pytest.raises(ProviderError) as expected:
        p._raise_no_clients(WorkerRole.VISION)
    with pytest.raises(ProviderError, match=re.escape(str(expected.value))):
        p.vision_ocr(b"png", "org/repo/v.gguf")
    client.chat_abortable.assert_not_called()


class _ReloadClock:
    """A fake clock and reload condition: each wait slice moves the clock by its timeout.

    The reload never brings vision back, so only a deadline ends the wait; a wait
    with no end fails after *max_waits* slices instead of hanging the test.
    """

    def __init__(self, max_waits: int = 50) -> None:
        self.now = 0.0
        self.waits: list[float] = []
        self._max_waits = max_waits

    def monotonic(self) -> float:
        return self.now

    def wait(self, timeout: float | None = None) -> bool:
        assert timeout is not None, "a reload wait slice has no timeout"
        self.waits.append(timeout)
        assert len(self.waits) <= self._max_waits, "the reload wait never ended"
        self.now += timeout
        return False

    def wait_for(self, predicate: Callable[[], bool], timeout: float | None = None) -> bool:
        if not predicate():
            self.wait(timeout)
        return predicate()

    def notify_all(self) -> None:
        return None


def _install_reload_clock(p: FleetProvider, monkeypatch) -> _ReloadClock:
    clock = _ReloadClock()
    monkeypatch.setattr("lilbee.providers.fleet.provider.time.monotonic", clock.monotonic)
    monkeypatch.setattr(p, "_reload_done", clock)
    return clock


def _owed_vision_page(
    monkeypatch, load_budget: float
) -> tuple[FleetProvider, MagicMock, _ReloadClock]:
    """A vision provider whose call meets a reload that owes vision and never ends."""
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    monkeypatch.setattr(cfg, "vision_load_budget_s", load_budget)
    client = _fake_client()
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    _start_vision_reload(p, monkeypatch)
    return p, client, _install_reload_clock(p, monkeypatch)


def _assert_reload_timeout(raised: pytest.ExceptionInfo[ProviderError]) -> None:
    assert raised.value.kind is ProviderErrorKind.STARTING
    assert "did not come back from its reload in time" in str(raised.value)


def test_vision_reload_wait_with_no_page_limit_ends_at_the_load_budget(monkeypatch) -> None:
    # Slices of the 0.5 s recheck, the last one cut to the time left.
    p, client, clock = _owed_vision_page(monkeypatch, load_budget=1.25)
    with pytest.raises(ProviderError) as raised:
        p.vision_ocr(b"png", "org/repo/v.gguf", timeout=0)
    _assert_reload_timeout(raised)
    assert clock.waits == [0.5, 0.5, 0.25]
    assert clock.now == 1.25
    client.chat_abortable.assert_not_called()


def test_vision_reload_wait_with_a_page_limit_ends_at_the_page_deadline(monkeypatch) -> None:
    # The page deadline is ocr_timeout plus the load budget: 1.0 + 0.25. The wait
    # runs to it, not to the load budget alone (0.25).
    p, client, clock = _owed_vision_page(monkeypatch, load_budget=0.25)
    with pytest.raises(ProviderError) as raised:
        p.vision_ocr(b"png", "org/repo/v.gguf", timeout=1.0)
    _assert_reload_timeout(raised)
    assert clock.waits == [0.5, 0.5, 0.25]
    assert clock.now == 1.25
    client.chat_abortable.assert_not_called()


def test_vision_reload_wait_with_a_zero_load_budget_does_not_wait(monkeypatch) -> None:
    # A load budget of 0 reserves no time for a load, as in the PDF budget.
    p, client, clock = _owed_vision_page(monkeypatch, load_budget=0.0)
    with pytest.raises(ProviderError) as raised:
        p.vision_ocr(b"png", "org/repo/v.gguf", timeout=0)
    _assert_reload_timeout(raised)
    assert clock.waits == []
    client.chat_abortable.assert_not_called()


def test_vision_reload_budget_counts_from_the_start_of_the_wait(monkeypatch) -> None:
    # A page with no limit generates for 1000 s, hits a gateway error and meets a
    # reload. Its reload wait still gets the whole load budget.
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    monkeypatch.setattr(cfg, "vision_load_budget_s", 0.5)
    client = _fake_client()
    p = _provider_with_clients({WorkerRole.VISION: [client]})
    clock = _install_reload_clock(p, monkeypatch)

    def _generate_then_meet_a_reload(*_args: object, **_kwargs: object) -> str:
        clock.now += 1000.0
        p._clients.pop(WorkerRole.VISION)
        p._reload_owed = frozenset({WorkerRole.VISION})
        raise ProviderError("bad gateway", kind=ProviderErrorKind.SERVER)

    client.chat_abortable.side_effect = _generate_then_meet_a_reload
    with pytest.raises(ProviderError) as raised:
        p.vision_ocr(b"png", "org/repo/v.gguf", timeout=0)
    _assert_reload_timeout(raised)
    assert clock.waits == [0.5]
    assert clock.now == 1000.5
    assert client.chat_abortable.call_count == 1


def test_embed_failover_after_two_reloads_retries_on_a_live_client() -> None:
    # The first replica refuses after two reloads retired the pool: the retry must
    # run on the new pool, not on the old spare that the second reload closed.
    served: list[bool] = []
    first, spare, fresh = _counting_client(), _serving_client(served), _serving_client(served)
    p = _provider_with_clients({WorkerRole.EMBED: [first, spare]})

    def _refuse_after_reloads(*_args: object, **_kwargs: object) -> object:
        p._clients[WorkerRole.EMBED] = [fresh]
        with p._lock:
            p._retire_clients([first, spare])
            p._retire_clients([])
        raise httpx.ConnectError("refused")

    first.embed.side_effect = _refuse_after_reloads
    assert p.embed(["x"]) == [[0.1]]
    assert served == [False]  # the retry ran once, on a client no reload closed
    spare.close.assert_called_once()


def test_embed_failover_with_two_reloads_during_its_wait_retries_on_a_live_client(
    monkeypatch,
) -> None:
    # The first replica refuses with the pool intact. Two reloads then land inside
    # the failover itself, after its wait: the retry must run on the new pool.
    served: list[bool] = []
    first, spare, fresh = _counting_client(), _serving_client(served), _serving_client(served)
    p = _provider_with_clients({WorkerRole.EMBED: [first, spare]})
    check = p._require_clients
    checks: list[WorkerRole] = []

    def _reload_twice_in_the_failover(role: WorkerRole) -> list[LlamaServerClient]:
        checks.append(role)
        clients = check(role)
        if len(checks) == 2:  # the failover's wait
            p._clients[WorkerRole.EMBED] = [fresh]
            with p._lock:
                p._retire_clients([first, spare])
                p._retire_clients([])
        return clients

    monkeypatch.setattr(p, "_require_clients", _reload_twice_in_the_failover)
    first.embed.side_effect = httpx.ConnectError("refused")
    assert p.embed(["x"]) == [[0.1]]
    assert served == [False]  # the retry ran once, on a client no reload closed
    spare.close.assert_called_once()
    assert len(checks) == 2


def test_embed_failover_with_no_server_left_surfaces_the_connection_error(monkeypatch) -> None:
    first = _counting_client()
    p = _provider_with_clients({WorkerRole.EMBED: [first, _counting_client()]})
    refused = httpx.ConnectError("refused")
    check = p._require_clients
    checks: list[WorkerRole] = []

    def _no_server_on_the_retry(role: WorkerRole) -> list[LlamaServerClient]:
        checks.append(role)
        if len(checks) > 1:
            raise ProviderError("the embed server is still restarting")
        return check(role)

    monkeypatch.setattr(p, "_require_clients", _no_server_on_the_retry)
    first.embed.side_effect = refused
    with pytest.raises(ProviderError, match="not responding") as caught:
        prov_mod._call_with_failover(p._live_pool(WorkerRole.EMBED), lambda c: c.embed(["x"]))
    assert caught.value.__cause__ is refused
    assert len(checks) == 2  # the retry's check ran and its error gave way


def _vision_pair(
    monkeypatch, first_fails: Exception
) -> tuple[FleetProvider, MagicMock, MagicMock, MagicMock]:
    """A vision pool of two; the first call reloads twice to a new client, then fails."""
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    monkeypatch.setattr(cfg, "vision_ocr_concurrency", 1)
    first, spare, fresh = _fake_client(), _fake_client(), _fake_client()
    spare.chat_abortable.return_value = _page_reply("spare text")
    fresh.chat_abortable.return_value = _page_reply("fresh text")
    p = _provider_with_clients({WorkerRole.VISION: [first, spare]})

    def _fail_after_reloads(*_args: object, **_kwargs: object) -> str:
        p._clients[WorkerRole.VISION] = [fresh]
        with p._lock:
            p._retire_clients([first, spare])
            p._retire_clients([])
        raise first_fails

    first.chat_abortable.side_effect = _fail_after_reloads
    return p, first, spare, fresh


def test_vision_failover_after_two_reloads_retries_on_a_live_client(monkeypatch) -> None:
    p, first, spare, _fresh = _vision_pair(monkeypatch, httpx.ConnectError("refused"))
    assert p.vision_ocr(b"png", "org/repo/v.gguf") == "fresh text"
    first.mark_unhealthy.assert_called_once()
    spare.chat_abortable.assert_not_called()  # closed by the second reload


def test_vision_gateway_retry_after_two_reloads_runs_on_a_live_client(monkeypatch) -> None:
    gateway = ProviderError("bad gateway", kind=ProviderErrorKind.SERVER)
    p, first, spare, _fresh = _vision_pair(monkeypatch, gateway)
    assert p.vision_ocr(b"png", "org/repo/v.gguf") == "fresh text"
    assert first.chat_abortable.call_count == 1
    spare.chat_abortable.assert_not_called()


def test_vision_failover_with_no_server_left_surfaces_the_connection_error(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "vision_model", "org/repo/v.gguf")
    first, spare = _fake_client(), _fake_client()
    refused = httpx.ConnectError("refused")
    p = _provider_with_clients({WorkerRole.VISION: [first, spare]})

    def _refuse_after_vision_left(*_args: object, **_kwargs: object) -> str:
        p._clients.pop(WorkerRole.VISION)  # a reload ended without vision
        raise refused

    first.chat_abortable.side_effect = _refuse_after_vision_left
    with pytest.raises(ProviderError, match="not responding") as caught:
        p.vision_ocr(b"png", "org/repo/v.gguf")
    assert caught.value.__cause__ is refused
    spare.chat_abortable.assert_not_called()


def test_live_pool_waits_again_when_a_reload_empties_it_before_the_pick() -> None:
    reads: list[list[str]] = [[], ["live"]]
    waits: list[int] = []
    pool = prov_mod._LivePool(threading.RLock(), lambda: reads.pop(0), lambda: waits.append(1))
    assert pool.pick(list) == ["live"]
    assert waits == [1, 1]  # the empty read sent the pick back to wait


def test_vision_dispatcher_does_not_wait_for_a_slot_freed_after_its_pick(monkeypatch) -> None:
    # A slot freed between a full pick and the wait must not be slept through.
    monkeypatch.setattr(prov_mod, "_DISPATCH_HEALTH_RECHECK_S", 60.0)
    dispatcher = prov_mod._VisionDispatcher()
    only = _fake_client()
    replicas = [prov_mod._VisionReplica(only, 1)]
    held = dispatcher.slot(_pool(*replicas))
    assert held.__enter__() is only

    class _FreeTheSlotAfterThePick:
        """The pool lock; leaving it the first time frees the held slot."""

        def __init__(self) -> None:
            self.left = 0

        def __enter__(self) -> None:
            return None

        def __exit__(self, *_exc: object) -> None:
            self.left += 1
            if self.left == 1:
                held.__exit__(None, None, None)

    lock = _FreeTheSlotAfterThePick()
    pool = prov_mod._LivePool(lock, lambda: replicas, lambda: None)
    started = time.monotonic()
    with dispatcher.slot(pool) as client:
        assert client is only
    assert lock.left == 2  # one full pick, then the pick that took the freed slot
    assert time.monotonic() - started < 5.0


def test_chat_token_counts_hold_the_reservation_for_the_call() -> None:
    client = _counting_client()
    seen: list[int] = []

    def _text_tokens(_text: str, _cancel: object) -> int:
        seen.append(client.in_flight)
        return 3

    def _prompt_tokens(*_args: object, **_kwargs: object) -> int:
        seen.append(client.in_flight)
        return 7

    client.count_chat_text_tokens.side_effect = _text_tokens
    client.count_chat_prompt_tokens.side_effect = _prompt_tokens
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    assert p.count_chat_text_tokens("hi") == 3
    assert p.count_chat_prompt_tokens([{"role": "user", "content": "hi"}]) == 7
    assert seen == [1, 1]  # reserved during each call
    assert client.in_flight == 0


def test_chat_call_gives_the_reservation_back_when_it_fails() -> None:
    client = _counting_client()
    client.chat_result.side_effect = ProviderError("bad", kind=ProviderErrorKind.BAD_REQUEST)
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    with pytest.raises(ProviderError, match="bad"):
        p.chat([{"role": "user", "content": "hi"}])
    assert client.in_flight == 0


def test_chat_stream_holds_the_reservation_until_it_is_exhausted() -> None:
    client = _counting_client()
    client.chat_stream_items.return_value = _frames_of("a", "b")
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    stream = p.chat([{"role": "user", "content": "hi"}], stream=True)
    assert client.in_flight == 1  # held while the caller reads
    assert next(stream) == "a"
    assert client.in_flight == 1
    assert list(stream) == ["b"]
    assert client.in_flight == 0
    stream.close()  # a second close gives nothing back twice
    assert client.in_flight == 0


def test_chat_stream_closed_early_gives_the_reservation_back() -> None:
    client = _counting_client()
    client.chat_stream_items.return_value = _frames_of("a", "b")
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    stream = p.chat([{"role": "user", "content": "hi"}], stream=True)
    assert client.in_flight == 1
    stream.close()
    assert client.in_flight == 0


def test_chat_stream_gives_the_reservation_back_when_closing_the_source_fails() -> None:
    class _SourceThatFailsToClose:
        def __iter__(self) -> _SourceThatFailsToClose:
            return self

        def __next__(self) -> str:
            return "a"

        def close(self) -> None:
            raise OSError("socket already gone")

    client = _counting_client()
    client.chat_stream_items.return_value = _SourceThatFailsToClose()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    stream = p.chat([{"role": "user", "content": "hi"}], stream=True)
    assert client.in_flight == 1
    with pytest.raises(OSError, match="socket already gone"):
        stream.close()
    assert client.in_flight == 0


def test_chat_stream_that_fails_midway_gives_the_reservation_back() -> None:
    def _frames():
        yield "a"
        raise ProviderError("died", kind=ProviderErrorKind.BAD_REQUEST)

    client = _counting_client()
    client.chat_stream_items.return_value = _frames()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    stream = p.chat([{"role": "user", "content": "hi"}], stream=True)
    assert next(stream) == "a"
    assert client.in_flight == 1
    with pytest.raises(ProviderError, match="died"):
        next(stream)
    assert client.in_flight == 0


def test_chat_stream_that_fails_to_open_gives_the_reservation_back() -> None:
    client = _counting_client()
    client.chat_stream_items.side_effect = ProviderError("no", kind=ProviderErrorKind.BAD_REQUEST)
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    with pytest.raises(ProviderError, match="no"):
        p.chat([{"role": "user", "content": "hi"}], stream=True)
    assert client.in_flight == 0


def test_chat_stream_dropped_unread_gives_the_reservation_back() -> None:
    client = _counting_client()
    client.chat_stream_items.return_value = _frames_of("a")
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    stream = p.chat([{"role": "user", "content": "hi"}], stream=True)
    assert client.in_flight == 1
    del stream
    gc.collect()
    run_queued_steps()
    assert client.in_flight == 0


def _book_of(monkeypatch: pytest.MonkeyPatch, engine: object) -> None:
    stub_engine_book(monkeypatch, engines_for_all_roles(engine))


def test_supports_rerank_when_the_engine_serves_the_rerank_role(monkeypatch) -> None:
    _book_of(monkeypatch, LLAMA)
    assert FleetProvider().supports_rerank() is True


def test_supports_rerank_is_false_when_the_engine_serves_no_rerank_role(monkeypatch) -> None:
    assert WorkerRole.RERANK not in FAKE.served_roles
    _book_of(monkeypatch, FAKE)
    assert FleetProvider().supports_rerank() is False


def test_supports_rerank_is_false_when_no_role_has_an_engine(monkeypatch) -> None:
    from lilbee.app.engine_choice import BookReading, EngineBook

    monkeypatch.setattr(EngineBook, "read", lambda self: BookReading({}, {}))
    assert FleetProvider().supports_rerank() is False


def test_embed_token_cap_is_none_when_no_role_has_an_engine(monkeypatch) -> None:
    stub_engine_book(monkeypatch, {})
    monkeypatch.setattr(planning_mod, "planned_embed_token_cap", lambda _r, *, engine: 504)
    assert FleetProvider().embed_token_cap() is None


def test_list_chat_models_empty() -> None:
    # The local engine has no frontier-provider catalog.
    assert FleetProvider().list_chat_models("openai") == []


def test_pull_model_not_supported() -> None:
    with pytest.raises(NotImplementedError, match="cannot pull"):
        FleetProvider().pull_model("org/repo/m.gguf")


def test_list_models_reads_registry() -> None:
    from lilbee.app.services import set_services
    from lilbee.providers.local_servers import OLLAMA

    services = MagicMock()
    manifest_a, manifest_b = MagicMock(), MagicMock()
    manifest_a.ref, manifest_b.ref = "z/repo/b.gguf", "a/repo/a.gguf"
    services.registry.list_installed.return_value = [manifest_a, manifest_b]
    set_services(services)
    assert FleetProvider().list_models() == ["a/repo/a.gguf", "z/repo/b.gguf"]
    assert FleetProvider().list_models(server=OLLAMA) == []


def test_show_model_reads_gguf_headers(monkeypatch) -> None:
    monkeypatch.setattr(
        "lilbee.providers.engine_params.resolve_model_path", lambda _m: Path("/m/x.gguf")
    )
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_gguf_metadata", lambda _p: {"architecture": "llama"}
    )
    assert FleetProvider().show_model("org/repo/x.gguf") == {"architecture": "llama"}


def test_show_model_returns_none_when_unresolved(monkeypatch) -> None:
    from lilbee.providers.base import ProviderError

    def _raise(_m: str) -> Path:
        raise ProviderError("not installed")

    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", _raise)
    assert FleetProvider().show_model("org/repo/x.gguf") is None


def test_get_capabilities_rerank_ref(monkeypatch) -> None:
    monkeypatch.setattr("lilbee.catalog.is_rerank_ref", lambda _m: True)
    assert FleetProvider().get_capabilities("org/repo/rerank.gguf") == ["rerank"]


@pytest.mark.parametrize("ref", ["org/repo/v.gguf", "org/repo/folder", "missing/model.gguf"])
def test_get_capabilities_of_a_chat_model_is_completion_only(monkeypatch, ref) -> None:
    monkeypatch.setattr("lilbee.catalog.is_rerank_ref", lambda _m: False)
    assert FleetProvider().get_capabilities(ref) == ["completion"]


class TestChatVisionCapability:
    """The ``vision`` tag comes from the chat server's launch, not the model file."""

    _REF = "org/repo/v.gguf"

    @staticmethod
    def _provider(monkeypatch, argv: list[str] | None, ensured: list[tuple[WorkerRole, ...]]):
        monkeypatch.setattr("lilbee.catalog.is_rerank_ref", lambda _m: False)
        monkeypatch.setattr(cfg, "chat_model", TestChatVisionCapability._REF)
        provider = FleetProvider()
        monkeypatch.setattr(
            provider, "_ensure_fleet", lambda roles, **_k: ensured.append(tuple(roles)) or True
        )
        launches = () if argv is None else (SimpleNamespace(argv=argv),)
        monkeypatch.setattr(provider, "_role_launches", lambda _role: launches)
        return provider

    def test_a_projector_in_the_launch_reports_vision(self, monkeypatch) -> None:
        ensured: list[tuple[WorkerRole, ...]] = []
        provider = self._provider(monkeypatch, ["llama-server", "--mmproj", "/m/p.gguf"], ensured)
        assert provider.get_capabilities(self._REF) == ["completion", "vision"]
        assert ensured == [(WorkerRole.CHAT,)]

    def test_a_launch_without_the_flag_reports_completion_only(self, monkeypatch) -> None:
        provider = self._provider(monkeypatch, ["llama-server", "--ctx-size", "4096"], [])
        assert provider.get_capabilities(self._REF) == ["completion"]

    def test_a_fleet_with_no_chat_launch_reports_completion_only(self, monkeypatch) -> None:
        provider = self._provider(monkeypatch, None, [])
        assert provider.get_capabilities(self._REF) == ["completion"]

    def test_a_model_other_than_the_configured_chat_model_starts_nothing(self, monkeypatch) -> None:
        ensured: list[bool] = []
        provider = self._provider(monkeypatch, ["--mmproj", "p"], ensured)
        assert provider.get_capabilities("org/repo/other.gguf") == ["completion"]
        assert ensured == []

    def test_an_empty_model_name_starts_nothing(self, monkeypatch) -> None:
        ensured: list[bool] = []
        provider = self._provider(monkeypatch, ["--mmproj", "p"], ensured)
        assert provider.get_capabilities("") == ["completion"]
        assert ensured == []

    def test_vision_is_read_from_the_chat_launch_alone(self, monkeypatch) -> None:
        provider = self._provider(monkeypatch, None, [])
        by_role = {
            WorkerRole.CHAT: (SimpleNamespace(argv=["llama-server", "--mmproj", "p"]),),
            WorkerRole.VISION: (SimpleNamespace(argv=["llama-server"]),),
        }
        monkeypatch.setattr(provider, "_role_launches", lambda role: by_role.get(role, ()))
        assert provider.get_capabilities(self._REF) == ["completion", "vision"]

    def test_a_projector_on_another_role_does_not_make_chat_vision(self, monkeypatch) -> None:
        provider = self._provider(monkeypatch, None, [])
        by_role = {
            WorkerRole.CHAT: (SimpleNamespace(argv=["llama-server"]),),
            WorkerRole.VISION: (SimpleNamespace(argv=["llama-server", "--mmproj", "p"]),),
        }
        monkeypatch.setattr(provider, "_role_launches", lambda role: by_role.get(role, ()))
        assert provider.get_capabilities(self._REF) == ["completion"]

    def test_a_rerank_model_reports_rerank_and_no_vision(self, monkeypatch) -> None:
        ensured: list[bool] = []
        provider = self._provider(monkeypatch, ["--mmproj", "p"], ensured)
        asked: list[str] = []
        monkeypatch.setattr("lilbee.catalog.is_rerank_ref", lambda m: asked.append(m) or True)
        assert provider.get_capabilities(self._REF) == ["rerank"]
        assert asked == [self._REF]
        assert ensured == []


_TOOL_AWARE_TEMPLATE = "{% if tools %}{{ tool_calls }}{% endif %}"
_PLAIN_TEMPLATE = "{% for m in messages %}{{ m.content }}{% endfor %}"


def test_supports_tools_true_for_tool_aware_template(monkeypatch, tmp_path):
    gguf = tmp_path / "chat.gguf"
    gguf.write_bytes(b"gguf")
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _m: gguf)
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_gguf_metadata",
        lambda _p: {"chat_template": _TOOL_AWARE_TEMPLATE},
    )
    assert FleetProvider().supports_tools("org/repo/chat.gguf") is True


def test_supports_tools_reads_a_rewrite_inside_one_modification_tick(monkeypatch, tmp_path):
    gguf = tmp_path / "chat.gguf"
    gguf.write_bytes(b"gguf")
    stamp = gguf.stat().st_mtime_ns
    templates = {"chat_template": _PLAIN_TEMPLATE}
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _m: gguf)
    monkeypatch.setattr("lilbee.providers.gguf_meta.read_gguf_metadata", lambda _p: templates)
    provider = FleetProvider()
    assert provider.supports_tools("org/repo/chat.gguf") is False
    templates["chat_template"] = _TOOL_AWARE_TEMPLATE
    gguf.write_bytes(b"gguf-longer")
    os.utime(gguf, ns=(stamp, stamp))
    assert gguf.stat().st_mtime_ns == stamp
    assert provider.supports_tools("org/repo/chat.gguf") is True


def test_supports_tools_reads_a_same_length_rewrite_with_a_new_modification_time(
    monkeypatch, tmp_path
):
    gguf = tmp_path / "chat.gguf"
    gguf.write_bytes(b"gguf")
    stamp = gguf.stat().st_mtime_ns
    templates = {"chat_template": _PLAIN_TEMPLATE}
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _m: gguf)
    monkeypatch.setattr("lilbee.providers.gguf_meta.read_gguf_metadata", lambda _p: templates)
    provider = FleetProvider()
    assert provider.supports_tools("org/repo/chat.gguf") is False
    templates["chat_template"] = _TOOL_AWARE_TEMPLATE
    gguf.write_bytes(b"GGUF")
    os.utime(gguf, ns=(stamp + 1_000_000_000, stamp + 1_000_000_000))
    assert provider.supports_tools("org/repo/chat.gguf") is True


def test_supports_tools_reads_the_template_once_the_parser_is_there(monkeypatch, tmp_path):
    gguf = tmp_path / "chat.gguf"
    gguf.write_bytes(b"gguf")
    answers: list[dict[str, str] | None] = [None, {"chat_template": _TOOL_AWARE_TEMPLATE}]
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _m: gguf)
    monkeypatch.setattr("lilbee.providers.gguf_meta.read_gguf_metadata", lambda _p: answers.pop(0))
    provider = FleetProvider()
    assert provider.supports_tools("org/repo/chat.gguf") is False
    assert provider.supports_tools("org/repo/chat.gguf") is True


def test_supports_tools_false_for_plain_template(monkeypatch, tmp_path):
    gguf = tmp_path / "chat.gguf"
    gguf.write_bytes(b"gguf")
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _m: gguf)
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_gguf_metadata",
        lambda _p: {"chat_template": _PLAIN_TEMPLATE},
    )
    assert FleetProvider().supports_tools("org/repo/chat.gguf") is False


def test_supports_tools_false_when_metadata_unreadable(monkeypatch, tmp_path):
    gguf = tmp_path / "chat.gguf"
    gguf.write_bytes(b"gguf")
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _m: gguf)
    monkeypatch.setattr("lilbee.providers.gguf_meta.read_gguf_metadata", lambda _p: None)
    assert FleetProvider().supports_tools("org/repo/chat.gguf") is False


def test_supports_tools_false_when_template_missing(monkeypatch, tmp_path):
    gguf = tmp_path / "chat.gguf"
    gguf.write_bytes(b"gguf")
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _m: gguf)
    # Metadata present but no chat_template key -> template is not a str.
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_gguf_metadata", lambda _p: {"architecture": "llama"}
    )
    assert FleetProvider().supports_tools("org/repo/chat.gguf") is False


def test_supports_tools_false_when_model_unresolved(monkeypatch):
    from lilbee.providers.base import ProviderError

    def _raise(_m: str) -> Path:
        raise ProviderError("not installed")

    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", _raise)
    assert FleetProvider().supports_tools("org/repo/missing.gguf") is False


def test_supports_tools_tolerates_unstattable_path(monkeypatch):
    """A resolved path whose ``stat()`` fails still probes (mtime falls back to 0)."""
    bogus = Path("/does/not/exist/chat.gguf")
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _m: bogus)
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_gguf_metadata",
        lambda _p: {"chat_template": _TOOL_AWARE_TEMPLATE},
    )
    assert FleetProvider().supports_tools("org/repo/chat.gguf") is True


def test_supports_tools_passes_a_model_folder_to_the_chat_engine(monkeypatch, tmp_path):
    """A folder has no GGUF header to judge, so it passes after the chat engine resolves."""
    asked: list[WorkerRole] = []
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _m: tmp_path)
    monkeypatch.setattr(FleetProvider, "_adopt_engine", lambda _s, role: asked.append(role))
    assert FleetProvider().supports_tools("org/repo#safetensors") is True
    assert asked == [WorkerRole.CHAT]


def test_supports_tools_raises_for_a_model_folder_no_engine_loads(monkeypatch, tmp_path):
    from lilbee.providers.fleet.engines.choice import NoEngineError

    def _none(_self, _role):
        raise NoEngineError("No installed engine loads the safetensors format.")

    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _m: tmp_path)
    monkeypatch.setattr(FleetProvider, "_adopt_engine", _none)
    with pytest.raises(NoEngineError, match="No installed engine loads the safetensors format"):
        FleetProvider().supports_tools("org/repo#safetensors")


def test_supports_tools_never_asks_the_engine_for_a_file(monkeypatch, tmp_path):
    """A file is judged by its own header on every engine, as before."""
    gguf = tmp_path / "chat.gguf"
    gguf.write_bytes(b"gguf")
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _m: gguf)
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_gguf_metadata",
        lambda _p: {"chat_template": _PLAIN_TEMPLATE},
    )

    def _fail(_self, _role):
        raise AssertionError("a file must not reach the engine")

    monkeypatch.setattr(FleetProvider, "_adopt_engine", _fail)
    assert FleetProvider().supports_tools("org/repo/chat.gguf") is False


# --- llama-swap lifecycle ----------------------------------------------------


def test_ensure_fleet_starts_once_and_builds_clients(monkeypatch, tmp_path: Path) -> None:
    launches = [_fake_launch(WorkerRole.CHAT, slots=4, ctx=32768), _fake_launch(WorkerRole.EMBED)]
    swap = _install_engine(monkeypatch, tmp_path, launches=launches)
    gates: list[ChatCountGate] = []

    def _client(_endpoint, _model, **kwargs):
        gates.append(kwargs["count_gate"])
        return _fake_client()

    monkeypatch.setattr(prov_mod, "LlamaServerClient", _client)
    p = FleetProvider()
    asked: list[WorkerRole] = []
    monkeypatch.setattr(p, "role_ready", lambda role: asked.append(role) or True)
    assert p._ensure_fleet(list(WorkerRole)) is True
    assert len({id(gate) for gate in gates}) == 2  # a gate for each client
    assert [gate.run(lambda limit: limit) for gate in gates] == [4.0, 4.0]
    assert asked == [WorkerRole.CHAT, WorkerRole.EMBED]  # its own role's readiness
    assert len(swap.started) == 2  # one start per placed role group
    assert set(p._clients) == {WorkerRole.CHAT, WorkerRole.EMBED}  # one client per placed role
    assert p._chat_slots == 4  # chat capacity / ctx taken from the chat launch
    assert p._chat_ctx == 32768
    p._ensure_fleet(list(WorkerRole))  # second call reuses the running groups
    assert len(swap.started) == 2


def test_every_group_starts_with_the_launches_of_the_other_groups_as_peers(
    monkeypatch, tmp_path: Path
) -> None:
    chat, embed = _fake_launch(WorkerRole.CHAT), _fake_launch(WorkerRole.EMBED)
    swap = _install_engine(monkeypatch, tmp_path, launches=[chat, embed])
    assert FleetProvider()._ensure_fleet(list(WorkerRole)) is True
    peers_of = {
        launches[0].role: peers
        for launches, peers in zip(swap.started, swap.peers_given, strict=True)
    }
    assert peers_of == {WorkerRole.CHAT: [embed], WorkerRole.EMBED: [chat]}


def test_a_reload_start_gives_each_restarted_group_the_other_groups_as_peers(
    monkeypatch, tmp_path: Path
) -> None:
    chat, embed = _fake_launch(WorkerRole.CHAT), _fake_launch(WorkerRole.EMBED)
    monkeypatch.setattr(prov_mod, "machine_engine_dir", lambda: tmp_path)
    fresh = _FakeSwap()
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: fresh)
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
    monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan((chat, embed)),
    )
    p = FleetProvider()
    p._swaps = {SwapGroup.CHAT: _FakeSwap()}
    p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}

    p._reload_pass()

    peers_of = {
        launches[0].role: peers
        for launches, peers in zip(fresh.started, fresh.peers_given, strict=True)
    }
    assert peers_of == {WorkerRole.CHAT: [embed], WorkerRole.EMBED: [chat]}


def test_a_group_has_no_peer_when_it_is_the_only_one() -> None:
    chat = _fake_launch(WorkerRole.CHAT)
    assert prov_mod._peer_launches({SwapGroup.CHAT: (chat,)}, SwapGroup.CHAT) == []


def test_ensure_fleet_defaults_chat_slots_without_chat_launch(monkeypatch, tmp_path: Path) -> None:
    _install_engine(monkeypatch, tmp_path, launches=[_fake_launch(WorkerRole.EMBED)])
    p = FleetProvider()
    p._ensure_fleet(list(WorkerRole))
    assert p._chat_slots == 1  # no chat launch -> default capacity
    assert p._chat_ctx is None


class _OrderedReapSwap(_FakeSwap):
    """A fake swap appending reap events to a shared order log."""

    def __init__(self, order: list[str]) -> None:
        super().__init__()
        self._order = order

    def reap_stale(self) -> None:
        super().reap_stale()
        self._order.append("reap")


def _ordered_planner(order: list[str], launches: list) -> object:
    """A plan_all_launches stand-in appending to the shared order log."""

    def _plan(*, engines, roles=None, reading=None) -> planning_mod.FleetPlan:
        order.append("plan")
        return planning_mod.FleetPlan(tuple(launches))

    return _plan


def test_ensure_fleet_reaps_stale_swaps_before_planning(monkeypatch) -> None:
    # An OOM-survivor llama-swap holds VRAM; reaping after planning would let
    # the device probe see artificially reduced free memory and misplace.
    order: list[str] = []
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: _FakeSwap())
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: order.append("reap"))
    monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
    monkeypatch.setattr(
        planning_mod, "plan_all_launches", _ordered_planner(order, [_fake_launch(WorkerRole.CHAT)])
    )
    FleetProvider()._ensure_fleet(list(WorkerRole))
    # A placeable-set plan precedes the reap (it reads total VRAM, reap-independent);
    # the sizing plan that sees free VRAM still runs after the reap.
    assert order[-2:] == ["reap", "plan"]


def test_reload_pass_reaps_stale_swaps_before_planning(monkeypatch) -> None:
    order: list[str] = []
    swap = _FakeSwap()
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: swap)
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: order.append("reap"))
    monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
    monkeypatch.setattr(
        planning_mod, "plan_all_launches", _ordered_planner(order, [_fake_launch(WorkerRole.CHAT)])
    )
    p = FleetProvider()
    p._swaps = {SwapGroup.CHAT: swap}
    p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
    p._reload_pass()
    assert order == ["reap", "plan"]


def test_reload_pass_refreshes_the_skip_reasons_from_the_new_plan(monkeypatch) -> None:
    # A model swap onto a window the fit refuses must surface on the very next
    # request, so the reload keeps the named skip reasons in step with its plan.
    swap = _FakeSwap()
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: swap)
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
    monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (_fake_launch(WorkerRole.EMBED),),
            refused_roles={WorkerRole.CHAT: "chat model serves only 512 tokens"},
        ),
    )
    p = FleetProvider()
    p._swaps = {SwapGroup.CHAT: swap}
    p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
    p._reload_pass()
    assert p._refused_roles == {WorkerRole.CHAT: "chat model serves only 512 tokens"}


def test_reload_pass_names_the_roles_it_restarts_and_logs_replica_counts(
    monkeypatch, caplog
) -> None:
    swap = _FakeSwap()
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: swap)
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
    monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (_fake_launch(WorkerRole.EMBED), _fake_launch(WorkerRole.EMBED))
        ),
    )
    p = FleetProvider()
    p._swaps = {SwapGroup.EMBED: _FakeSwap()}
    p._launches = {SwapGroup.EMBED: (_fake_launch(WorkerRole.EMBED),)}
    p._role_group = {WorkerRole.EMBED: SwapGroup.EMBED}
    with caplog.at_level("DEBUG", logger=prov_mod.log.name):
        p._reload_pass()
    assert p._reload_owed == frozenset({WorkerRole.EMBED})
    assert any(
        "Reload restarts group" in r.getMessage()
        and r.args == (SwapGroup.EMBED.value, "replicas 1 -> 2")
        for r in caplog.records
    )


def test_ensure_fleet_spawns_nothing_when_no_models(monkeypatch, tmp_path: Path) -> None:
    # No configured/installed model -> no launches -> no swap process at all
    # (matches the old supervisor, which spawned nothing for an empty launch set).
    started = {"swaps": 0}

    class _CountingSwap(_FakeSwap):
        def start(self, launches: list, **_kw: object) -> None:
            started["swaps"] += 1
            super().start(launches)

    _install_engine(monkeypatch, tmp_path, launches=[], swap=_CountingSwap())
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is False
    assert started["swaps"] == 0  # never started
    assert p._swaps == {}
    assert p._clients == {}


def test_ensure_fleet_returns_none_when_engine_binary_unavailable(monkeypatch) -> None:
    """plan_all_launches raising NOT_FOUND (no engine binary) yields no swap."""
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    monkeypatch.setattr(prov_mod, "SwapManager", lambda _data_dir, _group: _FakeSwap())

    def _no_binary(*, engines, roles=None, reading=None) -> list:
        raise ProviderError("llama-server binary not found.", kind=ProviderErrorKind.NOT_FOUND)

    monkeypatch.setattr(planning_mod, "plan_all_launches", _no_binary)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is False
    assert p._swaps == {}


def _captured_client_kwargs(monkeypatch, launch) -> dict:
    """Build the engine around *launch* and return the client constructor kwargs."""
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: _FakeSwap())
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan((launch,)),
    )
    captured: list[dict] = []

    def _capture(_endpoint, _model, **kwargs):
        captured.append(kwargs)
        return _fake_client()

    monkeypatch.setattr(prov_mod, "LlamaServerClient", _capture)
    FleetProvider()._ensure_fleet(list(WorkerRole))
    return captured[0]


def test_clients_get_token_cap_and_cold_load_timeout(monkeypatch) -> None:
    # Each role's client carries the launch token_cap (embed/rerank input truncation,
    # the in-process backstop) and a timeout long enough for a cold upstream load:
    # the embedder's two-minute cold-load floor plus the two-minute margin.
    launch = _fake_launch(WorkerRole.EMBED, weights_bytes=_GB)
    launch.token_cap = 2048
    kwargs = _captured_client_kwargs(monkeypatch, launch)
    assert kwargs["token_cap"] == 2048
    assert kwargs["timeout"] == 240.0


def test_small_model_client_keeps_the_floor_timeout(monkeypatch) -> None:
    launch = _fake_launch(WorkerRole.CHAT, weights_bytes=4 * _GB)
    kwargs = _captured_client_kwargs(monkeypatch, launch)
    assert kwargs["timeout"] == 900.0


@pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.VISION, WorkerRole.RERANK])
def test_generating_roles_keep_the_request_floor(role: WorkerRole) -> None:
    assert prov_mod._request_timeout_s(_fake_launch(role, weights_bytes=4 * _GB)) == 900.0


def test_giant_embedder_client_timeout_covers_its_cold_load(monkeypatch) -> None:
    # 30 GB streams in ~204s at the conservative rate, past the embed floor; the
    # client waits out that load plus the margin, never less than llama-swap does.
    launch = _fake_launch(WorkerRole.EMBED, weights_bytes=30 * _GB)
    kwargs = _captured_client_kwargs(monkeypatch, launch)
    assert kwargs["timeout"] == 324.0


def test_giant_model_client_timeout_covers_its_cold_load(monkeypatch) -> None:
    # A split-GGUF giant loads longer than the fixed floor; the client request
    # timeout must ride out the cold-load window, or the first chat marks the
    # replica unhealthy mid-load.
    from lilbee.providers.fleet import swap_config as swap_config_mod

    launch = _fake_launch(WorkerRole.CHAT, weights_bytes=300 * _GB)
    kwargs = _captured_client_kwargs(monkeypatch, launch)
    window = swap_config_mod.cold_load_timeout_s(launch.weights_bytes, launch.role, 0)
    assert window > prov_mod._REQUEST_TIMEOUT_FLOOR_S
    assert kwargs["timeout"] == window + prov_mod._REQUEST_TIMEOUT_GENERATION_MARGIN_S


def test_a_slow_volume_client_timeout_covers_the_stretched_cold_load(monkeypatch) -> None:
    # 20 GB on a 25 MiB/s volume: the cold-load window passes its 600 s floor, so
    # the client must wait as long, or it gives up on a load that is still allowed.
    from lilbee.providers.fleet import swap_config as swap_config_mod

    launch = _fake_launch(WorkerRole.CHAT, weights_bytes=20 * _GB, read_bytes_per_s=25 * 1024**2)
    kwargs = _captured_client_kwargs(monkeypatch, launch)
    window = swap_config_mod.cold_load_timeout_s(
        launch.weights_bytes, launch.role, launch.read_bytes_per_s
    )
    assert window > 600
    assert kwargs["timeout"] == window + prov_mod._REQUEST_TIMEOUT_GENERATION_MARGIN_S


def test_a_stalled_reading_caps_the_client_timeout(monkeypatch) -> None:
    # A rate of 1 B/s would set a wait of centuries; the client waits the cap plus margin.
    launch = _fake_launch(WorkerRole.CHAT, weights_bytes=60 * _GB, read_bytes_per_s=1)
    kwargs = _captured_client_kwargs(monkeypatch, launch)
    assert kwargs["timeout"] == 3600 + prov_mod._REQUEST_TIMEOUT_GENERATION_MARGIN_S


def test_chat_starts_swap_on_first_use(monkeypatch) -> None:
    from lilbee.providers.base import ChatResult, FinishReason

    captured: dict[str, MagicMock] = {}

    def _make_client(_endpoint, model, **_kw):
        client = _fake_client()
        client.chat_result.return_value = ChatResult(
            text="ok", tool_calls=(), finish_reason=FinishReason.STOP
        )
        captured[model] = client
        return client

    swap = _FakeSwap()
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: swap)
    monkeypatch.setattr(prov_mod, "LlamaServerClient", _make_client)
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (_fake_launch(WorkerRole.CHAT),)
        ),
    )
    p = FleetProvider()
    assert p.chat([{"role": "user", "content": "hi"}]).text == "ok"
    assert len(swap.started) == 1  # routing the first chat started the swap
    # The machine slot has kernel locks, so the engine belongs to all its users.
    assert swap.lifetime is EngineLifetime.USERS


@pytest.mark.parametrize(
    ("keep_warm", "expected"),
    [(False, EngineLifetime.USERS), (True, EngineLifetime.DETACHED)],
)
def test_a_build_on_kernel_locks_hands_the_engine_to_its_users_unless_kept_warm(
    monkeypatch,
    tmp_path: Path,
    reaper_ensures: list[Path],
    keep_warm: bool,
    expected: EngineLifetime,
) -> None:
    """The reaper ends a shared engine; a keep-warm engine is detached and the reaper unloads it."""
    monkeypatch.setattr(cfg, "keep_engine_warm", keep_warm)
    monkeypatch.setattr(cfg, "engine_idle_ttl_minutes", 15)
    swap = _install_engine(monkeypatch, tmp_path, launches=[_fake_launch(WorkerRole.CHAT)])

    FleetProvider()._ensure_fleet(list(WorkerRole))

    assert swap.started
    assert swap.lifetime is expected
    assert swap.ttl_seconds == (0 if keep_warm else 900)
    # A kept-warm build confirms the reaper before it picks ttl 0, and again at the bind.
    machine = prov_mod.machine_engine_dir()
    assert reaper_ensures == ([machine, machine] if keep_warm else [machine])


def test_a_kept_warm_build_without_a_reaper_keeps_the_idle_ttl(monkeypatch, tmp_path: Path) -> None:
    """With no reaper to unload the weights, ttl 0 would leave them loaded after lilbee exits."""
    monkeypatch.setattr(cfg, "keep_engine_warm", True)
    monkeypatch.setattr(cfg, "engine_idle_ttl_minutes", 15)
    monkeypatch.setattr(prov_mod, "ensure_engine_reaper", lambda _d: False)
    swap = _install_engine(monkeypatch, tmp_path, launches=[_fake_launch(WorkerRole.CHAT)])

    FleetProvider()._ensure_fleet(list(WorkerRole))

    assert swap.lifetime is EngineLifetime.DETACHED
    assert swap.ttl_seconds == 900


def test_a_default_build_beside_a_peers_keep_warm_marker_gets_ttl_zero(
    monkeypatch, tmp_path: Path, reaper_ensures: list[Path]
) -> None:
    """The peer's reaper unloads the weights, so llama-swap's own idle timer must not."""
    from lilbee.runtime.engine_lock import request_keep_warm

    monkeypatch.setattr(cfg, "keep_engine_warm", False)
    monkeypatch.setattr(cfg, "engine_idle_ttl_minutes", 15)
    swap = _install_engine(monkeypatch, tmp_path, launches=[_fake_launch(WorkerRole.CHAT)])
    machine = prov_mod.machine_engine_dir()
    request_keep_warm(machine, tmp_path / "peer-install", 5)

    FleetProvider()._ensure_fleet(list(WorkerRole))

    assert swap.started
    assert swap.ttl_seconds == 0
    assert reaper_ensures == [machine, machine]


def test_a_keep_warm_build_records_the_users_idle_minutes(
    monkeypatch, tmp_path: Path, reaper_ensures: list[Path]
) -> None:
    """A user who crashes leaves a marker; the reaper waits the minutes that user chose."""
    from lilbee.runtime.engine_lock import keep_warm_idle_s

    monkeypatch.setattr(cfg, "keep_engine_warm", True)
    monkeypatch.setattr(cfg, "engine_idle_ttl_minutes", 30)
    _install_engine(monkeypatch, tmp_path, launches=[_fake_launch(WorkerRole.CHAT)])

    FleetProvider()._ensure_fleet(list(WorkerRole))

    # An unset marker would read as 12 minutes, so only a stored 30 gives 1800.
    assert keep_warm_idle_s(prov_mod.machine_engine_dir(), unset_minutes=12) == 30 * 60


@pytest.mark.parametrize(("peer_minutes", "expected_s"), [(5, 30 * 60), (45, 45 * 60)])
def test_a_keep_warm_bind_beside_a_peer_marker_waits_the_longer_idle_time(
    monkeypatch,
    tmp_path: Path,
    reaper_ensures: list[Path],
    peer_minutes: int,
    expected_s: int,
) -> None:
    """Binding a shared engine records this user's minutes; the longest opt-in decides."""
    from lilbee.runtime.engine_lock import keep_warm_idle_s, request_keep_warm

    _swap, machine = _bindable_machine(monkeypatch, tmp_path)
    request_keep_warm(machine, tmp_path / "peer-install", peer_minutes)
    monkeypatch.setattr(cfg, "keep_engine_warm", True)
    monkeypatch.setattr(cfg, "engine_idle_ttl_minutes", 30)

    provider = FleetProvider()
    assert provider._ensure_fleet(list(WorkerRole)) is True

    assert keep_warm_idle_s(machine, unset_minutes=12) == expected_s


@pytest.mark.parametrize(
    ("kernel_locks", "expected_ttl"),
    [(True, 900), (False, 0)],
)
def test_a_session_hold_pins_weights_only_in_an_engine_bound_to_the_session(
    monkeypatch, tmp_path: Path, kernel_locks: bool, expected_ttl: int
) -> None:
    """A shared engine outlives the TUI, so its ttl is the idle window, not the TUI's 0."""
    monkeypatch.setattr(cfg, "keep_engine_warm", False)
    monkeypatch.setattr(cfg, "engine_idle_ttl_minutes", 15)
    monkeypatch.setattr(prov_mod, "kernel_arbitrates_locks", lambda _d: kernel_locks)
    swap = _install_engine(monkeypatch, tmp_path, launches=[_fake_launch(WorkerRole.CHAT)])
    monkeypatch.setattr(prov_mod, "private_engine_dir", lambda _root: tmp_path / "private")

    FleetProvider(hold_warm=True)._ensure_fleet(list(WorkerRole))

    assert swap.started
    assert swap.ttl_seconds == expected_ttl


@pytest.mark.parametrize(
    ("keep_warm", "expected"),
    [(False, EngineLifetime.BUILDER), (True, EngineLifetime.DETACHED)],
)
def test_a_build_without_kernel_locks_keeps_the_engine_with_its_builder(
    monkeypatch, tmp_path: Path, keep_warm: bool, expected: EngineLifetime
) -> None:
    """Without trustworthy user locks nothing can count users, so the builder owns the engine."""
    monkeypatch.setattr(cfg, "keep_engine_warm", keep_warm)
    monkeypatch.setattr(prov_mod, "kernel_arbitrates_locks", lambda _d: False)
    swap = _install_engine(monkeypatch, tmp_path, launches=[_fake_launch(WorkerRole.CHAT)])
    monkeypatch.setattr(prov_mod, "private_engine_dir", lambda _root: tmp_path / "private")

    FleetProvider()._ensure_fleet(list(WorkerRole))

    assert swap.started
    assert swap.lifetime is expected


def test_a_reload_restart_hands_the_engine_to_its_users(monkeypatch, tmp_path: Path) -> None:
    """A group restarted by a reload is owned the same way a fresh build is."""
    monkeypatch.setattr(prov_mod, "machine_engine_dir", lambda: tmp_path)
    fresh = _FakeSwap()
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: fresh)
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
    monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (_fake_launch(WorkerRole.CHAT),)
        ),
    )
    p = FleetProvider()
    p._swaps = {SwapGroup.CHAT: _FakeSwap()}
    p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}

    p._reload_pass()

    assert len(fresh.started) == 1
    assert fresh.lifetime is EngineLifetime.USERS


def test_a_reload_restart_of_a_session_engine_takes_no_hold_when_shared(
    monkeypatch, tmp_path: Path
) -> None:
    """A reload restarts the group with the same ttl rule as a fresh build."""
    monkeypatch.setattr(cfg, "keep_engine_warm", False)
    monkeypatch.setattr(cfg, "engine_idle_ttl_minutes", 15)
    monkeypatch.setattr(prov_mod, "machine_engine_dir", lambda: tmp_path)
    fresh = _FakeSwap()
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: fresh)
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
    monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (_fake_launch(WorkerRole.CHAT),)
        ),
    )
    p = FleetProvider(hold_warm=True)
    p._swaps = {SwapGroup.CHAT: _FakeSwap()}
    p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}

    p._reload_pass()

    assert fresh.ttl_seconds == 900


def test_concurrent_first_requests_start_swap_once(monkeypatch) -> None:
    starts = {"n": 0}

    class _SlowSwap(_FakeSwap):
        def start(self, launches: list, **_kw: object) -> None:
            starts["n"] += 1
            time.sleep(0.05)  # widen the race window
            super().start(launches)

    swap = _SlowSwap()
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: swap)

    def _make_client(_endpoint, _model, **_kw):
        client = _fake_client()
        client.chat_result.return_value = "ok"
        return client

    monkeypatch.setattr(prov_mod, "LlamaServerClient", _make_client)
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (_fake_launch(WorkerRole.CHAT),)
        ),
    )
    p = FleetProvider()
    barrier = threading.Barrier(8)

    def _hit() -> None:
        # Bounded wait so a thread that dies under heavy CI load can't deadlock the
        # barrier and hang the test; the single-flight assertion holds regardless.
        with contextlib.suppress(threading.BrokenBarrierError):
            barrier.wait(timeout=10.0)
        p.chat([{"role": "user", "content": "hi"}])

    threads = [threading.Thread(target=_hit) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    assert starts["n"] == 1  # single-flight: 8 concurrent first-requests start one swap


def test_shutdown_drops_refs_and_closes_clients() -> None:
    # Engine processes are stopped through stop_engine (last-out), never by
    # signalling tracked swaps: shutdown's provider-side job is refs and clients.
    client = _fake_client()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p.shutdown()
    client.close.assert_called_once()
    assert p._swaps == {}
    assert p._shut_down is True


def test_a_request_rebuilds_when_a_teardown_lands_after_its_fleet_check(
    monkeypatch, tmp_path: Path
) -> None:
    join_s = 10.0
    _install_engine(monkeypatch, tmp_path, launches=[_fake_launch(WorkerRole.CHAT)])
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    real_ensure = p._ensure_fleet
    checked = threading.Event()
    torn_down = threading.Event()
    pause_once = [True]

    def ensure_then_pause(roles: object) -> bool:
        built = real_ensure(roles)
        if pause_once.pop() if pause_once else False:
            checked.set()
            assert torn_down.wait(join_s)
        return built

    monkeypatch.setattr(p, "_ensure_fleet", ensure_then_pause)
    results: list[object] = []
    errors: list[BaseException] = []

    def request() -> None:
        try:
            results.append(p._require_clients(WorkerRole.CHAT))
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=request, daemon=True)
    worker.start()
    assert checked.wait(join_s)
    p._drop_swap_refs()
    torn_down.set()
    worker.join(join_s)
    assert errors == []
    assert len(results) == 1


def _wait_until(predicate, timeout: float = 5.0) -> bool:
    """Poll *predicate* until true or *timeout*; generous so xdist load can't flake it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


@pytest.mark.fleet_warm_up
def test_warm_up_pool_starts_swap_off_thread(monkeypatch, tmp_path: Path) -> None:
    # The eager warm-up at TUI mount must not block the caller; it dispatches a
    # background start thread and returns immediately.
    started = threading.Event()
    release = threading.Event()

    class _SlowSwap(_FakeSwap):
        def start(self, launches: list, **_kw: object) -> None:
            started.set()
            release.wait(timeout=5.0)
            super().start(launches)

    swap = _install_engine(
        monkeypatch, tmp_path, launches=[_fake_launch(WorkerRole.CHAT)], swap=_SlowSwap()
    )
    p = FleetProvider()
    p.warm_up_pool()
    assert started.wait(timeout=5.0)  # start runs on a background thread
    assert p._swaps == {}  # warm_up_pool returned before start completed
    release.set()
    assert _wait_until(lambda: p._swaps.get(WorkerRole.CHAT) is swap)


@pytest.mark.fleet_warm_up
def test_warm_up_pool_single_flight_does_not_double_start(monkeypatch, tmp_path: Path) -> None:
    starts = {"n": 0}
    in_start = threading.Event()
    release = threading.Event()

    class _GatedSwap(_FakeSwap):
        def start(self, launches: list, **_kw: object) -> None:
            starts["n"] += 1
            in_start.set()
            release.wait(timeout=5.0)
            super().start(launches)

    swap = _install_engine(
        monkeypatch, tmp_path, launches=[_fake_launch(WorkerRole.CHAT)], swap=_GatedSwap()
    )
    p = FleetProvider()
    p.warm_up_pool()
    assert in_start.wait(timeout=5.0)  # first start genuinely in flight
    p.warm_up_pool()  # second call while warming: must not start a second swap
    release.set()
    assert _wait_until(lambda: p._swaps.get(WorkerRole.CHAT) is swap)
    assert starts["n"] == 1


def test_warm_up_pool_noop_when_swap_already_up_and_ready(monkeypatch, tmp_path: Path) -> None:
    # A fully-loaded fleet (swap up AND its role ready) short-circuits: no swap
    # restart and no re-warm thread. The cold-role counterpart, where the swap is
    # up but the model idle-unloaded, is covered by the rewarm test above.
    starts = {"n": 0}
    swap = _install_engine(monkeypatch, tmp_path, launches=[])
    monkeypatch.setattr(swap, "start", lambda launches: starts.__setitem__("n", starts["n"] + 1))
    ready_swap = _FakeSwap()
    ready_swap.ready = {WorkerRole.CHAT}
    p = FleetProvider()
    p._swaps = {SwapGroup.CHAT: ready_swap}  # up and loaded
    p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
    p._asked_roles = set(WorkerRole)
    kicked = _stub_warm_thread(monkeypatch)
    p.warm_up_pool()
    assert starts["n"] == 0  # no start dispatched
    assert not kicked  # no re-warm thread dispatched
    assert not p.warm_pending()


def test_warm_up_blocking_logs_a_failure_without_a_traceback(monkeypatch, caplog) -> None:
    def _boom(*, engines, roles=None, reading=None) -> list:
        raise RuntimeError("plan failed")

    monkeypatch.setattr(planning_mod, "plan_all_launches", _boom)
    p = FleetProvider()
    with caplog.at_level("WARNING", logger="lilbee.providers.fleet.provider"):
        p._warm_up_blocking()  # runs the body synchronously for the assertion
    assert p._swaps == {}
    assert "warm-up failed" in caplog.text.lower()
    # The handled failure must not carry a traceback: a WARNING with exc_info
    # reads like a crash for a condition the next real call recovers from.
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert warnings and all(r.exc_info is None for r in warnings)


def test_warm_up_blocking_stamps_error_with_the_real_reason(monkeypatch) -> None:
    """A warm that dies before the chat warm begins still surfaces its reason.

    The prompt path reads this via chat_warm_error(); without the stamp the
    user got a generic "not ready" bounce with no explanation.
    """
    from lilbee.providers.warm_progress import WarmPhase

    def _boom(*, engines, roles=None, reading=None) -> list:
        raise RuntimeError("engine exited before it was ready")

    monkeypatch.setattr(planning_mod, "plan_all_launches", _boom)
    p = FleetProvider()
    p._warm_up_blocking()
    snap = p.warm_progress()
    assert snap is not None
    assert snap.phase is WarmPhase.ERROR
    assert "engine exited before it was ready" in full_text(snap.error or "")


def test_warm_up_blocking_surfaces_a_probe_failure(monkeypatch) -> None:
    """A planning ProviderError (e.g. a wedged GPU probe) must not be swallowed.

    The bb-0yf0 silent hang: the old catch logged every planning ProviderError at
    DEBUG as "binary unavailable" and cleared the warm tracker, so the fleet sat
    never-ready with no error anywhere. The failure now reaches the tracker (and
    with it health's chat_status/chat_error and the TUI's warm line).
    """
    from lilbee.providers.base import ProviderError, ProviderErrorKind
    from lilbee.providers.warm_progress import WarmPhase

    def _wedged(*, engines, roles=None, reading=None) -> list:
        raise ProviderError(
            "The GPU device probe (llama-server --list-devices) did not respond within 60s",
            kind=ProviderErrorKind.SERVER,
        )

    monkeypatch.setattr(planning_mod, "plan_all_launches", _wedged)
    p = FleetProvider()
    p._warm_up_blocking()
    snap = p.warm_progress()
    assert snap is not None
    assert snap.phase is WarmPhase.ERROR
    assert "GPU device probe" in full_text(snap.error or "")


def test_ensure_fleet_propagates_a_probe_failure_to_on_demand_callers(monkeypatch) -> None:
    # A chat/embed call that triggers the build must see the real reason (the
    # route layer maps it to a 503), not a generic "no server running".
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    monkeypatch.setattr(prov_mod, "reap_stale", lambda _data_dir, **_kw: None)
    # The placeable-set query plans too; give it a fleet so the build proceeds to
    # the wedged clean-box snapshot, which is what must surface.
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (_fake_launch(WorkerRole.CHAT),)
        ),
    )

    def _wedged(engine) -> None:
        raise ProviderError("The GPU device probe did not respond", kind=ProviderErrorKind.SERVER)

    monkeypatch.setattr(planning_mod, "capture_plan_probe", _wedged)
    p = FleetProvider()
    with pytest.raises(ProviderError, match="GPU device probe"):
        p._ensure_fleet(list(WorkerRole))


def test_ensure_fleet_stays_quiet_when_the_binary_is_missing(monkeypatch) -> None:
    # A host without the engine binary legitimately serves nothing; only the
    # NOT_FOUND binary resolution keeps the quiet no-fleet path.
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    monkeypatch.setattr(prov_mod, "reap_stale", lambda _data_dir, **_kw: None)

    def _no_binary(*, engines, roles=None, reading=None) -> None:
        raise ProviderError("llama-server binary not found.", kind=ProviderErrorKind.NOT_FOUND)

    # A missing binary surfaces first when the placeable set is planned; nothing
    # is placeable, so the ladder serves nothing without ever reaching a build.
    monkeypatch.setattr(planning_mod, "plan_all_launches", _no_binary)
    monkeypatch.setattr(planning_mod, "capture_plan_probe", _no_binary)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is False
    assert p._swaps == {}


def test_plan_and_spawn_serves_nothing_if_the_binary_vanishes_before_the_snapshot(
    monkeypatch, tmp_path: Path
) -> None:
    # The placeable-set plan and _can_build_engine both confirmed the binary, so
    # this NOT_FOUND guard fires only if it is removed before the clean-box
    # snapshot; it must serve nothing, not raise.
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    def _no_binary(engine) -> None:
        raise ProviderError("binary vanished", kind=ProviderErrorKind.NOT_FOUND)

    monkeypatch.setattr(planning_mod, "capture_plan_probe", _no_binary)

    assert FleetProvider()._plan_and_spawn(tmp_path) is False


def test_warm_up_blocking_reports_starting_before_fleet_spawn(monkeypatch) -> None:
    """The tracker stamps STARTING before the spawn so the task bar shows life
    during the whole spawn/health window instead of a dead gap."""
    from lilbee.providers.warm_progress import WarmPhase

    p = FleetProvider()
    seen: list[WarmPhase] = []

    def _observe_fleet(*_a: object, **_: object) -> None:
        snap = p.warm_progress()
        assert snap is not None
        seen.append(snap.phase)

    monkeypatch.setattr(p, "_ensure_fleet", _observe_fleet)
    monkeypatch.setattr(p, "_preload_roles", lambda roles=None: None)
    p._warm_up_blocking()
    assert seen == [WarmPhase.STARTING]


def test_warm_up_blocking_clears_stamp_when_chat_routes_remote(monkeypatch) -> None:
    """A remote-routed chat has no local server to warm: the early STARTING stamp is
    dropped so the warm line cannot spin forever, and no spurious failure is stamped.
    An engine is missing here too (the conftest seal), which is not this chat's
    problem and must not be stamped on its warm."""
    monkeypatch.setattr(cfg, "chat_model", "ollama/llama3.2:1b")
    p = FleetProvider()
    monkeypatch.setattr(p, "_ensure_fleet", lambda *_a, **_: None)
    monkeypatch.setattr(p, "_preload_roles", lambda roles=None: None)
    p._warm_up_blocking()
    assert p.warm_progress() is None


def test_warm_up_blocking_fails_with_the_engine_when_no_engine_resolves(monkeypatch) -> None:
    """A local chat model with no engine to run it: the warm ends in a terminal ERROR
    naming the engine and the install command. Waiting cannot fix a missing engine, so
    a 'not ready, send again' bounce would loop for the rest of the session."""
    from lilbee.providers.warm_progress import WarmPhase

    p = FleetProvider()
    monkeypatch.setattr(p, "_ensure_fleet", lambda *_a, **_: None)
    monkeypatch.setattr(p, "_preload_roles", lambda roles=None: None)
    p._warm_up_blocking()
    snap = p.warm_progress()
    assert snap is not None
    assert snap.phase is WarmPhase.ERROR
    assert "llama-server binary not found" in (snap.error or "")
    assert "lilbee engine install" in (snap.error or "")


def test_a_chat_load_failure_warm_text_carries_the_clients_plain_line(monkeypatch) -> None:
    """The warm failure shows the client's own line unchanged after the plain prefix."""
    from lilbee.providers.base import ProviderError

    client = LlamaServerClient(
        "http://127.0.0.1:1", "chat-0", profile=LLAMA.request_profile(WorkerRole.CHAT)
    )
    line = "The engine for acme/x stopped before it could answer (HTTP 500). Log: /l."

    def _dies(*_args, **_kwargs):
        raise ProviderError(line, kind=ProviderErrorKind.CONNECTION)

    monkeypatch.setattr(client, "chat_abortable", _dies)
    p = FleetProvider()
    monkeypatch.setattr(p, "_prewarm_chat_weights", lambda: None)
    p._warm_chat_role([client])
    snap = p.warm_progress()
    assert snap is not None
    assert full_text(snap.error) == f"The chat model did not load: {line}"


def _chat_that_cannot_load(monkeypatch, tmp_path: Path, argv: list[str]) -> FleetProvider:
    """A provider whose chat engine dies on load, built through the fleet's own adopt path."""
    from lilbee.providers.fleet import client as client_mod

    monkeypatch.setattr(
        client_mod, "_fetch_log_tail", lambda _url, _headers: "unknown model architecture"
    )
    monkeypatch.setattr(cfg, "chat_model", "acme/bort-GGUF/unk-arch.gguf")
    launch = _fake_launch(WorkerRole.CHAT, model="acme/bort-GGUF/unk-arch.gguf")
    launch.model_id = "chat-0"
    launch.argv = argv
    swap = _FakeSwap()
    swap.log_path = tmp_path / "logs" / "llama-swap-chat.log"
    swap.log_path.parent.mkdir(parents=True, exist_ok=True)
    for written in (swap.log_path, swap.log_path.parent / "engine-chat-0.log"):
        written.write_text("engine output\n", encoding="utf-8")
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: swap)
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan((launch,)),
    )

    def _build(_endpoint, model, **kwargs):
        def _handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                500, text="llama-swap-error: [chat-0] upstream command exited prematurely"
            )

        http = httpx.Client(transport=httpx.MockTransport(_handler), base_url="http://swap")
        return LlamaServerClient("http://swap", model, http=http, **kwargs)

    monkeypatch.setattr(prov_mod, "LlamaServerClient", _build)
    return FleetProvider()


def test_a_chat_request_into_a_model_that_cannot_load_names_the_model_and_its_engine_log(
    monkeypatch, tmp_path
) -> None:
    """A request error and the warm text after it share one line with the model and its log."""
    from lilbee.providers.base import ProviderError
    from lilbee.providers.warm_progress import WarmPhase

    p = _chat_that_cannot_load(monkeypatch, tmp_path, ["llama-server"])
    with pytest.raises(ProviderError) as info:
        p.chat([{"role": "user", "content": "hi"}])
    line = (
        "The engine for acme/bort-GGUF/unk-arch.gguf stopped before it could answer (HTTP 500). "
        f"The full engine output is in {tmp_path / 'logs' / 'engine-chat-0.log'}."
    )
    assert str(info.value) == line
    snap = p.warm_progress()
    assert snap is not None
    assert snap.phase is WarmPhase.ERROR
    assert full_text(snap.error) == line


def test_a_chat_request_names_the_engine_log_for_a_launch_that_serves_its_memory(
    monkeypatch, tmp_path
) -> None:
    """A launch that serves its numbers over HTTP still writes its own log, and it is named."""
    from lilbee.providers.base import ProviderError

    p = _chat_that_cannot_load(monkeypatch, tmp_path, ["llama-server", "--memory"])
    with pytest.raises(ProviderError) as info:
        p.chat([{"role": "user", "content": "hi"}])
    assert str(info.value) == (
        "The engine for acme/bort-GGUF/unk-arch.gguf stopped before it could answer (HTTP 500). "
        f"The full engine output is in {tmp_path / 'logs' / 'engine-chat-0.log'}."
    )


class _NoOwnLogEngine(LlamaCppAdapter):
    """An engine like TEI: it reads no log variables, so llama-swap keeps its output."""

    writes_own_log = False


def test_a_request_into_an_engine_that_writes_no_log_names_the_group_log(
    monkeypatch, tmp_path
) -> None:
    """A worker without a log of its own is named by the llama-swap log that holds its output."""
    from lilbee.providers.base import ProviderError

    p = _chat_that_cannot_load(monkeypatch, tmp_path, ["text-embeddings-router"])
    monkeypatch.setattr(p, "_engine_of", lambda _launch: _NoOwnLogEngine())
    with pytest.raises(ProviderError) as info:
        p.chat([{"role": "user", "content": "hi"}])
    assert str(info.value) == (
        "The engine for acme/bort-GGUF/unk-arch.gguf stopped before it could answer (HTTP 500). "
        f"The full engine output is in {tmp_path / 'logs' / 'llama-swap-chat.log'}."
    )


def test_warm_up_blocking_fails_when_chat_model_not_installed(monkeypatch) -> None:
    """Chat model configured but not installed: the warm ends in a terminal ERROR
    naming the cause, so the prompt path renders 'failed to load' instead of an
    endless 'not ready, send again' bounce that retrying can never resolve."""
    from lilbee.providers.warm_progress import WarmPhase

    p = FleetProvider()

    def _plan_skips_chat(*_a: object, **_: object) -> None:
        # _ensure_fleet records what the plan left unplaced; a not-installed chat
        # model is skipped here, as _plan_and_spawn would record it.
        p._skipped_not_installed = {WorkerRole.CHAT: "Qwen/Qwen3-8B-GGUF"}

    monkeypatch.setattr(p, "_ensure_fleet", _plan_skips_chat)
    monkeypatch.setattr(p, "_preload_roles", lambda roles=None: None)
    p._warm_up_blocking()
    snap = p.warm_progress()
    assert snap is not None
    assert snap.phase is WarmPhase.ERROR
    assert (snap.error or "") == "chat model Qwen3 8B is not installed"


def test_warm_up_blocking_fails_when_chat_window_is_unusable(monkeypatch) -> None:
    """Chat launch refused for an unusable window: the warm ends in a terminal
    ERROR carrying the plan's reason, so the prompt path renders the real cause
    instead of an endless 'not ready' bounce."""
    from lilbee.providers.warm_progress import WarmPhase

    p = FleetProvider()
    reason = "The chat model org/m.gguf leaves room for only a 512-token context"

    def _plan_refuses_chat(*_a: object, **_: object) -> None:
        p._refused_roles = {WorkerRole.CHAT: reason}

    monkeypatch.setattr(p, "_ensure_fleet", _plan_refuses_chat)
    monkeypatch.setattr(p, "_preload_roles", lambda roles=None: None)
    p._warm_up_blocking()
    snap = p.warm_progress()
    assert snap is not None
    assert snap.phase is WarmPhase.ERROR
    assert (snap.error or "") == reason


def test_warm_up_blocking_swallows_interpreter_shutdown_race(monkeypatch, caplog) -> None:
    # A fast CLI exit tears down the interpreter mid-warm; starting a thread then
    # raises RuntimeError. During finalization this must be dropped quietly, not
    # logged as a scary WARNING traceback.
    def _shutdown_race(*, engines, roles=None, reading=None) -> list:
        raise RuntimeError("can't create new thread at interpreter shutdown")

    monkeypatch.setattr(planning_mod, "plan_all_launches", _shutdown_race)
    monkeypatch.setattr("lilbee.providers.fleet.provider.sys.is_finalizing", lambda: True)
    p = FleetProvider()
    with caplog.at_level("WARNING", logger="lilbee.providers.fleet.provider"):
        p._warm_up_blocking()
    assert "warm-up failed" not in caplog.text.lower()  # no WARNING on shutdown


def test_preload_roles_warms_each_role_and_fires_listeners(monkeypatch) -> None:
    chat, embed = _fake_client(), _fake_client()
    p = _provider_with_clients({WorkerRole.CHAT: [chat], WorkerRole.EMBED: [embed]})
    # Keep the unit hermetic: the chat warm path's shard prewarm reads cfg.chat_model
    # off disk, which this test isn't exercising.
    monkeypatch.setattr(p, "_prewarm_chat_weights", lambda: None)
    spawning: list[WorkerRole] = []
    spawned: list[WorkerRole] = []
    p.add_spawn_listener(on_spawning=spawning.append, on_spawned=spawned.append)
    p._preload_roles()
    chat.chat_abortable.assert_called_once()  # chat warmed with a minimal completion
    embed.warm_embed.assert_called_once()  # embed warmed
    assert set(spawning) == {WorkerRole.CHAT, WorkerRole.EMBED}
    assert set(spawned) == {WorkerRole.CHAT, WorkerRole.EMBED}


def test_preload_roles_without_clients_for_requested_roles_starts_nothing(monkeypatch) -> None:
    embed = _fake_client()
    p = _provider_with_clients({WorkerRole.EMBED: [embed]})
    spawning: list[WorkerRole] = []
    p.add_spawn_listener(on_spawning=spawning.append)
    started: list[object] = []
    monkeypatch.setattr(prov_mod, "DaemonCall", lambda *a, **kw: started.append((a, kw)))
    ensure = MagicMock()
    monkeypatch.setattr(p, "_ensure_fleet", ensure)
    p._preload_roles(frozenset({WorkerRole.CHAT, WorkerRole.RERANK}))
    assert started == []  # no warm-up thread
    ensure.assert_not_called()  # no engine spawned
    assert spawning == []
    embed.warm_embed.assert_not_called()


def test_preload_roles_skips_failing_role(monkeypatch) -> None:
    embed = _fake_client()
    embed.warm_embed.side_effect = RuntimeError("not loaded")
    p = _provider_with_clients({WorkerRole.EMBED: [embed]})
    p._preload_roles()  # a per-role warm failure must not raise
    embed.warm_embed.assert_called_once()


def test_preload_roles_warms_roles_concurrently(monkeypatch) -> None:
    # The light roles must not queue behind the chat load: with the chat warm
    # blocked mid-flight, the embed warm still completes.
    chat_started = threading.Event()
    release_chat = threading.Event()
    embed_warmed = threading.Event()

    chat, embed = _fake_client(), _fake_client()

    def _blocked_chat(*args, **kwargs) -> MagicMock:
        chat_started.set()
        release_chat.wait(timeout=5.0)
        return MagicMock()

    chat.chat_abortable.side_effect = _blocked_chat
    embed.warm_embed.side_effect = lambda *a, **k: embed_warmed.set()
    p = _provider_with_clients({WorkerRole.CHAT: [chat], WorkerRole.EMBED: [embed]})
    monkeypatch.setattr(p, "_prewarm_chat_weights", lambda: None)
    preload = threading.Thread(target=p._preload_roles, daemon=True)
    preload.start()
    assert chat_started.wait(timeout=5.0)
    assert embed_warmed.wait(timeout=5.0)  # embed warmed while chat still loading
    release_chat.set()
    preload.join(timeout=5.0)
    assert not preload.is_alive()


def _pinned_launch(role: WorkerRole, devices: str, replica: int = 0) -> InstanceLaunch:
    return InstanceLaunch(
        role=role,
        argv=[],
        env_overrides={"CUDA_VISIBLE_DEVICES": devices},
        model=f"{role.value}-{replica}",
        replica=replica,
    )


def test_warm_chains_serializes_shared_device_chat_last() -> None:
    sets = {
        WorkerRole.CHAT: frozenset({"CUDA_VISIBLE_DEVICES=0"}),
        WorkerRole.EMBED: frozenset({"CUDA_VISIBLE_DEVICES=0"}),
    }
    chains = prov_mod._warm_chains([WorkerRole.CHAT, WorkerRole.EMBED], sets)
    assert chains == [[WorkerRole.EMBED, WorkerRole.CHAT]]


def test_warm_chains_keeps_disjoint_devices_parallel() -> None:
    sets = {
        WorkerRole.CHAT: frozenset({"CUDA_VISIBLE_DEVICES=0"}),
        WorkerRole.EMBED: frozenset({"CUDA_VISIBLE_DEVICES=1"}),
    }
    chains = prov_mod._warm_chains([WorkerRole.CHAT, WorkerRole.EMBED], sets)
    assert {tuple(c) for c in chains} == {(WorkerRole.EMBED,), (WorkerRole.CHAT,)}


def test_warm_chains_unpinned_role_stays_parallel() -> None:
    # No pinning info (Metal, or a launch without visibility env) keeps today's
    # concurrent warm; only proven device sharing serializes.
    sets = {WorkerRole.CHAT: frozenset({"CUDA_VISIBLE_DEVICES=0"})}
    chains = prov_mod._warm_chains([WorkerRole.CHAT, WorkerRole.EMBED], sets)
    assert {tuple(c) for c in chains} == {(WorkerRole.EMBED,), (WorkerRole.CHAT,)}


def test_warm_chains_transitive_overlap_merges() -> None:
    sets = {
        WorkerRole.CHAT: frozenset({"CUDA_VISIBLE_DEVICES=0", "CUDA_VISIBLE_DEVICES=1"}),
        WorkerRole.EMBED: frozenset({"CUDA_VISIBLE_DEVICES=1", "CUDA_VISIBLE_DEVICES=2"}),
        WorkerRole.RERANK: frozenset({"CUDA_VISIBLE_DEVICES=2"}),
    }
    chains = prov_mod._warm_chains([WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK], sets)
    assert chains == [[WorkerRole.EMBED, WorkerRole.RERANK, WorkerRole.CHAT]]


def test_role_device_sets_unions_replicas_and_skips_unpinned() -> None:
    launches = [
        _pinned_launch(WorkerRole.EMBED, "0", replica=0),
        _pinned_launch(WorkerRole.EMBED, "1", replica=1),
        InstanceLaunch(role=WorkerRole.VISION, argv=[], env_overrides={}, model="vision-0"),
    ]
    sets = prov_mod._role_device_sets(launches)
    assert sets == {
        WorkerRole.EMBED: frozenset({"CUDA_VISIBLE_DEVICES=0", "CUDA_VISIBLE_DEVICES=1"})
    }


@pytest.mark.parametrize(
    "var",
    [
        "CUDA_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "GGML_VK_VISIBLE_DEVICES",
        "ONEAPI_DEVICE_SELECTOR",
    ],
)
def test_role_device_sets_reads_every_backends_pin_variable(var: str) -> None:
    launch = InstanceLaunch(
        role=WorkerRole.EMBED, argv=[], env_overrides={var: "2"}, model="embed-0"
    )
    assert prov_mod._role_device_sets([launch]) == {WorkerRole.EMBED: frozenset({f"{var}=2"})}


def test_preload_serializes_roles_sharing_a_device(monkeypatch) -> None:
    # Chat and embed pinned to the same card must warm one at a time, embed
    # first: concurrent loads on a shared device race each other for VRAM and
    # the loser OOMs its first attempt.
    order: list[str] = []
    chat, embed = _fake_client(), _fake_client()
    chat.chat_abortable.side_effect = lambda *a, **k: (order.append("chat"), MagicMock())[1]
    embed.warm_embed.side_effect = lambda *a, **k: order.append("embed")
    p = _provider_with_clients({WorkerRole.CHAT: [chat], WorkerRole.EMBED: [embed]})
    p._launches = {
        SwapGroup.CHAT: (_pinned_launch(WorkerRole.CHAT, "0"),),
        SwapGroup.EMBED: (_pinned_launch(WorkerRole.EMBED, "0"),),
    }
    monkeypatch.setattr(p, "_prewarm_chat_weights", lambda: None)
    p._preload_roles()
    assert order == ["embed", "chat"]


def test_preload_starts_chat_only_after_the_card_mate_finished_loading(monkeypatch) -> None:
    # The engine's fit reads free memory at load, so chat must not start loading
    # while embed still allocates on the same card.
    events: list[str] = []
    chat, embed = _fake_client(), _fake_client()

    def _embed(*_a, **_k):
        events.append("embed-start")
        time.sleep(0.05)
        events.append("embed-ready")

    embed.warm_embed.side_effect = _embed
    chat.chat_abortable.side_effect = lambda *a, **k: (events.append("chat-start"), MagicMock())[1]
    p = _provider_with_clients({WorkerRole.CHAT: [chat], WorkerRole.EMBED: [embed]})
    p._launches = {
        SwapGroup.CHAT: (_pinned_launch(WorkerRole.CHAT, "0"),),
        SwapGroup.EMBED: (_pinned_launch(WorkerRole.EMBED, "0"),),
    }
    monkeypatch.setattr(p, "_prewarm_chat_weights", lambda: None)
    p._preload_roles()
    assert events == ["embed-start", "embed-ready", "chat-start"]


def test_preload_chain_gives_every_role_its_warm_attempt(monkeypatch) -> None:
    # An unexpected error warming one chain role must not rob the roles behind it
    # of their warm; it surfaces after the chain.
    chat, embed = _fake_client(), _fake_client()
    p = _provider_with_clients({WorkerRole.CHAT: [chat], WorkerRole.EMBED: [embed]})
    p._launches = {
        SwapGroup.CHAT: (_pinned_launch(WorkerRole.CHAT, "0"),),
        SwapGroup.EMBED: (_pinned_launch(WorkerRole.EMBED, "0"),),
    }
    monkeypatch.setattr(p, "_prewarm_chat_weights", lambda: None)

    real_warm = p._warm_role_clients

    def _broken_warm(role: WorkerRole, clients: list) -> bool:
        if role is WorkerRole.EMBED:
            raise RuntimeError("warm broke")
        return real_warm(role, clients)

    monkeypatch.setattr(p, "_warm_role_clients", _broken_warm)
    spawned: list[WorkerRole] = []
    p.add_spawn_listener(on_spawned=spawned.append)
    with pytest.raises(RuntimeError, match="warm broke"):
        p._preload_roles()
    chat.chat_abortable.assert_called_once()  # chat still warmed behind the failed embed
    assert spawned == [WorkerRole.EMBED, WorkerRole.CHAT]  # the failed warm is told too


_HUNG_WARM_PROBE = """
import asyncio
import threading
import httpx
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole

in_flight = threading.Event()

async def never_answers(request):
    in_flight.set()
    await asyncio.Event().wait()

p = FleetProvider()
p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
profile = LLAMA.request_profile(WorkerRole.CHAT)
client = LlamaServerClient(
    "http://engine",
    "chat",
    async_transport=httpx.MockTransport(never_answers),
    profile=profile,
)
p._clients = {WorkerRole.CHAT: [client]}
p._prewarm_chat_weights = lambda: None
threading.Thread(target=p._preload_roles, daemon=True).start()
assert in_flight.wait(10.0)
print("warm in flight", flush=True)
"""


def test_process_exits_while_a_warm_request_never_answers(tmp_path) -> None:
    # Interpreter exit must not join a warm worker stuck on an engine that never replies.
    assert_probe_exits(_HUNG_WARM_PROBE, tmp_path, "warm in flight")


def test_preload_runs_chains_in_parallel_and_waits_for_them(monkeypatch) -> None:
    # Both warm calls must be in flight at once to pass the barrier (a serial warm
    # breaks it), and both finish before the preload returns.
    barrier = threading.Barrier(2, timeout=5.0)
    finished: list[WorkerRole] = []
    chat, embed = _fake_client(), _fake_client()

    def _meet(role: WorkerRole, value: object) -> object:
        barrier.wait()
        finished.append(role)
        return value

    chat.chat_abortable.side_effect = lambda *a, **k: _meet(WorkerRole.CHAT, MagicMock())
    embed.warm_embed.side_effect = lambda *a, **k: _meet(WorkerRole.EMBED, None)
    p = _provider_with_clients({WorkerRole.CHAT: [chat], WorkerRole.EMBED: [embed]})
    monkeypatch.setattr(p, "_prewarm_chat_weights", lambda: None)
    p._preload_roles()
    assert sorted(finished) == sorted([WorkerRole.CHAT, WorkerRole.EMBED])


def test_preload_raises_first_chains_error_after_every_chain_finishes(monkeypatch) -> None:
    # Two chains fail; the first chain's error is raised, and only once the later
    # chain, which fails after it, has also finished.
    embed_failed = threading.Event()
    never_set = threading.Event()
    chat_finished = threading.Event()
    chat, embed = _fake_client(), _fake_client()
    p = _provider_with_clients({WorkerRole.CHAT: [chat], WorkerRole.EMBED: [embed]})
    monkeypatch.setattr(p, "_prewarm_chat_weights", lambda: None)

    def _failing_warm(role: WorkerRole, clients: list) -> bool:
        if role is WorkerRole.EMBED:
            embed_failed.set()
            raise RuntimeError("embed broke")
        assert embed_failed.wait(timeout=5.0)
        never_set.wait(timeout=0.5)
        chat_finished.set()
        raise RuntimeError("chat broke")

    monkeypatch.setattr(p, "_warm_role_clients", _failing_warm)
    with pytest.raises(RuntimeError, match="embed broke"):
        p._preload_roles()
    assert chat_finished.is_set()


def test_preload_names_each_warm_thread_for_its_chain(monkeypatch) -> None:
    names: list[str] = []
    embed = _fake_client()
    embed.warm_embed.side_effect = lambda *a, **k: names.append(threading.current_thread().name)
    p = _provider_with_clients({WorkerRole.EMBED: [embed]})
    p._preload_roles()
    assert names == ["fleet-preload-embed"]


def _registry_with_shards(monkeypatch, shards: list[Path]) -> None:
    registry = MagicMock()
    registry.shard_paths.return_value = shards
    monkeypatch.setattr(prov_mod, "ModelRegistry", MagicMock(return_value=registry))


def test_prewarm_skips_shards_already_paged_this_boot(monkeypatch, tmp_path) -> None:
    shard = tmp_path / "model.gguf"
    shard.write_bytes(b"x" * 64)
    _registry_with_shards(monkeypatch, [shard])
    monkeypatch.setattr(prov_mod, "_PREWARMED_SHARDS", set())
    p = _provider_with_clients({})
    p._prewarm_chat_weights()  # first pass reads and records the shard

    opens = {"n": 0}
    real_open = Path.open

    def _counting_open(self, *args, **kwargs):
        if self == shard:
            opens["n"] += 1
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _counting_open)
    p._prewarm_chat_weights()  # second pass: cache is hot, no re-read
    assert opens["n"] == 0


def test_prewarm_rereads_when_a_shard_changed(monkeypatch, tmp_path) -> None:
    shard = tmp_path / "model.gguf"
    shard.write_bytes(b"x" * 64)
    _registry_with_shards(monkeypatch, [shard])
    monkeypatch.setattr(prov_mod, "_PREWARMED_SHARDS", set())
    p = _provider_with_clients({})
    p._prewarm_chat_weights()
    shard.write_bytes(b"y" * 128)  # new size + mtime -> new prewarm identity

    opens = {"n": 0}
    real_open = Path.open

    def _counting_open(self, *args, **kwargs):
        if self == shard:
            opens["n"] += 1
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _counting_open)
    p._prewarm_chat_weights()
    assert opens["n"] == 1  # changed shard is read again


def test_prewarm_read_ends_when_shutdown_starts(monkeypatch, tmp_path) -> None:
    """The cache read checks the latch once per chunk, so a shutdown ends it at once."""
    shard = tmp_path / "model.gguf"
    shard.write_bytes(b"x" * 64)
    _registry_with_shards(monkeypatch, [shard])
    monkeypatch.setattr(prov_mod, "_PREWARMED_SHARDS", set())
    monkeypatch.setattr(prov_mod, "_PREWARM_CHUNK_BYTES", 16)
    p = _provider_with_clients({})
    read: list[int] = []

    def reading(done: int, total: int, detail: str | None = None) -> None:
        read.append(done)
        if done:
            p._shut_down = True  # the shutdown starts after the first chunk

    monkeypatch.setattr(p._warm_tracker, "reading", reading)
    p._prewarm_chat_weights()

    assert read == [0, 16]
    assert not prov_mod._PREWARMED_SHARDS  # a cut read leaves the cache cold


def test_warm_role_dispatches_per_role() -> None:
    chat, embed, rerank, vision = (_fake_client() for _ in range(4))
    prov_mod._warm_role(WorkerRole.CHAT, chat)
    prov_mod._warm_role(WorkerRole.EMBED, embed)
    prov_mod._warm_role(WorkerRole.RERANK, rerank)
    prov_mod._warm_role(WorkerRole.VISION, vision)  # vision warms lazily -> no call
    chat.chat_abortable.assert_called_once()
    embed.warm_embed.assert_called_once_with(prov_mod._WARM_PROMPT)
    rerank.warm_rerank.assert_called_once_with(prov_mod._WARM_PROMPT, prov_mod._WARM_PROMPT)
    vision.chat.assert_not_called()
    vision.embed.assert_not_called()


def test_role_ready_false_without_swap() -> None:
    assert FleetProvider().role_ready(WorkerRole.CHAT) is False


def test_role_ready_reflects_swap_running_state() -> None:
    p = FleetProvider()
    swap = _FakeSwap()
    swap.ready = {WorkerRole.CHAT}
    p._swaps = {SwapGroup.CHAT: swap}
    p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
    assert p.role_ready(WorkerRole.CHAT) is True
    assert p.role_ready(WorkerRole.EMBED) is False


def _clear_visible_vars(monkeypatch) -> None:
    from lilbee.providers.fleet.gpu_env import _GPU_VISIBLE_ENV_VARS

    for name in _GPU_VISIBLE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_gpu_environ_honors_gpu_devices_pin_without_touching_the_process(monkeypatch) -> None:
    from lilbee.providers.fleet import gpu_env
    from lilbee.providers.fleet.gpu_env import _GPU_VISIBLE_ENV_VARS

    _clear_visible_vars(monkeypatch)
    monkeypatch.setattr(cfg, "gpu_devices", "0")
    env = gpu_env.gpu_environ()
    # Every backend except the AMD pair, which is written to one var only:
    # ROCr filters before HIP re-indexes within the survivors.
    for name in _GPU_VISIBLE_ENV_VARS:
        if name == "ROCR_VISIBLE_DEVICES":
            assert name not in env
            continue
        assert env[name] == "0"
    assert not any(name in os.environ for name in _GPU_VISIBLE_ENV_VARS)


def test_gpu_environ_clears_empty_cuda_visible_devices(monkeypatch) -> None:
    # SkyPilot / Docker GPU setups expose the GPU via NVIDIA_VISIBLE_DEVICES but export an
    # empty CUDA_VISIBLE_DEVICES, which hides the GPU from CUDA ("no CUDA-capable device").
    # The runtime's marker is what makes the empty value a contradiction rather than an
    # instruction, so the test has to set it: without it, an empty mask means CPU.
    from lilbee.providers.fleet import gpu_env

    _clear_visible_vars(monkeypatch)
    monkeypatch.setattr(cfg, "gpu_devices", None)
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "all")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert "CUDA_VISIBLE_DEVICES" not in gpu_env.gpu_environ()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


def test_gpu_environ_keeps_another_vendors_empty_visible_devices(monkeypatch) -> None:
    # The NVIDIA container runtime's marker speaks for NVIDIA only. An empty Vulkan
    # or AMD mask is somebody fencing that backend off, and clearing it on the
    # strength of an unrelated vendor's marker overrides a deliberate choice.
    from lilbee.providers.fleet import gpu_env

    _clear_visible_vars(monkeypatch)
    monkeypatch.setattr(cfg, "gpu_devices", None)
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "all")
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "")
    assert gpu_env.gpu_environ()["GGML_VK_VISIBLE_DEVICES"] == ""


def test_gpu_environ_keeps_nonempty_cuda_visible_devices(monkeypatch) -> None:
    # An explicit index pin (and the conventional "-1" CPU opt-out) is user intent, not an
    # orchestration artifact: leave it alone.
    from lilbee.providers.fleet import gpu_env

    _clear_visible_vars(monkeypatch)
    monkeypatch.setattr(cfg, "gpu_devices", None)
    monkeypatch.setattr("lilbee.providers.model_cache.has_nvidia_gpu", lambda: True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert gpu_env.gpu_environ()["CUDA_VISIBLE_DEVICES"] == "1"


def test_gpu_environ_pin_replaces_empty_cuda_visible_devices(monkeypatch) -> None:
    # Clearing the empty var before the pin runs is what lets a cfg.gpu_devices pin take
    # effect: setdefault would otherwise treat the present-but-empty value as already set.
    from lilbee.providers.fleet import gpu_env

    _clear_visible_vars(monkeypatch)
    monkeypatch.setattr(cfg, "gpu_devices", "0")
    monkeypatch.setattr("lilbee.providers.model_cache.has_nvidia_gpu", lambda: True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert gpu_env.gpu_environ()["CUDA_VISIBLE_DEVICES"] == "0"


def test_gpu_environ_keeps_empty_cuda_visible_devices_without_gpu(monkeypatch) -> None:
    # With no GPU present, an empty CUDA_VISIBLE_DEVICES is honored as genuine CPU intent.
    from lilbee.providers.fleet import gpu_env

    _clear_visible_vars(monkeypatch)
    monkeypatch.setattr(cfg, "gpu_devices", None)
    monkeypatch.setattr("lilbee.providers.model_cache.has_nvidia_gpu", lambda: False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert gpu_env.gpu_environ().get("CUDA_VISIBLE_DEVICES") == ""


def test_routing_provider_local_engine_is_fleet() -> None:
    # The fleet is the sole local engine now: AUTO routes local refs through
    # RoutingProvider, whose local engine is a FleetProvider (a single machine
    # is a fleet-of-one). Construction is side-effect-free; no swap is started.
    from lilbee.providers.routing_provider import RoutingProvider

    assert isinstance(RoutingProvider()._get_local(), FleetProvider)


class TestLifecycleMethods:
    def test_reload_role_noop_when_swap_not_up(self, monkeypatch) -> None:
        spawned = {"thread": False}
        monkeypatch.setattr("threading.Thread", lambda *a, **k: spawned.__setitem__("thread", True))
        p = FleetProvider()  # _swap is None
        p.reload_role(WorkerRole.EMBED)
        assert spawned["thread"] is False  # no background restart dispatched

    def test_reload_role_dispatches_background_restart(self) -> None:
        done = threading.Event()
        p = FleetProvider()
        p._swaps = {SwapGroup.CHAT: _FakeSwap()}  # non-None so reload dispatches
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
        p._reload_pass = lambda force: done.set()  # type: ignore[method-assign]
        p.reload_role(WorkerRole.EMBED)
        assert done.wait(timeout=2.0)  # the spawned thread ran the restart

    def test_reload_work_restarts_swap_and_readopts(self, monkeypatch) -> None:
        launches = [_fake_launch(WorkerRole.CHAT, slots=2, ctx=4096)]
        monkeypatch.setattr(
            planning_mod,
            "plan_all_launches",
            lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(tuple(launches)),
        )
        monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
        fresh = _FakeSwap()
        monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: fresh)
        monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
        p = FleetProvider()
        stale = _FakeSwap()
        p._swaps = {SwapGroup.CHAT: stale}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
        _run_work(p)
        # The chat launches changed (old running set unknown -> differs), so the
        # old group was stopped and a fresh one started and adopted.
        assert stale.shutdowns == 1
        assert len(fresh.started) == 1
        assert p._swaps[WorkerRole.CHAT] is fresh
        assert p._chat_slots == 2  # capacity re-adopted from the new launch set
        assert set(p._clients) == {WorkerRole.CHAT}

    def test_reload_role_wait_returns_after_the_pass_ran(self) -> None:
        p = FleetProvider()
        p._swaps = {SwapGroup.CHAT: _FakeSwap()}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
        ran = {"pass": False}
        p._reload_pass = lambda force: ran.__setitem__("pass", True)  # type: ignore[method-assign]
        p.reload_role(WorkerRole.CHAT, wait=True)
        assert ran["pass"] is True  # the pass ran before the caller returned
        assert p._fleet_work is None

    def test_reload_role_wait_propagates_failure(self) -> None:
        p = FleetProvider()
        p._swaps = {SwapGroup.CHAT: _FakeSwap()}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}

        def boom(force: frozenset[WorkerRole]) -> None:
            raise RuntimeError("reload failed")

        p._reload_pass = boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="reload failed"):
            p.reload_role(WorkerRole.CHAT, wait=True)

    def test_every_added_spawn_listener_hears_each_role_load(self) -> None:
        embed = _fake_client()
        p = _provider_with_clients({WorkerRole.EMBED: [embed]})
        first_spawning: list[WorkerRole] = []
        first_spawned: list[WorkerRole] = []
        second_spawning: list[WorkerRole] = []
        second_spawned: list[WorkerRole] = []
        third_spawned: list[WorkerRole] = []

        p.add_spawn_listener(on_spawning=first_spawning.append, on_spawned=first_spawned.append)
        p.add_spawn_listener(on_spawning=second_spawning.append, on_spawned=second_spawned.append)
        p.add_spawn_listener(on_spawned=third_spawned.append)
        p._preload_roles()

        assert first_spawning == [WorkerRole.EMBED]
        assert first_spawned == [WorkerRole.EMBED]
        assert second_spawning == [WorkerRole.EMBED]
        assert second_spawned == [WorkerRole.EMBED]
        assert third_spawned == [WorkerRole.EMBED]

    def test_a_listener_that_raises_mutes_no_other_listener_and_no_warm(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        embed = _fake_client()
        p = _provider_with_clients({WorkerRole.EMBED: [embed]})
        second_spawning: list[WorkerRole] = []
        second_spawned: list[WorkerRole] = []

        def broken(role: WorkerRole) -> None:
            raise RuntimeError("listener broke")

        p.add_spawn_listener(on_spawning=broken, on_spawned=broken)
        p.add_spawn_listener(on_spawning=second_spawning.append, on_spawned=second_spawned.append)
        with caplog.at_level(logging.WARNING, logger=prov_mod.log.name):
            p._preload_roles()

        assert second_spawning == [WorkerRole.EMBED]
        embed.warm_embed.assert_called_once()
        assert second_spawned == [WorkerRole.EMBED]
        assert caplog.text.count("A spawn listener failed for the embed role") == 2


class TestChatWithTools:
    def test_routes_to_chat_server(self) -> None:
        from lilbee.providers.base import ChatToolResult, ToolCall

        client = _fake_client(0)
        client.chat_tools.return_value = ChatToolResult(
            content="", tool_calls=[ToolCall("c1", "f", "{}")]
        )
        p = _provider_with_clients({WorkerRole.CHAT: [client]})
        result = p.chat_with_tools(
            [{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "f"}}],
            tool_choice="auto",
        )
        assert result.tool_calls[0].name == "f"
        client.chat_tools.assert_called_once()
        assert client.chat_tools.call_args.kwargs["tool_choice"] == "auto"

    def test_without_server_raises(self, engine_installed: Path) -> None:
        from lilbee.providers.base import ProviderError

        p = _provider_with_clients({})
        with pytest.raises(ProviderError, match="No chat model server is running"):
            p.chat_with_tools([{"role": "user", "content": "hi"}], tools=[])


class TestChatCapacityAndCtxGetters:
    """max_concurrent_chats / served_chat_ctx read the chat launch once the swap is up."""

    def test_max_concurrent_chats_defaults_to_one_before_swap(self) -> None:
        assert FleetProvider().max_concurrent_chats() == 1

    def test_max_concurrent_chats_reads_chat_slots_when_up(self) -> None:
        p = FleetProvider()
        p._swaps = {SwapGroup.CHAT: _FakeSwap()}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
        p._chat_slots = 4
        assert p.max_concurrent_chats() == 4

    def test_served_chat_ctx_is_none_before_swap(self) -> None:
        assert FleetProvider().served_chat_ctx() is None

    def test_served_chat_ctx_reads_chat_ctx_when_up(self) -> None:
        p = FleetProvider()
        p._swaps = {SwapGroup.CHAT: _FakeSwap()}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
        p._chat_ctx = 32768
        assert p.served_chat_ctx() == 32768

    def test_served_chat_ctx_steps_are_empty_before_swap(self) -> None:
        assert FleetProvider().served_chat_ctx_steps() == ()

    def _adopt_lowered_chat(self) -> FleetProvider:
        from unittest.mock import MagicMock

        p = FleetProvider()
        swap = MagicMock()
        swap.endpoint.return_value = "http://127.0.0.1:9"
        launch = _fake_launch(WorkerRole.CHAT, ctx=32768)
        launch.ctx_steps = (CtxStep(CtxLimit.TRAINED_WINDOW, 32768),)
        with p._lock:
            p._adopt_group(SwapGroup.CHAT, swap, [launch])
        return p

    def test_adopting_a_lowered_chat_launch_serves_its_steps(self) -> None:
        p = self._adopt_lowered_chat()
        assert p.served_chat_ctx_steps() == (CtxStep(CtxLimit.TRAINED_WINDOW, 32768),)

    def test_dropping_the_chat_group_clears_the_steps(self) -> None:
        p = self._adopt_lowered_chat()
        with p._lock:
            p._drop_group(SwapGroup.CHAT)
        assert p.served_chat_ctx_steps() == ()
        assert p._chat_ctx_steps == ()

    def test_tearing_down_the_swaps_clears_the_steps(self) -> None:
        p = self._adopt_lowered_chat()
        with p._lock:
            p._drop_swap_refs()
        assert p._chat_ctx_steps == ()

    def test_the_steps_read_empty_while_chat_is_not_up(self) -> None:
        p = self._adopt_lowered_chat()
        p._role_group = {}
        assert p.served_chat_ctx_steps() == ()

    def test_served_chat_slots_is_none_before_swap(self) -> None:
        assert FleetProvider().served_chat_slots() is None

    def test_served_chat_slots_reads_chat_slots_when_up(self) -> None:
        p = FleetProvider()
        p._swaps = {SwapGroup.CHAT: _FakeSwap()}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
        p._chat_slots = 2
        assert p.served_chat_slots() == 2


class TestEmbedTokenCap:
    """The chunker bounds to the served embed cap, or the planned one before the engine is up."""

    def test_reads_the_served_embed_launch_when_up(self, monkeypatch) -> None:
        p = FleetProvider()
        launch = _fake_launch(WorkerRole.EMBED, ctx=512)
        launch.token_cap = 504
        p._swaps = {SwapGroup.EMBED: _FakeSwap()}
        p._role_group = {WorkerRole.EMBED: SwapGroup.EMBED}
        p._launches = {SwapGroup.EMBED: (launch,)}
        monkeypatch.setattr(planning_mod, "planned_embed_token_cap", lambda _r, *, engine: 8184)
        assert p.embed_token_cap() == 504

    @pytest.mark.parametrize(
        ("served", "expected"),
        [((400,), 400), ((8192,), 8192), ((8192, 512), 512), ((None,), None)],
    )
    def test_an_engine_that_reports_its_window_serves_that_window_only(
        self, served, expected
    ) -> None:
        """TEI reports its window in /info and ignores the planned context: the launch's
        fallback cap of 2040 is not a window, and the window is unknown until /info answers."""
        p = FleetProvider()
        launch = _fake_launch(WorkerRole.EMBED, ctx=2048)
        launch.token_cap = 2040
        p._swaps = {SwapGroup.EMBED: _FakeSwap()}
        p._role_group = {WorkerRole.EMBED: SwapGroup.EMBED}
        p._launches = {SwapGroup.EMBED: (launch,)}
        clients = []
        for limit in served:
            client = MagicMock()
            client.profile = TEI.request_profile(WorkerRole.EMBED)
            client.input_limit.return_value = limit
            clients.append(client)
        p._clients = {WorkerRole.EMBED: clients}
        assert p.embed_token_cap() == expected

    @pytest.mark.parametrize(("known", "expected"), [((8192, None), 8192), ((None,), None)])
    def test_a_known_only_window_read_sends_no_request(self, known, expected) -> None:
        """After a warm failure the window read uses only what the clients already read."""
        p = FleetProvider()
        launch = _fake_launch(WorkerRole.EMBED, ctx=2048)
        launch.token_cap = 2040
        p._swaps = {SwapGroup.EMBED: _FakeSwap()}
        p._role_group = {WorkerRole.EMBED: SwapGroup.EMBED}
        p._launches = {SwapGroup.EMBED: (launch,)}
        clients = []
        for limit in known:
            client = MagicMock()
            client.profile = TEI.request_profile(WorkerRole.EMBED)
            client.known_input_limit = limit
            clients.append(client)
        p._clients = {WorkerRole.EMBED: clients}
        assert p.embed_token_cap(known_only=True) == expected
        for client in clients:
            client.input_limit.assert_not_called()

    def test_an_engine_without_a_window_route_serves_the_launch_cap(self) -> None:
        p = FleetProvider()
        launch = _fake_launch(WorkerRole.EMBED, ctx=512)
        launch.token_cap = 504
        p._swaps = {SwapGroup.EMBED: _FakeSwap()}
        p._role_group = {WorkerRole.EMBED: SwapGroup.EMBED}
        p._launches = {SwapGroup.EMBED: (launch,)}
        client = MagicMock()
        client.profile = LLAMA.request_profile(WorkerRole.EMBED)
        p._clients = {WorkerRole.EMBED: [client]}
        assert p.embed_token_cap() == 504
        client.input_limit.assert_not_called()

    def test_the_window_of_an_engine_that_reports_it_is_unknown_before_it_is_up(
        self, monkeypatch
    ) -> None:
        """No launch: TEI's planned cap is the 2048 fallback, not the model's window."""
        _book_of(monkeypatch, TEI)
        monkeypatch.setattr(planning_mod, "planned_embed_token_cap", lambda _r, *, engine: 2040)
        assert FleetProvider().embed_token_cap() is None

    def test_plans_the_cap_from_the_configured_embedder_before_the_engine_is_up(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/e.gguf")
        seen: list[str] = []

        def _planned(ref: str, *, engine) -> int:
            seen.append(ref)
            return 8184

        monkeypatch.setattr(planning_mod, "planned_embed_token_cap", _planned)
        assert FleetProvider().embed_token_cap() == 8184
        assert seen == ["org/repo/e.gguf"]

    @pytest.mark.parametrize("semantic", [False, True])
    def test_health_names_an_embed_window_below_the_chunk_size(self, monkeypatch, semantic) -> None:
        """A window that cannot hold one chunk makes ingest refuse, and health says so."""
        from lilbee.core.health_warnings import WarningCode

        monkeypatch.setattr(cfg, "chunk_size", 512)
        monkeypatch.setattr(cfg, "semantic_chunking", semantic)
        monkeypatch.setattr(planning_mod, "planned_embed_token_cap", lambda _r, *, engine: 504)
        codes = [w.code for w in FleetProvider().health_warnings()]
        assert codes == [WarningCode.EMBED_WINDOW_BELOW_CHUNK]

    @pytest.mark.parametrize("cap", [513, 640, None])
    def test_health_is_clean_when_the_cap_holds_the_chunk_and_newline(
        self, monkeypatch, cap
    ) -> None:
        monkeypatch.setattr(cfg, "chunk_size", 512)
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/e.gguf")  # no document prefix
        monkeypatch.setattr(planning_mod, "planned_embed_token_cap", lambda _r, *, engine: cap)
        assert FleetProvider().health_warnings() == []


class TestRoutingProviderEmbedCap:
    @staticmethod
    def _routing_over_a_capped_engine(monkeypatch, embedding_model: str):
        """A RoutingProvider whose local engine would report a cap and a placement warning."""
        from lilbee.core.health_warnings import HealthWarning, WarningCode
        from lilbee.providers.routing_provider import RoutingProvider

        monkeypatch.setattr(cfg, "embedding_model", embedding_model)
        routing = RoutingProvider()
        local = MagicMock()
        local.embed_token_cap.return_value = 504
        local.reload_notice.return_value = None
        local.health_warnings.return_value = [
            HealthWarning(code=WarningCode.PLACEMENT_DIVERGED, message="off plan")
        ]
        routing._local = local
        return routing

    def test_delegates_to_the_local_engine_for_a_local_embedder(self, monkeypatch) -> None:
        from lilbee.core.health_warnings import WarningCode

        routing = self._routing_over_a_capped_engine(monkeypatch, "org/repo/e.gguf")
        assert routing.embed_token_cap() == 504
        assert [w.code for w in routing.health_warnings()] == [WarningCode.PLACEMENT_DIVERGED]

    @pytest.mark.parametrize(
        ("embedding_model", "window"),
        [("org/repo/e.gguf", 512), ("openai/text-embedding-3-small", None), ("", None)],
    )
    def test_the_training_window_comes_from_a_local_embedder_only(
        self, monkeypatch, embedding_model, window
    ) -> None:
        routing = self._routing_over_a_capped_engine(monkeypatch, embedding_model)
        routing._local.embed_train_window.return_value = 512
        assert routing.embed_train_window() == window

    @pytest.mark.parametrize("known_only", [False, True])
    def test_passes_known_only_to_the_local_engine(self, monkeypatch, known_only) -> None:
        routing = self._routing_over_a_capped_engine(monkeypatch, "org/repo/e.gguf")
        routing.embed_token_cap(known_only=known_only)
        routing._local.embed_token_cap.assert_called_once_with(known_only=known_only)

    @pytest.mark.parametrize("embedding_model", ["openai/text-embedding-3-small", ""])
    def test_reports_no_cap_without_a_local_embedder(self, monkeypatch, embedding_model) -> None:
        """The local engine's cap is not a remote embedder's, so it is not reported."""
        routing = self._routing_over_a_capped_engine(monkeypatch, embedding_model)
        assert routing.embed_token_cap() is None

    @pytest.mark.parametrize("embedding_model", ["openai/text-embedding-3-small", ""])
    def test_keeps_placement_warnings_without_a_local_embedder(
        self, monkeypatch, embedding_model
    ) -> None:
        """Placement covers every local role, so it is not gated on the embedder."""
        from lilbee.core.health_warnings import WarningCode

        routing = self._routing_over_a_capped_engine(monkeypatch, embedding_model)
        assert [w.code for w in routing.health_warnings()] == [WarningCode.PLACEMENT_DIVERGED]

    def test_drops_the_embed_window_warning_without_a_local_embedder(self, monkeypatch) -> None:
        """The local engine's window is not a remote embedder's, so its warning is not reported."""
        from lilbee.core.health_warnings import HealthWarning, WarningCode

        routing = self._routing_over_a_capped_engine(monkeypatch, "openai/text-embedding-3-small")
        routing._local.health_warnings.return_value = [
            HealthWarning(code=WarningCode.EMBED_WINDOW_BELOW_CHUNK, message="chunks are cut"),
            HealthWarning(code=WarningCode.PLACEMENT_DIVERGED, message="off plan"),
        ]
        assert [w.code for w in routing.health_warnings()] == [WarningCode.PLACEMENT_DIVERGED]

    def test_reports_no_warnings_before_a_local_engine_exists(self, monkeypatch) -> None:
        from lilbee.providers.routing_provider import RoutingProvider

        monkeypatch.setattr(cfg, "embedding_model", "")
        assert RoutingProvider().health_warnings() == []


class _FakeReplica:
    """A minimal client double with real health/in-flight state for routing tests."""

    def __init__(self, *, in_flight: int = 0, fail: Exception | None = None) -> None:
        self.in_flight = in_flight
        self.healthy = True
        self.fail = fail
        self.calls = 0
        self.model_ref = cfg.embedding_model

    def mark_unhealthy(self) -> None:
        self.healthy = False

    def mark_healthy(self) -> None:
        self.healthy = True

    def reserve(self) -> None:
        self.in_flight += 1

    def release(self) -> None:
        self.in_flight -= 1

    def close(self) -> None:
        """Rediscovery retires the pool; a real client's close releases httpx."""

    def notify_when_idle(self, _callback: object) -> None:
        """Retiring registers the end of the dir use; these routing tests never end a request."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.fail is not None:
            raise self.fail
        return [[0.1]] * len(texts)

    def rerank(self, query: str, candidates: list[str]) -> list[float]:
        self.calls += 1
        if self.fail is not None:
            raise self.fail
        return [0.5] * len(candidates)

    def chat_abortable(self, messages: object, **_kw: object) -> ChatResult:
        self.calls += 1
        if self.fail is not None:
            raise self.fail
        return _page_reply("ocr text")


class TestReserveSpreadsLoad:
    def test_reserve_at_selection_spreads_concurrent_picks(self) -> None:
        # Every picker reserves before the next selects, so four idle replicas
        # each get exactly one request instead of all landing on the first
        # (the thundering herd that left cards idle on the 8x A100 fleet).
        replicas = [_FakeReplica() for _ in range(4)]
        picked = [prov_mod._reserve_least_busy(replicas) for _ in range(4)]
        assert {id(c) for c in picked} == {id(c) for c in replicas}
        assert all(r.in_flight == 1 for r in replicas)

    def test_call_with_failover_releases_the_reservation(self) -> None:
        replicas = [_FakeReplica(), _FakeReplica()]
        prov_mod._call_with_failover(_pool(*replicas), lambda c: c.embed(["x"]))
        assert all(r.in_flight == 0 for r in replicas)  # reservation released

    def test_failover_releases_both_reservations(self) -> None:
        import httpx

        bad = _FakeReplica(fail=httpx.ConnectError("refused"))
        good = _FakeReplica()
        prov_mod._call_with_failover(_pool(bad, good), lambda c: c.embed(["x"]))
        assert bad.in_flight == 0 and good.in_flight == 0  # both released
        assert good.calls == 1 and not bad.healthy  # retried onto the healthy one

    def test_every_replica_unreachable_raises_a_provider_error(self) -> None:
        refused = httpx.ConnectError("refused")
        first = _FakeReplica(fail=refused)
        second = _FakeReplica(fail=refused)
        with pytest.raises(ProviderError, match="not responding") as info:
            prov_mod._call_with_failover(_pool(first, second), lambda c: c.embed(["x"]))
        assert info.value.kind is ProviderErrorKind.CONNECTION
        assert info.value.__cause__ is refused
        assert not first.healthy and not second.healthy
        assert first.in_flight == 0 and second.in_flight == 0

    def test_a_model_error_on_the_retry_replica_surfaces_unchanged(self) -> None:
        bad = _FakeReplica(fail=httpx.ConnectError("refused"))
        rejected = ProviderError("bad input", kind=ProviderErrorKind.BAD_REQUEST)
        other = _FakeReplica(fail=rejected)
        with pytest.raises(ProviderError) as info:
            prov_mod._call_with_failover(_pool(bad, other), lambda c: c.embed(["x"]))
        assert info.value is rejected
        assert other.healthy

    def test_concurrent_dispatch_does_not_pile_on_one_replica(self) -> None:
        import threading

        replicas = [_FakeReplica() for _ in range(4)]
        # Each request holds its reservation at the barrier until all 8 have been
        # reserved, so every reservation is live while the others are selecting.
        # With the atomic reserve the 8 requests spread evenly (2 per replica);
        # without it the herd piled onto whichever replica read idlest first.
        overlap = threading.Barrier(8)
        pool = _pool(*replicas)

        def _dispatch() -> None:
            prov_mod._call_with_failover(pool, lambda c: (overlap.wait(), c.embed(["x"]))[1])

        threads = [threading.Thread(target=_dispatch) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert all(r.calls == 2 for r in replicas)  # perfectly spread, no herd
        assert all(r.in_flight == 0 for r in replicas)  # all released


class TestReplicaHealthRouting:
    def test_least_in_flight_skips_unhealthy_clients(self) -> None:
        dead, busy_but_alive = _FakeReplica(in_flight=0), _FakeReplica(in_flight=9)
        dead.mark_unhealthy()
        assert prov_mod._least_in_flight([dead, busy_but_alive]) is busy_but_alive

    def test_least_in_flight_falls_back_when_all_unhealthy(self) -> None:
        only = _FakeReplica()
        only.mark_unhealthy()
        assert prov_mod._least_in_flight([only]) is only

    def test_embed_fails_over_once_to_a_healthy_replica(self) -> None:
        import httpx as _httpx

        dead = _FakeReplica(fail=_httpx.ConnectError("refused"))
        alive = _FakeReplica(in_flight=5)  # busier, picked only after failover
        p = _provider_with_clients({WorkerRole.EMBED: [dead, alive]})
        assert p.embed(["a", "b"]) == [[0.1], [0.1]]
        assert dead.healthy is False  # marked out of the pool
        assert alive.calls == 1

    def test_dead_replica_stops_receiving_traffic_after_failover(self) -> None:
        import httpx as _httpx

        dead = _FakeReplica(fail=_httpx.ConnectError("refused"))
        alive = _FakeReplica(in_flight=5)
        p = _provider_with_clients({WorkerRole.EMBED: [dead, alive]})
        p.embed(["a"])
        dead_calls_after_failover = dead.calls
        p.embed(["b"])  # routed straight to the healthy replica now
        assert dead.calls == dead_calls_after_failover

    def test_all_dead_surfaces_provider_error(self, monkeypatch, tmp_path) -> None:
        # All replicas dead now triggers one engine rediscovery; when the
        # rebuild serves nothing (as here), that emptiness is what surfaces.
        import httpx as _httpx

        from lilbee.providers.base import ProviderError

        _install_ladder(monkeypatch, tmp_path, launches=[])
        only = _FakeReplica(fail=_httpx.ConnectError("refused"))
        p = _provider_with_clients({WorkerRole.EMBED: [only]})
        with pytest.raises(ProviderError, match="No embed model server"):
            p.embed(["a"])

    def test_vision_ocr_fails_over_to_healthy_replica(self, monkeypatch) -> None:
        """Vision OCR uses the failover path like embed/rerank: a dead replica is
        marked unhealthy and the call retries on a live one, instead of the dead
        replica being re-picked and the error swallowed to empty text (bb-7jg1.5)."""
        import httpx as _httpx

        dead = _FakeReplica(fail=_httpx.ConnectError("refused"))
        alive = _FakeReplica(in_flight=5)  # busier, picked only after failover
        monkeypatch.setattr(cfg, "vision_model", "org/vis/model.gguf")
        p = _provider_with_clients({WorkerRole.VISION: [dead, alive]})
        assert p.vision_ocr(b"\x89PNG", "") == "ocr text"
        assert dead.healthy is False
        assert alive.calls == 1

    def test_successful_call_restores_an_unhealthy_replica(self) -> None:
        only = _FakeReplica()
        only.mark_unhealthy()
        p = _provider_with_clients({WorkerRole.EMBED: [only]})
        assert p.embed(["a"]) == [[0.1]]
        assert only.healthy is True

    def test_model_level_errors_propagate_without_failover(self) -> None:
        from lilbee.providers.base import ProviderError

        broken = _FakeReplica(fail=ProviderError("bad input"))
        sibling = _FakeReplica(in_flight=5)
        p = _provider_with_clients({WorkerRole.EMBED: [broken, sibling]})
        with pytest.raises(ProviderError, match="bad input"):
            p.embed(["a"])
        assert broken.healthy is True  # not a connection failure, stays in the pool
        assert sibling.calls == 0

    def test_rerank_fails_over_to_a_healthy_replica(self) -> None:
        import httpx as _httpx

        dead = _FakeReplica(fail=_httpx.ConnectError("refused"))
        alive = _FakeReplica(in_flight=5)
        p = _provider_with_clients({WorkerRole.RERANK: [dead, alive]})
        assert p.rerank("q", ["c"]) == [0.5]
        assert alive.calls == 1

    def test_failover_probes_a_cooling_replica_when_none_healthy(self) -> None:
        import httpx as _httpx

        dead = _FakeReplica(fail=_httpx.ConnectError("refused"))
        cooling = _FakeReplica(in_flight=5)
        cooling.mark_unhealthy()  # the only sibling is mid cool-down
        p = _provider_with_clients({WorkerRole.EMBED: [dead, cooling]})
        assert p.embed(["a"]) == [[0.1]]  # probed instead of "no healthy replica"
        assert cooling.calls == 1
        assert cooling.healthy is True  # the successful probe restored it

    def test_retry_connection_failure_marks_the_second_replica_unhealthy(self) -> None:
        import httpx as _httpx

        from lilbee.providers.base import ProviderError

        dead = _FakeReplica(fail=_httpx.ConnectError("refused"))
        also_dead = _FakeReplica(in_flight=5, fail=_httpx.ConnectError("refused"))
        p = _provider_with_clients({WorkerRole.EMBED: [dead, also_dead]})
        # An exhausted pool triggers one engine rediscovery; with no engine to
        # rebuild here, that surfaces the no-server error, not the transport one.
        with pytest.raises(ProviderError, match="No embed model server"):
            p.embed(["a"])
        assert dead.healthy is False
        assert also_dead.healthy is False  # the retry target is taken out too

    def test_retry_model_error_propagates_without_marking(self) -> None:
        import httpx as _httpx

        from lilbee.providers.base import ProviderError

        dead = _FakeReplica(fail=_httpx.ConnectError("refused"))
        broken = _FakeReplica(in_flight=5, fail=ProviderError("bad input"))
        p = _provider_with_clients({WorkerRole.EMBED: [dead, broken]})
        with pytest.raises(ProviderError, match="bad input"):
            p.embed(["a"])
        assert broken.healthy is True  # not a connection failure, stays in the pool

    def test_cooled_down_replica_gets_traffic_again_and_recovers(self, monkeypatch) -> None:
        import httpx as _httpx

        from lilbee.providers.fleet import client as client_mod
        from lilbee.providers.fleet.client import LlamaServerClient

        clock = {"now": 0.0}
        monkeypatch.setattr(client_mod.time, "monotonic", lambda: clock["now"])
        calls: dict[str, int] = {"recovered": 0, "sibling": 0}

        def _handler(name: str):
            def handler(_request: _httpx.Request) -> _httpx.Response:
                calls[name] += 1
                vector = base64.b64encode(struct.pack("<f", 0.25)).decode()
                return _httpx.Response(200, json={"data": [{"embedding": vector}]})

            return handler

        def _real_client(name: str) -> LlamaServerClient:
            http = _httpx.Client(
                transport=_httpx.MockTransport(_handler(name)), base_url="http://gpu"
            )
            return LlamaServerClient(
                "http://gpu", name, http=http, profile=LLAMA.request_profile(WorkerRole.CHAT)
            )

        recovered, sibling = _real_client("recovered"), _real_client("sibling")
        recovered.mark_unhealthy()
        p = _provider_with_clients({WorkerRole.EMBED: [recovered, sibling]})
        p.embed(["a"])  # within the cool-down: routed to the sibling only
        assert (calls["recovered"], calls["sibling"]) == (0, 1)
        clock["now"] = client_mod._UNHEALTHY_RETRY_S
        p.embed(["b"])  # cooled down: the replica is routable again (the probe)
        assert calls["recovered"] == 1
        assert recovered.healthy is True  # the successful probe restored it


class TestVisionTimeout:
    @pytest.mark.parametrize(("timeout", "shown"), [(12.0, "12s"), (0.5, "0.5s")])
    def test_deadline_signal_maps_to_vision_timeout_error(self, timeout, shown) -> None:
        from lilbee.providers.base import ProviderError
        from lilbee.providers.fleet.client import ChatDeadlineError

        client = _fake_client(0)
        client.chat_abortable.side_effect = ChatDeadlineError("deadline")
        with pytest.raises(
            ProviderError, match=f"Vision OCR timed out after {shown}\\."
        ) as excinfo:
            prov_mod._vision_call(client, [{"role": "user", "content": "x"}], timeout)
        # A timeout is not a connection failure, so failover must not retry it.
        assert not prov_mod.is_connection_failure(excinfo.value)

    def test_bounded_call_passes_the_deadline_to_the_abortable_chat(self) -> None:
        client = _fake_client(0)
        client.chat_abortable.return_value = _page_reply("text")
        assert prov_mod._vision_call(client, [{"role": "user", "content": "x"}], 9.0) == "text"
        assert client.chat_abortable.call_args.kwargs["deadline_s"] == 9.0


class TestReloadSingleFlight:
    def test_concurrent_reload_calls_dispatch_one_reload(self, monkeypatch) -> None:
        threads: list[object] = []

        class _RecordingThread:
            def __init__(self, *, target, name, daemon) -> None:
                self.target = target
                threads.append(self)

            def start(self) -> None:
                return None  # held un-run so the second call sees the work in flight

        monkeypatch.setattr(prov_mod.threading, "Thread", _RecordingThread)
        p = _provider_with_clients({})
        p.reload_role(WorkerRole.CHAT)
        p.reload_role(WorkerRole.EMBED)  # racing call while the first is in flight
        assert len(threads) == 1
        assert p._writes_wanted == 2  # the loop sees both, none dropped
        assert p._writes_done == 0

    def test_reload_requested_mid_flight_runs_a_second_pass(self, monkeypatch) -> None:
        plans: list[int] = []

        def _plan(*, engines, roles=None, reading=None) -> planning_mod.FleetPlan:
            plans.append(len(plans))
            if len(plans) == 1:
                p._writes_wanted += 1  # a second change lands after this plan
            # fresh object -> differs -> restarts
            return planning_mod.FleetPlan((_fake_launch(WorkerRole.CHAT),))

        monkeypatch.setattr(planning_mod, "plan_all_launches", _plan)
        monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: _FakeSwap())
        monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
        monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
        p = FleetProvider()
        monkeypatch.setattr(p, "_preload_roles", lambda roles=None: None)
        p._swaps = {SwapGroup.CHAT: _FakeSwap()}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
        _run_work(p)
        assert len(plans) == 2  # one pass per request: the change was applied
        assert p._fleet_work is None
        assert p._writes_done == p._writes_wanted

    def test_a_reload_with_no_group_up_and_work_in_flight_is_queued(self) -> None:
        p = FleetProvider()
        with p._lock:  # the work's pass has stopped every group
            p._fleet_work = prov_mod.DaemonCall(lambda: None, name="test-work")
        p.replan_fleet()
        assert p._writes_wanted == 1
        assert p._writes_done == 0

    def test_a_reload_with_no_group_up_and_no_work_starts_nothing(self) -> None:
        p = FleetProvider()
        p.replan_fleet()
        assert p._writes_wanted == 1
        assert p._fleet_work is None

    def test_reload_pass_failure_clears_the_work_and_propagates(self, monkeypatch) -> None:
        class _ExplodingSwap(_FakeSwap):
            def start(self, launches: list, **_kw: object) -> None:
                raise RuntimeError("respawn failed")

        plans: list[int] = []

        def _plan(*, engines, roles=None, reading=None) -> planning_mod.FleetPlan:
            plans.append(len(plans))
            if len(plans) == 1:
                p._writes_wanted += 1  # a later write lands during the failing pass
            return planning_mod.FleetPlan((_fake_launch(WorkerRole.CHAT),))

        monkeypatch.setattr(planning_mod, "plan_all_launches", _plan)
        monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: _ExplodingSwap())
        monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
        p = FleetProvider()
        p._swaps = {SwapGroup.CHAT: _FakeSwap()}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
        with pytest.raises(RuntimeError, match="respawn failed"):
            _run_work(p)
        assert len(plans) == 2  # the pending pass still ran before the failure surfaced
        assert p._fleet_work is None

    def test_failed_pass_still_applies_the_pending_change(self, monkeypatch) -> None:
        built: list[_FakeSwap] = []

        class _FlakyFirstSwap(_FakeSwap):
            def start(self, launches: list, **_kw: object) -> None:
                if len(built) == 1:  # only the first fresh manager fails its spawn
                    raise RuntimeError("first pass failed")
                super().start(launches)

        def _factory(_d: object, _g: object) -> _FakeSwap:
            built.append(_FlakyFirstSwap())
            return built[-1]

        monkeypatch.setattr(prov_mod, "SwapManager", _factory)
        monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
        monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
        plans: list[int] = []

        def _plan(*, engines, roles=None, reading=None) -> planning_mod.FleetPlan:
            plans.append(len(plans))
            if len(plans) == 1:
                p._writes_wanted += 1  # a change arrives during the failing pass
            return planning_mod.FleetPlan((_fake_launch(WorkerRole.CHAT),))

        monkeypatch.setattr(planning_mod, "plan_all_launches", _plan)
        p = FleetProvider()
        monkeypatch.setattr(p, "_preload_roles", lambda roles=None: None)
        p._swaps = {SwapGroup.CHAT: _FakeSwap()}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
        _run_work(p)  # must not raise: the pending pass succeeded
        assert len(built) == 2
        assert p._swaps.get(WorkerRole.CHAT) is built[-1]  # adopted by the successful pass
        assert p._fleet_work is None

    def test_final_pass_failure_drops_the_dead_swap(self, monkeypatch) -> None:
        class _ExplodingSwap(_FakeSwap):
            def start(self, launches: list, **_kw: object) -> None:
                self.running = False  # the failed restart tore the process down
                raise RuntimeError("respawn failed")

        monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: _ExplodingSwap())
        monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
        monkeypatch.setattr(
            planning_mod,
            "plan_all_launches",
            lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
                (_fake_launch(WorkerRole.CHAT),)
            ),
        )
        p = FleetProvider()
        p._swaps = {SwapGroup.CHAT: _FakeSwap()}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
        with pytest.raises(RuntimeError, match="respawn failed"):
            _run_work(p)
        assert p._swaps == {}  # the next call rebuilds instead of hitting a dead swap

    def test_a_failed_pass_drops_a_dead_group_so_the_next_use_rebuilds(self, monkeypatch) -> None:
        swap = _FakeSwap()
        swap.running = False
        p = FleetProvider()
        p._swaps = {SwapGroup.CHAT: swap}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}

        def _broken_plan(*, engines, roles=None, reading=None) -> list:
            raise RuntimeError("no devices")

        monkeypatch.setattr(planning_mod, "plan_all_launches", _broken_plan)
        with pytest.raises(RuntimeError, match="no devices"):
            _run_work(p)
        assert p._swaps == {}

    def test_planning_failure_keeps_a_live_swap(self, monkeypatch) -> None:
        swap = _FakeSwap()
        p = FleetProvider()
        p._swaps = {SwapGroup.CHAT: swap}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}

        def _broken_plan(*, engines, roles=None, reading=None) -> list:
            raise RuntimeError("no devices")

        monkeypatch.setattr(planning_mod, "plan_all_launches", _broken_plan)
        with pytest.raises(RuntimeError, match="no devices"):
            _run_work(p)
        assert p._swaps.get(WorkerRole.CHAT) is swap  # still running and serving the old config
        assert swap.shutdowns == 0

    def test_reload_clears_the_guard_when_done(self, monkeypatch) -> None:
        swap = _FakeSwap()
        p = FleetProvider()
        p._swaps = {SwapGroup.CHAT: swap}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
        monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
        monkeypatch.setattr(
            planning_mod,
            "plan_all_launches",
            lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(()),
        )
        _run_work(p)
        assert swap.shutdowns == 1  # nothing planned -> the running group stops
        assert p._fleet_work is None
        p.reload_role(WorkerRole.CHAT)  # guard released -> a new reload can dispatch

    def test_pass_noops_when_swap_already_gone(self, monkeypatch) -> None:
        # Nothing running and nothing planned: the pass replans (a resurrect
        # would start whatever the fresh plan holds), finds nothing, and the
        # guard is still released.
        monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
        monkeypatch.setattr(
            planning_mod,
            "plan_all_launches",
            lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(()),
        )
        p = FleetProvider()
        _run_work(p)
        assert p._fleet_work is None
        assert p._swaps == {}

    def test_reload_racing_shutdown_serializes_and_leaks_nothing(self, monkeypatch) -> None:
        order: list[str] = []
        gate = threading.Event()

        class _OrderedSwap(_FakeSwap):
            def shutdown(self) -> None:
                order.append("shutdown")
                super().shutdown()

        swap = _OrderedSwap()
        p = FleetProvider()
        p._swaps = {SwapGroup.CHAT: swap}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}

        reload_entered = threading.Event()

        def _slow_plan(*, engines, roles=None, reading=None) -> planning_mod.FleetPlan:
            reload_entered.set()
            gate.wait(5.0)
            return planning_mod.FleetPlan(())

        monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
        monkeypatch.setattr(prov_mod, "stop_engine", lambda _d: None)
        monkeypatch.setattr(planning_mod, "plan_all_launches", _slow_plan)
        with p._lock:
            p._writes_wanted += 1
            work = p._start_fleet_work()
        assert reload_entered.wait(5.0)  # the pass is the running fleet work
        latched = threading.Event()
        wait_on_work = work.wait

        def _wait_seen(timeout: float | None = None) -> bool:
            latched.set()
            return wait_on_work(timeout)

        monkeypatch.setattr(work, "wait", _wait_seen)
        shutter = threading.Thread(target=p._shutdown_swap)
        shutter.start()
        assert latched.wait(5.0)
        assert order == []  # shutdown waits on the in-flight pass
        gate.set()
        assert wait_on_work(5.0) is True
        shutter.join(timeout=5.0)
        assert not shutter.is_alive()
        # The pass's stop phase ran (nothing planned -> group stops); the terminal
        # shutdown then dropped refs, after the pass ended.
        assert order == ["shutdown"]
        assert p._swaps == {}  # the shutdown's state cleanup still landed


class TestWarmProgressTracking:
    """The chat-role warm path drives the WarmProgress tracker for launchers."""

    @staticmethod
    def _patch_registry(monkeypatch, registry: MagicMock) -> None:
        # ModelRegistry is imported at the fleet module top, so patch it there.
        monkeypatch.setattr(prov_mod, "ModelRegistry", lambda _dir: registry)

    def test_prewarm_reads_shards_and_reports_full_byte_progress(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        from lilbee.providers.warm_progress import WarmPhase

        shard_a = tmp_path / "model-00001.gguf"
        shard_b = tmp_path / "model-00002.gguf"
        shard_a.write_bytes(b"a" * 4096)
        shard_b.write_bytes(b"b" * 2048)
        registry = MagicMock()
        registry.shard_paths.return_value = [shard_a, shard_b]
        self._patch_registry(monkeypatch, registry)
        monkeypatch.setattr(cfg, "chat_model", "repo/model-00001.gguf")

        p = _provider_with_clients({WorkerRole.CHAT: [_fake_client()]})
        _lease = WarmLease()
        p._warm_tracker.begin(_lease, "repo/model-00001.gguf")
        p._prewarm_chat_weights()

        snap = p._warm_tracker.snapshot()
        assert snap.phase is WarmPhase.READING_WEIGHTS
        assert snap.bytes_done == 4096 + 2048
        assert snap.bytes_total == 4096 + 2048
        assert snap.detail == "shard 2/2"  # multi-shard detail string

    def test_prewarm_single_shard_omits_detail(self, monkeypatch, tmp_path: Path) -> None:
        from lilbee.providers.warm_progress import WarmPhase

        shard = tmp_path / "solo.gguf"
        shard.write_bytes(b"x" * 1024)
        registry = MagicMock()
        registry.shard_paths.return_value = [shard]
        self._patch_registry(monkeypatch, registry)
        monkeypatch.setattr(cfg, "chat_model", "repo/solo.gguf")

        p = _provider_with_clients({WorkerRole.CHAT: [_fake_client()]})
        _lease = WarmLease()
        p._warm_tracker.begin(_lease, "repo/solo.gguf")
        p._prewarm_chat_weights()
        snap = p._warm_tracker.snapshot()
        assert snap.phase is WarmPhase.READING_WEIGHTS
        assert snap.bytes_done == 1024
        assert snap.detail is None  # single shard: no "shard N/M" label

    def test_prewarm_skips_unresolvable_ref(self, monkeypatch) -> None:
        from lilbee.providers.warm_progress import WarmPhase

        registry = MagicMock()
        registry.shard_paths.side_effect = KeyError("not registered")
        self._patch_registry(monkeypatch, registry)
        p = _provider_with_clients({WorkerRole.CHAT: [_fake_client()]})
        _lease = WarmLease()
        p._warm_tracker.begin(_lease, "ghost/model.gguf")
        p._prewarm_chat_weights()
        # Returned before the read phase: the tracker stays at STARTING.
        assert p._warm_tracker.snapshot().phase is WarmPhase.STARTING

    def test_prewarm_skips_when_shards_are_empty(self, monkeypatch) -> None:
        from lilbee.providers.warm_progress import WarmPhase

        registry = MagicMock()
        registry.shard_paths.return_value = []  # nothing to size -> total 0
        self._patch_registry(monkeypatch, registry)
        p = _provider_with_clients({WorkerRole.CHAT: [_fake_client()]})
        _lease = WarmLease()
        p._warm_tracker.begin(_lease, "repo/m.gguf")
        p._prewarm_chat_weights()
        assert p._warm_tracker.snapshot().phase is WarmPhase.STARTING

    def test_prewarm_tolerates_an_unreadable_shard_mid_read(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        from lilbee.providers.warm_progress import WarmPhase

        good = tmp_path / "good.gguf"
        good.write_bytes(b"a" * 2048)
        # A directory stats fine (so sizing succeeds) but open('rb') raises
        # IsADirectoryError (an OSError), exercising the inner read guard.
        unreadable = tmp_path / "broken.gguf"
        unreadable.mkdir()
        registry = MagicMock()
        registry.shard_paths.return_value = [good, unreadable]
        self._patch_registry(monkeypatch, registry)
        monkeypatch.setattr(cfg, "chat_model", "repo/m.gguf")

        p = _provider_with_clients({WorkerRole.CHAT: [_fake_client()]})
        _lease = WarmLease()
        p._warm_tracker.begin(_lease, "repo/m.gguf")
        p._prewarm_chat_weights()  # must not raise
        snap = p._warm_tracker.snapshot()
        assert snap.phase is WarmPhase.READING_WEIGHTS
        assert snap.bytes_done == 2048  # only the readable shard counted

    def test_preload_marks_chat_ready_when_a_warm_request_returns(self, monkeypatch) -> None:
        from lilbee.providers.warm_progress import WarmPhase

        p = _provider_with_clients({WorkerRole.CHAT: [_fake_client()]})
        monkeypatch.setattr(p, "_prewarm_chat_weights", lambda: None)
        monkeypatch.setattr(cfg, "chat_model", "repo/m.gguf")
        p._preload_roles()  # the fake client's warm request returns -> ready
        assert p._warm_tracker.snapshot().phase is WarmPhase.READY

    def test_preload_marks_chat_failed_when_every_warm_request_raises(self, monkeypatch) -> None:
        from lilbee.providers.warm_progress import WarmPhase

        client = _fake_client()
        client.chat_abortable.side_effect = RuntimeError("engine never came up")
        p = _provider_with_clients({WorkerRole.CHAT: [client]})
        monkeypatch.setattr(p, "_prewarm_chat_weights", lambda: None)
        monkeypatch.setattr(cfg, "chat_model", "repo/m.gguf")
        p._preload_roles()
        snap = p._warm_tracker.snapshot()
        assert snap.phase is WarmPhase.ERROR
        assert snap.error

    def test_warm_progress_snapshot_exposed(self, monkeypatch) -> None:
        from lilbee.providers.warm_progress import WarmPhase

        p = _provider_with_clients({WorkerRole.CHAT: [_fake_client()]})
        assert p.warm_progress() is None  # nothing warming yet
        p._warm_tracker.begin(WarmLease(), "repo/m.gguf")
        p._warm_tracker.ready()
        assert p.warm_progress().phase is WarmPhase.READY


def test_require_clients_reprobes_dead_swap(monkeypatch) -> None:
    """Empty pool + dead swap triggers a one-shot rebuild; clients are returned after."""
    from unittest import mock

    p = FleetProvider()
    p._clients = {}
    dead = mock.Mock()
    dead.is_live.return_value = False
    p._swaps = {SwapGroup.CHAT: dead}
    p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
    rebuilt = {"called": False}

    def fake_rebuild(role: WorkerRole) -> None:
        rebuilt["called"] = True
        p._clients = {WorkerRole.CHAT: [_fake_client()]}

    monkeypatch.setattr(p, "_rebuild_role", fake_rebuild, raising=False)
    clients = p._require_clients(WorkerRole.CHAT)
    assert rebuilt["called"] is True
    assert len(clients) == 1


def test_require_clients_no_reprobe_when_swap_none(monkeypatch, engine_installed: Path) -> None:
    """Empty pool + no swap at all (unconfigured role) still raises, no rebuild."""
    from lilbee.providers.base import ProviderError

    rebuilt = {"called": False}

    def fake_rebuild(role: WorkerRole) -> None:
        rebuilt["called"] = True

    p = FleetProvider()
    p._swaps = {}
    p._clients = {}
    monkeypatch.setattr(p, "_rebuild_role", fake_rebuild, raising=False)
    with pytest.raises(ProviderError, match="No chat model server is running"):
        p._require_clients(WorkerRole.CHAT)
    assert rebuilt["called"] is False


def test_require_clients_runs_the_ladder_once_when_no_model_is_configured(
    monkeypatch, engine_installed: Path
) -> None:
    """A fleet that never started has no teardown to race, so the ladder runs once."""
    from lilbee.providers.base import ProviderError

    p = FleetProvider()
    calls: list[int] = []

    def no_fleet(roles: object) -> bool:
        calls.append(1)
        return False

    monkeypatch.setattr(p, "_ensure_fleet", no_fleet)
    with pytest.raises(ProviderError):
        p._require_clients(WorkerRole.CHAT)
    assert calls == [1]


def test_require_clients_names_the_unusable_window_refusal(monkeypatch) -> None:
    """A chat request against a refused launch fails with the plan's reason (the
    numbers and the remedy), not the generic 'no server is running' line. The
    kind is BAD_REQUEST so the HTTP surfaces return the reason in a 4xx body
    instead of swallowing it into a generic 500."""
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    p = FleetProvider()
    reason = "The chat model org/m.gguf leaves room for only a 512-token context"
    monkeypatch.setattr(p, "_ensure_fleet", lambda *_a, **_k: True)
    p._refused_roles = {WorkerRole.CHAT: reason}
    with pytest.raises(ProviderError, match="512-token context") as excinfo:
        p._require_clients(WorkerRole.CHAT)
    assert excinfo.value.kind is ProviderErrorKind.BAD_REQUEST


def test_require_clients_no_reprobe_when_swap_live(monkeypatch, engine_installed: Path) -> None:
    """Empty pool + live swap (real misconfiguration) still raises, no rebuild."""
    from unittest import mock

    from lilbee.providers.base import ProviderError

    rebuilt = {"called": False}

    def fake_rebuild(role: WorkerRole) -> None:
        rebuilt["called"] = True

    p = FleetProvider()
    live = mock.Mock()
    live.is_live.return_value = True
    p._swaps = {SwapGroup.CHAT: live}
    p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
    p._clients = {}
    monkeypatch.setattr(p, "_rebuild_role", fake_rebuild, raising=False)
    with pytest.raises(ProviderError, match="No chat model server is running"):
        p._require_clients(WorkerRole.CHAT)
    assert rebuilt["called"] is False


def test_rebuild_role_restarts_only_that_role(monkeypatch) -> None:
    """A dead group's rebuild replaces just that role's swap; the live one stays."""
    fresh = _FakeSwap()
    monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: fresh)
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
    monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
    chat_launch, embed_launch = _fake_launch(WorkerRole.CHAT), _fake_launch(WorkerRole.EMBED)
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (chat_launch, embed_launch)
        ),
    )
    p = FleetProvider()
    monkeypatch.setattr(p, "_preload_roles", lambda roles=None: None)
    dead, live = _FakeSwap(), _FakeSwap()
    p._swaps = {WorkerRole.EMBED: dead, WorkerRole.CHAT: live}
    # The running launches match the plan, so nothing restarts on its own; the
    # force set is what replaces the dead embed group.
    p._launches = {
        WorkerRole.EMBED: (embed_launch,),
        WorkerRole.CHAT: (chat_launch,),
    }
    p._rebuild_role(WorkerRole.EMBED)
    assert dead.shutdowns == 1  # the dead group was torn down...
    assert p._swaps[WorkerRole.EMBED] is fresh  # ...and replaced from the fresh plan
    assert p._swaps[WorkerRole.CHAT] is live  # the healthy group was never touched
    assert live.shutdowns == 0


def test_co_tenant_roles_share_one_swap_process(monkeypatch, tmp_path: Path) -> None:
    """Chat and vision must land in the same llama-swap process; only a shared process
    can evict one to load the other. Separate processes would hold both resident."""
    groups: list[SwapGroup] = []

    def _factory(_d: object, group: SwapGroup) -> _FakeSwap:
        groups.append(group)
        return _FakeSwap()

    chat, vision = _fake_launch(WorkerRole.CHAT), _fake_launch(WorkerRole.VISION)
    embed = _fake_launch(WorkerRole.EMBED)
    import tempfile

    monkeypatch.setattr(prov_mod, "SwapManager", _factory)
    monkeypatch.setattr(
        prov_mod,
        "machine_engine_dir",
        lambda: Path(tempfile.mkdtemp(prefix="lilbee-slot-", dir=tmp_path)),
    )
    monkeypatch.setattr(prov_mod, "engine_pin", lambda: "test-pin")
    monkeypatch.setattr(prov_mod, "engine_readiness", lambda _s, *, now: EngineReadiness.READY)
    monkeypatch.setattr(prov_mod, "stop_engine", lambda _d: None)
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
    monkeypatch.setattr(planning_mod, "capture_plan_probe", lambda engine: {})
    monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (chat, vision, embed),
            swap_classes=(frozenset({WorkerRole.CHAT}), frozenset({WorkerRole.VISION})),
        ),
    )

    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True

    assert sorted(groups) == sorted([SwapGroup.CO_TENANT, SwapGroup.EMBED])
    assert p._role_group[WorkerRole.CHAT] is SwapGroup.CO_TENANT
    assert p._role_group[WorkerRole.VISION] is SwapGroup.CO_TENANT
    assert p._role_group[WorkerRole.EMBED] is SwapGroup.EMBED
    # Both roles keep their own client pool even though they share a process.
    assert len(p._clients[WorkerRole.CHAT]) == 1
    assert len(p._clients[WorkerRole.VISION]) == 1
    # The shared group's launches are filtered down to the role's own replicas.
    assert p._role_launches(WorkerRole.VISION) == (vision,)


def test_ensure_fleet_partial_failure_tears_down_started_groups(monkeypatch) -> None:
    """A later group failing to start must stop the groups already started, so a
    half-built fleet never leaks past the failure."""
    built: list[_FakeSwap] = []

    class _SecondExplodes(_FakeSwap):
        def start(self, launches: list, **_kw: object) -> None:
            if len(built) > 1:
                raise RuntimeError("second group failed")
            super().start(launches)

    def _factory(_d: object, _g: object) -> _FakeSwap:
        built.append(_SecondExplodes())
        return built[-1]

    monkeypatch.setattr(prov_mod, "SwapManager", _factory)
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
    monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (_fake_launch(WorkerRole.CHAT), _fake_launch(WorkerRole.EMBED))
        ),
    )
    p = FleetProvider()
    with pytest.raises(RuntimeError, match="second group failed"):
        p._ensure_fleet(list(WorkerRole))
    assert built[0].shutdowns == 1  # the group that did start was torn down
    assert p._swaps == {}


def test_a_failed_end_of_work_drops_only_dead_groups() -> None:
    p = FleetProvider()
    dead, live = _FakeSwap(), _FakeSwap()
    dead.running = False
    p._swaps = {WorkerRole.EMBED: dead, WorkerRole.CHAT: live}
    p._end_fleet_work(RuntimeError("step failed"))
    assert set(p._swaps) == {WorkerRole.CHAT}  # the live group is untouched


def test_replan_fleet_dispatches_the_diff_reload(monkeypatch) -> None:
    passes: list[bool] = []
    p = FleetProvider()
    p._swaps = {SwapGroup.CHAT: _FakeSwap()}
    p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
    monkeypatch.setattr(p, "_reload_pass", lambda force=frozenset(): passes.append(True))
    p.replan_fleet(wait=True)
    assert passes == [True]


def test_reload_pass_refuses_after_terminal_shutdown(monkeypatch) -> None:
    """A reload queued behind a terminal shutdown must not resurrect the fleet."""
    plans: list[int] = []
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: plans.append(1) or [],
    )
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: None)
    p = FleetProvider()
    p._shut_down = True
    p._reload_pass(force=frozenset((WorkerRole.CHAT,)))
    assert plans == []  # returned before planning; nothing can spawn


class TestPlanProbeLifecycle:
    """The provider owns the plan snapshot: captured on clean-box builds only."""

    def _wire(self, monkeypatch, tmp_path: Path, order: list[str]) -> None:
        import tempfile

        monkeypatch.setattr(prov_mod, "SwapManager", lambda _d, _g: _FakeSwap())
        monkeypatch.setattr(
            prov_mod,
            "machine_engine_dir",
            lambda: Path(tempfile.mkdtemp(prefix="lilbee-slot-", dir=tmp_path)),
        )
        monkeypatch.setattr(prov_mod, "engine_pin", lambda: "test-pin")
        monkeypatch.setattr(prov_mod, "engine_readiness", lambda _s, *, now: EngineReadiness.READY)
        monkeypatch.setattr(prov_mod, "stop_engine", lambda _d: None)
        monkeypatch.setattr(prov_mod, "reap_stale", lambda _d, **_kw: order.append("reap"))
        monkeypatch.setattr(
            planning_mod, "capture_plan_probe", lambda engine: order.append("capture") or {}
        )
        monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
        monkeypatch.setattr(
            planning_mod,
            "plan_all_launches",
            lambda *, engines, roles=None, reading=None: (
                order.append("plan") or planning_mod.FleetPlan((_fake_launch(WorkerRole.CHAT),))
            ),
        )

    def test_first_build_snapshots_after_reaping(self, monkeypatch, tmp_path: Path) -> None:
        # Capture must follow the reap (a dead owner's servers still hold VRAM
        # before it) and precede planning (the plan sizes against the snapshot).
        order: list[str] = []
        self._wire(monkeypatch, tmp_path, order)
        FleetProvider()._ensure_fleet(list(WorkerRole))
        # The clean-box snapshot and the sizing plan it feeds still follow the reap;
        # a placeable-set plan (total-VRAM, reap-independent) may precede it.
        assert order[-3:] == ["reap", "capture", "plan"]
        assert "capture" not in order[: order.index("reap")]

    def test_reload_with_a_loaded_fleet_reuses_the_snapshot(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        # THE #474 follow-up regression guard: re-planning while our own fleet
        # holds VRAM must not re-probe (which would shrink ctx/slots and diff
        # every launch); the boot snapshot stays the sizing basis.
        order: list[str] = []
        self._wire(monkeypatch, tmp_path, order)
        p = FleetProvider()
        monkeypatch.setattr(p, "_preload_roles", lambda roles=None: None)
        p._swaps = {SwapGroup.CHAT: _FakeSwap()}
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
        p._reload_pass()
        assert "capture" not in order
        assert "plan" in order

    def test_resurrect_reload_recaptures_the_clean_box(self, monkeypatch, tmp_path: Path) -> None:
        order: list[str] = []
        self._wire(monkeypatch, tmp_path, order)
        p = FleetProvider()
        monkeypatch.setattr(p, "_preload_roles", lambda roles=None: None)
        p._reload_pass(force=frozenset((WorkerRole.CHAT,)))  # nothing running
        assert order.index("capture") < order.index("plan")

    def test_full_teardown_clears_the_snapshot(self, monkeypatch) -> None:
        cleared: list[bool] = []
        monkeypatch.setattr(planning_mod, "clear_plan_probe", lambda: cleared.append(True))
        FleetProvider()._drop_swap_refs()
        assert cleared == [True]


class TestWarmFailureIsSurfaced:
    """A model that cannot load must not fail silently at debug level."""

    def test_warm_failure_logs_the_underlying_error_at_warning(self, caplog) -> None:
        p = FleetProvider()
        client = _fake_client()
        client.chat_abortable.side_effect = RuntimeError("unknown model architecture: qwen35moe")

        with caplog.at_level(logging.WARNING, logger="lilbee.providers.fleet.provider"):
            warmed = p._warm_role_clients(WorkerRole.CHAT, [client])

        assert warmed is False
        assert "unknown model architecture: qwen35moe" in caplog.text
        assert "chat" in caplog.text

    def test_warm_cut_off_by_shutdown_logs_nothing(self, caplog) -> None:
        """Shutdown closes the client under the warm request; the model did not fail."""
        from lilbee.runtime.cancellation import TaskCancelledError

        p = FleetProvider()
        p._shut_down = True
        client = _fake_client()
        client.chat_abortable.side_effect = TaskCancelledError
        with caplog.at_level(logging.WARNING, logger="lilbee.providers.fleet.provider"):
            assert p._warm_role_clients(WorkerRole.CHAT, [client]) is False
        assert caplog.text == ""
        assert WorkerRole.CHAT not in p._warm_errors

    def test_successful_warm_logs_nothing(self, caplog) -> None:
        p = FleetProvider()
        with caplog.at_level(logging.WARNING, logger="lilbee.providers.fleet.provider"):
            assert p._warm_role_clients(WorkerRole.EMBED, [_fake_client()]) is True
        assert caplog.text == ""


class TestChatLoadFailureMessage:
    """The launcher and the TUI must see the engine's real reason, not a generic one."""

    def test_failure_message_carries_the_engine_error(self) -> None:
        p = FleetProvider()
        p._warm_errors[WorkerRole.CHAT] = ProviderError("unknown model architecture: qwen35moe")
        assert "unknown model architecture: qwen35moe" in str(p._chat_load_failure())

    def test_failure_message_falls_back_when_the_engine_said_nothing(self) -> None:
        assert "did not finish loading" in str(FleetProvider()._chat_load_failure())


class TestWarmErrorsClearedOnTeardown:
    def test_dropping_the_fleet_forgets_its_load_failures(self) -> None:
        # The errors describe servers that no longer exist; a rebuilt fleet must not
        # inherit them.
        p = FleetProvider()
        p._warm_errors[WorkerRole.CHAT] = ProviderError("unknown model architecture: qwen35moe")
        p._drop_swap_refs()
        assert p._warm_errors == {}
        assert "did not finish loading" in str(p._chat_load_failure())


class TestLaunchStateRoundTrip:
    def test_round_trips_every_field(self) -> None:
        launch = InstanceLaunch(
            role=WorkerRole.RERANK,
            argv=["/bin/llama-server", "--flag"],
            env_overrides={"CUDA_VISIBLE_DEVICES": "1"},
            model="o/r-GGUF/r.gguf",
            token_cap=512,
            weights_bytes=123,
            slots=2,
            ctx=4096,
            replica=1,
            rerank_mode=RerankMode.LLM,
            est_vram_bytes=7 * 1024**3,
            est_vram_by_device={"CUDA0": 4 * 1024**3, "CUDA1": 3 * 1024**3},
        )
        rebuilt = InstanceLaunch.from_state(launch.to_state())
        assert rebuilt == launch

    def test_a_state_file_written_before_the_estimate_existed_still_loads(self) -> None:
        # Every field carries a default on the way in, so an engine recorded by an
        # older lilbee is readable rather than a hard failure on upgrade.
        payload = {
            "role": "chat",
            "argv": ["/bin/llama-server"],
            "model": "o/c-GGUF/c.gguf",
        }
        rebuilt = InstanceLaunch.from_state(payload)
        assert rebuilt.est_vram_bytes == 0
        assert rebuilt.est_vram_by_device == {}


# ── The engine acquisition ladder ───────────────────────────────────


def _engine_state_file(
    engine_dir: Path,
    group: str,
    *,
    pin: str,
    model: str,
    role: str,
    ctx: int = 0,
    slots: int = 1,
    argv: tuple[str, ...] = ("/bin/llama-server",),
    env: dict[str, str] | None = None,
    key: str | None = "test-engine-key",
) -> Path:
    """A live engine's state record as another process would have written it."""
    import json

    from lilbee.providers.fleet import swap_manager as sm

    engine_dir.mkdir(parents=True, exist_ok=True)
    path = engine_dir / sm._state_filename(999_999, group)
    path.write_text(
        json.dumps(
            {
                "pid": 999_998,
                "member_ports": [4000],
                "proxy_port": 4100,
                "launches": [
                    {
                        "role": role,
                        "argv": list(argv),
                        "env_overrides": env or {},
                        "model": model,
                        "ctx": ctx,
                        "slots": slots,
                    }
                ],
                "engine_pin": pin,
                "api_key": key,
            }
        )
    )
    return path


class _BindableSwap(_FakeSwap):
    """A fake swap that can also bind to an existing engine record."""

    def __init__(self) -> None:
        super().__init__()
        self.binds: list[object] = []
        self.bind_result = True
        self.bound = False

    def bind(self, state) -> bool:
        self.binds.append(state)
        if self.bind_result:
            self.bound = True
        return self.bind_result


def _install_ladder(
    monkeypatch,
    tmp_path: Path,
    *,
    launches: list,
    swap: _BindableSwap | None = None,
    pin: str = "pin-a",
):
    """Point the ladder at a tmp machine dir with controllable fakes."""
    swap = swap or _BindableSwap()
    machine = tmp_path / "machine-slot"
    built_dirs: list[Path] = []

    def _swap_factory(data_dir, _group):
        built_dirs.append(Path(data_dir))
        return swap

    monkeypatch.setattr(prov_mod, "SwapManager", _swap_factory)
    monkeypatch.setattr(prov_mod, "machine_engine_dir", lambda: machine)
    monkeypatch.setattr(prov_mod, "engine_pin", lambda: pin)
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _data_dir, **_kw: None)
    monkeypatch.setattr(prov_mod, "stop_engine", lambda _data_dir: None)
    monkeypatch.setattr(prov_mod, "kill_engine", lambda _data_dir: None)
    monkeypatch.setattr(prov_mod, "engine_readiness", lambda _s, *, now: EngineReadiness.READY)
    monkeypatch.setattr(planning_mod, "capture_plan_probe", lambda engine: {})
    # Everything the test configures is placeable and buildable unless overridden.
    monkeypatch.setattr(planning_mod, "placeable_total_vram", lambda engine: 0)
    monkeypatch.setattr(
        planning_mod, "role_model_placeable", lambda _role, _ref, _vram, *, engine: True
    )
    monkeypatch.setattr(prov_mod, "_can_build_engine", lambda _wanted, engine: True)
    monkeypatch.setattr(
        prov_mod, "LlamaServerClient", lambda _endpoint, _model, **_kw: _fake_client()
    )
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(tuple(launches)),
    )
    return swap, machine, built_dirs


def _chat_launch() -> InstanceLaunch:
    return InstanceLaunch(
        role=WorkerRole.CHAT, argv=["/bin/llama-server"], env_overrides={}, model="m-chat"
    )


def test_ladder_never_kills_a_live_engine_on_a_probe_failure(monkeypatch, tmp_path: Path) -> None:
    """A busy engine whose proxy probe transiently fails must survive.

    Membership (a live user lock), not the HTTP health probe, decides whether an
    engine may be replaced. With every probe failing (fd exhaustion, host thrash)
    but a live user present, the ladder must not reap or stop the engine; it
    overflows to the private dir instead.
    """
    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    stopped: list[Path] = []
    reaped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(prov_mod, "reap_stale", lambda d, **_k: reaped.append(Path(d)))
    monkeypatch.setattr(prov_mod, "engine_readiness", lambda _s, *, now: None)  # every probe fails
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    from lilbee.runtime.engine_lock import hold_user_lock

    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    holder = hold_user_lock(machine, pid=999_888)  # the engine is in live use
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    assert machine not in stopped and machine not in reaped  # the live engine is untouched
    holder.release_and_check_last()


def test_ladder_leaves_a_warm_engine_it_cannot_replace(monkeypatch, tmp_path: Path) -> None:
    """A process that can serve nothing must not stop an engine left warm.

    keep_engine_warm leaves the machine engine running with no live users. A
    process whose models are all unplaceable (or whose binary is missing) would
    otherwise stop that warm engine and then spawn nothing.
    """
    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[])
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(
        prov_mod,
        "_placeable_demand",
        lambda engine, engines, roles: prov_mod._EngineDemand(set(), 0, {}, {}),
    )  # nothing placeable
    monkeypatch.setattr(prov_mod, "_can_build_engine", lambda _wanted, engine: False)
    _engine_state_file(machine, "chat", pin="pin-a", model="m-warm", role="chat")
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is False  # serves nothing...
    assert stopped == []  # ...but never stops the warm engine


def test_ladder_binds_when_a_configured_role_is_unplaceable(monkeypatch, tmp_path: Path) -> None:
    """A configured-but-unplaceable role must not keep the engine restarting.

    The engine serves the installed chat model; embed is configured but not
    installed, so a fresh plan omits it. wanted must reflect that placeable set
    so bind matches and the engine is never stopped and rebuilt (the storm).
    """
    swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(
        prov_mod,
        "_configured_model_for",
        lambda role: {"chat": "m-chat", "embed": "m-embed-missing"}.get(role.value, ""),
    )
    # embed's model is not installed, so the planner would drop it; chat is fine.
    monkeypatch.setattr(
        planning_mod,
        "role_model_placeable",
        lambda role, _ref, _vram, *, engine: role is WorkerRole.CHAT,
    )
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    assert len(swap.binds) == 1  # bound to the running engine...
    assert swap.started == [] and stopped == []  # ...never stopped or rebuilt


def test_ladder_binds_to_a_matching_machine_engine(monkeypatch, tmp_path: Path) -> None:
    swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    assert len(swap.binds) == 1
    assert swap.started == []  # bound, never built
    # Binding must take membership too, or a peer's clean exit stops the engine
    # this process is actively using -- the multi-process bug the ladder exists
    # to prevent. Only the build path asserted this before.
    assert list((machine / "engine-users").glob("*.lock"))


def test_a_bind_gives_the_clients_the_key_of_the_shared_engine(monkeypatch, tmp_path: Path) -> None:
    """Two processes of one version use one engine: the second sends the key of the first."""

    class _Swap(_BindableSwap):
        def bind(self, state) -> bool:
            self.api_key = "key-of-the-peer"
            return super().bind(state)

    swap, machine, _built = _install_ladder(
        monkeypatch, tmp_path, launches=[_chat_launch()], swap=_Swap()
    )
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    keys: list[object] = []

    def _client(_endpoint, _model, **given):
        keys.append(given["api_key"])
        return _fake_client()

    monkeypatch.setattr(prov_mod, "LlamaServerClient", _client)
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    assert FleetProvider()._ensure_fleet(list(WorkerRole)) is True
    assert swap.started == []
    assert set(keys) == {"key-of-the-peer"}


def test_a_start_looks_for_an_unused_older_engine_in_both_folders(
    monkeypatch, tmp_path: Path
) -> None:
    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    looked: list[tuple[Path, object]] = []
    monkeypatch.setattr(
        prov_mod, "_stop_unused_older_engine", lambda folder, own: looked.append((folder, own))
    )
    provider = FleetProvider()
    provider._take_user_lock(machine)
    own = provider._own_hold(machine)
    assert own is not None
    provider._acquire_engine(tmp_path / "root")
    assert looked == [(machine, own), (prov_mod.private_engine_dir(tmp_path / "root"), None)]


@pytest.mark.parametrize("in_use", [False, True], ids=["unused", "in-use"])
def test_after_an_upgrade_a_start_replaces_only_an_unused_engine_without_a_key(
    monkeypatch, tmp_path: Path, in_use: bool
) -> None:
    """The older engine is stopped when nobody uses it; else it stays and a private one starts."""
    from lilbee.runtime.engine_lock import hold_user_lock

    root = tmp_path / "root"
    monkeypatch.setattr(cfg, "data_root", root)
    swap, machine, built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    record = _engine_state_file(machine, "chat", pin="older", model="m-chat", role="chat", key=None)
    stopped: list[Path] = []

    def _stop(folder: Path) -> None:
        stopped.append(folder)
        record.unlink()

    monkeypatch.setattr(prov_mod, "stop_engine", _stop)
    peer = hold_user_lock(machine, pid=999_997) if in_use else None
    try:
        assert FleetProvider()._ensure_fleet([WorkerRole.CHAT]) is True
    finally:
        if peer is not None:
            peer.release_and_check_last()
    assert stopped == ([] if in_use else [machine])
    assert record.exists() is in_use
    assert built == [prov_mod.private_engine_dir(root) if in_use else machine]
    assert len(swap.started) == 1
    assert swap.binds == []


def test_a_bind_makes_sure_a_reaper_watches_the_engine(
    monkeypatch, tmp_path: Path, reaper_ensures: list[Path]
) -> None:
    """A reaper that died is replaced by the next user that binds."""
    swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")

    assert FleetProvider()._ensure_fleet(list(WorkerRole)) is True

    assert len(swap.binds) == 1
    assert reaper_ensures == [machine]


def test_a_bind_to_a_kept_warm_engine_makes_sure_a_reaper_watches_it(
    monkeypatch, tmp_path: Path, reaper_ensures: list[Path]
) -> None:
    """The reaper unloads a kept-warm engine's weights once its last user leaves."""
    from lilbee.runtime.engine_lock import request_keep_warm

    swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    request_keep_warm(machine, tmp_path / "other-install", 5)

    assert FleetProvider()._ensure_fleet(list(WorkerRole)) is True

    assert len(swap.binds) == 1
    assert reaper_ensures == [machine]


def test_a_bind_without_kernel_locks_starts_no_reaper(
    monkeypatch, tmp_path: Path, reaper_ensures: list[Path]
) -> None:
    """Without kernel locks no user is counted, so a reaper would stop an engine in use."""
    monkeypatch.setattr(prov_mod, "kernel_arbitrates_locks", lambda _d: False)

    prov_mod._watch_bound_engine(tmp_path)

    assert reaper_ensures == []


def test_a_bind_reports_a_reaper_that_does_not_start(
    monkeypatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(prov_mod, "ensure_engine_reaper", lambda _d: False)
    with caplog.at_level(logging.WARNING, logger=prov_mod.__name__):
        prov_mod._watch_bound_engine(tmp_path)
    assert "No reaper watches the engine" in caplog.text


def test_ladder_builds_into_the_machine_dir_when_slot_is_empty(monkeypatch, tmp_path: Path) -> None:
    swap, machine, built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    assert swap.started  # built
    assert built and built[0] == machine  # into the machine slot
    users = list((machine / "engine-users").glob("*.lock"))
    assert len(users) == 1  # holding membership


def test_the_membership_exists_before_the_engine_starts(monkeypatch, tmp_path: Path) -> None:
    """An exit during the start finds this engine's hold and its in-progress mark."""
    from lilbee.runtime.engine_lock import live_users_exist

    swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    p = FleetProvider()
    seen: list[tuple[bool, bool, bool]] = []

    def _look_during_start(launches: list, **_kwargs: object) -> None:
        seen.append(
            (machine in p._engine_holds, live_users_exist(machine), machine in p._starting_dirs)
        )

    monkeypatch.setattr(swap, "start", _look_during_start)
    assert p._ensure_fleet(list(WorkerRole)) is True

    assert seen == [(True, True, True)]


def test_a_shutdown_during_a_stuck_start_stops_its_engine_without_waiting(
    monkeypatch, tmp_path: Path
) -> None:
    """The start fails once its engine is stopped, so the exit waits on neither work nor lock."""
    from lilbee.providers.base import ProviderError
    from lilbee.runtime.engine_lock import live_users_exist

    work_wait_s = 3.0
    monkeypatch.setattr(prov_mod, "_SHUTDOWN_WORK_WAIT_S", work_wait_s)
    swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    started = threading.Event()
    engine_gone = threading.Event()
    stopped: list[Path] = []

    def _stop(engine_dir: Path) -> None:
        stopped.append(Path(engine_dir))
        engine_gone.set()

    def _start_until_the_engine_exits(launches: list, **_kwargs: object) -> None:
        started.set()
        engine_gone.wait(30)
        raise ProviderError("The local model engine exited before it was ready.")

    monkeypatch.setattr(prov_mod, "kill_engine", _stop)
    monkeypatch.setattr(swap, "start", _start_until_the_engine_exits)
    p = FleetProvider()
    outcome: list[BaseException] = []

    def _build() -> None:
        try:
            p._ensure_fleet(list(WorkerRole), bounded=False)
        except ProviderError as exc:
            outcome.append(exc)

    builder = threading.Thread(target=_build, daemon=True)
    builder.start()
    assert started.wait(5)

    begin = time.monotonic()
    p.shutdown()
    elapsed = time.monotonic() - begin
    builder.join(5)

    assert elapsed < work_wait_s, f"shutdown took {elapsed:.2f} s with a start stuck"
    # The shutdown kills what the start had recorded; the cancelled start kills what came after.
    assert stopped == [machine, machine]
    assert [str(exc) for exc in outcome] == ["The local model engine exited before it was ready."]
    assert not live_users_exist(machine)


def test_a_start_that_serves_nothing_leaves_no_membership(monkeypatch, tmp_path: Path) -> None:
    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[])
    p = FleetProvider()

    assert p._ensure_fleet(list(WorkerRole)) is False

    assert p._engine_holds == {}
    assert not list((machine / "engine-users").glob("*.lock"))


def test_a_failed_start_leaves_no_membership(monkeypatch, tmp_path: Path) -> None:
    from lilbee.providers.base import ProviderError
    from lilbee.runtime.engine_lock import live_users_exist

    swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    # A reference keeps the hold alive, so only a release frees the lock, not collection.
    held: list[object] = []

    def _fail(launches: list, **_kwargs: object) -> None:
        held.append(p._engine_holds[machine])
        raise ProviderError("engine did not come up")

    monkeypatch.setattr(swap, "start", _fail)
    p = FleetProvider()

    with pytest.raises(ProviderError, match="engine did not come up"):
        p._ensure_fleet(list(WorkerRole))

    assert len(held) == 1
    assert p._engine_holds == {}
    assert not live_users_exist(machine)


def test_a_shutdown_during_a_start_stuck_before_spawn_waits_only_for_the_work(
    monkeypatch, tmp_path: Path
) -> None:
    """A pending start keeps its hold, so the exit never waits on the build lock it holds."""
    from lilbee.runtime.engine_lock import EngineUser, live_users

    work_wait_s = 1.0
    monkeypatch.setattr(prov_mod, "_SHUTDOWN_WORK_WAIT_S", work_wait_s)
    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    killed: list[Path] = []
    monkeypatch.setattr(prov_mod, "kill_engine", lambda d: killed.append(Path(d)))
    entered = threading.Event()
    release = threading.Event()

    def _stuck_then_spawned(self: FleetProvider, data_dir: Path) -> bool:
        entered.set()
        release.wait(30)
        return True

    monkeypatch.setattr(FleetProvider, "_plan_and_spawn", _stuck_then_spawned)
    p = FleetProvider()
    outcome: list[object] = []
    builder = threading.Thread(
        target=lambda: outcome.append(p._ensure_fleet(list(WorkerRole), bounded=False))
    )
    builder.daemon = True
    builder.start()
    assert entered.wait(5)
    limits: list[float] = []
    monkeypatch.setattr(DaemonCall, "wait", recording_limits(DaemonCall.wait, limits))

    p.shutdown()
    assert limits == [work_wait_s]
    assert builder.is_alive() and not outcome, "shutdown waited for the stuck start"
    # The hold stays with the start until it returns.
    assert machine in p._engine_holds
    assert live_users(machine) == {EngineUser.LEAVING_INSTANCE}
    # A reference keeps the hold alive, so only a release deletes its file.
    hold = p._engine_holds[machine]

    release.set()
    builder.join(5)
    assert outcome == [False]
    # The shutdown kills what the start had recorded; the cancelled start kills what came after.
    assert killed == [machine, machine]
    assert p._engine_holds == {}
    assert not hold.path.exists()
    assert not live_users(machine)


def test_a_shutdown_kills_a_starting_engine_without_the_graceful_stop(
    monkeypatch, tmp_path: Path
) -> None:
    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    killed: list[Path] = []
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "kill_engine", lambda d: killed.append(Path(d)))
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    p = FleetProvider()
    p._starting_dirs.add(machine)

    p.shutdown()

    assert killed == [machine]
    assert stopped == []


class _CountingLock:
    """A lock wrapper that counts how deep the current holder is."""

    def __init__(self, inner: threading.RLock) -> None:
        self._inner = inner
        self.depth = 0

    def __enter__(self) -> _CountingLock:
        self._inner.__enter__()
        self.depth += 1
        return self

    def __exit__(self, *exc: object) -> None:
        self.depth -= 1
        self._inner.__exit__(*exc)


def test_the_shutdown_kills_starting_engines_under_the_provider_lock(
    monkeypatch, tmp_path: Path
) -> None:
    """The kill and the latch are one lock hold, so no start registers between them."""
    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    p = FleetProvider()
    lock = _CountingLock(p._lock)
    p._lock = lock  # type: ignore[assignment]
    depth_at_kill: list[int] = []
    monkeypatch.setattr(prov_mod, "kill_engine", lambda _d: depth_at_kill.append(lock.depth))
    p._starting_dirs.add(machine)

    p.shutdown()

    assert depth_at_kill == [1]


@pytest.mark.parametrize("outcome", ["spawned", "nothing", "failed"])
def test_a_start_leaves_the_in_progress_set_however_it_ends(
    monkeypatch, tmp_path: Path, outcome: str
) -> None:
    from lilbee.providers.base import ProviderError

    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    p = FleetProvider()
    in_progress_during_spawn: list[set[Path]] = []

    def _spawn(self: FleetProvider, data_dir: Path) -> bool:
        in_progress_during_spawn.append(set(self._starting_dirs))
        if outcome == "failed":
            raise ProviderError("engine did not come up")
        if outcome == "spawned":
            # A spawned group uses the dir, as an adopted group does.
            with self._lock:
                self._set_group_dir(SwapGroup.CHAT, data_dir)
        return outcome == "spawned"

    monkeypatch.setattr(FleetProvider, "_plan_and_spawn", _spawn)

    if outcome == "failed":
        with pytest.raises(ProviderError, match="engine did not come up"):
            p._ensure_fleet(list(WorkerRole))
    else:
        p._ensure_fleet(list(WorkerRole))

    assert in_progress_during_spawn == [{machine}]
    assert p._starting_dirs == set()
    assert (machine in p._engine_holds) is (outcome == "spawned")


def test_a_start_spawns_nothing_once_the_shutdown_latched(monkeypatch, tmp_path: Path) -> None:
    swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    started: list[list] = []
    monkeypatch.setattr(swap, "start", lambda launches, **_kw: started.append(launches))
    p = FleetProvider()
    p._shut_down = True

    assert p._plan_and_spawn(machine) is False

    assert started == []
    assert p._swaps == {}


def test_ladder_overflows_to_private_dir_on_pin_mismatch(monkeypatch, tmp_path: Path) -> None:
    from lilbee.runtime.engine_lock import hold_user_lock

    swap, machine, built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(machine, "chat", pin="pin-OTHER", model="m-chat", role="chat")
    holder = hold_user_lock(machine, pid=999_888)  # the incumbent is in live use
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    assert swap.binds == []  # incompatible: never bound
    assert swap.started  # built instead
    assert built and built[0] == tmp_path / "root" / "data" / "engine"
    holder.release_and_check_last()


def test_ladder_warns_when_it_overflows_to_the_private_dir(
    monkeypatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from lilbee.runtime.engine_lock import hold_user_lock

    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(machine, "chat", pin="pin-OTHER", model="m-chat", role="chat")
    holder = hold_user_lock(machine, pid=999_888)
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    with caplog.at_level(logging.WARNING, logger=prov_mod.__name__):
        assert FleetProvider()._ensure_fleet(list(WorkerRole)) is True
    holder.release_and_check_last()
    assert "starting a private engine for this one" in caplog.text


def _refuse_build_lock(monkeypatch, refused: Path, error: OSError) -> None:
    """Make the build lock of *refused* raise *error*; every other dir locks as before."""
    real = prov_mod.build_lock

    def _lock(engine_dir: Path, **kwargs: object):
        if engine_dir == refused:
            raise error
        return real(engine_dir, **kwargs)

    monkeypatch.setattr(prov_mod, "build_lock", _lock)


def _read_only(path: Path) -> PermissionError:
    return PermissionError(errno.EACCES, "Permission denied", str(path))


def _library_ladder(monkeypatch, tmp_path: Path) -> tuple[Path, Path, list]:
    """A ladder over a data root of its own: the machine slot, the private dir and the builds."""
    _swap, machine, built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    return machine, tmp_path / "root" / "data" / "engine", built


@pytest.mark.parametrize("unwritable", ["data/engine/engine.lock", "data"])
def test_ladder_builds_in_the_slot_beside_a_read_only_library(
    monkeypatch, tmp_path: Path, unwritable: str
) -> None:
    machine, private, built = _library_ladder(monkeypatch, tmp_path)
    _refuse_build_lock(monkeypatch, private, _read_only(tmp_path / "root" / unwritable))
    assert FleetProvider()._ensure_fleet(list(WorkerRole)) is True
    assert built == [machine]


def test_ladder_says_a_read_only_library_cannot_hold_its_private_engine(
    monkeypatch, tmp_path: Path
) -> None:
    from lilbee.runtime.engine_lock import hold_user_lock
    from lilbee.runtime.lock import LibraryUnlockableError

    machine, private, _built = _library_ladder(monkeypatch, tmp_path)
    _engine_state_file(machine, "chat", pin="pin-OTHER", model="m-chat", role="chat")
    holder = hold_user_lock(machine, pid=999_888)
    _refuse_build_lock(monkeypatch, private, _read_only(private / "engine.lock"))
    with pytest.raises(LibraryUnlockableError, match="Cannot write to the library") as caught:
        FleetProvider()._ensure_fleet(list(WorkerRole))
    assert repr(str(private / "engine.lock")) in str(caught.value)
    holder.release_and_check_last()


@pytest.mark.parametrize("live_slot", [False, True], ids=["probe", "private-pass"])
@pytest.mark.parametrize("named", [True, False], ids=["outside", "no-file-name"])
def test_ladder_keeps_an_error_that_names_no_file_of_the_library(
    monkeypatch, tmp_path: Path, live_slot: bool, named: bool
) -> None:
    from lilbee.runtime.engine_lock import hold_user_lock

    machine, private, _built = _library_ladder(monkeypatch, tmp_path)
    holder = None
    if live_slot:
        _engine_state_file(machine, "chat", pin="pin-OTHER", model="m-chat", role="chat")
        holder = hold_user_lock(machine, pid=999_888)
    # A lock timeout is an OSError that names no file.
    error = _read_only(tmp_path / "elsewhere") if named else TimeoutError("lock timeout")
    _refuse_build_lock(monkeypatch, private, error)
    with pytest.raises(type(error)):
        FleetProvider()._ensure_fleet(list(WorkerRole))
    if holder is not None:
        holder.release_and_check_last()


def test_ladder_keeps_a_library_error_that_is_no_write_refusal(monkeypatch, tmp_path: Path) -> None:
    from lilbee.runtime.engine_lock import hold_user_lock

    machine, private, _built = _library_ladder(monkeypatch, tmp_path)
    _engine_state_file(machine, "chat", pin="pin-OTHER", model="m-chat", role="chat")
    holder = hold_user_lock(machine, pid=999_888)
    error = FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(private))
    _refuse_build_lock(monkeypatch, private, error)
    with pytest.raises(FileExistsError):
        FleetProvider()._ensure_fleet(list(WorkerRole))
    holder.release_and_check_last()


def test_ladder_private_path_stops_short_when_it_cannot_build(monkeypatch, tmp_path: Path) -> None:
    """Overflow to the private dir also refuses to build when nothing is buildable,
    rather than stopping a private incumbent it cannot replace."""
    from lilbee.runtime.engine_lock import hold_user_lock

    swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[])
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    monkeypatch.setattr(prov_mod, "_can_build_engine", lambda _wanted, engine: False)
    _engine_state_file(machine, "chat", pin="pin-OTHER", model="m-chat", role="chat")
    holder = hold_user_lock(machine, pid=999_888)  # live foreign incumbent forces overflow
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    p = FleetProvider()
    # can't build, so the private path serves nothing
    assert p._ensure_fleet(list(WorkerRole)) is False
    assert swap.started == []
    holder.release_and_check_last()


def test_ladder_replaces_an_unused_incompatible_machine_engine(monkeypatch, tmp_path: Path) -> None:
    """A wrong-shape incumbent nobody holds a user lock on is replaced in place.

    A fleet built while only some configured models were installed serves a
    partial contract; once its builder exits, overflowing around it would
    poison the machine slot for every later arrival.
    """
    swap, machine, built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(machine, "chat", pin="pin-OTHER", model="m-chat", role="chat")
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    assert swap.binds == []  # incompatible: never bound
    assert stopped == [machine]  # the unused incumbent was stopped...
    assert built and built[0] == machine  # ...and the slot rebuilt, not overflowed


def _failed_record_ladder(monkeypatch, tmp_path: Path, *, pin: str):
    """A machine slot whose engine answers but never loaded, recorded under *pin*."""
    swap, machine, built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(prov_mod, "engine_readiness", lambda _s, *, now: EngineReadiness.FAILED)
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(machine, "chat", pin=pin, model="m-chat", role="chat")
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    return swap, machine, built, stopped


def test_ladder_rebuilds_an_unused_engine_that_never_loaded(monkeypatch, tmp_path: Path) -> None:
    swap, machine, built, stopped = _failed_record_ladder(monkeypatch, tmp_path, pin="pin-a")
    assert FleetProvider()._ensure_fleet(list(WorkerRole)) is True
    assert swap.binds == []  # the hung engine is not bound
    assert stopped == [machine]
    assert built and built[0] == machine


def test_ladder_binds_its_own_engine_without_a_load_proof_while_in_use(
    monkeypatch, tmp_path: Path
) -> None:
    """A live user may never have asked for a load, so an in-use engine is not called failed."""
    from lilbee.runtime.engine_lock import hold_user_lock

    swap, machine, _built, stopped = _failed_record_ladder(monkeypatch, tmp_path, pin="pin-a")
    holder = hold_user_lock(machine, pid=999_888)
    assert FleetProvider()._ensure_fleet(list(WorkerRole)) is True
    assert len(swap.binds) == 1
    assert swap.started == []
    assert stopped == []
    holder.release_and_check_last()


def test_ladder_overflows_around_a_foreign_engine_that_never_loaded_while_in_use(
    monkeypatch, tmp_path: Path
) -> None:
    from lilbee.runtime.engine_lock import hold_user_lock

    swap, machine, built, stopped = _failed_record_ladder(monkeypatch, tmp_path, pin="pin-OTHER")
    holder = hold_user_lock(machine, pid=999_888)
    assert FleetProvider()._ensure_fleet(list(WorkerRole)) is True
    assert swap.binds == []
    assert stopped == []  # a live user's engine is never stopped
    assert built and built[0] == tmp_path / "root" / "data" / "engine"
    holder.release_and_check_last()


def test_ladder_rebuilds_an_unused_foreign_engine_that_never_loaded(
    monkeypatch, tmp_path: Path
) -> None:
    _swap, machine, built, stopped = _failed_record_ladder(monkeypatch, tmp_path, pin="pin-OTHER")
    assert FleetProvider()._ensure_fleet(list(WorkerRole)) is True
    assert stopped == [machine]
    assert built and built[0] == machine


def test_ladder_keeps_an_idle_engine_even_when_it_is_old(monkeypatch, tmp_path: Path) -> None:
    swap, _machine, _built, stopped = _failed_record_ladder(monkeypatch, tmp_path, pin="pin-a")
    monkeypatch.setattr(prov_mod, "engine_readiness", lambda _s, *, now: EngineReadiness.IDLE)
    assert FleetProvider()._ensure_fleet(list(WorkerRole)) is True
    assert len(swap.binds) == 1
    assert stopped == []


def test_healthy_states_leaves_out_a_failed_group(monkeypatch, tmp_path: Path) -> None:
    machine = tmp_path / "machine-slot"
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    _engine_state_file(machine, "embed", pin="pin-a", model="m-embed", role="embed")
    verdicts = {4100: EngineReadiness.FAILED}
    monkeypatch.setattr(
        prov_mod, "engine_readiness", lambda state, *, now: verdicts.get(state.proxy_port)
    )
    assert prov_mod._healthy_states(machine) == {}
    verdicts[4100] = EngineReadiness.IDLE
    assert set(prov_mod._healthy_states(machine)) == {SwapGroup.CHAT, SwapGroup.EMBED}
    verdicts[4100] = EngineReadiness.FAILED
    assert set(prov_mod._healthy_states(machine, in_use=True)) == {
        SwapGroup.CHAT,
        SwapGroup.EMBED,
    }
    verdicts[4100] = None
    assert prov_mod._healthy_states(machine, in_use=True) == {}
    assert prov_mod._healthy_states(machine) == {}


def _two_chat_records(
    monkeypatch, machine: Path, *, newer_port: int, older_port: int, older_swap_live: bool = True
) -> None:
    """Two chat records in *machine*: the newer one at *newer_port*, the older at *older_port*."""
    import json

    from lilbee.providers.fleet import swap_manager as sm

    monkeypatch.setattr(sm, "_is_live_llama_swap", lambda s: s.pid == 111 and older_swap_live)
    for pid, port, created in ((111, older_port, 100.0), (222, newer_port, 200.0)):
        record = {
            "pid": pid,
            "member_ports": [],
            "proxy_port": port,
            "created_at": created,
            "engine_pin": "pin-a",
            "launches": [_chat_launch().to_state()],
        }
        path = machine / sm._state_filename(pid, "chat")
        path.write_text(json.dumps(record), encoding="utf-8")


def _answer_only_on(monkeypatch, live_ports: set[int]) -> list[int]:
    """Make a proxy answer ``/running`` only at *live_ports*; return the ports probed."""
    import httpx

    from lilbee.providers.fleet import swap_manager as sm

    probed: list[int] = []

    def get(url: str, **_kw: object) -> SimpleNamespace:
        port = int(url.split(":")[-1].split("/")[0])
        probed.append(port)
        if port not in live_ports:
            raise httpx.ConnectError("refused", request=None)
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"running": [{"model": "m", "state": "ready"}]},
        )

    monkeypatch.setattr(sm, "_probe_client", lambda: SimpleNamespace(get=get))
    return probed


def test_a_newer_dead_record_does_not_hide_an_older_live_engine(
    monkeypatch, tmp_path: Path
) -> None:
    machine = tmp_path / "machine-slot"
    machine.mkdir()
    _two_chat_records(monkeypatch, machine, newer_port=4200, older_port=4100)
    probed = _answer_only_on(monkeypatch, {4100})
    states = prov_mod._healthy_states(machine)
    assert [state.proxy_port for state in states.values()] == [4100]
    assert probed == [4200, 4100]


def test_the_newest_live_record_is_probed_alone(monkeypatch, tmp_path: Path) -> None:
    machine = tmp_path / "machine-slot"
    machine.mkdir()
    _two_chat_records(monkeypatch, machine, newer_port=4200, older_port=4100)
    probed = _answer_only_on(monkeypatch, {4100, 4200})
    states = prov_mod._healthy_states(machine)
    assert [state.proxy_port for state in states.values()] == [4200]
    assert probed == [4200]


def test_only_dead_records_leave_the_group_out(monkeypatch, tmp_path: Path) -> None:
    machine = tmp_path / "machine-slot"
    machine.mkdir()
    _two_chat_records(monkeypatch, machine, newer_port=4200, older_port=4100)
    probed = _answer_only_on(monkeypatch, set())
    assert prov_mod._healthy_states(machine) == {}
    assert probed == [4200, 4100]


def _serve_running_listing() -> tuple[object, int]:
    """A real local server answering ``/running`` with an empty listing; returns it and its port."""
    import http.server

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = b'{"running": [{"model": "m", "state": "ready"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            return None

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def _unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_an_older_record_whose_swap_is_gone_is_not_bound_to_another_groups_engine(
    monkeypatch, tmp_path: Path
) -> None:
    """The older chat record's port is now an embed engine's; the chat swap is dead."""
    from lilbee.providers.fleet import swap_manager as sm

    machine = tmp_path / "machine-slot"
    machine.mkdir()
    server, embed_port = _serve_running_listing()
    try:
        _two_chat_records(
            monkeypatch,
            machine,
            newer_port=_unused_port(),
            older_port=embed_port,
            older_swap_live=False,
        )
        embed = {
            "pid": 333,
            "member_ports": [],
            "proxy_port": embed_port,
            "created_at": 300.0,
            "launches": [_chat_launch().to_state()],
        }
        embed_path = machine / sm._state_filename(333, "embed")
        embed_path.write_text(json.dumps(embed), encoding="utf-8")
        sm._probe_client.cache_clear()
        found = prov_mod._healthy_states(machine)
    finally:
        server.shutdown()
        server.server_close()
    assert set(found) == {SwapGroup.EMBED}


def test_the_walk_probes_at_most_the_per_group_cap(monkeypatch, tmp_path: Path) -> None:
    import json

    from lilbee.providers.fleet import swap_manager as sm

    machine = tmp_path / "machine-slot"
    machine.mkdir()
    monkeypatch.setattr(sm, "_is_live_llama_swap", lambda _state: True)
    total = sm._RECORDS_PER_GROUP + 3
    for pid in range(1, total + 1):
        record = {
            "pid": pid,
            "member_ports": [],
            "proxy_port": 5000 + pid,
            "created_at": float(pid),
            "launches": [_chat_launch().to_state()],
        }
        path = machine / sm._state_filename(pid, "chat")
        path.write_text(json.dumps(record), encoding="utf-8")
    probed = _answer_only_on(monkeypatch, set())
    assert prov_mod._healthy_states(machine) == {}
    assert probed == [5000 + total - offset for offset in range(sm._RECORDS_PER_GROUP)]


def _answering_record_without_boot_pair(machine: Path, *, age_s: float) -> None:
    """A chat record with no boot reading, aged by the wall clock, whose engine loaded nothing."""
    import json

    from lilbee.providers.fleet import swap_manager as sm

    machine.mkdir()
    record = {
        "pid": 111,
        "member_ports": [],
        "proxy_port": 4100,
        "created_at": time.time() - age_s,
        "launches": [_chat_launch().to_state()],
    }
    path = machine / sm._state_filename(111, "chat")
    path.write_text(json.dumps(record), encoding="utf-8")


def test_a_wall_aged_record_past_the_deadline_is_failed_through_the_ladder_view(
    monkeypatch, tmp_path: Path
) -> None:
    from lilbee.providers.fleet import swap_manager as sm

    machine = tmp_path / "machine-slot"
    _answering_record_without_boot_pair(machine, age_s=10 * 86_400)
    listing = SimpleNamespace(status_code=200, json=lambda: {"running": []})
    monkeypatch.setattr(sm, "_probe_client", lambda: SimpleNamespace(get=lambda *_a, **_k: listing))
    assert prov_mod._healthy_states(machine) == {}
    assert set(prov_mod._healthy_states(machine, in_use=True)) == {SwapGroup.CHAT}


def test_a_young_wall_aged_record_stays_bindable_through_the_ladder_view(
    monkeypatch, tmp_path: Path
) -> None:
    from lilbee.providers.fleet import swap_manager as sm

    machine = tmp_path / "machine-slot"
    _answering_record_without_boot_pair(machine, age_s=1.0)
    listing = SimpleNamespace(status_code=200, json=lambda: {"running": []})
    monkeypatch.setattr(sm, "_probe_client", lambda: SimpleNamespace(get=lambda *_a, **_k: listing))
    assert set(prov_mod._healthy_states(machine)) == {SwapGroup.CHAT}


def _answering_engine_that_has_not_loaded(
    monkeypatch, tmp_path: Path, *, wall: SimpleNamespace, boot_age_s: list[float]
) -> Path:
    """A chat engine with the Linux boot pair whose proxy answers with nothing loaded.

    The provider reads the wall clock from *wall*; the boot clock reads ``boot_age_s[0]``.
    """
    from lilbee.providers.fleet import swap_manager as sm

    machine = tmp_path / "machine-slot"
    chat = sm.SwapState(
        pid=1,
        pgid=None,
        created_at=wall.now,
        boot_id="boot-A",
        start_ticks=5000.0,
        proxy_port=4100,
        launches=(_chat_launch().to_state(),),
    )
    monkeypatch.setattr(
        prov_mod,
        "recorded_states",
        lambda _dir, group: [chat] if group is SwapGroup.CHAT else [],
    )
    listing = SimpleNamespace(status_code=200, json=lambda: {"running": []})
    monkeypatch.setattr(sm, "_probe_client", lambda: SimpleNamespace(get=lambda *_a, **_k: listing))
    monkeypatch.setattr(
        prov_mod,
        "time",
        SimpleNamespace(
            time=lambda: wall.now,
            monotonic=lambda: pytest.fail("the provider hands the verdict the wall clock"),
        ),
    )
    monkeypatch.setattr(sm, "linux_age_s", lambda _boot, _ticks: boot_age_s[0], raising=False)
    return machine


def test_a_forward_clock_step_does_not_fail_a_loading_engine(monkeypatch, tmp_path: Path) -> None:
    wall = SimpleNamespace(now=1_000_000.0)
    machine = _answering_engine_that_has_not_loaded(
        monkeypatch, tmp_path, wall=wall, boot_age_s=[5.0]
    )
    assert set(prov_mod._healthy_states(machine)) == {SwapGroup.CHAT}
    wall.now += 10 * 86_400  # NTP or an operator steps the wall clock forward ten days
    assert set(prov_mod._healthy_states(machine)) == {SwapGroup.CHAT}


def test_an_engine_that_never_loads_still_fails_after_the_deadline(
    monkeypatch, tmp_path: Path
) -> None:
    from lilbee.providers.fleet import swap_manager as sm

    wall = SimpleNamespace(now=1_000_000.0)
    boot_age_s = [5.0]
    machine = _answering_engine_that_has_not_loaded(
        monkeypatch, tmp_path, wall=wall, boot_age_s=boot_age_s
    )
    assert set(prov_mod._healthy_states(machine)) == {SwapGroup.CHAT}
    boot_age_s[0] = sm.health_check_timeout_s([_chat_launch()]) + sm._BOOT_TIMEOUT_S
    assert prov_mod._healthy_states(machine) == {}


def test_the_slot_wait_keeps_waiting_on_an_in_use_engine_that_never_loaded(
    monkeypatch, tmp_path: Path
) -> None:
    """The wait compares the in-use view the ladder took, so a failed record is no change."""
    machine = tmp_path / "machine-slot"
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    monkeypatch.setattr(prov_mod, "engine_readiness", lambda _s, *, now: EngineReadiness.FAILED)
    monkeypatch.setattr(prov_mod, "live_users_exist", lambda _d, **_k: True)
    before = prov_mod._healthy_states(machine, in_use=True)
    assert set(before) == {SwapGroup.CHAT}
    polls: list[float] = []
    monkeypatch.setattr(prov_mod.time, "sleep", polls.append)
    prov_mod._await_slot_change(machine, before, time.monotonic() + 0.05, None)
    assert len(polls) > 1  # it ran to the deadline instead of returning on the first poll


def test_an_engine_that_never_loaded_counts_all_its_launches_as_unloaded(
    monkeypatch, tmp_path: Path
) -> None:
    machine = tmp_path / "machine-slot"
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    monkeypatch.setattr(prov_mod, "engine_readiness", lambda _s, *, now: EngineReadiness.FAILED)
    models = MemberModels(ready=set(), starting=set())
    monkeypatch.setattr(prov_mod, "member_models", lambda _state: models)
    unloaded = prov_mod._peer_loads([machine]).unloaded
    assert [launch.role for launch in unloaded] == [WorkerRole.CHAT]
    models.ready.update(launch.model_id for launch in unloaded)
    assert prov_mod._peer_loads([machine]) == ([], 0.0, False)


def test_the_memory_refusal_names_the_sizes_the_cause_and_what_to_do() -> None:
    short = planning_mod.RoomShortfall(needed=3 * 1024**3, free=0)
    assert prov_mod._no_room_message(short) == (
        "This model setup needs 3.0 GiB of memory beside the engine of another lilbee "
        "instance in this program, and 0 MiB is free. Close the other instance, or use "
        "the same models in both, then try again."
    )


def test_last_out_stops_the_engine(monkeypatch, tmp_path: Path) -> None:
    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(cfg, "keep_engine_warm", False, raising=False)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    p.shutdown()
    assert stopped == [machine]
    assert not list((machine / "engine-users").glob("*.lock"))


def test_not_last_leaves_the_engine(monkeypatch, tmp_path: Path) -> None:
    from lilbee.runtime.engine_lock import hold_user_lock

    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(cfg, "keep_engine_warm", False, raising=False)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    peer = hold_user_lock(machine, pid=555_555)
    p.shutdown()
    assert stopped == []
    peer.release_and_check_last()


def _bindable_machine(monkeypatch, tmp_path: Path):
    """A machine slot holding an engine any compatible provider can bind."""
    swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    return swap, machine


def test_a_default_config_peer_leaving_last_keeps_a_warm_users_engine(
    monkeypatch, tmp_path: Path
) -> None:
    """The machine slot is shared; whose config decides must not be exit order."""
    from lilbee.runtime.engine_lock import request_keep_warm

    swap, _machine = _bindable_machine(monkeypatch, tmp_path)
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))

    # The warm user is a sibling installation, seeded under its own config root.
    request_keep_warm(_machine, tmp_path / "peer-install", 5)
    monkeypatch.setattr(cfg, "keep_engine_warm", False, raising=False)
    plain = FleetProvider()
    assert plain._ensure_fleet(list(WorkerRole)) is True
    assert swap.started == []  # bound the one machine engine

    plain.shutdown()  # last out, and its own config says stop
    assert stopped == []


def test_a_warm_peer_leaving_first_still_keeps_the_engine(monkeypatch, tmp_path: Path) -> None:
    """The opt-in belongs to the engine, so it outlives the process that made it."""
    from lilbee.runtime.engine_lock import request_keep_warm

    _swap, _machine = _bindable_machine(monkeypatch, tmp_path)
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))

    monkeypatch.setattr(cfg, "keep_engine_warm", False, raising=False)
    plain = FleetProvider()
    assert plain._ensure_fleet(list(WorkerRole)) is True
    # A sibling installation opted in and has already left: only its mark
    # remains, which is exactly what "outlive me" means.
    request_keep_warm(_machine, tmp_path / "peer-install", 5)

    plain.shutdown()  # last out, reading a config that says stop
    assert stopped == []


def test_opting_in_after_binding_still_keeps_the_engine(monkeypatch, tmp_path: Path) -> None:
    """The setting doesn't affect the load, so a flip never re-acquires."""
    _swap, _machine = _bindable_machine(monkeypatch, tmp_path)
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(cfg, "keep_engine_warm", False, raising=False)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True

    monkeypatch.setattr(cfg, "keep_engine_warm", True, raising=False)
    p.shutdown()
    assert stopped == []


def test_stopping_an_engine_forgets_its_keep_warm_optin(tmp_path: Path) -> None:
    """The mark describes one engine instance; the next one starts unmarked."""
    from lilbee.providers.fleet.swap_manager import stop_engine
    from lilbee.runtime.engine_lock import keep_warm_requested, request_keep_warm

    request_keep_warm(tmp_path, tmp_path / "cfgroot", 5)
    assert keep_warm_requested(tmp_path) is True
    stop_engine(tmp_path)
    assert keep_warm_requested(tmp_path) is False


def test_warm_leaves_the_engine_even_when_last(monkeypatch, tmp_path: Path) -> None:
    _swap, _machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(cfg, "keep_engine_warm", True, raising=False)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    p.shutdown()
    assert stopped == []


def test_turning_warm_off_mid_session_stops_the_engine(monkeypatch, tmp_path: Path) -> None:
    """A withdrawn opt-in must not keep the engine: the mark is this user's, not the engine's.

    Without withdrawal the mark outlives the setting, and because the mark is
    what suppresses ``stop_engine`` -- the only thing that clears it -- the
    engine stays resident on every later run too.
    """
    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(cfg, "keep_engine_warm", True, raising=False)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    monkeypatch.setattr(cfg, "keep_engine_warm", False, raising=False)
    p.shutdown()
    assert stopped == [machine]


def test_a_prior_runs_keep_warm_is_reclaimed_when_the_setting_goes_off(
    monkeypatch, tmp_path: Path
) -> None:
    """A mark left by an earlier run of this install (new pid, same config root)

    is reclaimed on a later warm-off run, so the engine stops rather than staying
    warm forever. The opt-in is keyed by config root precisely so a restart can
    reach its own prior mark.
    """
    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(cfg, "keep_engine_warm", False, raising=False)
    # An earlier run of this same installation opted in, then exited.
    request_keep_warm_in_prior_run(machine, cfg.data_root, 5)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    p.shutdown()
    assert stopped == [machine]


def _hold_reporting(last: bool) -> MagicMock:
    """A user-lock stand-in whose release reports whether this user was the last."""
    hold = MagicMock()
    hold.release_and_check_last.return_value = last
    return hold


@pytest.mark.parametrize(
    ("last", "peer_keeps_warm", "expect_watch"),
    [(False, False, True), (False, True, True), (True, False, False)],
    ids=["peers-remain", "peer-still-wants-warm", "last-user-out"],
)
def test_withdrawing_keep_warm_makes_sure_the_remaining_users_have_a_reaper(
    monkeypatch,
    tmp_path: Path,
    reaper_ensures: list[Path],
    last: bool,
    peer_keeps_warm: bool,
    expect_watch: bool,
) -> None:
    """A user that drops its opt-in and leaves must not strand a detached engine."""
    from lilbee.runtime.engine_lock import request_keep_warm

    monkeypatch.setattr(prov_mod, "kernel_arbitrates_locks", lambda _d: True)
    monkeypatch.setattr(prov_mod, "stop_engine", lambda _d: None)
    monkeypatch.setattr(cfg, "keep_engine_warm", False, raising=False)
    request_keep_warm(tmp_path, cfg.data_root, 5)
    if peer_keeps_warm:
        request_keep_warm(tmp_path, tmp_path / "peer-install", 5)
    p = FleetProvider()
    p._engine_holds = {tmp_path: _hold_reporting(last)}

    p.shutdown()

    assert reaper_ensures == ([tmp_path] if expect_watch else [])


def test_the_last_user_out_of_a_keep_warm_engine_leaves_a_reaper_to_unload_it(
    monkeypatch, tmp_path: Path, reaper_ensures: list[Path]
) -> None:
    """The engine stays up for the next launch; its reaper unloads the weights when idle."""
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "kernel_arbitrates_locks", lambda _d: True)
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(cfg, "keep_engine_warm", True, raising=False)
    p = FleetProvider()
    p._engine_holds = {tmp_path: _hold_reporting(True)}

    p.shutdown()

    assert stopped == []
    assert reaper_ensures == [tmp_path]


def test_a_bind_records_the_keep_warm_mark_under_the_bound_config_root(
    monkeypatch, tmp_path: Path
) -> None:
    """An instance that opts in marks its own root, whatever the process setting."""
    from lilbee.core.config import config_scope
    from lilbee.runtime.engine_lock import _keep_warm_path

    monkeypatch.setattr(FleetProvider, "_take_user_lock", lambda _self, _dir: None)
    monkeypatch.setattr(cfg, "keep_engine_warm", False, raising=False)
    instance_root = tmp_path / "instance"
    instance = cfg.model_copy(update={"data_root": instance_root, "keep_engine_warm": True})
    engine_dir = tmp_path / "engine"

    with config_scope(instance):
        FleetProvider()._hold_membership(engine_dir)

    assert _keep_warm_path(engine_dir, instance_root).exists()
    assert not _keep_warm_path(engine_dir, cfg.data_root).exists()


def test_a_release_renews_the_keep_warm_mark_under_the_bound_config_root(
    monkeypatch, tmp_path: Path
) -> None:
    """A release re-requests the instance's own mark with the instance's idle minutes."""
    from lilbee.core.config import config_scope
    from lilbee.runtime.engine_lock import _KEEP_WARM_SUFFIX, _keep_warm_path, _users_dir

    monkeypatch.setattr(cfg, "keep_engine_warm", False, raising=False)
    monkeypatch.setattr(cfg, "engine_idle_ttl_minutes", 5, raising=False)
    instance_root = tmp_path / "instance"
    instance = cfg.model_copy(
        update={
            "data_root": instance_root,
            "keep_engine_warm": True,
            "engine_idle_ttl_minutes": 17,
        }
    )
    engine_dir = tmp_path / "engine"
    engine_dir.mkdir()
    p = FleetProvider()
    p._engine_holds = {engine_dir: _hold_reporting(False)}

    with config_scope(instance):
        p.shutdown()

    mark = _keep_warm_path(engine_dir, instance_root)
    assert mark.read_text(encoding="utf-8") == "17"
    assert list(_users_dir(engine_dir).glob(f"*{_KEEP_WARM_SUFFIX}")) == [mark]


def test_ttl_applies_with_warm_off(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cfg, "keep_engine_warm", False, raising=False)
    monkeypatch.setattr(cfg, "engine_idle_ttl_minutes", 7, raising=False)
    assert prov_mod._warm_ttl_seconds(EngineLifetime.BUILDER, tmp_path) == 420


def test_shutdown_latches_regardless_of_warm(monkeypatch, tmp_path: Path) -> None:
    _swap, _machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(cfg, "keep_engine_warm", True, raising=False)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    p.shutdown()
    assert p._shut_down is True


def test_ladder_binds_in_the_private_dir_when_machine_is_incompatible(
    monkeypatch, tmp_path: Path
) -> None:
    from lilbee.runtime.engine_lock import hold_user_lock

    swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(machine, "chat", pin="pin-OTHER", model="m-chat", role="chat")
    holder = hold_user_lock(machine, pid=999_888)  # the incumbent is in live use
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    private = tmp_path / "root" / "data" / "engine"
    _engine_state_file(private, "chat", pin="pin-a", model="m-chat", role="chat")
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    assert len(swap.binds) == 1  # bound in the overflow dir
    assert swap.started == []
    assert list((private / "engine-users").glob("*.lock"))  # membership in the bound dir
    holder.release_and_check_last()


def test_ladder_replaces_an_unused_incompatible_private_engine(monkeypatch, tmp_path: Path) -> None:
    """The private dir gets the same replacement rule: no stacked second fleet."""
    from lilbee.runtime.engine_lock import hold_user_lock

    _swap, machine, built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(machine, "chat", pin="pin-OTHER", model="m-chat", role="chat")
    holder = hold_user_lock(machine, pid=999_888)  # machine incumbent is in live use
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    private = tmp_path / "root" / "data" / "engine"
    _engine_state_file(private, "chat", pin="pin-OTHER", model="m-chat", role="chat")
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    assert stopped == [private]  # unused private incumbent stopped, machine's left alone
    assert built and built[0] == private
    holder.release_and_check_last()


def test_ladder_does_not_kill_a_live_incompatible_overflow_engine(
    monkeypatch, tmp_path: Path
) -> None:
    """The overflow dir never evicts or stacks on a live in-use incompatible engine.

    With the machine slot held by one live setup and the overflow dir held by
    another, there is nowhere further to go; the ladder serves nothing rather than
    kill the overflow incumbent or load a second fleet's weights beside it.
    """
    from lilbee.runtime.engine_lock import hold_user_lock

    _swap, machine, built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(machine, "chat", pin="pin-OTHER", model="m-chat", role="chat")
    machine_holder = hold_user_lock(machine, pid=999_888)  # machine incumbent in live use
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    private = tmp_path / "root" / "data" / "engine"
    _engine_state_file(private, "chat", pin="pin-OTHER", model="m-chat", role="chat")
    private_holder = hold_user_lock(private, pid=999_777)  # overflow incumbent in live use too

    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is False  # nowhere to serve
    assert stopped == []  # neither live incumbent was killed
    assert built == []  # no second fleet stacked into the overflow dir

    machine_holder.release_and_check_last()
    private_holder.release_and_check_last()


def test_ladder_returns_false_when_overflow_has_nothing_to_serve(
    monkeypatch, tmp_path: Path
) -> None:
    from lilbee.runtime.engine_lock import hold_user_lock

    swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[])
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(machine, "chat", pin="pin-OTHER", model="m-chat", role="chat")
    holder = hold_user_lock(machine, pid=999_888)  # the incumbent is in live use
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is False
    assert swap.binds == [] and swap.started == []
    holder.release_and_check_last()


def test_ladder_ignores_groups_serving_only_unwanted_models(monkeypatch, tmp_path: Path) -> None:
    swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    # A pin-matching group serving a model nobody asked for: no bind, and with
    # no live users it is replaced along with the rest of the unused engine.
    _engine_state_file(machine, "embed", pin="pin-a", model="m-unrelated", role="embed")
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    assert swap.binds == []
    assert stopped == [machine]  # unused wrong-shape incumbent replaced
    assert swap.started  # built fresh in the machine slot


def test_ladder_rolls_back_earlier_binds_when_a_later_one_fails(
    monkeypatch, tmp_path: Path
) -> None:
    class _SecondBindFails(_BindableSwap):
        def __init__(self) -> None:
            super().__init__()
            self.results = [True, False]
            self.shutdowns_after_bind = 0

        def bind(self, state) -> bool:
            self.binds.append(state)
            return self.results.pop(0)

        def shutdown(self) -> None:
            self.shutdowns_after_bind += 1
            super().shutdown()

    swap = _SecondBindFails()
    # The placeable set (from the plan) is what the ladder tries to bind, so the
    # plan carries both roles the state files below serve.
    _swap, machine, _built = _install_ladder(
        monkeypatch,
        tmp_path,
        launches=[
            _fake_launch(WorkerRole.CHAT, model="m-chat"),
            _fake_launch(WorkerRole.EMBED, model="m-embed"),
        ],
        swap=swap,
        pin="pin-a",
    )
    monkeypatch.setattr(
        prov_mod,
        "_configured_model_for",
        lambda role: {"chat": "m-chat", "embed": "m-embed"}.get(role.value, ""),
    )
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    _engine_state_file(machine, "embed", pin="pin-a", model="m-embed", role="embed")
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    p = FleetProvider()
    p._ensure_fleet(list(WorkerRole))
    assert len(swap.binds) == 2  # first bound, second refused
    assert swap.shutdowns_after_bind >= 1  # the earlier bind was rolled back


def test_ladder_overflows_around_a_partially_dead_machine_slot_with_a_live_user(
    monkeypatch, tmp_path: Path
) -> None:
    """A pin-equal incumbent missing a wanted group keeps its live user and its healthy groups."""
    from lilbee.runtime.engine_lock import hold_user_lock

    _swap, machine, built = _install_ladder(
        monkeypatch, tmp_path, launches=[_chat_launch(), _embed_launch()]
    )
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(
        prov_mod,
        "_configured_model_for",
        lambda role: {"chat": "m-chat", "embed": "m-embed"}.get(role.value, ""),
    )
    # Only the chat group survives; the wanted embed group has no live state.
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    holder = hold_user_lock(machine, pid=999_888)  # a member (e.g. serve) is still live
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    assert stopped == []
    assert built and built[0] == prov_mod.private_engine_dir(tmp_path / "root")
    holder.release_and_check_last()


def test_a_services_reset_drops_the_request_vision_grant(monkeypatch, ocr_gated_engine) -> None:
    from lilbee.app.services import reset_services, set_services

    monkeypatch.setattr(cfg, "ocr", OcrMode.OFF)
    p = _provider_without_preload(monkeypatch)
    p._ensure_fleet(list(WorkerRole))
    p.vision_ocr(b"png", "org/repo/v.gguf")
    assert planning_mod.vision_role_wanted("org/repo/v.gguf")  # the request granted vision
    services = MagicMock()
    services.provider = p
    set_services(services)
    reset_services()
    assert not planning_mod.vision_role_wanted("org/repo/v.gguf")


def test_ladder_overflows_around_a_live_peer_engine_that_lacks_the_vision_role(
    monkeypatch, tmp_path: Path
) -> None:
    """An OCR-on process builds its own fleet and leaves an OCR-off peer's engine running."""
    from lilbee.runtime.engine_lock import hold_user_lock

    vision = InstanceLaunch(
        role=WorkerRole.VISION, argv=["/bin/llama-server"], env_overrides={}, model="m-vision"
    )
    _swap, machine, built = _install_ladder(
        monkeypatch, tmp_path, launches=[_chat_launch(), vision]
    )
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(
        prov_mod,
        "_configured_model_for",
        lambda role: {"chat": "m-chat", "vision": "m-vision"}.get(role.value, ""),
    )
    # The OCR-off peer built chat alone; it is still live.
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    peer = hold_user_lock(machine, pid=999_777)
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    p = FleetProvider()
    try:
        assert p._ensure_fleet(list(WorkerRole)) is True
    finally:
        peer.release_and_check_last()
    assert stopped == []
    assert built and built[0] == prov_mod.private_engine_dir(tmp_path / "root")


def test_ladder_adopts_a_warm_engine_planned_with_a_different_ctx_target(
    monkeypatch, tmp_path: Path
) -> None:
    """Same model, live window covers the demand: attach, never restart.

    A sibling process that computed a different auto ctx target (its RAM tier
    differs) wrote its pin with that value. The co-tenant's own plan fits inside
    the running per-slot window, so it must bind instead of tearing the warm
    engine down and rebooting it twice per one-shot ask.
    """
    from lilbee.providers.fleet import binary as binary_mod
    from lilbee.runtime.engine_lock import hold_user_lock

    monkeypatch.setattr(cfg, "num_ctx", None, raising=False)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 49152, raising=False)
    sibling_pin = binary_mod.engine_pin()
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 12288, raising=False)
    own_pin = binary_mod.engine_pin()

    swap, machine, _built = _install_ladder(
        monkeypatch,
        tmp_path,
        launches=[_fake_launch(WorkerRole.CHAT, model="m-chat", ctx=12288)],
        pin=own_pin,
    )
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(
        machine, "chat", pin=sibling_pin, model="m-chat", role="chat", ctx=12288, slots=4
    )
    holder = hold_user_lock(machine, pid=999_888)  # the sibling still serves from it
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    p = FleetProvider()
    try:
        assert p._ensure_fleet(list(WorkerRole)) is True
        assert len(swap.binds) == 1  # attached to the running engine
        assert swap.started == [] and stopped == []  # never restarted it
    finally:
        holder.release_and_check_last()


def _ladder_against_live_chat_engine(
    monkeypatch,
    tmp_path: Path,
    recorded_pin: str,
    *,
    argv: tuple[str, ...] = ("/bin/llama-server",),
    env: dict[str, str] | None = None,
) -> tuple[_BindableSwap, Path, list[Path], list[Path]]:
    """Run this lilbee's ladder against a live chat engine recorded with *recorded_pin*."""
    from lilbee.providers.fleet import binary as binary_mod
    from lilbee.runtime.engine_lock import hold_user_lock

    swap, machine, built = _install_ladder(
        monkeypatch, tmp_path, launches=[_chat_launch()], pin=binary_mod.engine_pin()
    )
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(
        machine, "chat", pin=recorded_pin, model="m-chat", role="chat", argv=argv, env=env
    )
    holder = hold_user_lock(machine, pid=999_888)  # the other process still serves from it
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    try:
        assert FleetProvider()._ensure_fleet(list(WorkerRole)) is True
    finally:
        holder.release_and_check_last()
    return swap, machine, built, stopped


def test_ladder_does_not_adopt_an_engine_started_with_an_older_swap_config(
    monkeypatch, tmp_path: Path
) -> None:
    """An engine recorded without the swap-config revision is never bound.

    An older lilbee wrote no concurrency limit, so llama-swap's default of 10
    answers a full ingest pool with 429s. The ladder takes the pin-mismatch
    path: the engine in use is left running and this process overflows.
    """
    from lilbee.providers.fleet import binary as binary_mod

    older_pin = f"{binary_mod.engine_build_id()}|swap-config=older"
    swap, machine, built, stopped = _ladder_against_live_chat_engine(
        monkeypatch, tmp_path, older_pin
    )
    assert swap.binds == []
    assert stopped == []
    assert built and machine not in built


def test_ladder_does_not_adopt_a_split_launch_recorded_before_tensor_parallel(
    monkeypatch, tmp_path: Path
) -> None:
    """A mistral.rs layer-map engine from revision 1 is not bound after the upgrade.

    That launch carried the collective-library opt-out and a layer map, and
    answered with garbage on two cards. The record's pin names revision 1, so
    the ladder refuses the bind and builds its own engine.
    """
    from lilbee.providers.fleet import binary as binary_mod

    revision_one_pin = f"{binary_mod.engine_build_id()}|swap-config=1"
    swap, machine, built, stopped = _ladder_against_live_chat_engine(
        monkeypatch,
        tmp_path,
        revision_one_pin,
        argv=("/bin/mistralrs", "--device-layers", "0:16;1:16"),
        env={"MISTRALRS_NO_NCCL": "1"},
    )
    assert swap.binds == []
    assert stopped == []
    assert built and machine not in built


def test_ladder_adopts_an_engine_started_by_the_same_lilbee(monkeypatch, tmp_path: Path) -> None:
    """A second process of this lilbee binds the engine the first one started."""
    from lilbee.providers.fleet import binary as binary_mod

    swap, _machine, _built, stopped = _ladder_against_live_chat_engine(
        monkeypatch, tmp_path, binary_mod.engine_pin()
    )
    assert len(swap.binds) == 1
    assert swap.started == [] and stopped == []


def test_ladder_overflows_when_the_demand_exceeds_a_live_window(
    monkeypatch, tmp_path: Path
) -> None:
    """A pinned window larger than a live per-slot ctx builds a private engine, with no stop."""
    from lilbee.runtime.engine_lock import hold_user_lock

    swap, machine, built = _install_ladder(
        monkeypatch,
        tmp_path,
        launches=[_fake_launch(WorkerRole.CHAT, model="m-chat", ctx=16384)],
    )
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    monkeypatch.setattr(cfg, "num_ctx", 16384, raising=False)
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat", ctx=8192, slots=1)
    holder = hold_user_lock(machine, pid=999_888)
    as_other_process(monkeypatch, lambda path: path == holder.path)
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    p = FleetProvider()
    try:
        assert p._ensure_fleet(list(WorkerRole)) is True
        assert swap.binds == []  # too small to adopt
        assert stopped == []
        assert built and built[0] == prov_mod.private_engine_dir(tmp_path / "root")
    finally:
        holder.release_and_check_last()


def test_binding_logs_the_engine_and_the_pid_that_owns_it(
    monkeypatch, tmp_path: Path, caplog
) -> None:
    """Adoption names the engine it joined, so a wrong backend is traceable."""
    swap, _machine = _bindable_machine(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.engine_binary_identity",
        lambda binary: f"{binary}@digest",
    )
    monkeypatch.setattr(planning_mod, "engine_build_id", lambda: "wheel:0.6.91")
    monkeypatch.setattr(planning_mod, "probed_devices", lambda engine: ())
    monkeypatch.setattr(
        planning_mod, "engine_backend", lambda engine: planning_mod.EngineBackend.UNKNOWN
    )

    p = FleetProvider()
    with caplog.at_level("INFO", logger="lilbee.providers.fleet.planning"):
        assert p._ensure_fleet(list(WorkerRole)) is True

    assert len(swap.binds) == 1  # rode the running engine rather than starting one
    adopted = [r.message for r in caplog.records if r.message.startswith("Adopted")]
    # The build names the binary as a path of this platform; the launch keeps its argv text.
    built_from = Path("/bin/llama-server")
    assert adopted == [
        "Adopted chat-0 serving m-chat from engine pid 999998 on "
        f"/bin/llama-server (engine llama.cpp, build wheel:0.6.91 {built_from}@digest, "
        "backend unknown, devices: none)"
    ]


def test_bindable_group_refuses_an_undecodable_contract_on_its_own(monkeypatch) -> None:
    """The bind path handles an undecodable contract itself, not by call ordering.

    Previously the bare decode was safe only because contract_matches ran first and
    its except clause proved decodability; reordering or dropping that guard turned
    a non-match into an unhandled exception in the ladder. With the guard stubbed
    permissive, an undecodable contract must still yield "not bindable" rather than
    raise.
    """
    state = object()  # opaque: the decode is what is under test
    monkeypatch.setattr(prov_mod, "contract_matches", lambda *_a, **_k: True)  # guard removed
    monkeypatch.setattr(prov_mod, "decoded_launches", lambda _s: None)  # undecodable record

    demand = prov_mod._EngineDemand({(WorkerRole.CHAT, "m")}, 0, {}, {})
    assert prov_mod._bindable_group(state, "pin-a", demand) is None


def test_ladder_probes_each_group_once_per_pass(monkeypatch, tmp_path: Path) -> None:
    """Bind eligibility and replaceability read one snapshot, not two probe passes.

    Every probe runs under the cross-process build lock that gates every other
    lilbee start, and two passes could also disagree about an engine that died
    between them.
    """
    from lilbee.runtime.engine_lock import hold_user_lock

    _swap, machine = _bindable_machine(monkeypatch, tmp_path)
    probed: list[int | None] = []
    real_readiness = prov_mod.engine_readiness

    def counting_probe(state, *, now):
        probed.append(state.proxy_port)
        return real_readiness(state, now=now)

    monkeypatch.setattr(prov_mod, "engine_readiness", counting_probe)
    # Want a model the recorded engine does not serve, so the bind fails and the
    # replaceability check runs too -- the path that used to re-probe. A live
    # peer keeps that check from short-circuiting on membership.
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-other" if role is WorkerRole.CHAT else ""
    )
    peer = hold_user_lock(machine, pid=555_555)
    as_other_process(monkeypatch, lambda path: path == peer.path)

    p = FleetProvider()
    try:
        p._ensure_fleet(list(WorkerRole))
    finally:
        peer.release_and_check_last()

    assert probed  # the ladder really did probe
    assert len(probed) == len(set(probed))  # and no port twice in one pass


def test_ladder_skips_the_shared_slot_without_kernel_arbitrated_locks(
    monkeypatch, tmp_path: Path
) -> None:
    """Membership is only meaningful when the kernel releases locks on death.

    On a filesystem where flock is unavailable, probing a live member's lock
    destroys it, so the shared slot would look free while another setup serves
    from it. The ladder must keep to this config root's own dir instead.
    """
    swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    monkeypatch.setattr(prov_mod, "kernel_arbitrates_locks", lambda _d: False)

    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True

    assert swap.binds == []  # never bound the shared engine
    assert machine not in p._engine_holds  # and took no membership in it


def test_ladder_overflows_when_a_live_used_pin_equal_group_serves_unwanted_models(
    monkeypatch, tmp_path: Path
) -> None:
    """Pin-equal but serving a model outside the contract: protected while in use."""
    from lilbee.runtime.engine_lock import hold_user_lock

    _swap, machine, built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    _engine_state_file(machine, "embed", pin="pin-a", model="m-unrelated", role="embed")
    holder = hold_user_lock(machine, pid=999_888)  # that foreign fleet is in live use
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root", raising=False)
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    assert built and built[0] == tmp_path / "root" / "data" / "engine"  # overflowed
    holder.release_and_check_last()


# ── Retry-rediscover: a vanished engine gets one ladder re-run ──────


def _embed_launch() -> InstanceLaunch:
    return InstanceLaunch(
        role=WorkerRole.EMBED, argv=["/bin/llama-server"], env_overrides={}, model="m-embed"
    )


def _connection_error() -> Exception:
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    return ProviderError("refused", kind=ProviderErrorKind.CONNECTION)


def test_placeable_demand_drops_roles_the_plan_does_not_place(monkeypatch) -> None:
    # A role dropped by co-placement gets no launch, so it is not wanted; bind
    # then matches a running engine instead of rebuilding it every start. Chat is
    # configured but the plan below places only embed+rerank (chat could not
    # co-tenant), so chat is excluded despite being configured.
    models = {"chat": "m-chat", "embed": "m-embed", "rerank": "m-rerank"}
    monkeypatch.setattr(prov_mod, "_configured_model_for", lambda role: models.get(role.value, ""))
    monkeypatch.setattr(
        planning_mod, "role_model_placeable", lambda _role, _ref, _vram, *, engine: True
    )
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (
                _fake_launch(WorkerRole.EMBED, model="m-embed"),
                _fake_launch(WorkerRole.RERANK, model="m-rerank"),
            )
        ),
    )

    assert prov_mod._placeable_demand(
        LLAMA, engines_for_all_roles(LLAMA), list(WorkerRole)
    ).pairs == {
        (WorkerRole.EMBED, "m-embed"),
        (WorkerRole.RERANK, "m-rerank"),
    }  # chat placed nowhere -> not wanted


def test_demanded_chat_ctx_capped_by_single_device_plan(monkeypatch) -> None:
    # A single-card plan sizes against device totals (residency-independent),
    # so its window is what any rebuild could reach: the cap applies.
    monkeypatch.setattr(cfg, "num_ctx", None)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 65536)
    launch = _fake_launch(WorkerRole.CHAT, ctx=16384)
    launch.est_vram_by_device = {"CUDA0": 1}
    pairs = {(WorkerRole.CHAT, "m-chat")}
    assert prov_mod._demanded_chat_ctx([launch], pairs) == 16384


def test_demanded_chat_ctx_not_capped_by_a_split_plan(monkeypatch) -> None:
    # A tensor-split plan is sized against live free VRAM, which a resident
    # incumbent deflates: capping by it would let any warm engine pass the
    # fits-within check. The demand stays the raw target so a too-small
    # incumbent is replaced.
    monkeypatch.setattr(cfg, "num_ctx", None)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 65536)
    launch = _fake_launch(WorkerRole.CHAT, ctx=4096)
    launch.est_vram_by_device = {"CUDA0": 1, "CUDA1": 1}
    pairs = {(WorkerRole.CHAT, "m-chat")}
    assert prov_mod._demanded_chat_ctx([launch], pairs) == 65536


def test_placeable_demand_is_empty_without_an_engine_binary(monkeypatch) -> None:
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    def _no_binary(*, engines, roles=None, reading=None) -> planning_mod.FleetPlan:
        raise ProviderError("no engine binary", kind=ProviderErrorKind.NOT_FOUND)

    monkeypatch.setattr(planning_mod, "plan_all_launches", _no_binary)

    assert prov_mod._placeable_demand(
        LLAMA, engines_for_all_roles(LLAMA), list(WorkerRole)
    ) == prov_mod._EngineDemand(set(), 0, {}, {})


def test_placeable_demand_propagates_a_real_planning_failure(monkeypatch) -> None:
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    def _wedged(*, engines, roles=None, reading=None) -> planning_mod.FleetPlan:
        raise ProviderError("wedged probe", kind=ProviderErrorKind.SERVER)

    monkeypatch.setattr(planning_mod, "plan_all_launches", _wedged)

    with pytest.raises(ProviderError, match="wedged"):
        prov_mod._placeable_demand(LLAMA, engines_for_all_roles(LLAMA), list(WorkerRole))


def test_placeable_demand_carries_not_installed_skips(monkeypatch) -> None:
    # The demand plan is the only plan a bind or an empty ladder ever runs, so
    # it must carry the not-installed record out for the warm finalizer.
    monkeypatch.setattr(
        planning_mod,
        "plan_all_launches",
        lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
            (), skipped_not_installed={WorkerRole.CHAT: "org/repo/missing-chat.gguf"}
        ),
    )
    demand = prov_mod._placeable_demand(LLAMA, engines_for_all_roles(LLAMA), list(WorkerRole))
    assert demand.pairs == set()
    assert demand.skipped_not_installed == {WorkerRole.CHAT: "org/repo/missing-chat.gguf"}


def test_acquire_engine_records_demand_skips_before_the_ladder(monkeypatch, tmp_path: Path) -> None:
    """Zero installed models: the ladder exits before _plan_and_spawn ever runs,
    and the not-installed record must still land so the warm finalizer can name
    the missing chat model instead of leaving a retry-forever 'not ready'."""
    skips = {WorkerRole.CHAT: "org/repo/missing-chat.gguf"}
    monkeypatch.setattr(
        prov_mod,
        "_placeable_demand",
        lambda engine, engines, roles: prov_mod._EngineDemand(set(), 0, skips, {}),
    )
    monkeypatch.setattr(prov_mod, "engine_pin", lambda: "pin")
    monkeypatch.setattr(prov_mod, "machine_engine_dir", lambda: tmp_path)
    monkeypatch.setattr(prov_mod, "kernel_arbitrates_locks", lambda _d: True)
    p = FleetProvider()
    monkeypatch.setattr(p, "_acquire_in_dir", lambda *a, **kw: False)
    assert p._acquire_engine(tmp_path) is False
    assert p._skipped_not_installed == skips


def test_plan_and_spawn_missing_binary_keeps_demand_skips(monkeypatch, tmp_path: Path) -> None:
    # No engine binary resolves: the quiet no-fleet path must not wipe the
    # demand-time not-installed record the ladder already stored.
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    def _no_binary(engine) -> None:
        raise ProviderError("no engine binary", kind=ProviderErrorKind.NOT_FOUND)

    monkeypatch.setattr(planning_mod, "capture_plan_probe", _no_binary)
    p = FleetProvider()
    p._skipped_not_installed = {WorkerRole.CHAT: "org/repo/missing-chat.gguf"}
    assert p._plan_and_spawn(tmp_path) is False
    assert p._skipped_not_installed == {WorkerRole.CHAT: "org/repo/missing-chat.gguf"}


def _rediscover_over_a_held_dir(monkeypatch, order: list[str]) -> tuple[FleetProvider, MagicMock]:
    """A provider whose chat group uses one held dir; its next build finds no server.

    *order* records the drop, the build and the release.
    """
    p = FleetProvider()
    hold = MagicMock()
    hold.release.side_effect = lambda: order.append("release")
    p._engine_holds = {Path("/e1"): hold}
    p._swaps = {SwapGroup.CHAT: _FakeSwap()}
    with p._lock:
        p._set_group_dir(SwapGroup.CHAT, Path("/e1"))
    real_drop = p._drop_swap_refs

    def _drop(**kwargs: bool) -> None:
        order.append("drop")
        real_drop(**kwargs)

    def _find_nothing(_root: Path) -> bool:
        order.append("build")
        return False

    monkeypatch.setattr(p, "_drop_swap_refs", _drop)
    monkeypatch.setattr(p, "_acquire_engine", _find_nothing)
    return p, hold


def test_rediscover_releases_unused_holds_after_the_retry(monkeypatch) -> None:
    # The ladder skips this provider's own hold, so the holds stay through the
    # retry and only the dirs it left behind are released afterwards.
    order: list[str] = []
    p, _hold = _rediscover_over_a_held_dir(monkeypatch, order)
    calls = {"n": 0}

    def _call() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _connection_error()
        order.append("retry")
        return "ok"

    assert p._with_rediscover(_call) == "ok"
    assert order == ["drop", "build", "retry", "release"]


def test_rediscover_releases_unused_holds_when_the_retry_fails(monkeypatch) -> None:
    order: list[str] = []
    p, _hold = _rediscover_over_a_held_dir(monkeypatch, order)

    def _call() -> str:
        raise _connection_error()

    with pytest.raises(type(_connection_error())):
        p._with_rediscover(_call)
    assert order == ["drop", "build", "release"]
    assert p._engine_holds == {}


def test_a_transport_failure_on_the_rediscover_retry_is_not_responding(monkeypatch) -> None:
    p = FleetProvider()
    monkeypatch.setattr(p, "_drop_swap_refs", lambda **_k: None)
    refused = httpx.ConnectError("refused")

    def _call() -> str:
        raise refused

    with pytest.raises(ProviderError, match="not responding") as caught:
        p._with_rediscover(_call)
    assert caught.value.kind is ProviderErrorKind.CONNECTION
    assert caught.value.__cause__ is refused


def _status_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://127.0.0.1:1/v1/chat/completions")
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError(f"server answered {status}", request=request, response=response)


_MODEL_ERRORS = [
    pytest.param(
        lambda: ProviderError("bad input", kind=ProviderErrorKind.BAD_REQUEST),
        id="provider-error",
    ),
    pytest.param(lambda: ValueError("malformed reply"), id="value-error"),
    pytest.param(lambda: _status_error(500), id="http-status-error"),
]


@pytest.mark.parametrize("make_error", _MODEL_ERRORS)
def test_a_model_error_on_the_rediscover_retry_surfaces_unchanged(
    monkeypatch, make_error: Callable[[], Exception]
) -> None:
    p = FleetProvider()
    monkeypatch.setattr(p, "_drop_swap_refs", lambda **_k: None)
    rejected = make_error()
    calls = {"n": 0}

    def _call() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _connection_error()
        raise rejected

    with pytest.raises(type(rejected), match=str(rejected)) as caught:
        p._with_rediscover(_call)
    assert caught.value is rejected
    assert calls["n"] == 2


@pytest.mark.parametrize("make_error", _MODEL_ERRORS)
def test_a_model_error_after_a_rebuild_surfaces_unchanged(
    monkeypatch, make_error: Callable[[], Exception]
) -> None:
    p = FleetProvider()
    monkeypatch.setattr(p, "_rebuild_role", lambda _role: None)
    rejected = make_error()
    held_port = ProviderError("port held", kind=ProviderErrorKind.CONNECTION)

    def _call() -> str:
        raise rejected

    with pytest.raises(type(rejected), match=str(rejected)) as caught:
        p._retry_rebuilt(_call, WorkerRole.CHAT, held_port)
    assert caught.value is rejected


def test_a_count_whose_engine_did_not_finish_starting_runs_once(monkeypatch) -> None:
    """A warm timeout is not retried, rebuilt or downshifted: each would start the
    same slow launch again."""
    from lilbee.providers.base import WarmTimeoutError

    p = FleetProvider()
    counts: list[str] = []
    rebuilt: list[WorkerRole] = []
    dropped: list[bool] = []
    downshifted: list[WorkerRole] = []

    def _count(text: str) -> int:
        counts.append(text)
        raise WarmTimeoutError("slow", wait_s=120.0)

    monkeypatch.setattr(p, "_count_once", _count)
    monkeypatch.setattr(p, "_rebuild_role", rebuilt.append)
    monkeypatch.setattr(p, "_drop_swap_refs", lambda **_k: dropped.append(True))
    monkeypatch.setattr(
        planning_mod, "record_ctx_downshift", lambda role: downshifted.append(role) or True
    )

    with pytest.raises(WarmTimeoutError):
        p.count_tokens("\n")
    assert counts == ["\n"]
    assert rebuilt == []
    assert dropped == []
    assert downshifted == []


def test_a_transport_failure_after_a_rebuild_is_not_responding(monkeypatch) -> None:
    p = FleetProvider()
    monkeypatch.setattr(p, "_rebuild_role", lambda _role: None)
    refused = httpx.ConnectError("refused")
    held_port = ProviderError("port held", kind=ProviderErrorKind.CONNECTION)

    def _call() -> str:
        raise refused

    with pytest.raises(ProviderError, match="not responding") as caught:
        p._retry_rebuilt(_call, WorkerRole.CHAT, held_port)
    assert caught.value.__cause__ is refused


def test_a_failed_hold_release_after_a_rediscover_keeps_the_retry_result(
    monkeypatch, tmp_path: Path, caplog
) -> None:
    from lilbee.runtime.engine_lock import hold_user_lock

    p, _hold = _rediscover_over_a_held_dir(monkeypatch, [])
    hold = hold_user_lock(tmp_path)
    hold._lock.release()
    fail = MagicMock(side_effect=OSError("lock file gone"))
    monkeypatch.setattr(hold, "_lock", SimpleNamespace(is_locked=True, release=fail))
    p._engine_holds = {Path("/e1"): hold}
    calls = {"n": 0}

    def _call() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _connection_error()
        return "ok"

    assert p._with_rediscover(_call) == "ok"
    fail.assert_called_once()
    assert p._dir_users == {}
    assert f"Releasing the engine hold at {tmp_path} failed" in caplog.text


def test_a_fleet_wait_error_from_the_rediscover_drop_ends_the_retry_uses(monkeypatch) -> None:
    order: list[str] = []
    p, hold = _rediscover_over_a_held_dir(monkeypatch, order)
    # A server stop answers the drop's wait for the running fleet work.
    p._fleet_work = MagicMock()
    p._stopped.set()

    def _call() -> str:
        raise _connection_error()

    with pytest.raises(ProviderError):
        p._with_rediscover(_call)
    assert order == []  # the stop ends the wait before the drop
    assert p._dir_users == {Path("/e1"): 1}  # the group's own use; the retry's ended
    hold.release.assert_not_called()


def test_rediscover_takes_the_config_file_before_the_drop_and_the_build(
    monkeypatch,
) -> None:
    # The drop starts the build, which plans on the settings that the take brought.
    order: list[str] = []
    p, _hold = _rediscover_over_a_held_dir(monkeypatch, order)
    p._config_refresh = lambda: order.append("refresh")
    calls = {"n": 0}

    def _call() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _connection_error()
        order.append("retry")
        return "ok"

    assert p._with_rediscover(_call) == "ok"
    assert order == ["refresh", "drop", "build", "retry", "release"]


def test_a_call_that_succeeds_never_takes_the_config_file() -> None:
    refreshes: list[int] = []
    p = FleetProvider(config_refresh=lambda: refreshes.append(1))
    assert p._with_rediscover(lambda: "ok") == "ok"
    assert refreshes == []


def test_the_routing_provider_hands_the_config_refresh_to_its_fleet() -> None:
    from lilbee.providers.routing_provider import RoutingProvider

    def refresh() -> None:
        return None

    local = RoutingProvider(config_refresh=refresh)._get_local()
    assert isinstance(local, FleetProvider)
    assert local._config_refresh is refresh


def test_rediscover_does_not_close_a_client_a_reader_is_using() -> None:
    # _with_rediscover reaches _drop_swap_refs on any connection blip. A client
    # another thread is mid-embed or mid-stream on must be retired, not closed
    # underneath it; only idle clients close.
    busy, idle = _fake_client(in_flight=1), _fake_client(in_flight=0)
    p = _provider_with_clients({WorkerRole.CHAT: [busy], WorkerRole.EMBED: [idle]})

    p._drop_swap_refs()

    busy.close.assert_not_called()  # still streaming: severing it would kill the read
    assert busy in p._retiring_clients  # kept for a later pass
    idle.close.assert_not_called()  # retired this pass; closes on the next one


def test_connection_failure_rediscovers_once_and_recovers(monkeypatch, tmp_path: Path) -> None:
    _swap, _machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_embed_launch()])
    clients: list[MagicMock] = []

    def _client_factory(_endpoint, _model, **_kw):
        client = _fake_client()
        if not clients:
            client.embed.side_effect = _connection_error()
        else:
            client.embed.return_value = [[1.0]]
        clients.append(client)
        return client

    monkeypatch.setattr(prov_mod, "LlamaServerClient", _client_factory)
    p = FleetProvider()
    assert p.embed(["hello"]) == [[1.0]]
    assert len(clients) == 2  # first pool failed, rediscovery built a second


def test_persistent_connection_failure_raises_after_one_retry(monkeypatch, tmp_path: Path) -> None:
    from lilbee.providers.base import ProviderError

    _swap, _machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_embed_launch()])
    calls: list[int] = []

    def _client_factory(_endpoint, _model, **_kw):
        client = _fake_client()
        client.embed.side_effect = _connection_error()
        calls.append(1)
        return client

    monkeypatch.setattr(prov_mod, "LlamaServerClient", _client_factory)
    p = FleetProvider()
    with pytest.raises(ProviderError):
        p.embed(["hello"])
    assert len(calls) == 2  # exactly one rediscovery, then the error surfaces


def test_non_connection_errors_do_not_rediscover(monkeypatch, tmp_path: Path) -> None:
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    _swap, _machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_embed_launch()])
    calls: list[int] = []

    def _client_factory(_endpoint, _model, **_kw):
        client = _fake_client()
        client.embed.side_effect = ProviderError("boom", kind=ProviderErrorKind.SERVER)
        calls.append(1)
        return client

    monkeypatch.setattr(prov_mod, "LlamaServerClient", _client_factory)
    p = FleetProvider()
    with pytest.raises(ProviderError):
        p.embed(["hello"])
    assert len(calls) == 1  # no ladder re-run for non-connection failures


def _chat_ladder(monkeypatch, tmp_path: Path, client_factory) -> FleetProvider:
    """A ladder-built provider whose chat clients come from *client_factory*."""
    _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    monkeypatch.setattr(prov_mod, "LlamaServerClient", client_factory)
    return FleetProvider()


def test_chat_transport_failure_rediscovers_once_and_recovers(monkeypatch, tmp_path: Path) -> None:
    """A dead llama-swap proxy (raw ConnectError, no HTTP status) still rediscovers.

    A SIGKILLed proxy surfaces as httpx.ConnectError, not as a ProviderError
    carrying a status; rediscovery must classify both as connection failures.
    """
    import httpx

    clients: list[MagicMock] = []

    def _client_factory(_endpoint, _model, **_kw):
        client = _fake_client()
        if not clients:
            client.chat_result.side_effect = httpx.ConnectError("refused")
        else:
            client.chat_result.return_value = "recovered"
        clients.append(client)
        return client

    p = _chat_ladder(monkeypatch, tmp_path, _client_factory)
    assert p.chat([{"role": "user", "content": "hi"}]) == "recovered"
    assert len(clients) == 2  # first pool failed, rediscovery built a second


def test_chat_stream_open_failure_rediscovers_once_and_streams(monkeypatch, tmp_path: Path) -> None:
    """A stream whose open dies on a dead proxy rediscovers before the first frame."""
    import httpx

    def _dead_stream():
        raise httpx.ConnectError("refused")
        yield  # pragma: no cover - unreachable; makes this a generator

    clients: list[MagicMock] = []

    def _client_factory(_endpoint, _model, **_kw):
        client = _fake_client()
        if not clients:
            client.chat_stream_items.return_value = _dead_stream()
        else:
            client.chat_stream_items.return_value = _frames_of("a", "b")
        clients.append(client)
        return client

    p = _chat_ladder(monkeypatch, tmp_path, _client_factory)
    assert list(p.chat([{"role": "user", "content": "hi"}], stream=True)) == ["a", "b"]
    assert len(clients) == 2  # the dead pool was dropped and rebuilt


def test_chat_with_tools_transport_failure_rediscovers_once(monkeypatch, tmp_path: Path) -> None:
    """chat_with_tools gets the same transport-failure rediscovery as chat."""
    import httpx

    clients: list[MagicMock] = []

    def _client_factory(_endpoint, _model, **_kw):
        client = _fake_client()
        if not clients:
            client.chat_tools.side_effect = httpx.ConnectError("refused")
        else:
            client.chat_tools.return_value = "tools-recovered"
        clients.append(client)
        return client

    p = _chat_ladder(monkeypatch, tmp_path, _client_factory)
    assert p.chat_with_tools([{"role": "user", "content": "hi"}], tools=[]) == "tools-recovered"
    assert len(clients) == 2


def test_chat_with_tools_resets_stale_tracker_after_eviction(monkeypatch) -> None:
    """chat_with_tools resets the stale warm tracker after eviction, like chat()."""
    from lilbee.providers.warm_progress import WarmPhase

    client = _fake_client()
    client.chat_tools.return_value = "tools-ok"
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._warm_tracker.begin(WarmLease(), "stale-model")
    p._warm_tracker.ready()
    assert not p.role_ready(WorkerRole.CHAT)

    claims: list[str] = []
    real_claim = p._warm_tracker.claim

    def _record_claim(lease, model_ref):
        claims.append(model_ref)
        return real_claim(lease, model_ref)

    monkeypatch.setattr(p._warm_tracker, "claim", _record_claim)

    p.chat_with_tools([{"role": "user", "content": "hi"}], tools=[])

    snap = p._warm_tracker.snapshot()
    assert snap is not None
    assert snap.phase is WarmPhase.READY
    assert claims == [str(cfg.chat_model)]


def test_chat_with_tools_sends_the_server_a_prompt_that_fits_as_rendered() -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.side_effect = _rendered_count
    client.chat_tools.return_value = "tools-ok"
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2048
    msgs = _tool_convo()

    assert p.chat_with_tools(msgs, tools=[_SEARCH_TOOL], tool_choice="auto") == "tools-ok"

    sent = client.chat_tools.call_args.args[0]
    assert len(sent) < len(msgs)
    assert _rendered_count(sent) <= 896
    assert client.count_chat_prompt_tokens.call_args.kwargs["tool_choice"] == "auto"


def test_chat_sends_the_server_a_prompt_that_fits_as_rendered() -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.side_effect = _rendered_count
    client.chat_result.return_value = "chat-ok"
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    p._chat_ctx = 2048
    msgs = _tool_convo()

    assert p.chat(msgs, tools=[_SEARCH_TOOL], tool_choice="required") == "chat-ok"

    sent = client.chat_result.call_args.args[0]
    assert len(sent) < len(msgs)
    assert _rendered_count(sent) <= 896
    assert client.count_chat_prompt_tokens.call_args.kwargs["tool_choice"] == "required"


def test_chat_stream_sends_the_server_a_prompt_that_fits_as_rendered() -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.side_effect = _rendered_count
    client.chat_stream_items.return_value = _frames_of("a", "b")
    p = _tool_convo_near_budget_provider(client)
    msgs = _tool_convo()

    assert list(p.chat(msgs, stream=True, tools=[_SEARCH_TOOL])) == ["a", "b"]

    sent = client.chat_stream_items.call_args.args[0]
    assert len(sent) < len(msgs)
    assert _rendered_count(sent) <= 896


def _call_chat(p: FleetProvider, entry: str, **kwargs: object) -> object:
    """Call the chat entry point named *entry* with the search tool and the tool convo."""
    if entry == "chat":
        return p.chat(_tool_convo(), tools=[_SEARCH_TOOL], **kwargs)
    return p.chat_with_tools(_tool_convo(), tools=[_SEARCH_TOOL], **kwargs)


@pytest.mark.parametrize("entry", ["chat", "chat_with_tools"])
def test_chat_entry_points_send_the_options_to_the_render(entry: str) -> None:
    client = _fake_client()
    client.count_chat_prompt_tokens.side_effect = _rendered_count
    p = _tool_convo_near_budget_provider(client)

    _call_chat(p, entry, options={"temperature": 0.25})

    assert client.count_chat_prompt_tokens.call_args.kwargs["options"] == {"temperature": 0.25}


@pytest.mark.parametrize("entry", ["chat", "chat_with_tools"])
def test_chat_entry_points_name_the_configured_model_in_an_overflow(
    entry: str, monkeypatch
) -> None:
    from lilbee.providers.base import ProviderError

    monkeypatch.setattr(cfg, "chat_model", "org/repo/configured.gguf")
    client = _fake_client()
    client.count_chat_prompt_tokens.return_value = 5000
    p = _tool_convo_near_budget_provider(client)

    with pytest.raises(ProviderError, match=r"org/repo/configured\.gguf"):
        _call_chat(p, entry)


def test_can_build_engine_false_when_nothing_placeable() -> None:
    assert prov_mod._can_build_engine(set(), engine=LLAMA) is False


def test_can_build_engine_false_when_binary_unresolvable(monkeypatch) -> None:
    # A NOT_FOUND probe failure (no engine binary) is the quiet serve-nothing case.
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    def _boom(engine):
        raise ProviderError("no engine binary", kind=ProviderErrorKind.NOT_FOUND)

    monkeypatch.setattr(planning_mod, "assert_engine_probeable", _boom)
    assert prov_mod._can_build_engine({(WorkerRole.CHAT, "m")}, engine=LLAMA) is False


def test_can_build_engine_true_with_a_placeable_model_and_binary(monkeypatch) -> None:
    monkeypatch.setattr(planning_mod, "assert_engine_probeable", lambda engine: None)
    assert prov_mod._can_build_engine({(WorkerRole.CHAT, "m")}, engine=LLAMA) is True


def test_can_build_engine_false_when_the_probe_raises_oserror(monkeypatch) -> None:
    # A probe OSError (a device node vanished, a broken pipe) is not a viable
    # build; stand down quietly rather than propagate a raw OS error.
    def _oops(engine) -> None:
        raise OSError("device node gone")

    monkeypatch.setattr(planning_mod, "assert_engine_probeable", _oops)
    assert prov_mod._can_build_engine({(WorkerRole.CHAT, "m")}, engine=LLAMA) is False


def test_can_build_engine_propagates_a_wedged_probe(monkeypatch) -> None:
    # A wedged GPU probe / unusable CUDA runtime (not a missing binary) must fail
    # loud here, before any caller stops a replaceable incumbent.
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    def _wedged(engine):
        raise ProviderError("cuda init failed", kind=ProviderErrorKind.CONNECTION)

    monkeypatch.setattr(planning_mod, "assert_engine_probeable", _wedged)
    with pytest.raises(ProviderError) as excinfo:
        prov_mod._can_build_engine({(WorkerRole.CHAT, "m")}, engine=LLAMA)
    assert excinfo.value.kind is ProviderErrorKind.CONNECTION


def test_ladder_does_not_kill_a_replaceable_incumbent_when_the_probe_is_wedged(
    monkeypatch, tmp_path: Path
) -> None:
    """A wedged device probe fails loud BEFORE the stop, sparing the incumbent.

    The build precondition captures the probe, so a wedged GPU probe raises before
    the ladder stops the replaceable incumbent that other members may still hold.
    Were the probe left to _plan_and_spawn (after the stop), the incumbent would be
    killed and the raised error would then skip the overflow, leaving zero engines.
    """
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    real_can_build = prov_mod._can_build_engine  # captured before _install_ladder stubs it
    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(prov_mod, "_can_build_engine", real_can_build)  # exercise the real gate
    monkeypatch.setattr(prov_mod, "engine_readiness", lambda _s, *, now: None)  # bind fails
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))

    def _wedged(engine) -> None:
        raise ProviderError("cuda init failed", kind=ProviderErrorKind.CONNECTION)

    monkeypatch.setattr(planning_mod, "assert_engine_probeable", _wedged)
    # A recorded incumbent with no live users: replaceable, so without the pre-stop
    # gate the ladder would stop it and then hit the wedge in _plan_and_spawn.
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    p = FleetProvider()

    with pytest.raises(ProviderError) as excinfo:
        p._ensure_fleet(list(WorkerRole))

    assert excinfo.value.kind is ProviderErrorKind.CONNECTION  # failed loud
    assert stopped == []  # the incumbent was never stopped


def test_ladder_clears_an_unprobeable_incumbent_before_build(monkeypatch, tmp_path: Path) -> None:
    """A recorded but unprobeable no-user engine is stopped before build, not
    double-built beside. The stop is keyed on the state file, not the probe."""
    _swap, machine, built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(prov_mod, "engine_readiness", lambda _s, *, now: None)  # unprobeable
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    # A recorded engine with no live users (keep_warm orphan): probe fails but the
    # state file exists, so it must be stopped before the fresh build.
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    p = FleetProvider()
    assert p._ensure_fleet(list(WorkerRole)) is True
    assert stopped == [machine]  # cleared the recorded incumbent...
    assert built and built[0] == machine  # ...then built fresh in the same slot


def test_an_old_router_replaces_an_idle_incumbent_with_a_started_engine(
    monkeypatch, tmp_path: Path
) -> None:
    """A llama-swap older than v259 still starts the fleet that replaces a warm engine.

    The incumbent is idle and cannot be bound, so the ladder stops it. The new
    fleet then starts on the old router with the proxy stream alone, which every
    release reads, so the user is never left with no engine.
    """
    from lilbee.providers.fleet import swap_manager as sm

    _swap, machine, _built = _install_ladder(monkeypatch, tmp_path, launches=[_chat_launch()])
    monkeypatch.setattr(prov_mod, "SwapManager", sm.SwapManager)  # the real start
    monkeypatch.setattr(prov_mod, "engine_readiness", lambda _s, *, now: None)  # no bind
    monkeypatch.setattr(prov_mod, "_watch_bound_engine", lambda _dir: None)
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", lambda d: stopped.append(Path(d)))
    monkeypatch.setattr(
        prov_mod, "_configured_model_for", lambda role: "m-chat" if role is WorkerRole.CHAT else ""
    )
    probes = router_reports(monkeypatch, "version: 223 (8c5e40e), built at x\n")
    spawned: list[list[str]] = []
    monkeypatch.setattr(
        sm, "spawn_bound_child", lambda argv, *_a, **_k: spawned.append(argv) or MagicMock(pid=1)
    )
    monkeypatch.setattr(sm.SwapManager, "_await_health", lambda _self: None)
    monkeypatch.setattr(sm, "ensure_engine_reaper", lambda _dir: True)
    monkeypatch.setattr(sm, "reap_stale", lambda _dir, **_kw: None)
    monkeypatch.setattr(sm, "_stop_own_fleet", lambda _cfg, _ports: None)
    _engine_state_file(machine, "chat", pin="pin-a", model="m-chat", role="chat")
    p = FleetProvider()
    try:
        assert p._ensure_fleet(list(WorkerRole)) is True
        assert stopped == [machine]  # the idle incumbent was replaced...
        assert [argv[0] for argv in spawned] == [str(ROUTER)]  # ...by a started engine
        assert probes == [[str(ROUTER), "--version"]]
        (config,) = machine.glob(sm._CONFIG_FILE_GLOB)
        assert json.loads(config.read_text(encoding="utf-8"))["logToStdout"] == "proxy"
    finally:
        for swap in p._swaps.values():
            swap._close_log()


class _FakeWork:
    """Fleet work whose wait reports a set answer and records the bound it was given."""

    def __init__(self, provider: FleetProvider, finished: bool) -> None:
        self.finished = finished
        self.provider = provider
        self.waits: list[float | None] = []
        self.latched: list[bool] = []

    def wait(self, timeout: float | None = None) -> bool:
        self.waits.append(timeout)
        self.latched.append(self.provider._shut_down)
        return self.finished

    def wake(self) -> None:
        """The shutdown wakes each caller that waits for this work."""


@pytest.mark.parametrize("finished", [True, False], ids=["work_ends", "work_is_stuck"])
def test_shutdown_waits_on_the_fleet_work_with_the_latch_set_then_tears_down(
    monkeypatch, finished: bool
) -> None:
    p = _provider_with_clients({WorkerRole.CHAT: [_fake_client()]})
    monkeypatch.setattr(prov_mod, "_SHUTDOWN_WORK_WAIT_S", 7.0)
    released: list[str] = []
    monkeypatch.setattr(p, "_release_engines", lambda **_kw: released.append("released"))
    work = _FakeWork(p, finished)
    p._fleet_work = work  # type: ignore[assignment]

    p.shutdown()

    assert work.waits == [7.0]
    assert work.latched == [True]
    assert released == ["released"]
    assert p._clients == {}


def test_a_second_shutdown_during_the_first_releases_no_hold_twice(tmp_path: Path) -> None:
    p = _provider_with_clients({WorkerRole.CHAT: [_fake_client()]})
    releases: list[str] = []

    class _Hold:
        def release_and_check_last(self) -> bool:
            releases.append("released")
            p.shutdown()  # the other caller arrives while this one holds the release
            return False

    p._engine_holds = {tmp_path: _Hold()}  # type: ignore[dict-item]

    p.shutdown()

    assert releases == ["released"]
    assert p._engine_holds == {}


def test_two_concurrent_shutdowns_release_each_engine_once(monkeypatch, tmp_path: Path) -> None:
    """SIGTERM stops the provider from the lifespan and the signal teardown at once."""
    client = _fake_client()
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    hold = _hold_reporting(True)
    p._engine_holds = {tmp_path: hold}
    monkeypatch.setattr(prov_mod, "kernel_arbitrates_locks", lambda _d: True)
    monkeypatch.setattr(cfg, "keep_engine_warm", False, raising=False)
    in_stop = threading.Event()
    second_is_done = threading.Event()
    stopped: list[Path] = []

    def stop_engine(engine_dir: Path) -> None:
        stopped.append(engine_dir)
        in_stop.set()
        assert second_is_done.wait(10)

    monkeypatch.setattr(prov_mod, "stop_engine", stop_engine)
    first = threading.Thread(target=p.shutdown)
    first.start()
    assert in_stop.wait(10)
    second = threading.Thread(target=p.shutdown)
    second.start()
    second.join(10)
    second_ended_during_the_stop = not second.is_alive()
    second_is_done.set()
    first.join(10)

    assert second_ended_during_the_stop
    assert not first.is_alive()
    assert stopped == [tmp_path]
    hold.release_and_check_last.assert_called_once_with()
    client.close.assert_called_once_with()
    assert p._engine_holds == {}


def test_shutdown_with_no_fleet_work_tears_down_at_once(monkeypatch) -> None:
    p = _provider_with_clients({WorkerRole.CHAT: [_fake_client()]})
    released: list[str] = []
    monkeypatch.setattr(p, "_release_engines", lambda **_kw: released.append("released"))

    p.shutdown()

    assert p._shut_down is True
    assert released == ["released"]

    def test_no_detached_states_means_no_adoption(self, tmp_path) -> None:
        assert FleetProvider()._try_adopt_detached(tmp_path) is False


class TestAReplicaThatCannotLoadLeavesTheRoutingPool:
    """A device that enumerates but cannot allocate fails at model load and
    nowhere else.

    Left healthy, its replica keeps winning the least-in-flight pick, so every
    request goes to the one instance that cannot serve while a sibling on a
    working card sits idle.
    """

    def _fleet(self, swap: _FakeSwap | None = None):
        from lilbee.providers.fleet import provider as provider_mod

        fleet = provider_mod.FleetProvider.__new__(provider_mod.FleetProvider)
        fleet._warm_errors = {}
        fleet._shut_down = False
        fleet._lock = threading.RLock()
        fleet._role_group = {WorkerRole.EMBED: SwapGroup.CHAT} if swap else {}
        fleet._swaps = {SwapGroup.CHAT: swap} if swap else {}
        return fleet

    def test_a_loaded_role_stamps_its_swap_as_ready(self, monkeypatch) -> None:
        from lilbee.providers.fleet import provider as provider_mod

        clients, _ = self._clients(set())
        monkeypatch.setattr(provider_mod, "_warm_role", lambda _r, _c: None)
        swap = _FakeSwap()
        assert self._fleet(swap)._warm_role_clients(WorkerRole.EMBED, clients) is True
        assert swap.ready_records == 1

    def test_a_role_that_never_loads_leaves_its_swap_unstamped(self, monkeypatch) -> None:
        from lilbee.providers.fleet import provider as provider_mod

        clients, _ = self._clients({0, 1})

        def _boom(_role, _client):
            raise RuntimeError("no device could allocate")

        monkeypatch.setattr(provider_mod, "_warm_role", _boom)
        swap = _FakeSwap()
        assert self._fleet(swap)._warm_role_clients(WorkerRole.EMBED, clients) is False
        assert swap.ready_records == 0

    def _clients(self, failing: set[int]):
        from lilbee.providers.fleet.client import LlamaServerClient

        made = []
        for i in range(2):
            client = mock.MagicMock(spec=LlamaServerClient)
            client.healthy = True
            client.index = i
            client.engine_log = None
            made.append(client)
        return made, failing

    def test_the_failing_replica_is_marked_unhealthy(self, monkeypatch) -> None:
        from lilbee.providers.fleet import provider as provider_mod

        clients, _ = self._clients({0})

        def _warm(_role, client):
            if client.index == 0:
                raise RuntimeError("failed to allocate on device 0")

        monkeypatch.setattr(provider_mod, "_warm_role", _warm)
        fleet = self._fleet()

        assert fleet._warm_role_clients(WorkerRole.EMBED, clients) is True

        clients[0].mark_unhealthy.assert_called_once()
        clients[1].mark_healthy.assert_called_once()
        clients[1].mark_unhealthy.assert_not_called()

    def test_a_replica_that_loads_is_returned_to_the_pool(self, monkeypatch) -> None:
        """A previously-failed replica whose device recovered must route again."""
        from lilbee.providers.fleet import provider as provider_mod

        clients, _ = self._clients(set())
        monkeypatch.setattr(provider_mod, "_warm_role", lambda _r, _c: None)
        fleet = self._fleet()

        fleet._warm_role_clients(WorkerRole.EMBED, clients)

        for client in clients:
            client.mark_healthy.assert_called_once()
            client.mark_unhealthy.assert_not_called()

    def test_every_replica_failing_still_reports_the_role_unwarmed(self, monkeypatch) -> None:
        from lilbee.providers.fleet import provider as provider_mod

        clients, _ = self._clients({0, 1})

        def _boom(_role, _client):
            raise RuntimeError("no device could allocate")

        monkeypatch.setattr(provider_mod, "_warm_role", _boom)
        fleet = self._fleet()

        assert fleet._warm_role_clients(WorkerRole.EMBED, clients) is False
        assert "no device could allocate" in str(fleet._warm_errors[WorkerRole.EMBED])
        for client in clients:
            client.mark_unhealthy.assert_called_once()


class TestDownsizedShapeWarning:
    """Adopting a chat engine below the requested shape says so out loud."""

    def test_warns_when_granted_window_is_below_target(
        self, monkeypatch, tmp_path: Path, caplog
    ) -> None:
        launches = [_fake_launch(WorkerRole.CHAT, slots=1, ctx=41472, built_ctx_target=65536)]
        _install_engine(monkeypatch, tmp_path, launches=launches)
        with caplog.at_level("WARNING", logger="lilbee.providers.fleet.planning"):
            FleetProvider()._ensure_fleet(list(WorkerRole))
        warning = "\n".join(r.message for r in caplog.records)
        assert "1 slot" in warning
        assert "41472" in warning
        assert "65536" in warning

    def test_quiet_when_the_granted_shape_meets_the_request(
        self, monkeypatch, tmp_path: Path, caplog
    ) -> None:
        launches = [_fake_launch(WorkerRole.CHAT, slots=4, ctx=65536, built_ctx_target=65536)]
        _install_engine(monkeypatch, tmp_path, launches=launches)
        with caplog.at_level("WARNING", logger="lilbee.providers.fleet.planning"):
            FleetProvider()._ensure_fleet(list(WorkerRole))
        assert not [r for r in caplog.records if "downsized" in r.message]


class TestChatPrefillProgress:
    """The provider exposes the latest chat prefill progress for status surfaces."""

    def test_none_before_any_prefill(self) -> None:
        assert FleetProvider().chat_prefill_progress() is None

    def test_records_and_clears_via_the_client_callback(self) -> None:
        p = FleetProvider()
        p._record_chat_prefill((128, 320))
        assert p.chat_prefill_progress() == (128, 320)
        p._record_chat_prefill((320, 320))
        assert p.chat_prefill_progress() == (320, 320)
        p._record_chat_prefill(None)
        assert p.chat_prefill_progress() is None

    def test_adopt_group_gives_only_the_chat_client_the_prefill_hook(self, monkeypatch) -> None:
        launches = [_fake_launch(WorkerRole.CHAT), _fake_launch(WorkerRole.EMBED)]
        for launch in launches:
            launch.rerank_mode = None
            launch.model_id = launch.role
        captured: dict[WorkerRole, object] = {}

        def _capture(_endpoint, model, **kw):
            captured[model] = kw.get("on_prefill")
            return _fake_client()

        monkeypatch.setattr(prov_mod, "SwapManager", lambda _data_dir, _group: _FakeSwap())
        monkeypatch.setattr(prov_mod, "LlamaServerClient", _capture)
        monkeypatch.setattr(
            planning_mod,
            "plan_all_launches",
            lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(tuple(launches)),
        )
        p = FleetProvider()
        p._ensure_fleet(list(WorkerRole))
        assert captured[WorkerRole.CHAT] == p._record_chat_prefill
        assert captured[WorkerRole.EMBED] is None


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        pytest.param(
            {(WorkerRole.VISION, "m-vision"), (WorkerRole.CHAT, "m-chat")}, 4, id="vision-wanted"
        ),
        pytest.param({(WorkerRole.CHAT, "m-chat")}, 0, id="no-vision"),
    ],
)
def test_demanded_vision_slots_follows_the_configured_concurrency(
    monkeypatch, pairs, expected
) -> None:
    from lilbee.providers.fleet.provider import _demanded_vision_slots

    monkeypatch.setattr(cfg, "vision_ocr_concurrency", 4)
    assert _demanded_vision_slots(pairs) == expected


def test_the_reload_notice_is_none_when_no_reload_ran(monkeypatch) -> None:
    p = _provider_without_preload(monkeypatch)
    assert p.reload_notice() is None


def test_the_reload_notice_says_roles_may_run_the_previous_engine_while_a_reload_runs(
    monkeypatch,
) -> None:
    p = _provider_without_preload(monkeypatch)
    p._swaps = {SwapGroup.CHAT: _FakeSwap()}
    seen: list[str | None] = []
    monkeypatch.setattr(p, "_reload_pass", lambda *a, **k: seen.append(p.reload_notice()))
    p.replan_fleet(wait=True)
    notice = "A change to the engines is being applied; roles may run their previous engine."
    assert seen == [notice]
    assert p.reload_notice() is None


def test_a_failed_reload_leaves_the_notice_until_a_pass_succeeds(
    monkeypatch, ocr_gated_engine
) -> None:
    from lilbee.providers.base import ProviderError

    p = _provider_without_preload(monkeypatch)
    p._ensure_fleet(list(WorkerRole))
    reload_pass = p._reload_pass
    failures = iter([ProviderError("engine refused")])

    def _fail_once(*args, **kwargs) -> None:
        failure = next(failures, None)
        if failure is not None:
            raise failure
        reload_pass(*args, **kwargs)

    monkeypatch.setattr(p, "_reload_pass", _fail_once)
    with pytest.raises(ProviderError, match="engine refused"):
        p.replan_fleet(wait=True)
    assert p.reload_notice() == (
        "The last engine reload failed; a role may still run its previous engine."
    )
    p.replan_fleet(wait=True)
    assert p.reload_notice() is None


def test_the_engine_warning_reads_the_reload_state_not_the_live_setting(monkeypatch) -> None:
    from lilbee.core.health_warnings import WarningCode
    from lilbee.providers.routing_provider import RoutingProvider

    routing = RoutingProvider()
    assert routing.reload_notice() is None
    local = MagicMock()
    local.reload_notice.return_value = "The last engine reload failed; kept."
    local.health_warnings.return_value = []
    routing._local = local
    warnings = routing.health_warnings()
    assert [(w.code, w.message) for w in warnings] == [
        (WarningCode.ENGINE_FALLBACK, "The last engine reload failed; kept.")
    ]


@pytest.fixture
def served(monkeypatch, ocr_gated_engine, tmp_path: Path) -> FleetProvider:
    """A started provider that the engine service reaches as the running server's provider."""
    from lilbee.app import engine_service

    monkeypatch.setattr(cfg, "data_root", tmp_path)
    p = _provider_without_preload(monkeypatch)
    assert p._ensure_fleet(list(WorkerRole))
    empty = SimpleNamespace(source_summary=lambda _n: SimpleNamespace(document_count=0))
    services = SimpleNamespace(provider=p, store=empty)
    monkeypatch.setattr(engine_service, "peek_services", lambda: services)
    return p


def test_a_failed_engine_write_leaves_the_running_role_working_and_says_so(
    monkeypatch, served: FleetProvider
) -> None:
    from lilbee.app import engine_service
    from lilbee.providers.base import ProviderError

    working = served._require_clients(WorkerRole.CHAT)[0]

    def _refuse(*args, **kwargs) -> None:
        raise ProviderError("engine refused")

    monkeypatch.setattr(served, "_reload_pass", _refuse)
    with pytest.raises(engine_service.EngineNotAppliedError, match="Restart lilbee"):
        engine_service.prefer("llama.cpp")
    assert served._require_clients(WorkerRole.CHAT)[0] is working
    assert served.reload_notice() == (
        "The last engine reload failed; a role may still run its previous engine."
    )


def test_two_close_engine_writes_each_return_after_the_second_pass(
    monkeypatch, served: FleetProvider
) -> None:
    from lilbee.app import engine_service

    passes: list[int] = []
    entered, release = threading.Event(), threading.Event()

    def _pass(force=frozenset()) -> None:
        passes.append(1)
        if len(passes) == 1:
            entered.set()
            assert release.wait(10)

    monkeypatch.setattr(served, "_reload_pass", _pass)
    returned: list[str] = []
    writes = [
        threading.Thread(target=lambda: returned.append(engine_service.prefer("llama.cpp")))
        for _ in range(2)
    ]
    writes[0].start()
    assert entered.wait(10)
    writes[1].start()
    deadline = time.monotonic() + 10
    while served._writes_wanted != 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert served._writes_wanted == 2  # the second write queued behind the first pass
    release.set()
    for write in writes:
        write.join(10)
    assert returned == ["llama.cpp", "llama.cpp"]
    assert len(passes) == 2  # the second write ran its own pass, not the first one's
    assert served.reload_notice() is None


def test_an_engine_write_during_a_chat_leaves_the_chat_client_open(
    monkeypatch, served: FleetProvider
) -> None:
    from lilbee.app import engine_service

    streaming = _fake_client(in_flight=1)
    served._clients[WorkerRole.CHAT] = [streaming]
    reload_pass = served._reload_pass
    monkeypatch.setattr(
        served, "_reload_pass", lambda force=frozenset(): reload_pass(frozenset({WorkerRole.CHAT}))
    )
    engine_service.prefer("llama.cpp")
    streaming.close.assert_not_called()
    assert streaming in served._retiring_clients
    assert served._require_clients(WorkerRole.CHAT)[0] is not streaming
    streaming.in_flight = 0
    engine_service.prefer("llama.cpp")  # the next reload closes the finished stream's client
    streaming.close.assert_called_once_with()


class TestDeadServersThroughTheRoutingProvider:
    """The routing provider over a fleet whose replicas listen on no port."""

    @staticmethod
    def _dead_endpoint() -> str:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        return f"http://127.0.0.1:{port}"

    @classmethod
    def _routing(cls, monkeypatch, replicas: int):
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/embed.gguf")
        monkeypatch.setattr(cfg, "chat_model", "org/repo/chat.gguf")
        routing = RoutingProvider()
        fleet = routing._get_local()
        assert isinstance(fleet, FleetProvider)
        pools = {
            role: [
                LlamaServerClient(
                    cls._dead_endpoint(), f"{role.value}-{i}", profile=LLAMA.request_profile(role)
                )
                for i in range(replicas)
            ]
            for role in (WorkerRole.EMBED, WorkerRole.CHAT)
        }
        monkeypatch.setattr(fleet, "_require_clients", lambda role: pools[role])
        monkeypatch.setattr(fleet, "_clients", pools)
        # The fleet start-up layer is out; the clients and their sockets are real.
        monkeypatch.setattr(fleet, "_drop_swap_refs", lambda **_k: None)
        monkeypatch.setattr(routing, "_announce", lambda _role, _ref: None)
        return routing, pools

    @pytest.mark.parametrize("replicas", [1, 2])
    def test_embed_with_every_server_down_is_a_provider_error(self, monkeypatch, replicas) -> None:
        routing, pools = self._routing(monkeypatch, replicas)
        with pytest.raises(ProviderError, match="not responding") as caught:
            routing.embed(["text"])
        assert caught.value.kind is ProviderErrorKind.CONNECTION
        assert not any(client.healthy for client in pools[WorkerRole.EMBED])

    @pytest.mark.parametrize("replicas", [1, 2])
    @pytest.mark.parametrize("stream", [False, True])
    def test_chat_with_every_server_down_is_a_provider_error(
        self, monkeypatch, replicas, stream
    ) -> None:
        routing, _pools = self._routing(monkeypatch, replicas)
        with pytest.raises(ProviderError, match="not responding") as caught:
            routing.chat([{"role": "user", "content": "hi"}], stream=stream)
        assert caught.value.kind is ProviderErrorKind.CONNECTION


_ROLE_ONLY_FRAME = b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'


class _RoleOnlyCuttingServer:
    """A local chat server that sends role-only stream frames, then cuts the connection."""

    def __init__(self, frames: int, how: str) -> None:
        self._frames = frames
        self._how = how
        self.streams = 0
        self._listener = socket.socket()
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(4)
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}"
        threading.Thread(target=self._accept, daemon=True).start()

    def close(self) -> None:
        # shutdown wakes the accept thread on Linux; close alone leaves it blocked.
        with contextlib.suppress(OSError):
            self._listener.shutdown(socket.SHUT_RDWR)
        self._listener.close()

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self._listener.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        # The socket stays open until its reader closes too; a client that hangs up ends both reads.
        reader = conn.makefile("rb")
        length = 0
        while (line := reader.readline()) not in (b"\r\n", b""):
            if line.lower().startswith(b"content-length:"):
                length = int(line.split(b":")[1])
        body = reader.read(length)
        reader.close()
        if b'"stream":true' in body.replace(b" ", b""):
            self.streams += 1
        conn.sendall(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
        )
        for _ in range(self._frames):
            conn.sendall(b"%x\r\n" % len(_ROLE_ONLY_FRAME) + _ROLE_ONLY_FRAME + b"\r\n")
        if self._how == "reset":
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        conn.close()


class TestAStreamCutBeforeAnyText:
    """A chat stream that sends only role frames, then loses its connection."""

    @pytest.mark.parametrize("frames", [1, 3])
    @pytest.mark.parametrize("how", ["reset", "closed"])
    def test_the_cut_is_the_not_responding_error(self, monkeypatch, frames, how) -> None:
        server = _RoleOnlyCuttingServer(frames, how)
        try:
            monkeypatch.setattr(cfg, "chat_model", "org/repo/chat.gguf")
            monkeypatch.setattr(cfg, "embedding_model", "org/repo/embed.gguf")
            routing = RoutingProvider()
            fleet = routing._get_local()
            assert isinstance(fleet, FleetProvider)
            client = LlamaServerClient(
                server.url, "chat-0", profile=LLAMA.request_profile(WorkerRole.CHAT)
            )
            # The fleet start-up layer is out; the client and its socket are real.
            monkeypatch.setattr(fleet, "_require_clients", lambda role: [client])
            monkeypatch.setattr(fleet, "_clients", {WorkerRole.CHAT: [client]})
            monkeypatch.setattr(fleet, "_drop_swap_refs", lambda **_k: None)
            monkeypatch.setattr(routing, "_announce", lambda _role, _ref: None)
            with pytest.raises(ProviderError, match="not responding") as caught:
                list(routing.chat([{"role": "user", "content": "hi"}], stream=True))
            assert caught.value.kind is ProviderErrorKind.CONNECTION
            assert isinstance(caught.value.__cause__, httpx.TransportError)
            assert server.streams == 2  # the first cut is retried once, the second is final
        finally:
            server.close()


_HELLO_TURN = ({"role": "user", "content": "hi"},)


class TestReportsReadAfterTheLoad:
    """A load that a warm or a lazy owner saw reads its engine report on a worker, after READY."""

    def _replica(self, model_id: str, *, in_flight: int = 0, healthy: bool = True) -> MagicMock:
        from lilbee.providers.base import ChatResult, FinishReason

        client = _fake_client(in_flight)
        client.model_id = model_id
        client.healthy = healthy
        client.chat_result.return_value = ChatResult(
            text="ok", tool_calls=(), finish_reason=FinishReason.STOP
        )
        return client

    def _warming(self, monkeypatch) -> tuple[FleetProvider, _FakeSwap]:
        """A provider whose warm loads every replica of a chat and an embed role in one group."""
        monkeypatch.setattr(prov_mod, "_warm_role", lambda _r, _c: None)
        swap = _FakeSwap()
        p = FleetProvider()
        monkeypatch.setattr(p, "_prewarm_chat_weights", lambda: None)
        p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT, WorkerRole.EMBED: SwapGroup.CHAT}
        p._swaps = {SwapGroup.CHAT: swap}
        return p, swap

    def _cold(self, *clients: MagicMock) -> tuple[FleetProvider, _FakeSwap]:
        """A provider whose chat role was unloaded, so the next chat request owns the load."""
        p = _provider_with_clients({WorkerRole.CHAT: list(clients)})
        p._warm_tracker.begin(WarmLease(), "stale-model")
        p._warm_tracker.ready()
        return p, next(iter(p._swaps.values()))

    def _reads_once_settled(self, swap: _FakeSwap) -> list[tuple[list[str], str]]:
        """*swap*'s reads after every report thread started so far has ended.

        The event starts its thread before it returns, so a read it started is joined here.
        """
        for thread in threading.enumerate():
            if thread.name.startswith("fleet-report-"):
                thread.join(timeout=5)
        return swap.loaded_reads

    def test_the_warm_reads_the_replicas_it_warmed(self, monkeypatch) -> None:
        p, swap = self._warming(monkeypatch)
        pools = {
            WorkerRole.EMBED: [self._replica("embed-0"), self._replica("embed-1", healthy=False)]
        }
        p._warm_chain([WorkerRole.EMBED], pools, ((), ()))
        assert swap.read_done.wait(5)
        assert [ids for ids, _thread in swap.loaded_reads] == [["embed-0"]]

    def test_a_failed_warm_reads_nothing(self, monkeypatch) -> None:
        p, swap = self._warming(monkeypatch)
        monkeypatch.setattr(
            prov_mod, "_warm_role", lambda _r, _c: (_ for _ in ()).throw(RuntimeError("x"))
        )
        p._warm_chain([WorkerRole.EMBED], {WorkerRole.EMBED: [self._replica("embed-0")]}, ((), ()))
        assert self._reads_once_settled(swap) == []

    def test_the_warm_thread_does_not_run_the_read(self, monkeypatch) -> None:
        p, swap = self._warming(monkeypatch)
        p._warm_chain([WorkerRole.CHAT], {WorkerRole.CHAT: [self._replica("chat-0")]}, ((), ()))
        assert swap.read_done.wait(5)
        [(ids, thread)] = swap.loaded_reads
        assert ids == ["chat-0"]
        assert thread == "fleet-report-chat"
        assert thread != threading.current_thread().name

    def test_chat_is_ready_and_the_listeners_heard_before_the_read(self, monkeypatch) -> None:
        from lilbee.providers.warm_progress import WarmPhase

        p, swap = self._warming(monkeypatch)
        order: list[object] = []

        def read() -> None:
            order.append(p.warm_progress().phase)
            swap.read_done.set()

        swap.claim_loaded = lambda ids: read  # type: ignore[method-assign]
        listeners = ((), (lambda _r: order.append("spawned"),))
        p._warm_chain([WorkerRole.CHAT], {WorkerRole.CHAT: [self._replica("chat-0")]}, listeners)
        assert swap.read_done.wait(5)
        assert order == ["spawned", WarmPhase.READY]

    def test_a_lazy_load_reads_only_the_replica_that_answered(self) -> None:
        busy, idle = self._replica("chat-0", in_flight=1), self._replica("chat-1")
        p, swap = self._cold(busy, idle)
        p.chat(list(_HELLO_TURN))
        assert swap.read_done.wait(5)
        assert [ids for ids, _thread in swap.loaded_reads] == [["chat-1"]]

    def test_a_lazy_stream_reads_the_replica_that_streamed(self) -> None:
        streaming = self._replica("chat-0")
        streaming.chat_stream_items.return_value = _frames_of("a")
        p, swap = self._cold(streaming)
        list(p.chat(list(_HELLO_TURN), stream=True))
        assert swap.read_done.wait(5)
        assert [ids for ids, _thread in swap.loaded_reads] == [["chat-0"]]

    def test_a_lazy_load_is_ready_before_its_read(self) -> None:
        from lilbee.providers.warm_progress import WarmPhase

        p, swap = self._cold(self._replica("chat-0"))
        phases: list[object] = []

        def read() -> None:
            phases.append(p.warm_progress().phase)
            swap.read_done.set()

        swap.claim_loaded = lambda ids: read  # type: ignore[method-assign]
        p.chat(list(_HELLO_TURN))
        assert swap.read_done.wait(5)
        assert phases == [WarmPhase.READY]

    def test_no_read_runs_on_the_event_loop_or_the_request_thread(self) -> None:
        import asyncio

        p, swap = self._cold(self._replica("chat-0"))

        async def _request() -> str:
            p.chat(list(_HELLO_TURN))
            return threading.current_thread().name

        loop_thread = asyncio.run(_request())
        assert swap.read_done.wait(5)
        [(_ids, thread)] = swap.loaded_reads
        assert thread == "fleet-report-chat"
        assert thread != loop_thread

    def test_a_lazy_load_that_fails_reads_nothing(self) -> None:
        failing = self._replica("chat-0")
        failing.chat_result.side_effect = ProviderError("the model did not load")
        p, swap = self._cold(failing)
        with pytest.raises(ProviderError, match="did not load"):
            p.chat(list(_HELLO_TURN))
        assert self._reads_once_settled(swap) == []

    def test_a_request_that_owns_no_load_reads_nothing(self) -> None:
        p, swap = self._cold(self._replica("chat-0"))
        swap.ready.add(WorkerRole.CHAT)
        p.chat(list(_HELLO_TURN))
        assert self._reads_once_settled(swap) == []

    def test_a_lazy_load_refused_by_one_replica_reads_the_one_that_answered(self) -> None:
        from lilbee.providers.fleet.client import DeviceRefusedError

        refusing, sibling = self._replica("chat-0"), self._replica("chat-1", in_flight=1)
        refusing.chat_result.side_effect = DeviceRefusedError("the model is on the wrong card")
        p, swap = self._cold(refusing, sibling)
        p.chat(list(_HELLO_TURN))
        assert [ids for ids, _thread in self._reads_once_settled(swap)] == [["chat-1"]]

    def test_a_lazy_stream_refused_by_one_replica_reads_the_one_that_streamed(self) -> None:
        from lilbee.providers.fleet.client import DeviceRefusedError

        refusing, sibling = self._replica("chat-0"), self._replica("chat-1", in_flight=1)
        refusing.chat_stream_items.side_effect = DeviceRefusedError("on the wrong card")
        sibling.chat_stream_items.return_value = _frames_of("a")
        p, swap = self._cold(refusing, sibling)
        list(p.chat(list(_HELLO_TURN), stream=True))
        assert [ids for ids, _thread in self._reads_once_settled(swap)] == [["chat-1"]]

    def test_a_lazy_load_that_fails_after_a_replica_answered_reads_nothing(self) -> None:
        answered = self._replica("chat-0")
        p, swap = self._cold(answered)
        with pytest.raises(RuntimeError, match="after the count"), p._lazy_warm_scope():
            prov_mod._note_answered(answered)
            raise RuntimeError("the chat failed after the count")
        assert self._reads_once_settled(swap) == []

    @staticmethod
    def _owns_a_fresh_warm(p: FleetProvider) -> bool:
        """True when a new lazy scope owns the warm: it stamps STARTING on entry."""
        from lilbee.providers.warm_progress import WarmPhase

        with p._lazy_warm_scope():
            snapshot = p._warm_tracker.snapshot()
            return snapshot is not None and snapshot.phase is WarmPhase.STARTING

    @pytest.mark.parametrize("ending", [KeyboardInterrupt, SystemExit, GeneratorExit])
    def test_a_lazy_scope_ended_by_a_base_exception_leaves_the_next_request_the_warm(
        self, ending: type[BaseException]
    ) -> None:
        p, _swap = self._cold(self._replica("chat-0"))
        with pytest.raises(ending), p._lazy_warm_scope():
            raise ending()
        assert p._warm_tracker.snapshot() is None
        assert self._owns_a_fresh_warm(p)

    def test_an_interrupt_while_the_warm_begins_leaves_the_next_request_the_warm(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.providers.warm_progress import WarmPhase

        p, _swap = self._cold(self._replica("chat-0"))
        real_claim = p._warm_tracker.claim
        calls: list[str | None] = []

        def _interrupted_once(lease: WarmLease, model_ref: str | None) -> bool:
            calls.append(model_ref)
            if len(calls) == 1:
                raise KeyboardInterrupt
            return real_claim(lease, model_ref)

        monkeypatch.setattr(p._warm_tracker, "claim", _interrupted_once)
        with pytest.raises(KeyboardInterrupt), p._lazy_warm_scope():
            pytest.fail("the scope body must not run when the warm start is interrupted")
        assert p._warm_tracker.snapshot().phase is WarmPhase.READY  # the stale report, untouched
        assert self._owns_a_fresh_warm(p)
        assert len(calls) == 2

    def test_an_interrupt_in_the_ready_stamp_leaves_the_next_request_the_warm(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        p, _swap = self._cold(self._replica("chat-0"))
        real_ready = p._warm_tracker.ready
        calls: list[None] = []

        def _interrupted_once() -> None:
            calls.append(None)
            if len(calls) == 1:
                raise KeyboardInterrupt
            real_ready()

        monkeypatch.setattr(p._warm_tracker, "ready", _interrupted_once)
        with pytest.raises(KeyboardInterrupt), p._lazy_warm_scope():
            pass
        assert p._warm_tracker.snapshot() is None
        assert self._owns_a_fresh_warm(p)

    def test_an_interrupt_in_the_role_check_after_a_failure_leaves_the_next_request_the_warm(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        p, _swap = self._cold(self._replica("chat-0"))
        calls: list[WorkerRole] = []

        def _interrupted_once(role: WorkerRole) -> bool:
            calls.append(role)
            if len(calls) == 2:  # the first call is the scope's start; the second is the settle
                raise KeyboardInterrupt
            return False

        monkeypatch.setattr(p, "role_ready", _interrupted_once)
        with pytest.raises(KeyboardInterrupt), p._lazy_warm_scope():
            raise RuntimeError("the chat failed")
        assert p._warm_tracker.snapshot() is None
        assert self._owns_a_fresh_warm(p)

    @staticmethod
    def _lock_is_free_to_another_thread(p: FleetProvider) -> bool:
        """True when a second thread can take the provider lock right now."""
        outcome: list[bool] = []

        def _try_lock() -> None:
            took = p._lock.acquire(blocking=False)
            if took:
                p._lock.release()  # the owner thread releases its own hold
            outcome.append(took)

        probe = threading.Thread(target=_try_lock)
        probe.start()
        probe.join()
        return outcome[0]

    def test_the_role_check_after_a_failure_runs_without_the_provider_lock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        p, _swap = self._cold(self._replica("chat-0"))
        free: list[bool] = []
        calls: list[WorkerRole] = []

        def _check(role: WorkerRole) -> bool:
            calls.append(role)
            if len(calls) == 2:  # the first call is the scope's start; the second is the settle
                free.append(self._lock_is_free_to_another_thread(p))
            return False

        monkeypatch.setattr(p, "role_ready", _check)
        with pytest.raises(RuntimeError, match="the chat failed"), p._lazy_warm_scope():
            raise RuntimeError("the chat failed")
        assert free == [True]

    def test_a_request_that_owns_no_warm_skips_the_role_check_and_raises_its_own_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.providers.warm_progress import WarmPhase

        p, _swap = self._cold(self._replica("chat-0"))
        calls: list[WorkerRole] = []

        def _check(role: WorkerRole) -> bool:
            calls.append(role)
            raise OSError("the engine read failed")

        with p._lazy_warm_scope():
            assert p._warm_tracker.snapshot().phase is WarmPhase.STARTING
            monkeypatch.setattr(p, "role_ready", _check)
            with pytest.raises(RuntimeError, match="shared"), p._lazy_warm_scope():
                raise RuntimeError("shared request failed")
        assert calls == []

    @pytest.mark.parametrize(
        ("ending", "role_check_calls"),
        [(None, 0), (KeyboardInterrupt(), 0), (RuntimeError("the chat failed"), 1)],
        ids=["success", "interrupt", "failure"],
    )
    def test_only_the_owner_failure_path_runs_the_role_check(
        self, monkeypatch: pytest.MonkeyPatch, ending: BaseException | None, role_check_calls: int
    ) -> None:
        p, _swap = self._cold(self._replica("chat-0"))
        calls: list[WorkerRole] = []
        real = p.role_ready

        def _counting(role: WorkerRole) -> bool:
            calls.append(role)
            return real(role)

        with contextlib.suppress(KeyboardInterrupt, RuntimeError), p._lazy_warm_scope():
            monkeypatch.setattr(p, "role_ready", _counting)  # after the scope's own start check
            if ending is not None:
                raise ending
        assert len(calls) == role_check_calls

    def test_a_lazy_warm_with_no_chat_replicas_still_stamps_ready(self) -> None:
        from lilbee.providers.warm_progress import WarmPhase

        p, _swap = self._cold(self._replica("chat-0"))
        p._clients.pop(WorkerRole.CHAT, None)
        with p._lazy_warm_scope():
            pass
        snapshot = p._warm_tracker.snapshot()
        assert snapshot is not None
        assert snapshot.phase is WarmPhase.READY

    def test_the_replica_reads_run_without_the_provider_lock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        p, _swap = self._cold(self._replica("chat-0"))
        free: list[bool] = []

        def _reads(role: WorkerRole, loaded: list[LlamaServerClient]) -> None:
            free.append(self._lock_is_free_to_another_thread(p))

        monkeypatch.setattr(p, "_read_reports", _reads)
        with p._lazy_warm_scope():
            pass
        assert free == [True]

    def test_the_answered_list_ends_with_the_lazy_load(self) -> None:
        p, _swap = self._cold(self._replica("chat-0"))
        p.chat(list(_HELLO_TURN))
        assert prov_mod._answered_replicas.get() is None

    def test_the_answered_list_does_not_reach_another_thread(self) -> None:
        seen: list[object] = []
        token = prov_mod._answered_replicas.set([])
        try:
            thread = threading.Thread(target=lambda: seen.append(prov_mod._answered_replicas.get()))
            thread.start()
            thread.join()
        finally:
            prov_mod._answered_replicas.reset(token)
        assert seen == [None]

    def test_the_load_is_claimed_before_the_read_thread_starts(self, monkeypatch) -> None:
        """A downshift that an OOM records after the load, before the read runs, stays."""
        monkeypatch.setattr(cfg, "num_ctx", None, raising=False)
        p, swap = self._cold(self._replica("chat-0"))

        def claim(ids: list[str]) -> Callable[[], None]:
            planning_mod.clear_ctx_downshift(WorkerRole.CHAT)  # what the real claim does
            return lambda: None

        swap.claim_loaded = claim  # type: ignore[method-assign]
        held: list[tuple[Callable[..., None], tuple[object, ...]]] = []
        real_thread = threading.Thread

        class _HeldThread:
            def __init__(self, *, target, args, name, daemon) -> None:
                self._run = (target, args)

            def start(self) -> None:
                held.append(self._run)

        def thread(*args, **kwargs) -> object:
            if str(kwargs.get("name", "")).startswith("fleet-report-"):
                return _HeldThread(**kwargs)
            return real_thread(*args, **kwargs)

        monkeypatch.setattr(threading, "Thread", thread)
        planning_mod.clear_ctx_downshift()
        try:
            planning_mod.record_ctx_downshift(WorkerRole.CHAT)  # the step taken to load
            p.chat(list(_HELLO_TURN))
            planning_mod.record_ctx_downshift(WorkerRole.CHAT)  # an OOM after the load
            [(target, args)] = held
            target(*args)
            assert planning_mod._ctx_downshift_store.steps(WorkerRole.CHAT) == 1
        finally:
            planning_mod.clear_ctx_downshift()

    def test_a_read_that_raises_is_logged_not_left_to_the_thread_hook(
        self, monkeypatch, caplog
    ) -> None:
        p, swap = self._cold(self._replica("chat-0"))

        def failing_read() -> None:
            raise RuntimeError("the report broke")

        swap.claim_loaded = lambda ids: failing_read  # type: ignore[method-assign]
        hooked: list[object] = []
        monkeypatch.setattr(threading, "excepthook", hooked.append)
        with caplog.at_level(logging.WARNING, logger=prov_mod.__name__):
            p.chat(list(_HELLO_TURN))
            self._reads_once_settled(swap)
        assert hooked == []
        assert "memory report could not be read: the report broke" in caplog.text

    def test_a_client_names_its_replica_id(self) -> None:
        client = LlamaServerClient(
            "http://127.0.0.1:1", "chat-3", profile=LLAMA.request_profile(WorkerRole.CHAT)
        )
        assert client.model_id == "chat-3"


class TestAdoptGroupPins:
    """The values adoption hands to each client and to the retiring pool."""

    def test_only_the_chat_client_is_built_to_lift_reasoning(self, monkeypatch) -> None:
        launches = [_fake_launch(WorkerRole.CHAT), _fake_launch(WorkerRole.EMBED)]
        for launch in launches:
            launch.rerank_mode = None
            launch.model_id = launch.role
        lifted: dict[WorkerRole, object] = {}

        def _capture(_endpoint, model, **kw):
            lifted[model] = kw.get("lift_reasoning")
            return _fake_client()

        monkeypatch.setattr(prov_mod, "SwapManager", lambda _data_dir, _group: _FakeSwap())
        monkeypatch.setattr(prov_mod, "LlamaServerClient", _capture)
        monkeypatch.setattr(
            planning_mod,
            "plan_all_launches",
            lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(tuple(launches)),
        )
        FleetProvider()._ensure_fleet(list(WorkerRole))
        assert lifted == {WorkerRole.CHAT: True, WorkerRole.EMBED: False}

    def test_the_old_clients_wait_in_the_dir_of_the_group_they_ran_in(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        launch = _fake_launch(WorkerRole.EMBED)
        swap = _install_engine(monkeypatch, tmp_path, launches=[launch])
        p = FleetProvider()
        old = _fake_client()
        old_dir = tmp_path / "old-engine"
        p._clients = {WorkerRole.EMBED: [old]}
        p._role_group = {WorkerRole.EMBED: SwapGroup.CO_TENANT}
        p._group_dirs = {SwapGroup.CO_TENANT: old_dir}
        retired: list[tuple[tuple, dict]] = []
        monkeypatch.setattr(p, "_retire_clients", lambda *a, **kw: retired.append((a, kw)))
        with p._lock:
            p._adopt_group(SwapGroup.EMBED, swap, [launch])
        assert retired == [(([old], old_dir), {})]

    def test_a_chat_group_gets_no_embed_window_warning(self, monkeypatch, tmp_path: Path) -> None:
        launch = _fake_launch(WorkerRole.CHAT)
        swap = _install_engine(monkeypatch, tmp_path, launches=[launch])
        seen: list[object] = []
        monkeypatch.setattr(planning_mod, "warn_when_chat_downsized", lambda _launch: None)
        monkeypatch.setattr(
            planning_mod,
            "warn_when_embed_window_below_chunk",
            lambda launch, **_: seen.append(launch),
        )
        p = FleetProvider()
        with p._lock:
            p._adopt_group(SwapGroup.CHAT, swap, [launch])
        assert seen == []


class TestEmbedTokenCapPins:
    def test_the_embed_profile_decides_whether_the_engine_reports_its_window(
        self, monkeypatch
    ) -> None:
        _book_of(monkeypatch, TEI)
        real = TEI.request_profile
        monkeypatch.setattr(
            type(TEI),
            "request_profile",
            lambda _self, role: (
                real(role)
                if role is WorkerRole.EMBED
                else dataclasses.replace(real(WorkerRole.EMBED), input_limit_path=None)
            ),
        )
        monkeypatch.setattr(planning_mod, "planned_embed_token_cap", lambda _r, *, engine: 2040)
        assert FleetProvider().embed_token_cap() is None

    def test_the_planned_cap_is_read_through_the_embed_engine(self, monkeypatch) -> None:
        _book_of(monkeypatch, LLAMA)
        engines: list[object] = []

        def _planned(_ref: str, *, engine) -> int:
            engines.append(engine)
            return 8184

        monkeypatch.setattr(planning_mod, "planned_embed_token_cap", _planned)
        assert FleetProvider().embed_token_cap() == 8184
        assert engines == [LLAMA]

    def test_the_routing_provider_asks_for_a_full_read_by_default(self, monkeypatch) -> None:
        routing = TestRoutingProviderEmbedCap._routing_over_a_capped_engine(
            monkeypatch, "org/repo/e.gguf"
        )
        routing.embed_token_cap()
        routing._local.embed_token_cap.assert_called_once_with(known_only=False)


class TestAskedRoles:
    """A plan covers the roles a caller asked for, and a role asked for late replans once."""

    @staticmethod
    def _recording_plan(monkeypatch) -> list[tuple[WorkerRole, ...]]:
        launches = {role: _fake_launch(role) for role in (WorkerRole.EMBED, WorkerRole.CHAT)}
        plans: list[tuple[WorkerRole, ...]] = []

        def _plan(*, engines, roles=None, reading=None) -> planning_mod.FleetPlan:
            assert roles is not None
            plans.append(tuple(roles))
            return planning_mod.FleetPlan(tuple(launches[r] for r in launches if r in roles))

        monkeypatch.setattr(planning_mod, "plan_all_launches", _plan)
        return plans

    def test_a_fleet_started_for_embed_plans_embed_only(self, monkeypatch, tmp_path: Path) -> None:
        _install_engine(monkeypatch, tmp_path, launches=[])
        plans = self._recording_plan(monkeypatch)
        p = FleetProvider()
        assert p._ensure_fleet((WorkerRole.EMBED,)) is True
        assert plans
        assert set(plans) == {(WorkerRole.EMBED,)}
        assert set(p._clients) == {WorkerRole.EMBED}

    def test_an_embed_request_on_a_fresh_provider_plans_embed_only(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        _install_engine(monkeypatch, tmp_path, launches=[])
        plans = self._recording_plan(monkeypatch)
        p = FleetProvider()
        assert p._require_clients(WorkerRole.EMBED)
        assert set(plans) == {(WorkerRole.EMBED,)}
        assert set(p._clients) == {WorkerRole.EMBED}

    def test_a_fleet_emptied_by_a_teardown_is_asked_again_for_the_same_role_only(
        self, monkeypatch
    ) -> None:
        asked: list[tuple[WorkerRole, ...]] = []
        p = FleetProvider()
        monkeypatch.setattr(
            p, "_ensure_fleet", lambda roles, **_k: asked.append(tuple(roles)) or True
        )
        with pytest.raises(ProviderError, match="No embed model server is running"):
            p._require_clients(WorkerRole.EMBED)
        assert asked == [(WorkerRole.EMBED,), (WorkerRole.EMBED,)]

    def test_a_live_embed_only_fleet_covers_part_of_a_peer_that_wants_every_role(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        """The whole-dir bind leaves a partial cover alone; the cover names what is missing."""
        embed_pair = (WorkerRole.EMBED, "model-embed")
        chat_pair = (WorkerRole.CHAT, "model-chat")
        launch = _fake_launch(WorkerRole.EMBED)
        monkeypatch.setattr(
            prov_mod, "_bindable_group", lambda state, pin, demand: (state, [launch], {embed_pair})
        )
        demand = prov_mod._EngineDemand({embed_pair, chat_pair}, 0, {}, {})
        p = FleetProvider()
        states: Any = {SwapGroup.EMBED: SimpleNamespace(pid=1)}
        found = prov_mod._live_cover(states, "pin", demand)
        assert found is not None
        candidates, covered = found
        assert [candidate.group for candidate in candidates] == [SwapGroup.EMBED]
        assert demand.pairs - covered == {chat_pair}
        assert p._bind_all_in_dir(tmp_path, states, "pin", demand) is False
        assert p._swaps == {}

    @staticmethod
    def _fleet_up_for_embed(monkeypatch) -> FleetProvider:
        """A provider whose embed group runs, with the fleet work stubbed out."""
        p = _provider_without_preload(monkeypatch)
        p._swaps = {SwapGroup.EMBED: _FakeSwap()}
        p._role_group = {WorkerRole.EMBED: SwapGroup.EMBED}
        p._asked_roles = {WorkerRole.EMBED}
        monkeypatch.setattr(p, "_start_fleet_work", lambda: MagicMock())
        monkeypatch.setattr(p, "_join_fleet_work", lambda work, **_k: None)
        return p

    def test_a_late_role_is_owed_in_the_hold_that_decides_the_replan(self, monkeypatch) -> None:
        p = self._fleet_up_for_embed(monkeypatch)
        assert p._ensure_fleet((WorkerRole.CHAT,)) is True
        assert WorkerRole.CHAT in p._reload_owed
        assert p._writes_wanted == 1
        # A second caller finds chat asked and returns at once; chat stays owed for it.
        assert p._ensure_fleet((WorkerRole.CHAT,)) is True
        assert WorkerRole.CHAT in p._reload_owed
        assert p._writes_wanted == 1

    def test_a_late_ask_keeps_the_roles_another_pass_already_owes(self, monkeypatch) -> None:
        p = self._fleet_up_for_embed(monkeypatch)
        p._reload_owed = frozenset({WorkerRole.RERANK})
        assert p._ensure_fleet((WorkerRole.CHAT,)) is True
        assert p._reload_owed == frozenset({WorkerRole.RERANK, WorkerRole.CHAT})

    def test_asking_an_asked_role_again_during_a_build_owes_no_pass(self, monkeypatch) -> None:
        p = FleetProvider()
        p._asked_roles = {WorkerRole.EMBED}
        p._fleet_work = MagicMock()
        monkeypatch.setattr(p, "_start_fleet_work", lambda: MagicMock())
        monkeypatch.setattr(p, "_join_fleet_work", lambda work, **_k: None)
        p._ensure_fleet((WorkerRole.EMBED,))
        assert p._writes_wanted == 0

    def test_a_late_ask_for_a_role_with_no_model_plans_nothing(self, monkeypatch) -> None:
        monkeypatch.setattr(
            prov_mod,
            "_configured_model_for",
            lambda role: "" if role is WorkerRole.RERANK else "owner/repo/m.gguf",
        )
        p = self._fleet_up_for_embed(monkeypatch)
        assert p._ensure_fleet((WorkerRole.RERANK,)) is True
        assert p._writes_wanted == 0
        assert p._reload_owed == frozenset()

    def test_a_failed_late_replan_is_planned_again_by_the_next_ask(self, monkeypatch) -> None:
        p = self._fleet_up_for_embed(monkeypatch)

        def _fail(work, **_k) -> None:
            raise ProviderError("The engine reload failed.")

        monkeypatch.setattr(p, "_join_fleet_work", _fail)
        with pytest.raises(ProviderError, match="The engine reload failed"):
            p._ensure_fleet((WorkerRole.CHAT,))
        assert WorkerRole.CHAT not in p._asked_roles
        monkeypatch.setattr(p, "_join_fleet_work", lambda work, **_k: None)
        assert p._ensure_fleet((WorkerRole.CHAT,)) is True
        assert p._writes_wanted == 2
        assert WorkerRole.CHAT in p._asked_roles

    def test_a_role_asked_for_late_replans_once(self, monkeypatch, tmp_path: Path) -> None:
        _install_engine(monkeypatch, tmp_path, launches=[])
        plans = self._recording_plan(monkeypatch)
        p = _provider_without_preload(monkeypatch)
        group = SwapGroup.EMBED
        p._swaps = {group: _FakeSwap()}
        p._role_group = {WorkerRole.EMBED: group}
        p._asked_roles = {WorkerRole.EMBED}

        assert p._ensure_fleet((WorkerRole.EMBED,)) is True
        assert plans == [], "a role already asked for needs no plan"
        assert p._ensure_fleet((WorkerRole.CHAT,)) is True
        assert [set(roles) for roles in plans] == [{WorkerRole.EMBED, WorkerRole.CHAT}]
        assert WorkerRole.CHAT in p._role_group
        assert p._ensure_fleet((WorkerRole.CHAT,)) is True
        assert len(plans) == 1, "the second ask for the same role must not plan again"

    def test_a_role_asked_for_while_the_build_runs_is_planned_after_it(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        _install_engine(monkeypatch, tmp_path, launches=[])
        self._recording_plan(monkeypatch)
        p = _provider_without_preload(monkeypatch)
        with p._lock:
            p._fleet_work = prov_mod.DaemonCall(lambda: None, name="test-work")
        p._ensure_fleet((WorkerRole.CHAT,))
        assert p._writes_wanted == 1, "the build in flight is owed one more pass"

    def test_a_running_role_stays_in_the_plan_without_being_asked(self) -> None:
        p = _provider_with_clients({WorkerRole.RERANK: [_fake_client()]})
        p._asked_roles = {WorkerRole.EMBED}
        assert p._asked() == (WorkerRole.EMBED, WorkerRole.RERANK)

    def test_a_plan_before_any_role_call_covers_every_role(self) -> None:
        assert FleetProvider()._asked() == tuple(WorkerRole)

    def test_a_role_that_a_group_already_serves_needs_no_replan(self, monkeypatch) -> None:
        plans = self._recording_plan(monkeypatch)
        p = _provider_with_clients({WorkerRole.RERANK: [_fake_client()]})
        assert p._ensure_fleet((WorkerRole.RERANK,)) is True
        assert plans == []
        assert p._writes_wanted == 0

    def test_the_warm_up_asks_for_every_role(self, monkeypatch) -> None:
        asked: list[object] = []
        p = FleetProvider()
        monkeypatch.setattr(
            p, "_ensure_fleet", lambda roles, *, bounded=True: asked.append(set(roles)) or True
        )
        monkeypatch.setattr(p, "_preload_roles", lambda roles=None: None)
        monkeypatch.setattr(p, "_finalize_warm_if_chat_never_ran", lambda: None)
        p._warm_up_blocking()
        assert asked == [set(WorkerRole)]

    def test_a_fleet_up_for_fewer_roles_is_not_warm(self, monkeypatch) -> None:
        p = _provider_with_clients({WorkerRole.EMBED: [_fake_client()]})
        p._asked_roles = {WorkerRole.EMBED}
        monkeypatch.setattr(p, "_roles_ready", lambda: True)
        kicked = _stub_warm_thread(monkeypatch)
        p.warm_up_pool()
        assert kicked, "the warm must reach the roles that no command asked for yet"

    def test_a_fleet_up_for_every_role_and_loaded_is_warm(self, monkeypatch) -> None:
        p = _provider_with_clients({WorkerRole.EMBED: [_fake_client()]})
        p._asked_roles = set(WorkerRole)
        monkeypatch.setattr(p, "_roles_ready", lambda: True)
        kicked = _stub_warm_thread(monkeypatch)
        p.warm_up_pool()
        assert kicked == []

    def test_every_plan_call_in_the_source_names_its_roles(self) -> None:
        import ast

        calls = 0
        for path in sorted(Path(prov_mod.__file__).parent.glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                func = node.func if isinstance(node, ast.Call) else None
                name = getattr(func, "attr", getattr(func, "id", ""))
                if name == "plan_all_launches":
                    calls += 1
                    assert any(kw.arg == "roles" for kw in node.keywords), (
                        f"{path.name}:{node.lineno} plans every role"
                    )
        assert calls >= 3


@pytest.mark.parametrize("internal", [True, False])
def test_chat_without_an_answer_raises_only_for_the_users_own_call(internal) -> None:
    reply = ChatResult(text="", tool_calls=(), finish_reason=FinishReason.STOP)
    client = _fake_client()
    client.chat_result.side_effect = NoAnswerError("m gave no answer.", result=reply)
    provider = _provider_with_clients({WorkerRole.CHAT: [client]})
    messages = [{"role": "user", "content": "q"}]
    if internal:
        assert provider.chat(messages, internal=True) is reply
    else:
        with pytest.raises(NoAnswerError):
            provider.chat(messages)


def test_no_count_comes_from_a_model_that_is_not_the_configured_one(monkeypatch) -> None:
    client = _counting_client()
    client.count_chat_text_tokens.return_value = 3
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    monkeypatch.setattr(p, "_chat_serves", lambda wanted: False)
    assert p.count_chat_text_tokens("hello") is None
    client.count_chat_text_tokens.assert_not_called()


def test_an_unreadable_tokenize_reply_leaves_compaction_to_the_estimate() -> None:
    http = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, text="<html></html>")),
        base_url="http://chat0",
    )
    client = LlamaServerClient(
        "http://chat0", "m", http=http, profile=LLAMA.request_profile(WorkerRole.CHAT)
    )
    p = _provider_with_clients({WorkerRole.CHAT: [client]})
    history: list = [{"role": "user", "content": "x" * 900}]
    assert not compaction_due(history, "", max_tokens=1024, count=p.count_chat_text_tokens)


def _numbered_client(serial: int, counts_tokens: bool = True) -> MagicMock:
    client = _fake_client()
    client.serial = serial
    client.counts_tokens = counts_tokens
    return client


def test_embed_count_key_names_the_embed_clients_that_count() -> None:
    p = _provider_with_clients({WorkerRole.EMBED: [_numbered_client(4), _numbered_client(5)]})
    assert p.embed_count_key() == (4, 5)
    p._clients[WorkerRole.EMBED] = [_numbered_client(6)]
    assert p.embed_count_key() == (6,)


def test_embed_count_key_is_none_with_no_embed_client() -> None:
    assert _provider_with_clients({}).embed_count_key() is None


def test_embed_count_key_is_none_when_a_count_is_an_estimate() -> None:
    clients = [_numbered_client(4), _numbered_client(5, counts_tokens=False)]
    assert _provider_with_clients({WorkerRole.EMBED: clients}).embed_count_key() is None


class _TokenizeEngine:
    """A mock engine whose tokenize reply has ``tokens`` ids, or is unreadable or slow."""

    def __init__(self, tokens: int) -> None:
        self.tokens = tokens
        self.broken = False
        self.slow = False
        self.timeouts: list[float] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.timeouts.append(request.extensions["timeout"]["read"])
        if self.slow:
            raise httpx.ReadTimeout("slow", request=request)
        if self.broken:
            return httpx.Response(200, text="<html></html>")
        return httpx.Response(200, json={"tokens": [0] * self.tokens})


def _engine_client(engine: _TokenizeEngine, role: WorkerRole) -> LlamaServerClient:
    http = httpx.Client(transport=httpx.MockTransport(engine), base_url="http://engine")
    return LlamaServerClient(
        "http://engine",
        "m",
        http=http,
        profile=LLAMA.request_profile(role),
        count_gate=ChatCountGate(lambda: True),
    )


@pytest.fixture
def chunk_and_chat_counts(monkeypatch):
    """A routing provider over a fleet with an embed and a chat engine, and its chunk counter."""
    backends: list[Any] = []
    monkeypatch.setattr(tokenizer_module, "_register", backends.append)
    monkeypatch.setattr(count_gate_mod, "_CHAT_COUNT_LIMIT_S", 2.0)
    cfg.embedding_model = "org/embed-GGUF/embed.gguf"
    cfg.chat_model = "org/chat-GGUF/chat.gguf"
    embed, chat = _TokenizeEngine(3), _TokenizeEngine(7)
    fleet = _provider_with_clients(
        {
            WorkerRole.EMBED: [_engine_client(embed, WorkerRole.EMBED)],
            WorkerRole.CHAT: [_engine_client(chat, WorkerRole.CHAT)],
        }
    )
    routing = RoutingProvider()
    routing._local = fleet
    tokenizer_module._ProviderTokenizers().name_for(routing)
    embed.timeouts.clear()
    return routing, backends[-1], embed, chat


def test_a_chat_count_and_a_chunk_count_of_one_text_are_kept_apart(chunk_and_chat_counts) -> None:
    routing, chunks, embed, chat = chunk_and_chat_counts
    assert chunks.count_tokens("two words") == 3
    assert routing.count_chat_text_tokens("two words") == 7
    assert routing.count_chat_text_tokens("two words") == 7
    assert chunks.count_tokens("two words") == 3
    assert (len(embed.timeouts), len(chat.timeouts)) == (1, 2)


def test_a_chat_count_cut_by_its_limit_stores_no_chunk_count(chunk_and_chat_counts) -> None:
    routing, chunks, embed, chat = chunk_and_chat_counts
    chat.slow = True
    with pytest.raises(ProviderError, match="gave no token count"):
        routing.count_chat_text_tokens("two words")
    assert chunks.count_tokens("two words") == 3
    assert len(embed.timeouts) == 1
    assert embed.timeouts != [2.0]
    with pytest.raises(ProviderError, match="a moment ago"):
        routing.count_chat_text_tokens("two words")
    assert len(chat.timeouts) == 1


def test_an_unreadable_embed_reply_is_not_stored_as_a_chunk_count(chunk_and_chat_counts) -> None:
    _, chunks, embed, _ = chunk_and_chat_counts
    embed.broken = True
    with pytest.raises(ProviderError, match="cannot be read"):
        chunks.count_tokens("two words")
    embed.broken = False
    assert chunks.count_tokens("two words") == 3
    assert chunks.count_tokens("two words") == 3
    assert len(embed.timeouts) == 2


class TestAStartReadsTheFreeMemory:
    """Each server start compares what it loads with the memory free at that moment."""

    def _fleet(self, monkeypatch, tmp_path: Path, *, free_gib: int, need_gib: int = 4):
        """A provider whose chat server needs *need_gib* GiB with *free_gib* GiB free."""
        plan = [(_fake_launch(WorkerRole.CHAT), need_gib)]
        free = [free_gib]
        swap = _install_engine(monkeypatch, tmp_path, launches=[])
        monkeypatch.setattr(
            planning_mod,
            "plan_all_launches",
            lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
                (plan[0][0],),
                shared_bytes={WorkerRole.CHAT: plan[0][1] * _LOW_GIB},
                warnable=frozenset({WorkerRole.CHAT}),
            ),
        )
        monkeypatch.setattr(
            planning_mod.model_cache, "free_system_memory", lambda: free[0] * _LOW_GIB
        )
        return FleetProvider(), swap, plan, free

    def _short(self, wanted: int, free: int, model: str = "model-chat"):
        return {WorkerRole.CHAT: LowFreeMemory(wanted * _LOW_GIB, free * _LOW_GIB, model)}

    def test_a_listener_hears_of_a_short_start_before_the_server_loads(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        p, swap, _plan, _free = self._fleet(monkeypatch, tmp_path, free_gib=3)
        heard: list[tuple[WorkerRole, LowFreeMemory, bool]] = []
        p.add_low_memory_listener(
            lambda role, short: heard.append((role, short, bool(swap.started)))
        )
        p._ensure_fleet(list(WorkerRole))
        assert heard == [(WorkerRole.CHAT, self._short(4, 3)[WorkerRole.CHAT], False)]

    def test_the_routing_provider_registers_on_the_local_engine(self, monkeypatch) -> None:
        local = MagicMock()
        routing = RoutingProvider()
        monkeypatch.setattr(routing, "_get_local", lambda: local)
        listener = MagicMock()
        routing.add_low_memory_listener(listener)
        local.add_low_memory_listener.assert_called_once_with(listener)

    def test_the_routing_provider_shows_what_the_local_engine_started_short(self) -> None:
        routing = RoutingProvider()
        assert routing.low_memory() == {}
        routing._local = MagicMock()
        routing._local.low_memory.return_value = self._short(4, 3)
        assert routing.low_memory() == self._short(4, 3)

    def test_a_start_that_fails_records_nothing(self, monkeypatch, tmp_path: Path) -> None:
        p, swap, _plan, _free = self._fleet(monkeypatch, tmp_path, free_gib=3)
        monkeypatch.setattr(swap, "start", MagicMock(side_effect=RuntimeError("no room")))
        with pytest.raises(RuntimeError, match="no room"):
            p._ensure_fleet(list(WorkerRole))
        assert p.low_memory() == {}

    @pytest.mark.parametrize("stop", ["_drop_swap_refs", "shutdown"])
    def test_a_server_that_is_dropped_leaves_no_record(
        self, monkeypatch, tmp_path: Path, stop: str
    ) -> None:
        p, _swap, _plan, _free = self._fleet(monkeypatch, tmp_path, free_gib=3)
        p._ensure_fleet(list(WorkerRole))
        assert p.low_memory() == self._short(4, 3)
        getattr(p, stop)()
        assert p.low_memory() == {}

    def test_a_start_past_the_free_memory_still_starts_and_says_so(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        p, swap, _plan, _free = self._fleet(monkeypatch, tmp_path, free_gib=3)
        p._ensure_fleet(list(WorkerRole))
        assert swap.started
        assert p.low_memory() == self._short(4, 3)

    def test_enough_free_memory_says_nothing(self, monkeypatch, tmp_path: Path) -> None:
        p, swap, _plan, _free = self._fleet(monkeypatch, tmp_path, free_gib=8)
        p._ensure_fleet(list(WorkerRole))
        assert swap.started
        assert p.low_memory() == {}

    def test_a_model_switch_reads_again_after_the_old_server_stops(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        p, swap, plan, _free = self._fleet(monkeypatch, tmp_path, free_gib=8)
        p._ensure_fleet(list(WorkerRole))
        stops_at_read: list[int] = []

        def read() -> int:
            stops_at_read.append(swap.shutdowns)
            return 3 * _LOW_GIB

        monkeypatch.setattr(planning_mod.model_cache, "free_system_memory", read)
        plan[0] = (_fake_launch(WorkerRole.CHAT, model="big"), 6)
        p._reload_pass(force=frozenset({WorkerRole.CHAT}))
        assert stops_at_read == [1]
        assert p.low_memory() == self._short(6, 3, "big")

    def test_a_switch_to_a_model_that_fits_drops_the_warning(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        p, _swap, plan, free = self._fleet(monkeypatch, tmp_path, free_gib=3)
        p._ensure_fleet(list(WorkerRole))
        plan[0] = (_fake_launch(WorkerRole.CHAT, model="small"), 1)
        free[0] = 8
        p._reload_pass(force=frozenset({WorkerRole.CHAT}))
        assert p.low_memory() == {}

    def test_a_reload_of_two_servers_says_each_role_once(self, monkeypatch, tmp_path: Path) -> None:
        both = (WorkerRole.CHAT, WorkerRole.EMBED)
        launches = tuple(_fake_launch(role) for role in both)
        free = [16]
        _install_engine(monkeypatch, tmp_path, launches=[])
        monkeypatch.setattr(
            planning_mod,
            "plan_all_launches",
            lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
                launches,
                shared_bytes=dict.fromkeys(both, 4 * _LOW_GIB),
                warnable=frozenset(both),
            ),
        )
        monkeypatch.setattr(
            planning_mod.model_cache, "free_system_memory", lambda: free[0] * _LOW_GIB
        )
        p = FleetProvider()
        p._ensure_fleet(list(WorkerRole))
        heard: list[WorkerRole] = []
        p.add_low_memory_listener(lambda role, _short: heard.append(role))
        free[0] = 1
        p._reload_pass(force=frozenset(both))
        assert sorted(heard) == sorted(both)

    def test_a_reload_adds_up_two_servers_that_each_fit(self, monkeypatch, tmp_path: Path) -> None:
        both = (WorkerRole.CHAT, WorkerRole.EMBED)
        launches = tuple(_fake_launch(role) for role in both)
        free = [16]
        _install_engine(monkeypatch, tmp_path, launches=[])
        monkeypatch.setattr(
            planning_mod,
            "plan_all_launches",
            lambda *, engines, roles=None, reading=None: planning_mod.FleetPlan(
                launches,
                shared_bytes=dict.fromkeys(both, 4 * _LOW_GIB),
                warnable=frozenset(both),
            ),
        )
        monkeypatch.setattr(
            planning_mod.model_cache, "free_system_memory", lambda: free[0] * _LOW_GIB
        )
        p = FleetProvider()
        p._ensure_fleet(list(WorkerRole))
        needed: list[int] = []
        p.add_low_memory_listener(lambda _role, short: needed.append(short.wanted // _LOW_GIB))
        free[0] = 6
        p._reload_pass(force=frozenset(both))
        assert needed == [8]

    def test_a_server_that_another_process_runs_costs_no_memory(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        p, swap, _plan, _free = self._fleet(monkeypatch, tmp_path, free_gib=1)
        monkeypatch.setattr(p, "_bind_live_peer", lambda *_args: True)
        monkeypatch.setattr(
            planning_mod.model_cache, "free_system_memory", lambda: pytest.fail("free read")
        )
        p._reload_pass()
        assert swap.started == []
        assert p.low_memory() == {}


def _chat_request(client: LlamaServerClient, deadline_s: float | None) -> Coroutine[Any, Any, Any]:
    says = [{"role": "user", "content": "hi"}]
    return client._chat_until_stopped(says, None, deadline_s, None, None)


# More loop turns than a request takes to connect and send its body.
_CANCEL_TURNS = 30
# Only a lost cancel waits this long.
_LOST_CANCEL_S = 30.0


@pytest.mark.parametrize(
    ("role", "request_of"),
    [
        pytest.param(WorkerRole.CHAT, lambda c: _chat_request(c, None), id="chat"),
        pytest.param(WorkerRole.CHAT, lambda c: _chat_request(c, 60.0), id="chat-with-a-deadline"),
        pytest.param(
            WorkerRole.EMBED,
            lambda c: c._post_until_closed("/v1/embeddings", {"model": "m", "input": ["hi"]}),
            id="post",
        ),
    ],
)
def test_a_cancel_in_any_loop_turn_ends_an_engine_request(
    role: WorkerRole, request_of: Callable[[LlamaServerClient], Coroutine[Any, Any, Any]]
) -> None:
    """The engine takes the connection and never answers, so only the cancel ends the request."""

    async def ends_after(turns: int, url: str) -> bool:
        client = LlamaServerClient(url, "m", profile=LLAMA.request_profile(role))
        request = asyncio.ensure_future(request_of(client))
        for _ in range(turns):
            await asyncio.sleep(0)
        request.cancel()
        await asyncio.wait({request}, timeout=_LOST_CANCEL_S)
        return request.cancelled()

    with socket.create_server(("127.0.0.1", 0), backlog=_CANCEL_TURNS) as listener:
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        for turns in range(_CANCEL_TURNS):
            assert asyncio.run(ends_after(turns, url)), f"the cancel after {turns} turns was lost"


def test_a_chat_load_failure_with_no_text_says_that_the_load_did_not_finish() -> None:
    provider = FleetProvider()
    try:
        provider._warm_errors[WorkerRole.CHAT] = ProviderError("")
        assert str(provider._chat_load_failure()) == "The chat model did not finish loading."
    finally:
        provider.shutdown()


@pytest.mark.parametrize(
    ("error", "kind", "advice"),
    [
        (ProviderError, ProviderErrorKind.CAPACITY, ModelAdvice.SMALLER),
        (ProviderError, ProviderErrorKind.ENGINE_MISSING, None),
        (ProviderError, ProviderErrorKind.CONNECTION, None),
        (ProviderError, ProviderErrorKind.UNKNOWN, None),
        (ModelRefusedError, ProviderErrorKind.SERVER, ModelAdvice.PICK),
    ],
)
@pytest.mark.parametrize("route", ["plan", "chat-load", "lazy"])
def test_a_failed_warm_advises_a_model_change_only_when_one_can_help(
    monkeypatch, route, error, kind, advice
) -> None:
    provider = FleetProvider()
    try:
        cause = error("it broke", kind=kind, public_message="it broke for a client")
        if route == "plan":
            provider._fail_warm_unless_ready(cause)
        elif route == "lazy":
            monkeypatch.setattr(provider, "role_ready", lambda _role: False)
            provider._settle_lazy_warm(cause, [])
        else:

            def _dies(*_args) -> None:
                raise cause

            monkeypatch.setattr(provider, "_prewarm_chat_weights", lambda: None)
            monkeypatch.setattr(prov_mod, "_warm_role", _dies)
            provider._warm_chat_role([mock.MagicMock()])
        snap = provider.warm_progress()
        assert snap is not None
        assert snap.phase is WarmPhase.ERROR
        assert snap.advice is advice
        assert "it broke" in full_text(snap.error)
        assert "for a client" not in full_text(snap.error)
        assert "it broke for a client" in str(snap.error)
    finally:
        provider.shutdown()


@pytest.mark.parametrize(
    ("state", "advice"),
    [
        ({"_skipped_not_installed": {WorkerRole.CHAT: "org/m.gguf"}}, ModelAdvice.PICK),
        ({"_refused_roles": {WorkerRole.CHAT: "window too small"}}, ModelAdvice.PICK),
        ({"_engine_refusal": "the engines are in use"}, None),
    ],
    ids=["not-installed", "refused-role", "engine-refusal"],
)
def test_a_warm_that_never_placed_chat_advises_by_its_cause(monkeypatch, state, advice) -> None:
    provider = FleetProvider()
    try:
        monkeypatch.setattr(prov_mod, "_chat_needs_local_engine", lambda: True)
        for name, value in state.items():
            monkeypatch.setattr(provider, name, value)
        lease = WarmLease()
        provider._warm_tracker.begin(lease, "org/m.gguf")
        provider._finalize_warm_if_chat_never_ran()
        snap = provider.warm_progress()
        assert snap is not None
        assert snap.phase is WarmPhase.ERROR
        assert snap.advice is advice
        (reason,) = state.values()
        said = reason if isinstance(reason, str) else reason[WorkerRole.CHAT]
        named = "m.gguf" if "_skipped_not_installed" in state else said
        assert named in full_text(snap.error)
        assert named in str(snap.error)
    finally:
        provider.shutdown()


def test_a_warm_with_no_engine_says_why_to_the_owner_and_to_a_client(monkeypatch) -> None:
    provider = FleetProvider()
    try:
        problem = ProviderError("no engine at /srv/llama", public_message="no engine")
        monkeypatch.setattr(prov_mod, "_chat_needs_local_engine", lambda: True)
        monkeypatch.setattr(provider, "_engine_problem", lambda: problem)
        lease = WarmLease()
        provider._warm_tracker.begin(lease, "org/m.gguf")
        provider._finalize_warm_if_chat_never_ran()
        snap = provider.warm_progress()
        assert snap is not None
        assert snap.advice is None
        assert full_text(snap.error) == "no engine at /srv/llama"
        assert str(snap.error) == "no engine"
    finally:
        provider.shutdown()
