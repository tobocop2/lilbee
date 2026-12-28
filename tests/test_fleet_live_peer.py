"""No process stops a group that has a live user other than itself.

The plan, the ladder, the contract, the reload pass and the user locks are real. The process
layer and the health probe are fake, with four more fakes on the provider: the engine
watcher, the check that a build can proceed, the engine stop, and the check for a recorded
engine. A peer is a user lock under another pid, or a second provider in this process.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from filelock import FileLock

from lilbee.core.config import cfg
from lilbee.providers import engine_params
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import planning as planning_mod
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet import swap_manager as swap_mod
from lilbee.providers.fleet.binary import engine_pin
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.devices import DeviceProbe, FleetDevice
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines import llama as llama_mod
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.provider import FleetProvider, _launches_by_group
from lilbee.providers.fleet.swap_manager import MemberModels, SwapManager, SwapState
from lilbee.providers.roles import WorkerRole
from lilbee.providers.warm_progress import WarmLease
from lilbee.runtime.engine_lock import (
    _BUILD_LOCK_NAME,
    UserLockHold,
    hold_user_lock,
    live_users_exist,
)
from tests._engine_users import as_other_process
from tests._fleet_engines import engines_for_all_roles
from tests.test_fleet_provider import _connection_error, _fake_client, _FakeSwap
from tests.test_fleet_reload_plan import (
    _CHAT_REF,
    _NOTES_CHUNK_SIZE,
    _OTHER_CHAT_REF,
    _apply_settings_write,
    _join_fleet_threads,
    real_planner,
)

__all__ = ["real_planner"]

_PEER_PID = 4_000_001
_RERANK_REF = "BAAI/rr-GGUF/rr-Q8_0.gguf"
_SLOT = "slot"
_PRIVATE = "private"
_OTHER = "other"


class _Box:
    """The engine dirs of one machine: what each dir records, and each stop."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "config-root"
        self.dirs = {name: tmp_path / name for name in (_SLOT, _PRIVATE)}
        for path in self.dirs.values():
            path.mkdir()
        self.slot = self.dirs[_SLOT]
        self.private = self.dirs[_PRIVATE]
        self.records: dict[str, dict[SwapGroup, SwapState]] = {_SLOT: {}, _PRIVATE: {}}
        self.stopped: list[str] = []
        # The model ids that every engine reports as loaded.
        self.loaded: set[str] = set()
        # The model ids that every engine reports as loading.
        self.starting: set[str] = set()
        self.next_pid = 100

    def record(self, engine_dir: Path, group: SwapGroup, launches: list[InstanceLaunch]) -> None:
        """Write the state a real start writes, under a new process id."""
        self.next_pid += 1
        self.records[engine_dir.name][group] = SwapState(
            pid=self.next_pid,
            pgid=1,
            launches=tuple(launch.to_state() for launch in launches),
            engine_pin=engine_pin(),
        )

    def seed_fleet(self, engine_dir: Path) -> dict[SwapGroup, int]:
        """Start the current plan in *engine_dir* as another process; return its pids."""
        for group, launches in _launches_by_group(
            planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))
        ).items():
            self.record(engine_dir, group, list(launches))
        return self.pids(engine_dir)

    def seed_roles(
        self, engine_dir: Path, roles: tuple[WorkerRole, ...], *, chat_ref: str = _CHAT_REF
    ) -> dict[SwapGroup, int]:
        """Start a plan of only *roles* in *engine_dir* as another process; return its pids."""
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(cfg, "chat_model", chat_ref)
            plan = planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA), roles=roles)
        for group, launches in _launches_by_group(plan).items():
            self.record(engine_dir, group, list(launches))
        return self.pids(engine_dir)

    def pids(self, engine_dir: Path) -> dict[SwapGroup, int]:
        return {group: state.pid for group, state in self.records[engine_dir.name].items()}

    def stop_engine(self, engine_dir: Path) -> list[str]:
        self.stopped.append(engine_dir.name)
        self.records[engine_dir.name] = {}
        return []


@pytest.fixture
def box(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Box:
    machine = _Box(tmp_path)
    as_other_process(monkeypatch, lambda path: path.name.startswith(f"{_PEER_PID}-"))

    class _ProcessSwap(_FakeSwap):
        def __init__(self, engine_dir: Path, group: SwapGroup) -> None:
            super().__init__()
            self._dir = engine_dir
            self._group = group

        def bind(self, _state: SwapState) -> bool:
            self.bound = True
            return True

        def start(self, launches: list[InstanceLaunch], **kwargs: object) -> None:
            super().start(launches, **kwargs)
            machine.record(self._dir, self._group, launches)
            self._pid = machine.records[self._dir.name][self._group].pid

        def shutdown(self) -> None:
            super().shutdown()
            held = machine.records[self._dir.name].get(self._group)
            if not self.bound and held is not None and held.pid == self._pid:
                del machine.records[self._dir.name][self._group]

    monkeypatch.setattr(prov_mod, "machine_engine_dir", lambda: machine.slot)
    monkeypatch.setattr(prov_mod, "private_engine_dir", lambda _root: machine.private)
    monkeypatch.setattr(prov_mod, "kernel_arbitrates_locks", lambda _dir: True)
    monkeypatch.setattr(prov_mod, "_watch_bound_engine", lambda _dir: None)
    monkeypatch.setattr(prov_mod, "_can_build_engine", lambda _wanted, _engine: True)
    monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
    monkeypatch.setattr(prov_mod, "SwapManager", _ProcessSwap)
    # A real reaper would outlive the test: it watches until the provider's user lock is gone.
    monkeypatch.setattr(prov_mod, "ensure_engine_reaper", lambda _dir: True)
    monkeypatch.setattr(prov_mod, "stop_engine", machine.stop_engine)
    monkeypatch.setattr(prov_mod, "engine_record_exists", lambda d: bool(machine.records[d.name]))
    monkeypatch.setattr(prov_mod, "_healthy_states", lambda d, **_kw: dict(machine.records[d.name]))
    monkeypatch.setattr(
        prov_mod, "member_models", lambda _state: MemberModels(machine.loaded, machine.starting)
    )
    monkeypatch.setattr(cfg, "keep_engine_warm", False)
    return machine


def _pick_reranker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Configure a reranker that the real planner places."""
    resolve = engine_params.resolve_model_path
    read = llama_mod.read_gguf_metadata
    weights = tmp_path / "rr.gguf"
    weights.write_bytes(b"weights")
    monkeypatch.setattr(
        engine_params,
        "resolve_model_path",
        lambda ref: weights if ref == _RERANK_REF else resolve(ref),
    )
    monkeypatch.setattr(
        llama_mod,
        "read_gguf_metadata",
        lambda path: (
            {"general.architecture": "bert", "bert.context_length": "512"}
            if Path(path) == weights
            else read(path)
        ),
    )
    monkeypatch.setattr(cfg, "reranker_model", _RERANK_REF)


def _process(monkeypatch: pytest.MonkeyPatch) -> FleetProvider:
    provider = FleetProvider()
    # The peer's fleet serves every role, so this process asks for every role too.
    provider._asked_roles = set(WorkerRole)
    monkeypatch.setattr(provider, "_preload_roles", lambda roles=None: None)
    return provider


def _process_asking(monkeypatch: pytest.MonkeyPatch, roles: set[WorkerRole]) -> FleetProvider:
    provider = FleetProvider()
    provider._asked_roles = set(roles)
    monkeypatch.setattr(provider, "_preload_roles", lambda roles=None: None)
    return provider


def _seed_other_chat(box: _Box, engine_dir: Path) -> dict[SwapGroup, int]:
    """A live full fleet whose chat model is not the configured one."""
    return box.seed_roles(engine_dir, tuple(WorkerRole), chat_ref=_OTHER_CHAT_REF)


def _assert_serves_all_from_private(provider: FleetProvider, box: _Box) -> None:
    """The process owns a private fleet with a client for each planned role."""
    assert set(provider._group_dirs.values()) == {box.private}
    assert not any(swap.bound for swap in provider._swaps.values())
    assert list(provider._engine_holds) == [box.private]
    planned = {
        launch.role
        for launch in planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA)).launches
    }
    assert set(provider._clients) == planned
    assert all(provider._clients[role] for role in planned)
    assert set(box.records[_PRIVATE]) == set(provider._swaps)


def test_a_process_that_adds_a_role_extends_the_live_peer_fleet_in_place(
    real_planner, box: _Box, monkeypatch, tmp_path: Path
) -> None:
    peer_pids = box.seed_fleet(box.slot)
    peer_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    _pick_reranker(monkeypatch, tmp_path)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert box.stopped == []
    slot = box.pids(box.slot)
    assert {group: slot[group] for group in peer_pids} == peer_pids
    assert set(slot) == {*peer_pids, SwapGroup.RERANK}
    assert box.records[_PRIVATE] == {}
    assert {group for group, swap in joiner._swaps.items() if swap.bound} == set(peer_pids)
    assert set(joiner._group_dirs.values()) == {box.slot}
    assert WorkerRole.RERANK in joiner._clients
    assert joiner._engine_refusal is None
    joiner.shutdown()
    assert peer_hold.release_and_check_last() is True


def test_a_setting_write_that_adds_a_role_extends_the_live_peer_fleet_in_place(
    real_planner, box: _Box, monkeypatch, tmp_path: Path
) -> None:
    peer_pids = box.seed_fleet(box.slot)
    peer_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert all(swap.bound for swap in joiner._swaps.values())
    _pick_reranker(monkeypatch, tmp_path)
    _apply_settings_write(monkeypatch, joiner, {"reranker_model"})
    assert box.stopped == []
    slot = box.pids(box.slot)
    assert {group: slot[group] for group in peer_pids} == peer_pids
    assert SwapGroup.RERANK in slot
    assert box.records[_PRIVATE] == {}
    assert WorkerRole.RERANK in joiner._clients
    joiner.shutdown()
    assert peer_hold.release_and_check_last() is True


def test_a_dead_group_beside_a_live_peer_is_started_again_beside_the_healthy_groups(
    real_planner, box: _Box, monkeypatch
) -> None:
    box.seed_fleet(box.slot)
    del box.records[_SLOT][SwapGroup.CHAT]
    peer_pids = box.pids(box.slot)
    peer_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert box.stopped == []
    slot = box.pids(box.slot)
    assert {group: slot[group] for group in peer_pids} == peer_pids
    assert SwapGroup.CHAT in slot
    assert box.records[_PRIVATE] == {}
    joiner.shutdown()
    assert peer_hold.release_and_check_last() is True


def test_a_full_private_dir_with_a_live_user_serves_nothing_and_stops_nothing(
    real_planner, box: _Box, monkeypatch, tmp_path: Path
) -> None:
    slot_pids = _seed_other_chat(box, box.slot)
    private_pids = _seed_other_chat(box, box.private)
    holds = [hold_user_lock(d, pid=_PEER_PID) for d in (box.slot, box.private)]
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is False
    assert box.stopped == []
    assert (box.pids(box.slot), box.pids(box.private)) == (slot_pids, private_pids)
    _assert_every_request_names_the_engines_in_use(joiner)
    for hold in holds:
        hold.release_and_check_last()


def test_a_dead_group_in_a_private_dir_with_a_live_user_is_started_again_there(
    real_planner, box: _Box, monkeypatch
) -> None:
    _seed_other_chat(box, box.slot)
    box.seed_fleet(box.private)
    del box.records[_PRIVATE][SwapGroup.CHAT]
    private_pids = box.pids(box.private)
    holds = [hold_user_lock(d, pid=_PEER_PID) for d in (box.slot, box.private)]
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert box.stopped == []
    private = box.pids(box.private)
    assert {group: private[group] for group in private_pids} == private_pids
    assert SwapGroup.CHAT in private
    assert set(joiner._group_dirs.values()) == {box.private}
    joiner.shutdown()
    for hold in holds:
        hold.release_and_check_last()


def test_a_later_acquisition_that_succeeds_drops_the_engines_in_use_message(
    real_planner, box: _Box, monkeypatch
) -> None:
    _seed_other_chat(box, box.slot)
    _seed_other_chat(box, box.private)
    holds = [hold_user_lock(d, pid=_PEER_PID) for d in (box.slot, box.private)]
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is False
    assert joiner._engine_refusal == prov_mod._ENGINES_IN_USE_MESSAGE
    for hold in holds:
        hold.release_and_check_last()
    assert joiner._acquire_engine(box.root) is True
    assert joiner._engine_refusal is None
    joiner.shutdown()


def _assert_every_request_names_the_engines_in_use(joiner: FleetProvider) -> None:
    """Each role's request fails with the engine-in-use cause, never the install line."""
    message = prov_mod._ENGINES_IN_USE_MESSAGE
    assert "LILBEE_ENGINE_DIR" in message
    for role in (WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK):
        with pytest.raises(ProviderError) as raised:
            joiner._require_clients(role)
        assert str(raised.value) == message
        assert "installed and configured" not in str(raised.value)


def test_with_no_live_user_a_new_process_replaces_the_stale_fleet(
    real_planner, box: _Box, monkeypatch, tmp_path: Path
) -> None:
    stale_pids = box.seed_fleet(box.slot)
    _pick_reranker(monkeypatch, tmp_path)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert box.stopped == [_SLOT]
    assert set(joiner._group_dirs.values()) == {box.slot}
    assert not set(box.pids(box.slot).values()) & set(stale_pids.values())
    assert SwapGroup.RERANK in box.records[_SLOT]
    assert box.records[_PRIVATE] == {}
    joiner.shutdown()


def test_with_the_slot_free_a_new_process_binds_the_live_private_fleet(
    real_planner, box: _Box, monkeypatch
) -> None:
    private_pids = box.seed_fleet(box.private)
    peer_hold = hold_user_lock(box.private, pid=_PEER_PID)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert set(joiner._group_dirs.values()) == {box.private}
    assert set(joiner._swaps) == set(private_pids)
    assert all(swap.bound for swap in joiner._swaps.values())
    assert box.records[_SLOT] == {}
    assert box.pids(box.private) == private_pids
    assert list(joiner._engine_holds) == [box.private]
    # The joiner holds a user lock in the private dir, so the peer is not last out.
    assert joiner._engine_holds[box.private].path.exists()
    assert peer_hold.release_and_check_last() is False
    joiner.shutdown()
    assert box.stopped == [_PRIVATE]


def test_with_the_slot_live_a_new_process_binds_the_slot_before_the_private_fleet(
    real_planner, box: _Box, monkeypatch
) -> None:
    slot_pids = box.seed_fleet(box.slot)
    private_pids = box.seed_fleet(box.private)
    holds = [hold_user_lock(d, pid=_PEER_PID) for d in (box.slot, box.private)]
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert set(joiner._group_dirs.values()) == {box.slot}
    assert all(swap.bound for swap in joiner._swaps.values())
    assert list(joiner._engine_holds) == [box.slot]
    assert (box.pids(box.slot), box.pids(box.private)) == (slot_pids, private_pids)
    joiner.shutdown()
    assert box.stopped == []
    for hold in holds:
        assert hold.release_and_check_last() is True


def test_with_the_slot_free_a_private_fleet_that_does_not_match_leads_to_a_slot_build(
    real_planner, box: _Box, monkeypatch, tmp_path: Path
) -> None:
    private_pids = box.seed_fleet(box.private)
    peer_hold = hold_user_lock(box.private, pid=_PEER_PID)
    _pick_reranker(monkeypatch, tmp_path)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert set(joiner._group_dirs.values()) == {box.slot}
    assert not any(swap.bound for swap in joiner._swaps.values())
    assert SwapGroup.RERANK in box.records[_SLOT]
    assert list(joiner._engine_holds) == [box.slot]
    assert box.pids(box.private) == private_pids
    assert box.stopped == []
    joiner.shutdown()
    assert box.pids(box.private) == private_pids
    assert peer_hold.release_and_check_last() is True


def test_a_bind_of_the_private_fleet_stops_a_slot_engine_with_no_live_user(
    real_planner, box: _Box, monkeypatch, tmp_path: Path
) -> None:
    box.seed_fleet(box.slot)
    _pick_reranker(monkeypatch, tmp_path)
    private_pids = box.seed_fleet(box.private)
    peer_hold = hold_user_lock(box.private, pid=_PEER_PID)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert set(joiner._group_dirs.values()) == {box.private}
    assert box.stopped == [_SLOT]
    assert box.records[_SLOT] == {}
    assert box.pids(box.private) == private_pids
    joiner.shutdown()
    assert peer_hold.release_and_check_last() is True


def _assert_builds_in_the_slot_and_leaves_the_private_dir(
    joiner: FleetProvider, box: _Box, private_pids: dict[SwapGroup, int]
) -> None:
    assert joiner._acquire_engine(box.root) is True
    assert set(joiner._group_dirs.values()) == {box.slot}
    assert not any(swap.bound for swap in joiner._swaps.values())
    assert list(joiner._engine_holds) == [box.slot]
    assert box.pids(box.private) == private_pids
    assert box.stopped == []


def test_with_the_slot_free_a_private_fleet_at_a_smaller_num_ctx_leads_to_a_slot_build(
    real_planner, box: _Box, monkeypatch
) -> None:
    monkeypatch.setattr(cfg, "num_ctx", 2048)
    private_pids = box.seed_fleet(box.private)
    monkeypatch.setattr(cfg, "num_ctx", None)
    _assert_builds_in_the_slot_and_leaves_the_private_dir(_process(monkeypatch), box, private_pids)


def test_with_the_slot_free_a_private_fleet_of_another_engine_version_leads_to_a_slot_build(
    real_planner, box: _Box, monkeypatch
) -> None:
    private_pids = box.seed_fleet(box.private)
    box.records[_PRIVATE] = {
        group: dataclasses.replace(state, engine_pin="another-engine-build")
        for group, state in box.records[_PRIVATE].items()
    }
    _assert_builds_in_the_slot_and_leaves_the_private_dir(_process(monkeypatch), box, private_pids)


def test_with_the_slot_free_a_dead_private_fleet_leads_to_a_slot_build(
    real_planner, box: _Box, monkeypatch
) -> None:
    # The pids are gone and the ports are closed: the health probe finds nothing.
    private_pids = box.seed_fleet(box.private)
    monkeypatch.setattr(
        prov_mod,
        "_healthy_states",
        lambda d, **_kw: {} if d == box.private else dict(box.records[d.name]),
    )
    _assert_builds_in_the_slot_and_leaves_the_private_dir(_process(monkeypatch), box, private_pids)


def test_an_overflowed_process_that_writes_a_setting_leaves_the_owner_running(
    real_planner, box: _Box, monkeypatch
) -> None:
    peer_pids = _seed_other_chat(box, box.slot)
    peer_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    moved = box.pids(box.private)[SwapGroup.EMBED]
    kept = box.pids(box.private)[SwapGroup.CHAT]
    cfg.chunk_size = _NOTES_CHUNK_SIZE
    _apply_settings_write(monkeypatch, joiner, {"chunk_size"})
    assert box.stopped == []
    assert box.pids(box.slot) == peer_pids
    assert box.pids(box.private)[SwapGroup.EMBED] != moved
    assert box.pids(box.private)[SwapGroup.CHAT] == kept
    joiner.shutdown()
    assert box.pids(box.slot) == peer_pids
    assert peer_hold.release_and_check_last() is True


def test_an_evicted_owner_that_writes_a_setting_leaves_the_new_owner_running(
    real_planner, box: _Box, monkeypatch
) -> None:
    evicted = _process(monkeypatch)
    assert evicted._acquire_engine(box.root) is True
    assert set(evicted._group_dirs.values()) == {box.slot}
    # Another process took the slot, as after `lilbee engine stop` and a new build.
    new_owner_pids = box.seed_fleet(box.slot)
    new_owner_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    new_owner_chat = box.records[_SLOT][SwapGroup.CHAT]
    cfg.chunk_size = _NOTES_CHUNK_SIZE
    _apply_settings_write(monkeypatch, evicted, {"chunk_size"})
    assert box.stopped == []
    assert box.records[_SLOT][SwapGroup.CHAT] is new_owner_chat
    assert box.pids(box.slot)[SwapGroup.CHAT] == new_owner_pids[SwapGroup.CHAT]
    assert live_users_exist(box.slot) is True
    evicted.shutdown()
    assert box.stopped == []
    assert box.pids(box.slot)[SwapGroup.CHAT] == new_owner_pids[SwapGroup.CHAT]
    assert new_owner_hold.release_and_check_last() is True


def _blip_then(provider: FleetProvider, role: WorkerRole) -> object:
    """Run a call through the rediscover path: a connection failure, then *role*'s pool."""
    calls = {"n": 0}

    def _call() -> object:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _connection_error()
        return provider._require_clients(role)

    return provider._with_rediscover(_call)


def test_a_second_thread_in_the_rediscover_gap_rebuilds_the_slot_and_keeps_the_hold(
    real_planner, box: _Box, monkeypatch
) -> None:
    process = _process(monkeypatch)
    assert process._acquire_engine(box.root) is True
    # The embed group died, so the rediscover finds the slot unbindable.
    del box.records[_SLOT][SwapGroup.EMBED]
    drop = process._drop_swap_refs
    second = threading.Thread(target=process._ensure_fleet, args=(list(WorkerRole),))

    def _drop_then_second_thread(**kwargs: bool) -> None:
        drop(**kwargs)
        if second.ident is None:  # the rediscover drop; shutdown drops again later
            # The drop and the start of the build are one lock hold, so the second
            # thread goes on after it and joins that build.
            second.start()

    monkeypatch.setattr(process, "_drop_swap_refs", _drop_then_second_thread)
    assert _blip_then(process, WorkerRole.EMBED)
    second.join(10)
    assert not second.is_alive()
    assert box.stopped == [_SLOT]
    assert set(process._group_dirs.values()) == {box.slot}
    assert box.records[_PRIVATE] == {}
    assert list(process._engine_holds) == [box.slot]
    # The hold stays taken, so a newcomer sees a live user and cannot evict the slot.
    assert process._engine_holds[box.slot]._lock.is_locked
    process.shutdown()


def test_a_stream_in_flight_through_a_rediscover_keeps_a_peer_from_ending_its_engine(
    real_planner, box: _Box, monkeypatch
) -> None:
    process = _process(monkeypatch)
    assert process._acquire_engine(box.root) is True
    peer_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    stream = _streaming_client()
    process._clients[WorkerRole.CHAT] = [stream]
    frames = stream.chat_stream_items([{"role": "user", "content": "hi"}])
    assert next(frames) == "He"
    assert stream.in_flight == 1
    # The embed group died and the slot's chat now serves another model; the peer keeps the
    # slot, so the retry overflows.
    del box.records[_SLOT][SwapGroup.EMBED]
    box.seed_roles(box.slot, (WorkerRole.CHAT,), chat_ref=_OTHER_CHAT_REF)
    assert _blip_then(process, WorkerRole.EMBED)
    assert set(process._group_dirs.values()) == {box.private}
    assert stream in process._retiring_clients
    assert sorted(process._engine_holds) == sorted([box.slot, box.private])
    own_slot_lock = process._engine_holds[box.slot].path
    assert own_slot_lock.exists()
    assert peer_hold.release_and_check_last() is False
    peer_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    # The stream ends: its last frame takes the retired client's count to zero.
    assert list(frames) == ["llo"]
    assert stream.in_flight == 0
    # The release runs on the thread that ended the stream, before the stream returns.
    assert list(process._engine_holds) == [box.private]
    assert not own_slot_lock.exists()
    assert peer_hold.release_and_check_last() is True
    process.shutdown()


def _streaming_client() -> LlamaServerClient:
    """A real client whose chat stream sends two frames from a mock transport."""
    body = (
        'data: {"choices":[{"delta":{"content":"He"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"llo"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    http = httpx.Client(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, text=body)),
        base_url="http://gpu0",
    )
    client = LlamaServerClient(
        "http://gpu0", "chat-model", http=http, profile=LLAMA.request_profile(WorkerRole.CHAT)
    )
    client._needs_alternation = False
    return client


def test_a_process_that_cannot_build_leaves_a_warm_engine_it_cannot_bind(
    real_planner, box: _Box, monkeypatch
) -> None:
    box.seed_fleet(box.slot)
    warm = dict(box.records[_SLOT])
    cfg.chunk_size = _NOTES_CHUNK_SIZE
    monkeypatch.setattr(prov_mod, "_can_build_engine", lambda _wanted, _engine: False)
    assert _process(monkeypatch)._acquire_engine(box.root) is False
    assert box.stopped == []
    assert box.records[_SLOT] == warm


def test_a_start_kills_only_the_swap_at_this_process_config(
    box: _Box, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kill by config path cannot reach a group that another process started."""
    own_config = SwapManager(box.slot, SwapGroup.EMBED)._config_path
    other_config = box.slot / swap_mod._config_filename(_PEER_PID, SwapGroup.EMBED.value)
    assert own_config != other_config
    own = MagicMock()
    own.cmdline.return_value = ["llama-swap", "-config", str(own_config)]
    other = MagicMock()
    other.cmdline.return_value = ["llama-swap", "-config", str(other_config)]
    monkeypatch.setattr(swap_mod, "_processes_named", lambda _name: iter([own, other]))
    assert swap_mod._swaps_for_config(own_config) == [own]


def test_a_subset_process_binds_and_its_exit_leaves_the_owner_running(
    real_planner, box: _Box, monkeypatch, tmp_path: Path
) -> None:
    _pick_reranker(monkeypatch, tmp_path)
    owner_pids = box.seed_fleet(box.slot)
    assert SwapGroup.RERANK in owner_pids
    owner_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    monkeypatch.setattr(cfg, "reranker_model", "")
    subset = _process(monkeypatch)
    assert subset._acquire_engine(box.root) is True
    assert all(swap.bound for swap in subset._swaps.values())
    assert WorkerRole.RERANK not in subset._clients
    assert list(subset._engine_holds) == [box.slot]
    subset.shutdown()
    assert box.stopped == []
    assert box.pids(box.slot) == owner_pids
    assert owner_hold.release_and_check_last() is True


def test_a_subset_process_that_leaves_last_stops_the_engine(
    real_planner, box: _Box, monkeypatch, tmp_path: Path
) -> None:
    _pick_reranker(monkeypatch, tmp_path)
    box.seed_fleet(box.slot)
    monkeypatch.setattr(cfg, "reranker_model", "")
    subset = _process(monkeypatch)
    assert subset._acquire_engine(box.root) is True
    subset.shutdown()
    assert box.stopped == [_SLOT]


def _warming_process(
    monkeypatch: pytest.MonkeyPatch, chat_ref: str
) -> tuple[FleetProvider, WarmLease]:
    """A process whose chat warm has started, with every local role refused; the lease keeps it."""
    provider = FleetProvider()
    monkeypatch.setattr(
        prov_mod,
        "_configured_model_for",
        lambda role: chat_ref if role is WorkerRole.CHAT else "",
    )
    monkeypatch.setattr(provider, "_unusable_engine_reason", lambda: None)
    provider._engine_refusal = prov_mod._ENGINES_IN_USE_MESSAGE
    lease = WarmLease()
    provider._warm_tracker.begin(lease, chat_ref)
    return provider, lease


def test_a_remote_chat_warm_ignores_the_engines_in_use_refusal(monkeypatch) -> None:
    provider, _lease = _warming_process(monkeypatch, "openai/gpt-x")
    provider._finalize_warm_if_chat_never_ran()
    assert provider._warm_tracker.snapshot() is None


def test_a_local_chat_warm_names_the_engines_in_use_refusal(monkeypatch) -> None:
    from lilbee.providers.warm_progress import WarmPhase

    provider, _lease = _warming_process(monkeypatch, "Org/chat-GGUF/chat-Q4_K_M.gguf")
    provider._finalize_warm_if_chat_never_ran()
    snapshot = provider._warm_tracker.snapshot()
    assert snapshot is not None
    assert snapshot.phase is WarmPhase.ERROR
    assert snapshot.error == prov_mod._ENGINES_IN_USE_MESSAGE


def test_a_remote_chat_model_still_refuses_an_embed_request_with_the_cause(
    real_planner, box: _Box, monkeypatch, tmp_path: Path
) -> None:
    box.seed_fleet(box.slot)
    holds = [hold_user_lock(box.slot, pid=_PEER_PID)]
    _pick_reranker(monkeypatch, tmp_path)
    _nothing_fits_beside_the_live_fleet(monkeypatch)
    monkeypatch.setattr(cfg, "chat_model", "openai/gpt-x")
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is False
    with pytest.raises(ProviderError) as raised:
        joiner._require_clients(WorkerRole.EMBED)
    assert str(raised.value) == prov_mod._ENGINES_IN_USE_MESSAGE
    for hold in holds:
        hold.release_and_check_last()


def _nothing_fits_beside_the_live_fleet(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plan of the missing roles alone places nothing, as on a card the live groups fill."""
    real = planning_mod.plan_all_launches

    def plan(*, engines, roles=None, reading=None):
        if roles is not None and set(roles) != set(WorkerRole):
            return planning_mod.FleetPlan(launches=())
        return real(engines=engines, roles=roles)

    monkeypatch.setattr(planning_mod, "plan_all_launches", plan)


def _live_embed_only_fleet(box: _Box) -> tuple[dict[SwapGroup, int], UserLockHold]:
    """An embed-only fleet in the slot with a live peer user."""
    pids = box.seed_roles(box.slot, (WorkerRole.EMBED,))
    return pids, hold_user_lock(box.slot, pid=_PEER_PID)


def test_a_full_process_beside_a_live_embed_only_fleet_loads_the_embedder_once(
    real_planner, box: _Box, monkeypatch
) -> None:
    embed_pids, peer_hold = _live_embed_only_fleet(box)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert box.stopped == []
    slot = box.pids(box.slot)
    assert slot[SwapGroup.EMBED] == embed_pids[SwapGroup.EMBED]
    assert set(slot) == {SwapGroup.EMBED, SwapGroup.CHAT}
    assert box.records[_PRIVATE] == {}
    assert joiner._swaps[SwapGroup.EMBED].bound
    assert not joiner._swaps[SwapGroup.CHAT].bound
    assert set(joiner._group_dirs.values()) == {box.slot}
    assert set(joiner._clients) == {WorkerRole.CHAT, WorkerRole.EMBED}
    # The new chat group loads beside the live embedder and counts it as a peer.
    (chat_peers,) = joiner._swaps[SwapGroup.CHAT].peers_given
    assert [launch.role for launch in chat_peers] == [WorkerRole.EMBED]
    joiner.shutdown()
    assert peer_hold.release_and_check_last() is True


def test_the_narrow_owner_leaving_does_not_stop_the_slot_under_the_full_process(
    real_planner, box: _Box, monkeypatch
) -> None:
    _embed_pids, owner_hold = _live_embed_only_fleet(box)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert owner_hold.release_and_check_last() is False
    assert box.stopped == []
    assert set(box.pids(box.slot)) == {SwapGroup.EMBED, SwapGroup.CHAT}
    joiner.shutdown()
    assert box.stopped == [_SLOT]


def test_a_full_process_after_the_extender_died_binds_every_group_and_starts_none(
    real_planner, box: _Box, monkeypatch
) -> None:
    _embed_pids, peer_hold = _live_embed_only_fleet(box)
    extender = _process(monkeypatch)
    assert extender._acquire_engine(box.root) is True
    # The extender dies: the kernel drops its user locks, its engines stay up.
    for engine_dir in list(extender._engine_holds):
        extender._engine_holds.pop(engine_dir).release_and_check_last()
    before = box.pids(box.slot)
    newcomer = _process(monkeypatch)
    assert newcomer._acquire_engine(box.root) is True
    assert box.pids(box.slot) == before
    assert box.records[_PRIVATE] == {}
    assert all(swap.bound for swap in newcomer._swaps.values())
    assert set(newcomer._clients) == {WorkerRole.CHAT, WorkerRole.EMBED}
    newcomer.shutdown()
    assert peer_hold.release_and_check_last() is True


def test_a_late_role_binds_the_group_a_peer_already_started(
    real_planner, box: _Box, monkeypatch
) -> None:
    owner = _process_asking(monkeypatch, {WorkerRole.EMBED})
    assert owner._acquire_engine(box.root) is True
    chat_pid = box.seed_roles(box.slot, (WorkerRole.CHAT,))[SwapGroup.CHAT]
    peer_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    owner._ensure_fleet((WorkerRole.CHAT,))
    _join_fleet_threads()
    assert box.pids(box.slot)[SwapGroup.CHAT] == chat_pid
    assert owner._swaps[SwapGroup.CHAT].bound
    assert not owner._swaps[SwapGroup.EMBED].bound
    assert set(owner._clients) == {WorkerRole.CHAT, WorkerRole.EMBED}
    owner.shutdown()
    assert peer_hold.release_and_check_last() is True


def test_a_late_role_starts_its_own_group_when_the_peer_group_serves_another_model(
    real_planner, box: _Box, monkeypatch
) -> None:
    owner = _process_asking(monkeypatch, {WorkerRole.EMBED})
    assert owner._acquire_engine(box.root) is True
    peer_chat = box.seed_roles(box.slot, (WorkerRole.CHAT,), chat_ref=_OTHER_CHAT_REF)
    peer_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    owner._ensure_fleet((WorkerRole.CHAT,))
    _join_fleet_threads()
    assert box.pids(box.slot)[SwapGroup.CHAT] != peer_chat[SwapGroup.CHAT]
    assert not owner._swaps[SwapGroup.CHAT].bound
    owner.shutdown()
    assert peer_hold.release_and_check_last() is True


def test_a_late_role_starts_its_own_group_when_the_peer_group_cannot_be_bound(
    real_planner, box: _Box, monkeypatch
) -> None:
    owner = _process_asking(monkeypatch, {WorkerRole.EMBED})
    assert owner._acquire_engine(box.root) is True
    peer_chat = box.seed_roles(box.slot, (WorkerRole.CHAT,))[SwapGroup.CHAT]
    peer_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    real_bind = prov_mod.SwapManager.bind
    monkeypatch.setattr(
        prov_mod.SwapManager,
        "bind",
        lambda self, state: False if self._group is SwapGroup.CHAT else real_bind(self, state),
    )
    owner._ensure_fleet((WorkerRole.CHAT,))
    _join_fleet_threads()
    assert box.pids(box.slot)[SwapGroup.CHAT] != peer_chat
    owner.shutdown()
    assert peer_hold.release_and_check_last() is True


def test_a_live_group_of_another_chat_model_still_sends_a_full_process_to_a_private_fleet(
    real_planner, box: _Box, monkeypatch
) -> None:
    peer_pids = _seed_other_chat(box, box.slot)
    peer_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert box.pids(box.slot) == peer_pids
    _assert_serves_all_from_private(joiner, box)
    joiner.shutdown()
    assert peer_hold.release_and_check_last() is True


def test_a_live_chat_window_below_the_need_sends_a_full_process_to_a_private_fleet(
    real_planner, box: _Box, monkeypatch
) -> None:
    monkeypatch.setattr(cfg, "num_ctx", 2048)
    peer_pids = box.seed_fleet(box.slot)
    monkeypatch.setattr(cfg, "num_ctx", None)
    peer_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert box.pids(box.slot) == peer_pids
    _assert_serves_all_from_private(joiner, box)
    joiner.shutdown()
    assert peer_hold.release_and_check_last() is True


def test_a_role_that_does_not_fit_beside_the_live_fleet_is_refused_and_nothing_is_started(
    real_planner, box: _Box, monkeypatch
) -> None:
    embed_pids, peer_hold = _live_embed_only_fleet(box)
    _nothing_fits_beside_the_live_fleet(monkeypatch)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is False
    assert joiner._engine_refusal == prov_mod._ENGINES_IN_USE_MESSAGE
    assert box.pids(box.slot) == embed_pids
    assert box.records[_PRIVATE] == {}
    assert joiner._swaps == {}
    assert joiner._engine_holds == {}
    assert box.stopped == []
    # No group was bound, so the snapshot read beside the live groups is dropped.
    assert planning_mod._plan_probe_store.captured() is False
    assert peer_hold.release_and_check_last() is True


def test_a_failed_start_of_the_missing_group_leaves_the_live_group_and_holds_nothing(
    real_planner, box: _Box, monkeypatch
) -> None:
    embed_pids, peer_hold = _live_embed_only_fleet(box)
    real_start = prov_mod.SwapManager.start

    def fail_chat(self, launches, **kwargs):
        if self._group is SwapGroup.CHAT:
            raise RuntimeError("chat start failed")
        real_start(self, launches, **kwargs)

    monkeypatch.setattr(prov_mod.SwapManager, "start", fail_chat)
    joiner = _process(monkeypatch)
    with pytest.raises(RuntimeError, match="chat start failed"):
        joiner._acquire_engine(box.root)
    assert box.pids(box.slot) == embed_pids
    assert box.records[_PRIVATE] == {}
    assert joiner._swaps == {}
    assert joiner._engine_holds == {}
    assert box.stopped == []
    assert peer_hold.release_and_check_last() is True


def test_a_bind_that_fails_before_the_extension_leaves_the_live_group_alone(
    real_planner, box: _Box, monkeypatch
) -> None:
    embed_pids, peer_hold = _live_embed_only_fleet(box)
    monkeypatch.setattr(prov_mod.SwapManager, "bind", lambda self, state: False)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert box.pids(box.slot)[SwapGroup.EMBED] == embed_pids[SwapGroup.EMBED]
    assert joiner._engine_refusal is None
    joiner.shutdown()
    assert peer_hold.release_and_check_last() is True


def test_a_shutdown_while_the_missing_group_plans_starts_nothing(
    real_planner, box: _Box, monkeypatch
) -> None:
    embed_pids, peer_hold = _live_embed_only_fleet(box)
    joiner = _process(monkeypatch)
    real = planning_mod.plan_all_launches

    def plan_then_shut_down(*, engines, roles=None, reading=None):
        joiner._shut_down = True
        return real(engines=engines, roles=roles, reading=reading)

    monkeypatch.setattr(planning_mod, "plan_all_launches", plan_then_shut_down)
    assert joiner._acquire_engine(box.root) is False
    assert box.pids(box.slot) == embed_pids
    assert joiner._swaps == {}
    assert peer_hold.release_and_check_last() is True


def _plan_with_chat_in_a_shared_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plan of chat alone puts it in the co-tenant group, as a plan of a tight card does."""
    real = planning_mod.plan_all_launches

    def plan(*, engines, roles=None, reading=None):
        planned = real(engines=engines, roles=roles)
        if roles is not None and set(roles) == {WorkerRole.CHAT}:
            return dataclasses.replace(planned, swap_classes=(frozenset({WorkerRole.CHAT}),))
        return planned

    monkeypatch.setattr(planning_mod, "plan_all_launches", plan)


def test_a_missing_role_planned_into_a_free_co_tenant_group_starts_it_beside_the_live_group(
    real_planner, box: _Box, monkeypatch
) -> None:
    embed_pids, peer_hold = _live_embed_only_fleet(box)
    _plan_with_chat_in_a_shared_group(monkeypatch)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    slot = box.pids(box.slot)
    assert slot[SwapGroup.EMBED] == embed_pids[SwapGroup.EMBED]
    assert set(slot) == {SwapGroup.EMBED, SwapGroup.CO_TENANT}
    assert joiner._role_group[WorkerRole.CHAT] is SwapGroup.CO_TENANT
    assert box.records[_PRIVATE] == {}
    joiner.shutdown()
    assert peer_hold.release_and_check_last() is True


def test_a_missing_role_planned_into_a_co_tenant_group_that_is_live_overflows(
    real_planner, box: _Box, monkeypatch
) -> None:
    embed_launches = _launches_by_group(
        planning_mod.plan_all_launches(
            engines=engines_for_all_roles(LLAMA), roles=(WorkerRole.EMBED,)
        )
    )[SwapGroup.EMBED]
    box.record(box.slot, SwapGroup.CO_TENANT, list(embed_launches))
    live = box.pids(box.slot)
    peer_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    _plan_with_chat_in_a_shared_group(monkeypatch)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert box.pids(box.slot) == live
    assert set(box.pids(box.private)) == {SwapGroup.CHAT, SwapGroup.EMBED}
    assert box.stopped == []
    joiner.shutdown()
    assert peer_hold.release_and_check_last() is True


def test_the_missing_roles_are_planned_alone_against_the_memory_read_now(
    real_planner, box: _Box, monkeypatch
) -> None:
    _embed_pids, peer_hold = _live_embed_only_fleet(box)
    resident = sum(
        launch.est_vram_bytes
        for launch in planning_mod.plan_all_launches(
            engines=engines_for_all_roles(LLAMA), roles=(WorkerRole.EMBED,)
        ).launches
    )
    assert resident > 0
    live_free = 20 * 1024**3
    live_card = FleetDevice("CUDA", 0, "gpu", 24 * 1024**3, live_free)
    monkeypatch.setattr(
        llama_mod,
        "probe_devices",
        lambda _binary: DeviceProbe([live_card], "Available devices:\n", spoke_protocol=True),
    )
    planning_mod.clear_read_device_cache()
    real = planning_mod.plan_all_launches
    seen: list[tuple[frozenset[WorkerRole], int, planning_mod.FleetPlan]] = []

    def spy(*, engines, roles=None, reading=None):
        plan = real(engines=engines, roles=roles, reading=reading)
        snapshot = planning_mod._plan_probe_store.get(LLAMA.name)
        assert snapshot is not None
        seen.append((frozenset(roles or ()), snapshot.devices[0].free_bytes, plan))
        return plan

    monkeypatch.setattr(planning_mod, "plan_all_launches", spy)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    (extension,) = [entry for entry in seen if entry[0] == {WorkerRole.CHAT}]
    _roles, planned_free, plan = extension
    # The plan sized against the card as the probe read it, with the embedder resident.
    assert planned_free == live_free
    assert [launch.role for launch in plan.launches] == [WorkerRole.CHAT]
    both = real(engines=engines_for_all_roles(LLAMA), roles=(WorkerRole.CHAT, WorkerRole.EMBED))
    charged = {launch.role: launch.est_vram_bytes for launch in both.launches}
    # Chat is charged what a plan of both charges it, and the embedder not at all.
    assert plan.launches[0].est_vram_bytes == charged[WorkerRole.CHAT]
    assert charged[WorkerRole.EMBED] == resident
    # The snapshot of the extension is gone, so a later plan of every role reads the box fresh.
    assert planning_mod._plan_probe_store.captured() is False
    joiner.shutdown()
    assert peer_hold.release_and_check_last() is True


def _resident_bytes(machine: _Box) -> int:
    return sum(
        launch.est_vram_bytes
        for records in machine.records.values()
        for state in records.values()
        for launch in prov_mod.decoded_launches(state) or ()
    )


def _modelled_card(monkeypatch, machine: _Box, total: int) -> None:
    """A card whose free memory is its total less what the recorded groups charge."""

    def probe(_binary):
        free = max(total - _resident_bytes(machine), 0)
        card = FleetDevice("CUDA", 0, "gpu", total, free)
        return DeviceProbe([card], "Available devices:\n", spoke_protocol=True)

    monkeypatch.setattr(llama_mod, "probe_devices", probe)
    planning_mod.clear_read_device_cache()


def _full_need(monkeypatch, tmp_path: Path) -> int:
    """What a plan of every role with a reranker charges the card."""
    _pick_reranker(monkeypatch, tmp_path)
    plan = planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))
    monkeypatch.setattr(cfg, "reranker_model", "")
    return sum(launch.est_vram_bytes for launch in plan.launches)


@pytest.mark.parametrize("slack_gb", [0.5, 1, 2, 4, 6, 10])
def test_a_reranker_added_by_the_extender_keeps_the_groups_it_started(
    real_planner, box: _Box, monkeypatch, tmp_path: Path, slack_gb: float
) -> None:
    full = _full_need(monkeypatch, tmp_path)
    _modelled_card(monkeypatch, box, int(full + slack_gb * 1024**3))
    _embed_pids, peer_hold = _live_embed_only_fleet(box)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    before = box.pids(box.slot)
    assert set(before) == {SwapGroup.EMBED, SwapGroup.CHAT}
    _pick_reranker(monkeypatch, tmp_path)
    _apply_settings_write(monkeypatch, joiner, {"reranker_model"})
    _join_fleet_threads()
    after = box.pids(box.slot)
    assert {group: after[group] for group in before} == before
    assert box.stopped == []
    joiner.shutdown()
    peer_hold.release_and_check_last()


@pytest.mark.parametrize("slack_gb", [0.5, 1, 2])
def test_a_reranker_added_by_a_process_that_built_the_fleet_keeps_its_groups(
    real_planner, box: _Box, monkeypatch, tmp_path: Path, slack_gb: float
) -> None:
    full = _full_need(monkeypatch, tmp_path)
    _modelled_card(monkeypatch, box, int(full + slack_gb * 1024**3))
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    before = box.pids(box.slot)
    assert set(before) == {SwapGroup.EMBED, SwapGroup.CHAT}
    _pick_reranker(monkeypatch, tmp_path)
    _apply_settings_write(monkeypatch, joiner, {"reranker_model"})
    _join_fleet_threads()
    after = box.pids(box.slot)
    assert {group: after[group] for group in before} == before
    joiner.shutdown()


def test_a_setting_that_changes_a_bound_group_of_the_extender_rebinds_and_leaves_the_peer_running(
    real_planner, box: _Box, monkeypatch
) -> None:
    peer_pids, peer_hold = _live_embed_only_fleet(box)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert {swap.bound for swap in joiner._swaps.values()} == {True, False}
    rebinds: list[None] = []
    rebind = FleetProvider._rebind_or_overflow

    def counted(self: FleetProvider) -> list[WorkerRole]:
        rebinds.append(None)
        return rebind(self)

    monkeypatch.setattr(FleetProvider, "_rebind_or_overflow", counted)
    cfg.chunk_size = _NOTES_CHUNK_SIZE
    _apply_settings_write(monkeypatch, joiner, {"chunk_size"})
    _join_fleet_threads()
    assert rebinds == [None]
    assert box.stopped == []
    assert box.pids(box.slot)[SwapGroup.EMBED] == peer_pids[SwapGroup.EMBED]
    assert set(joiner._role_group) >= {WorkerRole.EMBED, WorkerRole.CHAT}
    joiner.shutdown()
    peer_hold.release_and_check_last()


def test_a_stuck_bound_group_of_the_extender_rebinds_and_leaves_the_peer_running(
    real_planner, box: _Box, monkeypatch
) -> None:
    # A server that stopped answering forces its group into the changed set. When
    # this process only binds that group, the pass drains it, cannot stop it, and
    # takes the rebind step; the peer's server keeps running.
    peer_pids, peer_hold = _live_embed_only_fleet(box)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert joiner._swaps[SwapGroup.EMBED].bound
    rebinds: list[None] = []
    rebind = FleetProvider._rebind_or_overflow

    def counted(self: FleetProvider) -> list[WorkerRole]:
        rebinds.append(None)
        return rebind(self)

    monkeypatch.setattr(FleetProvider, "_rebind_or_overflow", counted)
    joiner._forced_roles[WorkerRole.EMBED] = True
    joiner._reload_pass(force=frozenset({WorkerRole.EMBED}))
    _join_fleet_threads()
    assert rebinds == [None]
    assert joiner._stuck_roles == frozenset()
    assert box.stopped == []
    assert box.pids(box.slot)[SwapGroup.EMBED] == peer_pids[SwapGroup.EMBED]
    joiner.shutdown()
    peer_hold.release_and_check_last()


def test_the_extender_records_its_warm_opt_in_against_the_slot(
    real_planner, box: _Box, monkeypatch
) -> None:
    # The peer's hold must stay referenced: a dropped hold frees the lock, and the
    # joiner then builds fresh instead of extending, which marks through another call.
    _peer_pids, peer_hold = _live_embed_only_fleet(box)
    monkeypatch.setattr(cfg, "keep_engine_warm", True)
    marked: list[object] = []
    monkeypatch.setattr(prov_mod, "request_keep_warm", lambda d, *_a, **_k: marked.append(d))
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert {swap.bound for swap in joiner._swaps.values()} == {True, False}
    assert box.slot in marked
    joiner.shutdown()
    peer_hold.release_and_check_last()


def test_a_second_provider_with_another_model_leaves_the_engine_of_the_first(
    real_planner, box: _Box, monkeypatch
) -> None:
    first = _process(monkeypatch)
    assert first._acquire_engine(box.root) is True
    slot_pids = box.pids(box.slot)
    assert slot_pids
    box.stopped.clear()
    monkeypatch.setattr(cfg, "chat_model", _OTHER_CHAT_REF)
    second = _process(monkeypatch)
    assert second._acquire_engine(box.root) is True
    assert box.stopped == []
    assert box.pids(box.slot) == slot_pids
    _assert_serves_all_from_private(second, box)
    second.shutdown()
    assert box.stopped == [_PRIVATE]
    assert box.pids(box.slot) == slot_pids
    first.shutdown()
    assert box.stopped == [_PRIVATE, _SLOT]


def test_a_third_provider_with_a_third_setup_is_refused_and_stops_no_engine(
    real_planner, box: _Box, monkeypatch, tmp_path: Path
) -> None:
    first = _process(monkeypatch)
    assert first._acquire_engine(box.root) is True
    monkeypatch.setattr(cfg, "chat_model", _OTHER_CHAT_REF)
    second = _process(monkeypatch)
    assert second._acquire_engine(box.root) is True
    pids = [box.pids(box.slot), box.pids(box.private)]
    assert all(pids)
    box.stopped.clear()
    monkeypatch.setattr(cfg, "num_ctx", 1024)
    monkeypatch.setattr(cfg, "chat_model", _CHAT_REF)
    _pick_reranker(monkeypatch, tmp_path)
    _nothing_fits_beside_the_live_fleet(monkeypatch)
    third = _process(monkeypatch)
    assert third._acquire_engine(box.root) is False
    assert third._engine_refusal == prov_mod._ENGINES_IN_USE_BY_INSTANCES_MESSAGE
    assert third._engine_holds == {}
    third.shutdown()
    assert box.stopped == []
    assert [box.pids(box.slot), box.pids(box.private)] == pids
    second.shutdown()
    first.shutdown()


def test_a_second_provider_with_the_same_models_shares_the_engine_until_both_close(
    real_planner, box: _Box, monkeypatch
) -> None:
    first = _process(monkeypatch)
    assert first._acquire_engine(box.root) is True
    slot_pids = box.pids(box.slot)
    box.stopped.clear()
    second = _process(monkeypatch)
    assert second._acquire_engine(box.root) is True
    assert box.pids(box.slot) == slot_pids
    assert all(swap.bound for swap in second._swaps.values())
    first.shutdown()
    assert box.stopped == []
    assert second._engine_holds[box.slot].path.exists()
    second.shutdown()
    assert box.stopped == [_SLOT]


def test_two_providers_that_start_together_build_one_engine(
    real_planner, box: _Box, monkeypatch
) -> None:
    providers = [_process(monkeypatch), _process(monkeypatch)]
    together = threading.Barrier(len(providers))
    outcomes: list[bool] = []

    def start(provider: FleetProvider) -> None:
        together.wait(10)
        outcomes.append(provider._acquire_engine(box.root))

    threads = [threading.Thread(target=start, args=(provider,)) for provider in providers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert outcomes == [True, True]
    assert box.records[_PRIVATE] == {}
    bound = [{swap.bound for swap in provider._swaps.values()} for provider in providers]
    assert sorted(bound, key=str) == [{False}, {True}]
    box.stopped.clear()
    providers[0].shutdown()
    assert box.stopped == []
    providers[1].shutdown()
    assert box.stopped == [_SLOT]


def _card_reads(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    """The one card has *free* bytes from now on; a stored plan reading stays."""
    card = FleetDevice("CUDA", 0, "gpu", 24 * 1024**3, free)
    probe = DeviceProbe([card], "Available devices:\n", spoke_protocol=True)
    monkeypatch.setattr(llama_mod, "probe_devices", lambda _binary: probe)
    planning_mod.clear_read_device_cache()


def _room(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    """The next plan reads *free* bytes on the one card."""
    _card_reads(monkeypatch, free)
    planning_mod.clear_plan_probe()


def _need_of_the_plan() -> int:
    plan = planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))
    return sum(launch.est_vram_bytes for launch in plan.launches)


def _slot_models(box: _Box, name: str = _SLOT) -> set[str]:
    """The model ids of the engine in the shared slot, or in the dir *name*."""
    return {
        launch.model_id
        for state in box.records[name].values()
        for launch in prov_mod.decoded_launches(state) or ()
    }


@pytest.mark.parametrize("loaded", [True, False], ids=["loaded", "not-loaded"])
def test_a_second_provider_that_does_not_fit_beside_the_first_is_refused(
    real_planner, box: _Box, monkeypatch, loaded: bool
) -> None:
    first = _process(monkeypatch)
    assert first._acquire_engine(box.root) is True
    slot_pids = box.pids(box.slot)
    first_need = _need_of_the_plan()
    if loaded:
        box.loaded = _slot_models(box)
    monkeypatch.setattr(cfg, "chat_model", _OTHER_CHAT_REF)
    # The second plan fits the free memory, but not with the models that the first still loads.
    _room(monkeypatch, first_need + _need_of_the_plan() - 1)
    second = _process(monkeypatch)
    assert second._acquire_engine(box.root) is loaded
    assert box.stopped == []
    assert box.pids(box.slot) == slot_pids
    if not loaded:
        assert box.records[_PRIVATE] == {}
        assert second._engine_holds == {}
        with pytest.raises(ProviderError, match="of another lilbee instance in this program"):
            second._require_clients(WorkerRole.EMBED)
    second.shutdown()
    first.shutdown()


def _before_the_plan(monkeypatch: pytest.MonkeyPatch, event: Callable[[], None]) -> None:
    real = planning_mod.plan_all_launches

    def plan(**kwargs: Any) -> planning_mod.FleetPlan:
        event()
        return real(**kwargs)

    monkeypatch.setattr(planning_mod, "plan_all_launches", plan)


def _during_the_plan(monkeypatch: pytest.MonkeyPatch, event: Callable[[], None]) -> None:
    real = planning_mod._plan_devices

    def devices(*args: Any) -> list[FleetDevice]:
        found = real(*args)
        event()
        return found

    monkeypatch.setattr(planning_mod, "_plan_devices", devices)


def _after_the_plan(monkeypatch: pytest.MonkeyPatch, event: Callable[[], None]) -> None:
    real = planning_mod.plan_all_launches

    def plan(**kwargs: Any) -> planning_mod.FleetPlan:
        planned = real(**kwargs)
        event()
        return planned

    monkeypatch.setattr(planning_mod, "plan_all_launches", plan)


@pytest.mark.parametrize("at", [_before_the_plan, _during_the_plan, _after_the_plan])
@pytest.mark.parametrize("change", ["close", "reload"])
@pytest.mark.parametrize("lacks", [1, 0], ids=["does-not-fit", "fits"])
def test_a_start_is_judged_on_the_memory_it_read_whatever_another_instance_does(
    real_planner,
    box: _Box,
    monkeypatch,
    at: Callable[[pytest.MonkeyPatch, Callable[[], None]], None],
    change: str,
    lacks: int,
) -> None:
    """A close or a reload of a third instance changes neither the plan nor the verdict."""
    first, third = _process(monkeypatch), _process(monkeypatch)
    assert first._acquire_engine(box.root) is True
    assert third._acquire_engine(box.root) is True
    first_need = _need_of_the_plan()
    monkeypatch.setattr(cfg, "chat_model", _OTHER_CHAT_REF)
    room = first_need + _need_of_the_plan() - lacks
    _room(monkeypatch, room)
    second = _process(monkeypatch)
    ended: list[bool] = []

    def close() -> None:
        # On its own thread, so a close that waits for the start shows as not ended.
        closer = threading.Thread(target=third.shutdown, daemon=True)
        closer.start()
        closer.join(10)
        ended.append(not closer.is_alive())

    def reload() -> None:
        # The new reading says the opposite of the one the start holds.
        _room(monkeypatch, 24 * 1024**3 if lacks else 0)
        planning_mod.capture_plan_probe(engines_for_all_roles(LLAMA))
        _card_reads(monkeypatch, room)
        ended.append(True)

    planned_on: set[int] = set()
    real_devices = planning_mod._plan_devices

    def devices(*args: Any) -> list[FleetDevice]:
        found = real_devices(*args)
        # The look for a running engine plans too, on no reading of its own.
        current = planning_mod._plan_pass.get()
        if current is not None and current.reading:
            planned_on.update(card.free_bytes for card in found)
        return found

    monkeypatch.setattr(planning_mod, "_plan_devices", devices)
    at(monkeypatch, {"close": close, "reload": reload}[change])
    assert second._acquire_engine(box.root) is not bool(lacks)
    assert set(ended) == {True}
    assert planned_on == {room}
    assert bool(box.records[_PRIVATE]) is not bool(lacks)
    if lacks:
        assert "of another lilbee instance in this program" in str(second._engine_refusal)
    second.shutdown()
    third.shutdown()
    first.shutdown()


def _first_still_loads(box: _Box, monkeypatch: pytest.MonkeyPatch) -> FleetProvider:
    """A first instance whose models load with their memory taken; the rest fits a second one."""
    first = _process(monkeypatch)
    assert first._acquire_engine(box.root) is True
    box.starting = _slot_models(box)
    monkeypatch.setattr(cfg, "chat_model", _OTHER_CHAT_REF)
    _room(monkeypatch, _need_of_the_plan())
    return first


def _on_each_wait(monkeypatch: pytest.MonkeyPatch, step: Callable[[], None]) -> list[float]:
    """Run *step* in place of each sleep of the provider; the list gets each sleep."""
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        step()

    fake_time = SimpleNamespace(monotonic=lambda: sum(sleeps), sleep=sleep, time=time.time)
    monkeypatch.setattr(prov_mod, "time", fake_time)
    return sleeps


def test_a_second_provider_waits_for_the_first_to_load_and_then_starts(
    real_planner, box: _Box, monkeypatch
) -> None:
    first = _first_still_loads(box, monkeypatch)
    second = _process(monkeypatch)

    def load_ends() -> None:
        # The wait holds no engine and no lock, so another start can use the dir.
        assert second._engine_holds == {}
        assert not prov_mod._START_LOCK.locked()
        for engine_dir in (box.slot, box.private):
            with FileLock(engine_dir / _BUILD_LOCK_NAME, timeout=0):
                pass
        if len(sleeps) == 3:
            box.loaded, box.starting = box.starting, set()

    sleeps = _on_each_wait(monkeypatch, load_ends)
    assert second._acquire_engine(box.root) is True
    assert len(sleeps) == 3
    assert second._engine_refusal is None
    assert box.records[_PRIVATE] != {}
    assert box.stopped == []
    second.shutdown()
    first.shutdown()


def test_a_second_provider_plans_again_on_the_memory_after_the_load(
    real_planner, box: _Box, monkeypatch
) -> None:
    first = _first_still_loads(box, monkeypatch)
    second = _process(monkeypatch)

    def load_takes_the_rest() -> None:
        box.loaded, box.starting = box.starting, set()
        _room(monkeypatch, 0)

    _on_each_wait(monkeypatch, load_takes_the_rest)
    assert second._acquire_engine(box.root) is False
    assert "0 MiB is free" in str(second._engine_refusal)
    assert second._engine_holds == {}
    second.shutdown()
    first.shutdown()


def test_a_second_provider_is_refused_when_the_load_passes_the_start_limit(
    real_planner, box: _Box, monkeypatch
) -> None:
    first = _first_still_loads(box, monkeypatch)
    monkeypatch.setattr(prov_mod, "start_limit_s", lambda _state: 5.0)
    second = _process(monkeypatch)
    sleeps = _on_each_wait(monkeypatch, lambda: None)
    assert second._acquire_engine(box.root) is False
    assert sum(sleeps) == 5.0
    assert "of another lilbee instance in this program" in str(second._engine_refusal)
    assert box.stopped == []
    second.shutdown()
    first.shutdown()


def test_a_second_load_during_the_wait_does_not_start_a_new_limit(
    real_planner, box: _Box, monkeypatch
) -> None:
    first = _first_still_loads(box, monkeypatch)
    monkeypatch.setattr(prov_mod, "start_limit_s", lambda _state: 5.0)
    second = _process(monkeypatch)
    models = box.starting
    wait_for_loads = second._await_peer_loads

    def first_load_ends() -> None:
        if len(sleeps) == 3:
            box.starting = set()

    def next_load_starts(until: float) -> bool:
        ended = wait_for_loads(until)
        box.starting = models
        return ended

    monkeypatch.setattr(second, "_await_peer_loads", next_load_starts)
    sleeps = _on_each_wait(monkeypatch, first_load_ends)
    assert second._acquire_engine(box.root) is False
    assert sum(sleeps) == 5.0
    second.shutdown()
    first.shutdown()


class _SideBySide:
    """Two starts next to each other, in place of the start lock.

    The first memory check goes on when the other start is at its own check or at the lock.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._lock = threading.Lock()
        self._arrived: set[int] = set()
        self._both = threading.Event()
        room_shortfall = planning_mod.room_shortfall

        def check(*args: object) -> object:
            self._arrive()
            self._both.wait(10)
            return room_shortfall(*args)

        monkeypatch.setattr(planning_mod, "room_shortfall", check)
        monkeypatch.setattr(prov_mod, "_START_LOCK", self)

    def _arrive(self) -> None:
        self._arrived.add(threading.get_ident())
        if len(self._arrived) == 2:
            self._both.set()

    def __enter__(self) -> None:
        self._arrive()
        self._lock.acquire()

    def __exit__(self, *_exc: object) -> None:
        self._lock.release()

    def again(self) -> None:
        """The next check waits for the other start once more."""
        self._arrived.clear()
        self._both.clear()


def _other_data_folder(box: _Box, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The config root of an instance with its own data folder, so with its own private dir."""
    root = box.root.with_name("other-root")
    box.dirs[_OTHER] = box.root.with_name(_OTHER)
    box.dirs[_OTHER].mkdir()
    box.records[_OTHER] = {}
    monkeypatch.setattr(
        prov_mod, "private_engine_dir", lambda r: box.dirs[_OTHER] if r == root else box.private
    )
    return root


@pytest.mark.parametrize("waits", [True, False], ids=["after-a-wait", "with-no-wait"])
def test_one_of_two_instances_with_two_data_folders_starts_when_one_fits(
    real_planner, box: _Box, monkeypatch, waits: bool
) -> None:
    first = _first_still_loads(box, monkeypatch)
    slot_models = box.starting
    roots = [box.root, _other_data_folder(box, monkeypatch)]
    # Only the first engine loads its models; the engine of a new start has loaded nothing.
    monkeypatch.setattr(
        prov_mod,
        "member_models",
        lambda state: (
            MemberModels(box.loaded, box.starting)
            if state in box.records[_SLOT].values()
            else MemberModels(set(), set())
        ),
    )
    checks = _SideBySide(monkeypatch)

    def load_ends() -> None:
        box.loaded, box.starting = slot_models, set()
        checks.again()

    if not waits:
        load_ends()
    both_wait = threading.Barrier(2, action=load_ends)
    sleeps = _on_each_wait(monkeypatch, lambda: both_wait.wait(10))
    starters = [_process(monkeypatch) for _ in roots]
    outcomes: dict[int, bool] = {}

    def start(index: int) -> None:
        outcomes[index] = starters[index]._acquire_engine(roots[index])

    threads = [threading.Thread(target=start, args=(index,)) for index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert sorted(outcomes.values()) == [False, True]
    assert len(sleeps) == (2 if waits else 0)
    assert sorted(bool(box.records[name]) for name in (_PRIVATE, _OTHER)) == [False, True]
    refused = next(starters[index] for index, served in outcomes.items() if not served)
    assert "of another lilbee instance in this program" in str(refused._engine_refusal)
    for provider in (*starters, first):
        provider.shutdown()


def _start_lock_at_each_start(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Whether the start lock is held at each start of an engine."""
    held: list[bool] = []
    start = prov_mod.SwapManager.start

    def record(swap: SwapManager, launches: list[InstanceLaunch], **kwargs: object) -> None:
        held.append(prov_mod._START_LOCK.locked())
        start(swap, launches, **kwargs)

    monkeypatch.setattr(prov_mod.SwapManager, "start", record)
    return held


def test_a_build_and_a_restart_after_a_setting_change_hold_the_start_lock(
    real_planner, box: _Box, monkeypatch
) -> None:
    held = _start_lock_at_each_start(monkeypatch)
    only = _process(monkeypatch)
    assert only._acquire_engine(box.root) is True
    built = len(held)
    assert built > 0
    cfg.chunk_size = _NOTES_CHUNK_SIZE
    _apply_settings_write(monkeypatch, only, {"chunk_size"})
    assert len(held) > built
    assert all(held)
    assert not prov_mod._START_LOCK.locked()
    only.shutdown()


def test_a_role_that_starts_beside_a_live_engine_holds_the_start_lock(
    real_planner, box: _Box, monkeypatch, tmp_path: Path
) -> None:
    box.seed_fleet(box.slot)
    peer_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    _pick_reranker(monkeypatch, tmp_path)
    held = _start_lock_at_each_start(monkeypatch)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is True
    assert held == [True]
    assert not prov_mod._START_LOCK.locked()
    joiner.shutdown()
    peer_hold.release_and_check_last()


@pytest.mark.parametrize("left", [0, 1], ids=["no-memory-left", "memory-left"])
def test_a_load_that_ends_during_the_plan_makes_the_second_provider_plan_again(
    real_planner, box: _Box, monkeypatch, left: int
) -> None:
    first = _process(monkeypatch)
    assert first._acquire_engine(box.root) is True
    monkeypatch.setattr(cfg, "chat_model", _OTHER_CHAT_REF)
    need = _need_of_the_plan()
    _room(monkeypatch, need)
    second = _process(monkeypatch)
    read_memory = planning_mod.capture_plan_probe
    wait_for_loads = second._await_peer_loads

    def load_ends_after_the_reading(engines: object) -> object:
        reading = read_memory(engines)
        box.loaded = _slot_models(box)
        return reading

    def next_reading_has_the_load(until: float) -> bool:
        _room(monkeypatch, left * need)
        return wait_for_loads(until)

    monkeypatch.setattr(planning_mod, "capture_plan_probe", load_ends_after_the_reading)
    monkeypatch.setattr(second, "_await_peer_loads", next_reading_has_the_load)
    sleeps = _on_each_wait(monkeypatch, lambda: None)
    assert second._acquire_engine(box.root) is bool(left)
    assert sleeps == []
    assert bool(box.records[_PRIVATE]) is bool(left)
    second.shutdown()
    first.shutdown()


def test_a_plan_above_the_free_memory_is_refused_with_no_wait(
    real_planner, box: _Box, monkeypatch
) -> None:
    first = _first_still_loads(box, monkeypatch)
    _room(monkeypatch, _need_of_the_plan() - 1)
    second = _process(monkeypatch)
    sleeps = _on_each_wait(monkeypatch, lambda: None)
    assert second._acquire_engine(box.root) is False
    assert sleeps == []
    assert "of another lilbee instance in this program" in str(second._engine_refusal)
    second.shutdown()
    first.shutdown()


def test_a_plan_that_fits_does_not_wait_for_a_load(real_planner, box: _Box, monkeypatch) -> None:
    first_need = _need_of_the_plan()
    first = _first_still_loads(box, monkeypatch)
    _room(monkeypatch, first_need + _need_of_the_plan())
    second = _process(monkeypatch)
    sleeps = _on_each_wait(monkeypatch, lambda: None)
    assert second._acquire_engine(box.root) is True
    assert sleeps == []
    second.shutdown()
    first.shutdown()


def _first_loads_in_its_own_folder(box: _Box, monkeypatch: pytest.MonkeyPatch) -> FleetProvider:
    """A first instance that loads in a private dir of its own, with the shared slot free."""
    root = _other_data_folder(box, monkeypatch)
    first = _process(monkeypatch)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(prov_mod, "kernel_arbitrates_locks", lambda _dir: False)
        assert first._acquire_engine(root) is True
    assert box.records[_SLOT] == {}
    box.starting = _slot_models(box, _OTHER)
    monkeypatch.setattr(cfg, "chat_model", _OTHER_CHAT_REF)
    _room(monkeypatch, _need_of_the_plan())
    return first


def test_the_waits_for_both_folders_share_one_limit(real_planner, box: _Box, monkeypatch) -> None:
    first = _first_loads_in_its_own_folder(box, monkeypatch)
    monkeypatch.setattr(prov_mod, "start_limit_s", lambda _state: 5.0)
    second = _process(monkeypatch)
    models = box.starting
    slot_users: list[UserLockHold] = []
    wait_for_loads = second._await_peer_loads

    def first_load_ends() -> None:
        if len(sleeps) == 3:
            box.starting = set()

    def slot_is_taken(until: float) -> bool:
        ended = wait_for_loads(until)
        box.starting = models
        if not slot_users:
            box.seed_roles(box.slot, tuple(WorkerRole))
            slot_users.append(hold_user_lock(box.slot, pid=_PEER_PID))
        return ended

    monkeypatch.setattr(second, "_await_peer_loads", slot_is_taken)
    sleeps = _on_each_wait(monkeypatch, first_load_ends)
    assert second._acquire_engine(box.root) is False
    assert len(slot_users) == 1
    assert sum(sleeps) == 5.0
    second.shutdown()
    first.shutdown()
    for hold in slot_users:
        hold.release_and_check_last()


def test_a_start_waits_for_a_load_after_the_wait_for_an_owed_rebuild(
    real_planner, box: _Box, monkeypatch
) -> None:
    first = _first_loads_in_its_own_folder(box, monkeypatch)
    box.seed_roles(box.slot, tuple(WorkerRole))
    owner = hold_user_lock(box.slot, pid=_PEER_PID)
    second = _process(monkeypatch)

    def owner_leaves(*_args: object) -> None:
        owner.release_and_check_last()
        box.records[_SLOT] = {}

    def load_ends() -> None:
        if len(sleeps) == 3:
            box.loaded, box.starting = box.starting, set()

    monkeypatch.setattr(prov_mod, "_owner_owes_the_file", lambda _states: True)
    monkeypatch.setattr(prov_mod, "_await_slot_change", owner_leaves)
    sleeps = _on_each_wait(monkeypatch, load_ends)
    assert second._acquire_engine(box.root) is True
    assert len(sleeps) == 3
    assert set(second._group_dirs.values()) == {box.slot}
    second.shutdown()
    first.shutdown()


def test_the_longest_limit_and_a_load_in_any_folder_count(
    real_planner, box: _Box, monkeypatch
) -> None:
    box.seed_fleet(box.slot)
    box.seed_fleet(box.private)
    limits = {_SLOT: 3.0, _PRIVATE: 7.0}
    monkeypatch.setattr(
        prov_mod,
        "start_limit_s",
        lambda state: next(limits[n] for n, r in box.records.items() if state in r.values()),
    )
    monkeypatch.setattr(
        prov_mod,
        "member_models",
        lambda state: MemberModels(set(), {"m"} if state in box.records[_SLOT].values() else set()),
    )
    for dirs in ([box.slot, box.private], [box.private, box.slot]):
        loads = prov_mod._peer_loads(dirs)
        assert (loads.limit_s, loads.loading) == (7.0, True)
    assert prov_mod._peer_loads([box.private]).loading is False


def test_a_shutdown_ends_the_wait_for_the_load_of_another_instance(
    real_planner, box: _Box, monkeypatch
) -> None:
    first = _first_still_loads(box, monkeypatch)
    second = _process(monkeypatch)
    sleeps = _on_each_wait(monkeypatch, second.shutdown)
    assert second._acquire_engine(box.root) is False
    assert len(sleeps) == 1
    assert box.records[_PRIVATE] == {}
    first.shutdown()


def test_one_instance_alone_is_never_checked_for_room(real_planner, box: _Box, monkeypatch) -> None:
    asked = MagicMock()
    monkeypatch.setattr(planning_mod, "room_shortfall", asked)
    only = _process(monkeypatch)
    assert only._acquire_engine(box.root) is True
    asked.assert_not_called()
    only.shutdown()


def test_the_room_check_leaves_a_setup_beside_another_process_alone(
    real_planner, box: _Box, monkeypatch
) -> None:
    _seed_other_chat(box, box.slot)
    peer_hold = hold_user_lock(box.slot, pid=_PEER_PID)
    first = _process(monkeypatch)
    asked = MagicMock()
    monkeypatch.setattr(planning_mod, "room_shortfall", asked)
    assert first._acquire_engine(box.root) is True
    asked.assert_not_called()
    first.shutdown()
    peer_hold.release_and_check_last()


@pytest.mark.parametrize(
    ("foreign", "message"),
    [
        ((), prov_mod._ENGINES_IN_USE_BY_INSTANCES_MESSAGE),
        ((_SLOT,), prov_mod._ENGINES_IN_USE_BY_BOTH_MESSAGE),
        ((_SLOT, _PRIVATE), prov_mod._ENGINES_IN_USE_MESSAGE),
    ],
    ids=["instances", "both", "processes"],
)
def test_the_refusal_names_the_users_that_have_the_engines(
    real_planner, box: _Box, monkeypatch, foreign: tuple[str, ...], message: str
) -> None:
    _seed_other_chat(box, box.slot)
    _seed_other_chat(box, box.private)
    holds = {name: hold_user_lock(box.dirs[name]) for name in (_SLOT, _PRIVATE)}
    others = {holds[name].path for name in foreign}
    as_other_process(monkeypatch, lambda path: path in others)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is False
    with pytest.raises(ProviderError) as raised:
        joiner._require_clients(WorkerRole.EMBED)
    assert str(raised.value) == message
    for hold in holds.values():
        hold.release_and_check_last()


def test_the_refusal_beside_a_live_embed_only_fleet_names_the_instance(
    real_planner, box: _Box, monkeypatch
) -> None:
    box.seed_roles(box.slot, (WorkerRole.EMBED,))
    hold = hold_user_lock(box.slot)
    _nothing_fits_beside_the_live_fleet(monkeypatch)
    joiner = _process(monkeypatch)
    assert joiner._acquire_engine(box.root) is False
    assert joiner._engine_refusal == prov_mod._ENGINES_IN_USE_BY_INSTANCES_MESSAGE
    hold.release_and_check_last()


def test_the_refusal_does_not_count_the_hold_of_the_refused_instance(
    box: _Box, monkeypatch
) -> None:
    other = hold_user_lock(box.slot)
    as_other_process(monkeypatch, lambda path: path == other.path)
    provider = FleetProvider()
    use = provider._hold_and_use(box.private)
    assert provider._engines_in_use_message(box.private) == prov_mod._ENGINES_IN_USE_MESSAGE
    use.end()
    other.release()


def test_the_refusal_never_probes_a_slot_without_kernel_locks(
    box: _Box, monkeypatch, tmp_path: Path
) -> None:
    probed: list[Path] = []
    monkeypatch.setattr(prov_mod, "kernel_arbitrates_locks", lambda _dir: False)
    monkeypatch.setattr(prov_mod, "live_users", lambda d, **_kw: probed.append(d) or frozenset())
    message = FleetProvider()._engines_in_use_message(box.private)
    assert message == prov_mod._ENGINES_IN_USE_MESSAGE
    assert probed == [box.private]


def test_a_new_provider_replaces_the_engine_of_one_that_shuts_down(
    real_planner, box: _Box, monkeypatch
) -> None:
    old = _process(monkeypatch)
    assert old._acquire_engine(box.root) is True
    monkeypatch.setattr(cfg, "chat_model", _OTHER_CHAT_REF)
    new = _process(monkeypatch)
    release = old._release_engines
    taken: list[bool] = []

    def _new_provider_first() -> None:
        # The old provider has latched its shutdown and still has its user lock.
        taken.append(new._acquire_engine(box.root))
        release()

    monkeypatch.setattr(old, "_release_engines", _new_provider_first)
    old.shutdown()
    assert taken == [True]
    assert set(new._group_dirs.values()) == {box.slot}
    assert box.records[_PRIVATE] == {}
    # The old provider stopped nothing after the new one had built.
    assert box.stopped == [_SLOT]
    new.shutdown()


@pytest.mark.parametrize(
    "stopped",
    [{SwapGroup.CHAT, SwapGroup.EMBED}, {SwapGroup.CHAT}],
    ids=["every-group", "chat"],
)
@pytest.mark.parametrize("asks_first", ["owner", "bound"])
def test_two_providers_share_one_engine_again_after_a_llama_swap_stops_on_its_own(
    real_planner, box: _Box, monkeypatch, asks_first: str, stopped: set[SwapGroup]
) -> None:
    owner = _process(monkeypatch)
    assert owner._acquire_engine(box.root) is True
    sharer = _process(monkeypatch)
    assert sharer._acquire_engine(box.root) is True
    kept = {group: pid for group, pid in box.pids(box.slot).items() if group not in stopped}
    for provider in (owner, sharer):
        for group in stopped:
            provider._swaps[group].running = False
    for group in stopped:
        del box.records[_SLOT][group]
    first, second = (owner, sharer) if asks_first == "owner" else (sharer, owner)

    assert first._ensure_fleet((WorkerRole.CHAT, WorkerRole.EMBED)) is True
    _join_fleet_threads()
    after_first = {name: dict(states) for name, states in box.records.items()}
    assert second._ensure_fleet((WorkerRole.CHAT, WorkerRole.EMBED)) is True
    _join_fleet_threads()

    assert box.records == after_first
    assert kept.items() <= box.pids(box.slot).items()
    assert sorted([*box.records[_SLOT], *box.records[_PRIVATE]]) == [
        SwapGroup.CHAT,
        SwapGroup.EMBED,
    ]
    for provider in (owner, sharer):
        assert set(provider._clients) == {WorkerRole.CHAT, WorkerRole.EMBED}
        provider.shutdown()


@pytest.mark.parametrize("restarted", [False, True], ids=["nobody-restarted", "peer-restarted"])
def test_a_bound_llama_swap_that_stopped_leaves_the_owned_group_running(
    real_planner, box: _Box, monkeypatch, restarted: bool
) -> None:
    """The extender owns chat, which another session may use, and binds embed of the peer."""
    _embed_pids, peer_hold = _live_embed_only_fleet(box)
    extender = _process(monkeypatch)
    assert extender._acquire_engine(box.root) is True
    chat = extender._swaps[SwapGroup.CHAT]
    chat_client = extender._clients[WorkerRole.CHAT]
    chat_pid = box.pids(box.slot)[SwapGroup.CHAT]
    embed = extender._swaps[SwapGroup.EMBED]
    assert (chat.bound, embed.bound) == (False, True)
    embed.running = False
    del box.records[_SLOT][SwapGroup.EMBED]
    if restarted:
        box.seed_roles(box.slot, (WorkerRole.EMBED,))

    assert extender._ensure_fleet((WorkerRole.EMBED,)) is True
    _join_fleet_threads()

    assert extender._swaps[SwapGroup.CHAT] is chat
    assert chat.shutdowns == 0
    assert extender._clients[WorkerRole.CHAT] == chat_client
    assert box.pids(box.slot)[SwapGroup.CHAT] == chat_pid
    assert box.stopped == []
    assert extender._swaps[SwapGroup.EMBED] is not embed
    assert extender._swaps[SwapGroup.EMBED].bound is restarted
    assert set(extender._clients) == {WorkerRole.CHAT, WorkerRole.EMBED}
    assert box.records[_PRIVATE] == {}
    extender.shutdown()
    peer_hold.release_and_check_last()
