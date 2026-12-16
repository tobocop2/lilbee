"""Two hosts on one shared home each keep, and only see, their own engine slot."""

import os
import socket
import subprocess
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from unittest import mock

import pytest

from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet import swap_manager as sm
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.runtime import engine_lock
from lilbee.runtime.engine_lock import (
    hold_user_lock,
    live_users_exist,
    machine_engine_dir,
    reaper_running,
    try_hold_reaper_lock,
)

_OWNER_PID = 4242

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the decoy engine is a symlink to the Python interpreter"
)


@pytest.fixture
def shared_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("LILBEE_ENGINE_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(sm, "engine_pin", lambda: "pin")
    monkeypatch.setattr(engine_lock, "_mac_host_name", lambda: None)
    return tmp_path


@pytest.fixture
def decoy(tmp_path: Path) -> Iterator[subprocess.Popen[bytes]]:
    """A live process whose command line names llama-swap, so a stop would signal it."""
    link = tmp_path / "bin" / "llama-swap"
    link.parent.mkdir()
    # A single binary that runs the same under any name. A multicall tool such as the
    # uutils sleep refuses to start under a name that is not its own.
    link.symlink_to(Path(sys.executable).resolve())
    # Its own session, as the product starts an engine: a stop signals the recorded group.
    proc = subprocess.Popen(
        [str(link), "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    assert os.getpgid(proc.pid) != os.getpgrp()
    yield proc
    proc.kill()
    proc.wait()


def _as_host(monkeypatch: pytest.MonkeyPatch, name: str) -> Path:
    monkeypatch.setattr(socket, "gethostname", lambda: name)
    slot = machine_engine_dir()
    slot.mkdir(parents=True, exist_ok=True)
    return slot


def _write_record(slot: Path, proc: subprocess.Popen[bytes]) -> sm.SwapManager:
    with mock.patch("os.getpid", return_value=_OWNER_PID):
        mgr = sm.SwapManager(slot, SwapGroup.CHAT)
    mgr._proc = types.SimpleNamespace(pid=proc.pid)  # type: ignore[assignment]
    mgr._port = 1
    mgr._member_ports = [2]
    mgr._write_state()
    mgr._config_path.write_text("{}", encoding="utf-8")
    return mgr


def test_the_second_host_lists_no_record_of_the_first(
    shared_home: Path, decoy: subprocess.Popen[bytes], monkeypatch: pytest.MonkeyPatch
):
    slot_a = _as_host(monkeypatch, "node-a")
    mgr = _write_record(slot_a, decoy)
    slot_b = _as_host(monkeypatch, "node-b")
    assert sm.recorded_states(slot_b, SwapGroup.CHAT) == []
    assert not sm.engine_record_exists(slot_b)
    assert sm.recorded_states(slot_a, SwapGroup.CHAT) != []
    assert mgr._state_path.parent == slot_a


@pytest.mark.parametrize("reader", [sm.reap_stale, sm.stop_engine, sm.kill_engine])
def test_the_second_host_cleans_up_nothing_of_the_first(
    reader, shared_home: Path, decoy: subprocess.Popen[bytes], monkeypatch: pytest.MonkeyPatch
):
    slot_a = _as_host(monkeypatch, "node-a")
    mgr = _write_record(slot_a, decoy)
    slot_b = _as_host(monkeypatch, "node-b")
    reader(slot_b)
    assert mgr._state_path.exists()
    assert mgr._config_path.exists()
    assert decoy.poll() is None


def test_the_first_host_still_stops_its_own_record(
    shared_home: Path, decoy: subprocess.Popen[bytes], monkeypatch: pytest.MonkeyPatch
):
    slot_a = _as_host(monkeypatch, "node-a")
    mgr = _write_record(slot_a, decoy)
    sm.stop_engine(slot_a)
    assert not mgr._state_path.exists()


def test_two_hosts_with_one_owner_pid_keep_two_records(
    shared_home: Path, decoy: subprocess.Popen[bytes], monkeypatch: pytest.MonkeyPatch
):
    mgr_a = _write_record(_as_host(monkeypatch, "node-a"), decoy)
    mgr_b = _write_record(_as_host(monkeypatch, "node-b"), decoy)
    assert mgr_a._state_path != mgr_b._state_path
    assert mgr_a._state_path.exists()
    assert mgr_b._state_path.exists()


def test_a_user_lock_of_the_first_host_is_not_a_user_here(
    shared_home: Path, monkeypatch: pytest.MonkeyPatch
):
    slot_a = _as_host(monkeypatch, "node-a")
    hold = hold_user_lock(slot_a)
    try:
        assert live_users_exist(slot_a)
        assert not live_users_exist(_as_host(monkeypatch, "node-b"))
    finally:
        hold.release_and_check_last()


def test_a_reaper_of_the_first_host_is_not_a_reaper_here(
    shared_home: Path, monkeypatch: pytest.MonkeyPatch
):
    slot_a = _as_host(monkeypatch, "node-a")
    lock = try_hold_reaper_lock(slot_a)
    assert lock is not None
    try:
        assert reaper_running(slot_a)
        assert not reaper_running(_as_host(monkeypatch, "node-b"))
    finally:
        lock.release()


def test_a_reload_rebuilds_in_the_host_folder(shared_home: Path, monkeypatch: pytest.MonkeyPatch):
    slot = _as_host(monkeypatch, "node-a")
    reload_dir = FleetProvider()._reload_dir()
    assert reload_dir == slot
    assert reload_dir.parent.name == "engine"


def test_the_start_ladder_builds_in_the_host_folder(
    shared_home: Path, monkeypatch: pytest.MonkeyPatch
):
    slot = _as_host(monkeypatch, "node-a")
    tried: list[Path] = []

    def acquire(_self: FleetProvider, engine_dir: Path, *_a: object, **_k: object) -> bool:
        tried.append(engine_dir)
        return True

    monkeypatch.setattr(
        prov_mod,
        "_placeable_demand",
        lambda engine, engines, roles: prov_mod._EngineDemand(set(), 0, {}, {}),
    )
    monkeypatch.setattr(prov_mod, "kernel_arbitrates_locks", lambda _d: True)
    monkeypatch.setattr(FleetProvider, "_acquire_in_dir", acquire)
    assert FleetProvider()._acquire_engine(shared_home / "root") is True
    assert tried == [slot]
