"""The swap manager finds each launched engine's processes and reads what the OS says they hold."""

from __future__ import annotations

from pathlib import Path

import psutil
import pytest

from lilbee.providers.fleet import swap_manager as sm
from lilbee.providers.fleet.gpu_backends.process_memory import HeldMemory, MemorySource
from lilbee.providers.fleet.groups import SwapGroup
from tests._fake_process import FakeProcess, process_table

_PORT = 5800
_MIB = 1024 * 1024
_BUS = "00000000:03:00.0"
_CARD = "0000:03:00.0"


class _Server(FakeProcess):
    """A server with a pid and descendants, below a live llama-swap."""

    def __init__(
        self,
        pid: int,
        port: int,
        children: list[int] | Exception | None = None,
        name: str = "llama-server",
    ) -> None:
        super().__init__(name, [f"/opt/engine/{name}", "--port", str(port)], ["llama-swap"])
        self.pid = pid
        self._children = children if children is not None else []

    def children(self, recursive: bool = False) -> list[FakeProcess]:
        assert recursive
        if isinstance(self._children, Exception):
            raise self._children
        kids = []
        for pid in self._children:
            kid = FakeProcess("worker", [])
            kid.pid = pid  # type: ignore[attr-defined]
            kids.append(kid)
        return kids


def _table(monkeypatch: pytest.MonkeyPatch, procs: list[FakeProcess]) -> None:
    monkeypatch.setattr(sm.psutil, "process_iter", process_table(procs))


def _smi(*rows: tuple[int, int]) -> str:
    return "".join(f"{pid}, {_BUS}, {mib}\n" for pid, mib in rows)


def test_the_pids_are_the_server_on_the_port_and_everything_below_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _table(monkeypatch, [_Server(100, _PORT, [101, 102])])
    assert sm._engine_pids([_PORT]) == {_PORT: {100, 101, 102}}


def test_a_server_on_another_port_is_not_in_the_pids(monkeypatch: pytest.MonkeyPatch) -> None:
    _table(monkeypatch, [_Server(100, _PORT + 1, [101])])
    assert sm._engine_pids([_PORT]) == {_PORT: set()}


@pytest.mark.parametrize("error", [psutil.NoSuchProcess(100), psutil.AccessDenied(100)])
def test_a_server_that_cannot_list_its_children_still_counts_alone(
    error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    _table(monkeypatch, [_Server(100, _PORT, error)])
    assert sm._engine_pids([_PORT]) == {_PORT: {100}}


def test_a_server_below_a_live_swap_is_spared_by_the_sweep_and_counted_here(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _table(monkeypatch, [_Server(100, _PORT)])
    assert sm._find_orphan_servers((_PORT,)) == []
    assert sm._engine_pids([_PORT]) == {_PORT: {100}}


def _manager(tmp_path: Path, ports: dict[str, int]) -> sm.SwapManager:
    manager = sm.SwapManager(tmp_path, SwapGroup.CHAT)
    manager._member_port_by_model = dict(ports)
    return manager


def test_held_reads_each_launched_model_through_one_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _table(monkeypatch, [_Server(100, _PORT, [101]), _Server(200, _PORT + 1)])
    calls: list[int] = []
    monkeypatch.setattr(
        sm, "probe_compute_apps", lambda: calls.append(1) or _smi((101, 40), (200, 7))
    )
    held = _manager(tmp_path, {"chat": _PORT, "embed": _PORT + 1}).held()
    assert held == {
        "chat": HeldMemory({_CARD: 40 * _MIB}, MemorySource.NVIDIA_SMI),
        "embed": HeldMemory({_CARD: 7 * _MIB}, MemorySource.NVIDIA_SMI),
    }
    assert calls == [1]


def test_held_is_none_for_a_model_the_tool_does_not_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _table(monkeypatch, [_Server(100, _PORT)])
    monkeypatch.setattr(sm, "probe_compute_apps", lambda: _smi((999, 40)))
    assert _manager(tmp_path, {"chat": _PORT}).held() == {"chat": None}


def test_held_is_none_when_the_tool_gives_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _table(monkeypatch, [_Server(100, _PORT)])
    monkeypatch.setattr(sm, "probe_compute_apps", lambda: None)
    assert _manager(tmp_path, {"chat": _PORT}).held() == {"chat": None}


def test_a_model_without_a_process_is_none_and_the_tool_is_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _table(monkeypatch, [])

    def _fail() -> str:
        raise AssertionError("the tool must not run")

    monkeypatch.setattr(sm, "probe_compute_apps", _fail)
    assert _manager(tmp_path, {"chat": _PORT}).held() == {"chat": None}


def test_a_manager_that_launched_nothing_has_no_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _table(monkeypatch, [_Server(100, _PORT)])
    monkeypatch.setattr(sm, "probe_compute_apps", lambda: _smi((100, 40)))
    assert _manager(tmp_path, {}).held() == {}


def test_one_scan_gives_each_port_its_own_pids(monkeypatch: pytest.MonkeyPatch) -> None:
    _table(monkeypatch, [_Server(100, _PORT, [101]), _Server(200, _PORT + 1, [201])])
    assert sm._engine_pids([_PORT, _PORT + 1]) == {_PORT: {100, 101}, _PORT + 1: {200, 201}}


def test_two_processes_on_one_member_port_both_count(monkeypatch: pytest.MonkeyPatch) -> None:
    _table(monkeypatch, [_Server(100, _PORT, [101]), _Server(300, _PORT)])
    assert sm._engine_pids([_PORT]) == {_PORT: {100, 101, 300}}


def test_the_tool_runs_when_only_some_models_have_a_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _table(monkeypatch, [_Server(100, _PORT)])
    monkeypatch.setattr(sm, "probe_compute_apps", lambda: _smi((100, 40)))
    held = _manager(tmp_path, {"chat": _PORT, "embed": _PORT + 1}).held()
    assert held == {"chat": HeldMemory({_CARD: 40 * _MIB}, MemorySource.NVIDIA_SMI), "embed": None}
