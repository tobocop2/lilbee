"""A role that fits the machine but not the memory free now starts, and every surface says so."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from lilbee.app import placement as app_placement
from lilbee.app.engine_choice import BookReading
from lilbee.app.services import set_services
from lilbee.cli import helpers, log_routing
from lilbee.core.config import cfg
from lilbee.mcp_server import get_placement_tool
from lilbee.providers.fleet import planning
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.placement import LowFreeMemory
from lilbee.providers.roles import EngineBackend, WorkerRole
from lilbee.runtime.console import PlainConsole
from lilbee.server.models import PlacementResponse
from tests._fleet_engines import CardEngine, Role, engines_for_all_roles, prepare_host

GIB = 1 << 30
TOTAL_GIB = 36
CHAT_GIB = 24
CHAT_REF = "org/repo/chat.gguf"
ROLES = (Role(WorkerRole.CHAT, CHAT_GIB),)
NOTICE = (
    f"Running the chat model {CHAT_REF} brings this plan to 24.0 GiB in system memory and "
    "only 18.0 GiB is free. It will still load; close other programs or use a smaller model "
    "if it swaps or runs slowly."
)


def _metal(gib: int) -> list[FleetDevice]:
    return [FleetDevice("Metal", 0, "Apple", gib * GIB, gib * GIB, unified=True)]


def _card(gib: int) -> list[FleetDevice]:
    return [FleetDevice("CUDA", 0, "NVIDIA", gib * GIB, gib * GIB)]


_HOSTS = {
    "unified memory": (_metal(28), EngineBackend.METAL, False),
    "one GPU": (_card(32), EngineBackend.CUDA, False),
    "CPU only": ([], EngineBackend.CPU, True),
}


def _engine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    host: str,
    free_gib: float,
    *,
    spec: str | None = None,
    num_ctx: int | None = None,
) -> CardEngine:
    devices, backend, cpu_only = _HOSTS[host]
    prepare_host(monkeypatch, tmp_path, ROLES, TOTAL_GIB * GIB)
    monkeypatch.setattr(cfg, "placement", spec)
    monkeypatch.setattr(cfg, "num_ctx", num_ctx)
    engine = CardEngine(
        EngineName.LLAMA.value,
        tmp_path / "engine-server",
        ROLES,
        devices,
        backend=backend,
        cpu_only=cpu_only,
    )
    monkeypatch.setattr(planning.model_cache, "free_system_memory", lambda: int(free_gib * GIB))
    return engine


def _launch(
    engine: CardEngine, caplog: pytest.LogCaptureFixture
) -> tuple[set[WorkerRole], list[str]]:
    with caplog.at_level("WARNING"):
        plan = planning.plan_all_launches(engines=engines_for_all_roles(engine))
        short = planning.warn_low_free_memory(
            plan, plan.launches, {launch.role for launch in plan.launches}
        )
    warned = [r.getMessage() for r in caplog.records if "is free" in r.getMessage()]
    assert len(short) == len(warned)
    return {launch.role for launch in plan.launches}, warned


@pytest.mark.parametrize(
    ("host", "free_gib", "warns"),
    [
        pytest.param("unified memory", 32, False, id="unified-far-above"),
        pytest.param("unified memory", 24, False, id="unified-just-above"),
        pytest.param("unified memory", 23.9, True, id="unified-just-below"),
        pytest.param("unified memory", 4, True, id="unified-far-below"),
        pytest.param("CPU only", 32, False, id="cpu-far-above"),
        pytest.param("CPU only", 24, False, id="cpu-just-above"),
        pytest.param("CPU only", 23.9, True, id="cpu-just-below"),
        pytest.param("CPU only", 4, True, id="cpu-far-below"),
        pytest.param("one GPU", 32, False, id="gpu-far-above"),
        pytest.param("one GPU", 4, False, id="gpu-system-memory-is-not-the-card"),
    ],
)
def test_a_start_warns_when_the_need_passes_the_free_memory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    host: str,
    free_gib: float,
    warns: bool,
) -> None:
    launched, warned = _launch(_engine(monkeypatch, tmp_path, host, free_gib), caplog)
    assert launched == {WorkerRole.CHAT}
    assert len(warned) == int(warns)


def test_the_warning_names_the_model_the_need_and_the_free_memory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _launched, warned = _launch(_engine(monkeypatch, tmp_path, "unified memory", 18), caplog)
    assert warned == [NOTICE]


@pytest.mark.parametrize(
    ("spec", "num_ctx"),
    [
        pytest.param('{"chat": {"devices": [0]}}', None, id="placement-set-by-hand"),
        pytest.param(None, 8192, id="context-set-by-hand"),
    ],
)
def test_a_setting_made_by_hand_warns_and_still_starts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    spec: str | None,
    num_ctx: int | None,
) -> None:
    engine = _engine(monkeypatch, tmp_path, "unified memory", 18, spec=spec, num_ctx=num_ctx)
    launched, warned = _launch(engine, caplog)
    assert launched == {WorkerRole.CHAT}
    assert warned == [NOTICE]


def test_only_a_role_that_starts_is_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    engine = _engine(monkeypatch, tmp_path, "unified memory", 4)
    plan = planning.plan_all_launches(engines=engines_for_all_roles(engine))
    assert planning.warn_low_free_memory(plan, plan.launches, {WorkerRole.EMBED}) == {}
    assert set(planning.warn_low_free_memory(plan, plan.launches, {WorkerRole.CHAT})) == {
        WorkerRole.CHAT
    }


@pytest.mark.parametrize(
    ("warnable", "new"),
    [
        pytest.param(set(WorkerRole), {WorkerRole.EMBED}, id="the-other-role-already-runs"),
        pytest.param({WorkerRole.EMBED}, set(WorkerRole), id="the-other-role-cannot-warn"),
    ],
)
def test_a_role_that_is_not_new_or_cannot_warn_is_not_listed(
    monkeypatch: pytest.MonkeyPatch, warnable: set[WorkerRole], new: set[WorkerRole]
) -> None:
    monkeypatch.setattr(planning.model_cache, "free_system_memory", lambda: GIB)
    roles = (WorkerRole.CHAT, WorkerRole.EMBED)
    plan = planning.FleetPlan(
        tuple(mock.MagicMock(role=role, model=CHAT_REF) for role in roles),
        shared_bytes=dict.fromkeys(roles, 4 * GIB),
        warnable=frozenset(warnable),
    )
    assert set(planning.warn_low_free_memory(plan, plan.launches, new)) == {WorkerRole.EMBED}


@pytest.fixture
def started_short(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> mock.MagicMock:
    """A Mac whose running 24 GiB chat model started with 18 GiB free."""
    engine = _engine(monkeypatch, tmp_path, "unified memory", 18)
    reading = BookReading(adapters=engines_for_all_roles(engine), notices={})
    monkeypatch.setattr(app_placement, "_planning_engines", lambda: reading)
    services = mock.MagicMock()
    services.provider.held_by_role.return_value = {}
    services.provider.low_memory.return_value = {
        WorkerRole.CHAT: LowFreeMemory(CHAT_GIB * GIB, 18 * GIB, CHAT_REF)
    }
    set_services(services)
    return services


_ROW = {
    "role": "chat",
    "model": CHAT_REF,
    "needed_bytes": CHAT_GIB * GIB,
    "free_bytes": 18 * GIB,
    "notice": NOTICE,
}


@pytest.mark.usefixtures("started_short")
class TestEverySurfaceShowsTheSameRow:
    def test_the_rest_response(self) -> None:
        response = PlacementResponse.from_view(app_placement.get_placement())
        assert response.model_dump(mode="json")["low_memory"] == [_ROW]

    def test_the_mcp_tool(self) -> None:
        assert get_placement_tool()["low_memory"] == [_ROW]

    def test_the_roles(self) -> None:
        assert [short.notice for short in app_placement.low_memory_roles()] == [NOTICE]

    @pytest.mark.parametrize("log_on_terminal", [False, True])
    def test_the_lines_of_a_cold_start(
        self,
        started_short: mock.MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        log_on_terminal: bool,
    ) -> None:
        monkeypatch.setattr(log_routing, "warnings_reach_terminal", lambda: log_on_terminal)
        monkeypatch.setattr(app_placement, "peek_services", lambda: started_short)
        started_short.provider.role_ready.return_value = False
        printed: list[str] = []
        monkeypatch.setattr(
            PlainConsole, "print", lambda _self, line, **_kw: printed.append(str(line))
        )
        helpers.announce_cold_start(WorkerRole.CHAT, CHAT_REF)
        assert printed[1:] == ([] if log_on_terminal else [NOTICE])
        listeners = started_short.provider.add_low_memory_listener.call_args_list
        assert len(listeners) == int(not log_on_terminal)
        for call in listeners:
            call.args[0](
                WorkerRole.RERANK, LowFreeMemory(CHAT_GIB * GIB, 18 * GIB, "org/repo/rank.gguf")
            )
            assert printed[-1].startswith("Running the rerank model org/repo/rank.gguf ")

    def test_a_role_that_is_already_up_still_says_it_started_short(
        self, started_short: mock.MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(log_routing, "warnings_reach_terminal", lambda: False)
        monkeypatch.setattr(app_placement, "peek_services", lambda: started_short)
        started_short.provider.role_ready.return_value = True
        printed: list[str] = []
        monkeypatch.setattr(
            PlainConsole, "print", lambda _self, line, **_kw: printed.append(str(line))
        )
        assert helpers.announce_cold_start(WorkerRole.CHAT, CHAT_REF) is None
        assert printed == [NOTICE]


def test_no_running_engine_gives_no_notice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    assert app_placement.low_memory_roles() == ()
