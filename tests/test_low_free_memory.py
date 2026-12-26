"""A role that fits the machine but not the memory free now starts, and every surface says so."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest
from typer.testing import CliRunner

from lilbee.app import placement as app_placement
from lilbee.app.engine_choice import BookReading
from lilbee.cli import helpers, log_routing
from lilbee.cli import placement as cli_placement
from lilbee.cli.placement import placement_app
from lilbee.core.config import cfg
from lilbee.mcp_server import get_placement_tool
from lilbee.providers.fleet import planning
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.engines.base import EngineName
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
    monkeypatch.setattr(planning, "_plan_free_system_memory", lambda _e: int(free_gib * GIB))
    return CardEngine(
        EngineName.LLAMA.value,
        tmp_path / "engine-server",
        ROLES,
        devices,
        backend=backend,
        cpu_only=cpu_only,
    )


def _launch(
    engine: CardEngine, caplog: pytest.LogCaptureFixture
) -> tuple[set[WorkerRole], list[str]]:
    with caplog.at_level("WARNING"):
        plan = planning.plan_all_launches(engines=engines_for_all_roles(engine))
    warned = [r.getMessage() for r in caplog.records if "is free" in r.getMessage()]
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


@pytest.fixture
def mac_view(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The placement every surface reads: a Mac with 18 GiB free and a 24 GiB chat model."""
    engine = _engine(monkeypatch, tmp_path, "unified memory", 18)
    reading = BookReading(adapters=engines_for_all_roles(engine), notices={})
    monkeypatch.setattr(app_placement, "_planning_engines", lambda: reading)


_ROW = {
    "role": "chat",
    "model": CHAT_REF,
    "needed_bytes": CHAT_GIB * GIB,
    "free_bytes": 18 * GIB,
    "notice": NOTICE,
}


@pytest.mark.usefixtures("mac_view")
class TestEverySurfaceShowsTheSameRow:
    @pytest.fixture(autouse=True)
    def _keep_the_host_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The command keeps the settings of the fixture host."""
        monkeypatch.setattr(cli_placement, "_apply_placement_overrides", lambda **_kw: None)

    def test_the_rest_response(self) -> None:
        response = PlacementResponse.from_view(app_placement.get_placement())
        assert response.model_dump(mode="json")["low_memory"] == [_ROW]

    def test_the_mcp_tool(self) -> None:
        assert get_placement_tool()["low_memory"] == [_ROW]

    def test_the_command_line(self) -> None:
        result = CliRunner().invoke(placement_app, ["show"])
        assert result.exit_code == 0, result.output
        assert NOTICE in " ".join(result.output.split())

    def test_the_json_command_line(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(cfg, "json_mode", True)
        result = CliRunner().invoke(placement_app, ["show"])
        assert json.loads(result.output)["low_memory"] == [_ROW]

    def test_the_notices_of_the_asked_role(self) -> None:
        assert app_placement.low_memory_notices(WorkerRole.CHAT) == [NOTICE]
        assert app_placement.low_memory_notices(WorkerRole.EMBED) == []

    @pytest.mark.parametrize("log_on_terminal", [False, True])
    def test_the_line_before_a_cold_start(
        self, monkeypatch: pytest.MonkeyPatch, log_on_terminal: bool
    ) -> None:
        monkeypatch.setattr(cfg, "json_mode", False)
        monkeypatch.setattr(log_routing, "warnings_reach_terminal", lambda: log_on_terminal)
        printed: list[str] = []
        monkeypatch.setattr(
            PlainConsole, "print", lambda _self, line, **_kw: printed.append(str(line))
        )
        services = mock.MagicMock()
        services.provider.role_ready.return_value = False
        monkeypatch.setattr("lilbee.app.services.get_services", lambda: services)
        assert helpers.announce_cold_start(WorkerRole.CHAT, CHAT_REF) is not None
        assert printed[0].startswith("Starting chat engine")
        assert printed[1:] == ([] if log_on_terminal else [NOTICE])


def test_an_unreadable_placement_gives_no_notice(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(_reading: object) -> None:
        raise OSError("no probe")

    monkeypatch.setattr(app_placement, "_read_placement", _fail)
    monkeypatch.setattr(app_placement, "_planning_engines", lambda: None)
    assert app_placement.low_memory_notices(WorkerRole.CHAT) == []
