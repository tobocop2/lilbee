"""No surface changes an installed engine version apart from an install."""

from __future__ import annotations

import importlib.util

import pytest
from typer.testing import CliRunner

from lilbee.app import engine_service
from lilbee.app.services import Services
from lilbee.cli import engine as engine_cli
from lilbee.cli.tui import engine_commands, engine_install_flow, messages
from lilbee.cli.tui.screens.settings_engines import EnginesPane
from lilbee.core.config import Config, cfg
from lilbee.mcp_server import build_mcp_server
from lilbee.runtime.add_registry import AddRegistry
from lilbee.server.app import create_app

_GONE = "update"


def test_the_cli_has_no_update_command() -> None:
    result = CliRunner().invoke(engine_cli.engine_app, [_GONE, "--help"])

    assert result.exit_code != 0


def test_the_chat_refuses_an_update() -> None:
    result = engine_commands.run_engine_command(_GONE)

    assert not result.ok
    assert result.text == engine_commands.USAGE


def test_no_rest_route_updates_an_engine() -> None:
    paths = [route.path for route in create_app().routes if route.path.startswith("/api/engines")]

    assert paths
    assert [path for path in paths if _GONE in path] == []


async def test_no_mcp_tool_updates_an_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg, "mcp_engines_enabled", True)
    names = [tool.name for tool in await build_mcp_server().list_tools()]

    assert [name for name in names if name.startswith("engine_") and _GONE in name] == []
    assert "engine_install" in names


def test_the_engines_tab_has_no_update_action() -> None:
    assert not hasattr(EnginesPane, "action_update_build")
    assert not hasattr(engine_install_flow, "update_then")


def test_no_setting_state_or_field_holds_a_published_list() -> None:
    assert "engine_index_url" not in Config.model_fields
    assert "engine_update_registry" not in Services.__dataclass_fields__
    assert "update" not in engine_service.BuildView.__dataclass_fields__


@pytest.mark.parametrize("module", ["engine_index", "engine_update"])
def test_no_module_reads_a_published_list(module: str) -> None:
    assert importlib.util.find_spec(f"lilbee.providers.fleet.{module}") is None


def test_no_message_or_registry_serves_an_update() -> None:
    assert not [name for name in vars(messages) if name.startswith("ENGINE_UPDATE")]
    assert not hasattr(AddRegistry, "running")
