"""The `lilbee acp` command: flags, refusals and the start of the agent."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest
from typer.testing import CliRunner

from lilbee.cli import app
from lilbee.cli.commands import servers
from lilbee.core.config import cfg
from tests._cli_text import plain_cli_text

runner = CliRunner()

JSON_REFUSAL = "lilbee: --json does not apply to acp. The protocol stream is JSON-RPC."


def test_help_names_the_protocol_and_the_command_is_listed():
    help_result = runner.invoke(app, ["acp", "--help"])
    top_result = runner.invoke(app, ["--help"])
    assert help_result.exit_code == 0
    assert "Agent Client Protocol" in plain_cli_text(help_result.output)
    assert "acp Run lilbee as an Agent Client Protocol agent" in plain_cli_text(top_result.output)


def test_applies_the_data_dir_then_starts_the_agent(tmp_path: Path):
    alt = tmp_path / "alt"
    applied_root: list[Path] = []
    with mock.patch(
        "lilbee.acp_server.main", side_effect=lambda: applied_root.append(cfg.data_root)
    ) as agent_main:
        result = runner.invoke(app, ["acp", "--data-dir", str(alt)])
    assert result.exit_code == 0, result.output
    agent_main.assert_called_once_with()
    assert applied_root == [alt]


@pytest.mark.parametrize(
    ("command", "target"),
    [("mcp", "lilbee.mcp_server.main"), ("acp", "lilbee.acp_server.main")],
)
def test_the_data_dir_and_the_global_flag_reach_the_overrides(
    command: str, target: str, tmp_path: Path
):
    with mock.patch(target), mock.patch.object(servers, "apply_overrides") as overrides:
        result = runner.invoke(app, [command, "--data-dir", str(tmp_path), "--global"])
    assert result.exit_code == 0, result.output
    overrides.assert_called_once_with(data_dir=tmp_path, use_global=True)


def test_refuses_the_json_flag_on_stderr_before_it_starts_anything():
    with (
        mock.patch("lilbee.acp_server.main") as agent_main,
        mock.patch.object(servers, "apply_overrides") as overrides,
    ):
        result = runner.invoke(app, ["--json", "acp"])
    assert result.exit_code == 2
    assert result.stderr.strip() == JSON_REFUSAL
    assert result.stdout == ""
    agent_main.assert_not_called()
    overrides.assert_not_called()


@pytest.mark.parametrize(
    ("failure", "line"),
    [
        (RuntimeError("no engine"), "no engine"),
        (RuntimeError(""), "RuntimeError"),
    ],
)
def test_a_failed_agent_ends_with_one_plain_line_on_stderr(failure: Exception, line: str):
    with mock.patch("lilbee.acp_server.main", side_effect=failure):
        result = runner.invoke(app, ["acp"])
    assert result.exit_code == 1
    assert result.stderr.strip() == f"lilbee: the Agent Client Protocol agent failed: {line}"
    assert result.stdout == ""


def test_a_signal_exit_of_the_agent_keeps_its_code(monkeypatch):
    after_signal = mock.Mock()
    monkeypatch.setattr(servers, "exit_after_signal", after_signal)
    with mock.patch("lilbee.acp_server.main", side_effect=SystemExit(3)):
        result = runner.invoke(app, ["acp"])
    assert result.exit_code == 3
    after_signal.assert_called_once_with(3)


@pytest.mark.parametrize("status", [0, 130])
def test_the_exit_status_after_the_stop_is_the_status_of_the_process(monkeypatch, status: int):
    stop = mock.Mock(return_value=status)
    monkeypatch.setattr(servers, "exit_status_after_stop", stop)
    with mock.patch("lilbee.acp_server.main"):
        result = runner.invoke(app, ["acp"])
    assert result.exit_code == status
    stop.assert_called_once_with(0)
