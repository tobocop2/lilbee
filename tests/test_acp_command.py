"""The `lilbee acp` command: flags, refusals and the start of the agent."""

from __future__ import annotations

import re
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from lilbee.cli import app
from lilbee.cli.commands import servers
from lilbee.core.config import cfg

runner = CliRunner()


def test_help_names_the_protocol_and_the_command_is_listed():
    help_result = runner.invoke(app, ["acp", "--help"])
    top_result = runner.invoke(app, ["--help"])
    assert help_result.exit_code == 0
    assert "Agent Client Protocol" in help_result.output
    assert re.search(r"^\W*acp\b", top_result.output, re.M)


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


def test_refuses_the_json_flag_before_it_starts_anything():
    with (
        mock.patch("lilbee.acp_server.main") as agent_main,
        mock.patch.object(servers, "apply_overrides") as overrides,
    ):
        result = runner.invoke(app, ["--json", "acp"])
    assert result.exit_code == servers.ACP_JSON_REFUSAL_EXIT_CODE
    assert servers.ACP_JSON_REFUSAL in result.output
    agent_main.assert_not_called()
    overrides.assert_not_called()


def test_a_failed_agent_ends_with_one_plain_line_naming_the_agent():
    with mock.patch("lilbee.acp_server.main", side_effect=RuntimeError("no engine")):
        result = runner.invoke(app, ["acp"])
    assert result.exit_code == 1
    assert "lilbee: the Agent Client Protocol agent failed: no engine" in result.output


def test_a_signal_exit_of_the_agent_keeps_its_code(monkeypatch):
    monkeypatch.setattr(servers, "exit_after_signal", mock.Mock())
    with mock.patch("lilbee.acp_server.main", side_effect=SystemExit(3)):
        result = runner.invoke(app, ["acp"])
    assert result.exit_code == 3
