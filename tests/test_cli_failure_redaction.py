"""Each CLI line that prints the text of a failure hides the credentials in that text."""

from __future__ import annotations

import importlib
import json
import urllib.request
from pathlib import Path
from unittest import mock

import pytest
from typer.testing import CliRunner

import lilbee.cli.engine as engine_cli
import lilbee.cli.preset as cli_preset
from lilbee.cli import app
from lilbee.cli.commands import setup
from lilbee.cli.launchers import hermes_mcp
from lilbee.core.config import Config, RefusedVariableError, cfg
from lilbee.crawler import CrawlerBrowserError
from lilbee.providers.fleet.redact import REDACTED

_SECRET = "9jYg7SjjPvttfbfMLZuPjI9R"
_TEXT = f"GET http://admin:{_SECRET}@models.example.com:8080/v1/models failed"
runner = CliRunner()
cli_app_module = importlib.import_module("lilbee.cli.app")


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    snapshot = cfg.model_copy()
    monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
    cfg.data_root = tmp_path
    yield
    for name in Config.model_fields:
        setattr(cfg, name, getattr(snapshot, name))


def test_the_mcp_failure_line_hides_the_credential_and_goes_to_stderr(tmp_path: Path) -> None:
    with mock.patch("lilbee.mcp_server.main", side_effect=RuntimeError(_TEXT)):
        result = runner.invoke(app, ["mcp", "-d", str(tmp_path)])
    assert result.exit_code == 1
    assert "lilbee: the MCP server failed:" in result.stderr
    assert _SECRET not in result.stderr
    assert REDACTED in result.stderr
    assert result.stdout == ""


def test_a_failed_download_attempt_hides_the_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "download"
    folder.mkdir()
    monkeypatch.setattr("tempfile.mkdtemp", lambda *a, **k: str(folder))

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise OSError(_TEXT)

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    with (
        mock.patch.object(setup, "console") as shown,
        pytest.raises(RuntimeError, match="GGUF download failed after 3 attempts"),
    ):
        setup._download_self_check_model("repo/x", "f.gguf")
    lines = [str(call.args[0]) for call in shown.print.call_args_list]
    attempts = [line for line in lines if line.startswith("download attempt")]
    assert [line[:17] for line in attempts] == ["download attempt "] * 3
    assert all("failed: OSError(" in line for line in attempts)
    assert all(REDACTED in line for line in attempts)
    assert all(_SECRET not in line for line in lines)


@pytest.mark.parametrize("json_mode", [False, True], ids=["text", "json"])
def test_the_token_command_hides_the_credential_in_a_read_failure(json_mode: bool) -> None:
    unreadable = mock.Mock()
    unreadable.exists.return_value = True
    unreadable.read_text.side_effect = OSError(_TEXT)
    argv = ["--json", "token"] if json_mode else ["token"]
    with mock.patch("lilbee.server.auth.server_json_path", return_value=unreadable):
        result = runner.invoke(app, argv)
    assert result.exit_code == 1
    assert "Could not read server.json" in result.output
    assert _SECRET not in result.output
    assert REDACTED in result.output


@pytest.mark.parametrize("json_mode", [False, True], ids=["text", "json"])
def test_the_crawler_setup_hides_the_credential_in_an_install_failure(json_mode: bool) -> None:
    async def failing_bootstrap(on_progress: object = None) -> None:
        raise CrawlerBrowserError(_TEXT)

    argv = ["--json", "setup", "crawler"] if json_mode else ["setup", "crawler"]
    with (
        mock.patch.object(setup, "chromium_installed", return_value=False),
        mock.patch.object(setup, "bootstrap_chromium", new=failing_bootstrap),
    ):
        result = runner.invoke(app, argv)
    assert result.exit_code == 1
    assert _SECRET not in result.output
    assert REDACTED in result.output
    if json_mode:
        assert json.loads(result.output.strip().splitlines()[-1])["component"] == "chromium"
    else:
        assert "Install failed:" in result.output


def test_the_hermes_pip_failure_line_hides_the_credential() -> None:
    lines: list[str] = []
    with (
        mock.patch.object(hermes_mcp, "hermes_interpreter", return_value="/py"),
        mock.patch.object(hermes_mcp, "has_http_mcp", return_value=False),
        mock.patch.object(hermes_mcp, "_mcp_extra_requirements", return_value=["mcp"]),
        mock.patch.object(hermes_mcp.subprocess, "run", side_effect=OSError(_TEXT)),
    ):
        ended = hermes_mcp.ensure_hermes_http_mcp(
            "hermes", allow_lazy_installs=True, echo=lines.append
        )
    assert ended is False
    [failure] = [line for line in lines if line.startswith("Could not run hermes's pip")]
    assert REDACTED in failure
    assert _SECRET not in "\n".join(lines)


def _refuse_environment(json_mode: bool) -> int | str | None:
    with (
        mock.patch.object(
            cli_app_module, "refuse_environment", side_effect=RefusedVariableError(_TEXT)
        ),
        pytest.raises(SystemExit) as stopped,
    ):
        cli_app_module._refuse_environment(json_mode)
    return stopped.value.code


def test_the_environment_refusal_hides_the_credential_and_goes_to_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _refuse_environment(False) == 1
    seen = capsys.readouterr()
    assert seen.err.startswith("Error: ")
    assert REDACTED in seen.err
    assert _SECRET not in seen.err
    assert seen.out == ""


def test_the_environment_refusal_hides_the_credential_in_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _refuse_environment(True) == 1
    seen = capsys.readouterr()
    assert REDACTED in json.loads(seen.out)["error"]
    assert _SECRET not in seen.out + seen.err


def test_the_engine_refusal_hides_the_credential_and_goes_to_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    stop = engine_cli._refuse("install", RuntimeError(_TEXT))
    assert stop.exit_code == 1
    seen = capsys.readouterr()
    assert REDACTED in seen.err
    assert _SECRET not in seen.err
    assert seen.out == ""


def test_the_engine_refusal_hides_the_credential_in_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg.json_mode = True
    stop = engine_cli._refuse("install", RuntimeError(_TEXT))
    assert stop.exit_code == 1
    seen = capsys.readouterr()
    assert json.loads(seen.out)["command"] == "install"
    assert REDACTED in json.loads(seen.out)["error"]
    assert _SECRET not in seen.out + seen.err


@pytest.mark.parametrize("json_mode", [False, True], ids=["text", "json"])
def test_a_refused_preset_call_hides_the_credential(json_mode: bool, tmp_path: Path) -> None:
    argv = ["preset", "list", "-d", str(tmp_path)]
    if json_mode:
        argv = ["--json", *argv]
    with mock.patch.object(cli_preset, "list_presets", side_effect=ValueError(_TEXT)):
        result = runner.invoke(app, argv)
    assert result.exit_code == 1
    assert _SECRET not in result.output
    assert REDACTED in result.output
    if json_mode:
        assert REDACTED in json.loads(result.output.strip().splitlines()[-1])["error"]
