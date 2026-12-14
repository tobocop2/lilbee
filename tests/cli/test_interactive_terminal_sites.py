"""The engine command and the setup gate ask no question when stdout is piped."""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import pytest

from lilbee.app.engine_service import EmbedConfirmRequiredError, EngineRefusedError
from lilbee.cli.engine import _confirming
from lilbee.cli.launchers.setup_gate import _marker_path, confirm_first_run_setup
from lilbee.core.config import cfg


class _Stream(io.StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


@pytest.fixture
def stdin_tty_stdout_piped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", _Stream(tty=True))
    monkeypatch.setattr("sys.stdout", _Stream(tty=False))


def test_engine_change_with_stdout_piped_refuses_without_asking(
    stdin_tty_stdout_piped: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cfg, "json_mode", False)
    calls: list[bool] = []

    def action(confirmed: bool) -> str:
        calls.append(confirmed)
        raise EmbedConfirmRequiredError("library", 3)

    with (
        patch("lilbee.cli.engine.typer.confirm") as confirm,
        pytest.raises(EngineRefusedError, match="Run the command again with --yes"),
    ):
        _confirming(action, False)
    confirm.assert_not_called()
    assert calls == [False]


def test_engine_change_with_both_streams_a_terminal_asks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg, "json_mode", False)
    monkeypatch.setattr("sys.stdin", _Stream(tty=True))
    monkeypatch.setattr("sys.stdout", _Stream(tty=True))

    def action(confirmed: bool) -> str:
        if not confirmed:
            raise EmbedConfirmRequiredError("library", 3)
        return "openvino"

    with patch("lilbee.cli.engine.typer.confirm", return_value=True) as confirm:
        assert _confirming(action, False) == "openvino"
    confirm.assert_called_once()


def test_first_run_setup_with_stdout_piped_records_consent_without_asking(
    stdin_tty_stdout_piped: None, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    printed = MagicMock()
    with patch("lilbee.cli.launchers.setup_gate.typer.confirm") as confirm:
        proceeded = confirm_first_run_setup(
            marker_name="piped-client", client_name="Piped", print_plan=printed, assume_yes=False
        )
    assert proceeded is True
    confirm.assert_not_called()
    printed.assert_called_once_with()
    assert _marker_path("piped-client").is_file()


def test_first_run_setup_with_both_streams_a_terminal_asks(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    monkeypatch.setattr("sys.stdin", _Stream(tty=True))
    monkeypatch.setattr("sys.stdout", _Stream(tty=True))
    with patch("lilbee.cli.launchers.setup_gate.typer.confirm", return_value=False) as confirm:
        proceeded = confirm_first_run_setup(
            marker_name="tty-client", client_name="Tty", print_plan=MagicMock(), assume_yes=False
        )
    assert proceeded is False
    confirm.assert_called_once()
    assert not _marker_path("tty-client").exists()
