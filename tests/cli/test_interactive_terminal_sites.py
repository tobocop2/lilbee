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
        if self.closed:
            raise ValueError("I/O operation on closed file")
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


@pytest.fixture
def stdin_closed_stdout_tty(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    closed = _Stream(tty=True)
    closed.close()
    monkeypatch.setattr("sys.stdin", closed)
    monkeypatch.setattr("sys.stdout", _Stream(tty=True))
    run_tui = MagicMock()
    monkeypatch.setattr("lilbee.cli.tui.run_tui", run_tui)
    return run_tui


def test_chat_with_stdin_closed_refuses_without_starting_the_tui(
    stdin_closed_stdout_tty: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from lilbee.cli.commands.search_chat import chat

    monkeypatch.setattr(cfg, "json_mode", False)
    with pytest.raises(SystemExit) as exit_info:
        chat(
            data_dir=None,
            model=None,
            use_global=False,
            temperature=None,
            top_p=None,
            top_k_sampling=None,
            repeat_penalty=None,
            num_ctx=None,
            seed=None,
        )
    assert exit_info.value.code == 1
    assert "Chat requires a terminal." in capsys.readouterr().err
    stdin_closed_stdout_tty.assert_not_called()


def test_default_command_with_stdin_closed_refuses_without_starting_the_tui(
    stdin_closed_stdout_tty: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from lilbee.cli.app import _default

    monkeypatch.setattr(cfg, "json_mode", False)
    ctx = MagicMock()
    ctx.invoked_subcommand = None
    with pytest.raises(SystemExit) as exit_info:
        _default(
            ctx,
            data_dir=None,
            model=None,
            json_output=False,
            use_global=False,
            log_level=None,
            show_version=False,
        )
    assert exit_info.value.code == 1
    assert "Interactive chat requires a terminal." in capsys.readouterr().err
    stdin_closed_stdout_tty.assert_not_called()
