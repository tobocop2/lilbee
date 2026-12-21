"""The CLI's styled error and warning lines print their text literally and carry their style."""

from __future__ import annotations

import io

import pytest
import typer
from rich.text import Text

from lilbee.cli import theme
from lilbee.cli.commands import _shared
from lilbee.cli.helpers import print_error_text, print_prefixed
from lilbee.core.config import cfg
from lilbee.runtime.cancellation import INTERRUPTED_EXIT_STATUS
from lilbee.runtime.console import PlainConsole

_RED = "\x1b[31m"
_YELLOW = "\x1b[33m"
_RESET = "\x1b[0m"
_LITERAL = "bad value x[a:b:c] :smile: [red]not markup[/red]"


@pytest.fixture(autouse=True)
def _color_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)


def _console() -> tuple[PlainConsole, io.StringIO]:
    sink = io.StringIO()
    return PlainConsole(file=sink, force_terminal=True, width=200), sink


def _plain(sink: io.StringIO) -> str:
    return Text.from_ansi(sink.getvalue()).plain


def test_a_prefixed_line_prints_the_prefix_then_the_detail_as_typed() -> None:
    con, sink = _console()
    print_prefixed(con, "Error: ", _LITERAL, style=theme.ERROR)
    assert _plain(sink) == f"Error: {_LITERAL}\n"


def test_a_prefixed_line_styles_the_prefix_and_leaves_the_detail_plain() -> None:
    con, sink = _console()
    print_prefixed(con, "Warning: ", "disk is slow", style=theme.WARNING)
    assert sink.getvalue() == f"{_YELLOW}Warning: {_RESET}disk is slow\n"


def test_a_prefixed_line_hides_a_credential_in_the_detail() -> None:
    con, sink = _console()
    print_prefixed(con, "Error: ", "call failed: Bearer sk-abcdefghijklmnopqrstuvwx", style="red")
    assert "sk-abcdefghijklmnopqrstuvwx" not in sink.getvalue()
    assert _plain(sink).startswith("Error: call failed: ")


def test_an_error_text_line_prints_literally_in_the_error_style() -> None:
    con, sink = _console()
    print_error_text(con, _LITERAL)
    assert sink.getvalue() == f"{_RED}{_LITERAL}{_RESET}\n"


def test_an_error_text_line_hides_a_credential_in_the_detail() -> None:
    con, sink = _console()
    print_error_text(con, "call failed: Bearer sk-abcdefghijklmnopqrstuvwx")
    assert "sk-abcdefghijklmnopqrstuvwx" not in sink.getvalue()
    assert _plain(sink).startswith("call failed: ")


def test_fail_prints_the_error_prefix_and_the_message_then_exits_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    con, sink = _console()
    monkeypatch.setattr(_shared, "console", con)
    monkeypatch.setattr(cfg, "json_mode", False)
    with pytest.raises(typer.Exit) as caught:
        _shared.fail(_LITERAL)
    assert caught.value.exit_code == 1
    assert sink.getvalue() == f"{_RED}Error: {_RESET}{_LITERAL}\n"


def test_an_interrupted_command_prints_its_message_as_a_warning_and_exits_130(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    con, sink = _console()
    monkeypatch.setattr(_shared, "console", con)
    monkeypatch.setattr(cfg, "json_mode", False)
    with pytest.raises(SystemExit) as caught:
        _shared.exit_interrupted("Stopped by Ctrl+C. :wave:")
    assert caught.value.code == INTERRUPTED_EXIT_STATUS
    assert sink.getvalue() == f"{_YELLOW}Stopped by Ctrl+C. :wave:{_RESET}\n"
