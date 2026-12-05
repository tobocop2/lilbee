"""The inventory reads each surface kind from the code, and a new surface shows up in it."""

from __future__ import annotations

import gc
import sys
import types
from collections.abc import Iterator
from typing import ClassVar

import pytest
import typer
import typer.main
from textual.binding import Binding, BindingType
from textual.screen import Screen

from lilbee.cli import app
from tests.e2e.inventory import (
    Kind,
    _walk_commands,
    cli_surfaces,
    engine_surfaces,
    inventory,
    surface_id,
    tui_surfaces,
)

FAKE_MODULE = "lilbee.cli.tui.fake_e2e_screen"


def test_every_kind_has_surfaces() -> None:
    found = inventory()
    assert set(found) == set(Kind)
    assert {kind: len(items) for kind, items in found.items() if not items} == {}


def test_every_id_starts_with_its_kind() -> None:
    for kind, items in inventory().items():
        assert items
        assert {i for i in items if not i.startswith(f"{kind.value}:")} == set()


def test_known_surfaces_are_listed() -> None:
    found = inventory()
    assert "cli:version" in found[Kind.CLI_COMMAND]
    assert "cli-opt:lilbee:--json" in found[Kind.CLI_OPTION]
    assert "tui-slash:/model" in found[Kind.TUI_SLASH]
    assert "tui-screen:ChatScreen" in found[Kind.TUI_SCREEN]
    assert "engine:llama.cpp" in found[Kind.ENGINE]
    assert any(i.endswith(":j:cursor_down") for i in found[Kind.TUI_KEY])


def test_nested_commands_carry_their_path() -> None:
    assert any(" " in i for i in cli_surfaces()[Kind.CLI_COMMAND])


def test_help_and_completion_flags_are_no_surface() -> None:
    options = cli_surfaces()[Kind.CLI_OPTION]
    assert options
    assert {o for o in options if o.endswith(("--help", "-completion"))} == set()


def test_hidden_commands_and_options_are_no_surface() -> None:
    sample = typer.Typer()

    @sample.command()
    def visible(
        shown: str = typer.Option("", "--shown"),
        secret: str = typer.Option("", "--secret", hidden=True),
    ) -> None: ...

    @sample.command(hidden=True)
    def invisible() -> None: ...

    @sample.command()
    def other() -> None: ...

    commands, options = _walk_commands(typer.main.get_command(sample), [])
    assert commands == {"cli:visible", "cli:other"}
    assert options == {"cli-opt:visible:--shown"}


def test_a_new_cli_command_shows_up(monkeypatch: pytest.MonkeyPatch) -> None:
    before = cli_surfaces()
    monkeypatch.setattr(app, "registered_commands", list(app.registered_commands))

    @app.command("e2e-fake-command")
    def fake(flag: bool = False) -> None: ...

    after = cli_surfaces()
    assert after[Kind.CLI_COMMAND] - before[Kind.CLI_COMMAND] == {"cli:e2e-fake-command"}
    assert "cli:e2e-fake-command" not in before[Kind.CLI_COMMAND]
    assert after[Kind.CLI_OPTION] - before[Kind.CLI_OPTION] == {"cli-opt:e2e-fake-command:--flag"}


@pytest.fixture
def fake_screen() -> Iterator[type[Screen[None]]]:
    class FakeE2eScreen(Screen[None]):
        BINDINGS: ClassVar[list[BindingType]] = [Binding("ctrl+y", "fake_action", "Fake")]

    FakeE2eScreen.__module__ = FAKE_MODULE
    module = types.ModuleType(FAKE_MODULE)
    module.FakeE2eScreen = FakeE2eScreen  # type: ignore[attr-defined]
    sys.modules[FAKE_MODULE] = module
    try:
        yield FakeE2eScreen
    finally:
        del sys.modules[FAKE_MODULE]
        FakeE2eScreen.__module__ = __name__
        del FakeE2eScreen
        gc.collect()


def test_a_new_screen_binding_shows_up(fake_screen: type[Screen[None]]) -> None:
    found = tui_surfaces()
    assert surface_id(Kind.TUI_SCREEN, "FakeE2eScreen") in found[Kind.TUI_SCREEN]
    assert "tui-key:FakeE2eScreen:ctrl+y:fake_action" in found[Kind.TUI_KEY]


def test_a_screen_outside_lilbee_is_no_surface() -> None:
    class ForeignScreen(Screen[None]):
        BINDINGS: ClassVar[list[BindingType]] = [Binding("ctrl+y", "foreign_action", "Foreign")]

    found = tui_surfaces()
    assert "tui-screen:ForeignScreen" not in found[Kind.TUI_SCREEN]
    assert "tui-key:ForeignScreen:ctrl+y:foreign_action" not in found[Kind.TUI_KEY]


def test_a_stand_in_that_copies_a_tui_module_name_is_no_surface() -> None:
    from lilbee.cli.tui.screens.chat import ChatScreen

    stand_in = type(
        "ExitingChatScreen",
        (ChatScreen,),
        {"__module__": ChatScreen.__module__, "BINDINGS": [Binding("ctrl+y", "stand_in", "X")]},
    )
    found = tui_surfaces()
    assert stand_in.__module__.startswith("lilbee.cli.tui.")
    assert "tui-screen:ExitingChatScreen" not in found[Kind.TUI_SCREEN]
    assert "tui-key:ExitingChatScreen:ctrl+y:stand_in" not in found[Kind.TUI_KEY]
    assert "tui-screen:ChatScreen" in found[Kind.TUI_SCREEN]


def test_every_engine_name_is_a_surface() -> None:
    from lilbee.providers.fleet.engines.base import EngineName

    expected = {surface_id(Kind.ENGINE, name.value) for name in EngineName}
    assert expected
    assert engine_surfaces()[Kind.ENGINE] == expected
