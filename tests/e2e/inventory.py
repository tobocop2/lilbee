"""The surfaces of lilbee that an end-to-end scenario can drive, read from the code."""

from __future__ import annotations

import importlib
import pkgutil
import sys
from enum import StrEnum

import typer.main
from textual.binding import Binding
from textual.dom import DOMNode
from textual.screen import Screen
from typer.core import TyperCommand, TyperGroup, TyperOption

NOT_A_SURFACE_OPTIONS = frozenset({"--help", "--install-completion", "--show-completion"})
TUI_PACKAGE = "lilbee.cli.tui"


class Kind(StrEnum):
    """The kinds of surface, each the prefix of its ids."""

    CLI_COMMAND = "cli"
    CLI_OPTION = "cli-opt"
    TUI_SLASH = "tui-slash"
    TUI_SCREEN = "tui-screen"
    TUI_KEY = "tui-key"
    ENGINE = "engine"


def surface_id(kind: Kind, rest: str) -> str:
    """The id of one surface: its kind, a colon, then its name."""
    return f"{kind.value}:{rest}"


def _walk_commands(group: TyperCommand | TyperGroup, path: list[str]) -> tuple[set[str], set[str]]:
    """Command paths and option ids of one Typer command and everything below it."""
    commands: set[str] = set()
    options: set[str] = set()
    owner = " ".join(path) or "lilbee"
    for param in group.params:
        if not isinstance(param, TyperOption) or param.hidden:
            continue
        flags = [flag for flag in param.opts if flag.startswith("--")]
        if flags and flags[0] not in NOT_A_SURFACE_OPTIONS:
            options.add(surface_id(Kind.CLI_OPTION, f"{owner}:{flags[0]}"))
    if isinstance(group, TyperGroup):
        for name, sub in sorted(group.commands.items()):
            if sub.hidden:
                continue
            commands.add(surface_id(Kind.CLI_COMMAND, " ".join([*path, name])))
            sub_commands, sub_options = _walk_commands(sub, [*path, name])
            commands |= sub_commands
            options |= sub_options
    return commands, options


def cli_surfaces() -> dict[Kind, frozenset[str]]:
    """Every visible command path and long option of the Typer app."""
    from lilbee.cli import app

    root = typer.main.get_command(app)
    commands, options = _walk_commands(root, [])
    return {Kind.CLI_COMMAND: frozenset(commands), Kind.CLI_OPTION: frozenset(options)}


def _import_tui_modules() -> None:
    """Import every module of the TUI so each class shows up as a subclass."""
    package = importlib.import_module(TUI_PACKAGE)
    for info in pkgutil.walk_packages(package.__path__, f"{TUI_PACKAGE}."):
        importlib.import_module(info.name)


def _subclasses(base: type) -> set[type]:
    """Every class below `base`, at any depth."""
    found: set[type] = set()
    todo = [base]
    while todo:
        for sub in todo.pop().__subclasses__():
            if sub not in found:
                found.add(sub)
                todo.append(sub)
    return found


def _lilbee_classes(base: type) -> list[type]:
    """The classes below `base` that lilbee itself defines, ordered by name."""
    mine = [c for c in _subclasses(base) if _is_defined_in_tui(c)]
    return sorted(mine, key=lambda c: (c.__module__, c.__qualname__))


def _is_defined_in_tui(cls: type) -> bool:
    """True when a TUI module holds the class under its own name.

    A test stand-in copies the module name of the class it replaces but is not an attribute
    of that module, so it does not count.
    """
    if not cls.__module__.startswith(f"{TUI_PACKAGE}."):
        return False
    module = sys.modules.get(cls.__module__)
    return getattr(module, cls.__name__, None) is cls


def tui_surfaces() -> dict[Kind, frozenset[str]]:
    """Slash commands, screens and key bindings of the TUI."""
    from lilbee.cli.tui.command_registry import COMMANDS

    _import_tui_modules()
    slash = {surface_id(Kind.TUI_SLASH, command.name) for command in COMMANDS}
    screens = {surface_id(Kind.TUI_SCREEN, c.__name__) for c in _lilbee_classes(Screen)}
    keys: set[str] = set()
    for owner in _lilbee_classes(DOMNode):
        for binding in Binding.make_bindings(vars(owner).get("BINDINGS", [])):
            keys.add(surface_id(Kind.TUI_KEY, f"{owner.__name__}:{binding.key}:{binding.action}"))
    return {
        Kind.TUI_SLASH: frozenset(slash),
        Kind.TUI_SCREEN: frozenset(screens),
        Kind.TUI_KEY: frozenset(keys),
    }


def engine_surfaces() -> dict[Kind, frozenset[str]]:
    """Every engine the fleet can launch."""
    from lilbee.providers.fleet.engines.base import EngineName

    return {Kind.ENGINE: frozenset(surface_id(Kind.ENGINE, name.value) for name in EngineName)}


def inventory() -> dict[Kind, frozenset[str]]:
    """All surfaces, grouped by kind."""
    return {**cli_surfaces(), **tui_surfaces(), **engine_surfaces()}
