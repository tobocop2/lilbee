"""The engine docs name the engines, roles, install modes and commands that the code has."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import typer.main
from typer.core import TyperGroup

from lilbee.catalog import runnable
from lilbee.cli import app
from lilbee.providers.fleet import host_caps
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.engines.proof import (
    HAS_RECORD,
    coverage,
    experimental_devices,
    is_proven,
)

REPO = Path(__file__).resolve().parents[1]
ENGINE_DOCS = REPO / "docs" / "engines"
README = REPO / "README.md"
NUMBER_WORDS = {7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
README_SECTION = ("### Several engines", "### Tested GPUs and backends")
README_SECTION_NAME = "README.md section"
PAGES = [*(path.name for path in sorted(ENGINE_DOCS.glob("*.md"))), README_SECTION_NAME]
FENCE = re.compile(r"```.*?```", re.DOTALL)
SPAN = re.compile(r"`([^`\n]+)`")
COMMAND = re.compile(r"\blilbee((?: [a-z][a-z-]*)+)")


def _column(name: str) -> dict[str, str]:
    """One column of the engine table, keyed by engine name."""
    lines = (ENGINE_DOCS / "README.md").read_text(encoding="utf-8").split("\n")
    start = next(n for n, line in enumerate(lines) if line.startswith("| Engine |"))
    header = [cell.strip() for cell in lines[start].strip().strip("|").split("|")]
    assert name in header, f"the engine table has no {name!r} column"
    column: dict[str, str] = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        assert len(cells) == len(header), f"a row with {len(cells)} cells: {line}"
        column[cells[0].strip("`")] = cells[header.index(name)]
    return column


def _routes() -> dict[str, set[str]]:
    """The install route of each engine in the coverage record."""
    routes: dict[str, set[str]] = {}
    for row in coverage():
        routes.setdefault(row["engine"], set()).add(row["route"])
    return routes


def test_the_table_lists_every_engine_of_the_code() -> None:
    assert set(_column("Roles")) == {name.value for name in EngineName}
    assert len(EngineName) > 1


def test_the_page_says_how_many_engines_there_are() -> None:
    text = (ENGINE_DOCS / "README.md").read_text(encoding="utf-8")
    assert f"runs on {NUMBER_WORDS[len(EngineName)]} engines" in text
    assert f"runs on {NUMBER_WORDS[len(EngineName)]} engines" in README.read_text(encoding="utf-8")


def test_the_roles_of_each_row_are_the_roles_the_adapter_serves() -> None:
    roles = _column("Roles")
    assert roles
    for name, adapter in ADAPTERS.items():
        listed = {role.strip() for role in roles[name.value].split(",")}
        assert listed == {role.value for role in adapter.served_roles}, name.value


def test_a_row_says_bundled_only_for_a_bundled_adapter() -> None:
    modes = _column("How you get it")
    assert modes
    for name, adapter in ADAPTERS.items():
        assert modes[name.value].startswith("bundled") is adapter.bundled, name.value


def test_the_install_mode_of_each_row_is_the_route_of_the_coverage_record() -> None:
    modes = _column("How you get it")
    routes = _routes()
    for engine, mode in modes.items():
        (route,) = routes[engine]
        if route == "user-installed":
            assert mode == "you install it", engine
        else:
            assert route == "pack", engine
            assert "pack" in mode, engine


def test_a_reason_names_each_device_that_has_no_record() -> None:
    reasons = _column("Why choose it")
    assert reasons
    for engine, reason in reasons.items():
        devices = experimental_devices(engine)
        assert ("not recorded" in reason.lower()) is bool(devices), engine
        missing = [device for device in devices if device not in reason]
        assert not missing, f"{engine}: the reason does not name {missing}"


def test_a_reason_says_not_recorded_of_no_device_that_has_a_record() -> None:
    reasons = _column("Why choose it")
    assert reasons
    for engine, reason in reasons.items():
        recorded = [
            row["device_label"]
            for row in coverage()
            if row["engine"] == engine and row["status"] in HAS_RECORD
        ]
        for sentence in (s for s in reason.split(". ") if "not recorded" in s):
            for device in recorded:
                suffix = "" if device.endswith("Windows") else "(?! on Windows)"
                assert not re.search(re.escape(device) + suffix, sentence), (engine, sentence)


def test_the_formats_of_each_row_are_the_formats_the_adapter_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The row lists every format, so it is read on a host with no NPU, where all load."""
    no_npu = host_caps.collect(
        system="Linux", machine="x86_64", cpu_info={}, nvidia=None, accel_devices=[]
    )
    monkeypatch.setattr(runnable, "session_host", lambda: no_npu)
    formats = _column("Formats")
    assert formats
    for name, adapter in ADAPTERS.items():
        listed = set(re.findall(r"`([^`]+)`", formats[name.value]))
        assert listed == {fmt.value for fmt in adapter.formats}, name.value


def test_an_engine_that_auto_chooses_is_llama_cpp_or_has_a_record_on_every_device() -> None:
    """The product owns only this half of the rule; the order of the default engines is code."""
    chosen = _column("Chosen by `auto`")
    assert chosen
    yes = [engine for engine, cell in chosen.items() if cell.startswith("yes")]
    assert EngineName.LLAMA.value in yes
    for engine in yes:
        assert engine == EngineName.LLAMA.value or is_proven(engine), engine


def _commands_of(text: str) -> list[str]:
    """Every `lilbee ...` command that sits in a code block or an inline code span."""
    spans = FENCE.findall(text) + SPAN.findall(FENCE.sub("", text))
    return [match.group(1) for span in spans for match in COMMAND.finditer(span)]


def _runs(words: list[str]) -> bool:
    """Whether the words name a command of the CLI, with only arguments after the command."""
    command = typer.main.get_command(app)
    for word in words:
        if not isinstance(command, TyperGroup):
            return True
        if word not in command.commands:
            return False
        command = command.commands[word]
    return True


def _doc_text(name: str) -> str:
    """The text of one engine page, or of the new section of the top-level README."""
    if name != README_SECTION_NAME:
        return (ENGINE_DOCS / name).read_text(encoding="utf-8")
    first, last = README_SECTION
    readme = README.read_text(encoding="utf-8")
    assert first in readme, f"README.md has no section {first!r}"
    assert last in readme.split(first)[1], f"README.md has no heading {last!r} after it"
    return readme.split(first)[1].split(last)[0]


PAGES = [path.name for path in sorted(ENGINE_DOCS.glob("*.md"))] + [README_SECTION_NAME]


def test_the_command_check_sees_the_commands_of_the_pages() -> None:
    commands = [command for name in PAGES for command in _commands_of(_doc_text(name))]
    assert len(commands) > 20
    assert " engine install" in commands
    assert " placement set" in commands


def test_the_command_check_refuses_a_command_that_does_not_exist() -> None:
    assert _runs(["engine", "install", "tei"])
    assert not _runs(["engine", "bogus"])
    assert not _runs(["bogus"])


@pytest.mark.parametrize("name", PAGES)
def test_every_command_of_a_page_is_a_command_of_the_cli(name: str) -> None:
    commands = _commands_of(_doc_text(name))
    unknown = [command for command in commands if not _runs(command.split())]
    assert not unknown, f"{name} names commands that the CLI does not have: {unknown}"
