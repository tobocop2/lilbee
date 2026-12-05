"""Every surface has a scenario or a waiver that names an issue; a new surface fails this test."""

from __future__ import annotations

from pathlib import Path

import pytest

from lilbee.cli import app
from tests.e2e.inventory import Kind, inventory
from tests.e2e.scenarios import Scenario, ScenarioError, Waiver, load_scenarios, load_waivers
from tests.e2e.surface_coverage import coverage_problems

SURFACES = {
    Kind.CLI_COMMAND: frozenset({"cli:alpha", "cli:beta"}),
    Kind.CLI_OPTION: frozenset({"cli-opt:alpha:--one"}),
    Kind.TUI_SLASH: frozenset({"tui-slash:/x"}),
    Kind.TUI_SCREEN: frozenset({"tui-screen:S"}),
    Kind.TUI_KEY: frozenset({"tui-key:S:q:quit"}),
    Kind.ENGINE: frozenset({"engine:e"}),
}
WAIVE_ALL = [Waiver(surface=s, issue="#1") for items in SURFACES.values() for s in sorted(items)]


def _waive_except(*skipped: str) -> list[Waiver]:
    return [w for w in WAIVE_ALL if w.surface not in skipped]


def _scenario(*covers: str) -> Scenario:
    return Scenario(id="s", source=Path("s.toml"), declared_covers=covers, recipe="engine-cell")


def test_the_repository_is_covered_or_waived() -> None:
    assert coverage_problems(inventory(), load_scenarios(), load_waivers()) == []


def test_the_engine_matrix_covers_every_engine_but_lemonade() -> None:
    engines = inventory()[Kind.ENGINE]
    covered = set().union(*(s.covers for s in load_scenarios()))
    waived = {e for e in engines if any(w.matches(e) for w in load_waivers())}
    assert engines
    assert engines - covered == {"engine:lemonade"}
    assert waived == {"engine:lemonade"}


def test_the_repository_has_a_scenario_file_and_waivers() -> None:
    assert load_scenarios()
    assert load_waivers()


def test_a_new_cli_command_with_no_scenario_or_waiver_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app, "registered_commands", list(app.registered_commands))

    @app.command("e2e-fake-command")
    def fake() -> None: ...

    problems = coverage_problems(inventory(), load_scenarios(), load_waivers())
    assert problems == ["cli:e2e-fake-command has no scenario and no waiver"]


def test_a_new_cli_option_with_no_scenario_or_waiver_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app, "registered_commands", list(app.registered_commands))

    @app.command("version")
    def fake(extra: bool = False) -> None: ...

    problems = coverage_problems(inventory(), load_scenarios(), load_waivers())
    assert "cli-opt:version:--extra has no scenario and no waiver" in problems


def test_a_scenario_covers_its_surface() -> None:
    problems = coverage_problems(SURFACES, [_scenario("cli:alpha")], _waive_except("cli:alpha"))
    assert problems == []


def test_a_waiver_for_a_covered_surface_is_not_needed() -> None:
    problems = coverage_problems(SURFACES, [_scenario("cli:alpha")], WAIVE_ALL)
    assert problems == ["waiver cli:alpha is not needed: every match has a scenario"]


def test_a_glob_is_no_waiver() -> None:
    glob = [Waiver(surface="cli:*", issue="#1"), *_waive_except("cli:alpha", "cli:beta")]
    problems = coverage_problems(SURFACES, [], glob)
    assert "waiver cli:* matches no surface" in problems
    assert "cli:alpha has no scenario and no waiver" in problems


def test_an_uncovered_surface_without_a_waiver_fails() -> None:
    problems = coverage_problems(SURFACES, [], _waive_except("cli:alpha", "cli:beta"))
    assert problems == [
        "cli:alpha has no scenario and no waiver",
        "cli:beta has no scenario and no waiver",
    ]


def test_a_surface_with_a_scenario_needs_no_waiver() -> None:
    covering = _scenario(*sorted(set().union(*SURFACES.values())))
    assert coverage_problems(SURFACES, [covering], []) == []


def test_a_waiver_that_matches_no_surface_fails() -> None:
    stale = [*WAIVE_ALL, Waiver(surface="cli:gone", issue="#1")]
    assert coverage_problems(SURFACES, [], stale) == ["waiver cli:gone matches no surface"]


def test_a_scenario_that_names_no_surface_fails() -> None:
    problems = coverage_problems(SURFACES, [_scenario("cli:missing")], WAIVE_ALL)
    assert problems == ["scenario s covers cli:missing, which is no surface"]


def test_a_kind_with_no_surfaces_fails() -> None:
    thin = {**SURFACES, Kind.ENGINE: frozenset()}
    problems = coverage_problems(thin, [], _waive_except("engine:e"))
    assert "the census found no engine surface" in problems


def test_a_waiver_names_one_surface_whole_not_a_prefix() -> None:
    ask = Waiver(surface="cli:ask", issue="#1")
    assert ask.matches("cli:ask")
    assert not ask.matches("cli:ask-more")
    assert not ask.matches("cli:as")
    surfaces = {**SURFACES, Kind.CLI_COMMAND: frozenset({"cli:ask", "cli:ask-more"})}
    waivers = [w for w in WAIVE_ALL if not w.surface.startswith("cli:")] + [ask]
    problems = coverage_problems(surfaces, [], waivers)
    assert problems == ["cli:ask-more has no scenario and no waiver"]


def test_the_same_surface_waived_twice_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "waivers.toml"
    one = '[[waiver]]\nsurface = "cli:a"\nissue = "#1"\n'
    path.write_text(one + one, encoding="utf-8")
    with pytest.raises(ScenarioError, match="'cli:a': listed twice"):
        load_waivers(path)


def test_a_waiver_with_no_issue_or_ruling_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "waivers.toml"
    path.write_text('[[waiver]]\nsurface = "cli:*"\n', encoding="utf-8")
    with pytest.raises(ScenarioError, match="give an issue or a ruling"):
        load_waivers(path)


def test_a_waiver_with_both_issue_and_ruling_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "waivers.toml"
    both = '[[waiver]]\nsurface = "cli:*"\nissue = "#1"\nruling = "r.md"\n'
    path.write_text(both, encoding="utf-8")
    with pytest.raises(ScenarioError, match="give an issue or a ruling"):
        load_waivers(path)


@pytest.mark.parametrize("issue", ["2070", "#", "#0", "#12a", "see issue", ""])
def test_a_waiver_issue_must_be_a_number(tmp_path: Path, issue: str) -> None:
    path = tmp_path / "waivers.toml"
    path.write_text(f'[[waiver]]\nsurface = "cli:*"\nissue = "{issue}"\n', encoding="utf-8")
    with pytest.raises(ScenarioError, match="is not like #123"):
        load_waivers(path)


def test_a_waiver_with_a_ruling_alone_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "waivers.toml"
    path.write_text('[[waiver]]\nsurface = "cli:*"\nruling = "rulings/x.md"\n', encoding="utf-8")
    assert load_waivers(path) == [Waiver(surface="cli:*", ruling="rulings/x.md")]


def test_a_waiver_with_an_empty_ruling_or_surface_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "waivers.toml"
    path.write_text('[[waiver]]\nsurface = "cli:*"\nruling = " "\n', encoding="utf-8")
    with pytest.raises(ScenarioError, match="the ruling is empty"):
        load_waivers(path)
    path.write_text('[[waiver]]\nissue = "#1"\n', encoding="utf-8")
    with pytest.raises(ScenarioError, match="waiver: no surface"):
        load_waivers(path)
    path.write_text('[[waiver]]\nsurface = "a"\nissue = "#1"\nwhy = "x"\n', encoding="utf-8")
    with pytest.raises(ScenarioError, match="unknown key 'why'"):
        load_waivers(path)
