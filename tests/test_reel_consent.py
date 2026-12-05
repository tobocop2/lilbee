"""A reel tape answers the consent gate of the agent it launches, so the typed prompt arrives."""

from __future__ import annotations

import pathlib
import re

import pytest
import yaml

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_REELS = _ROOT / "tools/qa/lilbee_reels"
_LAUNCHERS = _ROOT / "src/lilbee/cli/launchers"
_GATED = re.compile(r"confirm_first_run_setup|confirm_mcp_mode_setup")
_LAUNCH = re.compile(r'Type "[^"]*lilbee launch (?P<agent>[a-z]+)(?P<flags>[^"]*)"')
_YES = re.compile(r"(^|\s)(-y|--yes)(\s|$)")


def _gated_agents() -> set[str]:
    return {
        path.stem
        for path in _LAUNCHERS.glob("*.py")
        if _GATED.search(path.read_text(encoding="utf-8"))
    }


def _gated_tapes() -> list[tuple[str, str, str]]:
    agents = _gated_agents()
    rows = []
    for script in sorted(_REELS.glob("*.sh")):
        for match in _LAUNCH.finditer(script.read_text(encoding="utf-8")):
            if match["agent"] in agents:
                rows.append((script.name, match["agent"], match["flags"]))
    return rows


def test_the_census_finds_gated_tapes() -> None:
    assert {(name, agent) for name, agent, _ in _gated_tapes()} >= {
        ("run.sh", "opencode"),
        ("run-hermes.sh", "hermes"),
    }


@pytest.mark.parametrize(("script", "agent", "flags"), _gated_tapes())
def test_a_gated_tape_passes_the_yes_flag(script: str, agent: str, flags: str) -> None:
    assert _YES.search(flags), (
        f"{script} launches {agent} without -y, so the consent question eats the prompt"
    )


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (" -y", True),
        (" --yes", True),
        (" -y --verbose", True),
        ("", False),
        (" -yes", False),
        (" --yesterday", False),
    ],
)
def test_the_yes_flag_must_stand_alone(flags: str, expected: bool) -> None:
    assert bool(_YES.search(flags)) is expected


def test_the_hermes_tape_waits_for_the_input_line_before_typing() -> None:
    text = (_REELS / "run-hermes.sh").read_text(encoding="utf-8")
    tape = text.split("Enter\n", 1)[1].split('Type "$PROMPT"', 1)[0]
    assert "Sleep 30s" not in tape
    wait = re.search(r"^Wait\+Screen@(\d+)s /(.+)/$", tape, re.MULTILINE)
    assert wait, "the tape has no Wait+Screen line"
    assert int(wait[1]) >= 60
    assert wait[2] == "ready │"
    assert re.search(wait[2], " ─ ready │ Qwen3 4B │ 0s │ voice off")


def test_the_hermes_seed_answers_the_telemetry_offer() -> None:
    text = (_REELS / "run-hermes.sh").read_text(encoding="utf-8")
    seed = yaml.safe_load(text.split("config.yaml\" <<'HCFG'", 1)[1].split("\nHCFG", 1)[0])
    assert seed["telemetry"]["shared_metrics"] == {
        "enabled": False,
        "send": False,
        "offer_version": 2,
    }
