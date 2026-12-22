"""``make setup`` prepares a clone, and ``make test`` leaves a JUnit report in ``reports/``."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

needs_make = pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")


def _commands(recipe: str) -> str:
    """The commands that ``recipe`` would run, without running them."""
    shown = subprocess.run(
        ["make", "-n", recipe], cwd=ROOT, capture_output=True, encoding="utf-8", check=False
    )
    assert shown.returncode == 0, shown.stderr
    return shown.stdout


@needs_make
def test_the_test_recipe_writes_a_junit_report() -> None:
    assert "--junitxml=reports/junit.xml" in _commands("test").split()


@needs_make
def test_setup_installs_the_locked_versions_and_the_providers_extra() -> None:
    assert "uv sync --locked --extra providers" in _commands("setup").splitlines()


def test_every_phony_name_has_a_rule() -> None:
    lines = (ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    phony = next(line for line in lines if line.startswith(".PHONY:")).split()[1:]
    rules = {line.split(":", 1)[0] for line in lines if line[:1].isalpha() and ":" in line}
    assert [name for name in phony if name not in rules] == []


def test_the_report_folder_is_ignored() -> None:
    assert "/reports/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
