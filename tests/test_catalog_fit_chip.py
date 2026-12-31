"""Tests for the hardware-fit chip of a card and of the detail drawer."""

from __future__ import annotations

import pytest

from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.widgets.catalog_card_shared import (
    _FIT_LEVEL_BACKGROUND,
    _render_fit_line,
    _unchecked_pill,
)
from lilbee.runtime.hardware import FitChip, FitLevel


@pytest.mark.parametrize(
    ("level", "background"),
    [
        (FitLevel.FITS, "$success"),
        (FitLevel.TIGHT, "$warning"),
        (FitLevel.WONT_RUN, "$error"),
    ],
)
def test_each_level_has_its_background(level: FitLevel, background: str) -> None:
    assert _FIT_LEVEL_BACKGROUND[level] == background


@pytest.mark.parametrize(("level", "text"), [(FitLevel.FITS, "fits"), (FitLevel.TIGHT, "tight")])
def test_the_line_of_a_model_that_runs_is_its_chip(level: FitLevel, text: str) -> None:
    line = _render_fit_line(FitChip(level)).plain

    assert line.strip() == text


def test_the_line_of_a_model_that_does_not_run_gives_the_reason() -> None:
    line = _render_fit_line(FitChip(FitLevel.WONT_RUN, "It needs 9 GB.")).plain

    assert "won't run" in line
    assert line.endswith("It needs 9 GB.")


def test_a_model_that_was_not_judged_says_so() -> None:
    assert msg.CATALOG_NOT_CHECKED in _unchecked_pill().plain
