"""Every surface that reads sync progress shows the concept graph backfill."""

from __future__ import annotations

from unittest import mock

import pytest

from lilbee.cli import sync as cli_sync
from lilbee.cli import theme
from lilbee.cli.tui.screens import chat_helpers
from lilbee.cli.tui.widgets.task_bar_controller import ProgressReporter
from lilbee.runtime.progress import ConceptEvent, EventType, FileStartEvent

_LINE = "Building the concept graph: 1 of 4 sources"
_EVENT = ConceptEvent(done=1, total=4)
_WRONG = FileStartEvent(file="x", total_files=1, current_file=1)


def test_the_background_sync_printer_prints_the_backfill_line() -> None:
    con = mock.MagicMock()
    cli_sync._sync_progress_printer(con)(EventType.CONCEPT_PROGRESS, _EVENT)
    con.print.assert_called_once_with(_LINE, style=theme.MUTED, soft_wrap=True)


def test_the_background_sync_printer_rejects_a_concept_event_of_the_wrong_type() -> None:
    with pytest.raises(TypeError, match="Expected ConceptEvent, got FileStartEvent"):
        cli_sync._sync_progress_printer(mock.MagicMock())(EventType.CONCEPT_PROGRESS, _WRONG)


def test_the_chat_status_bar_shows_the_backfill_line() -> None:
    status = cli_sync.SyncStatus()
    cli_sync._chat_sync_callback(status)(EventType.CONCEPT_PROGRESS, _EVENT)
    assert status.text == f"⟳ {_LINE}"


def test_the_chat_status_bar_rejects_a_concept_event_of_the_wrong_type() -> None:
    with pytest.raises(TypeError, match="Expected ConceptEvent, got FileStartEvent"):
        cli_sync._chat_sync_callback(cli_sync.SyncStatus())(EventType.CONCEPT_PROGRESS, _WRONG)


@pytest.mark.parametrize("build", ["build_add_progress_callback", "build_sync_progress_callback"])
@pytest.mark.parametrize(
    ("event", "percent", "line"),
    [
        (_EVENT, 25, _LINE),
        (ConceptEvent(done=4, total=4), 100, "Building the concept graph: 4 of 4 sources"),
    ],
)
def test_the_tui_task_bar_shows_the_backfill_as_a_share_of_the_sources(
    build: str, event: ConceptEvent, percent: int, line: str
) -> None:
    reporter = mock.MagicMock(spec=ProgressReporter)
    getattr(chat_helpers, build)(reporter)(EventType.CONCEPT_PROGRESS, event)
    reporter.update.assert_called_once_with(percent, line, indeterminate=False)
