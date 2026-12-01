"""Tests for the progress text shared by the CLI, the TUI and MCP."""

from __future__ import annotations

import pytest

from lilbee.runtime.progress import (
    CrawlDoneEvent,
    EventType,
    WikiPageEvent,
    WikiPhase,
    WikiPhaseEvent,
)
from lilbee.wiki.progress import wiki_progress_line


@pytest.mark.parametrize(
    ("event_type", "data", "expected"),
    [
        (EventType.WIKI_PHASE, WikiPhaseEvent(phase=WikiPhase.EXTRACT), "extract..."),
        (
            EventType.WIKI_PHASE,
            WikiPhaseEvent(phase=WikiPhase.GENERATE, total=5),
            "generate... (0/5)",
        ),
        (
            EventType.WIKI_PAGE,
            WikiPageEvent(label="a.md", pages=1, current=3, total=9),
            "a.md (3/9)",
        ),
        (EventType.CRAWL_DONE, CrawlDoneEvent(pages_crawled=2, files_written=1), None),
        (EventType.WIKI_PHASE, WikiPageEvent(label="a.md", pages=1, current=3, total=9), None),
        (EventType.CRAWL_DONE, WikiPageEvent(label="a.md", pages=1, current=3, total=9), None),
    ],
)
def test_progress_line_per_event(event_type, data, expected):
    assert wiki_progress_line(event_type, data) == expected
