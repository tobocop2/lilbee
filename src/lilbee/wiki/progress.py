"""Progress text for a wiki run, shared by the CLI, the TUI and MCP."""

from __future__ import annotations

from lilbee.runtime.progress import EventType, ProgressEvent, WikiPageEvent, WikiPhaseEvent
from lilbee.wiki.messages import WIKI_RUN_PAGE, WIKI_RUN_PHASE, WIKI_RUN_PHASE_COUNTED


def wiki_progress_line(event_type: EventType, data: ProgressEvent) -> str | None:
    """Progress text for a wiki run event, or None when the event carries none."""
    if event_type is EventType.WIKI_PHASE and isinstance(data, WikiPhaseEvent):
        template = WIKI_RUN_PHASE_COUNTED if data.total else WIKI_RUN_PHASE
        return template.format(phase=data.phase.value, total=data.total)
    if event_type is EventType.WIKI_PAGE and isinstance(data, WikiPageEvent):
        return WIKI_RUN_PAGE.format(label=data.label, current=data.current, total=data.total)
    return None
