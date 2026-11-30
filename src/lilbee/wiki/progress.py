"""Progress text for a wiki run, shared by the CLI, the TUI and MCP."""

from __future__ import annotations

from lilbee.runtime.progress import EventType, ProgressEvent, WikiPageEvent, WikiPhaseEvent


def wiki_progress_line(event_type: EventType, data: ProgressEvent) -> str | None:
    """Progress text for a wiki run event, or None when the event carries none."""
    if event_type is EventType.WIKI_PHASE and isinstance(data, WikiPhaseEvent):
        count = f" (0/{data.total})" if data.total else ""
        return f"{data.phase.value}...{count}"
    if event_type is EventType.WIKI_PAGE and isinstance(data, WikiPageEvent):
        return f"{data.label} ({data.current}/{data.total})"
    return None
