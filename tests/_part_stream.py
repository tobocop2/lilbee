"""A canonical stream of thinking and text blocks for the reasoning tests."""

from __future__ import annotations

from lilbee.server.chat_dispatch.canonical import (
    CanonicalStreamEvent,
    ContentBlockDelta,
    ContentBlockStart,
    ContentBlockStop,
    MessageDelta,
    MessageStart,
    MessageStop,
    StopReason,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
)


def part_stream(*blocks: tuple[str, list[str]]) -> list[CanonicalStreamEvent]:
    """Each block is ``("thinking" | "text", deltas)``; the stream ends with the close."""
    events: list[CanonicalStreamEvent] = [MessageStart(id="m", model="m")]
    for index, (kind, texts) in enumerate(blocks):
        shell = ThinkingBlock(thinking="") if kind == "thinking" else TextBlock(text="")
        events.append(ContentBlockStart(index=index, block=shell))
        for text in texts:
            delta = ThinkingDelta(text=text) if kind == "thinking" else TextDelta(text=text)
            events.append(ContentBlockDelta(index=index, delta=delta))
        events.append(ContentBlockStop(index=index))
    events += [MessageDelta(stop_reason=StopReason.END_TURN, usage=None), MessageStop()]
    return events
