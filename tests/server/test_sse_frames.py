"""The decoder of SSE frames reads back what ``sse_event`` writes."""

from __future__ import annotations

import pytest

from lilbee.server.handlers.sse import SseFrame, decode_sse_frames, sse_event


@pytest.mark.parametrize(
    "data",
    [
        {"message": "plain"},
        {"message": "a\n\nb"},
        {"message": "colon: inside, é and 中"},
        [{"source": "a.md", "citation_number": 1}],
        {},
        [],
        None,
        "text",
        3,
    ],
)
def test_an_event_round_trips(data: object) -> None:
    assert decode_sse_frames(sse_event("error", data)) == [SseFrame("error", data)]


def test_a_chunk_decodes_every_event_in_order() -> None:
    chunk = sse_event("error", {"message": "a"}) + sse_event("done", {})
    assert decode_sse_frames(chunk) == [SseFrame("error", {"message": "a"}), SseFrame("done", {})]


def test_a_block_with_no_event_is_dropped() -> None:
    assert decode_sse_frames(": keepalive\n\n") == []


def test_an_event_with_no_data_decodes_to_none() -> None:
    assert decode_sse_frames("event: done\n\n") == [SseFrame("done", None)]
