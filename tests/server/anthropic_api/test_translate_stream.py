"""Stream translation: canonical events -> Anthropic SSE event pairs."""

from __future__ import annotations

import json

import pytest

from lilbee.core.config.enums import ReasoningMode
from lilbee.server.anthropic_api.translate import canonical_stream_to_anthropic_events
from lilbee.server.chat_dispatch.canonical import (
    CanonicalUsage,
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
    ToolUseBlock,
    ToolUseDelta,
)
from tests._part_stream import part_stream as _part_stream


async def _drain(events, mode=ReasoningMode.SEPARATE):
    async def _aiter():
        for event in events:
            yield event

    return [
        pair
        async for pair in canonical_stream_to_anthropic_events(
            _aiter(), model="m", response_id="msg_1", mode=mode
        )
    ]


def _types(pairs):
    return [t for t, _ in pairs]


@pytest.mark.asyncio
async def test_plain_text_stream_event_sequence():
    pairs = await _drain(
        [
            MessageStart(id="x", model="m"),
            ContentBlockStart(index=0, block=TextBlock(text="")),
            ContentBlockDelta(index=0, delta=TextDelta(text="hel")),
            ContentBlockDelta(index=0, delta=TextDelta(text="lo")),
            ContentBlockStop(index=0),
            MessageDelta(
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=3, output_tokens=2),
            ),
            MessageStop(),
        ]
    )
    assert _types(pairs) == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    start = pairs[1][1]
    assert start["index"] == 0
    assert start["content_block"] == {"type": "text", "text": ""}
    assert pairs[2][1]["delta"] == {"type": "text_delta", "text": "hel"}
    delta = pairs[5][1]
    assert delta["delta"]["stop_reason"] == "end_turn"
    assert delta["usage"] == {
        "input_tokens": 3,
        "output_tokens": 2,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    assert pairs[0][1]["message"]["id"] == "msg_1"


@pytest.mark.asyncio
async def test_stream_message_delta_reports_cache_read_input_tokens():
    """The streamed usage block carries cache reuse like the non-streamed one."""
    pairs = await _drain(
        [
            MessageStart(id="x", model="m"),
            MessageDelta(
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=423, output_tokens=8, cached_input_tokens=404),
            ),
            MessageStop(),
        ]
    )
    delta = next(p for t, p in pairs if t == "message_delta")
    assert delta["usage"] == {
        "input_tokens": 19,
        "output_tokens": 8,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 404,
    }
    start = next(p for t, p in pairs if t == "message_start")
    # The engine reports usage only when the stream ends, so the opener carries
    # the Anthropic prompt-side keys with zero counts.
    assert start["message"]["usage"] == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


@pytest.mark.asyncio
async def test_a_thinking_block_then_a_text_block_stay_two_blocks():
    pairs = await _drain(
        [
            ContentBlockStart(index=0, block=ThinkingBlock(thinking="")),
            ContentBlockDelta(index=0, delta=ThinkingDelta(text="plan")),
            ContentBlockStop(index=0),
            ContentBlockStart(index=1, block=TextBlock(text="")),
            ContentBlockDelta(index=1, delta=TextDelta(text="answer")),
            ContentBlockStop(index=1),
            MessageDelta(stop_reason=StopReason.END_TURN),
            MessageStop(),
        ]
    )
    kinds = [
        (t, p.get("content_block", {}).get("type"), p.get("index"))
        for t, p in pairs
        if t == "content_block_start"
    ]
    assert kinds == [
        ("content_block_start", "thinking", 0),
        ("content_block_start", "text", 1),
    ]
    deltas = [p["delta"] for t, p in pairs if t == "content_block_delta"]
    assert {"type": "thinking_delta", "thinking": "plan"} in deltas
    assert {"type": "text_delta", "text": "answer"} in deltas
    stops = [p["index"] for t, p in pairs if t == "content_block_stop"]
    assert stops == [0, 1]


@pytest.mark.asyncio
async def test_incremental_tool_call_forwards_argument_deltas():
    """Mirrors dispatch's real shape: input {} at start, arguments as deltas."""
    pairs = await _drain(
        [
            ContentBlockStart(index=0, block=TextBlock(text="")),
            ContentBlockDelta(index=0, delta=TextDelta(text="calling")),
            ContentBlockStart(index=1, block=ToolUseBlock(id="t1", name="ls", input={})),
            ContentBlockDelta(index=1, delta=ToolUseDelta(partial_json='{"p":')),
            ContentBlockDelta(index=1, delta=ToolUseDelta(partial_json=' "."}')),
            ContentBlockStop(index=1),
            MessageDelta(stop_reason=StopReason.TOOL_USE),
            MessageStop(),
        ]
    )
    tool_starts = [
        p
        for t, p in pairs
        if t == "content_block_start" and p["content_block"]["type"] == "tool_use"
    ]
    assert len(tool_starts) == 1
    tool_index = tool_starts[0]["index"]
    assert tool_starts[0]["content_block"] == {
        "type": "tool_use",
        "id": "t1",
        "name": "ls",
        "input": {},
    }
    json_deltas = [
        p
        for t, p in pairs
        if t == "content_block_delta" and p["delta"]["type"] == "input_json_delta"
    ]
    assert [d["delta"]["partial_json"] for d in json_deltas] == ['{"p":', ' "."}']
    assert all(d["index"] == tool_index for d in json_deltas)
    # The open text block closes before the tool block opens, and the tool
    # block closes on the canonical stop.
    stop_indexes = [p["index"] for t, p in pairs if t == "content_block_stop"]
    assert stop_indexes == [0, tool_index]
    assert pairs[-2][0] == "message_delta"
    assert pairs[-2][1]["delta"]["stop_reason"] == "tool_use"
    assert pairs[-1][0] == "message_stop"


@pytest.mark.asyncio
async def test_whole_tool_call_on_start_block_still_carries_arguments():
    """A provider announcing the full call up front still yields arguments."""
    pairs = await _drain(
        [
            ContentBlockStart(index=0, block=ToolUseBlock(id="t1", name="ls", input={"p": "."})),
            ContentBlockStop(index=0),
            MessageDelta(stop_reason=StopReason.TOOL_USE),
            MessageStop(),
        ]
    )
    json_deltas = [
        p
        for t, p in pairs
        if t == "content_block_delta" and p["delta"]["type"] == "input_json_delta"
    ]
    assert len(json_deltas) == 1
    assert json.loads(json_deltas[0]["delta"]["partial_json"]) == {"p": "."}


@pytest.mark.asyncio
async def test_orphan_tool_delta_is_dropped():
    """An argument delta with no open tool block must not crash the stream."""
    pairs = await _drain(
        [
            ContentBlockDelta(index=0, delta=ToolUseDelta(partial_json='{"p": 1}')),
            MessageDelta(stop_reason=StopReason.END_TURN),
            MessageStop(),
        ]
    )
    assert _types(pairs) == ["message_start", "message_delta", "message_stop"]


@pytest.mark.asyncio
async def test_an_empty_delta_opens_no_block():
    """A delta with no text must not open a block or emit a delta."""
    pairs = await _drain(
        [
            ContentBlockStart(index=0, block=TextBlock(text="")),
            ContentBlockDelta(index=0, delta=TextDelta(text="")),
            ContentBlockStop(index=0),
            MessageDelta(stop_reason=StopReason.END_TURN),
            MessageStop(),
        ]
    )
    assert _types(pairs) == ["message_start", "message_delta", "message_stop"]


@pytest.mark.asyncio
async def test_a_stream_that_ends_inside_a_text_block_closes_it_before_the_stop():
    """The provider sent no message delta: the open block still closes, and message_stop is last."""
    pairs = await _drain(
        [
            ContentBlockStart(index=0, block=TextBlock(text="")),
            ContentBlockDelta(index=0, delta=TextDelta(text="hi")),
        ]
    )
    assert _types(pairs) == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_stop",
    ]


def _thinking_stream():
    return [
        ContentBlockStart(index=0, block=ThinkingBlock(thinking="")),
        ContentBlockDelta(index=0, delta=ThinkingDelta(text="pl")),
        ContentBlockDelta(index=0, delta=ThinkingDelta(text="an")),
        ContentBlockStop(index=0),
        ContentBlockStart(index=1, block=TextBlock(text="")),
        ContentBlockDelta(index=1, delta=TextDelta(text="answer")),
        ContentBlockStop(index=1),
        MessageDelta(stop_reason=StopReason.END_TURN),
        MessageStop(),
    ]


def _deltas(pairs):
    return [payload["delta"] for kind, payload in pairs if kind == "content_block_delta"]


def _block_kinds(pairs):
    return [
        payload["content_block"]["type"] for kind, payload in pairs if kind == "content_block_start"
    ]


class TestReasoningModeOnStream:
    """Each mode presents the streamed thinking block its own way."""

    @pytest.mark.asyncio
    async def test_separate_streams_a_thinking_block(self):
        pairs = await _drain(_thinking_stream(), mode=ReasoningMode.SEPARATE)
        assert _block_kinds(pairs) == ["thinking", "text"]
        assert _deltas(pairs) == [
            {"type": "thinking_delta", "thinking": "pl"},
            {"type": "thinking_delta", "thinking": "an"},
            {"type": "text_delta", "text": "answer"},
        ]

    @pytest.mark.asyncio
    async def test_inline_streams_the_thinking_as_text(self):
        pairs = await _drain(_thinking_stream(), mode=ReasoningMode.INLINE)
        assert _block_kinds(pairs) == ["text"]
        assert _deltas(pairs) == [
            {"type": "text_delta", "text": "pl"},
            {"type": "text_delta", "text": "an"},
            {"type": "text_delta", "text": "answer"},
        ]

    @pytest.mark.asyncio
    async def test_inline_keeps_one_text_block_across_the_thinking_stop(self):
        pairs = await _drain(_thinking_stream(), mode=ReasoningMode.INLINE)
        assert _types(pairs).count("content_block_start") == 1
        assert _types(pairs).count("content_block_stop") == 1
        assert _types(pairs)[-3:] == ["content_block_stop", "message_delta", "message_stop"]

    @pytest.mark.asyncio
    async def test_inline_with_only_thinking_still_closes_its_block(self):
        pairs = await _drain(
            [
                ContentBlockStart(index=0, block=ThinkingBlock(thinking="")),
                ContentBlockDelta(index=0, delta=ThinkingDelta(text="plan")),
                ContentBlockStop(index=0),
                MessageDelta(stop_reason=StopReason.END_TURN),
                MessageStop(),
            ],
            mode=ReasoningMode.INLINE,
        )
        assert _types(pairs) == [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]

    @pytest.mark.asyncio
    async def test_off_emits_no_thinking_delta(self):
        pairs = await _drain(_thinking_stream(), mode=ReasoningMode.OFF)
        assert _block_kinds(pairs) == ["text"]
        assert _deltas(pairs) == [{"type": "text_delta", "text": "answer"}]

    @pytest.mark.asyncio
    async def test_off_with_only_thinking_opens_no_block(self):
        pairs = await _drain(
            [
                ContentBlockStart(index=0, block=ThinkingBlock(thinking="")),
                ContentBlockDelta(index=0, delta=ThinkingDelta(text="plan")),
                ContentBlockStop(index=0),
                MessageDelta(stop_reason=StopReason.END_TURN),
                MessageStop(),
            ],
            mode=ReasoningMode.OFF,
        )
        assert _types(pairs) == ["message_start", "message_delta", "message_stop"]


def _text_stream(chunks):
    return [
        ContentBlockStart(index=0, block=TextBlock(text="")),
        *(ContentBlockDelta(index=0, delta=TextDelta(text=chunk)) for chunk in chunks),
        ContentBlockStop(index=0),
        MessageDelta(stop_reason=StopReason.END_TURN),
        MessageStop(),
    ]


class TestPseudoThinkingStripOnStream:
    """OFF drops a reply-initial pseudo-thinking block, even split across deltas."""

    @pytest.mark.asyncio
    async def test_off_drops_an_unclosed_tag_split_across_deltas(self):
        pairs = await _drain(
            _text_stream(["<anthropic_", "thinking> plan the", " whole reply"]),
            mode=ReasoningMode.OFF,
        )
        assert _types(pairs) == ["message_start", "message_delta", "message_stop"]

    @pytest.mark.asyncio
    async def test_off_drops_a_closed_pseudo_block_and_streams_the_answer(self):
        pairs = await _drain(
            _text_stream(["<anti_codeblock>plan</anti_", "codeblock>ans", "wer"]),
            mode=ReasoningMode.OFF,
        )
        assert _block_kinds(pairs) == ["text"]
        assert _deltas(pairs) == [
            {"type": "text_delta", "text": "ans"},
            {"type": "text_delta", "text": "wer"},
        ]

    @pytest.mark.asyncio
    async def test_off_leaves_mid_reply_markup_untouched(self):
        pairs = await _drain(
            _text_stream(["answer <anti_codeblock>x", "</anti_codeblock>"]),
            mode=ReasoningMode.OFF,
        )
        assert _block_kinds(pairs) == ["text"]
        joined = "".join(delta["text"] for delta in _deltas(pairs))
        assert joined == "answer <anti_codeblock>x</anti_codeblock>"

    @pytest.mark.asyncio
    async def test_off_keeps_a_pseudo_tag_that_follows_a_thinking_block_as_answer_text(self):
        pairs = await _drain(
            _part_stream(("thinking", ["plan"]), ("text", ["<thinking>plan two</thinking>answer"])),
            mode=ReasoningMode.OFF,
        )
        joined = "".join(delta["text"] for delta in _deltas(pairs))
        assert joined == "<thinking>plan two</thinking>answer"

    @pytest.mark.asyncio
    async def test_off_keeps_a_pseudo_tag_that_opens_a_second_text_block_as_answer_text(self):
        pairs = await _drain(
            _part_stream(("text", ["first "]), ("text", ["<thinking>x</thinking>second"])),
            mode=ReasoningMode.OFF,
        )
        joined = "".join(delta["text"] for delta in _deltas(pairs))
        assert joined == "first <thinking>x</thinking>second"

    @pytest.mark.asyncio
    async def test_separate_streams_pseudo_tags_verbatim(self):
        pairs = await _drain(
            _text_stream(["<anthropic_thinking> plan"]), mode=ReasoningMode.SEPARATE
        )
        assert _block_kinds(pairs) == ["text"]
        assert _deltas(pairs) == [{"type": "text_delta", "text": "<anthropic_thinking> plan"}]


@pytest.mark.asyncio
async def test_off_text_held_as_a_possible_tag_still_reaches_the_client():
    """A stream that stops mid-tag must not swallow the buffered text.

    The OFF splitter holds anything that could still become an opening tag, so a
    reply ending in "<thi" sits in its buffer with nothing left to disambiguate
    it. Without the flush at block_stop those characters never ship, and the
    client sees a truncated answer.
    """
    pairs = await _drain(
        [
            MessageStart(id="x", model="m"),
            ContentBlockStart(index=0, block=TextBlock(text="")),
            ContentBlockDelta(index=0, delta=TextDelta(text="done <thi")),
            ContentBlockStop(index=0),
            MessageDelta(
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=1, output_tokens=1),
            ),
            MessageStop(),
        ],
        mode=ReasoningMode.OFF,
    )
    text = "".join(
        p["delta"]["text"]
        for t, p in pairs
        if t == "content_block_delta" and p["delta"].get("type") == "text_delta"
    )
    assert text == "done <thi"


@pytest.mark.asyncio
async def test_off_drops_a_thinking_block_and_keeps_the_answer_index_order():
    pairs = await _drain(_thinking_stream(), mode=ReasoningMode.OFF)
    starts = [
        (p["index"], p["content_block"]["type"]) for t, p in pairs if t == "content_block_start"
    ]
    assert starts == [(0, "text")]


def _payloads(pairs, kind):
    return [payload for event, payload in pairs if event == kind]


async def test_a_content_block_delta_names_its_type_and_the_open_block_index():
    pairs = await _drain(_part_stream(("thinking", ["plan"]), ("text", ["ok"])))
    deltas = _payloads(pairs, "content_block_delta")
    assert [(d["type"], d["index"]) for d in deltas] == [
        ("content_block_delta", 0),
        ("content_block_delta", 1),
    ]


async def test_the_message_delta_names_its_type():
    pairs = await _drain(_part_stream(("text", ["ok"])))
    assert [d["type"] for d in _payloads(pairs, "message_delta")] == ["message_delta"]


async def test_the_message_delta_carries_a_null_stop_sequence():
    pairs = await _drain(_part_stream(("text", ["ok"])))
    assert _payloads(pairs, "message_delta")[0]["delta"] == {
        "stop_reason": "end_turn",
        "stop_sequence": None,
    }


async def test_the_message_start_carries_a_null_stop_sequence():
    pairs = await _drain(_part_stream(("text", ["ok"])))
    message = _payloads(pairs, "message_start")[0]["message"]
    assert ("stop_sequence", None) in message.items()


async def test_a_stream_without_usage_reports_zero_tokens():
    pairs = await _drain(_part_stream(("text", ["ok"])))
    assert _payloads(pairs, "message_delta")[0]["usage"] == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


async def test_each_thinking_part_opens_its_own_block():
    pairs = await _drain(_part_stream(("thinking", ["a"]), ("thinking", ["b"])))
    starts = _payloads(pairs, "content_block_start")
    assert [(s["index"], s["content_block"]["type"]) for s in starts] == [
        (0, "thinking"),
        (1, "thinking"),
    ]
