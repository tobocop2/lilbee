"""Tests for the protocol-neutral chat-dispatch types."""

from __future__ import annotations

import pytest

from lilbee.server.chat_dispatch.canonical import (
    IMAGES_DROPPED_HEADER,
    IMAGES_DROPPED_REASON,
    IMAGES_DROPPED_REASON_HEADER,
    IMAGES_ONLY_MESSAGE,
    CanonicalChatRequest,
    CanonicalMessage,
    CanonicalResponse,
    CanonicalTool,
    CanonicalToolChoice,
    CanonicalUsage,
    StopReason,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    images_dropped_headers,
    images_dropped_response_headers,
    text_of,
    thinking_parts_of,
)


def test_canonical_request_minimal_defaults() -> None:
    req = CanonicalChatRequest(
        model="m",
        messages=[CanonicalMessage(role="user", content=[TextBlock(text="hi")])],
    )
    assert req.tools is None
    assert req.tool_choice is None
    assert req.system is None
    assert req.stream is False
    assert req.temperature is None
    assert req.top_p is None
    assert req.top_k is None
    assert req.max_tokens is None
    assert req.stop is None


def test_canonical_request_full_payload() -> None:
    tool = CanonicalTool(name="search", description="Search docs", input_schema={"type": "object"})
    choice = CanonicalToolChoice(mode="tool", tool_name="search")
    req = CanonicalChatRequest(
        model="m",
        messages=[CanonicalMessage(role="user", content=[TextBlock(text="hi")])],
        system="be terse",
        tools=[tool],
        tool_choice=choice,
        temperature=0.1,
        top_p=0.9,
        top_k=40,
        max_tokens=128,
        stop=["</s>"],
        stream=True,
    )
    assert req.system == "be terse"
    assert req.tools == [tool]
    assert req.tool_choice == choice
    assert req.stream is True


def test_canonical_message_from_string_normalizes_text_block() -> None:
    msg = CanonicalMessage.from_string(role="user", text="hello")
    assert msg.role == "user"
    assert msg.content == [TextBlock(text="hello")]


def test_canonical_response_text_only() -> None:
    resp = CanonicalResponse(
        id="msg_1",
        model="m",
        content=[TextBlock(text="ok")],
        stop_reason=StopReason.END_TURN,
        usage=CanonicalUsage(input_tokens=3, output_tokens=1),
    )
    assert resp.stop_reason == StopReason.END_TURN
    assert resp.usage.input_tokens == 3
    assert resp.usage.output_tokens == 1


def test_canonical_response_with_tool_use_block() -> None:
    resp = CanonicalResponse(
        id="msg_2",
        model="m",
        content=[
            TextBlock(text=""),
            ToolUseBlock(id="t1", name="search", input={"q": "foo"}),
        ],
        stop_reason=StopReason.TOOL_USE,
        usage=CanonicalUsage(input_tokens=5, output_tokens=2),
    )
    tool_blocks = [b for b in resp.content if isinstance(b, ToolUseBlock)]
    assert len(tool_blocks) == 1
    assert tool_blocks[0].name == "search"
    assert tool_blocks[0].input == {"q": "foo"}


def test_tool_result_block_carries_tool_use_id_and_default_error_flag() -> None:
    block = ToolResultBlock(tool_use_id="t1", content=[TextBlock(text="result")])
    assert block.tool_use_id == "t1"
    assert block.is_error is False
    assert block.content == [TextBlock(text="result")]


def test_tool_result_block_can_flag_error() -> None:
    block = ToolResultBlock(
        tool_use_id="t1",
        content=[TextBlock(text="boom")],
        is_error=True,
    )
    assert block.is_error is True


def test_stop_reason_is_string_enum() -> None:
    # StrEnum members behave as strings; this lets translators emit them
    # directly into protocol envelopes without an explicit ``.value``.
    assert StopReason.END_TURN == "end_turn"
    assert StopReason.MAX_TOKENS == "max_tokens"
    assert StopReason.TOOL_USE == "tool_use"


def test_canonical_tool_choice_modes() -> None:
    for mode in ("auto", "any", "none"):
        choice = CanonicalToolChoice(mode=mode)  # type: ignore[arg-type]
        assert choice.mode == mode
    forced = CanonicalToolChoice(mode="tool", tool_name="search")
    assert forced.tool_name == "search"


def test_forced_tool_choice_requires_a_name() -> None:
    """Without the name this reached the provider as {"function": {"name": None}},
    a malformed tool choice the backend rejects instead of the boundary."""
    with pytest.raises(ValueError, match="requires a tool_name"):
        CanonicalToolChoice(mode="tool")


def test_canonical_message_holds_tool_result_blocks() -> None:
    # ``role="tool"`` messages carry tool_result blocks; this is the shape
    # the dispatch layer expects when translating multi-turn tool flows.
    result = ToolResultBlock(tool_use_id="t1", content=[TextBlock(text="42")])
    msg = CanonicalMessage(role="tool", content=[result])
    assert msg.role == "tool"
    assert msg.content == [result]


def test_dropped_images_send_the_count_and_the_reason_headers() -> None:
    req = CanonicalChatRequest(model="m", messages=[], dropped_images=2)
    assert images_dropped_response_headers(req) == {
        IMAGES_DROPPED_HEADER: "2",
        IMAGES_DROPPED_REASON_HEADER: IMAGES_DROPPED_REASON,
    }
    assert images_dropped_headers(req) == {IMAGES_DROPPED_HEADER: "2"}


def test_no_dropped_images_send_no_headers() -> None:
    req = CanonicalChatRequest(model="m", messages=[])
    assert images_dropped_response_headers(req) == {}


def test_the_reason_names_the_cause_and_the_vision_role_in_plain_ascii() -> None:
    assert "projector" in IMAGES_DROPPED_REASON
    assert "vision role" in IMAGES_DROPPED_REASON
    assert IMAGES_DROPPED_REASON.isascii()
    assert "\n" not in IMAGES_DROPPED_REASON


def test_the_images_only_message_gives_the_log_reason_and_asks_for_text() -> None:
    assert IMAGES_DROPPED_REASON in IMAGES_ONLY_MESSAGE
    assert "cannot pass images" not in IMAGES_ONLY_MESSAGE
    assert IMAGES_ONLY_MESSAGE.endswith("Send text with the request.")


def test_thinking_block_keeps_its_text_apart_from_the_answer() -> None:
    blocks = [ThinkingBlock(thinking="plan"), TextBlock(text="answer"), TextBlock(text=" more")]
    assert thinking_parts_of(blocks) == ["plan"]
    assert text_of(blocks) == "answer more"


def test_thinking_parts_keep_their_order_and_one_entry_per_block() -> None:
    blocks = [
        ThinkingBlock(thinking="a"),
        TextBlock(text="x"),
        ThinkingBlock(thinking="b"),
    ]
    assert thinking_parts_of(blocks) == ["a", "b"]


def test_usage_reasoning_tokens_default_to_zero() -> None:
    assert CanonicalUsage(input_tokens=1, output_tokens=2).reasoning_tokens == 0

