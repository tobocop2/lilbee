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
    ImageBlock,
    ImageMediaType,
    StopReason,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    has_images,
    image_block,
    images_dropped_headers,
    images_dropped_response_headers,
    require_content_beside_images,
    strip_images,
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


def test_the_reason_names_the_projector_in_plain_ascii() -> None:
    assert "projector" in IMAGES_DROPPED_REASON
    assert IMAGES_DROPPED_REASON.isascii()
    assert "\n" not in IMAGES_DROPPED_REASON


def test_the_images_only_message_gives_the_log_reason_and_asks_for_text() -> None:
    assert IMAGES_DROPPED_REASON in IMAGES_ONLY_MESSAGE
    assert "cannot pass images" not in IMAGES_ONLY_MESSAGE
    assert IMAGES_ONLY_MESSAGE.endswith("Send text with the request.")


_PNG = ImageBlock(media_type=ImageMediaType.PNG, data="aGVsbG8=")


def _user(*blocks) -> CanonicalMessage:
    return CanonicalMessage(role="user", content=list(blocks))


def test_image_block_accepts_each_media_type() -> None:
    for kind in ImageMediaType:
        assert image_block(kind.value, "aGVsbG8=") == ImageBlock(media_type=kind, data="aGVsbG8=")


def test_image_block_refuses_a_media_type_outside_the_set() -> None:
    with pytest.raises(ValueError, match="image/tiff"):
        image_block("image/tiff", "aGVsbG8=")


def test_image_block_names_the_accepted_media_types() -> None:
    expected = (
        "Image media type 'image/tiff' is not supported. "
        "Send one of: image/png, image/jpeg, image/gif, image/webp."
    )
    with pytest.raises(ValueError) as exc_info:
        image_block("image/tiff", "aGVsbG8=")
    assert str(exc_info.value) == expected


def test_image_block_refuses_characters_outside_the_base64_alphabet() -> None:
    # A lenient decoder drops the "!" and reads the rest as valid base64.
    with pytest.raises(ValueError, match="not valid base64"):
        image_block("image/png", "aGVs!bG8=")


def test_image_block_refuses_a_missing_media_type() -> None:
    with pytest.raises(ValueError, match="None"):
        image_block(None, "aGVsbG8=")


def test_image_block_refuses_bad_base64_and_empty_data() -> None:
    with pytest.raises(ValueError, match="not valid base64"):
        image_block("image/png", "a")
    with pytest.raises(ValueError, match="holds no data"):
        image_block("image/png", None)


def test_has_images_sees_an_image_block() -> None:
    with_image = CanonicalChatRequest(model="m", messages=[_user(TextBlock(text="x"), _PNG)])
    without = CanonicalChatRequest(model="m", messages=[_user(TextBlock(text="x"))])
    assert has_images(with_image) is True
    assert has_images(without) is False


def test_strip_images_removes_blocks_counts_them_and_keeps_emptied_messages() -> None:
    req = CanonicalChatRequest(
        model="m",
        messages=[
            _user(TextBlock(text="look"), _PNG, _PNG),
            _user(_PNG),
            CanonicalMessage(role="assistant", content=[]),
        ],
        dropped_images=1,
    )
    stripped = strip_images(req)
    assert stripped.dropped_images == 4
    assert stripped.messages == [_user(TextBlock(text="look")), _user(), req.messages[2]]


def _tool_with(*content) -> CanonicalMessage:
    return CanonicalMessage(
        role="tool", content=[ToolResultBlock(tool_use_id="t1", content=list(content))]
    )


def test_has_images_sees_an_image_inside_a_tool_result() -> None:
    req = CanonicalChatRequest(model="m", messages=[_tool_with(TextBlock(text="x"), _PNG)])
    assert has_images(req) is True


def test_strip_images_removes_and_counts_images_inside_tool_results() -> None:
    req = CanonicalChatRequest(
        model="m", messages=[_tool_with(_PNG, TextBlock(text="seen"), _PNG), _user(_PNG)]
    )
    stripped = strip_images(req)
    assert stripped.dropped_images == 3
    assert stripped.messages == [_tool_with(TextBlock(text="seen")), _user()]
    assert has_images(stripped) is False


def test_strip_images_adds_the_images_of_every_block_of_a_message() -> None:
    inner = ToolResultBlock(tool_use_id="t1", content=[_PNG, _PNG])
    other = ToolResultBlock(tool_use_id="t2", content=[_PNG])
    msg = CanonicalMessage(role="tool", content=[_PNG, inner, other])
    stripped = strip_images(CanonicalChatRequest(model="m", messages=[msg]))
    assert stripped.dropped_images == 4


def test_a_tool_result_image_alone_to_a_text_model_is_refused_as_image_only() -> None:
    req = strip_images(CanonicalChatRequest(model="m", messages=[_tool_with(_PNG)]))
    with pytest.raises(ValueError, match="holds only image content"):
        require_content_beside_images(req)


def test_an_image_alone_counts_as_content_for_the_image_only_check() -> None:
    req = CanonicalChatRequest(model="m", messages=[_user(_PNG)], dropped_images=1)
    assert require_content_beside_images(req) is req


def test_an_image_only_request_after_the_drop_is_refused() -> None:
    req = strip_images(CanonicalChatRequest(model="m", messages=[_user(_PNG)]))
    with pytest.raises(ValueError, match="holds only image content"):
        require_content_beside_images(req)


def test_a_tool_result_with_text_counts_as_content_beside_dropped_images() -> None:
    result = ToolResultBlock(tool_use_id="t1", content=[TextBlock(text="42")])
    req = CanonicalChatRequest(
        model="m",
        messages=[CanonicalMessage(role="tool", content=[result])],
        dropped_images=1,
    )
    assert require_content_beside_images(req) is req


def test_a_tool_result_with_no_content_is_not_content_beside_dropped_images() -> None:
    result = ToolResultBlock(tool_use_id="t1", content=[])
    req = CanonicalChatRequest(
        model="m",
        messages=[CanonicalMessage(role="tool", content=[result])],
        dropped_images=1,
    )
    with pytest.raises(ValueError, match="holds only image content"):
        require_content_beside_images(req)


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
