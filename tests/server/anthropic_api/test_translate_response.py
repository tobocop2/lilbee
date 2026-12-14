"""Response translation: canonical -> Anthropic message."""

from __future__ import annotations

from typing import ClassVar

from lilbee.core.config.enums import ReasoningMode
from lilbee.server.anthropic_api.translate import canonical_to_messages_response
from lilbee.server.chat_dispatch.canonical import (
    CanonicalResponse,
    CanonicalUsage,
    StopReason,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)


def _response(content, stop_reason=StopReason.END_TURN) -> CanonicalResponse:
    return CanonicalResponse(
        id="x",
        model="m",
        content=content,
        stop_reason=stop_reason,
        usage=CanonicalUsage(input_tokens=10, output_tokens=5),
    )


def test_plain_text_response():
    body = canonical_to_messages_response(_response([TextBlock(text="hello")]), response_id="msg_1")
    assert body.id == "msg_1"
    assert body.role == "assistant"
    assert body.content == [{"type": "text", "text": "hello"}]
    assert body.stop_reason == "end_turn"
    assert body.usage.input_tokens == 10
    assert body.usage.output_tokens == 5
    # SDK clients expect the field present-but-null
    assert body.model_dump()["stop_sequence"] is None


def test_cached_prompt_tokens_report_as_cache_read_input_tokens():
    """The prompt-side counts are disjoint: input_tokens excludes the reused part."""
    resp = CanonicalResponse(
        id="x",
        model="m",
        content=[TextBlock(text="hi")],
        stop_reason=StopReason.END_TURN,
        usage=CanonicalUsage(input_tokens=423, output_tokens=8, cached_input_tokens=404),
    )
    body = canonical_to_messages_response(resp, response_id="msg_1")
    assert body.usage.cache_read_input_tokens == 404
    assert body.usage.input_tokens == 19
    assert body.usage.cache_creation_input_tokens == 0


def test_cache_read_input_tokens_is_zero_without_reuse():
    body = canonical_to_messages_response(_response([TextBlock(text="hi")]), response_id="msg_1")
    assert body.usage.cache_read_input_tokens == 0


def test_a_thinking_block_stays_a_thinking_block():
    body = canonical_to_messages_response(
        _response([ThinkingBlock(thinking="plan"), TextBlock(text="answer")]),
        response_id="msg_1",
    )
    assert body.content == [
        {"type": "thinking", "thinking": "plan"},
        {"type": "text", "text": "answer"},
    ]


def test_tool_use_response_maps_blocks_and_stop_reason():
    body = canonical_to_messages_response(
        _response(
            [TextBlock(text="calling"), ToolUseBlock(id="t1", name="ls", input={"p": "."})],
            stop_reason=StopReason.TOOL_USE,
        ),
        response_id="msg_1",
    )
    assert body.stop_reason == "tool_use"
    assert body.content == [
        {"type": "text", "text": "calling"},
        {"type": "tool_use", "id": "t1", "name": "ls", "input": {"p": "."}},
    ]


def test_empty_content_still_emits_text_block():
    body = canonical_to_messages_response(_response([]), response_id="msg_1")
    assert body.content == [{"type": "text", "text": ""}]


class TestReasoningModeOnResponse:
    """How each mode presents a thinking model's thinking blocks."""

    _THINKING: ClassVar = [ThinkingBlock(thinking="plan"), TextBlock(text="answer")]

    def test_separate_keeps_the_thinking_block(self):
        body = canonical_to_messages_response(
            _response(self._THINKING), response_id="msg_1", mode=ReasoningMode.SEPARATE
        )
        assert body.content == [
            {"type": "thinking", "thinking": "plan"},
            {"type": "text", "text": "answer"},
        ]

    def test_inline_folds_the_thinking_into_the_text_block(self):
        body = canonical_to_messages_response(
            _response(self._THINKING), response_id="msg_1", mode=ReasoningMode.INLINE
        )
        assert body.content == [{"type": "text", "text": "plan\n\nanswer"}]

    def test_off_drops_the_thinking_entirely(self):
        """A template that ignores the request still thinks; the answer stays clean."""
        body = canonical_to_messages_response(
            _response(self._THINKING), response_id="msg_1", mode=ReasoningMode.OFF
        )
        assert body.content == [{"type": "text", "text": "answer"}]

    def test_off_with_only_thinking_still_emits_a_text_block(self):
        body = canonical_to_messages_response(
            _response([ThinkingBlock(thinking="plan")]),
            response_id="msg_1",
            mode=ReasoningMode.OFF,
        )
        assert body.content == [{"type": "text", "text": ""}]

    def test_separate_keeps_each_part_as_its_own_thinking_block(self):
        body = canonical_to_messages_response(
            _response(
                [
                    ThinkingBlock(thinking="first"),
                    ThinkingBlock(thinking="second"),
                    TextBlock(text="answer"),
                ]
            ),
            response_id="msg_1",
            mode=ReasoningMode.SEPARATE,
        )
        assert body.content == [
            {"type": "thinking", "thinking": "first"},
            {"type": "thinking", "thinking": "second"},
            {"type": "text", "text": "answer"},
        ]

    def test_inline_joins_the_parts_and_the_answer_with_a_blank_line(self):
        body = canonical_to_messages_response(
            _response(
                [
                    ThinkingBlock(thinking="first"),
                    ThinkingBlock(thinking="second"),
                    TextBlock(text="answer"),
                ]
            ),
            response_id="msg_1",
            mode=ReasoningMode.INLINE,
        )
        assert body.content == [{"type": "text", "text": "firstsecond\n\nanswer"}]


class TestPseudoThinkingStripOnResponse:
    """OFF also drops a reply-initial pseudo-thinking block emitted as plain text."""

    def test_off_drops_an_unclosed_reply_initial_pseudo_tag(self):
        body = canonical_to_messages_response(
            _response([TextBlock(text="<anthropic_thinking> plan, never answered")]),
            response_id="msg_1",
            mode=ReasoningMode.OFF,
        )
        assert body.content == [{"type": "text", "text": ""}]

    def test_off_drops_a_closed_pseudo_tag_block(self):
        body = canonical_to_messages_response(
            _response(
                [TextBlock(text="<anti_codeblock>plan narration</anti_codeblock>\n\nanswer")]
            ),
            response_id="msg_1",
            mode=ReasoningMode.OFF,
        )
        assert body.content == [{"type": "text", "text": "answer"}]

    def test_off_keeps_a_pseudo_tag_that_follows_a_thinking_block_as_answer_text(self):
        body = canonical_to_messages_response(
            _response(
                [
                    ThinkingBlock(thinking="plan"),
                    TextBlock(text="<thinking>plan two</thinking>answer"),
                ]
            ),
            response_id="msg_1",
            mode=ReasoningMode.OFF,
        )
        assert body.content == [{"type": "text", "text": "<thinking>plan two</thinking>answer"}]

    def test_off_leaves_mid_reply_markup_untouched(self):
        text = "use <anti_codeblock>markup</anti_codeblock> here"
        body = canonical_to_messages_response(
            _response([TextBlock(text=text)]), response_id="msg_1", mode=ReasoningMode.OFF
        )
        assert body.content == [{"type": "text", "text": text}]

    def test_separate_leaves_pseudo_tags_untouched(self):
        text = "<anti_codeblock>plan</anti_codeblock>answer"
        body = canonical_to_messages_response(
            _response([TextBlock(text=text)]), response_id="msg_1", mode=ReasoningMode.SEPARATE
        )
        assert body.content == [{"type": "text", "text": text}]


def test_inline_reasoning_with_no_answer_is_the_whole_text():
    body = canonical_to_messages_response(
        _response([ThinkingBlock(thinking="plan")]),
        response_id="r",
        mode=ReasoningMode.INLINE,
    )
    assert body.content == [{"type": "text", "text": "plan"}]
