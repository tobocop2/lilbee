"""Request translation: Anthropic Messages -> canonical."""

from __future__ import annotations

from dataclasses import fields

import pytest

from lilbee.core.config.enums import ReasoningMode
from lilbee.server.anthropic_api.models import (
    AnthropicThinking,
    CountTokensRequest,
    MessagesRequest,
)
from lilbee.server.anthropic_api.translate import (
    count_tokens_to_canonical_request,
    messages_to_canonical_request,
    resolve_reasoning_mode,
)
from lilbee.server.chat_dispatch.canonical import (
    CanonicalChatRequest,
    ImageBlock,
    ImageMediaType,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)

_PNG_DATA = "aGVsbG8="
_PNG_BLOCK = {
    "type": "image",
    "source": {"type": "base64", "media_type": "image/png", "data": _PNG_DATA},
}


def _request(**overrides) -> MessagesRequest:
    body = {
        "model": "m",
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "hi"}],
    }
    body.update(overrides)
    return MessagesRequest.model_validate(body)


def test_string_system_and_sampling_map_through():
    req = messages_to_canonical_request(
        _request(
            system="be brief",
            temperature=0.2,
            top_p=0.9,
            top_k=40,
            stop_sequences=["END"],
            stream=True,
        )
    )
    assert req.system == "be brief"
    assert req.max_tokens == 128
    assert req.temperature == 0.2
    assert req.top_p == 0.9
    assert req.top_k == 40
    assert req.stop == ["END"]
    assert req.stream is True


def test_block_system_concatenates():
    req = messages_to_canonical_request(
        _request(system=[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])
    )
    assert req.system == "a\n\nb"


def test_tool_result_becomes_tool_message_before_user_text():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "here you go"},
                        {"type": "tool_result", "tool_use_id": "t1", "content": "42"},
                    ],
                },
            ]
        )
    )
    assert [m.role for m in req.messages] == ["tool", "user"]
    result = req.messages[0].content[0]
    assert isinstance(result, ToolResultBlock)
    assert result.tool_use_id == "t1"
    assert result.content == [TextBlock(text="42")]
    assert req.messages[1].content == [TextBlock(text="here you go")]


def test_assistant_tool_use_and_thinking_blocks():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "hmm"},
                        {"type": "text", "text": "calling"},
                        {"type": "tool_use", "id": "t1", "name": "ls", "input": {"p": "."}},
                    ],
                },
            ]
        )
    )
    assistant = req.messages[1]
    # thinking dropped; text + tool_use survive
    assert assistant.content == [
        TextBlock(text="calling"),
        ToolUseBlock(id="t1", name="ls", input={"p": "."}),
    ]


def test_tools_and_tool_choice_map():
    req = messages_to_canonical_request(
        _request(
            tools=[{"name": "ls", "description": "list", "input_schema": {"type": "object"}}],
            tool_choice={"type": "tool", "name": "ls"},
        )
    )
    assert req.tools is not None
    assert req.tools[0].name == "ls"
    assert req.tool_choice is not None
    assert req.tool_choice.mode == "tool"
    assert req.tool_choice.tool_name == "ls"


@pytest.mark.parametrize(("wire", "mode"), [("auto", "auto"), ("any", "any"), ("none", "none")])
def test_tool_choice_modes(wire: str, mode: str):
    req = messages_to_canonical_request(_request(tool_choice={"type": wire}))
    assert req.tool_choice is not None
    assert req.tool_choice.mode == mode


def test_tool_choice_tool_without_name_raises():
    with pytest.raises(ValueError, match="requires a name"):
        messages_to_canonical_request(_request(tool_choice={"type": "tool"}))


def test_user_image_block_is_kept_in_order():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {
                    "role": "user",
                    "content": [_PNG_BLOCK, {"type": "text", "text": "what is this"}],
                }
            ]
        )
    )
    assert req.dropped_images == 0
    assert req.messages[0].content == [
        ImageBlock(media_type=ImageMediaType.PNG, data=_PNG_DATA),
        TextBlock(text="what is this"),
    ]


def test_image_only_user_turn_translates():
    req = messages_to_canonical_request(
        _request(messages=[{"role": "user", "content": [_PNG_BLOCK]}])
    )
    assert req.messages[0].content == [ImageBlock(media_type=ImageMediaType.PNG, data=_PNG_DATA)]


def test_assistant_image_block_is_dropped_and_counted():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [_PNG_BLOCK, {"type": "text", "text": "ok"}]},
                {"role": "user", "content": "and?"},
            ]
        )
    )
    assert req.dropped_images == 1
    assert req.messages[1].content == [TextBlock(text="ok")]


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ({"type": "url", "url": "http://127.0.0.1:9/x.png"}, "given as a URL"),
        ({"data": "aGVsbG8="}, "source type None"),
        ({"type": "base64", "data": _PNG_DATA}, "media type None"),
        ({"type": "base64", "media_type": "image/tiff", "data": _PNG_DATA}, "image/tiff"),
        ({"type": "base64", "media_type": "text/plain", "data": _PNG_DATA}, "text/plain"),
        (
            {"type": "base64", "media_type": "image/png", "data": "!!not base64!!"},
            "not valid base64",
        ),
        ({"type": "base64", "media_type": "image/png", "data": ""}, "holds no data"),
    ],
)
def test_user_image_the_server_cannot_read_is_refused(source, message):
    with pytest.raises(ValueError, match=message):
        messages_to_canonical_request(
            _request(
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "image", "source": source}],
                    }
                ]
            )
        )


def test_user_image_with_a_source_that_did_not_validate_is_refused():
    with pytest.raises(ValueError, match="source type None"):
        messages_to_canonical_request(
            _request(
                messages=[
                    {"role": "user", "content": [{"type": "image", "source": None}]},
                ]
            )
        )


def test_empty_assistant_message_is_dropped():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "only"}]},
                {"role": "user", "content": "and?"},
            ]
        )
    )
    assert [m.role for m in req.messages] == ["user", "user"]


def test_empty_string_content_message_is_dropped():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": "and?"},
            ]
        )
    )
    assert [m.role for m in req.messages] == ["user", "user"]


def test_tool_result_without_content_yields_empty_result():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t1"}],
                }
            ]
        )
    )
    result = req.messages[0].content[0]
    assert isinstance(result, ToolResultBlock)
    assert result.content == []


def test_tool_result_list_content_keeps_text_and_drops_unknown():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [
                                {"type": "text", "text": "ok"},
                                {"type": "mystery", "payload": 1},
                            ],
                        }
                    ],
                }
            ]
        )
    )
    result = req.messages[0].content[0]
    assert isinstance(result, ToolResultBlock)
    assert result.content == [TextBlock(text="ok")]


def _tool_result_request(content):
    return _request(
        messages=[
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content}],
            }
        ]
    )


def test_tool_result_image_is_kept_in_its_result_and_not_counted():
    req = messages_to_canonical_request(
        _tool_result_request([_PNG_BLOCK, {"type": "text", "text": "page text"}])
    )
    assert req.dropped_images == 0
    result = req.messages[0].content[0]
    assert isinstance(result, ToolResultBlock)
    assert result.content == [
        ImageBlock(media_type=ImageMediaType.PNG, data=_PNG_DATA),
        TextBlock(text="page text"),
    ]


def test_tool_result_with_only_an_image_translates_with_the_image_kept():
    req = messages_to_canonical_request(_tool_result_request([_PNG_BLOCK]))
    assert req.dropped_images == 0
    result = req.messages[0].content[0]
    assert isinstance(result, ToolResultBlock)
    assert result.content == [ImageBlock(media_type=ImageMediaType.PNG, data=_PNG_DATA)]


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ({"type": "url", "url": "http://127.0.0.1:9/x.png"}, "URL"),
        ({"type": "base64", "media_type": "image/tiff", "data": _PNG_DATA}, "image/tiff"),
        ({"type": "base64", "media_type": "image/png", "data": "!!not base64!!"}, "base64"),
        ({"type": "base64", "media_type": "image/png", "data": ""}, "holds no data"),
        ({"data": "x"}, "source type None"),
    ],
)
def test_tool_result_image_the_server_cannot_read_is_refused(source, message):
    with pytest.raises(ValueError, match=message):
        messages_to_canonical_request(_tool_result_request([{"type": "image", "source": source}]))


def test_tool_result_image_with_a_source_that_did_not_validate_is_refused():
    with pytest.raises(ValueError, match="source type None"):
        messages_to_canonical_request(_tool_result_request([{"type": "image", "source": None}]))


def test_tool_result_block_of_an_unknown_type_is_dropped_and_not_counted():
    req = messages_to_canonical_request(
        _tool_result_request([{"type": "document", "source": {}}, {"type": "text", "text": "t"}])
    )
    assert req.dropped_images == 0
    assert req.messages[0].content[0].content == [TextBlock(text="t")]


def test_tool_result_images_of_a_mid_conversation_system_message_are_dropped_and_counted():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {"role": "user", "content": "hi"},
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "note"},
                        {"type": "tool_result", "tool_use_id": "t1", "content": [_PNG_BLOCK]},
                    ],
                },
            ]
        )
    )
    assert req.dropped_images == 1
    assert all(
        not isinstance(b, (ImageBlock, ToolResultBlock)) for m in req.messages for b in m.content
    )


_JPEG_DATA = "d29ybGQ="
_JPEG_BLOCK = {
    "type": "image",
    "source": {"type": "base64", "media_type": "image/jpeg", "data": _JPEG_DATA},
}


def test_images_in_one_tool_result_keep_their_input_order():
    req = messages_to_canonical_request(
        _tool_result_request([_PNG_BLOCK, {"type": "text", "text": "t"}, _JPEG_BLOCK])
    )
    assert req.messages[0].content[0].content == [
        ImageBlock(media_type=ImageMediaType.PNG, data=_PNG_DATA),
        TextBlock(text="t"),
        ImageBlock(media_type=ImageMediaType.JPEG, data=_JPEG_DATA),
    ]


def test_a_tool_result_image_in_an_assistant_turn_is_dropped_counted_and_not_validated():
    url_image = {"type": "image", "source": {"type": "url", "url": "http://127.0.0.1:9/x.png"}}
    req = messages_to_canonical_request(
        _request(
            messages=[
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [_PNG_BLOCK, url_image, {"type": "text", "text": "kept"}],
                        }
                    ],
                },
            ]
        )
    )
    assert req.dropped_images == 2
    result = req.messages[1].content[0]
    assert isinstance(result, ToolResultBlock)
    assert result.content == [TextBlock(text="kept")]


def test_every_image_of_a_system_message_is_counted_across_its_blocks():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {"role": "user", "content": "hi"},
                {
                    "role": "system",
                    "content": [
                        _PNG_BLOCK,
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [_PNG_BLOCK, _JPEG_BLOCK],
                        },
                    ],
                },
            ]
        )
    )
    assert req.dropped_images == 3


def test_a_text_tool_result_in_a_mid_conversation_system_message_counts_no_image():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {"role": "user", "content": "hi"},
                {
                    "role": "system",
                    "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "text"}],
                },
            ]
        )
    )
    assert req.dropped_images == 0


def test_mid_conversation_system_message_becomes_system_reminder_user_turn():
    """Claude Code sends role:"system" entries mid-conversation; a 400 there
    breaks every session after the first such turn."""
    req = messages_to_canonical_request(
        _request(
            messages=[
                {"role": "user", "content": "go"},
                {"role": "system", "content": "Terse mode enabled."},
            ]
        )
    )
    assert [m.role for m in req.messages] == ["user", "user"]
    reminder = req.messages[1].content[0]
    assert isinstance(reminder, TextBlock)
    assert reminder.text == "<system-reminder>\nTerse mode enabled.\n</system-reminder>"


def test_system_message_with_text_blocks_concatenates():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {"role": "user", "content": "go"},
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "a"},
                        {"type": "text", "text": "b"},
                    ],
                },
            ]
        )
    )
    reminder = req.messages[1].content[0]
    assert isinstance(reminder, TextBlock)
    assert "ab" in reminder.text


def test_empty_system_message_is_dropped():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {"role": "user", "content": "go"},
                {"role": "system", "content": ""},
            ]
        )
    )
    assert [m.role for m in req.messages] == ["user"]


class TestThinkingParameterOnRequest:
    """``thinking`` picks the reasoning mode; the setting supplies the default."""

    def test_disabled_request_asks_the_template_not_to_think(self):
        req = messages_to_canonical_request(_request(), mode=ReasoningMode.OFF)
        assert req.think is False

    def test_separate_leaves_the_template_default(self):
        req = messages_to_canonical_request(_request(), mode=ReasoningMode.SEPARATE)
        assert req.think is None

    def test_inline_leaves_the_template_default(self):
        req = messages_to_canonical_request(_request(), mode=ReasoningMode.INLINE)
        assert req.think is None

    def test_thinking_disabled_maps_to_off(self):
        assert (
            resolve_reasoning_mode(
                AnthropicThinking(type="disabled"), default=ReasoningMode.SEPARATE
            )
            is ReasoningMode.OFF
        )

    def test_absent_thinking_gets_no_thinking(self):
        """Anthropic's contract: thinking is opt-in, so a body without it gets none."""
        assert resolve_reasoning_mode(None, default=ReasoningMode.INLINE) is ReasoningMode.OFF
        assert resolve_reasoning_mode(None, default=ReasoningMode.SEPARATE) is ReasoningMode.OFF

    def test_thinking_enabled_keeps_the_configured_presentation(self):
        mode = resolve_reasoning_mode(
            AnthropicThinking(type="enabled", budget_tokens=1024), default=ReasoningMode.INLINE
        )
        assert mode is ReasoningMode.INLINE

    def test_an_off_setting_refuses_thinking_a_request_asked_for(self):
        """The setting binds: a request may tighten reasoning, never loosen it."""
        mode = resolve_reasoning_mode(AnthropicThinking(type="enabled"), default=ReasoningMode.OFF)
        assert mode is ReasoningMode.OFF

    def test_an_absent_thinking_parameter_asks_the_template_not_to_think(self):
        """Opt-in has to reach the engine, or the chain is generated and discarded."""
        mode = resolve_reasoning_mode(None, default=ReasoningMode.SEPARATE)
        assert messages_to_canonical_request(_request(), mode=mode).think is False

    def test_budget_tokens_parses_and_is_not_an_error(self):
        request = _request(thinking={"type": "enabled", "budget_tokens": 4096})
        assert request.thinking is not None
        assert request.thinking.budget_tokens == 4096

    def test_unknown_thinking_shape_falls_back_to_the_setting(self):
        """A shape this surface does not know must not 400 the agent."""
        assert _request(thinking={"type": "adaptive"}).thinking is None
        assert _request(thinking="on").thinking is None


_PROMPT_BODY = {
    "model": "m",
    "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
    ],
    "system": "be brief",
    "tools": [{"name": "search", "description": "s", "input_schema": {"type": "object"}}],
    "tool_choice": {"type": "auto"},
}


# Canonical fields the engine reads for sampling and transport rather than for
# the prompt text. The compared set is everything else, derived from the
# dataclass, so a newly added prompt field is compared without being listed.
_NON_PROMPT_FIELDS = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
        "seed",
        "frequency_penalty",
        "presence_penalty",
        "stop",
        "stream",
    }
)


def _prompt_parts(req: CanonicalChatRequest) -> dict[str, object]:
    """Every canonical field that decides the rendered prompt."""
    names = {f.name for f in fields(CanonicalChatRequest)} - _NON_PROMPT_FIELDS
    return {name: getattr(req, name) for name in sorted(names)}


def test_every_excluded_field_is_still_a_canonical_field():
    """A renamed sampling field would otherwise drop silently out of the comparison."""
    assert not _NON_PROMPT_FIELDS - {f.name for f in fields(CanonicalChatRequest)}


@pytest.mark.parametrize("mode", [ReasoningMode.OFF, ReasoningMode.SEPARATE, ReasoningMode.INLINE])
def test_the_counted_prompt_is_the_prompt_the_chat_call_sends(mode: ReasoningMode):
    """A prompt field that reaches one route and not the other counts the wrong prompt."""
    counted = count_tokens_to_canonical_request(
        CountTokensRequest.model_validate(_PROMPT_BODY), mode=mode
    )
    sent = messages_to_canonical_request(
        MessagesRequest.model_validate({**_PROMPT_BODY, "max_tokens": 64}), mode=mode
    )
    assert _prompt_parts(counted) == _prompt_parts(sent)


def test_reasoning_off_reaches_the_counted_prompt():
    """``think`` becomes a template argument, so it changes the rendered prompt."""
    counted = count_tokens_to_canonical_request(
        CountTokensRequest.model_validate(_PROMPT_BODY), mode=ReasoningMode.OFF
    )
    assert counted.think is False


def test_user_image_after_a_tool_call_is_kept():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {}}],
                },
                {"role": "user", "content": [_PNG_BLOCK]},
            ]
        )
    )
    assert req.dropped_images == 0
    assert req.messages[1].content == [ImageBlock(media_type=ImageMediaType.PNG, data=_PNG_DATA)]


def test_images_outside_user_turns_are_counted_and_tool_result_images_are_not():
    req = messages_to_canonical_request(
        _request(
            messages=[
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        _PNG_BLOCK,
                        _PNG_BLOCK,
                        {"type": "tool_use", "id": "t1", "name": "ls", "input": {}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [_PNG_BLOCK, _PNG_BLOCK, _PNG_BLOCK],
                        }
                    ],
                },
            ]
        )
    )
    assert req.dropped_images == 2
