"""Tests for OpenAI <-> canonical translation."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from lilbee.core.config.enums import ReasoningMode
from lilbee.server.chat_completions_api.models import (
    CompletionsRequest,
    CompletionsResponse,
    CompletionsStreamChunk,
    CompletionsStreamDelta,
)
from lilbee.server.chat_completions_api.translate import (
    canonical_stream_to_completions_chunks,
    canonical_to_completions_response,
    completions_to_canonical_request,
)
from lilbee.server.chat_dispatch.canonical import (
    CanonicalChatRequest,
    CanonicalMessage,
    CanonicalResponse,
    CanonicalStreamEvent,
    CanonicalTool,
    CanonicalToolChoice,
    CanonicalUsage,
    ContentBlockDelta,
    ContentBlockStart,
    ContentBlockStop,
    ImageBlock,
    ImageMediaType,
    MessageDelta,
    MessageStart,
    MessageStop,
    StopReason,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    ToolResultBlock,
    ToolUseBlock,
    ToolUseDelta,
)

_RESPONSE_ID = "chatcmpl-test-response-id"


def _translate(payload: dict[str, Any]) -> CanonicalChatRequest:
    """Validate ``payload`` into a CompletionsRequest then translate it."""
    return completions_to_canonical_request(CompletionsRequest.model_validate(payload))


class TestCompletionsToCanonicalRequest:
    def test_minimal_text_request(self) -> None:
        req = _translate(
            {
                "model": "vendor/model::Q4",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        assert req.model == "vendor/model::Q4"
        assert req.system is None
        assert req.stream is False
        assert req.tools is None
        assert req.tool_choice is None
        assert len(req.messages) == 1
        assert req.messages[0].role == "user"
        assert req.messages[0].content == [TextBlock(text="hi")]

    def test_stream_flag_is_carried_through(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "stream": True,
            }
        )
        assert req.stream is True

    def test_sampling_options_are_normalized(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "temperature": 0.2,
                "top_p": 0.9,
                "max_tokens": 64,
                "stop": ["</s>"],
            }
        )
        assert req.temperature == 0.2
        assert req.top_p == 0.9
        assert req.max_tokens == 64
        assert req.stop == ["</s>"]

    def test_seed_and_penalties_are_carried_through(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "seed": 42,
                "frequency_penalty": 0.5,
                "presence_penalty": -0.5,
            }
        )
        assert req.seed == 42
        assert req.frequency_penalty == 0.5
        assert req.presence_penalty == -0.5

    def test_stop_can_be_a_single_string(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "stop": "<|end|>",
            }
        )
        assert req.stop == ["<|end|>"]

    def test_system_message_is_lifted_out(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [
                    {"role": "system", "content": "be terse"},
                    {"role": "user", "content": "hi"},
                ],
            }
        )
        assert req.system == "be terse"
        assert len(req.messages) == 1
        assert req.messages[0].role == "user"

    def test_multiple_system_messages_are_concatenated(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [
                    {"role": "system", "content": "be terse"},
                    {"role": "system", "content": "no apologies"},
                    {"role": "user", "content": "hi"},
                ],
            }
        )
        assert req.system == "be terse\n\nno apologies"

    def test_image_part_in_user_message_is_kept_in_order(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64,aGVsbG8="},
                            },
                        ],
                    }
                ],
            }
        )
        assert req.dropped_images == 0
        assert req.messages[0].content == [
            TextBlock(text="describe"),
            ImageBlock(media_type=ImageMediaType.PNG, data="aGVsbG8="),
        ]

    @pytest.mark.parametrize("role", ["assistant", "tool"])
    def test_image_part_outside_a_user_turn_is_dropped_and_counted(self, role: str) -> None:
        message = {
            "role": role,
            "content": [
                {"type": "text", "text": "x"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
            ],
        }
        if role == "tool":
            message["tool_call_id"] = "c1"
        req = _translate({"model": "m", "messages": [{"role": "user", "content": "hi"}, message]})
        assert req.dropped_images == 1
        assert not any(isinstance(b, ImageBlock) for m in req.messages for b in m.content)

    @pytest.mark.parametrize(
        ("url", "message"),
        [
            ("http://127.0.0.1:9/x.png", "not a base64 data URL"),
            ("https://example.com/" + "a" * 80, r"aaaa\.\.\.'"),
            ("data:image/png,aGVsbG8=", "not a base64 data URL"),
            ("data:text/plain;base64,aGk=", "text/plain"),
            ("data:image/png;base64,!!not base64!!", "not valid base64"),
            ("data:image/png;base64,", "holds no data"),
        ],
    )
    def test_user_image_the_server_cannot_read_is_refused(self, url: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            _translate(
                {
                    "model": "m",
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "image_url", "image_url": {"url": url}}],
                        }
                    ],
                }
            )

    @pytest.mark.parametrize(
        ("length", "echoed"), [(48, "whole"), (49, "cut")], ids=["at-the-limit", "past-the-limit"]
    )
    def test_a_long_image_url_is_echoed_up_to_48_characters(self, length: int, echoed: str) -> None:
        url = "http://h/" + "a" * (length - len("http://h/"))
        assert len(url) == length
        with pytest.raises(ValueError) as exc_info:
            _translate(
                {
                    "model": "m",
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "image_url", "image_url": {"url": url}}],
                        }
                    ],
                }
            )
        shown = url if echoed == "whole" else url[:48] + "..."
        assert f"Image URL {shown!r} is not a base64 data URL." in str(exc_info.value)

    def test_image_part_in_system_message_is_dropped_and_counted(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [
                    {
                        "role": "system",
                        "content": [
                            {"type": "text", "text": "you are terse"},
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64,aGVsbG8="},
                            },
                        ],
                    },
                    {"role": "user", "content": "hi"},
                ],
            }
        )
        assert req.dropped_images == 1
        assert req.system == "you are terse"

    def test_tool_message_without_tool_call_id_is_rejected(self) -> None:
        # An empty id produced a tool result no tool call can pair with, so the
        # provider saw a result for a call it never made.
        with pytest.raises(ValueError, match="tool_call_id"):
            _translate(
                {
                    "model": "m",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "tool", "content": "42"},
                    ],
                }
            )

    def test_assistant_message_with_tool_calls(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [
                    {
                        "role": "assistant",
                        "content": "ok",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "search",
                                    "arguments": '{"q":"foo"}',
                                },
                            }
                        ],
                    }
                ],
            }
        )
        msg = req.messages[0]
        assert msg.role == "assistant"
        # First a text block ("ok"), then a tool_use block.
        assert msg.content[0] == TextBlock(text="ok")
        tool_use = msg.content[1]
        assert isinstance(tool_use, ToolUseBlock)
        assert tool_use.id == "c1"
        assert tool_use.name == "search"
        assert tool_use.input == {"q": "foo"}

    def test_assistant_message_with_only_tool_calls_omits_empty_text(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "x", "arguments": "{}"},
                            }
                        ],
                    }
                ],
            }
        )
        msg = req.messages[0]
        assert len(msg.content) == 1
        assert isinstance(msg.content[0], ToolUseBlock)

    def test_assistant_with_null_content_and_tool_calls(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "x", "arguments": "{}"},
                            }
                        ],
                    }
                ],
            }
        )
        assert len(req.messages[0].content) == 1
        assert isinstance(req.messages[0].content[0], ToolUseBlock)

    def test_tool_role_message_becomes_tool_result_block(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [
                    {
                        "role": "tool",
                        "tool_call_id": "c1",
                        "content": "result text",
                    }
                ],
            }
        )
        msg = req.messages[0]
        assert msg.role == "tool"
        assert len(msg.content) == 1
        block = msg.content[0]
        assert isinstance(block, ToolResultBlock)
        assert block.tool_use_id == "c1"
        assert block.content == [TextBlock(text="result text")]

    def test_tools_become_canonical_tools(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "search",
                            "description": "Find docs",
                            "parameters": {
                                "type": "object",
                                "properties": {"q": {"type": "string"}},
                            },
                        },
                    }
                ],
            }
        )
        assert req.tools == [
            CanonicalTool(
                name="search",
                description="Find docs",
                input_schema={
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                },
            )
        ]

    def test_tool_without_description_defaults_to_empty(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "x", "parameters": {}},
                    }
                ],
            }
        )
        assert req.tools is not None
        assert req.tools[0].description == ""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("auto", CanonicalToolChoice(mode="auto")),
            ("none", CanonicalToolChoice(mode="none")),
            ("required", CanonicalToolChoice(mode="any")),
        ],
    )
    def test_tool_choice_string_modes(self, raw, expected) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "tool_choice": raw,
            }
        )
        assert req.tool_choice == expected

    def test_tool_choice_function_dict(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "search"},
                },
            }
        )
        assert req.tool_choice == CanonicalToolChoice(mode="tool", tool_name="search")

    def test_unknown_string_tool_choice_rejected_at_validation(self) -> None:
        # The ``ToolChoiceMode`` enum on the request model blocks any
        # string that is not ``auto`` / ``none`` / ``required``.
        with pytest.raises(ValueError):
            CompletionsRequest.model_validate(
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "x"}],
                    "tool_choice": "bogus",
                }
            )

    def test_malformed_tool_choice_dict_raises(self) -> None:
        # Missing ``name`` inside the function-choice nested model is a
        # pydantic-level validation error.
        with pytest.raises(ValueError):
            CompletionsRequest.model_validate(
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "x"}],
                    "tool_choice": {"type": "function", "function": {}},
                }
            )

    def test_missing_model_raises(self) -> None:
        with pytest.raises(ValueError):
            CompletionsRequest.model_validate({"messages": [{"role": "user", "content": "x"}]})

    def test_missing_messages_raises(self) -> None:
        with pytest.raises(ValueError):
            CompletionsRequest.model_validate({"model": "m"})

    def test_empty_messages_list_raises(self) -> None:
        # ``messages`` carries ``min_length=1``; an empty list must fail.
        with pytest.raises(ValueError):
            CompletionsRequest.model_validate({"model": "m", "messages": []})

    def test_empty_model_string_raises(self) -> None:
        # ``model`` carries ``min_length=1``.
        with pytest.raises(ValueError):
            CompletionsRequest.model_validate(
                {"model": "", "messages": [{"role": "user", "content": "x"}]}
            )

    def test_unknown_content_block_type_raises(self) -> None:
        # The discriminated union on content parts rejects unknown types.
        with pytest.raises(ValueError):
            CompletionsRequest.model_validate(
                {
                    "model": "m",
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "audio", "audio": "..."}],
                        }
                    ],
                }
            )

    def test_unknown_role_raises(self) -> None:
        # ``role`` is a Literal of the four OpenAI roles.
        with pytest.raises(ValueError):
            CompletionsRequest.model_validate(
                {
                    "model": "m",
                    "messages": [{"role": "developer", "content": "x"}],
                }
            )

    def test_unknown_extra_top_level_fields_land_in_model_extra(self) -> None:
        # ``extra="allow"`` keeps unrecognised fields off the parsed model's
        # declared attributes and stashes them in ``model_extra`` so the route
        # can log which OpenAI params it ignored. Recognised sampler fields like
        # ``frequency_penalty`` are declared and honoured, not treated as extra.
        req = CompletionsRequest.model_validate(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "frequency_penalty": 0.3,
                "logprobs": True,
                "user": "tobias",
            }
        )
        assert req.frequency_penalty == 0.3
        assert set(req.model_extra) == {"logprobs", "user"}

    def test_unknown_extra_message_fields_are_ignored(self) -> None:
        # Same tolerance applies to the nested ``CompletionsMessage``.
        req = CompletionsRequest.model_validate(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "x", "extra_field": "ignored"}],
            }
        )
        assert req.messages[0].role == "user"
        assert not hasattr(req.messages[0], "extra_field")

    def test_system_with_list_content_concatenates_text_parts(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [
                    {
                        "role": "system",
                        "content": [
                            {"type": "text", "text": "a"},
                            {"type": "text", "text": "b"},
                        ],
                    },
                    {"role": "user", "content": "x"},
                ],
            }
        )
        assert req.system == "ab"

    def test_system_with_non_string_non_list_content_raises(self) -> None:
        # ``content`` validates as ``str | list | None`` at the pydantic
        # boundary; a bare int is rejected.
        with pytest.raises(ValueError):
            CompletionsRequest.model_validate(
                {
                    "model": "m",
                    "messages": [
                        {"role": "system", "content": 42},
                        {"role": "user", "content": "x"},
                    ],
                }
            )

    def test_user_content_dict_raises(self) -> None:
        with pytest.raises(ValueError):
            CompletionsRequest.model_validate(
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": {"foo": "bar"}}],
                }
            )

    def test_tool_role_message_with_list_content(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [
                    {
                        "role": "tool",
                        "tool_call_id": "c1",
                        "content": [{"type": "text", "text": "ok"}],
                    }
                ],
            }
        )
        block = req.messages[0].content[0]
        assert isinstance(block, ToolResultBlock)
        assert block.content == [TextBlock(text="ok")]

    def test_tool_role_message_with_null_content_yields_empty_text(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [
                    {"role": "tool", "tool_call_id": "c1", "content": None},
                ],
            }
        )
        block = req.messages[0].content[0]
        assert isinstance(block, ToolResultBlock)
        assert block.content == [TextBlock(text="")]

    def test_system_with_null_content_yields_empty_system_prompt(self) -> None:
        # ``content: None`` on a system message validates fine but
        # contributes the empty string to the joined system prompt.
        req = _translate(
            {
                "model": "m",
                "messages": [
                    {"role": "system", "content": None},
                    {"role": "user", "content": "x"},
                ],
            }
        )
        assert req.system == ""

    def test_assistant_tool_call_with_malformed_json_args_falls_back_to_raw(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "x", "arguments": "not json{"},
                            }
                        ],
                    }
                ],
            }
        )
        tool_use = req.messages[0].content[0]
        assert isinstance(tool_use, ToolUseBlock)
        assert tool_use.input == {"_raw": "not json{"}

    def test_assistant_tool_call_with_array_args_falls_back_to_raw(self) -> None:
        req = _translate(
            {
                "model": "m",
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "x", "arguments": "[1,2]"},
                            }
                        ],
                    }
                ],
            }
        )
        tool_use = req.messages[0].content[0]
        assert isinstance(tool_use, ToolUseBlock)
        assert tool_use.input == {"_raw": "[1,2]"}

    def test_tool_choice_unsupported_shape_raises(self) -> None:
        # ``tool_choice`` is ``str | CompletionsNamedToolChoice | None``;
        # an int does not satisfy that union.
        with pytest.raises(ValueError):
            CompletionsRequest.model_validate(
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "x"}],
                    "tool_choice": 42,
                }
            )

    def test_stop_unsupported_shape_raises(self) -> None:
        # ``stop`` is ``str | list[str] | None``; a dict does not satisfy that.
        with pytest.raises(ValueError):
            CompletionsRequest.model_validate(
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "x"}],
                    "stop": {"foo": "bar"},
                }
            )


class TestCanonicalToCompletionsResponse:
    def _resp(self, **overrides) -> CanonicalResponse:
        base = {
            "id": "msg_abc",
            "model": "vendor/model::Q4",
            "content": [TextBlock(text="hello")],
            "stop_reason": StopReason.END_TURN,
            "usage": CanonicalUsage(input_tokens=0, output_tokens=0),
        }
        base.update(overrides)
        return CanonicalResponse(**base)

    def test_text_only_response(self) -> None:
        body = canonical_to_completions_response(self._resp(), response_id=_RESPONSE_ID)
        assert isinstance(body, CompletionsResponse)
        assert body.id == _RESPONSE_ID
        assert body.object == "chat.completion"
        assert body.model == "vendor/model::Q4"
        assert isinstance(body.created, int)
        assert len(body.choices) == 1
        choice = body.choices[0]
        assert choice.index == 0
        assert choice.message.role == "assistant"
        assert choice.message.content == "hello"
        assert choice.message.tool_calls is None
        assert choice.finish_reason == "stop"
        assert body.usage.prompt_tokens == 0
        assert body.usage.completion_tokens == 0
        assert body.usage.total_tokens == 0

    def test_response_id_is_carried_through(self) -> None:
        body = canonical_to_completions_response(self._resp(), response_id="chatcmpl-explicit-123")
        assert body.id == "chatcmpl-explicit-123"

    def test_response_with_tool_calls(self) -> None:
        body = canonical_to_completions_response(
            self._resp(
                content=[
                    ToolUseBlock(id="c1", name="search", input={"q": "foo"}),
                ],
                stop_reason=StopReason.TOOL_USE,
            ),
            response_id=_RESPONSE_ID,
        )
        choice = body.choices[0]
        assert choice.finish_reason == "tool_calls"
        assert choice.message.content is None
        assert choice.message.tool_calls is not None
        assert len(choice.message.tool_calls) == 1
        call = choice.message.tool_calls[0]
        assert call.id == "c1"
        assert call.type == "function"
        assert call.function.name == "search"
        assert call.function.arguments == '{"q": "foo"}'

    def test_response_with_text_and_tool_call(self) -> None:
        body = canonical_to_completions_response(
            self._resp(
                content=[
                    TextBlock(text="ok"),
                    ToolUseBlock(id="c1", name="x", input={}),
                ],
                stop_reason=StopReason.TOOL_USE,
            ),
            response_id=_RESPONSE_ID,
        )
        msg = body.choices[0].message
        assert msg.content == "ok"
        assert msg.tool_calls is not None
        assert len(msg.tool_calls) == 1

    @pytest.mark.parametrize(
        "stop_reason,expected",
        [
            (StopReason.END_TURN, "stop"),
            (StopReason.MAX_TOKENS, "length"),
            (StopReason.TOOL_USE, "tool_calls"),
        ],
    )
    def test_finish_reason_mapping(self, stop_reason, expected) -> None:
        body = canonical_to_completions_response(
            self._resp(stop_reason=stop_reason), response_id=_RESPONSE_ID
        )
        assert body.choices[0].finish_reason == expected

    def test_usage_passes_through_canonical_counts_honestly(self) -> None:
        body = canonical_to_completions_response(
            self._resp(usage=CanonicalUsage(input_tokens=5, output_tokens=7)),
            response_id=_RESPONSE_ID,
        )
        assert body.usage.prompt_tokens == 5
        assert body.usage.completion_tokens == 7
        assert body.usage.total_tokens == 12
        assert body.usage.prompt_tokens_details.cached_tokens == 0

    def test_cached_tokens_report_under_prompt_tokens_details(self) -> None:
        """Reused prompt tokens report under the OpenAI breakdown field."""
        body = canonical_to_completions_response(
            self._resp(
                usage=CanonicalUsage(input_tokens=423, output_tokens=8, cached_input_tokens=404)
            ),
            response_id=_RESPONSE_ID,
        )
        assert body.usage.prompt_tokens_details.cached_tokens == 404
        # cached_tokens is a subset of prompt_tokens, never a deduction from it.
        assert body.usage.prompt_tokens == 423
        assert body.usage.total_tokens == 431


async def _drain(
    it: AsyncIterator[CompletionsStreamChunk],
) -> list[CompletionsStreamChunk]:
    return [chunk async for chunk in it]


async def _async_iter(items: list[CanonicalStreamEvent]) -> AsyncIterator[CanonicalStreamEvent]:
    for item in items:
        yield item


class TestReasoningLeavesContentClean:
    """Reasoning models keep thinking in its own blocks; agents on /v1 never see it as content."""

    def _resp(self, text: str, *thinking: str) -> CanonicalResponse:
        return CanonicalResponse(
            id="msg_abc",
            model="m",
            content=[*(ThinkingBlock(thinking=t) for t in thinking), TextBlock(text=text)],
            stop_reason=StopReason.END_TURN,
            usage=CanonicalUsage(input_tokens=0, output_tokens=0),
        )

    def test_thinking_block_moves_to_reasoning_content(self) -> None:
        body = canonical_to_completions_response(
            self._resp("The answer is 4.", "weighing options"),
            response_id=_RESPONSE_ID,
        )
        message = body.choices[0].message
        assert message.content == "The answer is 4."
        assert message.reasoning_content == "weighing options"

    def test_plain_answer_has_no_reasoning_content(self) -> None:
        body = canonical_to_completions_response(
            self._resp("just an answer"), response_id=_RESPONSE_ID
        )
        message = body.choices[0].message
        assert message.content == "just an answer"
        assert message.reasoning_content is None

    def test_a_turn_with_only_thinking_has_no_content(self) -> None:
        # A model that spends its whole budget thinking has reasoning and no answer.
        body = canonical_to_completions_response(
            self._resp("", "still thinking"), response_id=_RESPONSE_ID
        )
        message = body.choices[0].message
        assert message.reasoning_content == "still thinking"
        assert not message.content

    def test_two_thinking_parts_join_with_no_separator_as_the_stream_does(self) -> None:
        body = canonical_to_completions_response(
            self._resp("done", "first", "second"), response_id=_RESPONSE_ID
        )
        assert body.choices[0].message.reasoning_content == "firstsecond"


class TestReasoningStreamSplitsDeltas:
    async def _deltas(
        self, texts: list[str], thoughts: list[str] | None = None
    ) -> list[CompletionsStreamDelta]:
        events: list[CanonicalStreamEvent] = [MessageStart(id="msg_x", model="m")]
        index = 0
        if thoughts:
            events += [
                ContentBlockStart(index=0, block=ThinkingBlock(thinking="")),
                *[ContentBlockDelta(index=0, delta=ThinkingDelta(text=t)) for t in thoughts],
                ContentBlockStop(index=0),
            ]
            index = 1
        events += [
            ContentBlockStart(index=index, block=TextBlock(text="")),
            *[ContentBlockDelta(index=index, delta=TextDelta(text=t)) for t in texts],
            ContentBlockStop(index=index),
            MessageDelta(stop_reason=StopReason.END_TURN),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        return [c.choices[0].delta for c in chunks if c.choices]

    async def test_streamed_thinking_goes_to_reasoning_content(self) -> None:
        deltas = await self._deltas(["hi"], ["why"])
        content = "".join(d.content or "" for d in deltas)
        reasoning = "".join(d.reasoning_content or "" for d in deltas)
        assert content == "hi"
        assert reasoning == "why"

    async def test_thinking_deltas_split_anywhere_join_back_whole(self) -> None:
        deltas = await self._deltas(["done"], ["h", "m"])
        content = "".join(d.content or "" for d in deltas)
        reasoning = "".join(d.reasoning_content or "" for d in deltas)
        assert content == "done"
        assert reasoning == "hm"

    async def test_empty_text_and_thinking_deltas_send_nothing(self) -> None:
        deltas = await self._deltas(["", "x"], [""])
        assert [d.content for d in deltas if d.content is not None] == ["x"]
        assert all(d.reasoning_content is None for d in deltas)

    async def test_stream_without_reasoning_is_unchanged(self) -> None:
        deltas = await self._deltas(["he", "llo"])
        assert "".join(d.content or "" for d in deltas) == "hello"
        assert all(d.reasoning_content is None for d in deltas)


class TestCanonicalStreamToCompletionsChunks:
    async def test_text_only_stream_emits_role_then_content_then_finish(self) -> None:
        events: list[CanonicalStreamEvent] = [
            MessageStart(id="msg_x", model="m"),
            ContentBlockStart(index=0, block=TextBlock(text="")),
            ContentBlockDelta(index=0, delta=TextDelta(text="he")),
            ContentBlockDelta(index=0, delta=TextDelta(text="llo")),
            ContentBlockStop(index=0),
            MessageDelta(stop_reason=StopReason.END_TURN),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        # All chunks are typed StreamChunk instances.
        assert all(isinstance(c, CompletionsStreamChunk) for c in chunks)
        # First chunk: role
        assert chunks[0].id == "msg_x"
        assert chunks[0].object == "chat.completion.chunk"
        assert chunks[0].model == "m"
        assert chunks[0].choices[0].delta.role == "assistant"
        assert chunks[0].choices[0].delta.content is None
        # Then two content deltas
        assert chunks[1].choices[0].delta.content == "he"
        assert chunks[2].choices[0].delta.content == "llo"
        # Finish chunk
        assert chunks[-1].choices[0].finish_reason == "stop"
        assert chunks[-1].choices[0].delta.role is None
        assert chunks[-1].choices[0].delta.content is None
        assert chunks[-1].choices[0].delta.tool_calls is None

    async def test_tool_call_first_stream_emits_role_on_first_chunk(self) -> None:
        """A response that opens with a tool call (no leading text) must still carry
        role:assistant on the first chunk, or OpenAI-SDK delta accumulation breaks."""
        events: list[CanonicalStreamEvent] = [
            MessageStart(id="msg_x", model="m"),
            ContentBlockStart(
                index=0, block=ToolUseBlock(id="call_1", name="get_weather", input={})
            ),
            ContentBlockDelta(index=0, delta=ToolUseDelta(partial_json='{"city":"SF"}')),
            ContentBlockStop(index=0),
            MessageDelta(stop_reason=StopReason.TOOL_USE),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        first = chunks[0].choices[0].delta
        assert first.role == "assistant"
        assert first.tool_calls is not None
        assert first.tool_calls[0].function.name == "get_weather"

    async def test_message_delta_usage_emits_final_usage_chunk(self) -> None:
        """With include_usage set, a MessageDelta carrying usage produces a trailing
        usage chunk with an empty choices list and populated totals."""
        events: list[CanonicalStreamEvent] = [
            MessageStart(id="msg_x", model="m"),
            ContentBlockStart(index=0, block=TextBlock(text="")),
            ContentBlockDelta(index=0, delta=TextDelta(text="hi")),
            ContentBlockStop(index=0),
            MessageDelta(
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=6, output_tokens=2),
            ),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x", include_usage=True
            )
        )
        usage_chunk = chunks[-1]
        assert usage_chunk.choices == []
        assert usage_chunk.usage is not None
        assert usage_chunk.usage.prompt_tokens == 6
        assert usage_chunk.usage.completion_tokens == 2
        assert usage_chunk.usage.total_tokens == 8
        assert usage_chunk.usage.prompt_tokens_details.cached_tokens == 0

    async def test_usage_chunk_reports_cached_tokens(self) -> None:
        """The streamed usage chunk carries the same breakdown as the body."""
        events: list[CanonicalStreamEvent] = [
            MessageStart(id="msg_x", model="m"),
            MessageDelta(
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=423, output_tokens=8, cached_input_tokens=404),
            ),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x", include_usage=True
            )
        )
        usage = chunks[-1].usage
        assert usage is not None
        assert usage.prompt_tokens_details.cached_tokens == 404
        assert usage.prompt_tokens == 423

    async def test_usage_chunk_omitted_without_include_usage(self) -> None:
        """Without include_usage, no usage chunk is emitted even when the canonical
        stream carries usage (OpenAI stream_options.include_usage contract)."""
        events: list[CanonicalStreamEvent] = [
            MessageStart(id="msg_x", model="m"),
            ContentBlockStart(index=0, block=TextBlock(text="")),
            ContentBlockDelta(index=0, delta=TextDelta(text="hi")),
            ContentBlockStop(index=0),
            MessageDelta(
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=6, output_tokens=2),
            ),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        assert all(c.usage is None for c in chunks)
        assert chunks[-1].choices[0].finish_reason == "stop"

    async def test_message_delta_without_usage_emits_no_usage_chunk(self) -> None:
        events: list[CanonicalStreamEvent] = [
            MessageStart(id="msg_x", model="m"),
            ContentBlockStart(index=0, block=TextBlock(text="")),
            ContentBlockDelta(index=0, delta=TextDelta(text="hi")),
            ContentBlockStop(index=0),
            MessageDelta(stop_reason=StopReason.END_TURN),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        assert all(c.usage is None for c in chunks)

    async def test_include_usage_without_provider_usage_still_emits_chunk(self) -> None:
        """include_usage always produces the trailing usage chunk, zeros when the
        provider streamed no usage frame -- a client blocking on it must not hang."""
        events: list[CanonicalStreamEvent] = [
            MessageStart(id="msg_x", model="m"),
            ContentBlockStart(index=0, block=TextBlock(text="")),
            ContentBlockDelta(index=0, delta=TextDelta(text="hi")),
            ContentBlockStop(index=0),
            MessageDelta(stop_reason=StopReason.END_TURN),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x", include_usage=True
            )
        )
        usage_chunk = chunks[-1]
        assert usage_chunk.choices == []
        assert usage_chunk.usage is not None
        assert usage_chunk.usage.total_tokens == 0

    async def test_message_start_alone_emits_nothing(self) -> None:
        events: list[CanonicalStreamEvent] = [
            MessageStart(id="msg_x", model="m"),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        assert chunks == []

    async def test_second_text_block_does_not_re_emit_role(self) -> None:
        # Two consecutive text blocks share one role-emit chunk;
        # the second block's start yields nothing.
        events: list[CanonicalStreamEvent] = [
            ContentBlockStart(index=0, block=TextBlock(text="")),
            ContentBlockStop(index=0),
            ContentBlockStart(index=1, block=TextBlock(text="")),
            ContentBlockDelta(index=1, delta=TextDelta(text="ok")),
            MessageDelta(stop_reason=StopReason.END_TURN),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        role_chunks = [c for c in chunks if c.choices[0].delta.role == "assistant"]
        assert len(role_chunks) == 1

    async def test_message_delta_without_stop_reason_emits_stop(self) -> None:
        events: list[CanonicalStreamEvent] = [
            MessageDelta(stop_reason=None),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        assert chunks[-1].choices[0].finish_reason == "stop"

    async def test_unrecognized_content_block_is_silently_skipped(self) -> None:
        # Tool-result blocks do not appear in assistant responses; the chunker
        # drops them rather than emitting a malformed chunk.
        events: list[CanonicalStreamEvent] = [
            ContentBlockStart(
                index=0, block=ToolResultBlock(tool_use_id="t1", content=[TextBlock(text="r")])
            ),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        assert chunks == []

    async def test_unrecognized_content_block_delta_is_silently_skipped(self) -> None:
        # The mapper guards against a future canonical delta variant that
        # is not TextDelta or ToolUseDelta. Construct one ad-hoc to cover
        # the defensive ``return None`` branch.
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class _UnknownDelta:
            pass

        events: list[CanonicalStreamEvent] = [
            ContentBlockDelta(index=0, delta=_UnknownDelta()),  # type: ignore[arg-type]
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        assert chunks == []

    async def test_a_tool_delta_for_a_block_that_never_started_is_skipped(self) -> None:
        """The block index map is populated only by ContentBlockStart for a
        ToolUseBlock, and the lookup was a bare subscript, so a provider that
        emitted a delta for a block it never opened raised KeyError inside the
        stream generator and surfaced as a stream-level internal error."""
        events: list[CanonicalStreamEvent] = [
            MessageStart(id="msg_x", model="m"),
            ContentBlockDelta(index=7, delta=ToolUseDelta(partial_json='{"q":1}')),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        assert all(c.choices[0].delta.tool_calls is None for c in chunks if c.choices)

    async def test_tool_call_stream_emits_function_chunks(self) -> None:
        events: list[CanonicalStreamEvent] = [
            MessageStart(id="msg_x", model="m"),
            ContentBlockStart(index=0, block=ToolUseBlock(id="c1", name="search", input={})),
            ContentBlockDelta(index=0, delta=ToolUseDelta(partial_json='{"q":')),
            ContentBlockDelta(index=0, delta=ToolUseDelta(partial_json='"foo"}')),
            ContentBlockStop(index=0),
            MessageDelta(stop_reason=StopReason.TOOL_USE),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        # First: open the tool call with id/name and empty args
        first = chunks[0].choices[0].delta
        assert first.tool_calls is not None
        assert len(first.tool_calls) == 1
        opened = first.tool_calls[0]
        assert opened.index == 0
        assert opened.id == "c1"
        assert opened.type == "function"
        assert opened.function is not None
        assert opened.function.name == "search"
        assert opened.function.arguments == ""
        # Then two argument-fragment chunks
        for fragment_chunk, expected_args in (
            (chunks[1], '{"q":'),
            (chunks[2], '"foo"}'),
        ):
            tool_calls = fragment_chunk.choices[0].delta.tool_calls
            assert tool_calls is not None
            assert len(tool_calls) == 1
            assert tool_calls[0].index == 0
            assert tool_calls[0].id is None
            assert tool_calls[0].function is not None
            assert tool_calls[0].function.arguments == expected_args
        assert chunks[-1].choices[0].finish_reason == "tool_calls"

    async def test_text_then_tool_call_carries_consistent_indexing(self) -> None:
        events: list[CanonicalStreamEvent] = [
            MessageStart(id="msg_x", model="m"),
            ContentBlockStart(index=0, block=TextBlock(text="")),
            ContentBlockDelta(index=0, delta=TextDelta(text="thinking")),
            ContentBlockStop(index=0),
            ContentBlockStart(index=1, block=ToolUseBlock(id="c1", name="x", input={})),
            ContentBlockDelta(index=1, delta=ToolUseDelta(partial_json="{}")),
            ContentBlockStop(index=1),
            MessageDelta(stop_reason=StopReason.TOOL_USE),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        # role chunk, content chunk, tool-open chunk (index 0 in tool_calls list,
        # because it is the first tool call), arg chunk, finish chunk.
        assert chunks[0].choices[0].delta.role == "assistant"
        assert chunks[1].choices[0].delta.content == "thinking"
        tool_open_calls = chunks[2].choices[0].delta.tool_calls
        assert tool_open_calls is not None
        tool_open = tool_open_calls[0]
        assert tool_open.index == 0
        assert tool_open.id == "c1"
        arg_calls = chunks[3].choices[0].delta.tool_calls
        assert arg_calls is not None
        assert arg_calls[0].index == 0
        assert arg_calls[0].function is not None
        assert arg_calls[0].function.arguments == "{}"
        assert chunks[-1].choices[0].finish_reason == "tool_calls"

    async def test_content_block_stop_does_not_emit_chunk(self) -> None:
        events: list[CanonicalStreamEvent] = [
            MessageStart(id="msg_x", model="m"),
            ContentBlockStart(index=0, block=TextBlock(text="")),
            ContentBlockDelta(index=0, delta=TextDelta(text="x")),
            ContentBlockStop(index=0),
            MessageDelta(stop_reason=StopReason.END_TURN),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        # role + content + finish, three total. No stand-alone "stop" chunk.
        assert len(chunks) == 3

    @pytest.mark.parametrize(
        "stop_reason,expected",
        [
            (StopReason.END_TURN, "stop"),
            (StopReason.MAX_TOKENS, "length"),
            (StopReason.TOOL_USE, "tool_calls"),
        ],
    )
    async def test_finish_reason_mapping(self, stop_reason, expected) -> None:
        events: list[CanonicalStreamEvent] = [
            MessageStart(id="msg_x", model="m"),
            MessageDelta(stop_reason=stop_reason),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        assert chunks[-1].choices[0].finish_reason == expected


def test_canonical_request_with_minimal_payload_uses_request_helper() -> None:
    """Spot-check that the dataclass roundtrips for the simplest payload."""
    req = _translate({"model": "m", "messages": [{"role": "user", "content": "x"}]})
    assert isinstance(req, CanonicalChatRequest)
    assert isinstance(req.messages[0], CanonicalMessage)


def test_message_from_request_rejects_system_role_defensively() -> None:
    """The private message converter guards against being called for system role.

    ``completions_to_canonical_request`` filters system messages out
    before reaching ``_message_from_request``; the guard exists as
    defense-in-depth for any future direct caller.
    """
    from lilbee.server.chat_completions_api.models import CompletionsMessage
    from lilbee.server.chat_completions_api.translate import _message_from_request

    system_msg = CompletionsMessage(role="system", content="be terse")
    with pytest.raises(ValueError, match="system messages"):
        _message_from_request(system_msg)


class TestStreamCreatedIsConstant:
    async def test_every_chunk_of_one_completion_shares_created(self) -> None:
        """OpenAI holds created constant across a stream; it was recomputed per
        chunk, so one completion reported several creation times."""
        import time
        from unittest import mock

        from lilbee.server.chat_completions_api.translate import (
            canonical_stream_to_completions_chunks,
        )
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalUsage,
            ContentBlockDelta,
            MessageDelta,
            TextDelta,
        )

        async def _events():
            yield ContentBlockDelta(index=0, delta=TextDelta(text="a"))
            yield ContentBlockDelta(index=0, delta=TextDelta(text="b"))
            yield MessageDelta(
                stop_reason=None, usage=CanonicalUsage(input_tokens=1, output_tokens=1)
            )

        ticking = iter([1000.0, 1001.0, 1002.0, 1003.0, 1004.0, 1005.0])
        with mock.patch.object(time, "time", lambda: next(ticking)):
            chunks = [
                c
                async for c in canonical_stream_to_completions_chunks(
                    _events(), model="m", response_id="chatcmpl-x", include_usage=True
                )
            ]

        assert len(chunks) >= 3
        assert len({c.created for c in chunks}) == 1


class TestReasoningModePresentation:
    """``inline`` streams thinking as content so clients that ignore
    reasoning_content see motion; ``off`` falls back to the separate field
    for templates that think anyway."""

    def _resp(self, text: str, *thinking: str) -> CanonicalResponse:
        return CanonicalResponse(
            id="msg_abc",
            model="m",
            content=[*(ThinkingBlock(thinking=t) for t in thinking), TextBlock(text=text)],
            stop_reason=StopReason.END_TURN,
            usage=CanonicalUsage(input_tokens=0, output_tokens=0),
        )

    def test_inline_response_puts_the_thinking_in_content(self) -> None:
        body = canonical_to_completions_response(
            self._resp("Answer.", "weighing"),
            response_id=_RESPONSE_ID,
            mode=ReasoningMode.INLINE,
        )
        message = body.choices[0].message
        assert message.content == "weighing\n\nAnswer."
        assert message.reasoning_content is None

    def test_inline_response_with_only_thinking_keeps_the_thinking(self) -> None:
        body = canonical_to_completions_response(
            self._resp("", "all thought, no answer"),
            response_id=_RESPONSE_ID,
            mode=ReasoningMode.INLINE,
        )
        assert body.choices[0].message.content == "all thought, no answer"

    def test_inline_response_without_thinking_passes_the_answer_through(self) -> None:
        body = canonical_to_completions_response(
            self._resp("Just the answer."),
            response_id=_RESPONSE_ID,
            mode=ReasoningMode.INLINE,
        )
        message = body.choices[0].message
        assert message.content == "Just the answer."
        assert message.reasoning_content is None

    def test_off_response_still_reports_leaked_thinking_separately(self) -> None:
        # A template that ignores enable_thinking still thinks; presentation
        # falls back to the separate split so content stays clean.
        body = canonical_to_completions_response(
            self._resp("ok", "anyway"),
            response_id=_RESPONSE_ID,
            mode=ReasoningMode.OFF,
        )
        message = body.choices[0].message
        assert message.content == "ok"
        assert message.reasoning_content == "anyway"

    async def _inline_deltas(
        self, texts: list[str], thoughts: list[str] | None = None
    ) -> list[CompletionsStreamDelta]:
        events: list[CanonicalStreamEvent] = [MessageStart(id="msg_x", model="m")]
        index = 0
        if thoughts:
            events += [
                ContentBlockStart(index=0, block=ThinkingBlock(thinking="")),
                *[ContentBlockDelta(index=0, delta=ThinkingDelta(text=t)) for t in thoughts],
                ContentBlockStop(index=0),
            ]
            index = 1
        events += [
            ContentBlockStart(index=index, block=TextBlock(text="")),
            *[ContentBlockDelta(index=index, delta=TextDelta(text=t)) for t in texts],
            ContentBlockStop(index=index),
            MessageDelta(stop_reason=StopReason.END_TURN),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events),
                model="m",
                response_id="msg_x",
                mode=ReasoningMode.INLINE,
            )
        )
        return [c.choices[0].delta for c in chunks if c.choices]

    async def test_inline_stream_carries_the_thinking_as_content(self) -> None:
        deltas = await self._inline_deltas(["hi"], ["why"])
        content = "".join(d.content or "" for d in deltas)
        assert content == "whyhi"
        assert all(d.reasoning_content is None for d in deltas)

    async def test_inline_stream_keeps_thinking_deltas_in_arrival_order(self) -> None:
        deltas = await self._inline_deltas(["ok"], ["h", "m"])
        assert "".join(d.content or "" for d in deltas) == "hmok"

    async def test_inline_stream_with_only_thinking_delivers_it(self) -> None:
        # A stream cut mid-thought still delivers the thinking it carried.
        deltas = await self._inline_deltas([], ["partial thought"])
        content = "".join(d.content or "" for d in deltas)
        assert content == "partial thought"


class TestResponseFormatRequestField:
    @staticmethod
    def _canonical(**extra: Any) -> CanonicalChatRequest:
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], **extra}
        return completions_to_canonical_request(CompletionsRequest.model_validate(body))

    @pytest.mark.parametrize(
        "response_format",
        [
            {"type": "json_object"},
            {"type": "json_schema", "json_schema": {"name": "b", "schema": True}},
            {"type": "bogus"},
            {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
        ],
    )
    def test_the_field_reaches_the_canonical_request_unchanged(
        self, response_format: dict[str, Any]
    ) -> None:
        assert self._canonical(response_format=response_format).response_format == response_format

    def test_a_request_without_the_field_carries_none(self) -> None:
        assert self._canonical().response_format is None


class TestReasoningRequestField:
    """The ``reasoning`` request field selects the mode; foreign shapes are ignored."""

    def test_reasoning_off_sets_think_false(self) -> None:
        req = completions_to_canonical_request(
            CompletionsRequest.model_validate(
                {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
            ),
            mode=ReasoningMode.OFF,
        )
        assert req.think is False

    def test_default_mode_leaves_think_unset(self) -> None:
        req = _translate({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        assert req.think is None

    def test_reasoning_field_parses_mode_values(self) -> None:
        request = CompletionsRequest.model_validate(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning": "inline",
            }
        )
        assert request.reasoning is ReasoningMode.INLINE

    def test_object_shaped_reasoning_is_ignored(self) -> None:
        # OpenRouter-style clients send reasoning as an object; that is not
        # this field, and the request must keep working as before.
        request = CompletionsRequest.model_validate(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning": {"effort": "high"},
            }
        )
        assert request.reasoning is None

    def test_unknown_reasoning_string_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            CompletionsRequest.model_validate(
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning": "loud",
                }
            )


class TestThinkingPartsAndRole:
    """Two thinking parts join with no separator inline; a thinking-first stream has a role."""

    def test_inline_response_joins_two_thinking_parts_with_no_separator(self) -> None:
        resp = CanonicalResponse(
            id="msg_abc",
            model="m",
            content=[
                ThinkingBlock(thinking="a"),
                ThinkingBlock(thinking="b"),
                TextBlock(text="answer"),
            ],
            stop_reason=StopReason.END_TURN,
            usage=CanonicalUsage(input_tokens=0, output_tokens=0),
        )
        body = canonical_to_completions_response(
            resp, response_id=_RESPONSE_ID, mode=ReasoningMode.INLINE
        )
        assert body.choices[0].message.content == "ab\n\nanswer"

    async def test_a_stream_that_starts_with_thinking_opens_with_the_assistant_role(self) -> None:
        events: list[CanonicalStreamEvent] = [
            MessageStart(id="msg_x", model="m"),
            ContentBlockStart(index=0, block=ThinkingBlock(thinking="")),
            ContentBlockDelta(index=0, delta=ThinkingDelta(text="why")),
            ContentBlockStop(index=0),
            ContentBlockStart(index=1, block=TextBlock(text="")),
            ContentBlockDelta(index=1, delta=TextDelta(text="hi")),
            ContentBlockStop(index=1),
            MessageDelta(stop_reason=StopReason.END_TURN),
            MessageStop(),
        ]
        chunks = await _drain(
            canonical_stream_to_completions_chunks(
                _async_iter(events), model="m", response_id="msg_x"
            )
        )
        deltas = [c.choices[0].delta for c in chunks if c.choices]
        assert deltas[0].role == "assistant"
        assert deltas[0].reasoning_content is None
        assert [d.role for d in deltas if d.role is not None] == ["assistant"]
        assert [d.reasoning_content for d in deltas if d.reasoning_content] == ["why"]
        assert [d.content for d in deltas if d.content] == ["hi"]
