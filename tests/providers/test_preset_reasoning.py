"""A preset chat keeps the server-extracted reasoning, driven by the recorded engine replies.

The liter-llm library is replaced by the scripted stand-in the backend tests use, so the
real library is not exercised here. The reasoning and answer text come from the recordings.
"""

from __future__ import annotations

import json
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
from lilbee.providers.base import (
    FinishReason,
    ReasoningDelta,
    StreamFinish,
    TokenUsage,
    ToolCallDelta,
)
from lilbee.providers.model_ref import parse_model_ref
from lilbee.providers.roles import WorkerRole
from lilbee.providers.sdk_backend import CompletionRequest, StreamChunk
from lilbee.providers.sdk_llm_provider import SdkLLMProvider
from tests import _fake_sdk as fakes

_ENGINES = Path(__file__).resolve().parents[1] / "conformance" / "fixtures" / "engines"
_RECORDINGS = ("llama.cpp-cpu", "mistralrs-cpu")
_PROMPT = "Think it through, then answer: what is 17 plus 25?"
_MESSAGES = [{"role": "user", "content": _PROMPT}]
_MODEL = "ollama/qwen3:0.6b"
_SLICE = 37


def _find_message(name: str) -> dict[str, Any]:
    data = json.loads((_ENGINES / f"{name}.json").read_text(encoding="utf-8"))
    found = [
        json.loads(ex["body"])["choices"][0]["message"]
        for ex in _walk(data)
        if ex.get("path") == "/v1/chat/completions"
        and _PROMPT in json.dumps(ex.get("request"))
        and ex.get("status") == 200
    ]
    assert found, name
    return found[0]


def _walk(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        if "body" in node and "request" in node:
            yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


def _slices(text: str) -> list[str]:
    return [text[i : i + _SLICE] for i in range(0, len(text), _SLICE)]


def _provider() -> SdkLLMProvider:
    return SdkLLMProvider(LiterLlmBackend())


def _streamed_items() -> list[Any]:
    """The items of a streamed preset chat, with the finish marker left out."""
    return [
        item
        for item in _provider().chat(_MESSAGES, stream=True, model=_MODEL)
        if isinstance(item, (str, ReasoningDelta))
    ]


def _streamed() -> str:
    """The text pieces of a streamed preset chat, joined; reasoning is not text."""
    return "".join(item for item in _streamed_items() if isinstance(item, str))


def _streamed_reasoning() -> str:
    return "".join(item.text for item in _streamed_items() if isinstance(item, ReasoningDelta))


@pytest.mark.parametrize("name", _RECORDINGS)
class TestPresetKeepsReasoning:
    def test_recording_carries_reasoning_and_answer(self, name: str) -> None:
        message = _find_message(name)
        assert message["reasoning_content"].strip()
        assert message["content"].strip()

    def test_non_stream_chat_keeps_the_reasoning_as_a_part(self, name: str) -> None:
        message = _find_message(name)
        fake = fakes.FakeSdk()
        fake.chat_result = fakes.text_response(
            message["content"], reasoning=message["reasoning_content"]
        )
        with fakes.installed(fake):
            result = _provider().chat(_MESSAGES, model=_MODEL)
        assert result.reasoning == (message["reasoning_content"].strip(),)
        assert result.text == message["content"].lstrip()

    def test_stream_chat_yields_the_reasoning_as_deltas(self, name: str) -> None:
        message = _find_message(name)
        fake = fakes.FakeSdk()
        fake.stream_chunks = [
            *(fakes.chunk(reasoning=piece) for piece in _slices(message["reasoning_content"])),
            *(fakes.chunk(piece) for piece in _slices(message["content"])),
            fakes.chunk(finish="stop"),
        ]
        with fakes.installed(fake):
            items = _streamed_items()
        assert items[0] == ReasoningDelta(_slices(message["reasoning_content"])[0])
        assert _streamed_reasoning_of(items) == message["reasoning_content"]
        assert "".join(i for i in items if isinstance(i, str)) == message["content"].lstrip()

    def test_stream_that_ends_inside_reasoning_has_reasoning_and_no_text(self, name: str) -> None:
        message = _find_message(name)
        fake = fakes.FakeSdk()
        fake.stream_chunks = [
            fakes.chunk(reasoning=message["reasoning_content"]),
            fakes.chunk(finish="length"),
        ]
        with fakes.installed(fake):
            assert _streamed_reasoning() == message["reasoning_content"]
            assert _streamed() == ""


def _streamed_reasoning_of(items: list[Any]) -> str:
    return "".join(item.text for item in items if isinstance(item, ReasoningDelta))


def test_stream_cut_off_inside_reasoning_has_no_answer_text() -> None:
    fake = fakes.FakeSdk()
    fake.stream_chunks = [fakes.chunk(reasoning="partial")]
    with fakes.installed(fake):
        assert _streamed_reasoning() == "partial"
        assert _streamed() == ""


def test_non_chat_role_drops_the_reasoning() -> None:
    fake = fakes.FakeSdk()
    fake.chat_result = fakes.text_response("page text", reasoning="thinking")
    fake.stream_chunks = [fakes.chunk(reasoning="thinking"), fakes.chunk("page", finish="stop")]
    with fakes.installed(fake):
        provider = _provider()
        assert provider.chat(_MESSAGES, model=_MODEL, role=WorkerRole.VISION).text == "page text"
        streamed = provider.chat(_MESSAGES, stream=True, model=_MODEL, role=WorkerRole.VISION)
        assert "".join(i for i in streamed if isinstance(i, str)) == "page"


def test_the_engine_reasoning_token_count_reaches_the_usage() -> None:
    fake = fakes.FakeSdk()
    fake.chat_result = fakes.text_response(
        "Pong.", usage=fakes.Usage(prompt_tokens=4, completion_tokens=20, reasoning_tokens=15)
    )
    with fakes.installed(fake):
        result = _provider().chat(_MESSAGES, model=_MODEL)
    assert result.usage.reasoning_tokens == 15
    assert result.usage.completion_tokens == 20


def test_reply_without_reasoning_is_unchanged() -> None:
    fake = fakes.FakeSdk()
    fake.chat_result = fakes.text_response("Pong.")
    fake.stream_chunks = [fakes.chunk("Po"), fakes.chunk("ng.", finish="stop")]
    with fakes.installed(fake):
        assert _provider().chat(_MESSAGES, model=_MODEL).text == "Pong."
        assert _streamed() == "Pong."


def test_non_chat_role_returns_literal_think_tags_untouched() -> None:
    page = "<think>a table</think>cell text"
    fake = fakes.FakeSdk()
    fake.chat_result = fakes.text_response(page)
    fake.stream_chunks = [fakes.chunk(page[:9]), fakes.chunk(page[9:], finish="stop")]
    with fakes.installed(fake):
        provider = _provider()
        result = provider.chat(_MESSAGES, model=_MODEL, role=WorkerRole.VISION)
        assert (result.text, result.reasoning) == (page, ())
        streamed = provider.chat(_MESSAGES, stream=True, model=_MODEL, role=WorkerRole.VISION)
        assert list(i for i in streamed if isinstance(i, (str, ReasoningDelta))) == [
            page[:9],
            page[9:],
        ]


def test_the_blank_line_after_the_engine_reasoning_is_dropped_from_the_answer() -> None:
    fake = fakes.FakeSdk()
    fake.chat_result = fakes.text_response("\n\nAnswer", reasoning="plan")
    fake.stream_chunks = [
        fakes.chunk(reasoning="plan"),
        fakes.chunk("\n\n"),
        fakes.chunk("Answer", finish="stop"),
    ]
    with fakes.installed(fake):
        assert _provider().chat(_MESSAGES, model=_MODEL).text == "Answer"
        assert _streamed() == "Answer"


def test_reasoning_parts_lose_their_outer_whitespace() -> None:
    fake = fakes.FakeSdk()
    fake.chat_result = fakes.text_response("<think>\n plan \n</think>\nAnswer", reasoning="\nown\n")
    with fakes.installed(fake):
        result = _provider().chat(_MESSAGES, model=_MODEL)
    assert result.reasoning == ("own", "plan")
    assert result.text == "Answer"


def test_a_last_chunk_with_text_a_tool_call_and_finish_keeps_the_tool_call() -> None:
    fake = fakes.FakeSdk()
    fake.stream_chunks = [
        fakes.chunk(
            "Hi",
            finish="tool_calls",
            tool_calls=[fakes.tool_call_delta(0, call_id="c1", name="lookup", arguments="{}")],
        )
    ]
    with fakes.installed(fake):
        items = list(_provider().chat(_MESSAGES, stream=True, model=_MODEL))
    assert [i for i in items if isinstance(i, ToolCallDelta)] == [
        ToolCallDelta(index=0, id="c1", name="lookup", arguments_delta="{}")
    ]
    assert items[0] == "Hi"
    assert items[-1] == StreamFinish(reason=FinishReason.TOOL_CALLS)


def test_a_non_chat_reply_with_no_message_has_empty_text() -> None:
    fake = fakes.FakeSdk()
    fake.chat_result = types.SimpleNamespace(
        model="fake-model",
        choices=[types.SimpleNamespace(message=None, finish_reason=fakes.finish_member("stop"))],
        usage=None,
    )
    with fakes.installed(fake):
        result = _provider().chat(_MESSAGES, model=_MODEL, role=WorkerRole.VISION)
    assert result.text == ""


def test_a_non_chat_stream_chunk_with_null_content_has_empty_content() -> None:
    fake = fakes.FakeSdk()
    fake.stream_chunks = [fakes.chunk(None, finish="stop")]
    request = CompletionRequest(
        ref=parse_model_ref(_MODEL),
        messages=_MESSAGES,
        api_base="http://127.0.0.1:11434",
        role=WorkerRole.VISION,
    )
    with fakes.installed(fake):
        chunks = list(LiterLlmBackend().complete_stream(request))
    assert chunks == [StreamChunk(content="", finish_reason="stop")]


def _usage_without_reasoning_detail() -> fakes.Usage:
    usage = fakes.Usage(prompt_tokens=4, completion_tokens=20, reasoning_tokens=0)
    usage.completion_tokens_details = types.SimpleNamespace(reasoning_tokens=None)
    return usage


@pytest.mark.parametrize(
    "usage",
    [
        fakes.Usage(prompt_tokens=4, completion_tokens=20),
        _usage_without_reasoning_detail(),
    ],
    ids=["no-details", "details-without-count"],
)
def test_a_reply_that_reports_no_reasoning_count_has_zero_reasoning_tokens(usage) -> None:
    fake = fakes.FakeSdk()
    fake.chat_result = fakes.text_response("Pong.", usage=usage)
    with fakes.installed(fake):
        result = _provider().chat(_MESSAGES, model=_MODEL)
    assert result.usage == TokenUsage(prompt_tokens=4, completion_tokens=20, reasoning_tokens=0)
