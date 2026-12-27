"""Tests for the classification of a chat stream into reasoning and answer tokens."""

from unittest.mock import MagicMock

from lilbee.providers.base import ChatResult, FinishReason, ReasoningDelta
from lilbee.retrieval.reasoning import (
    REASONING_EXHAUSTED_NOTICE,
    StreamToken,
    answer_text,
    stream_chat_tokens,
)


def _think(text: str) -> ReasoningDelta:
    return ReasoningDelta(text)


def _tokens(items: object, *, show: bool) -> list[StreamToken]:
    provider = MagicMock()
    provider.chat.return_value = items
    return list(
        stream_chat_tokens(
            provider, [{"role": "user", "content": "q"}], options=None, show_reasoning=show
        )
    )


def _result(text: str, *reasoning: str) -> ChatResult:
    return ChatResult(
        text=text, tool_calls=(), finish_reason=FinishReason.STOP, reasoning=tuple(reasoning)
    )


class TestStreamChatTokens:
    def test_answer_and_reasoning_keep_their_order(self):
        items = iter(["before", _think("thinking"), "after"])
        assert _tokens(items, show=True) == [
            StreamToken("before", is_reasoning=False),
            StreamToken("thinking", is_reasoning=True),
            StreamToken("after", is_reasoning=False),
        ]

    def test_hidden_reasoning_is_not_yielded(self):
        assert _tokens(iter([_think("plan"), "answer"]), show=False) == [
            StreamToken("answer", is_reasoning=False)
        ]

    def test_empty_and_other_frames_are_dropped(self):
        items = iter(["", _think(""), object(), "a"])
        assert _tokens(items, show=True) == [StreamToken("a", is_reasoning=False)]

    def test_a_run_that_only_reasoned_closes_with_the_notice(self):
        assert _tokens(iter([_think("forever")]), show=False) == [
            StreamToken(REASONING_EXHAUSTED_NOTICE, is_reasoning=False)
        ]

    def test_an_empty_run_has_no_notice(self):
        assert _tokens(iter([]), show=True) == []

    def test_the_call_names_no_model_and_passes_the_options(self):
        provider = MagicMock()
        provider.chat.return_value = iter(["a"])
        messages = [{"role": "user", "content": "q"}]
        list(
            stream_chat_tokens(
                provider, messages, options={"temperature": 0.1}, show_reasoning=True
            )
        )
        provider.chat.assert_called_once_with(
            messages, stream=True, options={"temperature": 0.1}, cancel=None
        )

    def test_empty_options_go_as_none(self):
        provider = MagicMock()
        provider.chat.return_value = iter(["a"])
        list(stream_chat_tokens(provider, [], options={}, show_reasoning=True))
        provider.chat.assert_called_once_with([], stream=True, options=None, cancel=None)

    def test_closing_the_consumer_closes_the_stream(self):
        closed = []

        def _stream():
            try:
                yield "first"
                yield "second"
            finally:
                closed.append(True)

        provider = MagicMock()
        provider.chat.return_value = _stream()
        tokens = stream_chat_tokens(provider, [], options=None, show_reasoning=True)
        next(tokens)
        tokens.close()
        assert closed == [True]


class TestAnswerText:
    def test_hidden_reasoning_leaves_the_answer_alone(self):
        assert answer_text(_result("answer", "plan"), show_reasoning=False) == "answer"

    def test_shown_reasoning_comes_first_as_plain_text(self):
        out = answer_text(_result("answer", "first", "second"), show_reasoning=True)
        assert out == "first\n\nsecond\n\nanswer"
        assert "<think>" not in out

    def test_shown_reasoning_with_no_answer_is_the_reasoning(self):
        assert answer_text(_result("", "only plan"), show_reasoning=True) == "only plan"

    def test_no_reasoning_is_the_answer(self):
        assert answer_text(_result("answer"), show_reasoning=True) == "answer"
