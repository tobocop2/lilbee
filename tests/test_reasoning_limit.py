"""Tests for the reasoning limit, its watch and the cut for engines without a budget."""

import logging
import threading

import httpx
import pytest

from lilbee.core.config import cfg
from lilbee.providers.base import (
    ChatResult,
    FinishReason,
    NoAnswerError,
    ProviderError,
    ProviderErrorKind,
    ReasoningDelta,
    TokenUsage,
    ToolCall,
    ToolCallDelta,
    reply_of,
)
from lilbee.providers.reasoning_limit import (
    BUDGET_MESSAGE,
    REASONING_CEILING_TOKENS,
    STOP_THINKING_PROMPT,
    EngineLimitWatch,
    LimitPart,
    ReasoningLimit,
    cut_reasoning,
    engine_cut,
    reasoning_limit,
    recut_result,
    refuse_reasoning,
    refused_result,
    strip_reasoning,
)

_LOGGER = "lilbee.providers.reasoning_limit"


@pytest.fixture(autouse=True)
def limit_settings():
    snapshot = cfg.model_copy()
    cfg.max_reasoning_tokens = None
    cfg.max_reasoning_seconds = 900
    yield
    cfg.max_reasoning_tokens = snapshot.max_reasoning_tokens
    cfg.max_reasoning_seconds = snapshot.max_reasoning_seconds


class TestReasoningLimit:
    @pytest.mark.parametrize(
        ("ctx", "prompt", "max_tokens", "setting", "request_value", "want"),
        [
            (4096, 500, None, None, None, (2601, LimitPart.ROOM, 900)),
            (262144, 500, None, None, None, (REASONING_CEILING_TOKENS, LimitPart.CEILING, 900)),
            (65536, 500, 2000, None, None, (1500, LimitPart.ROOM, 900)),
            (65536, 500, None, 100, None, (100, LimitPart.SETTING, 0)),
            (65536, 500, None, None, 2000, (2000, LimitPart.REQUEST, 0)),
            (65536, 500, None, 100, 2000, (100, LimitPart.SETTING, 0)),
            (262144, 500, None, 80000, None, (80000, LimitPart.SETTING, 0)),
            (4096, 500, None, 30000, None, (2601, LimitPart.ROOM, 0)),
            (65536, 500, None, 0, None, (63884, LimitPart.ROOM, 0)),
            (65536, 500, None, 0, 5000, (5000, LimitPart.REQUEST, 0)),
            (1000, 2000, None, None, None, (0, LimitPart.ROOM, 900)),
            (None, 0, None, None, None, (REASONING_CEILING_TOKENS, LimitPart.CEILING, 900)),
            (None, 0, 400, None, None, (300, LimitPart.ROOM, 900)),
            (None, 0, -1, 0, None, (None, LimitPart.ROOM, 0)),
            (65536, 500, None, None, 0, (63884, LimitPart.ROOM, 900)),
        ],
    )
    def test_the_limit_is_the_smallest_bound(
        self, ctx, prompt, max_tokens, setting, request_value, want
    ):
        cfg.max_reasoning_tokens = setting
        limit = reasoning_limit(
            ctx=ctx, prompt_tokens=prompt, max_tokens=max_tokens, request=request_value
        )
        assert (limit.tokens, limit.part, limit.seconds) == want

    def test_the_time_setting_is_the_deadline(self):
        cfg.max_reasoning_seconds = 7
        limit = reasoning_limit(ctx=4096, prompt_tokens=0, max_tokens=None, request=None)
        assert limit.seconds == 7


def test_the_engine_cut_is_the_budget_message_at_the_end():
    assert engine_cut("thought" + BUDGET_MESSAGE + "\n")
    assert not engine_cut(BUDGET_MESSAGE + " and more thought")


class _Watched:
    def __init__(self, limit: ReasoningLimit, fail: bool = False) -> None:
        self.ended: list[str] = []
        self.done = threading.Event()
        self.fail = fail
        self.watch = EngineLimitWatch(limit, "org/model", self.end)

    def end(self, completion_id: str) -> None:
        self.ended.append(completion_id)
        self.done.set()
        if self.fail:
            raise httpx.ConnectError("gone")


class TestEngineLimitWatch:
    def test_a_cut_by_the_engine_warns_once_with_the_part(self, caplog):
        watched = _Watched(ReasoningLimit(12, LimitPart.ROOM))
        with caplog.at_level(logging.WARNING, _LOGGER):
            watched.watch.reasoning("think" + BUDGET_MESSAGE, None)
            watched.watch.answered()
            watched.watch.answered()
        assert caplog.messages == ["Reasoning of org/model stopped at the room limit of 12 tokens."]

    def test_a_turn_within_the_limit_writes_nothing(self, caplog):
        watched = _Watched(ReasoningLimit(12, LimitPart.ROOM))
        with caplog.at_level(logging.WARNING, _LOGGER):
            watched.watch.reasoning("short", None)
            watched.watch.answered()
        assert caplog.messages == []

    def test_the_time_limit_ends_the_thinking_once(self, caplog):
        watched = _Watched(ReasoningLimit(12, LimitPart.ROOM, seconds=0.01))
        assert watched.watch.needs_completion_id
        with caplog.at_level(logging.WARNING, _LOGGER):
            watched.watch.reasoning("a", "cmpl-9")
            assert watched.done.wait(5)
            assert not watched.watch.needs_completion_id
            watched.watch.reasoning(BUDGET_MESSAGE, "cmpl-9")
            watched.watch.answered()
        assert watched.ended == ["cmpl-9"]
        assert caplog.messages == [
            "Reasoning of org/model stopped by the time limit of 0.01 seconds."
        ]

    def test_an_answer_stops_the_clock(self):
        watched = _Watched(ReasoningLimit(12, LimitPart.ROOM, seconds=60))
        watched.watch.reasoning("a", "cmpl-9")
        watched.watch.answered()
        watched.watch._expire("cmpl-9")
        assert watched.ended == []

    def test_no_clock_starts_without_a_completion_id(self):
        watched = _Watched(ReasoningLimit(12, LimitPart.ROOM, seconds=60))
        watched.watch.reasoning("a", None)
        assert watched.watch.needs_completion_id
        watched.watch.close()

    def test_a_failed_end_request_is_reported(self, caplog):
        watched = _Watched(ReasoningLimit(12, LimitPart.ROOM, seconds=60), fail=True)
        with caplog.at_level(logging.WARNING, _LOGGER):
            watched.watch._expire("cmpl-9")
        assert caplog.messages[-1] == "Could not end the reasoning of org/model: gone"


class _Stream:
    def __init__(self, items) -> None:
        self._items = iter(items)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._items)

    def close(self) -> None:
        self.closed = True


_NO_ANSWER = r"^org/model gave no answer\. Use another model\.$"
_NO_ANSWER_AT_LIMIT = (
    "org/model gave no answer .* another model, or set a higher max_reasoning_tokens"
)
_PARTS = [
    (LimitPart.SETTING, _NO_ANSWER_AT_LIMIT),
    (LimitPart.CEILING, _NO_ANSWER_AT_LIMIT),
    (LimitPart.ROOM, _NO_ANSWER),
    (LimitPart.REQUEST, _NO_ANSWER),
]
_ROOM = LimitPart.ROOM
_WIDE = ReasoningLimit(None, _ROOM)


def _cut(items, limit, second=("answer",), second_limit=_WIDE):
    prompts: list[str] = []
    stream = _Stream(second)

    def _resend(prompt: str):
        prompts.append(prompt)
        return stream

    first = _Stream(items)
    out = list(
        cut_reasoning(
            first,
            limit=lambda: limit,
            resend=_resend,
            resend_limit=lambda _prompt: second_limit,
            model="org/model",
        )
    )
    return out, prompts, first, stream


class TestCutReasoning:
    def test_reasoning_within_the_limit_passes_through(self):
        items = [ReasoningDelta("abc"), "answer", ReasoningDelta("x" * 900)]
        out, prompts, first, _ = _cut(items, ReasoningLimit(1, LimitPart.ROOM))
        assert (out, prompts, first.closed) == (items, [], True)

    def test_a_tool_call_ends_the_watch(self):
        call = ToolCallDelta(index=0, id=None, name=None, arguments_delta=None)
        items = [ReasoningDelta("abc"), call, ReasoningDelta("x" * 90)]
        out, prompts, _, _ = _cut(items, ReasoningLimit(2, LimitPart.ROOM))
        assert (out, prompts) == (items, [])

    def test_passing_the_limit_closes_and_asks_again_with_the_thinking(self, caplog):
        items = [ReasoningDelta("abcdef"), ReasoningDelta("ghijkl"), "never"]
        with caplog.at_level(logging.WARNING, _LOGGER):
            out, prompts, first, second = _cut(items, ReasoningLimit(3, LimitPart.SETTING))
        assert out == [
            ReasoningDelta("abcdef"),
            ReasoningDelta("ghijkl"),
            ReasoningDelta("\n[reasoning stopped at 3 tokens, asking for a direct answer]\n"),
            "answer",
        ]
        assert prompts[0].startswith(STOP_THINKING_PROMPT)
        assert "<quote>\nabcdefghi\n</quote>" in prompts[0]
        assert first.closed and second.closed
        assert caplog.messages == [
            "Reasoning of org/model stopped at the setting limit of 3 tokens."
        ]

    def test_a_second_stream_with_nothing_to_close_is_read_whole(self):
        out = list(
            cut_reasoning(
                iter([ReasoningDelta("abcdefghijkl")]),
                limit=lambda: ReasoningLimit(3, LimitPart.ROOM),
                resend=lambda _prompt: iter(["answer"]),
                resend_limit=lambda _prompt: _WIDE,
                model="org/model",
            )
        )
        assert out[-1] == "answer"

    def test_a_passed_deadline_stops_the_reasoning(self):
        items = [ReasoningDelta("a"), ReasoningDelta("b")]
        out, prompts, _, _ = _cut(items, ReasoningLimit(None, LimitPart.ROOM, seconds=-1))
        assert out[1] == ReasoningDelta(
            "\n[reasoning stopped after -1 seconds, asking for a direct answer]\n"
        )
        assert "<quote>\na\n</quote>" in prompts[0]

    def test_the_second_call_counts_from_zero_under_its_own_limit(self):
        items = [ReasoningDelta("x" * 30)]
        second = [ReasoningDelta("abcdef"), "answer"]
        out, *_ = _cut(items, ReasoningLimit(3, LimitPart.ROOM), second, ReasoningLimit(3, _ROOM))
        assert out[-2:] == second

    def test_a_second_call_past_its_limit_is_closed_and_raises(self, caplog):
        second = [ReasoningDelta("abcdef"), ReasoningDelta("ghijkl"), "never"]
        stream = _Stream(second)
        prompts: list[str] = []

        def _limit(prompt: str) -> ReasoningLimit:
            prompts.append(prompt)
            return ReasoningLimit(3, LimitPart.SETTING)

        out: list[object] = []
        calls = cut_reasoning(
            _Stream([ReasoningDelta("x" * 30)]),
            limit=lambda: ReasoningLimit(3, LimitPart.ROOM),
            resend=lambda _prompt: stream,
            resend_limit=_limit,
            model="org/model",
        )
        with (
            caplog.at_level(logging.WARNING, _LOGGER),
            pytest.raises(NoAnswerError, match=_NO_ANSWER) as caught,
        ):
            out.extend(calls)
        assert caught.value.kind is ProviderErrorKind.BAD_REQUEST
        assert out[-2:] == second[:2]
        assert stream.closed
        assert prompts[0].startswith(STOP_THINKING_PROMPT)
        assert caplog.messages[-1] == (
            "Reasoning of org/model stopped at the setting limit of 3 tokens."
        )

    def test_blank_text_is_no_answer_from_the_second_call(self):
        second = ["\n\n", ReasoningDelta("abcdefghijkl")]
        with pytest.raises(ProviderError, match=_NO_ANSWER):
            _cut(
                [ReasoningDelta("x" * 30)],
                ReasoningLimit(3, _ROOM),
                second,
                ReasoningLimit(3, _ROOM),
            )

    @pytest.mark.parametrize(
        "answer", ["a", ToolCallDelta(index=0, id=None, name=None, arguments_delta=None)]
    )
    def test_reasoning_after_the_second_answer_is_not_limited(self, answer):
        second = [answer, ReasoningDelta("x" * 90)]
        out, *_ = _cut(
            [ReasoningDelta("x" * 30)], ReasoningLimit(3, _ROOM), second, ReasoningLimit(3, _ROOM)
        )
        assert out[-2:] == second

    @pytest.mark.parametrize(("part", "message"), _PARTS)
    def test_the_message_names_the_setting_only_for_a_stop_at_the_reasoning_limit(
        self, part, message
    ):
        second = [ReasoningDelta("abcdefghijkl")]
        with pytest.raises(NoAnswerError, match=message):
            _cut(
                [ReasoningDelta("x" * 30)], ReasoningLimit(3, part), second, ReasoningLimit(3, part)
            )

    def test_a_stop_at_the_time_limit_does_not_name_the_setting(self):
        limit = ReasoningLimit(None, _ROOM, seconds=-1)
        with pytest.raises(NoAnswerError, match=_NO_ANSWER):
            _cut([ReasoningDelta("a")], limit, [ReasoningDelta("b")], limit)

    def test_an_empty_text_item_does_not_end_the_count(self):
        items = ["", ReasoningDelta("x" * 30)]
        out, prompts, _, _ = _cut(items, ReasoningLimit(3, _ROOM))
        assert (len(prompts), out[-1]) == (1, "answer")

    def test_no_bound_never_stops(self):
        items = [ReasoningDelta("x" * 9000), "answer"]
        out, prompts, _, _ = _cut(items, ReasoningLimit(None, LimitPart.ROOM))
        assert (out, prompts) == (items, [])


def _result(text="", reasoning=("abcdefghijkl",), tool_calls=(), usage=None) -> ChatResult:
    return ChatResult(
        text=text,
        tool_calls=tool_calls,
        finish_reason=FinishReason.STOP,
        reasoning=reasoning,
        usage=usage or TokenUsage(),
    )


class TestReplyOf:
    def test_an_error_with_no_reply_reaches_an_internal_call(self):
        def _call() -> ChatResult:
            raise NoAnswerError("no reply")

        with pytest.raises(NoAnswerError, match="no reply"):
            reply_of(_call, internal=True)


class TestRecutResult:
    def _recut(self, result, limit):
        prompts: list[str] = []

        def _resend(prompt: str) -> ChatResult:
            prompts.append(prompt)
            return _result("done", ("again",), usage=TokenUsage(5, 6, 1))

        out = recut_result(result, limit=lambda: limit, resend=_resend, model="org/model")
        return out, prompts

    @pytest.mark.parametrize(
        "result",
        [
            _result("answer"),
            _result(reasoning=()),
            _result(tool_calls=(ToolCall(id="c", name="f", arguments="{}"),)),
        ],
        ids=["answered", "no-reasoning", "tool-call"],
    )
    def test_a_turn_with_an_outcome_is_kept(self, result):
        out, prompts = self._recut(result, ReasoningLimit(1, LimitPart.ROOM))
        assert (out, prompts) == (result, [])

    @pytest.mark.parametrize("tokens", [None, 100])
    def test_reasoning_within_the_limit_is_kept(self, tokens):
        result = _result()
        out, prompts = self._recut(result, ReasoningLimit(tokens, LimitPart.ROOM))
        assert (out, prompts) == (result, [])

    @pytest.mark.parametrize("second", [_result(reasoning=()), _result("\n")])
    def test_a_second_turn_without_an_answer_raises(self, second):
        with pytest.raises(NoAnswerError, match=_NO_ANSWER) as caught:
            recut_result(
                _result(),
                limit=lambda: ReasoningLimit(3, _ROOM),
                resend=lambda _prompt: second,
                model="org/model",
            )
        reply = caught.value.result
        assert reply is not None
        assert reply.text == second.text
        assert reply.reasoning[0].startswith("abcdefghi\n[reasoning stopped")

    @pytest.mark.parametrize(("part", "message"), _PARTS)
    def test_the_message_names_the_setting_only_for_a_stop_at_the_reasoning_limit(
        self, part, message
    ):
        with pytest.raises(NoAnswerError, match=message):
            recut_result(
                _result(),
                limit=lambda: ReasoningLimit(3, part),
                resend=lambda _prompt: _result(reasoning=()),
                model="org/model",
            )

    def test_a_second_turn_that_calls_a_tool_is_kept(self):
        call = ToolCall(id="c", name="f", arguments="{}")
        out = recut_result(
            _result(),
            limit=lambda: ReasoningLimit(3, _ROOM),
            resend=lambda _prompt: _result(reasoning=(), tool_calls=(call,)),
            model="org/model",
        )
        assert out.tool_calls == (call,)

    def test_a_turn_that_only_reasoned_past_the_limit_is_asked_again(self):
        out, prompts = self._recut(
            _result(usage=TokenUsage(1, 2, 0)), ReasoningLimit(3, LimitPart.CEILING)
        )
        assert out.text == "done"
        assert out.reasoning == (
            "abcdefghi\n[reasoning stopped at 3 tokens, asking for a direct answer]\n",
            "again",
        )
        assert out.usage == TokenUsage(6, 8, 1)
        assert "<quote>\nabcdefghi\n</quote>" in prompts[0]


def _refuse(items):
    prompts: list[str] = []
    first = _Stream(items)

    def _resend(prompt: str):
        prompts.append(prompt)
        return _Stream([ReasoningDelta("again"), "answer"])

    out = list(
        refuse_reasoning(
            first, resend=_resend, resend_limit=lambda _prompt: _WIDE, model="org/model"
        )
    )
    return out, prompts, first


class TestRefuseReasoning:
    def test_reasoning_before_the_answer_closes_and_asks_again(self, caplog):
        with caplog.at_level(logging.WARNING, _LOGGER):
            out, prompts, first = _refuse(["\n", ReasoningDelta("t"), "never"])
        assert out == ["\n", "answer"]
        assert prompts == [STOP_THINKING_PROMPT]
        assert first.closed
        assert caplog.messages == [
            "org/model reasoned with thinking off; asking again for a direct answer."
        ]

    @pytest.mark.parametrize(
        "answer", ["a", ToolCallDelta(index=0, id=None, name=None, arguments_delta=None)]
    )
    def test_reasoning_after_the_answer_is_dropped(self, answer):
        out, prompts, _ = _refuse([answer, ReasoningDelta("t"), "b"])
        assert (out, prompts) == ([answer, "b"], [])

    def test_a_second_call_past_its_limit_shows_no_reasoning_and_raises(self):
        second = _Stream([ReasoningDelta("abcdef"), ReasoningDelta("ghijkl"), "never"])
        out: list[object] = []
        calls = refuse_reasoning(
            _Stream([ReasoningDelta("t")]),
            resend=lambda _prompt: second,
            resend_limit=lambda _prompt: ReasoningLimit(3, _ROOM),
            model="org/model",
        )
        with pytest.raises(ProviderError, match=_NO_ANSWER):
            out.extend(calls)
        assert out == []
        assert second.closed

    def test_the_second_limit_is_read_for_the_prompt_that_is_sent(self):
        asked: list[str] = []

        def _limit(prompt: str) -> ReasoningLimit:
            asked.append(prompt)
            return _WIDE

        list(
            refuse_reasoning(
                _Stream([ReasoningDelta("t")]),
                resend=lambda _prompt: _Stream([ReasoningDelta("u"), "answer"]),
                resend_limit=_limit,
                model="org/model",
            )
        )
        assert asked == [STOP_THINKING_PROMPT]

    def test_stripping_keeps_everything_else_and_closes(self):
        stream = _Stream([ReasoningDelta("t"), "a"])
        assert list(strip_reasoning(stream)) == ["a"]
        assert stream.closed


class TestRefusedResult:
    def _refused(self, result, second=None):
        return refused_result(result, resend=lambda _prompt: second, model="org/model")

    def test_a_turn_without_reasoning_is_kept(self):
        result = _result(text="a", reasoning=())
        assert self._refused(result) is result

    @pytest.mark.parametrize(
        "result",
        [_result(text="a"), _result(tool_calls=(ToolCall(id="1", name="f", arguments="{}"),))],
    )
    def test_an_answered_turn_loses_its_reasoning(self, result):
        kept = self._refused(result)
        assert (kept.text, kept.tool_calls, kept.reasoning) == (result.text, result.tool_calls, ())

    def test_a_second_turn_without_an_answer_raises(self):
        with pytest.raises(NoAnswerError, match=_NO_ANSWER) as caught:
            self._refused(_result(), _result(reasoning=("more",)))
        assert caught.value.result is not None
        assert caught.value.result.reasoning == ()

    def test_a_turn_that_only_reasoned_is_asked_again_and_counts_both(self):
        first = _result(usage=TokenUsage(prompt_tokens=1, completion_tokens=2))
        second = _result(text="a", usage=TokenUsage(prompt_tokens=3, completion_tokens=4))
        out = self._refused(first, second)
        assert (out.text, out.reasoning) == ("a", ())
        assert (out.usage.prompt_tokens, out.usage.completion_tokens) == (4, 6)

    def test_a_deadline_not_yet_passed_does_not_stop(self):
        items = [ReasoningDelta("a"), ReasoningDelta("b"), "answer"]
        out, prompts, _, _ = _cut(items, ReasoningLimit(None, LimitPart.ROOM, seconds=60))
        assert (out, prompts) == (items, [])
