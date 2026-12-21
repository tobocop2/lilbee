"""The reasoning cap on the canonical chat surfaces."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from lilbee.retrieval.reasoning import CAP_CONTINUATION_PROMPT, CAP_NOTICE_TEMPLATE
from lilbee.server.chat_dispatch.canonical import (
    CanonicalChatRequest,
    CanonicalMessage,
    CanonicalResponse,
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
from lilbee.server.chat_dispatch.reasoning_cap import (
    cap_aware_chat,
    cap_aware_chat_stream,
    nudged_request,
)

_MODEL = "vendor/Model-GGUF/model-Q4.gguf"


def _request(**overrides) -> CanonicalChatRequest:
    body = {
        "model": _MODEL,
        "messages": [CanonicalMessage.from_string(role="user", text="hi")],
    }
    body.update(overrides)
    return CanonicalChatRequest(**body)


def _response(
    text: str,
    *,
    reasoning: tuple[str, ...] = (),
    tool_calls=(),
    output_tokens: int = 5,
    cached_input_tokens: int = 0,
) -> CanonicalResponse:
    content: list = [ThinkingBlock(thinking="".join(reasoning))] if reasoning else []
    if text:
        content.append(TextBlock(text=text))
    content.extend(tool_calls)
    return CanonicalResponse(
        id="x",
        model=_MODEL,
        content=content,
        stop_reason=StopReason.TOOL_USE if tool_calls else StopReason.END_TURN,
        usage=CanonicalUsage(
            input_tokens=10, output_tokens=output_tokens, cached_input_tokens=cached_input_tokens
        ),
    )


def _text_of(resp: CanonicalResponse) -> str:
    return "".join(b.text for b in resp.content if isinstance(b, TextBlock))


def _thinking_of(resp: CanonicalResponse) -> str:
    return "".join(b.thinking for b in resp.content if isinstance(b, ThinkingBlock))


async def _collect(events, req, *, cap_chars, budget_tokens=None):
    """Drain the cap wrapper over a canned first stream."""
    return [
        event
        async for event in cap_aware_chat_stream(
            events,
            req,
            canonical_model=_MODEL,
            cap_chars=cap_chars,
            budget_tokens=budget_tokens,
        )
    ]


def _stream_of(*texts):
    """An async canonical stream that emits one text block of *texts*."""

    async def _gen():
        yield MessageStart(id="m", model=_MODEL)
        yield ContentBlockStart(index=0, block=TextBlock(text=""))
        for text in texts:
            yield ContentBlockDelta(index=0, delta=TextDelta(text=text))
        yield ContentBlockStop(index=0)
        yield MessageDelta(
            stop_reason=StopReason.END_TURN, usage=CanonicalUsage(input_tokens=1, output_tokens=2)
        )
        yield MessageStop()

    return _gen()


def _think_stream(thoughts, *answer):
    """An async canonical stream of one thinking block, then an optional text block."""

    async def _gen():
        yield MessageStart(id="m", model=_MODEL)
        yield ContentBlockStart(index=0, block=ThinkingBlock(thinking=""))
        for thought in thoughts:
            yield ContentBlockDelta(index=0, delta=ThinkingDelta(text=thought))
        yield ContentBlockStop(index=0)
        if answer:
            yield ContentBlockStart(index=1, block=TextBlock(text=""))
            for text in answer:
                yield ContentBlockDelta(index=1, delta=TextDelta(text=text))
            yield ContentBlockStop(index=1)
        yield MessageDelta(
            stop_reason=StopReason.END_TURN, usage=CanonicalUsage(input_tokens=1, output_tokens=2)
        )
        yield MessageStop()

    return _gen()


def _thinking_deltas(events) -> str:
    return "".join(
        e.delta.text
        for e in events
        if isinstance(e, ContentBlockDelta) and isinstance(e.delta, ThinkingDelta)
    )


def _text_deltas(events) -> str:
    return "".join(
        e.delta.text
        for e in events
        if isinstance(e, ContentBlockDelta) and isinstance(e.delta, TextDelta)
    )


def _patched_dispatch(*responses):
    return patch(
        "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat",
        side_effect=list(responses),
    )


_JAPANESE_DELTA = "東京の人口は"
_ENGLISH_DELTA = "abcde"
# Each Japanese delta is 6 characters of 3 UTF-8 bytes: 18 tokens, so the second passes 30.
_JAPANESE_BUDGET = 30


class TestTokenBudget:
    """A per-request ``budget_tokens`` bounds reasoning by its estimated tokens, in any script."""

    @pytest.mark.asyncio
    async def test_japanese_reasoning_passes_a_thirty_token_budget_in_its_second_delta(self):
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_stream_of("forced"),
        ) as dispatch:
            events = await _collect(
                _think_stream([_JAPANESE_DELTA] * 5),
                _request(),
                cap_chars=0,
                budget_tokens=_JAPANESE_BUDGET,
            )
        dispatch.assert_called_once()
        assert _thinking_deltas(events).startswith(_JAPANESE_DELTA * 2)
        assert _JAPANESE_DELTA * 3 not in _thinking_deltas(events)

    @pytest.mark.asyncio
    async def test_english_reasoning_of_fifteen_characters_stays_under_ten_tokens(self):
        with patch("lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream") as dispatch:
            events = await _collect(
                _think_stream([_ENGLISH_DELTA] * 3, "answer"),
                _request(),
                cap_chars=0,
                budget_tokens=10,
            )
        dispatch.assert_not_called()
        assert _thinking_deltas(events) == _ENGLISH_DELTA * 3

    @pytest.mark.asyncio
    async def test_a_budget_fire_names_the_characters_spent_in_the_notice(self):
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_stream_of("forced"),
        ):
            events = await _collect(
                _think_stream([_JAPANESE_DELTA] * 5),
                _request(),
                cap_chars=0,
                budget_tokens=_JAPANESE_BUDGET,
            )
        spent = len(_JAPANESE_DELTA) * 2
        assert _thinking_deltas(events).endswith(CAP_NOTICE_TEMPLATE.format(chars=spent))

    @pytest.mark.asyncio
    async def test_a_smaller_char_cap_still_names_itself_in_the_notice(self):
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_stream_of("forced"),
        ):
            events = await _collect(
                _think_stream([_ENGLISH_DELTA] * 5), _request(), cap_chars=8, budget_tokens=1000
            )
        assert _thinking_deltas(events).endswith(CAP_NOTICE_TEMPLATE.format(chars=8))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("budget_tokens", [0, -1, None])
    async def test_no_positive_budget_and_no_cap_forwards_verbatim(self, budget_tokens):
        with patch("lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream") as dispatch:
            events = await _collect(
                _think_stream([_JAPANESE_DELTA] * 5, "answer"),
                _request(),
                cap_chars=0,
                budget_tokens=budget_tokens,
            )
        dispatch.assert_not_called()
        assert _thinking_deltas(events) == _JAPANESE_DELTA * 5

    def test_a_japanese_turn_over_the_budget_is_cut_to_the_budget(self):
        first = _response("", reasoning=(_JAPANESE_DELTA * 6,))
        with _patched_dispatch(first, _response("answer")):
            out = cap_aware_chat(
                _request(), canonical_model=_MODEL, cap_chars=0, budget_tokens=_JAPANESE_BUDGET
            )
        kept = (_JAPANESE_DELTA * 6)[:10]
        assert _thinking_of(out) == kept + CAP_NOTICE_TEMPLATE.format(chars=10)
        assert _text_of(out) == "answer"

    def test_an_english_turn_under_the_budget_passes_through(self):
        resp = _response("", reasoning=(_ENGLISH_DELTA * 3,))
        with _patched_dispatch(resp) as dispatch:
            out = cap_aware_chat(_request(), canonical_model=_MODEL, cap_chars=0, budget_tokens=10)
        assert out is resp
        assert dispatch.call_count == 1

    def test_the_smaller_of_the_char_cap_and_the_budget_cuts(self):
        first = _response("", reasoning=(_ENGLISH_DELTA * 20,))
        with _patched_dispatch(first, _response("answer")):
            out = cap_aware_chat(
                _request(), canonical_model=_MODEL, cap_chars=7, budget_tokens=1000
            )
        assert _thinking_of(out) == "abcdeab" + CAP_NOTICE_TEMPLATE.format(chars=7)

    @pytest.mark.parametrize("budget_tokens", [0, -1, None])
    def test_no_positive_budget_leaves_a_char_cap_alone(self, budget_tokens):
        first = _response("", reasoning=(_ENGLISH_DELTA * 20,))
        with _patched_dispatch(first, _response("answer")):
            out = cap_aware_chat(
                _request(), canonical_model=_MODEL, cap_chars=7, budget_tokens=budget_tokens
            )
        assert _thinking_of(out) == "abcdeab" + CAP_NOTICE_TEMPLATE.format(chars=7)


class TestNudgedRequest:
    def test_appends_the_continuation_prompt_and_keeps_tools(self):
        tools = [MagicMock()]
        req = _request(tools=tools, temperature=0.5)
        nudged = nudged_request(req)
        assert len(nudged.messages) == len(req.messages) + 1
        last = nudged.messages[-1]
        assert last.role == "user"
        assert last.content[0].text == CAP_CONTINUATION_PROMPT
        # A capped turn must still be able to call tools and keep its sampling.
        assert nudged.tools is tools
        assert nudged.temperature == 0.5


class TestCapAwareChatStream:
    """The streaming cap: stop the reasoning, then force an answer."""

    @pytest.mark.asyncio
    async def test_uncapped_stream_passes_through_untouched(self):
        req = _request()
        events = await _collect(_think_stream(["a"], "answer"), req, cap_chars=0)
        assert _thinking_deltas(events) == "a"
        assert _text_deltas(events) == "answer"
        assert isinstance(events[-1], MessageStop)

    @pytest.mark.asyncio
    async def test_capped_stream_reports_both_calls_usage(self):
        """Streaming must count the capped generation, like the non-streaming path.

        Pairs with ``test_re_issued_response_sums_both_calls_usage``: the same
        40 + 7 tokens over the streaming arm. Without this the client is billed
        for a reasoning chain it is never told about.
        """

        async def _first():
            yield MessageStart(id="m", model=_MODEL)
            yield ContentBlockStart(index=0, block=ThinkingBlock(thinking=""))
            # Providers that report usage as they go put it here; one that only
            # reports at the end has none to add, because the cap closes the
            # stream first.
            yield MessageDelta(usage=CanonicalUsage(input_tokens=3, output_tokens=40))
            yield ContentBlockDelta(index=0, delta=ThinkingDelta(text="x" * 100))

        def _continuation(*_a, **_k):
            async def _gen():
                yield MessageStart(id="m2", model=_MODEL)
                yield ContentBlockStart(index=0, block=TextBlock(text=""))
                yield ContentBlockDelta(index=0, delta=TextDelta(text="answer"))
                yield ContentBlockStop(index=0)
                yield MessageDelta(
                    stop_reason=StopReason.END_TURN,
                    usage=CanonicalUsage(input_tokens=1, output_tokens=7),
                )
                yield MessageStop()

            return _gen()

        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            side_effect=_continuation,
        ):
            events = await _collect(_first(), _request(), cap_chars=10)
        usage = [e.usage for e in events if isinstance(e, MessageDelta) and e.usage][-1]
        assert usage.output_tokens == 47
        assert usage.input_tokens == 4

    @pytest.mark.asyncio
    async def test_capped_stream_sums_both_calls_cached_tokens(self):
        """The streaming arm sums cache reuse like the non-streaming one."""

        async def _first():
            yield MessageStart(id="m", model=_MODEL)
            yield ContentBlockStart(index=0, block=ThinkingBlock(thinking=""))
            yield MessageDelta(
                usage=CanonicalUsage(input_tokens=30, output_tokens=40, cached_input_tokens=6)
            )
            yield ContentBlockDelta(index=0, delta=ThinkingDelta(text="x" * 100))

        def _continuation(*_a, **_k):
            async def _gen():
                yield MessageStart(id="m2", model=_MODEL)
                yield ContentBlockStart(index=0, block=TextBlock(text=""))
                yield ContentBlockDelta(index=0, delta=TextDelta(text="answer"))
                yield ContentBlockStop(index=0)
                yield MessageDelta(
                    stop_reason=StopReason.END_TURN,
                    usage=CanonicalUsage(input_tokens=20, output_tokens=7, cached_input_tokens=9),
                )
                yield MessageStop()

            return _gen()

        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            side_effect=_continuation,
        ):
            events = await _collect(_first(), _request(), cap_chars=10)
        usage = [e.usage for e in events if isinstance(e, MessageDelta) and e.usage][-1]
        assert usage.cached_input_tokens == 15

    @pytest.mark.asyncio
    async def test_reasoning_under_the_cap_is_not_interrupted(self):
        req = _request()
        with patch("lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream") as dispatch:
            events = await _collect(_think_stream(["ab"], "answer"), req, cap_chars=100)
        dispatch.assert_not_called()
        assert _thinking_deltas(events) == "ab"
        assert _text_deltas(events) == "answer"

    @pytest.mark.asyncio
    async def test_a_stream_cap_of_one_caps_two_chars_of_reasoning(self):
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_stream_of("ans"),
        ) as dispatch:
            await _collect(_think_stream(["ab"], "late"), _request(), cap_chars=1)
        assert dispatch.call_count == 1

    @pytest.mark.asyncio
    async def test_a_stream_with_reasoning_of_exactly_the_cap_is_not_capped(self):
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_stream_of("ans"),
        ) as dispatch:
            await _collect(_think_stream(["abc"], "x"), _request(), cap_chars=3)
        assert dispatch.call_count == 0

    @pytest.mark.asyncio
    async def test_cap_stops_the_reasoning_and_splices_the_answer(self):
        """The client sees the truncated reasoning, the notice, then a real answer."""
        req = _request()
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_stream_of("forced answer"),
        ) as dispatch:
            events = await _collect(
                _think_stream(["x" * 50, "y" * 50], "never"),
                req,
                cap_chars=10,
            )
        notice = CAP_NOTICE_TEMPLATE.format(chars=10)
        # The reasoning is cut off mid-block, so the rest of the first stream
        # (including its own answer) never arrives.
        assert "never" not in _text_deltas(events)
        assert _text_deltas(events) == "forced answer"
        # The notice lands inside the thinking block, so every reasoning mode
        # keeps it out of the answer.
        assert _thinking_deltas(events) == "x" * 50 + notice
        dispatch.assert_called_once()
        nudged = dispatch.call_args.args[0]
        assert nudged.messages[-1].content[0].text == CAP_CONTINUATION_PROMPT

    @pytest.mark.asyncio
    async def test_cap_closes_the_upstream_stream(self):
        """The point of the cap is to stop paying for the reasoning."""
        closed = False

        async def _endless():
            nonlocal closed
            try:
                yield ContentBlockStart(index=0, block=ThinkingBlock(thinking=""))
                while True:
                    yield ContentBlockDelta(index=0, delta=ThinkingDelta(text="z" * 20))
            finally:
                closed = True

        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_stream_of("done"),
        ):
            await _collect(_endless(), _request(), cap_chars=10)
        assert closed is True

    @pytest.mark.asyncio
    async def test_cap_tolerates_a_stream_that_cannot_be_closed(self):
        """A plain async iterator has no aclose; the cap must still fire."""

        class _Iterator:
            def __init__(self) -> None:
                self._events = [
                    ContentBlockStart(index=0, block=ThinkingBlock(thinking="")),
                    ContentBlockDelta(index=0, delta=ThinkingDelta(text="x" * 50)),
                ]

            def __aiter__(self):
                return self

            async def __anext__(self):
                if not self._events:
                    raise StopAsyncIteration
                return self._events.pop(0)

        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_stream_of("forced answer"),
        ):
            events = await _collect(_Iterator(), _request(), cap_chars=10)
        assert "forced answer" in _text_deltas(events)

    @pytest.mark.asyncio
    async def test_continuation_is_not_capped_again(self):
        """Re-capping the continuation would cut the forced answer off."""
        req = _request()
        continuation = _think_stream(["q" * 500], "late answer")
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=continuation,
        ) as dispatch:
            events = await _collect(_think_stream(["x" * 50]), req, cap_chars=10)
        assert dispatch.call_count == 1
        assert "late answer" in _text_deltas(events)

    @pytest.mark.asyncio
    async def test_tool_calls_survive_the_cap_wrapper(self):
        """The chat surfaces stream tool calls; the wrapper must not eat them."""

        async def _tool_stream():
            yield ContentBlockStart(index=0, block=ToolUseBlock(id="t1", name="search", input={}))
            yield ContentBlockDelta(index=0, delta=ToolUseDelta(partial_json='{"q":1}'))
            yield ContentBlockStop(index=0)
            yield MessageDelta(stop_reason=StopReason.TOOL_USE)
            yield MessageStop()

        events = await _collect(_tool_stream(), _request(), cap_chars=10)
        assert any(
            isinstance(e, ContentBlockDelta) and isinstance(e.delta, ToolUseDelta) for e in events
        )
        assert any(isinstance(e, ContentBlockStart) for e in events)

    @pytest.mark.asyncio
    async def test_continuation_blocks_do_not_reuse_a_first_stream_index(self):
        """Colliding indices would merge two blocks in the surface translators."""

        async def _continuation():
            yield MessageStart(id="m2", model=_MODEL)
            yield ContentBlockStart(index=0, block=TextBlock(text=""))
            yield ContentBlockDelta(index=0, delta=TextDelta(text="answer"))
            yield ContentBlockStop(index=0)
            yield MessageStop()

        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_continuation(),
        ):
            events = await _collect(_think_stream(["x" * 50]), _request(), cap_chars=10)
        indices = {e.index for e in events if isinstance(e, ContentBlockStart)}
        assert indices == {0, 1}
        # The continuation's own prelude must not restart the message.
        assert sum(isinstance(e, MessageStart) for e in events) == 1

    @pytest.mark.asyncio
    async def test_the_answer_text_does_not_count_toward_the_cap(self):
        """Only the thinking block is counted; a long answer needs no continuation."""
        req = _request()
        with patch("lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream") as dispatch:
            events = await _collect(_think_stream(["ab"], "y" * 100), req, cap_chars=10)
        dispatch.assert_not_called()
        assert _text_deltas(events) == "y" * 100

    @pytest.mark.asyncio
    async def test_the_cap_counts_reasoning_across_deltas(self):
        """The cap fires on the delta that crosses it, before the block closes."""
        req = _request()
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_stream_of("forced"),
        ) as dispatch:
            events = await _collect(
                _think_stream(["abcd", "efgh", "ijkl", "mnop"]), req, cap_chars=10
            )
        dispatch.assert_called_once()
        assert _thinking_deltas(events).startswith("abcdefghijkl")
        assert "mnop" not in _thinking_deltas(events)


class TestCapAwareChat:
    """The non-streaming cap: force an answer when reasoning produced none."""

    def _dispatch(self, *responses):
        return patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat",
            side_effect=list(responses),
        )

    def test_uncapped_response_passes_through(self):
        resp = _response("", reasoning=("x" * 100,))
        with self._dispatch(resp) as dispatch:
            out = cap_aware_chat(_request(), canonical_model=_MODEL, cap_chars=0)
        assert out is resp
        assert dispatch.call_count == 1

    def test_reasoning_under_the_cap_passes_through(self):
        resp = _response("answer", reasoning=("ab",))
        with self._dispatch(resp):
            out = cap_aware_chat(_request(), canonical_model=_MODEL, cap_chars=100)
        assert out is resp

    def test_a_whole_reply_with_reasoning_of_exactly_the_cap_is_kept(self):
        resp = _response("", reasoning=("abc",))
        with self._dispatch(resp) as dispatch:
            cap_aware_chat(_request(), canonical_model=_MODEL, cap_chars=3)
        assert dispatch.call_count == 1

    def test_long_reasoning_with_an_answer_is_kept(self):
        """The cap exists to get an answer; this turn already has one."""
        resp = _response("answer", reasoning=("x" * 100,))
        with self._dispatch(resp) as dispatch:
            out = cap_aware_chat(_request(), canonical_model=_MODEL, cap_chars=10)
        assert dispatch.call_count == 1
        assert out is resp

    def test_long_reasoning_with_a_tool_call_is_kept(self):
        resp = _response(
            "",
            reasoning=("x" * 100,),
            tool_calls=(ToolUseBlock(id="t1", name="search", input={}),),
        )
        with self._dispatch(resp) as dispatch:
            out = cap_aware_chat(_request(), canonical_model=_MODEL, cap_chars=10)
        assert dispatch.call_count == 1
        assert out is resp

    def test_reasoning_only_response_is_re_issued_with_the_nudge(self):
        first = _response("", reasoning=("x" * 100,))
        second = _response("forced answer", output_tokens=7)
        with self._dispatch(first, second) as dispatch:
            out = cap_aware_chat(_request(), canonical_model=_MODEL, cap_chars=10)
        assert dispatch.call_count == 2
        nudged = dispatch.call_args_list[1].args[0]
        assert nudged.messages[-1].content[0].text == CAP_CONTINUATION_PROMPT
        assert _text_of(out) == "forced answer"
        assert _thinking_of(out).endswith(CAP_NOTICE_TEMPLATE.format(chars=10))

    def test_re_issued_response_truncates_the_reasoning_to_the_cap(self):
        first = _response("", reasoning=("x" * 100,))
        with self._dispatch(first, _response("answer")):
            out = cap_aware_chat(_request(), canonical_model=_MODEL, cap_chars=10)
        assert "x" * 100 not in _thinking_of(out)
        assert _thinking_of(out).startswith("x" * 10)

    def test_re_issued_response_truncates_across_parts_in_order(self):
        first = _response("", reasoning=("abcdef", "ghijkl"))
        with self._dispatch(first, _response("answer")):
            out = cap_aware_chat(_request(), canonical_model=_MODEL, cap_chars=8)
        assert _thinking_of(out) == "abcdefgh" + CAP_NOTICE_TEMPLATE.format(chars=8)

    def test_re_issued_response_sums_both_calls_usage(self):
        """The caller paid for the capped turn too; the count must say so."""
        first = _response("", reasoning=("x" * 100,), output_tokens=40)
        second = _response("answer", output_tokens=7)
        with self._dispatch(first, second):
            out = cap_aware_chat(_request(), canonical_model=_MODEL, cap_chars=10)
        assert out.usage.output_tokens == 47

    def test_re_issued_response_sums_both_calls_cached_tokens(self):
        """Both turns read the same cached prefix, so both counts are reported."""
        first = _response("", reasoning=("x" * 100,), cached_input_tokens=6)
        second = _response("answer", cached_input_tokens=9)
        with self._dispatch(first, second):
            out = cap_aware_chat(_request(), canonical_model=_MODEL, cap_chars=10)
        assert out.usage.cached_input_tokens == 15

    def test_continuation_tool_calls_are_kept(self):
        first = _response("", reasoning=("x" * 100,))
        second = _response("", tool_calls=(ToolUseBlock(id="t1", name="search", input={}),))
        with self._dispatch(first, second):
            out = cap_aware_chat(_request(), canonical_model=_MODEL, cap_chars=10)
        assert any(isinstance(b, ToolUseBlock) for b in out.content)
        assert out.stop_reason is StopReason.TOOL_USE


def _two_part_response(first: str, second: str, *, reasoning_tokens: int = 0) -> CanonicalResponse:
    """A reasoning-only response whose reasoning is two thinking blocks."""
    return CanonicalResponse(
        id="x",
        model=_MODEL,
        content=[ThinkingBlock(thinking=first), ThinkingBlock(thinking=second)],
        stop_reason=StopReason.END_TURN,
        usage=CanonicalUsage(input_tokens=10, output_tokens=5, reasoning_tokens=reasoning_tokens),
    )


class TestCapBoundaries:
    """The stop of the capped block, the cut across parts, and the summed reasoning tokens."""

    @pytest.mark.asyncio
    async def test_the_capped_block_is_stopped_right_after_the_notice(self):
        async def _first():
            yield MessageStart(id="m", model=_MODEL)
            yield ContentBlockStart(index=0, block=TextBlock(text=""))
            yield ContentBlockDelta(index=0, delta=TextDelta(text="lead-in"))
            yield ContentBlockStop(index=0)
            yield ContentBlockStart(index=1, block=ThinkingBlock(thinking=""))
            yield ContentBlockDelta(index=1, delta=ThinkingDelta(text="x" * 50))

        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_stream_of("forced answer"),
        ):
            events = await _collect(_first(), _request(), cap_chars=10)
        notice = ContentBlockDelta(
            index=1, delta=ThinkingDelta(text=CAP_NOTICE_TEMPLATE.format(chars=10))
        )
        at = events.index(notice)
        assert events[at + 1] == ContentBlockStop(index=1)
        assert events[at + 2] == ContentBlockStart(index=2, block=TextBlock(text=""))

    def test_a_cut_through_several_thinking_parts_spends_the_room_each_part_uses(self):
        first = _two_part_response("abc", "def")
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat",
            side_effect=[first, _response("answer")],
        ):
            out = cap_aware_chat(_request(), canonical_model=_MODEL, cap_chars=4)
        assert _thinking_of(out) == "abcd" + CAP_NOTICE_TEMPLATE.format(chars=4)

    def test_the_reasoning_tokens_of_both_calls_are_summed(self):
        import dataclasses

        first = _two_part_response("x" * 100, "", reasoning_tokens=3)
        second = dataclasses.replace(
            _response("answer"),
            usage=CanonicalUsage(input_tokens=1, output_tokens=2, reasoning_tokens=4),
        )
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat",
            side_effect=[first, second],
        ):
            out = cap_aware_chat(_request(), canonical_model=_MODEL, cap_chars=10)
        assert out.usage.reasoning_tokens == 7

    @pytest.mark.asyncio
    async def test_the_streamed_reasoning_tokens_of_both_calls_are_summed(self):
        async def _first():
            yield MessageStart(id="m", model=_MODEL)
            yield ContentBlockStart(index=0, block=ThinkingBlock(thinking=""))
            yield MessageDelta(
                usage=CanonicalUsage(input_tokens=3, output_tokens=40, reasoning_tokens=3)
            )
            yield ContentBlockDelta(index=0, delta=ThinkingDelta(text="x" * 100))

        async def _continuation():
            yield MessageStart(id="m2", model=_MODEL)
            yield MessageDelta(
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=1, output_tokens=7, reasoning_tokens=4),
            )
            yield MessageStop()

        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_continuation(),
        ):
            events = await _collect(_first(), _request(), cap_chars=10)
        usage = [e.usage for e in events if isinstance(e, MessageDelta) and e.usage][-1]
        assert usage.reasoning_tokens == 7
