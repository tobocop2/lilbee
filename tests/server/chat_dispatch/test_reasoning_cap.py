"""The reasoning cap on the canonical chat surfaces."""

from __future__ import annotations

import dataclasses
from unittest.mock import MagicMock, patch

import pytest

from lilbee.app.services import set_services
from lilbee.core.config import cfg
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


@pytest.fixture(autouse=True)
def _services():
    """Active services whose engine gives no token count, so the fallback rule decides."""
    from tests.conftest import make_mock_services

    set_services(make_mock_services())
    yield
    set_services(None)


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
    reasoning_tokens: int = 0,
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
            input_tokens=10,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            reasoning_tokens=reasoning_tokens,
        ),
    )


def _text_of(resp: CanonicalResponse) -> str:
    return "".join(b.text for b in resp.content if isinstance(b, TextBlock))


def _thinking_of(resp: CanonicalResponse) -> str:
    return "".join(b.thinking for b in resp.content if isinstance(b, ThinkingBlock))


async def _collect(events, req, *, budget):
    """Drain the cap wrapper over a canned first stream, with *budget* tokens of reasoning."""
    req = dataclasses.replace(req, reasoning_budget_tokens=budget)
    return [event async for event in cap_aware_chat_stream(events, req, canonical_model=_MODEL)]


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
    async def test_uncapped_stream_passes_through_untouched(self, monkeypatch):
        monkeypatch.setattr(cfg, "max_reasoning_tokens", 0)
        req = _request()
        with patch("lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream") as dispatch:
            events = await _collect(_think_stream(["a" * 3000], "answer"), req, budget=None)
        dispatch.assert_not_called()
        assert _thinking_deltas(events) == "a" * 3000
        assert _text_deltas(events) == "answer"
        assert isinstance(events[-1], MessageStop)

    @pytest.mark.asyncio
    async def test_the_setting_caps_a_request_that_carries_no_budget(self, monkeypatch):
        monkeypatch.setattr(cfg, "max_reasoning_tokens", 10)
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_stream_of("forced"),
        ) as dispatch:
            events = await _collect(_think_stream(["x" * 50], "never"), _request(), budget=None)
        dispatch.assert_called_once()
        assert _thinking_deltas(events) == "x" * 50 + CAP_NOTICE_TEMPLATE.format(tokens=10)

    @pytest.mark.asyncio
    async def test_a_request_budget_above_the_setting_does_not_loosen_it(self, monkeypatch):
        monkeypatch.setattr(cfg, "max_reasoning_tokens", 10)
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_stream_of("forced"),
        ) as dispatch:
            await _collect(_think_stream(["x" * 50], "never"), _request(), budget=1_000_000)
        dispatch.assert_called_once()

    @pytest.mark.asyncio
    async def test_a_request_budget_below_the_setting_tightens_it(self, monkeypatch):
        monkeypatch.setattr(cfg, "max_reasoning_tokens", 1_000_000)
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream",
            return_value=_stream_of("forced"),
        ) as dispatch:
            events = await _collect(_think_stream(["x" * 50], "never"), _request(), budget=10)
        dispatch.assert_called_once()
        assert CAP_NOTICE_TEMPLATE.format(tokens=10) in _thinking_deltas(events)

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
            events = await _collect(_first(), _request(), budget=10)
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
            events = await _collect(_first(), _request(), budget=10)
        usage = [e.usage for e in events if isinstance(e, MessageDelta) and e.usage][-1]
        assert usage.cached_input_tokens == 15

    @pytest.mark.asyncio
    async def test_reasoning_under_the_cap_is_not_interrupted(self):
        req = _request()
        with patch("lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream") as dispatch:
            events = await _collect(_think_stream(["ab"], "answer"), req, budget=100)
        dispatch.assert_not_called()
        assert _thinking_deltas(events) == "ab"
        assert _text_deltas(events) == "answer"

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
                budget=10,
            )
        notice = CAP_NOTICE_TEMPLATE.format(tokens=10)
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
            await _collect(_endless(), _request(), budget=10)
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
            events = await _collect(_Iterator(), _request(), budget=10)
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
            events = await _collect(_think_stream(["x" * 50]), req, budget=10)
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

        events = await _collect(_tool_stream(), _request(), budget=10)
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
            events = await _collect(_think_stream(["x" * 50]), _request(), budget=10)
        indices = {e.index for e in events if isinstance(e, ContentBlockStart)}
        assert indices == {0, 1}
        # The continuation's own prelude must not restart the message.
        assert sum(isinstance(e, MessageStart) for e in events) == 1

    @pytest.mark.asyncio
    async def test_the_answer_text_does_not_count_toward_the_cap(self):
        """Only the thinking block is counted; a long answer needs no continuation."""
        req = _request()
        with patch("lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat_stream") as dispatch:
            events = await _collect(_think_stream(["ab"], "y" * 100), req, budget=10)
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
                _think_stream(["abcdef", "ghijkl", "mnopqr", "stuvwx"]), req, budget=5
            )
        dispatch.assert_called_once()
        # Each delta is two tokens: the third passes five, the fourth never arrives.
        assert _thinking_deltas(events).startswith("abcdefghijklmnopqr")
        assert "stuvwx" not in _thinking_deltas(events)


class TestCapAwareChat:
    """The non-streaming cap: force an answer when reasoning produced none."""

    def _dispatch(self, *responses):
        return patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat",
            side_effect=list(responses),
        )

    def test_uncapped_response_passes_through(self, monkeypatch):
        monkeypatch.setattr(cfg, "max_reasoning_tokens", 0)
        resp = _response("", reasoning=("x" * 3000,))
        with self._dispatch(resp) as dispatch:
            out = cap_aware_chat(_request(), canonical_model=_MODEL)
        assert out is resp
        assert dispatch.call_count == 1

    def test_reasoning_under_the_cap_passes_through(self):
        resp = _response("answer", reasoning=("ab",))
        with self._dispatch(resp):
            out = cap_aware_chat(_request(reasoning_budget_tokens=100), canonical_model=_MODEL)
        assert out is resp

    def test_long_reasoning_with_an_answer_is_kept(self):
        """The cap exists to get an answer; this turn already has one."""
        resp = _response("answer", reasoning=("x" * 100,))
        with self._dispatch(resp) as dispatch:
            out = cap_aware_chat(_request(reasoning_budget_tokens=10), canonical_model=_MODEL)
        assert dispatch.call_count == 1
        assert out is resp

    def test_long_reasoning_with_a_tool_call_is_kept(self):
        resp = _response(
            "",
            reasoning=("x" * 100,),
            tool_calls=(ToolUseBlock(id="t1", name="search", input={}),),
        )
        with self._dispatch(resp) as dispatch:
            out = cap_aware_chat(_request(reasoning_budget_tokens=10), canonical_model=_MODEL)
        assert dispatch.call_count == 1
        assert out is resp

    def test_reasoning_only_response_is_re_issued_with_the_nudge(self):
        first = _response("", reasoning=("x" * 100,))
        second = _response("forced answer", output_tokens=7)
        with self._dispatch(first, second) as dispatch:
            out = cap_aware_chat(_request(reasoning_budget_tokens=10), canonical_model=_MODEL)
        assert dispatch.call_count == 2
        nudged = dispatch.call_args_list[1].args[0]
        assert nudged.messages[-1].content[0].text == CAP_CONTINUATION_PROMPT
        assert _text_of(out) == "forced answer"
        assert _thinking_of(out).endswith(CAP_NOTICE_TEMPLATE.format(tokens=10))

    def test_the_engine_reported_reasoning_tokens_decide_the_re_issue(self):
        """The text is 34 tokens by the fallback rule; the engine says 5, under the budget."""
        resp = _response("", reasoning=("x" * 100,), reasoning_tokens=5)
        with self._dispatch(resp) as dispatch:
            out = cap_aware_chat(_request(reasoning_budget_tokens=10), canonical_model=_MODEL)
        assert dispatch.call_count == 1
        assert out is resp

    def test_engine_reported_reasoning_tokens_over_the_budget_re_issue(self):
        first = _response("", reasoning=("x" * 100,), reasoning_tokens=50)
        with self._dispatch(first, _response("answer")) as dispatch:
            out = cap_aware_chat(_request(reasoning_budget_tokens=10), canonical_model=_MODEL)
        assert dispatch.call_count == 2
        assert _text_of(out) == "answer"

    def test_re_issued_response_truncates_the_reasoning_to_the_cap(self):
        first = _response("", reasoning=("x" * 100,))
        with self._dispatch(first, _response("answer")):
            out = cap_aware_chat(_request(reasoning_budget_tokens=10), canonical_model=_MODEL)
        # Ten tokens by the shared rule are thirty bytes.
        assert _thinking_of(out) == "x" * 30 + CAP_NOTICE_TEMPLATE.format(tokens=10)

    def test_re_issued_response_truncates_across_parts_in_order(self):
        first = _response("", reasoning=("abcdef", "ghijkl"))
        with self._dispatch(first, _response("answer")):
            out = cap_aware_chat(_request(reasoning_budget_tokens=3), canonical_model=_MODEL)
        assert _thinking_of(out) == "abcdefghi" + CAP_NOTICE_TEMPLATE.format(tokens=3)

    def test_re_issued_response_sums_both_calls_usage(self):
        """The caller paid for the capped turn too; the count must say so."""
        first = _response("", reasoning=("x" * 100,), output_tokens=40)
        second = _response("answer", output_tokens=7)
        with self._dispatch(first, second):
            out = cap_aware_chat(_request(reasoning_budget_tokens=10), canonical_model=_MODEL)
        assert out.usage.output_tokens == 47

    def test_re_issued_response_sums_both_calls_cached_tokens(self):
        """Both turns read the same cached prefix, so both counts are reported."""
        first = _response("", reasoning=("x" * 100,), cached_input_tokens=6)
        second = _response("answer", cached_input_tokens=9)
        with self._dispatch(first, second):
            out = cap_aware_chat(_request(reasoning_budget_tokens=10), canonical_model=_MODEL)
        assert out.usage.cached_input_tokens == 15

    def test_continuation_tool_calls_are_kept(self):
        first = _response("", reasoning=("x" * 100,))
        second = _response("", tool_calls=(ToolUseBlock(id="t1", name="search", input={}),))
        with self._dispatch(first, second):
            out = cap_aware_chat(_request(reasoning_budget_tokens=10), canonical_model=_MODEL)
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
            events = await _collect(_first(), _request(), budget=10)
        notice = ContentBlockDelta(
            index=1, delta=ThinkingDelta(text=CAP_NOTICE_TEMPLATE.format(tokens=10))
        )
        at = events.index(notice)
        assert events[at + 1] == ContentBlockStop(index=1)
        assert events[at + 2] == ContentBlockStart(index=2, block=TextBlock(text=""))

    def test_a_cut_through_several_thinking_parts_spends_the_room_each_part_uses(self):
        first = _two_part_response("abc", "defghi")
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat",
            side_effect=[first, _response("answer")],
        ):
            out = cap_aware_chat(_request(reasoning_budget_tokens=2), canonical_model=_MODEL)
        assert _thinking_of(out) == "abcdef" + CAP_NOTICE_TEMPLATE.format(tokens=2)

    def test_the_reasoning_tokens_of_both_calls_are_summed(self):
        import dataclasses

        first = _two_part_response("x" * 100, "", reasoning_tokens=30)
        second = dataclasses.replace(
            _response("answer"),
            usage=CanonicalUsage(input_tokens=1, output_tokens=2, reasoning_tokens=4),
        )
        with patch(
            "lilbee.server.chat_dispatch.reasoning_cap.dispatch_chat",
            side_effect=[first, second],
        ):
            out = cap_aware_chat(_request(reasoning_budget_tokens=10), canonical_model=_MODEL)
        assert out.usage.reasoning_tokens == 34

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
            events = await _collect(_first(), _request(), budget=10)
        usage = [e.usage for e in events if isinstance(e, MessageDelta) and e.usage][-1]
        assert usage.reasoning_tokens == 7
