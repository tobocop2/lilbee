"""Tests for the reasoning stream filter and the cap-aware chat orchestrator."""

from unittest.mock import MagicMock

import pytest

from lilbee.core.config import cfg
from lilbee.providers.base import ChatResult, FinishReason, ReasoningDelta
from lilbee.retrieval.reasoning import (
    CAP_CONTINUATION_PROMPT,
    REASONING_EXHAUSTED_NOTICE,
    CapNotice,
    StreamToken,
    answer_text,
    effective_reasoning_cap,
    filter_reasoning,
    stream_chat_with_cap,
)

_NO_CAP = 1_000_000


def _think(text: str) -> ReasoningDelta:
    return ReasoningDelta(text)


def _collect(
    items: list[object],
    *,
    show: bool,
    cap_chars: int = _NO_CAP,
) -> list[StreamToken]:
    return list(filter_reasoning(iter(items), show=show, cap_chars=cap_chars))


def _text(tokens: list[StreamToken], *, reasoning: bool) -> str:
    return "".join(t.content for t in tokens if t.is_reasoning is reasoning)


class TestFilterReasoningShowFalse:
    def test_clean_text_passes_through(self):
        result = _collect(["Hello ", "world"], show=False)
        assert len(result) == 2
        assert all(not st.is_reasoning for st in result)
        assert _text(result, reasoning=False) == "Hello world"

    def test_hidden_reasoning_is_not_yielded(self):
        result = _collect([_think("reasoning"), "answer"], show=False)
        assert result == [StreamToken(content="answer", is_reasoning=False)]

    def test_empty_text_item_is_dropped(self):
        assert _collect(["", "a"], show=False) == [StreamToken(content="a", is_reasoning=False)]

    def test_frames_that_are_not_text_or_reasoning_are_ignored(self):
        assert _collect([object(), {"usage": 3}, "b"], show=False) == [
            StreamToken(content="b", is_reasoning=False)
        ]

    def test_no_items(self):
        assert _collect([], show=False) == []


class TestFilterReasoningShowTrue:
    def test_clean_text_not_reasoning(self):
        result = _collect(["Hello"], show=True)
        assert result == [StreamToken(content="Hello", is_reasoning=False)]

    def test_reasoning_delta_yielded_as_reasoning(self):
        result = _collect([_think("deep "), _think("thought"), "answer"], show=True)
        assert _text(result, reasoning=True) == "deep thought"
        assert _text(result, reasoning=False) == "answer"

    def test_an_empty_reasoning_delta_is_dropped(self):
        assert _collect([_think(""), "a"], show=True) == [
            StreamToken(content="a", is_reasoning=False)
        ]

    def test_arrival_order_is_kept(self):
        result = _collect(["before", _think("thinking"), "after"], show=True)
        assert [(t.content, t.is_reasoning) for t in result] == [
            ("before", False),
            ("thinking", True),
            ("after", False),
        ]


class TestReasoningCap:
    def test_cap_fires_on_long_reasoning(self):
        """on_cap is invoked when reasoning exceeds cap_chars."""
        fired = [False]

        def _on_cap() -> None:
            fired[0] = True

        items = [_think("x" * 1500), "answer"]
        list(filter_reasoning(iter(items), show=True, cap_chars=1024, on_cap=_on_cap))
        assert fired[0]

    def test_cap_yields_no_response_after_fire(self):
        """When the cap fires, iteration stops; later items don't reach the consumer."""
        items = [_think("x" * 1500), "answer"]
        result = list(filter_reasoning(iter(items), show=True, cap_chars=1024, on_cap=lambda: None))
        assert "answer" not in _text(result, reasoning=False)

    def test_no_cap_when_zero(self):
        """cap_chars=0 disables the cap entirely; on_cap never fires."""
        fired = [False]

        def _on_cap() -> None:
            fired[0] = True

        items = [_think("x" * 5000), "answer"]
        list(filter_reasoning(iter(items), show=False, cap_chars=0, on_cap=_on_cap))
        assert fired == [False]

    def test_on_cap_optional(self):
        """Cap firing without an on_cap callback still terminates cleanly."""
        items = [_think("x" * 1500), "answer"]
        result = list(filter_reasoning(iter(items), show=False, cap_chars=512))
        assert _text(result, reasoning=False) == ""

    def test_hidden_reasoning_counts_toward_the_cap(self):
        fired = [False]
        items = [_think("x")] * 2000
        list(
            filter_reasoning(
                iter(items), show=False, cap_chars=512, on_cap=lambda: fired.__setitem__(0, True)
            )
        )
        assert fired[0]

    def test_on_progress_fires_during_reasoning(self):
        """on_progress receives running reasoning-chars counts as reasoning arrives."""
        progress: list[int] = []
        items = [_think("x" * 100) for _ in range(10)] + ["answer"]
        list(
            filter_reasoning(
                iter(items), show=False, cap_chars=_NO_CAP, on_progress=progress.append
            )
        )
        assert progress
        assert progress == sorted(progress)
        assert progress[-1] >= 1000

    def test_on_progress_reports_a_short_tail_at_the_end(self):
        progress: list[int] = []
        list(
            filter_reasoning(
                iter([_think("x" * 300), _think("y" * 10)]),
                show=False,
                cap_chars=_NO_CAP,
                on_progress=progress.append,
            )
        )
        assert progress[-1] == 310

    def test_on_progress_optional(self):
        """Stream completes cleanly when on_progress is omitted."""
        result = _collect([_think("x" * 400), "answer"], show=False)
        assert _text(result, reasoning=False) == "answer"

    def test_upstream_generator_closed_on_cap(self):
        """Cap firing closes the upstream iterator, releasing llama.cpp's chat lock."""
        closed = {"value": False}

        def runaway_items():
            try:
                while True:
                    yield _think("x")
            except GeneratorExit:
                closed["value"] = True
                raise

        list(filter_reasoning(runaway_items(), show=True, cap_chars=512, on_cap=lambda: None))
        assert closed["value"]

    def test_close_called_on_stream_wrapper_early_exit(self):
        """A stream wrapper exposing close() has it called when the cap fires."""

        class FakeStream:
            def __init__(self) -> None:
                self.items = iter([_think("x")] * 2000)
                self.closed = False

            def __iter__(self):
                return self

            def __next__(self):
                return next(self.items)

            def close(self) -> None:
                self.closed = True

        stream = FakeStream()
        list(filter_reasoning(stream, show=True, cap_chars=512, on_cap=lambda: None))
        assert stream.closed

    @staticmethod
    def _capped(items: list, cap: int) -> tuple[list[StreamToken], int]:
        fired: list[None] = []
        tokens = list(
            filter_reasoning(
                iter(items), show=True, cap_chars=cap, on_cap=lambda: fired.append(None)
            )
        )
        return tokens, len(fired)

    def test_a_cap_of_one_stops_reasoning_of_two_chars(self):
        tokens, fired = self._capped([_think("ab"), "x"], 1)
        assert (tokens, fired) == ([StreamToken("ab", is_reasoning=True)], 1)

    def test_reasoning_of_exactly_the_cap_is_not_stopped(self):
        tokens, fired = self._capped([_think("ab"), "x"], 2)
        assert (tokens, fired) == (
            [StreamToken("ab", is_reasoning=True), StreamToken("x", is_reasoning=False)],
            0,
        )


class TestReasoningProgress:
    @staticmethod
    def _ticks(items: list) -> list[int]:
        seen: list[int] = []
        list(filter_reasoning(iter(items), show=False, cap_chars=0, on_progress=seen.append))
        return seen

    @pytest.mark.parametrize(
        ("items", "ticks"),
        [
            ([_think("a" * 256), _think("b")], [256, 257]),
            ([_think("a" * 256)], [256]),
            ([_think("a"), _think("b")], [2]),
            (["answer"], []),
        ],
        ids=["tick-at-256-then-end", "exactly-one-tick", "under-one-tick", "no-reasoning"],
    )
    def test_the_progress_callback_fires_at_each_tick_and_once_at_the_end(self, items, ticks):
        assert self._ticks(items) == ticks


class TestEffectiveReasoningCap:
    """The single source of truth for which cap value applies right now."""

    @pytest.fixture(autouse=True)
    def _isolated(self):
        snapshot_cap = cfg.max_reasoning_chars
        yield
        cfg.max_reasoning_chars = snapshot_cap

    def test_uses_cfg(self):
        cfg.max_reasoning_chars = 8000
        assert effective_reasoning_cap() == 8000

    def test_global_zero_means_unlimited(self):
        cfg.max_reasoning_chars = 0
        assert effective_reasoning_cap() == 0


class TestStreamChatWithCap:
    """End-to-end orchestrator: filter + cap-fire + continuation re-issue."""

    def _make_provider(self, *responses: object) -> MagicMock:
        provider = MagicMock()
        provider.chat.side_effect = [iter(r) if not callable(r) else r() for r in responses]
        return provider

    def test_no_cap_fire_yields_only_stream_tokens(self):
        provider = self._make_provider([_think("brief"), "the answer"])
        events = list(
            stream_chat_with_cap(
                provider,
                [{"role": "user", "content": "hi"}],
                options=None,
                show_reasoning=True,
                cap_chars=64_000,
            )
        )
        assert not any(isinstance(e, CapNotice) for e in events)
        assert provider.chat.call_count == 1
        response = "".join(
            e.content for e in events if isinstance(e, StreamToken) and not e.is_reasoning
        )
        assert "the answer" in response

    def test_reasoning_only_run_closes_with_the_exhausted_notice(self):
        """A model that spends the whole generation reasoning leaves the
        sync path with zero visible tokens: the answer would be just the Sources
        block with nothing explaining why. The HTTP path already closes such a
        run with the notice; this is the same close."""
        provider = self._make_provider([_think("thinking forever")])
        events = list(
            stream_chat_with_cap(
                provider,
                [{"role": "user", "content": "hi"}],
                options=None,
                show_reasoning=False,
                cap_chars=0,
            )
        )
        answer = "".join(
            e.content for e in events if isinstance(e, StreamToken) and not e.is_reasoning
        )
        assert answer == REASONING_EXHAUSTED_NOTICE

    def test_an_answered_run_does_not_get_the_notice(self):
        provider = self._make_provider([_think("brief"), "the answer"])
        events = list(
            stream_chat_with_cap(
                provider,
                [{"role": "user", "content": "hi"}],
                options=None,
                show_reasoning=False,
                cap_chars=0,
            )
        )
        answer = "".join(
            e.content for e in events if isinstance(e, StreamToken) and not e.is_reasoning
        )
        assert answer == "the answer"

    def test_a_silent_continuation_still_closes_with_the_notice(self):
        long_think = _think("x " * 400)
        provider = self._make_provider([long_think], [""])
        events = list(
            stream_chat_with_cap(
                provider,
                [{"role": "user", "content": "explain X"}],
                options=None,
                show_reasoning=False,
                cap_chars=512,
            )
        )
        answer = "".join(
            e.content for e in events if isinstance(e, StreamToken) and not e.is_reasoning
        )
        assert answer == REASONING_EXHAUSTED_NOTICE

    def test_cap_fire_emits_notice_then_continuation_tokens(self):
        long_think = _think("x " * 400)
        provider = self._make_provider([long_think, "not reached"], ["final ", "answer."])
        events = list(
            stream_chat_with_cap(
                provider,
                [{"role": "user", "content": "explain X"}],
                options=None,
                show_reasoning=True,
                cap_chars=512,
            )
        )
        notices = [e for e in events if isinstance(e, CapNotice)]
        assert len(notices) == 1
        assert notices[0].cap_chars == 512
        response = "".join(
            e.content for e in events if isinstance(e, StreamToken) and not e.is_reasoning
        )
        assert "final " in response and "answer." in response
        assert provider.chat.call_count == 2

    def test_neither_pass_names_a_model(self):
        provider = self._make_provider([_think("x " * 400), "not reached"], ["final answer."])
        list(
            stream_chat_with_cap(
                provider,
                [{"role": "user", "content": "explain X"}],
                options=None,
                show_reasoning=True,
                cap_chars=512,
            )
        )
        passes = provider.chat.call_args_list
        assert len(passes) == 2
        assert ["model" in each.kwargs for each in passes] == [False, False]

    def test_continuation_reasoning_is_filtered_out(self):
        """The cap fires because the model over-thinks, and R1/Qwen3-style
        templates can force-open a thinking block in the continuation whatever
        the nudge says. That reasoning must not stream into the visible
        answer -- the HTTP path parses the continuation the same way."""
        long_think = _think("x " * 400)
        provider = self._make_provider(
            [long_think], [_think("still "), _think("musing"), "final answer."]
        )
        events = list(
            stream_chat_with_cap(
                provider,
                [{"role": "user", "content": "q"}],
                options=None,
                show_reasoning=False,
                cap_chars=512,
            )
        )
        response = "".join(
            e.content for e in events if isinstance(e, StreamToken) and not e.is_reasoning
        )
        assert "final answer." in response
        assert "musing" not in response

    def test_continuation_reasoning_stays_marked_as_answer_text(self):
        """With show_reasoning on, the continuation's reasoning is still
        surfaced (nothing is dropped silently), but every continuation token
        is final-answer text, matching the HTTP path."""
        long_think = _think("x " * 400)
        provider = self._make_provider([long_think], [_think("hmm"), "answer."])
        events = list(
            stream_chat_with_cap(
                provider,
                [{"role": "user", "content": "q"}],
                options=None,
                show_reasoning=True,
                cap_chars=512,
            )
        )
        after_notice = events[events.index(next(e for e in events if isinstance(e, CapNotice))) :]
        continuation = [e for e in after_notice if isinstance(e, StreamToken)]
        assert continuation, "continuation produced no tokens"
        assert all(not e.is_reasoning for e in continuation)
        assert "answer." in "".join(e.content for e in continuation)

    def test_continuation_is_not_re_capped(self):
        """The cap already fired once; the continuation must run to
        completion rather than being cut off by a second cap."""
        long_think = _think("x " * 400)
        continuation = [_think("y " * 400), "the real answer"]
        provider = self._make_provider([long_think], continuation)
        events = list(
            stream_chat_with_cap(
                provider,
                [{"role": "user", "content": "q"}],
                options=None,
                show_reasoning=False,
                cap_chars=512,
            )
        )
        assert len([e for e in events if isinstance(e, CapNotice)]) == 1
        response = "".join(
            e.content for e in events if isinstance(e, StreamToken) and not e.is_reasoning
        )
        assert "the real answer" in response

    def test_cap_fire_closes_the_first_stream(self):
        # On cap-fire the first stream is closed by the filter, or its HTTP
        # connection / in_flight slot leaks until GC.
        class ClosableStream:
            def __init__(self, tokens) -> None:
                self._tokens = iter(tokens)
                self.closed = False

            def __iter__(self):
                return self

            def __next__(self):
                return next(self._tokens)

            def close(self) -> None:
                self.closed = True

        first = ClosableStream([_think("x " * 400), "not reached"])
        provider = MagicMock()
        provider.chat.side_effect = [first, iter(["answer"])]
        list(
            stream_chat_with_cap(
                provider,
                [{"role": "user", "content": "q"}],
                options=None,
                show_reasoning=True,
                cap_chars=512,
            )
        )
        assert first.closed  # the capped first stream was closed, not leaked

    def test_continuation_call_appends_user_nudge(self):
        long_think = _think("x " * 400)
        provider = self._make_provider([long_think], ["done"])
        list(
            stream_chat_with_cap(
                provider,
                [{"role": "user", "content": "q"}],
                options=None,
                show_reasoning=False,
                cap_chars=512,
            )
        )
        nudged = provider.chat.call_args_list[1].args[0]
        assert nudged[-1] == {"role": "user", "content": CAP_CONTINUATION_PROMPT}
        assert nudged[0] == {"role": "user", "content": "q"}

    def test_unlimited_cap_skips_continuation_even_for_long_reasoning(self):
        """cap_chars=0 disables the cap; the orchestrator never re-issues."""
        provider = self._make_provider([_think("x " * 5000), "real answer"])
        events = list(
            stream_chat_with_cap(
                provider,
                [{"role": "user", "content": "go deep"}],
                options=None,
                show_reasoning=False,
                cap_chars=0,
            )
        )
        assert not any(isinstance(e, CapNotice) for e in events)
        assert provider.chat.call_count == 1
        response = "".join(
            e.content for e in events if isinstance(e, StreamToken) and not e.is_reasoning
        )
        assert "real answer" in response

    def test_consumer_close_propagates_to_continuation_stream(self):
        """If the consumer stops iterating, the continuation stream is closed too."""
        long_think = _think("x " * 400)
        second_closed = {"value": False}

        def second_pass():
            try:
                yield "first "
                yield "second"
            except GeneratorExit:
                second_closed["value"] = True
                raise

        provider = MagicMock()
        provider.chat.side_effect = [iter([long_think]), second_pass()]
        gen = stream_chat_with_cap(
            provider,
            [{"role": "user", "content": "q"}],
            options=None,
            show_reasoning=False,
            cap_chars=512,
        )
        produced: list[object] = []
        for event in gen:
            produced.append(event)
            if isinstance(event, StreamToken) and event.content == "first ":
                gen.close()
                break
        assert second_closed["value"]


class TestCapEventsAsStreamTokens:
    def test_empty_tokens_are_dropped_and_notices_become_reasoning(self):
        from lilbee.retrieval.reasoning import CAP_NOTICE_TEMPLATE, cap_events_as_stream_tokens

        events = [
            StreamToken(content="", is_reasoning=False),
            StreamToken(content="hi", is_reasoning=False),
            CapNotice(cap_chars=5),
        ]
        out = list(cap_events_as_stream_tokens(iter(events)))
        assert out == [
            StreamToken(content="hi", is_reasoning=False),
            StreamToken(content=CAP_NOTICE_TEMPLATE.format(chars=5), is_reasoning=True),
        ]


def _result(text: str, *reasoning: str) -> ChatResult:
    return ChatResult(
        text=text, tool_calls=(), finish_reason=FinishReason.STOP, reasoning=tuple(reasoning)
    )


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


def test_a_shown_continuation_keeps_its_reasoning_as_answer_text_in_arrival_order():
    """With show_reasoning on, the continuation's reasoning is the first answer token."""
    provider = MagicMock()
    provider.chat.side_effect = [iter([_think("x " * 400)]), iter([_think("hmm "), "answer."])]
    events = list(
        stream_chat_with_cap(
            provider,
            [{"role": "user", "content": "q"}],
            options=None,
            show_reasoning=True,
            cap_chars=512,
        )
    )
    notice_at = next(i for i, e in enumerate(events) if isinstance(e, CapNotice))
    assert events[notice_at + 1 :] == [
        StreamToken(content="hmm ", is_reasoning=False),
        StreamToken(content="answer.", is_reasoning=False),
    ]
