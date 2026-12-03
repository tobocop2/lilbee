"""History compaction: what gets folded away, and what the prompt carries."""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import pytest

from lilbee.providers.tokens import fallback_tokens, token_cache
from lilbee.retrieval.query.compaction import (
    COMPACT_KEEP_RECENT,
    COMPACT_MAX_TOKENS,
    SUMMARY_REQUEST,
    batch_overflow,
    compaction_due,
    foldable,
    history_tokens,
    overflow,
    prompt_history,
    summary_cap,
    summary_messages,
    summary_word_budget,
)
from lilbee.retrieval.query.history_window import estimate_tokens, windowed_history


def _msgs(n: int, size: int = 400) -> list[dict[str, str]]:
    """n alternating turns, each roughly size/4 tokens."""
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " + "x" * size}
        for i in range(n)
    ]


def test_no_summary_yields_no_synthetic_messages() -> None:
    assert summary_messages("") == []
    assert summary_messages("   ") == []


def test_summary_rides_as_an_alternating_user_assistant_pair() -> None:
    """A second system message would be dropped by most chat templates."""
    pair = summary_messages("we discussed torque")
    assert [m["role"] for m in pair] == ["user", "assistant"]
    assert pair[0]["content"] == SUMMARY_REQUEST
    assert pair[1]["content"] == "we discussed torque"


def test_overflow_is_empty_when_everything_fits() -> None:
    assert overflow(_msgs(4), max_tokens=10_000) == []


def test_overflow_returns_the_oldest_turns_that_do_not_fit() -> None:
    history = _msgs(10)
    dropped = overflow(history, max_tokens=300)
    assert dropped, "expected the oldest turns to overflow a tight budget"
    assert dropped == history[: len(dropped)]
    assert len(dropped) % 2 == 0, "turns drop in pairs, never orphaning a reply"


@pytest.mark.parametrize("budget", [0, -5])
@pytest.mark.parametrize("summary", ["", "n" * 900])
def test_overflow_drops_nothing_at_a_non_positive_budget(budget: int, summary: str) -> None:
    """A non-positive budget turns the window off, as windowed_history and prompt_history do."""
    history = _msgs(8)
    assert overflow(history, summary=summary, max_tokens=budget) == []
    assert len(windowed_history(history, max_tokens=budget)) == len(history)


def test_overflow_keeps_only_the_newest_exchange_when_the_notes_fill_the_budget() -> None:
    """Notes that cost the whole budget leave one token for turns: the newest exchange stays."""
    history = _msgs(8, size=30)
    assert overflow(history, summary="n" * 9000, max_tokens=100) == history[:6]


def _at_the_fallback(engine: MagicMock) -> None:
    """The engine counts exactly the fallback estimate, so a cost is bytes over three."""
    engine.count_chat_text_tokens.side_effect = fallback_tokens


def test_overflow_with_no_summary_reserves_nothing(counting_engine: MagicMock) -> None:
    """A history that fills the budget to the token fits whole when no notes are passed."""
    _at_the_fallback(counting_engine)
    history = _msgs(4, size=30)
    exact = sum(fallback_tokens(m["content"]) for m in history)
    assert overflow(history, max_tokens=exact) == []
    assert overflow(history, max_tokens=exact - 1) == history[:2]


def test_overflow_windows_at_a_budget_of_one(counting_engine: MagicMock) -> None:
    """One token is a real budget, not the switched-off window: only the newest exchange stays."""
    _at_the_fallback(counting_engine)
    history = _msgs(8, size=30)
    assert overflow(history, max_tokens=1) == history[:6]


def test_the_notes_leave_exactly_one_token_for_the_turns(counting_engine: MagicMock) -> None:
    """Empty replies cost nothing, so a window of one token and of two keep different turns."""
    _at_the_fallback(counting_engine)
    history: list[dict[str, str]] = []
    for _ in range(3):
        history += [{"role": "user", "content": "a"}, {"role": "assistant", "content": ""}]
    # Each exchange costs one token: one token keeps the newest, two would keep two.
    assert overflow(history, summary="n" * 900, max_tokens=10) == history[:4]


def test_overflow_drops_a_single_leading_reply(counting_engine: MagicMock) -> None:
    """A history that opens on a reply sheds that one message to start on a question."""
    _at_the_fallback(counting_engine)
    history = [
        {"role": "assistant", "content": "x" * 300},
        {"role": "user", "content": "q" * 30},
        {"role": "assistant", "content": "a" * 30},
    ]
    assert overflow(history, max_tokens=20) == history[:1]


def test_compaction_is_not_due_at_exactly_the_trigger(counting_engine: MagicMock) -> None:
    """The history may reach the trigger: compaction is due only once it passes it."""
    _at_the_fallback(counting_engine)
    question = {"role": "user", "content": "x" * 120}
    at_trigger = [question, {"role": "assistant", "content": "y" * 120}]
    assert history_tokens(at_trigger, "") == 80
    assert not compaction_due(at_trigger, "", max_tokens=100)
    over = [question, {"role": "assistant", "content": "y" * 121}]
    assert compaction_due(over, "", max_tokens=100)


def test_prompt_history_puts_the_summary_first_and_keeps_recent_turns() -> None:
    history = _msgs(10)
    out = prompt_history(history, "earlier: torque specs", max_tokens=600)
    assert out[0]["content"] == SUMMARY_REQUEST
    assert out[1]["content"] == "earlier: torque specs"
    assert out[-1] == history[-1], "the newest turn must always survive"


def test_prompt_history_without_a_summary_is_just_the_window() -> None:
    history = _msgs(10)
    out = prompt_history(history, "", max_tokens=600)
    assert all(m["content"] != SUMMARY_REQUEST for m in out)
    assert out[-1] == history[-1]


def test_summary_cap_scales_down_with_a_small_window() -> None:
    """A flat cap would spend a third of a 2048-target model's history budget."""
    assert summary_cap(32768) == COMPACT_MAX_TOKENS
    assert summary_cap(2048) < COMPACT_MAX_TOKENS
    assert summary_cap(256) >= 64, "still large enough to hold a useful note"


def test_the_word_budget_always_fits_the_token_cap() -> None:
    """The prompt's word ask and num_predict must agree at every window size:
    asking for more words than the cap holds guarantees a clipped final
    sentence."""
    for ctx in (256, 2048, 8192, 32768, 131072):
        words = summary_word_budget(ctx)
        assert words <= summary_cap(ctx), f"ctx={ctx}: asked {words} words > cap"
        assert words >= 48, f"ctx={ctx}: {words} words is too small for a useful note"


def test_batches_each_fit_the_current_model_window() -> None:
    """Switching a long conversation onto a small model must not build one huge prompt.

    A 32k-model conversation compacted for a 2k model drops its whole backlog at
    once; summarizing that in a single call would overflow the small model and the
    fallback would lose every dropped turn.
    """
    dropped = _msgs(200)  # ~20k tokens, i.e. a large conversation
    ctx = 2048
    batches = batch_overflow(dropped, ctx_target=ctx)
    assert len(batches) > 1, "a 20k backlog must not be summarized in one 2k call"
    # `estimate < ctx` is the invariant that shipped a live failure: a batch
    # estimated at 1728 tokens reached a 2048-token server as ~2666 real tokens
    # (terse text tokenizes denser than chars/4, and the server adds a chat
    # template), the call was rejected, and every turn stranded. The real
    # invariant: even at the worst-case estimate gap, prompt plus reply fits.
    worst_case_ratio = 1.6
    for batch in batches:
        cost = sum(estimate_tokens(m) for m in batch)
        real_worst = int(cost * worst_case_ratio) + 320 + 64  # + reply cap + wrapper
        assert real_worst <= ctx, (
            f"batch estimated at {cost} could reach the server as {real_worst} "
            f"tokens and overflow the {ctx} window it is shrinking history for"
        )
    # every dropped turn is accounted for, none skipped
    assert sum(len(b) for b in batches) == len(dropped)


def test_a_multibyte_oversized_turn_is_clipped_inside_the_window() -> None:
    huge = [{"role": "user", "content": "日" * 200_000}]
    batches = batch_overflow(huge, ctx_target=2048)
    assert estimate_tokens(batches[0][0]) < 2048


def test_a_single_oversized_turn_is_clipped_rather_than_sent_to_fail() -> None:
    """One turn bigger than the window would fail every call and lose the lot."""
    huge = [{"role": "user", "content": "y" * 200_000}]
    batches = batch_overflow(huge, ctx_target=2048)
    assert len(batches) == 1
    assert estimate_tokens(batches[0][0]) < 2048
    assert batches[0][0]["content"].endswith("[…clipped]")


def test_no_overflow_yields_no_batches() -> None:
    assert batch_overflow([], ctx_target=2048) == []


def test_an_oversized_turn_flushes_the_batch_being_built() -> None:
    """A giant turn must not be merged into the batch already in progress."""
    dropped = [
        {"role": "user", "content": "small one"},
        {"role": "assistant", "content": "small two"},
        {"role": "user", "content": "y" * 200_000},  # bigger than any batch
        {"role": "assistant", "content": "small three"},
    ]
    batches = batch_overflow(dropped, ctx_target=2048)
    # the two small turns batch together, the giant one stands alone (clipped)
    assert [len(b) for b in batches] == [2, 1, 1]
    assert batches[0][0]["content"] == "small one"
    assert batches[1][0]["content"].endswith("[…clipped]")
    assert batches[2][0]["content"] == "small three"


def test_a_summary_that_fits_buys_its_room_from_recent_turns() -> None:
    """Carrying the summary must not push the prompt past the limit it enforces."""
    history = _msgs(10)  # ~134 tokens each, ~1340 total
    # Sized so the summary (~420 with its request line) forces turns out, while
    # the newest pair still fits the remainder: the buy-back case, not the drop.
    budget = 1400
    with_summary = prompt_history(history, "s" * 1200, max_tokens=budget)
    without = prompt_history(history, "", max_tokens=budget)
    assert with_summary[0]["content"] == SUMMARY_REQUEST, "the summary rode along"
    assert len(with_summary) < len(without), "and it was paid for out of the recent turns"
    assert sum(estimate_tokens(m) for m in with_summary) <= budget


def test_the_engine_count_decides_when_compaction_is_due(counting_engine: MagicMock) -> None:
    history = _msgs(10)
    counting_engine.count_chat_text_tokens.return_value = 10
    assert not compaction_due(history, "", max_tokens=1000)
    token_cache.clear()
    counting_engine.count_chat_text_tokens.return_value = 5000
    assert compaction_due(history, "", max_tokens=1000)


def test_the_engine_count_decides_what_overflows(counting_engine: MagicMock) -> None:
    history = _msgs(10)
    counting_engine.count_chat_text_tokens.return_value = 10
    assert overflow(history, max_tokens=1000) == []
    token_cache.clear()
    counting_engine.count_chat_text_tokens.return_value = 5000
    assert overflow(history, max_tokens=1000)


def _charged(messages: list[dict[str, str]], ratio: float, pad: int) -> int:
    """The engine's count of each message at *ratio*, plus *pad* tokens of round-up each."""
    return sum(math.ceil(fallback_tokens(m["content"]) * ratio) + pad for m in messages)


@pytest.mark.parametrize(("ratio", "dropped"), [(0.6, 4), (1.6, 14)])
def test_overflow_reserves_the_summary_with_the_history_cost(
    counting_engine: MagicMock, ratio: float, dropped: int
) -> None:
    """Beside the notes, the trim keeps every pair that fits by the engine's count, and no more."""
    counting_engine.count_chat_text_tokens.side_effect = lambda text: math.ceil(
        fallback_tokens(text) * ratio
    )
    history = _msgs(16, size=300)
    pair = summary_messages("n" * 900)
    out = overflow(history, summary="n" * 900, max_tokens=1000)
    assert out == history[:dropped]
    assert _charged([*pair, *history[dropped:]], ratio, 0) <= 1000
    assert _charged([*pair, *history[dropped - 2 :]], ratio, 1) > 1000
    assert counting_engine.count_chat_text_tokens.call_count == 1


def test_history_tokens_counts_the_notes_and_the_turns_with_one_engine_call(
    counting_engine: MagicMock,
) -> None:
    counting_engine.count_chat_text_tokens.side_effect = lambda text: 2 * fallback_tokens(text)
    history = _msgs(4, size=300)
    pair = summary_messages("n" * 900)
    assert history_tokens(history, "n" * 900) == 2 * sum(
        fallback_tokens(m["content"]) for m in [*pair, *history]
    )
    assert counting_engine.count_chat_text_tokens.call_count == 1


def test_a_summary_that_cannot_fit_is_dropped_not_stacked() -> None:
    """When the newest turns alone bust the budget, the notes lose, not the question.

    windowed_history keeps the newest pair whatever it costs, so stacking a
    summary on top of an already-oversized window would push the prompt further
    past the budget than carrying no summary at all -- and an overflowed prompt
    is an engine failure rather than a worse answer.
    """
    history = _msgs(10)
    budget = 600  # the newest pair alone is over this
    with_summary = prompt_history(history, "s" * 2000, max_tokens=budget)
    without = prompt_history(history, "", max_tokens=budget)
    assert all(m["content"] != SUMMARY_REQUEST for m in with_summary), "the summary was dropped"
    assert with_summary == without, "and the prompt is exactly what it would be without one"


class TestFoldableAlignment:
    """The fold boundary must leave the kept window opening on a user turn."""

    def test_odd_history_keeps_alternation_intact(self):
        """An interrupted turn persists an unpaired user message, so a history
        can be odd-length. Cutting a fixed count then leaves the kept window
        starting on an assistant reply, and the assembled prompt runs
        user, assistant, assistant -- the shape strict chat templates reject."""
        history = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
        ]
        dropped = foldable(history)
        kept = history[len(dropped) :]
        assert kept, "folding must not consume the whole history"
        assert kept[0]["role"] == "user"

    def test_even_history_is_unchanged(self):
        history = _msgs(10)
        dropped = foldable(history)
        assert len(dropped) == len(history) - COMPACT_KEEP_RECENT
        assert history[len(dropped)]["role"] == "user"

    def test_short_history_folds_nothing(self):
        assert foldable(_msgs(COMPACT_KEEP_RECENT)) == []

    def test_a_tail_with_no_user_turn_keeps_the_plain_boundary(self):
        """Nothing to align to: scanning past the end and folding everything
        away would throw the whole conversation out to fix its shape."""
        history = [
            {"role": "assistant", "content": f"a{i}"} for i in range(COMPACT_KEEP_RECENT + 4)
        ]
        dropped = foldable(history)
        assert len(dropped) == len(history) - COMPACT_KEEP_RECENT


def _turns(count: int, size: int = 300) -> list[dict[str, str]]:
    """*count* alternating turns of *size* bytes: size / 3 tokens each under the byte rule."""
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * size} for i in range(count)
    ]


def _twice_the_estimate(text: str) -> int:
    return 2 * fallback_tokens(text)


def test_the_summary_pair_counts_toward_when_compaction_is_due(
    counting_engine: MagicMock,
) -> None:
    counting_engine.count_chat_text_tokens.return_value = None
    history = _turns(2, size=900)  # 600 tokens, under the trigger of 800
    assert not compaction_due(history, "", max_tokens=1000)
    assert compaction_due(history, "s" * 900, max_tokens=1000)


def test_the_engine_ratio_costs_every_turn_of_the_window(counting_engine: MagicMock) -> None:
    """Turns that cost twice the estimate leave room for only the newest pair."""
    counting_engine.count_chat_text_tokens.side_effect = _twice_the_estimate
    history = _turns(4)  # 100 tokens by the estimate, 200 by the engine
    assert prompt_history(history, "", max_tokens=450) == history[2:]


def test_the_engine_ratio_sizes_what_the_summary_leaves_to_recent_turns(
    counting_engine: MagicMock,
) -> None:
    counting_engine.count_chat_text_tokens.side_effect = _twice_the_estimate
    history = _turns(4)
    summary = "s" * 300
    reserved = 2 * (fallback_tokens(SUMMARY_REQUEST) + fallback_tokens(summary))
    out = prompt_history(history, summary, max_tokens=reserved + 450)
    assert out == [*summary_messages(summary), *history[2:]]


def test_the_engine_ratio_decides_when_the_summary_is_dropped(
    counting_engine: MagicMock,
) -> None:
    counting_engine.count_chat_text_tokens.side_effect = _twice_the_estimate
    history = _turns(4)
    out = prompt_history(history, "s" * 300, max_tokens=450)
    assert out == history[2:]


def test_a_prompt_that_exactly_fills_the_budget_keeps_its_summary(
    counting_engine: MagicMock,
) -> None:
    counting_engine.count_chat_text_tokens.return_value = None
    history = _turns(2, size=30)  # 10 tokens each
    summary = "s" * 30
    pair_cost = fallback_tokens(SUMMARY_REQUEST) + fallback_tokens(summary)
    out = prompt_history(history, summary, max_tokens=pair_cost + 20)
    assert out == [*summary_messages(summary), *history]


def test_one_spare_token_buys_the_summary_by_dropping_the_turns_that_cost(
    counting_engine: MagicMock,
) -> None:
    """The turns that cost one token each go, so the empty ones and the summary fit."""
    counting_engine.count_chat_text_tokens.return_value = None
    history = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        *({"role": "user" if i % 2 == 0 else "assistant", "content": ""} for i in range(4)),
    ]
    summary = "s" * 30
    pair_cost = fallback_tokens(SUMMARY_REQUEST) + fallback_tokens(summary)
    out = prompt_history(history, summary, max_tokens=pair_cost + 1)
    assert out == [*summary_messages(summary), *history[2:]]
