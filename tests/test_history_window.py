"""Tests for the token-budget conversation history windower."""

from __future__ import annotations

import pytest

from lilbee.providers.base import ProviderError
from lilbee.retrieval.query.history_window import (
    HistoryFit,
    estimate_message_tokens,
    fit_history,
    windowed_history,
)

_CJK = "東京の人口は約千四百万人です。" * 4


def _cjk_history(turns: int) -> list[dict[str, str]]:
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"{i}{_CJK}"}
        for i in range(turns)
    ]


def _fails(text: str) -> int | None:
    raise ProviderError("tokenize failed")


def _refuses(text: str) -> int | None:
    raise AssertionError("the engine must not be asked")


class TestFitHistory:
    def test_with_no_count_it_keeps_the_bound_fit(self) -> None:
        history = _cjk_history(20)
        fit = fit_history(history, max_tokens=400, count=None)
        assert fit.messages == windowed_history(history, max_tokens=400)
        assert fit.tokens == sum(estimate_message_tokens(m) for m in fit.messages)

    def test_a_history_whose_utf8_bytes_fit_is_not_counted(self) -> None:
        history = _cjk_history(4)
        assert fit_history(history, max_tokens=10_000, count=_refuses).messages == history

    def test_a_dense_latin_history_the_estimate_keeps_whole_is_counted(self) -> None:
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"{i:02x}" * 100}
            for i in range(36)
        ]
        asked: list[int] = []

        def count(text: str) -> int:
            asked.append(text.count("\n") + 1)
            return len(text) * 3 // 4

        assert fit_history(history, max_tokens=2048, count=None).messages == history
        fit = fit_history(history, max_tokens=2048, count=count)
        assert fit.messages == history[-12:]
        assert fit.tokens == (12 * 200 + 11) * 3 // 4
        assert asked[0] == 36

    def test_the_history_share_on_a_count_engine_keeps_the_turns_its_count_fits(self) -> None:
        history = _cjk_history(20)
        by_bound = fit_history(history, max_tokens=400, count=None)
        counted = fit_history(history, max_tokens=400, count=lambda text: 1)
        assert len(counted.messages) > len(by_bound.messages)
        assert counted.tokens == 1
        assert counted.messages == history[-len(counted.messages) :]

    def test_a_count_engine_starts_from_the_character_fit(self) -> None:
        history = _cjk_history(20)
        by_chars = windowed_history(
            history, max_tokens=60, estimator=lambda m: max(1, len(m["content"]) // 4)
        )
        assert len(by_chars) < len(history)
        assert fit_history(history, max_tokens=60, count=lambda text: 1).messages == by_chars

    def test_it_drops_pairs_until_the_count_fits(self) -> None:
        history = _cjk_history(20)
        seen: list[int] = []

        def count(text: str) -> int:
            seen.append(text.count(_CJK))
            return 50 * text.count(_CJK)

        fit = fit_history(history, max_tokens=400, count=count)
        assert fit == HistoryFit(history[-8:], 400)
        assert seen[-1] == 8
        assert len(seen) < len(history)

    def test_a_latin_history_the_count_reads_above_its_estimate_keeps_every_pair_it_fits(
        self,
    ) -> None:
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"{i:02d}" + "a" * 98}
            for i in range(20)
        ]
        seen: list[int] = []

        def count(text: str) -> int:
            seen.append(text.count("\n") + 1)
            return len(text) // 2

        fit = fit_history(history, max_tokens=400, count=count)
        assert fit == HistoryFit(history[-6:], (6 * 100 + 5) // 2)
        assert len(seen) < len(history) // 2

    def test_a_count_that_fails_during_the_search_keeps_the_bound_fit(self) -> None:
        history = _cjk_history(20)
        answers = iter([9_999])

        def count(text: str) -> int:
            answer = next(answers, None)
            if answer is None:
                raise ProviderError("tokenize failed")
            return answer

        fit = fit_history(history, max_tokens=400, count=count)
        assert fit == fit_history(history, max_tokens=400, count=None)

    def test_a_count_that_answers_none_during_the_search_keeps_the_bound_fit(self) -> None:
        history = _cjk_history(20)
        answers = {20: 1000, 10: None, 14: 300}

        def count(text: str) -> int | None:
            turns = text.count(_CJK)
            return answers.get(turns, 50 * turns)

        fit = fit_history(history, max_tokens=400, count=count)
        assert fit == fit_history(history, max_tokens=400, count=None)

    def test_the_newest_pair_the_count_puts_over_is_kept(self) -> None:
        history = _cjk_history(4)
        fit = fit_history(history, max_tokens=30, count=lambda text: 9_999)
        assert fit == HistoryFit(history[-2:], 9_999)

    @pytest.mark.parametrize("count", [_fails, lambda text: None], ids=["error", "no route"])
    def test_a_count_that_cannot_answer_keeps_the_bound_fit(self, count) -> None:
        history = _cjk_history(20)
        fit = fit_history(history, max_tokens=400, count=count)
        assert fit == fit_history(history, max_tokens=400, count=None)


def _msg(role: str, chars: int, marker: str = "") -> dict[str, str]:
    body = marker + ("x" * (chars - len(marker)))
    return {"role": role, "content": body}


class TestEstimateTokens:
    def test_at_least_one_token(self) -> None:
        assert estimate_message_tokens({"role": "user", "content": ""}) == 1

    def test_chars_over_four_rule(self) -> None:
        assert estimate_message_tokens({"role": "user", "content": "x" * 40}) == 10

    def test_a_partial_group_of_four_characters_rounds_down(self) -> None:
        assert estimate_message_tokens({"role": "user", "content": "x" * 7}) == 1

    def test_a_japanese_message_costs_its_utf8_bytes(self) -> None:
        assert estimate_message_tokens({"role": "user", "content": "猫" * 8}) == 24


class TestWindowedHistory:
    def test_returns_all_when_under_budget(self) -> None:
        msgs = [_msg("user", 100), _msg("assistant", 100)]
        out = windowed_history(msgs, max_tokens=10_000)
        assert out == msgs

    def test_drops_oldest_pairs_when_over_budget(self) -> None:
        # 6 pairs at ~256 tokens each = ~3072 tokens total; budget 1000.
        msgs = []
        for i in range(6):
            msgs.append(_msg("user", 1024, marker=f"u{i}-"))
            msgs.append(_msg("assistant", 1024, marker=f"a{i}-"))
        out = windowed_history(msgs, max_tokens=1000)
        assert len(out) < len(msgs)
        # Newest pair survives.
        assert out[-2]["content"].startswith("u5-")
        assert out[-1]["content"].startswith("a5-")
        # Window starts at a user message (no orphaned assistant).
        assert out[0]["role"] == "user"

    def test_empty_input_returns_empty(self) -> None:
        assert windowed_history([], max_tokens=1000) == []

    def test_zero_or_negative_budget_returns_input_unchanged(self) -> None:
        msgs = [_msg("user", 100), _msg("assistant", 100)]
        assert windowed_history(msgs, max_tokens=0) == msgs

    def test_keeps_last_message_even_if_oversized(self) -> None:
        """A single huge message is kept; the caller decides how to handle it."""
        msgs = [_msg("user", 1_000_000)]
        out = windowed_history(msgs, max_tokens=10)
        assert out == msgs

    def test_realigns_when_history_does_not_start_at_user(self) -> None:
        """Malformed input with a leading assistant message is realigned to user-start."""
        msgs = [
            _msg("assistant", 4096, marker="orphan-"),
            _msg("user", 4096, marker="u0-"),
            _msg("assistant", 4096, marker="a0-"),
            _msg("user", 4096, marker="u1-"),
            _msg("assistant", 4096, marker="a1-"),
        ]
        out = windowed_history(msgs, max_tokens=2000)
        assert out[0]["role"] == "user"
