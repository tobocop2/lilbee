"""Tests for the token-budget conversation history windower."""

from __future__ import annotations

from unittest.mock import MagicMock

from lilbee.retrieval.query.history_window import (
    engine_estimator,
    estimate_tokens,
    windowed_history,
)


def _msg(role: str, chars: int, marker: str = "") -> dict[str, str]:
    body = marker + ("x" * (chars - len(marker)))
    return {"role": role, "content": body}


class TestEstimateTokens:
    def test_empty_message_costs_nothing(self) -> None:
        assert estimate_tokens({"role": "user", "content": ""}) == 0

    def test_bytes_over_three_rule(self) -> None:
        assert estimate_tokens({"role": "user", "content": "x" * 40}) == 14


class TestEngineEstimator:
    def test_scales_each_message_to_one_engine_count(self, counting_engine: MagicMock) -> None:
        counting_engine.count_chat_text_tokens.return_value = 10
        msgs = [_msg("user", 30), _msg("assistant", 30)]
        cost = engine_estimator(msgs)
        assert counting_engine.count_chat_text_tokens.call_count == 1
        assert [cost(m) for m in msgs] == [5, 5]

    def test_windowed_history_follows_the_engine_count(self, counting_engine: MagicMock) -> None:
        counting_engine.count_chat_text_tokens.return_value = 4
        msgs = [_msg("user", 300), _msg("assistant", 300)] * 3
        assert len(windowed_history(msgs, max_tokens=100)) < len(msgs)
        assert windowed_history(msgs, max_tokens=100, estimator=engine_estimator(msgs)) == msgs

    def test_the_engine_counts_the_contents_joined_by_newlines(
        self, counting_engine: MagicMock
    ) -> None:
        counting_engine.count_chat_text_tokens.return_value = 10
        engine_estimator([_msg("user", 3, "a"), _msg("assistant", 3, "b")])
        counting_engine.count_chat_text_tokens.assert_called_once_with("axx\nbxx")

    def test_without_an_engine_answer_it_is_the_fallback(self, counting_engine: MagicMock) -> None:
        counting_engine.count_chat_text_tokens.return_value = None
        cost = engine_estimator([_msg("user", 30)])
        assert cost(_msg("user", 30)) == estimate_tokens(_msg("user", 30))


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
