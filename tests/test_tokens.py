"""Tests for the shared token count and its one fallback."""

from __future__ import annotations

import gc
from typing import Any
from unittest.mock import MagicMock

import pytest

from lilbee.app.services import services_scope
from lilbee.core.config import cfg
from lilbee.providers.base import LLMProvider, ProviderError
from lilbee.providers.tokens import (
    TokenCount,
    _TokenCache,
    calibrated_cost,
    count_text,
    fallback_chars,
    fallback_cut,
    fallback_tokens,
    scaled_tokens,
)
from tests.conftest import make_mock_services


class _Engine:
    def __init__(self, chat: Any = 7) -> None:
        self.chat = chat
        self.calls: list[tuple[str, str]] = []

    def count_chat_text_tokens(self, text: str) -> int | None:
        self.calls.append(("chat", text))
        if isinstance(self.chat, Exception):
            raise self.chat
        return self.chat


class _BaseEstimate(LLMProvider):
    """A provider that keeps the base estimate and counts through a stand-in engine."""

    def __init__(self, engine: _Engine) -> None:
        self._engine = engine

    def count_chat_text_tokens(self, text: str) -> int | None:
        return self._engine.count_chat_text_tokens(text)


class TestFallback:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [("", 0), ("a", 1), ("hello world", 4), ("abc", 1), ("abcd", 2), ("日本語", 3), ("😀", 2)],
    )
    def test_ceil_of_utf8_bytes_over_three(self, text: str, expected: int) -> None:
        assert fallback_tokens(text) == expected

    def test_chars_is_the_inverse_unit(self) -> None:
        assert fallback_chars(100) == 300

    def test_scaled_tokens_rounds_up_and_keeps_one(self) -> None:
        assert scaled_tokens("abcdefg", 2.0) == 6
        assert scaled_tokens("a", 0.01) == 1
        assert scaled_tokens("", 5.0) == 0


class TestCountText:
    def test_empty_text_is_zero_without_a_call(self) -> None:
        engine = _Engine()
        assert count_text("", provider=engine) == TokenCount(0, True)  # type: ignore[arg-type]
        assert engine.calls == []

    def test_it_asks_the_chat_route(self) -> None:
        engine = _Engine()
        out = count_text("hello", provider=engine)  # type: ignore[arg-type]
        assert out == TokenCount(7, True)
        assert engine.calls == [("chat", "hello")]

    @pytest.mark.parametrize(
        "answer", [None, 0, -3, NotImplementedError("no route"), ProviderError("down")]
    )
    def test_no_usable_answer_falls_back(self, answer: Any) -> None:
        engine = _Engine(chat=answer)
        out = count_text("hello world", provider=engine)  # type: ignore[arg-type]
        assert out == TokenCount(fallback_tokens("hello world"), False)

    def test_a_repeated_text_asks_once(self) -> None:
        engine = _Engine()
        count_text("same", provider=engine)  # type: ignore[arg-type]
        again = count_text("same", provider=engine)  # type: ignore[arg-type]
        assert again == TokenCount(7, True)
        assert len(engine.calls) == 1

    def test_a_fallback_is_not_cached(self) -> None:
        engine = _Engine(chat=None)
        count_text("same", provider=engine)  # type: ignore[arg-type]
        engine.chat = 9
        assert count_text("same", provider=engine) == TokenCount(9, True)  # type: ignore[arg-type]

    def test_providers_do_not_share_entries(self) -> None:
        first, second = _Engine(chat=7), _Engine(chat=11)
        assert count_text("t", provider=first).tokens == 7  # type: ignore[arg-type]
        assert count_text("t", provider=second).tokens == 11  # type: ignore[arg-type]

    def test_a_new_provider_never_reads_a_dead_providers_count(self) -> None:
        first = _Engine(chat=7)
        assert count_text("t", provider=first).tokens == 7  # type: ignore[arg-type]
        del first
        gc.collect()
        assert count_text("t", provider=_Engine(chat=11)).tokens == 11  # type: ignore[arg-type]

    def test_models_do_not_share_entries(self) -> None:
        engine = _Engine()
        count_text("t", provider=engine, model="vendor/a")  # type: ignore[arg-type]
        count_text("t", provider=engine, model="vendor/b")  # type: ignore[arg-type]
        count_text("t", provider=engine, model="vendor/a")  # type: ignore[arg-type]
        assert len(engine.calls) == 2

    def test_the_configured_chat_model_is_the_default_key(self, monkeypatch) -> None:
        engine = _Engine()
        monkeypatch.setattr(cfg, "chat_model", "vendor/one")
        count_text("t", provider=engine)  # type: ignore[arg-type]
        monkeypatch.setattr(cfg, "chat_model", "vendor/two")
        count_text("t", provider=engine)  # type: ignore[arg-type]
        assert len(engine.calls) == 2

    def test_the_base_estimate_keys_the_cache_by_model(self) -> None:
        """The default estimate passes its model through, so two models ask the engine twice."""
        engine = _Engine()
        provider = _BaseEstimate(engine)
        provider.estimate_chat_tokens("t", model="vendor/a")
        provider.estimate_chat_tokens("t", model="vendor/b")
        provider.estimate_chat_tokens("t", model="vendor/a")
        assert len(engine.calls) == 2

    def test_default_provider_is_the_active_one(self) -> None:
        provider = MagicMock()
        provider.count_chat_text_tokens.return_value = 7
        with services_scope(make_mock_services(provider=provider)):
            assert count_text("hello").tokens == 7
        provider.count_chat_text_tokens.assert_called_once_with("hello")


class TestFallbackCut:
    def test_ascii_cuts_at_three_bytes_per_token(self) -> None:
        assert fallback_cut("abcdefghij", 2) == "abcdef"

    def test_a_multibyte_character_is_never_split(self) -> None:
        cut = fallback_cut("日本語日本語", 2)
        assert cut == "日本"
        assert fallback_tokens(cut) <= 2

    def test_a_short_text_is_unchanged(self) -> None:
        assert fallback_cut("abc", 5) == "abc"

    def test_a_cut_inside_a_multibyte_character_drops_the_partial_character(self) -> None:
        """Three bytes cut the second two-byte character in half; the half is dropped."""
        assert fallback_cut("éééé", 1) == "é"


class TestCache:
    def test_evicts_the_least_recently_used(self) -> None:
        cache = _TokenCache(size=2)
        owner = _Engine()
        a, b, c = (("m", k) for k in "abc")
        cache.put(a, owner, 1)  # type: ignore[arg-type]
        cache.put(b, owner, 2)  # type: ignore[arg-type]
        assert cache.get(a, owner) == 1  # type: ignore[arg-type]
        cache.put(c, owner, 3)  # type: ignore[arg-type]
        assert cache.get(b, owner) is None  # type: ignore[arg-type]
        assert cache.get(a, owner) == 1  # type: ignore[arg-type]
        assert cache.get(c, owner) == 3  # type: ignore[arg-type]


class TestCalibratedCost:
    def test_scales_the_fallback_to_the_engine_count(self) -> None:
        engine = _Engine(chat=2)
        cost = calibrated_cost("abcdef", provider=engine)  # type: ignore[arg-type]
        assert fallback_tokens("abcdef") == 2
        assert cost("abcdef") == 2
        assert cost("abcdefabcdef") == 4
        assert engine.calls == [("chat", "abcdef")]

    def test_without_an_engine_answer_it_is_the_fallback(self) -> None:
        cost = calibrated_cost("abcdef", provider=_Engine(chat=None))  # type: ignore[arg-type]
        assert cost("abcdefghi") == fallback_tokens("abcdefghi")

    def test_empty_sample_is_the_fallback(self) -> None:
        cost = calibrated_cost("", provider=_Engine())  # type: ignore[arg-type]
        assert cost("abc") == 1
