"""Script-independent token estimates."""

from __future__ import annotations

import pytest

from lilbee.core.tokens import (
    BUDGET_CHARS_PER_TOKEN,
    PROSE_CHARS_PER_TOKEN,
    TextWeight,
    cut_to_tokens,
    estimate_tokens,
    measure_text,
)

_ONE_TOKEN_PER_CHARACTER = {
    "japanese": "東京の人口は約1400万人で、日本の首都として政治と経済の中心になっています。",
    "chinese": "北京的人口约为2189万人,是中国的首都和政治文化中心。",
    "korean": "서울의 인구는 약 천만 명이며 대한민국의 수도입니다.",
    "thai": "กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย",
}


class TestEstimateTokens:
    @pytest.mark.parametrize(
        ("text", "tokens"),
        [("", 1), ("abc", 1), ("abcd", 2), ("a" * 9, 3), ("a" * 10, 4)],
    )
    def test_latin_text_costs_a_token_per_three_characters_and_at_least_one(
        self, text: str, tokens: int
    ) -> None:
        assert estimate_tokens(text) == tokens

    def test_accented_latin_costs_one_unit_per_character_not_per_byte(self) -> None:
        assert estimate_tokens("ä" * 9) == 3
        assert estimate_tokens("é" * 9) == estimate_tokens("e" * 9)

    @pytest.mark.parametrize("script", sorted(_ONE_TOKEN_PER_CHARACTER))
    def test_a_script_of_one_token_per_character_never_reads_below_its_length(
        self, script: str
    ) -> None:
        text = _ONE_TOKEN_PER_CHARACTER[script]
        wide_characters = sum(1 for character in text if not character.isascii())
        assert wide_characters > 0
        assert estimate_tokens(text) >= wide_characters

    def test_each_han_character_costs_one_token(self) -> None:
        assert estimate_tokens("東京") == 2

    def test_a_character_beyond_the_bmp_costs_three_tokens(self) -> None:
        assert estimate_tokens("😀") == 3
        assert estimate_tokens("😀😀") == 6

    def test_hebrew_costs_its_two_utf8_bytes_over_three(self) -> None:
        assert estimate_tokens("שלום") == 3

    def test_the_prose_ratio_changes_latin_text_and_leaves_other_scripts(self) -> None:
        assert estimate_tokens("a" * 8, PROSE_CHARS_PER_TOKEN) == 2
        assert estimate_tokens("a" * 8, BUDGET_CHARS_PER_TOKEN) == 3
        assert estimate_tokens("東京" * 4, PROSE_CHARS_PER_TOKEN) == estimate_tokens("東京" * 4)

    def test_a_lone_surrogate_does_not_raise(self) -> None:
        assert estimate_tokens("a\ud800") >= 1


class TestMeasureText:
    def test_ascii_is_all_latin(self) -> None:
        assert measure_text("hello") == TextWeight(latin_chars=5, other_units=0)

    def test_mixed_text_splits_latin_characters_from_other_units(self) -> None:
        assert measure_text("gpuを使う") == TextWeight(latin_chars=3, other_units=9)

    def test_weights_add_per_field(self) -> None:
        assert TextWeight(1, 2) + TextWeight(3, 4) == TextWeight(4, 6)

    def test_the_prose_ratio_of_a_weight_matches_the_estimate_of_its_text(self) -> None:
        text = "report 東京 ä"
        assert measure_text(text).tokens(PROSE_CHARS_PER_TOKEN) == estimate_tokens(
            text, PROSE_CHARS_PER_TOKEN
        )


class TestCutToTokens:
    def test_a_text_within_the_limit_is_returned_whole(self) -> None:
        assert cut_to_tokens("abcdef", 2) == "abcdef"

    def test_latin_text_is_cut_at_three_characters_per_token(self) -> None:
        assert cut_to_tokens("a" * 30, 4) == "a" * 12

    def test_han_text_is_cut_at_one_character_per_token(self) -> None:
        assert cut_to_tokens("東京の人口" * 10, 7) == ("東京の人口" * 10)[:7]

    @pytest.mark.parametrize("script", sorted(_ONE_TOKEN_PER_CHARACTER))
    def test_the_cut_holds_the_limit_and_one_more_character_would_not(self, script: str) -> None:
        text = _ONE_TOKEN_PER_CHARACTER[script] * 4
        cut = cut_to_tokens(text, 20)
        assert estimate_tokens(cut) <= 20
        assert estimate_tokens(text[: len(cut) + 1]) > 20

    def test_the_prose_ratio_keeps_more_latin_text(self) -> None:
        assert cut_to_tokens("a" * 30, 4, PROSE_CHARS_PER_TOKEN) == "a" * 16
