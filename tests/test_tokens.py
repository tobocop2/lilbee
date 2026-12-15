"""Token estimates: a UTF-8 bytes bound for non-Latin text, a character rule for Latin."""

from __future__ import annotations

import pytest

from lilbee.core.tokens import (
    BUDGET_CHARS_PER_TOKEN,
    PROSE_CHARS_PER_TOKEN,
    TextWeight,
    cut_to_tokens,
    estimate_tokens,
    measure_text,
    sizing_tokens,
)

_SCRIPT_SAMPLES = {
    "japanese": "東京の人口は約1400万人で、日本の首都として政治と経済の中心になっています。",
    "chinese": "北京的人口约为2189万人,是中国的首都和政治文化中心。",
    "korean": "서울의 인구는 약 천만 명이며 대한민국의 수도입니다.",
    "thai": "กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย",
    "russian": "Комитет рассмотрел годовой бюджет.",
    "hebrew": "הוועדה בחנה את התקציב השנתי.",
}


def _non_ascii_bytes(text: str) -> int:
    return sum(len(character.encode("utf-8")) for character in text if not character.isascii())


class TestEstimateTokens:
    @pytest.mark.parametrize(
        ("text", "tokens"),
        [("", 1), ("abc", 1), ("abcd", 2), ("a" * 9, 3), ("a" * 10, 4)],
    )
    def test_ascii_text_costs_a_token_per_three_characters_and_at_least_one(
        self, text: str, tokens: int
    ) -> None:
        assert estimate_tokens(text) == tokens

    @pytest.mark.parametrize(
        ("character", "tokens"),
        [("ɐ", 2), ("д", 2), ("Ω", 2), ("ש", 2), ("ع", 2), ("東", 3), ("한", 3)],
    )
    def test_a_non_latin_character_costs_its_utf8_bytes(self, character: str, tokens: int) -> None:
        assert estimate_tokens(character * 6) == 6 * tokens

    @pytest.mark.parametrize("character", ["é", "ÿ", "ß", "ɏ"])
    def test_an_accented_latin_character_costs_a_third_of_a_token_like_ascii(
        self, character: str
    ) -> None:
        assert estimate_tokens(character * 6) == 2
        assert estimate_tokens("Gemüse" * 3) == estimate_tokens("Gemuse" * 3)

    def test_a_two_byte_script_costs_two_tokens_a_character(self) -> None:
        assert estimate_tokens("Привет") == 12
        assert estimate_tokens("שלום") == 8

    def test_a_character_beyond_the_bmp_costs_four_tokens(self) -> None:
        assert estimate_tokens("😀") == 4
        assert estimate_tokens("😀😀") == 8

    @pytest.mark.parametrize("script", sorted(_SCRIPT_SAMPLES))
    def test_a_non_ascii_text_never_reads_below_its_utf8_bytes(self, script: str) -> None:
        text = _SCRIPT_SAMPLES[script]
        assert _non_ascii_bytes(text) > 0
        assert estimate_tokens(text) >= _non_ascii_bytes(text)

    def test_the_prose_ratio_rounds_ascii_down(self) -> None:
        assert estimate_tokens("a" * 8, PROSE_CHARS_PER_TOKEN) == 2
        assert estimate_tokens("a" * 11, PROSE_CHARS_PER_TOKEN) == 2
        assert estimate_tokens("abc", PROSE_CHARS_PER_TOKEN) == 1

    def test_the_budget_ratio_rounds_ascii_up(self) -> None:
        assert estimate_tokens("a" * 8, BUDGET_CHARS_PER_TOKEN) == 3
        assert estimate_tokens("a" * 7, BUDGET_CHARS_PER_TOKEN) == 3

    def test_the_ratio_leaves_non_ascii_text_alone(self) -> None:
        assert estimate_tokens("東京" * 4, PROSE_CHARS_PER_TOKEN) == estimate_tokens("東京" * 4)

    def test_a_lone_surrogate_costs_its_three_bytes(self) -> None:
        assert estimate_tokens("a\ud800") == 4


class TestMeasureText:
    def test_ascii_is_all_latin(self) -> None:
        assert measure_text("hello") == TextWeight(latin_chars=5, other_units=0)

    def test_mixed_text_splits_latin_characters_from_other_bytes(self) -> None:
        assert measure_text("gpuを使う") == TextWeight(latin_chars=3, other_units=9)

    def test_accented_latin_is_counted_by_characters(self) -> None:
        assert measure_text("café") == TextWeight(latin_chars=4, other_units=0)

    def test_the_latin_range_ends_below_u0250(self) -> None:
        assert measure_text("ɏɐ") == TextWeight(latin_chars=1, other_units=2)

    def test_weights_add_per_field(self) -> None:
        assert TextWeight(1, 2) + TextWeight(3, 4) == TextWeight(4, 6)

    def test_a_weight_rounds_ascii_up_where_the_prose_estimate_rounds_down(self) -> None:
        assert measure_text("a" * 7).tokens(PROSE_CHARS_PER_TOKEN) == 2
        assert estimate_tokens("a" * 7, PROSE_CHARS_PER_TOKEN) == 1

    def test_a_weight_adds_its_latin_share_to_its_bytes(self) -> None:
        assert TextWeight(latin_chars=4, other_units=9).tokens() == 11


class TestCutToTokens:
    def test_a_text_within_the_limit_is_returned_whole(self) -> None:
        assert cut_to_tokens("abcdef", 2) == "abcdef"

    def test_ascii_text_is_cut_at_three_characters_per_token(self) -> None:
        assert cut_to_tokens("a" * 30, 4) == "a" * 12

    def test_han_text_is_cut_at_three_tokens_a_character(self) -> None:
        assert cut_to_tokens("東京の人口" * 10, 7) == "東京"

    @pytest.mark.parametrize("script", sorted(_SCRIPT_SAMPLES))
    def test_the_cut_holds_the_limit_and_one_more_character_would_not(self, script: str) -> None:
        text = _SCRIPT_SAMPLES[script] * 4
        cut = cut_to_tokens(text, 20)
        assert estimate_tokens(cut) <= 20
        assert estimate_tokens(text[: len(cut) + 1]) > 20

    def test_a_limit_below_the_first_character_cuts_to_nothing(self) -> None:
        assert cut_to_tokens("東京", 2) == ""

    def test_the_prose_ratio_keeps_more_ascii_text(self) -> None:
        assert cut_to_tokens("a" * 30, 4, PROSE_CHARS_PER_TOKEN) == "a" * 16


class TestSizingTokens:
    @pytest.mark.parametrize(
        ("text", "tokens"),
        [
            ("", 1),
            ("a" * 9, 3),
            ("ä" * 3, 1),
            ("ɏ" * 3, 1),
            ("д" * 3, 2),
            ("東京", 2),
            ("😀", 3),
            ("a" * 4, 2),
            ("東京a", 3),
        ],
    )
    def test_a_latin_character_is_a_third_and_others_a_third_of_their_bytes(
        self, text: str, tokens: int
    ) -> None:
        assert sizing_tokens(text) == tokens

    def test_sizing_reads_below_the_bound_for_cjk(self) -> None:
        text = _SCRIPT_SAMPLES["japanese"]
        assert sizing_tokens(text) < estimate_tokens(text)
