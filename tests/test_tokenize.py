"""Tests for the RAG query tokenizer and IDF weights."""

import math
import re

import pytest

from lilbee.retrieval.query.tokenize import _idf_weights, _tokenize


class TestTokenize:
    def test_keeps_single_character_terms(self) -> None:
        assert "c" in _tokenize("How do I use C for this?")

    def test_keeps_hyphen_split_letters_and_digits(self) -> None:
        assert _tokenize("W-2") == ["w", "2"]

    def test_drops_empty_fragments(self) -> None:
        assert _tokenize("") == []
        assert _tokenize("...") == []

    def test_splits_a_japanese_question_into_terms(self) -> None:
        terms = set(_tokenize("東京の人口は何人ですか"))
        assert {"東京", "人口", "何人"} <= terms
        assert len(terms) >= 3

    def test_splits_a_chinese_question_into_terms(self) -> None:
        terms = set(_tokenize("北京的人口是多少"))
        assert {"北京", "人口", "多少"} <= terms

    def test_a_term_of_the_question_is_found_in_text_that_names_the_subject_only(self) -> None:
        question = set(_tokenize("東京の人口は何人ですか"))
        assert question & set(_tokenize("東京の人口は約1400万人です"))
        assert not question & set(_tokenize("大阪の天気は晴れでした"))

    def test_keeps_latin_words_whole_inside_cjk_text(self) -> None:
        assert _tokenize("GPU を使う方法") == ["gpu", "を使", "使う", "う方", "方法"]
        assert _tokenize("gpuを使う") == ["gpu", "を使", "使う"]

    def test_one_cjk_character_is_one_term(self) -> None:
        assert _tokenize("猫") == ["猫"]

    def test_cjk_punctuation_alone_is_no_term(self) -> None:
        assert _tokenize("。、「」") == []

    def test_a_cjk_run_is_split_at_each_word_boundary_of_the_text(self) -> None:
        assert _tokenize("猫 犬") == ["猫", "犬"]
        assert _tokenize("人口、東京") == ["人口", "東京"]

    @pytest.mark.parametrize(
        "text",
        ["The committee approved it", "Die Straße wurde erneuert", "Это тест", "W-2 form"],
    )
    def test_non_cjk_text_is_split_on_non_word_characters_only(self, text: str) -> None:
        assert _tokenize(text) == [word for word in re.split(r"\W+", text.lower()) if word]


class TestTokenizeJoinedWords:
    def test_tokenize_keeps_a_joined_word(self) -> None:
        word = "می‌خواهم"
        assert _tokenize(f"{word} کتاب") == [word, "کتاب"]

    def test_tokenize_keeps_marks_and_underscores(self) -> None:
        assert _tokenize("हिंदी snake_case") == ["हिंदी", "snake_case"]

    def test_tokenize_keeps_underscores_in_a_text_with_a_joiner(self) -> None:
        word = "a‌b"
        assert _tokenize(f"snake_case {word}") == ["snake_case", word]

    def test_tokenize_drops_a_lone_joiner(self) -> None:
        assert _tokenize("ab ‌ cd") == ["ab", "cd"]


class TestIdfWeights:
    def test_caps_single_character_weight(self) -> None:
        weights = _idf_weights({"s", "deploy"}, [{"deploy"}, set(), set(), set(), set(), set()])
        assert weights["s"] == pytest.approx(1.0)
        assert weights["deploy"] == pytest.approx(math.log(6 / 2))

    def test_leaves_small_single_character_weight_uncapped(self) -> None:
        weights = _idf_weights({"r"}, [{"r"}, {"other"}, {"filler"}])
        assert weights["r"] == pytest.approx(math.log(3 / 2))
