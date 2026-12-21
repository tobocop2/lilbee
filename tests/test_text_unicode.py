"""Slugs and label checks for labels written in any script."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from lilbee.core.text import SLUG_MAX_BYTES, is_valid_label, make_slug

JAPANESE_PERSON = "豊田章男"
JAPANESE_ORG = "トヨタ自動車"
JAPANESE_PLACE = "東京"
JAPANESE_CITY = "北京"
JAPANESE_CHARACTER = "東"
KANA_PAIR = "ホー"
HIRAGANA_PAIR = "すし"
HANGUL_PAIR = "한국"
RUSSIAN_PLACE = "Москва"
RUSSIAN_PLACE_SLUG = "москва"
RUSSIAN_PERSON = "Сергей Королёв"
RUSSIAN_PERSON_SLUG = "сергей-королёв"
RUSSIAN_PAIR = "Юг"
ARABIC_PLACE = "القاهرة"
ARABIC_PERSON = "نجيب محفوظ"
ARABIC_PAIR = "ال"
HINDI_PLACE = "नई दिल्ली"
HINDI_KI = "कि"
HINDI_KU = "कु"
GREEK_PLACE = "Ελλάδα"
THAI_WORD = "สวัสดี"
COMBINING_ACUTE = "́"
HEART_EMOJI = "❤️"
AIRPLANE_EMOJI = "✈️"
GERMAN_PLACE = "München"
GERMAN_PLACE_SLUG = "münchen"
GERMAN_NAME = "Müller"
GERMAN_NAME_WITHOUT_UMLAUT = "Mller"
GERMAN_NAME_FOLDED = "Muller"
VS15 = unicodedata.lookup("VARIATION SELECTOR-15")
VS16 = unicodedata.lookup("VARIATION SELECTOR-16")
IDEOGRAPHIC_VS = unicodedata.lookup("VARIATION SELECTOR-17")
ZWJ = unicodedata.lookup("ZERO WIDTH JOINER")
GRAPHEME_JOINER = unicodedata.lookup("COMBINING GRAPHEME JOINER")
ENCLOSING_KEYCAP = unicodedata.lookup("COMBINING ENCLOSING KEYCAP")
HANGUL_FILLER = unicodedata.lookup("HANGUL FILLER")
HANGUL_CHOSEONG_FILLER = unicodedata.lookup("HANGUL CHOSEONG FILLER")
DEVANAGARI_QA = unicodedata.lookup("DEVANAGARI LETTER QA")
SUN = "☀"
RIGHT_ARROW = "→"
INFORMATION_SOURCE = unicodedata.lookup("INFORMATION SOURCE")
HAN_CHARACTER = "漢"
SANSKRIT_WORD = "क्षत्रिय"
THAI_TONE_WORD = "ที่"
THAI_ELDER_WORD = "ผู้ใหญ่"
A_ACUTE = "á"
DECOMPOSED_Q = f"q{COMBINING_ACUTE}"
DECOMPOSED_Q_BYTES = len(DECOMPOSED_Q.encode("utf-8"))


class TestSlugsInAnyScript:
    @pytest.mark.parametrize(
        "label",
        [
            JAPANESE_PERSON,
            JAPANESE_ORG,
            JAPANESE_PLACE,
            RUSSIAN_PLACE,
            RUSSIAN_PERSON,
            ARABIC_PLACE,
            ARABIC_PERSON,
            HINDI_PLACE,
            GREEK_PLACE,
        ],
    )
    def test_a_label_in_another_script_gets_a_slug_of_letters_digits_and_hyphens(
        self, label: str
    ) -> None:
        slug = make_slug(label)
        assert slug
        assert all(ch.isalnum() or ch == "-" or unicodedata.category(ch)[0] == "M" for ch in slug)

    def test_a_japanese_label_keeps_its_characters(self) -> None:
        assert make_slug(JAPANESE_PERSON) == JAPANESE_PERSON

    def test_a_label_in_cyrillic_is_lowercased_and_hyphenated(self) -> None:
        assert make_slug(RUSSIAN_PERSON) == RUSSIAN_PERSON_SLUG

    def test_composed_and_decomposed_input_give_one_slug(self) -> None:
        decomposed = unicodedata.normalize("NFD", GERMAN_PLACE)
        assert decomposed != GERMAN_PLACE
        assert make_slug(decomposed) == make_slug(GERMAN_PLACE) == GERMAN_PLACE_SLUG

    def test_diacritics_are_kept_so_names_that_differ_by_one_stay_apart(self) -> None:
        names = (GERMAN_NAME, GERMAN_NAME_WITHOUT_UMLAUT, GERMAN_NAME_FOLDED)
        assert len({make_slug(name) for name in names}) == len(names)

    def test_combining_marks_are_kept_so_a_hindi_label_keeps_its_vowel_signs(self) -> None:
        assert make_slug(HINDI_PLACE) == HINDI_PLACE.replace(" ", "-")

    def test_labels_that_differ_only_by_a_vowel_sign_stay_apart(self) -> None:
        assert make_slug(HINDI_KI) != make_slug(HINDI_KU)

    def test_a_long_label_in_a_three_byte_script_gets_a_slug_that_fits_a_file_name(
        self, tmp_path: Path
    ) -> None:
        slug = make_slug(JAPANESE_PERSON * 30)
        assert 0 < len(slug.encode("utf-8")) <= SLUG_MAX_BYTES
        assert slug == (JAPANESE_PERSON * 30)[: len(slug)]
        (tmp_path / f"{slug}.md").write_text("page", encoding="utf-8")

    def test_the_byte_cap_cuts_between_characters_and_leaves_no_trailing_hyphen(self) -> None:
        label = "a" * (SLUG_MAX_BYTES - 1) + " " + JAPANESE_PLACE
        assert make_slug(label) == "a" * (SLUG_MAX_BYTES - 1)

    def test_a_label_of_exactly_the_cap_is_not_cut(self) -> None:
        assert make_slug("a" * SLUG_MAX_BYTES) == "a" * SLUG_MAX_BYTES

    def test_the_path_encoding_of_a_slash_holds_in_any_script(self) -> None:
        assert make_slug(f"{RUSSIAN_PLACE}/{JAPANESE_PLACE}") == (
            f"{RUSSIAN_PLACE_SLUG}--{JAPANESE_PLACE}"
        )

    def test_a_label_of_only_punctuation_still_has_no_slug(self) -> None:
        assert make_slug("?! ...") == ""

    def test_a_bare_variation_selector_has_no_slug(self) -> None:
        assert make_slug(HEART_EMOJI) == ""

    def test_a_mark_whose_base_was_dropped_is_dropped_with_it(self) -> None:
        assert make_slug(f"{AIRPLANE_EMOJI} Trip notes") == "trip-notes"

    def test_a_leading_bare_mark_is_dropped(self) -> None:
        assert make_slug(f"{COMBINING_ACUTE}abc") == "abc"

    def test_a_mark_after_a_hyphen_is_dropped(self) -> None:
        assert make_slug(f"a -{COMBINING_ACUTE}b") == "a--b"

    def test_a_decomposed_accent_is_kept_with_its_letter(self) -> None:
        assert make_slug(f"cafe{COMBINING_ACUTE}") == unicodedata.normalize("NFC", "café")

    def test_stacked_marks_after_a_letter_are_all_kept(self) -> None:
        stacked = unicodedata.normalize("NFC", f"a{COMBINING_ACUTE * 2}")
        assert make_slug(stacked) == stacked

    def test_a_thai_word_keeps_its_vowel_and_tone_signs(self) -> None:
        assert make_slug(THAI_WORD) == THAI_WORD


class TestSlugCombiningSequences:
    @pytest.mark.parametrize(
        ("label", "slug"),
        [
            (f"a{HEART_EMOJI}", "a"),
            (f"Trip{AIRPLANE_EMOJI}", "trip"),
            (f"I{HEART_EMOJI}NY", "iny"),
            (f"5{SUN}{VS16}C", "5c"),
            (f"a.{COMBINING_ACUTE}b", "ab"),
            (f"a!{COMBINING_ACUTE}", "a"),
            (f"a{ZWJ}{COMBINING_ACUTE}", "a"),
            (f"x{RIGHT_ARROW}{COMBINING_ACUTE}y", "xy"),
            (f"{JAPANESE_PLACE}{HEART_EMOJI}", JAPANESE_PLACE),
        ],
        ids=ascii,
    )
    def test_a_mark_whose_base_was_dropped_never_survives(self, label: str, slug: str) -> None:
        assert make_slug(label) == slug

    @pytest.mark.parametrize(
        ("label", "slug"),
        [
            (f"a{VS15}", "a"),
            (f"{HAN_CHARACTER}{IDEOGRAPHIC_VS}", HAN_CHARACTER),
            (f"{INFORMATION_SOURCE}{VS16} Info", f"{INFORMATION_SOURCE}-info"),
        ],
        ids=ascii,
    )
    def test_a_variation_selector_never_survives(self, label: str, slug: str) -> None:
        assert make_slug(label) == slug

    def test_an_enclosing_mark_never_survives(self) -> None:
        assert make_slug(f"1{VS16}{ENCLOSING_KEYCAP} First") == "1-first"

    @pytest.mark.parametrize(
        ("label", "slug"),
        [(HANGUL_FILLER, ""), (f"a{HANGUL_FILLER}b", "ab"), (HANGUL_CHOSEONG_FILLER, "")],
        ids=ascii,
    )
    def test_a_default_ignorable_letter_never_survives(self, label: str, slug: str) -> None:
        assert make_slug(label) == slug

    def test_a_dropped_joiner_leaves_nfc(self) -> None:
        assert make_slug(f"a{GRAPHEME_JOINER}{COMBINING_ACUTE}") == A_ACUTE

    @pytest.mark.parametrize(
        ("label", "slug"),
        [
            (SANSKRIT_WORD, SANSKRIT_WORD),
            (DEVANAGARI_QA, unicodedata.normalize("NFC", DEVANAGARI_QA)),
            (THAI_TONE_WORD, THAI_TONE_WORD),
            (THAI_ELDER_WORD, THAI_ELDER_WORD),
        ],
        ids=ascii,
    )
    def test_marks_of_devanagari_and_thai_stay_on_their_base(self, label: str, slug: str) -> None:
        assert slug
        assert make_slug(label) == slug

    @pytest.mark.parametrize(
        ("label", "slug"),
        [
            (DECOMPOSED_Q * 150, DECOMPOSED_Q * (SLUG_MAX_BYTES // DECOMPOSED_Q_BYTES)),
            ("a" * (SLUG_MAX_BYTES - 1) + DECOMPOSED_Q, "a" * (SLUG_MAX_BYTES - 1)),
        ],
        ids=["decomposed-q-x150", "a-x199-then-decomposed-q"],
    )
    def test_the_byte_cap_never_splits_a_sequence(self, label: str, slug: str) -> None:
        assert make_slug(label) == slug


class TestLabelLengthByScript:
    @pytest.mark.parametrize(
        "label",
        [JAPANESE_PLACE, JAPANESE_CITY, KANA_PAIR, HIRAGANA_PAIR, HANGUL_PAIR],
        ids=repr,
    )
    def test_a_two_character_label_in_han_kana_or_hangul_is_valid(self, label: str) -> None:
        assert is_valid_label(label) is True

    @pytest.mark.parametrize("label", ["ab", RUSSIAN_PAIR, ARABIC_PAIR], ids=repr)
    def test_a_two_character_label_in_an_alphabet_is_invalid(self, label: str) -> None:
        assert is_valid_label(label) is False

    @pytest.mark.parametrize(
        "label", [HINDI_PLACE, ARABIC_PLACE, RUSSIAN_PLACE, GREEK_PLACE, JAPANESE_ORG], ids=repr
    )
    def test_a_label_in_another_script_is_valid(self, label: str) -> None:
        assert is_valid_label(label) is True

    def test_a_single_han_character_is_invalid(self) -> None:
        assert is_valid_label(JAPANESE_CHARACTER) is False

    @pytest.mark.parametrize(
        "label",
        ["\uf900\uf901", "ｱｲ", "々々"],
        ids=["compatibility-ideographs", "halfwidth-katakana", "iteration-mark"],
    )
    def test_a_two_character_label_in_a_logographic_script_is_valid_whatever_its_name(
        self, label: str
    ) -> None:
        """The Unicode Script property decides, not the start of the character name."""
        assert not unicodedata.name(label[0]).startswith(("CJK UNIFIED", "HIRAGANA", "KATAKANA"))
        assert is_valid_label(label) is True

    @pytest.mark.parametrize(
        "filler", ["\u3164", "\u115f", "\uffa0"], ids=["u3164", "u115f", "uffa0"]
    )
    def test_a_label_of_default_ignorable_letters_is_invalid(self, filler: str) -> None:
        label = filler * 3
        assert label.isalpha() and label[0].isalpha()
        assert make_slug(label) == ""
        assert is_valid_label(label) is False
