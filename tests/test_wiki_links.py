"""Tests for the ``[[wiki link]]`` rewriter."""

from __future__ import annotations

import pytest

from lilbee.wiki.links import apply_rewriter, compile_rewriter, rewrite_wiki_links


class TestEmptyAndNoop:
    def test_empty_content_returns_empty(self) -> None:
        assert rewrite_wiki_links("", {"tire pressure": "tire-pressure"}) == ""

    def test_empty_surface_map_returns_content_unchanged(self) -> None:
        assert rewrite_wiki_links("tire pressure matters", {}) == "tire pressure matters"

    def test_no_matches_leaves_content_unchanged(self) -> None:
        content = "The quick brown fox jumps over the lazy dog.\n"
        assert rewrite_wiki_links(content, {"tire pressure": "tire-pressure"}) == content

    def test_apply_rewriter_short_circuits_on_empty_content(self) -> None:
        """Batch callers that reuse a compiled rewriter across many pages
        can still pass through empty content without index errors.
        """
        rewriter = compile_rewriter({"tire pressure": "tire-pressure"})
        assert rewriter is not None
        assert apply_rewriter("", rewriter) == ""


class TestBasicRewriting:
    def test_single_occurrence_gets_linked(self) -> None:
        result = rewrite_wiki_links(
            "Check tire pressure daily.", {"tire pressure": "tire-pressure"}
        )
        assert result == "Check [[tire-pressure]] daily."

    def test_case_insensitive_match(self) -> None:
        result = rewrite_wiki_links("Tire Pressure matters.", {"tire pressure": "tire-pressure"})
        assert result == "[[tire-pressure]] matters."

    def test_multiple_occurrences_all_rewritten(self) -> None:
        result = rewrite_wiki_links(
            "tire pressure affects handling. Check tire pressure often.",
            {"tire pressure": "tire-pressure"},
        )
        assert result == ("[[tire-pressure]] affects handling. Check [[tire-pressure]] often.")

    def test_trailing_newline_preserved(self) -> None:
        result = rewrite_wiki_links("tire pressure\n", {"tire pressure": "tire-pressure"})
        assert result == "[[tire-pressure]]\n"

    def test_no_trailing_newline_preserved(self) -> None:
        result = rewrite_wiki_links("tire pressure", {"tire pressure": "tire-pressure"})
        assert result == "[[tire-pressure]]"


class TestBoundaryConditions:
    def test_does_not_match_inside_word(self) -> None:
        # "fordham" should not link to slug "ford"
        result = rewrite_wiki_links("Visit fordham.edu", {"ford": "ford"})
        assert result == "Visit fordham.edu"

    def test_does_not_match_inside_existing_link(self) -> None:
        content = "See [[tire-pressure]] for details."
        result = rewrite_wiki_links(content, {"tire-pressure": "tire-pressure"})
        assert result == content

    def test_longest_surface_wins(self) -> None:
        # "ford motor company" must beat "ford" when both are in the map.
        result = rewrite_wiki_links(
            "ford motor company makes cars.",
            {"ford": "ford", "ford motor company": "ford-motor-company"},
        )
        assert result == "[[ford-motor-company]] makes cars."

    def test_possessive_not_treated_as_part_of_surface(self) -> None:
        result = rewrite_wiki_links("Ford's mission statement", {"ford": "ford"})
        assert result == "[[ford]]'s mission statement"


class TestScriptsWithoutSpaces:
    def test_japanese_name_followed_by_particle_links(self) -> None:
        result = rewrite_wiki_links("豊田章男は東京で会社を設立した。", {"豊田章男": "toyoda-akio"})
        assert result == "[[toyoda-akio]]は東京で会社を設立した。"

    def test_name_preceded_by_text_links(self) -> None:
        result = rewrite_wiki_links("創業者の豊田章男", {"豊田章男": "toyoda-akio"})
        assert result == "創業者の[[toyoda-akio]]"

    def test_longer_name_wins_over_name_inside_it(self) -> None:
        surfaces = {"東京": "tokyo", "東京大学": "university-of-tokyo"}
        result = rewrite_wiki_links("東京大学は有名だ", surfaces)
        assert result == "[[university-of-tokyo]]は有名だ"

    def test_katakana_name_ending_in_prolonged_sound_mark_links(self) -> None:
        result = rewrite_wiki_links("コンピューターは便利", {"コンピューター": "computer"})
        assert result == "[[computer]]は便利"

    def test_thai_name_links_inside_running_text(self) -> None:
        result = rewrite_wiki_links("ฉันไปกรุงเทพมหานครวันนี้", {"กรุงเทพมหานคร": "bangkok"})
        assert result == "ฉันไป[[bangkok]]วันนี้"

    @pytest.mark.parametrize(
        "text",
        [
            "東京大阪名古屋",
            "ひらがなのもじ",
            "カタカナモジ",
            "กรุงเทพมหานคร",
            "ກຸງເທບມະຫານະຄອນ",
            "ភ្នំពេញរាជធានី",
            "မြန်မာနိုင်ငံ",
            "𗀀𗀁𗀂𗀃𗀄",
            "ᨠᨡᨣᨤᨥ",
            "ᥐᥑᥒᥓᥔ",
            "ᦀᦁᦂᦃᦄ",
            "ꀀꀁꀂꀃꀄ",
            "ㄅㄆㄇㄈㄉ",
        ],
    )
    def test_name_inside_text_of_a_script_without_spaces_links(self, text: str) -> None:
        name = text[1:3]
        result = rewrite_wiki_links(text, {name: "name"})
        assert result == f"{text[0]}[[name]]{text[3:]}"

    @pytest.mark.parametrize("text", ["한국어이름입니다", "имяслово", "ελληνικά"])
    def test_name_inside_text_of_a_spaced_script_stays_unlinked(self, text: str) -> None:
        assert rewrite_wiki_links(text, {text[1:3]: "name"}) == text

    def test_latin_name_does_not_link_inside_longer_word(self) -> None:
        result = rewrite_wiki_links("A category of cats", {"cat": "cat"})
        assert result == "A category of cats"

    def test_latin_name_next_to_han_text_still_needs_a_boundary(self) -> None:
        result = rewrite_wiki_links("category東京", {"cat": "cat", "東京": "tokyo"})
        assert result == "category[[tokyo]]"

    def test_mixed_name_checks_each_edge_by_its_own_script(self) -> None:
        result = rewrite_wiki_links("GPT東京は", {"東京": "tokyo", "GPT東京": "gpt-tokyo"})
        assert result == "[[gpt-tokyo]]は"

    def test_name_inside_existing_link_stays_unlinked(self) -> None:
        content = "[[東京]]は大きい"
        assert rewrite_wiki_links(content, {"東京": "tokyo"}) == content

    def test_page_does_not_link_to_itself(self) -> None:
        surfaces = {"東京": "tokyo", "大阪": "osaka"}
        result = rewrite_wiki_links("東京と大阪", surfaces, skip_slug="tokyo")
        assert result == "東京と[[osaka]]"


class TestSkipRegions:
    def test_frontmatter_not_rewritten(self) -> None:
        content = (
            "---\ntitle: tire pressure\nslug: tire-pressure\n---\nCheck tire pressure daily.\n"
        )
        result = rewrite_wiki_links(content, {"tire pressure": "tire-pressure"})
        # Frontmatter lines untouched, body line rewritten.
        assert "title: tire pressure" in result
        assert "slug: tire-pressure" in result
        assert "Check [[tire-pressure]] daily." in result

    def test_code_fence_not_rewritten(self) -> None:
        content = "Before fence.\n```\ntire pressure in code\n```\nAfter fence tire pressure.\n"
        result = rewrite_wiki_links(content, {"tire pressure": "tire-pressure"})
        assert "tire pressure in code" in result
        assert "After fence [[tire-pressure]]." in result

    def test_tilde_code_fence_not_rewritten(self) -> None:
        """Tilde-delimited code fences are recognized by CommonMark just like backtick
        fences. The rewriter must skip both so a ``~~~``-wrapped code sample doesn't
        get its content turned into ``[[links]]``."""
        content = "Before fence.\n~~~\ntire pressure in code\n~~~\nAfter fence tire pressure.\n"
        result = rewrite_wiki_links(content, {"tire pressure": "tire-pressure"})
        assert "tire pressure in code" in result
        assert "After fence [[tire-pressure]]." in result

    def test_nested_code_fences_toggle_correctly(self) -> None:
        content = (
            "Outside tire pressure.\n"
            "```\n"
            "inside tire pressure\n"
            "```\n"
            "Between tire pressure.\n"
            "```python\n"
            "tire pressure = 42\n"
            "```\n"
            "End tire pressure.\n"
        )
        result = rewrite_wiki_links(content, {"tire pressure": "tire-pressure"})
        # Code contents untouched.
        assert "inside tire pressure" in result
        assert "tire pressure = 42" in result
        # Three body occurrences rewritten.
        assert result.count("[[tire-pressure]]") == 3

    def test_citation_block_not_rewritten(self) -> None:
        content = (
            "body has tire pressure.\n"
            "\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            '[^src1]: manual.pdf, excerpt: "check tire pressure"\n'
        )
        result = rewrite_wiki_links(content, {"tire pressure": "tire-pressure"})
        assert "body has [[tire-pressure]]." in result
        assert 'excerpt: "check tire pressure"' in result

    def test_horizontal_rule_in_body_not_treated_as_frontmatter_close(self) -> None:
        # A body that doesn't start with '---' means '---' later is just a <hr>, not a
        # frontmatter terminator. Nothing before or after should stop being rewritten.
        content = "tire pressure above.\n\n---\n\ntire pressure below.\n"
        result = rewrite_wiki_links(content, {"tire pressure": "tire-pressure"})
        assert result.count("[[tire-pressure]]") == 2


class TestSpacedEdgesFollowTheWordRule:
    @pytest.mark.parametrize(
        ("content", "surfaces", "expected"),
        [
            ("cafe\u0301 and cafe", {"cafe": "cafe"}, "[[cafe]]\u0301 and [[cafe]]"),
            ("\u0301cafe", {"cafe": "cafe"}, "\u0301[[cafe]]"),
            ("दिल्लीं में", {"दिल्ली": "delhi"}, "[[delhi]]ं में"),
            ("मैंदिल्ली", {"दिल्ली": "delhi"}, "मैं[[delhi]]"),
            ("القاهرةَ هنا", {"القاهرة": "cairo"}, "[[cairo]]َ هنا"),
            ("cat\u20dd x", {"cat": "cat"}, "[[cat]]\u20dd x"),
        ],
    )
    def test_combining_mark_next_to_a_spaced_name_is_not_a_word_character(
        self, content: str, surfaces: dict[str, str], expected: str
    ) -> None:
        assert rewrite_wiki_links(content, surfaces) == expected

    @pytest.mark.parametrize(
        ("content", "surfaces"),
        [
            ("x² + y", {"x": "x"}),
            ("m² area", {"m": "m"}),
            ("H₂O is water", {"h": "h"}),
            ("cm½ here", {"cm": "cm"}),
        ],
    )
    def test_superscript_subscript_or_fraction_next_to_a_spaced_name_is_a_word_character(
        self, content: str, surfaces: dict[str, str]
    ) -> None:
        assert rewrite_wiki_links(content, surfaces) == content

    def test_circled_digits_at_a_spaced_name_edge_are_word_characters(self) -> None:
        assert rewrite_wiki_links("①②③", {"①②": "circled"}) == "①②③"

    def test_zero_width_non_joiner_after_a_spaced_name_is_not_a_word_character(self) -> None:
        assert rewrite_wiki_links("می\u200cروم", {"می": "mi"}) == "[[mi]]\u200cروم"

    def test_short_lowercase_name_does_not_beat_a_longer_uppercase_name(self) -> None:
        surfaces = {"ford": "ford", "FORD MOTOR COMPANY": "fmc"}
        assert rewrite_wiki_links("FORD MOTOR COMPANY", surfaces) == "[[fmc]]"

    def test_spaced_name_does_not_link_after_a_word_character(self) -> None:
        assert rewrite_wiki_links("bobcat and cat", {"cat": "cat"}) == "bobcat and [[cat]]"

    @pytest.mark.parametrize(
        ("content", "surfaces"),
        [("xA東京は", {"A東京": "a-tokyo"}), ("東京Gx", {"東京G": "tokyo-g"})],
    )
    def test_name_edge_is_decided_by_its_own_first_and_last_character(
        self, content: str, surfaces: dict[str, str]
    ) -> None:
        assert rewrite_wiki_links(content, surfaces) == content

    def test_name_without_spaces_links_between_latin_letters(self) -> None:
        assert rewrite_wiki_links("X東京X", {"東京": "tokyo"}) == "X[[tokyo]]X"

    def test_name_with_regex_metacharacters_matches_only_itself(self) -> None:
        assert rewrite_wiki_links("a.b and axb", {"a.b": "ab"}) == "[[ab]] and axb"

    def test_name_without_spaces_links_in_the_body_only(self) -> None:
        content = "---\ntitle: 東京\n---\n```\n東京と大阪\n```\n東京と大阪\n"
        expected = "---\ntitle: 東京\n---\n```\n東京と大阪\n```\n[[tokyo]]と[[osaka]]\n"
        assert rewrite_wiki_links(content, {"東京": "tokyo", "大阪": "osaka"}) == expected
