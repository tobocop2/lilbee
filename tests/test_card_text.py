"""What is left of a stranger's model card after cleaning."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterator

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from markdown_it import MarkdownIt
from markdown_it.token import Token

from lilbee.catalog import card_text
from lilbee.catalog.card_text import bound_blocks, clean_card, clean_line


@pytest.mark.parametrize(
    ("card", "cleaned"),
    [
        ("Intro ![logo](http://x/y.png) text.", "Intro text."),
        ("![a][ref]\n\nBody\n\n[ref]: http://x/y.png", "Body"),
        ('<p align="center">\n  <img src="x.png">\n</p>\n\nBody', "Body"),
        ('<div align="center">\n    <b>Big</b> model\n</div>', "Big model"),
        ('See <a href="http://x">the docs</a>.', "See the docs."),
        ("one<br>two", "one two"),
        ("[ ](http://x) after", "after"),
        ("A title on\ntwo lines\n===", "# A title on two lines"),
        ("<!-- a note\nover two lines -->\n\nBody", "Body"),
        ("[![badge](http://x/b.svg)](http://x) [docs](http://x)", "[docs](http://x)"),
        ('<script>\nalert("x")\n</script>\n\nBody', "Body"),
        ("<style>\nbody { color: red }\n</style>\n\nBody", "Body"),
        ("- item with <span>tag</span>\n> quote <i>too</i>", "- item with tag\n\n> quote too"),
        ("| a | <b>b</b> |\n|---|---|\n| <td>c</td> | d |", "| a | b |\n| -- | -- |\n| c | d |"),
        ("# Title <sup>1</sup>", "# Title 1"),
        ("    <b>indented code</b>", "```\n<b>indented code</b>\n```"),
        ("```\nnever closed", "```\nnever closed\n```"),
        ("caf<b>\u00e9</b> au![x](y)lait", "caf\u00e9 aulait"),
        ("![a [docs](http://x) b](y.png)\n\nBody", "Body"),
        ("![a](x) one\n![a](x) two\n\n![a](x) three", "one\ntwo\n\nthree"),
    ],
)
def test_images_and_tags_leave_and_their_text_stays(card: str, cleaned: str) -> None:
    assert clean_card(card) == cleaned


@pytest.mark.parametrize(
    "card",
    [
        "Run `<img src=x>` to see it.",
        "```\n<img src=x> ![a](b)\n```",
        "A list:\n\n- ```\n  <br>\n  ```",
        "a < b and c > d",
        "Use <https://example.com> here.",
    ],
)
def test_code_and_plain_angle_brackets_are_kept(card: str) -> None:
    assert clean_card(card) == card.strip()


@pytest.mark.parametrize(
    "unseen",
    [
        "\x1b",
        "\x07",
        "\x00",
        "\x9b",
        "\x7f",
        "\u202e",
        "\u2066",
        "\u200e",
        "\u200f",
        "\u061c",
        "\u200b",
        "\ufeff",
        "\u00ad",
        "\U000e0041",
        "\U000e0001",
        "\u3164",
        "&#27;",
        "&#x202E;",
        "&#8238;",
        "&rlm;",
        "&lrm;",
        "&#xE0041;",
        "&#x2&#x7f;02E;",
        "&#x20\x012E;",
    ],
)
def test_unseen_characters_never_reach_the_screen(unseen: str) -> None:
    for card in (f"safe{unseen}text", f"`safe{unseen}text`", f"```\nsafe{unseen}text\n```"):
        assert _unseen(clean_card(card)) == []


@pytest.mark.parametrize(
    "card",
    [
        "!<b></b>[x](http://e/t.png)",
        "!<!-- -->[x](http://e/t.png)",
        "<<b></b>script>alert(1)<<b></b>/script>",
        "<<i></i>img src=x onerror=alert(1)>",
        "<div>!<b></b>[x](http://e/t.png)</div>",
        "# !<b></b>[x](http://e/t.png)",
        "| a |\n|---|\n| !<b></b>[x](y.png) |",
        "!\u200b[x](http://e/t.png)",
        "&#33;[x](http://e/t.png)",
        "&lt;img src=x&gt;",
    ],
)
def test_cleaning_never_builds_an_image_or_a_tag(card: str) -> None:
    cleaned = clean_card(card)
    assert _live(cleaned) == []
    assert clean_card(cleaned) == cleaned


@pytest.mark.parametrize(
    "text",
    [
        "\U0001f469\u200d\u2695\ufe0f",
        "\u0645\u06cc\u200c\u0631\u0648\u0645",
        "\u0915\u094d\u200d\u0937",
    ],
    ids=["emoji", "persian", "devanagari"],
)
def test_a_joiner_between_two_letters_stays(text: str) -> None:
    assert clean_card(text) == text


@pytest.mark.parametrize(
    "card", ["a\u200db", "\u200dx\u00e9", "x\u00e9\u200c", "\u00e9\u200d\u200d\u00e9"]
)
def test_a_joiner_that_changes_no_shape_leaves(card: str) -> None:
    assert not {"\u200c", "\u200d"} & set(clean_card(card))


def test_a_card_written_as_code_keeps_its_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(card_text, "_ITEM_LIMIT", 1)
    assert clean_card("- a\n- b\n\n```\nrun it\n```") == "```\na\nb\nrun it\n```"


_PIECES = [
    "!", "[", "]", "(", ")", "<", ">", "/", "`", "&", "#", ";", "x", "2", "0", "E", "*", "_",
    "~", "|", "-", "=", ":", ".", '"', "'", "\\", " ", "  ", "\n", "\n\n", "    ", "\t",
    "img", "script", "style", "br", "b", "div", "<b></b>", "<!-- -->", "http://e/t.png",
    "](", "![", "```", "\u200b", "\u200d", "\u202e", "\U000e0041", "\u00e9", "\x1b", "\r",
    "&lt;", "&#x202E;", "&rlm;", "&#10;", "|---|", "[r]: u", "\u2028", "www.a.com", "@b.co",
]  # fmt: skip


@settings(max_examples=1000, deadline=None)
@given(st.lists(st.sampled_from(_PIECES), max_size=24).map("".join))
def test_cleaned_text_holds_nothing_live_and_cleans_to_itself(card: str) -> None:
    cleaned = clean_card(card)
    assert _live(cleaned) == []
    assert _unseen(cleaned) == []
    assert clean_card(cleaned) == cleaned


# Built once: each new parser compiles its link tables.
_READER = MarkdownIt("gfm-like")


def _tokens(card: str) -> Iterator[Token]:
    for token in _READER.parse(card):
        yield token
        yield from token.children or []


def _live(card: str) -> list[str]:
    """The images and HTML that a reader of *card* parses out of it."""
    return [t.type for t in _tokens(card) if t.type in ("image", "html_inline", "html_block")]


def _unseen(card: str) -> list[str]:
    """The characters of *card*, as written and as parsed, that no reader can see."""
    shown = card + "".join(t.content for t in _tokens(card))
    return [
        c
        for c in shown
        if c not in "\n\t\u200c\u200d"
        and (
            unicodedata.category(c) in ("Cc", "Cf") or c == "\u3164" or 0xE0000 <= ord(c) < 0xE1000
        )
    ]


def test_a_block_full_of_brackets_is_shown_as_written() -> None:
    cleaned = clean_card("[" * 5000 + " <b>bold</b>")
    assert cleaned == "\\[" * 5000 + " bold"


@pytest.mark.parametrize(
    ("text", "line"),
    [
        ("A [beta] model, v2_*", "A [beta] model, v2_*"),
        ("!<b></b>[x](http://e/t.png)", "\\![x](http://e/t.png)"),
        ("<<i></i>img src=x>", "\\<img src=x>"),
        ("\\# one", "\\# one"),
        ("", ""),
    ],
)
def test_a_summary_keeps_an_escape_only_where_it_changes_the_reading(text: str, line: str) -> None:
    assert clean_line(text) == line
    assert _live(clean_line(text)) == []


def test_brackets_in_a_full_block_are_escaped_once() -> None:
    once = clean_card("[x](y) " * 300)
    assert clean_card(once) == once


def test_a_card_that_never_settles_is_shown_as_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(card_text, "_PASS_LIMIT", 0)
    cleaned = clean_card("![a](x) <b>bold</b> [docs](http://x)")
    assert cleaned == "```\nbold docs\n```"
    assert _live(cleaned) == []


@pytest.mark.parametrize(
    "card",
    [
        "- item\n" * 14000,
        "*a* " * 25000,
        "*a **b " * 7000 + "c** d*" * 7000,
        "- a\n\n* b\n\n" * 500,
    ],
    ids=["long-list", "many-pieces", "deep-nesting", "adjacent-lists"],
)
def test_a_card_the_writer_cannot_take_is_written_as_code(card: str) -> None:
    cleaned = clean_card(f"![a](x) <b>bold</b>\n\n{card}")
    assert cleaned.startswith("```\nbold\n")
    assert _live(cleaned) == []
    assert clean_card(cleaned) == cleaned


@pytest.mark.parametrize(
    ("limit", "card"),
    [
        ("_ITEM_LIMIT", "- a\n- b"),
        ("_PIECE_LIMIT", "*a* b"),
        ("_DEPTH_LIMIT", "*a*"),
        ("_ADJACENT_LIMIT", "- a\n\n* b"),
    ],
)
def test_each_size_limit_sends_a_card_to_code(
    monkeypatch: pytest.MonkeyPatch, limit: str, card: str
) -> None:
    assert not clean_card(card).startswith("```")
    monkeypatch.setattr(card_text, limit, 0)
    assert clean_card(card).startswith("```")


def test_a_one_line_summary_is_cleaned_and_joined() -> None:
    assert clean_line("<p>One\ntwo</p> ![x](y)\x1b") == "One two"


def test_a_card_of_ordinary_size_is_drawn_as_written() -> None:
    text = "# Title\n\nwords\n\n- one\n- two\n\n| a |\n|---|\n| b |"
    assert bound_blocks(text) == text


@pytest.mark.parametrize(
    ("text", "start"),
    [
        ("one\n\ntwo\n\nthree\n\nfour", "one\n\ntwo\n\nthree\n"),
        ("- a\n- b\n- c", "- a"),
        ("| a | b | c |\n|---|---|---|\n| d | e | f |", ""),
    ],
    ids=["paragraphs", "inside-a-list", "one-wide-table"],
)
def test_a_card_past_the_block_limit_keeps_only_its_start(
    monkeypatch: pytest.MonkeyPatch, text: str, start: str
) -> None:
    monkeypatch.setattr(card_text, "_BLOCK_LIMIT", 3)
    assert bound_blocks(text) == start


def test_one_long_code_block_keeps_only_its_first_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(card_text, "_LINE_LIMIT", 2)
    assert bound_blocks("```\na\nb\n```") == "```\na"
