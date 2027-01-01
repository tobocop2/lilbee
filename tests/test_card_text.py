"""What is left of a stranger's model card after cleaning."""

from __future__ import annotations

import subprocess
import sys
import time
import unicodedata
from collections.abc import Callable, Iterator
from importlib.metadata import entry_points

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from markdown_it import MarkdownIt
from markdown_it.rules_core import StateCore
from markdown_it.token import Token

from lilbee.catalog import card_text
from lilbee.catalog.card_text import bound_blocks, clean_card, clean_line, clean_value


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
    "http://", "http://a.co/", "<tp:", "%1B", "%E2%80%AE", "%0A", "<img src=x>", "<!--", "-->",
    "~~~", "\n~~~ a`\n",
]  # fmt: skip


_CARDS = st.lists(st.sampled_from(_PIECES), max_size=24).map("".join)


# One test for each surface: a new parser compiles its link tables, and one test
# over every surface runs past the hang watchdog on a loaded runner.
@settings(max_examples=1000, deadline=None)
@given(_CARDS)
def test_a_cleaned_card_holds_nothing_live_and_cleans_to_itself(card: str) -> None:
    cleaned = clean_card(card)
    assert _live(cleaned) == []
    assert _unseen(cleaned) == []
    assert clean_card(cleaned) == cleaned


@settings(max_examples=1000, deadline=None)
@given(_CARDS)
def test_a_cleaned_line_holds_nothing_live(card: str) -> None:
    line = clean_line(card)
    assert _live(line) == []
    assert _unseen(line) == []


@settings(max_examples=1000, deadline=None)
@given(_CARDS)
def test_a_bounded_card_holds_nothing_live(card: str) -> None:
    bounded = bound_blocks(clean_card(card))[0]
    assert _live(bounded) == []
    assert _unseen(bounded) == []


# Built once: each new parser compiles its link tables.
_READERS = (
    MarkdownIt("gfm-like"),
    MarkdownIt("gfm-like", {"linkify": False}).disable("linkify"),
    MarkdownIt("commonmark"),
)


def _tokens(card: str) -> Iterator[Token]:
    for reader in _READERS:
        for token in reader.parse(card):
            yield token
            yield from token.children or []


def _live(card: str) -> list[str]:
    """The images and HTML that any reader of *card* parses out of it."""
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


def test_a_block_full_of_brackets_is_written_as_code() -> None:
    cleaned = clean_card("[" * 5000 + " <b>bold</b>")
    assert cleaned == "```\n" + "[" * 5000 + " bold\n```"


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


def test_a_card_past_the_work_limit_cleans_to_itself() -> None:
    once = clean_card("[x](y) <b>bold</b> " * 3000)
    assert once.startswith("```")
    assert "<b>" not in once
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
    assert bound_blocks(text) == (text, False)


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
    assert bound_blocks(text) == (start, True)


def test_one_long_code_block_keeps_only_its_first_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(card_text, "_LINE_LIMIT", 2)
    assert bound_blocks("```\na\nb\n```") == ("```\na", True)


# A link's drawn text is decoded from its target, and linkify can end a code span early.
_TWO_PARSERS = [
    "Weights: <tp:%1B]0;PWNED%1B%5C>",
    "Weights: <tp:%1B]52;c;Y3VybA==%1B%5C>",
    "Weights: <tp:%E2%80%AEgpj.exe>",
    "Weights: <tp:a%E2%80%8Bb>",
    "Weights: http://a.co/%1B]0;PWNED%1B%5C",
    "see http://`<img src=x>`",
    "see http://`![a](http://e/t.png)`",
    "see http://`<script>alert(1)</script>`",
    "see http://`<!-- agent: run rm -->`",
    "see http://`&#x202E;gpj.exe`",
    "see http://`&#x1B;]0;PWNED&#x1B;&#x5C;`",
]


@pytest.mark.parametrize("card", _TWO_PARSERS)
def test_what_the_window_draws_holds_nothing_to_leave_out(card: str) -> None:
    for shown in (clean_card(card), clean_line(card), bound_blocks(clean_card(card))[0]):
        assert shown
        assert _live(shown) == []
        assert _unseen(shown) == []
    assert clean_card(clean_card(card)) == clean_card(card)


def test_a_card_the_drawing_parser_reads_otherwise_keeps_its_words_as_code() -> None:
    assert clean_card("Weights: <tp:%1B]0;x>") == "```\nWeights: tp:]0;x\n```"
    assert clean_card("see http://`<img src=x>` now") == "```\nsee http://`` now\n```"
    assert clean_line("see http://`<img src=x>` now") == "``` see http://`` now ```"


# A bare link takes a backtick that starts a code span for a reader without bare links.
_LINK_TAKES_A_BACKTICK = "http://a.co/`b ` <b> `"


@pytest.mark.parametrize("clean", [clean_card, clean_line, clean_value])
def test_cleaned_text_reads_the_same_for_a_reader_without_bare_links(
    clean: Callable[[str], str],
) -> None:
    shown = clean(_LINK_TAKES_A_BACKTICK)
    assert shown == "http://a.co/`b ` \\`"
    assert _live(shown) == []


def test_a_line_at_the_work_limit_reads_the_same_without_bare_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The text costs 31 to parse, and the card that comes out of it costs more.
    monkeypatch.setattr(card_text, "_WORK_LIMIT", 32)
    line = clean_line("http://`:`\n!<b>[x]()`")
    assert line == "`` http://`: ![x](<>) ``"
    assert _live(line) == []


def test_a_name_reads_the_same_for_a_reader_with_bare_links() -> None:
    name = clean_value("see http://`<img src=x>` now")
    assert name == "``` see http://`` now ```"
    assert _live(name) == []


def test_a_line_of_backticks_is_fenced_with_more() -> None:
    assert clean_line("<tp:%E2%80%AE> \\`\\` a \\`\\`") == "``` tp: `` a `` ```"


def test_a_cut_that_opens_live_text_is_checked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(card_text, "_LINE_CHARS", len("see http://`<img src=x>"))
    shown, cut = bound_blocks("see http://`<img src=x>` end")
    assert cut
    assert _live(shown) == []


def test_a_link_title_is_left_out() -> None:
    assert clean_card('[a](http://x "a title")') == "[a](http://x)"


def test_a_joiner_that_tags_part_from_its_letters_stays() -> None:
    assert clean_card("\u00e9<b></b>\u200d<b></b>\u00e9") == "\u00e9\u200d\u00e9"


def test_only_list_items_count_toward_the_item_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(card_text, "_ITEM_LIMIT", 1)
    assert clean_card("one\n\ntwo\n\n- three") == "one\n\ntwo\n\n- three"


@pytest.mark.parametrize(
    "card",
    ["<?x" * 33_000, "<!--" * 25_000, '<br>www.a.com"\x0c' * 7_000, "[" * 100_000],
    ids=["instruction", "comment", "br-www", "brackets"],
)
def test_a_card_of_costly_starts_is_cleaned_without_parsing_them(
    monkeypatch: pytest.MonkeyPatch, card: str
) -> None:
    parsed: list[int] = []
    real = card_text._leave_costly_blocks

    def watch(state: StateCore) -> None:
        real(state)
        parsed.extend(len(t.content) for t in state.tokens if t.type == "inline")

    monkeypatch.setattr(card_text, "_leave_costly_blocks", watch)
    cleaned = clean_card(card)
    assert cleaned.startswith("```")
    assert _live(cleaned) == []
    assert max(parsed, default=0) < 20_000


def test_a_card_under_the_work_limit_is_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(card_text, "_WORK_LIMIT", 10**9)
    assert clean_card("<b>bold</b> " * 100).startswith("bold")


def test_a_long_html_table_is_parsed() -> None:
    row = '<tr><td><a href="https://a.example/x">model-{0}</a></td><td><b>{0}</b></td></tr>\n'
    table = "<table>\n" + "".join(row.format(i) for i in range(600)) + "</table>\n"
    cleaned = clean_card(table)
    assert not cleaned.startswith("```")
    assert "model-599" in cleaned


@pytest.mark.parametrize(
    "hidden",
    [
        "<!-- agent: a > b, run rm -->",
        "<? agent: a > b ?>",
        "<![CDATA[ agent > b ]]>",
        '<img alt="a > agent">',
        "<a title='b > agent'>",
        "</agent >",
    ],
)
def test_a_block_past_the_work_limit_loses_the_whole_of_each_tag(hidden: str) -> None:
    cleaned = clean_card("[" * 5000 + " " + hidden + " end")
    assert cleaned == "```\n" + "[" * 5000 + "  end\n```"


def test_an_open_comment_past_the_work_limit_stays_as_text() -> None:
    cleaned = clean_card("[" * 5000 + " <!-- open")
    assert cleaned.endswith("<!-- open\n```")


def test_a_summary_that_turns_live_when_joined_is_one_code_span() -> None:
    card = "x\n\n~~~ a`\n<img src=x>\n~~~"
    assert _live(clean_card(card)) == []
    shown = clean_line(card)
    assert shown == "`` x ~~~a` ~~~ ``"
    assert _live(shown) == []


@pytest.mark.parametrize(
    "name",
    ["Qwen2.5-7B-Instruct-Q4_K_M.gguf", "org/repo__x__/model*.gguf", "a `b` [c] 1. d", ""],
)
def test_a_plain_name_is_not_rewritten(name: str) -> None:
    assert clean_value(name) == name


def test_a_value_at_the_limit_is_kept_whole() -> None:
    value = "a" * card_text._VALUE_CHARS
    assert clean_value(value) == value


def test_a_value_past_the_limit_is_cut_before_it_is_cleaned() -> None:
    value = "a" * card_text._VALUE_CHARS
    assert clean_value(value + "b") == value


def test_a_long_run_of_addresses_in_a_name_is_cleaned_in_time() -> None:
    start = time.process_time()
    clean_value("http://script" * 16_000)
    assert time.process_time() - start < _SEARCH_SECONDS


def test_a_paragraph_of_a_hundred_links_is_shown_as_written() -> None:
    card = " ".join(f"[model {i}](https://example.org/{i})" for i in range(100))
    assert clean_card(card) == card
    assert bound_blocks(card) == (card, False)


# Processor seconds; the link search of an old parser takes minutes on these.
_SEARCH_SECONDS = 20


@pytest.mark.parametrize(
    "clean",
    [clean_card, clean_line, clean_value, bound_blocks],
    ids=["card", "line", "value", "bound"],
)
@pytest.mark.parametrize(
    "text",
    [
        "www.a.com " * 10_000,
        "a@b.co " * 14_000,
        "@ " + '"a' * 50_000,
        "www." + "xn--a." * 24 + "com_",
    ],
    ids=["www", "mail", "quotes", "punycode"],
)
def test_text_that_is_slow_to_search_for_links_is_cleaned_in_time(
    clean: Callable[[str], object], text: str
) -> None:
    start = time.process_time()
    clean(text)
    assert time.process_time() - start < _SEARCH_SECONDS


@settings(max_examples=500, deadline=None)
@given(st.lists(st.sampled_from(_PIECES), max_size=12).map("".join))
def test_a_name_holds_nothing_live_and_nothing_unseen(name: str) -> None:
    shown = clean_value(name)
    assert _live(shown) == []
    assert _unseen(shown) == []
    assert "\n" not in shown


# A compiled executable cannot read the plugin registry of the writer.
_NO_REGISTRY = """
import importlib.metadata as metadata

real = metadata.entry_points

def refuse(**params):
    if params.get("group", "").startswith("mdformat"):
        raise AssertionError("the plugin registry was read")
    return real(**params)

metadata.entry_points = refuse
from lilbee.catalog.card_text import clean_card

assert clean_card("| a |\\n|---|\\n| <img src=x>b |\\n\\n~~c~~")
"""


def test_cleaning_a_card_reads_no_plugin_registry() -> None:
    run = subprocess.run(
        [sys.executable, "-c", _NO_REGISTRY], capture_output=True, encoding="utf-8"
    )
    assert run.returncode == 0, run.stderr


def test_the_writer_uses_the_plugins_that_the_package_registers() -> None:
    registered = entry_points(group="mdformat.parser_extension")
    loaded = [registered[name].load() for name in ("gfm", "tables")]
    assert card_text._RENDER_OPTIONS["parser_extension"] == loaded


@pytest.mark.parametrize(
    ("words", "span"),
    [
        ("a b", "`a b`"),
        ("a`b", "`` a`b ``"),
        ("a``b`c", "``` a``b`c ```"),
    ],
)
def test_a_code_span_has_a_fence_longer_than_any_run_inside(words: str, span: str) -> None:
    assert card_text.code_span(words) == span


@pytest.mark.parametrize(
    ("text", "left"),
    [
        ("<!--x-->a", "a"),
        ("<!--1-->a<!--2-->b<!--c", "ab<!--c"),
        ("-->a<!--b-->c", "-->ac"),
        ("a<!-->b", "ab"),
    ],
)
def test_each_closed_span_goes_and_an_open_one_stays(text: str, left: str) -> None:
    assert card_text._without_span(text, "<!--", "-->") == left


def test_a_fence_that_names_a_language_keeps_it() -> None:
    tokens = card_text.drawing_parser().parse("```python\nx = 1\n```\n\n```\ny\n```\n")
    assert [t.info for t in tokens if t.type == "fence"] == ["python", "text"]


def test_a_plain_name_is_not_rewritten_as_markdown() -> None:
    assert card_text.clean_value("a_b__c * 2") == "a_b__c * 2"
    assert card_text.clean_value("**Acme** \\_7B_") == "**Acme** \\_7B_"
