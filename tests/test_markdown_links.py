"""The bounded search for bare addresses in Markdown that a screen draws."""

from __future__ import annotations

import time

import pytest
from markdown_it import MarkdownIt
from markdown_it.token import Token
from textual.app import ComposeResult
from textual.style import Style
from textual.widgets import Footer, Markdown
from textual.widgets.markdown import MarkdownBlock

from lilbee.catalog.card_text import clean_card, drawing_parser
from lilbee.cli.tui.screens.wiki import WikiScreen
from lilbee.cli.tui.widgets.message import AssistantMessage, _answer_markdown_parser
from lilbee.core.markdown_links import screen_parser
from lilbee.wiki.browse import WikiPageContent
from tests._lilbee_app_test_host import LilbeeAppHost

# Processor seconds; a search of the whole block at each address takes many times this.
_SEARCH_SECONDS = 5
# Enough addresses in one paragraph to pass the limit.
_COSTLY = "www.a.com " * 2_000

_PARSERS = pytest.mark.parametrize(
    "parser",
    [screen_parser, _answer_markdown_parser, drawing_parser],
    ids=["wiki", "answer", "card"],
)


def _children(tokens: list[Token]) -> list[Token]:
    return [child for token in tokens for child in token.children or []]


def _links(tokens: list[Token]) -> list[str]:
    return [str(c.attrs["href"]) for c in _children(tokens) if c.type == "link_open"]


def _text(tokens: list[Token]) -> str:
    return "".join(c.content for c in _children(tokens) if c.type == "text")


@_PARSERS
def test_an_ordinary_address_is_a_link(parser) -> None:
    tokens = parser().parse("The manual is at https://example.org/manual today.")
    assert _links(tokens) == ["https://example.org/manual"]


@_PARSERS
@pytest.mark.parametrize(
    "block",
    [
        "www.example.org/pump " * 1_000,
        "a@example.org " * 1_500,
        "http://script" * 1_600,
        "www.example.com/valve\n" * 1_000,
        "сайт.рф " * 1_500,
        "пример.рф/path " * 1_000,
        "//сайт.рф " * 1_500,
        "//localhost/pump " * 1_000,
    ],
    ids=["www", "mail", "joined", "lines", "cyrillic", "cyrillic-path", "cyrillic-slash", "host"],
)
def test_a_costly_block_keeps_its_text_without_links(parser, block: str) -> None:
    tokens = parser().parse(block)
    assert _links(tokens) == []
    assert "".join(_text(tokens).split()) == "".join(block.split())


@_PARSERS
@pytest.mark.parametrize("address", ["сайт.рф", "//сайт.рф", "//localhost/pump"])
def test_a_few_addresses_without_latin_endings_are_links(parser, address: str) -> None:
    assert len(_links(parser().parse(f"See {address} today."))) == 1


@pytest.mark.parametrize(("extra", "links"), [("", 999), ("a", 0)], ids=["at-limit", "past-limit"])
def test_the_limit_is_the_last_size_that_is_searched(extra: str, links: int) -> None:
    # 1,000 address starts in 10,000 characters is the limit itself.
    block = "www.a.com " * 999 + "www.a.coma" + extra
    assert len(_links(screen_parser().parse(block))) == links


@pytest.mark.parametrize("address", ["сайт.рф ", "//сайт "], ids=["cyrillic", "cyrillic-slash"])
def test_a_card_counts_addresses_without_latin_endings(address: str) -> None:
    assert clean_card(address * 2_000).startswith("```")


@_PARSERS
def test_a_reference_link_in_a_costly_block_stays_a_link(parser) -> None:
    text = f"[manual][m] {_COSTLY}\n\n[m]: https://example.org/m"
    assert _links(parser().parse(text)) == ["https://example.org/m"]


@_PARSERS
def test_the_blocks_beside_a_costly_one_keep_their_links(parser) -> None:
    text = "See www.first.org\n\n" + _COSTLY + "\n\nAnd www.last.org"
    assert _links(parser().parse(text)) == ["http://www.first.org", "http://www.last.org"]


@_PARSERS
def test_a_costly_block_keeps_link_syntax_and_emphasis(parser) -> None:
    text = "**bold** [manual](https://example.org/m) " + _COSTLY
    tokens = parser().parse(text)
    assert _links(tokens) == ["https://example.org/m"]
    assert any(c.type == "strong_open" for c in _children(tokens))


def test_the_parser_searches_again_after_a_costly_block() -> None:
    parser = screen_parser()
    parser.parse(_COSTLY)
    assert parser.options["linkify"] is True


def test_joined_addresses_are_parsed_in_time() -> None:
    start = time.process_time()
    screen_parser().parse("http://script" * 8_000)
    assert time.process_time() - start < _SEARCH_SECONDS


def test_a_long_block_with_few_addresses_keeps_them_linked() -> None:
    block = "the pump moves water " * 4_000 + "see https://example.org/x"
    assert _links(MarkdownIt("gfm-like").parse(block)) == _links(screen_parser().parse(block))
    assert _links(screen_parser().parse(block)) == ["https://example.org/x"]


def _clickable(widget: Markdown) -> int:
    """The number of link runs that *widget* drew."""
    return sum(
        "@click" in span.style.meta
        for block in widget.query(MarkdownBlock)
        for span in block.render().spans
        if isinstance(span.style, Style)  # a span style is also a plain string
    )


class _Host(LilbeeAppHost):
    """A bare app: each test mounts the one widget it studies."""

    CSS = ""

    def compose(self) -> ComposeResult:
        yield Footer()


@pytest.mark.parametrize("finished", [True, False], ids=["restored", "streamed"])
@pytest.mark.parametrize(
    ("text", "links"),
    [(_COSTLY, 0), ("www.a.com " * 3, 3)],
    ids=["costly", "ordinary"],
)
async def test_an_answer_draws_bare_addresses_only_when_cheap(
    finished: bool, text: str, links: int
) -> None:
    async with _Host().run_test(size=(80, 24)) as pilot:
        bubble = AssistantMessage(text if finished else "")
        await pilot.app.mount(bubble)
        if not finished:
            bubble.append_content(text)
            bubble.finish()
        widget = bubble.query_one(Markdown)
        await pilot.pause()
        async with widget.lock:
            pass
        assert widget.source == text
        assert _clickable(widget) == links


@pytest.mark.parametrize(
    ("body", "links"),
    [(_COSTLY, 0), ("www.a.com " * 3, 3)],
    ids=["costly", "ordinary"],
)
async def test_a_wiki_page_draws_bare_addresses_only_when_cheap(body: str, links: int) -> None:
    async with _Host().run_test(size=(120, 40)) as pilot:
        screen = WikiScreen()
        await pilot.app.push_screen(screen)
        await pilot.pause()
        screen._render_page("concepts/pump", WikiPageContent("concepts/pump", "Pump", body))
        widget = screen.query_one("#wiki-content", Markdown)
        await pilot.pause()
        async with widget.lock:
            pass
        assert _clickable(widget) == links
