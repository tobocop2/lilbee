"""Cleans text that the publisher of a model wrote, before a screen or a tool shows it.

The text is parsed and written again from the parsed tokens. The result is then read
with the parser that draws it, and a text that still shows something to leave out is
written as code. A name and a single line are also read as plain CommonMark.
"""

from __future__ import annotations

import re
import unicodedata
from itertools import accumulate, pairwise
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.rules_core import StateCore
from markdown_it.token import Token
from mdformat.renderer import MDRenderer

# By module, not through the plugin registry, which a compiled executable cannot read.
from mdformat_gfm import _mdformat_plugin as _gfm_plugin
from mdformat_gfm import _tables_plugin

from lilbee.core.markdown_links import LINK_START, bound_link_search

# Format controls that emoji sequences and several scripts need between two letters.
_JOINERS = "\u200c\u200d"
# Characters with no mark on screen that their Unicode category does not single out.
_UNSEEN_EXTRAS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u180b\u180c\u180d\u180f\u3164\uffa0")
# Tag characters and supplementary variation selectors: hidden text that only a program reads.
_UNSEEN_PLANE = range(0xE0000, 0xE1000)
_UNSEEN_CATEGORIES = frozenset({"Cc", "Cf", "Cs"})
_SEPARATOR_CATEGORIES = frozenset({"Zl", "Zp"})
# The tags that part two words; every other tag leaves its text joined.
_SPACED_TAG = re.compile(r"</?(?:br|p|td|th|tr|li|div)\b", re.IGNORECASE)
_DROPPED_BLOCK = re.compile(r"\s*<(?:script|style)\b", re.IGNORECASE)
_BREAKS = frozenset({"softbreak", "hardbreak"})
# A backslash and the punctuation it escapes.
_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")
# Each token that opens a list, and the one that closes a list of the same kind.
_LIST_OPENS = {
    "bullet_list_open": "bullet_list_close",
    "ordered_list_open": "ordered_list_close",
}
# For each of these the parser can look through the rest of the block.
_BLOCK_START = re.compile(r"<[!?]|\[")
# Starts times the length they look through, added over a card. Past it a block is not parsed.
_WORK_LIMIT = 20_000_000
# Marks a block that was not parsed, and counts the work of a parse.
_UNPARSED = "lilbee_unparsed"
_WORK = "lilbee_work"
# What a block that was not parsed loses: each span first, then each tag.
_HIDDEN_SPANS = (("<!--", "-->"), ("<?", "?>"), ("<![CDATA[", "]]>"))
_TAG_SHAPED = re.compile(r"""<[!/]?[A-Za-z](?:[^<>"']|"[^"]*"|'[^']*')*>""")
# Every block and table cell is a widget, and a screen with more takes seconds to draw.
_BLOCK_LIMIT = 600
# One code block holds any number of lines, so lines have a limit of their own.
_LINE_LIMIT = 1000
# A longer line stops the screen while it is wrapped and highlighted.
_LINE_CHARS = 4000
# A name or label is far shorter than this; the rest of a longer one is cut before cleaning.
_VALUE_CHARS = 4000
# The writer looks through a whole list for each item, back through every list before a
# list, and through a whole block for each piece of text. It calls itself once for each
# level. A card past these is written as plain text in a code block.
_ITEM_LIMIT = 2000
_ADJACENT_LIMIT = 50
_PIECE_LIMIT = 2000
_DEPTH_LIMIT = 40
# The screen guesses the language of a block that names none, which takes seconds on a long one.
_CODE_LANGUAGE = "text"
# Cleaned text is cleaned again until it stays the same, at most this often.
_PASS_LIMIT = 4
_RENDER_OPTIONS: dict[str, Any] = {
    "parser_extension": [_gfm_plugin, _tables_plugin],
    # Padded table cells would make every row as long as the widest one.
    "mdformat": {"wrap": "keep", "number": False, "end_of_line": "lf", "compact_tables": True},
}


def clean_card(text: str) -> str:
    """*text* without images, HTML tags and unseen characters; the text inside tags stays.

    The result cleans to itself, and the parser that draws it finds nothing to remove.
    """
    cleaned = _rewrite(text)
    for _ in range(_PASS_LIMIT):
        again = _rewrite(cleaned)
        if again == cleaned:
            return _drawable(cleaned)
        cleaned = again
    parser = _parser()
    return _drawable(_render([_as_code(_clean_blocks(parser, parser.parse(cleaned), {}))]))


def drawing_parser() -> MarkdownIt:
    """The parser that draws a description, and that the check of its text uses."""
    parser = bound_link_search(MarkdownIt("gfm-like"))
    parser.core.ruler.push("lilbee_code_language", _name_code_language)
    return parser


def _name_code_language(state: StateCore) -> None:
    for token in state.tokens:
        if token.type in ("fence", "code_block") and not token.info.strip():
            token.info = _CODE_LANGUAGE


def clean_line(text: str) -> str:
    """*text* cleaned like a card and joined to one line.

    The escapes of Markdown are left out when the line reads the same without them.
    """
    line = " ".join(clean_card(text).split())
    plain = _ESCAPE.sub(r"\1", line)
    line = plain if _reads_as(plain) else line
    if not _shows_removed(line):
        return line
    words = _as_code(drawing_parser().parse(line)).content
    return code_span(" ".join(words.split()))


def clean_value(text: str) -> str:
    """A stranger's name or label as one line with nothing live or unseen."""
    line = " ".join(_seen(text[:_VALUE_CHARS]).split())
    # A name is not Markdown: only one that holds a removed item is rewritten.
    cleaned = clean_line(line) if _shows_removed(line) else line
    # Unchanged text keeps the remedies of a message that lilbee wrote.
    return text if cleaned == text else cleaned


def shown_name(name: str) -> str:
    """A ref, file or path as a terminal draws it, with each unseen character as an escape."""
    return "".join(
        char if _draws(name, at) else char.encode("unicode_escape").decode("ascii")
        for at, char in enumerate(name)
    )


def _draws(name: str, at: int) -> bool:
    """True when the character of *name* at *at* shows on one line as itself."""
    char = name[at]
    if char in _JOINERS:
        return _joins(name, at)
    return char not in "\n\t" and _shown(char) == char


def code_span(words: str) -> str:
    """*words* as one code span, where nothing is live."""
    longest = max(map(len, re.findall("`+", words)), default=0)
    fence = "`" * (longest + 1)
    pad = " " if "`" in words else ""
    return f"{fence}{pad}{words}{pad}{fence}"


def _drawable(text: str) -> str:
    """*text* if the parser that draws it finds nothing to remove, else its words as code."""
    tokens = drawing_parser().parse(text)
    return _render([_as_code(tokens)]) if _holds_removed(tokens) else text


def _shows_removed(text: str) -> bool:
    """True when a reader with or without bare links parses something to remove out of *text*."""
    readers = (drawing_parser(), MarkdownIt("commonmark"))
    return any(_holds_removed(reader.parse(text)) for reader in readers)


def _holds_removed(tokens: list[Token]) -> bool:
    """True when *tokens* hold an image, HTML, or a character that does not show."""
    for token in tokens:
        if token.type in ("image", "html_inline", "html_block"):
            return True
        # The content of an inline token is its source; its children are what is drawn.
        content = "" if token.type == "inline" else token.content
        if _seen(content) != content or _seen(token.info) != token.info:
            return True
        if token.children and _holds_removed(token.children):
            return True
    return False


def _reads_as(line: str) -> bool:
    """True when a reader parses *line* as that text and nothing else."""
    tokens = _parser().parse(line)
    if [t.type for t in tokens] != ["paragraph_open", "inline", "paragraph_close"]:
        return False
    children = tokens[1].children or []
    return all(c.type == "text" for c in children) and "".join(c.content for c in children) == line


def bound_blocks(text: str) -> tuple[str, bool]:
    """The start of *text* that a screen can draw at once, and whether a part was left out.

    A cut can change how the rest reads, so the start is checked again.
    """
    lines = text.split("\n")
    count = start = 0
    for token in drawing_parser().parse(text):
        if token.map is not None:
            start = token.map[0]
        if token.block and token.nesting >= 0 and token.type != "inline":
            count += 1
            if count > _BLOCK_LIMIT:
                lines = lines[:start]
                break
    kept = "\n".join(line[:_LINE_CHARS] for line in lines[:_LINE_LIMIT])
    return _drawable(kept), kept != text


def _rewrite(text: str) -> str:
    parser = _parser()
    env: dict[str, Any] = {}
    tokens = _clean_blocks(parser, parser.parse(text, env), env)
    return _render([_as_code(tokens)] if _too_large(tokens) else tokens)


def _render(tokens: list[Token]) -> str:
    return MDRenderer().render(tokens, _RENDER_OPTIONS, {}).strip()


def _too_large(tokens: list[Token]) -> bool:
    """True when writing *tokens* as Markdown takes too long or too many calls."""
    if any(t.meta.get(_UNPARSED) for t in tokens):
        return True
    if sum(t.type == "list_item_open" for t in tokens) > _ITEM_LIMIT:
        return True
    adjacent = sum(
        after.type in _LIST_OPENS and before.type == _LIST_OPENS[after.type]
        for before, after in pairwise(tokens)
    )
    if adjacent > _ADJACENT_LIMIT:
        return True
    pieces = (t.children or [] for t in tokens if t.type == "inline")
    return any(
        len(p) > _PIECE_LIMIT or max(accumulate(c.nesting for c in p), default=0) > _DEPTH_LIMIT
        for p in pieces
    )


def _as_code(tokens: list[Token]) -> Token:
    """The text of *tokens* as one code block, where nothing is live."""
    texts: list[str] = []
    for token in tokens:
        if token.type == "inline":
            texts.append(_words(token))
        elif token.type in ("fence", "code_block"):
            texts.append(token.content.removesuffix("\n"))
    content = "".join(_seen(text) + "\n" for text in texts if text)
    return Token("fence", "code", 0, content=content)


def _words(inline: Token) -> str:
    """The text of one block, without images and tags."""
    children = inline.children or []
    words = "".join(
        "\n" if c.type in _BREAKS else c.content
        for c in children
        if c.type not in ("image", "html_inline")
    )
    return _without_markup(words) if inline.meta.get(_UNPARSED) else words


def _without_markup(text: str) -> str:
    """*text* without comments and tags, found in time that grows with its length."""
    for opener, closer in _HIDDEN_SPANS:
        text = _without_span(text, opener, closer)
    return _TAG_SHAPED.sub("", text)


def _without_span(text: str, opener: str, closer: str) -> str:
    """*text* without each part from *opener* to *closer*; an open end stays."""
    kept: list[str] = []
    done = 0
    while (start := text.find(opener, done)) >= 0:
        end = text.find(closer, start + 2)
        if end < 0:
            break
        kept.append(text[done:start])
        done = end + len(closer)
    return "".join(kept) + text[done:]


def _parser() -> MarkdownIt:
    """The parser the Markdown widget uses, without the guessing of links in plain text."""
    parser = MarkdownIt("gfm-like", {"linkify": False}).disable("linkify")
    parser.core.ruler.before("inline", "lilbee_costly", _leave_costly_blocks)
    return parser


def _parse_work(block: str) -> int:
    """An estimate of the characters the parser reads again to parse *block*."""
    links = sum(len(LINK_START.findall(line)) * len(line) for line in block.split("\n"))
    return len(_BLOCK_START.findall(block)) * len(block) + links


def _leave_costly_blocks(state: StateCore) -> None:
    """Keep a block as one piece of text once the card asks for too much work."""
    for token in state.tokens:
        if token.type != "inline":
            continue
        state.env[_WORK] = state.env.get(_WORK, 0) + _parse_work(token.content)
        if state.env[_WORK] > _WORK_LIMIT:
            token.meta[_UNPARSED] = True
            token.children = [_text(token.content)]
            token.content = ""


def _clean_blocks(parser: MarkdownIt, tokens: list[Token], env: dict[str, Any]) -> list[Token]:
    """*tokens* with every string in them cleaned, and HTML blocks turned into their text."""
    cleaned: list[Token] = []
    in_heading = False
    for token in tokens:
        if token.type in ("heading_open", "heading_close"):
            in_heading = token.type == "heading_open"
        if token.type == "html_block":
            cleaned.extend(_html_text(parser, token, env))
            continue
        if token.type == "inline" and not token.meta.get(_UNPARSED):
            token.children = _clean_inline(token.children or [], one_line=in_heading)
        elif token.type in ("fence", "code_block"):
            # A fence that the card never closes has no line end before its closing mark.
            content = _seen(token.content).removesuffix("\n")
            token.content = content + "\n" if content else ""
            token.info = _seen(token.info)
        cleaned.append(token)
    return _without_empty_paragraphs(cleaned)


def _html_text(parser: MarkdownIt, block: Token, env: dict[str, Any]) -> list[Token]:
    """A paragraph of the text inside an HTML block; nothing for a script or a style."""
    if _DROPPED_BLOCK.match(block.content):
        return []
    inline = parser.parseInline(block.content, env)[0]
    if not inline.meta.get(_UNPARSED):
        inline.children = _clean_inline(inline.children or [], one_line=False)
    opened = Token("paragraph_open", "p", 1, block=True)
    closed = Token("paragraph_close", "p", -1, block=True)
    return [opened, inline, closed]


def _without_empty_paragraphs(tokens: list[Token]) -> list[Token]:
    kept: list[Token] = []
    for token in tokens:
        opened = [t.type for t in kept[-2:]] == ["paragraph_open", "inline"]
        if token.type == "paragraph_close" and opened and not kept[-1].children:
            del kept[-2:]
            continue
        kept.append(token)
    return kept


def _clean_inline(children: list[Token], *, one_line: bool) -> list[Token]:
    """*children* without images and tags, with neighboring text joined and then cleaned.

    Text is joined first, so that the writer sees what two pieces would spell together.
    """
    kept: list[Token] = []
    for child in children:
        cleaned = _cleaned_child(child, one_line=one_line)
        if cleaned is None or (cleaned.nesting == -1 and _closes_nothing(kept, cleaned)):
            continue
        _append(kept, cleaned)
    for child in kept:
        if child.type == "text":
            # A decoded reference can hold a line break, which would start a new block.
            child.content = _seen(child.content).replace("\n", " ")
    return _trim_breaks([c for c in kept if c.type != "text" or c.content])


def _cleaned_child(child: Token, *, one_line: bool) -> Token | None:
    """*child* as it is kept; None for an image or a tag."""
    if child.type == "image":
        return None
    if child.type == "html_inline":
        return _text(" ") if _SPACED_TAG.match(child.content) else None
    if child.type in _BREAKS and one_line:
        return _text(" ")
    if child.type == "code_inline":
        child.content = _seen(child.content)
    elif child.type == "link_open":
        # A title is never drawn, and the writer cannot quote every title.
        child.attrs.pop("title", None)
    return child


def _text(content: str) -> Token:
    return Token("text", "", 0, content=content)


def _append(kept: list[Token], child: Token) -> None:
    """Add *child*, joined to the text before it when both are text."""
    if child.type == "text" and kept and kept[-1].type == "text":
        kept[-1].content += child.content
    else:
        kept.append(child)


def _closes_nothing(kept: list[Token], closing: Token) -> bool:
    """Drop the opener of a link or an emphasis that holds nothing to see, and say so."""
    at = len(kept) - 1
    while _blank(kept[at]):
        at -= 1
    if kept[at].type != closing.type.removesuffix("_close") + "_open":
        return False
    del kept[at]
    return True


def _blank(token: Token) -> bool:
    """True for a line break, and for text with nothing to see."""
    return token.type in _BREAKS or (token.type == "text" and not _seen(token.content).strip())


def _trim_breaks(children: list[Token]) -> list[Token]:
    """*children* without line breaks at either end or next to each other."""
    kept: list[Token] = []
    for child in children:
        blank = child.type == "text" and not child.content.strip()
        if blank and (not kept or kept[-1].type in _BREAKS):
            continue
        if child.type in _BREAKS and (not kept or kept[-1].type in _BREAKS):
            continue
        kept.append(child)
    while kept and kept[-1].type in _BREAKS:
        kept.pop()
    _trim_edges(kept)
    return kept


def _trim_edges(children: list[Token]) -> None:
    """Strip the spaces at the ends of each line: the writer would spell them as references."""
    for at, child in enumerate(children):
        if child.type != "text":
            continue
        if at == 0 or children[at - 1].type in _BREAKS:
            child.content = child.content.lstrip()
        if at == len(children) - 1 or children[at + 1].type in _BREAKS:
            child.content = child.content.rstrip()


def _seen(text: str) -> str:
    """*text* without characters that a reader cannot see; a joiner stays between two letters."""
    shown = "".join(_shown(char) for char in text)
    return "".join(
        char for at, char in enumerate(shown) if char not in _JOINERS or _joins(shown, at)
    )


def _shown(char: str) -> str:
    if char in "\n\t" or char in _JOINERS:
        return char
    category = unicodedata.category(char)
    if category in _SEPARATOR_CATEGORIES:
        return "\n"
    unseen = category in _UNSEEN_CATEGORIES or char in _UNSEEN_EXTRAS or ord(char) in _UNSEEN_PLANE
    return "" if unseen else char


def _joins(text: str, at: int) -> bool:
    """True for a joiner between two characters outside ASCII, where it can change a shape."""
    if not 0 < at < len(text) - 1:
        return False
    return all(not c.isascii() and c not in _JOINERS for c in (text[at - 1], text[at + 1]))
