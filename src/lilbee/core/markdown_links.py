"""Bounds the search for addresses written without link syntax in Markdown that a screen draws."""

from __future__ import annotations

import re

from markdown_it import MarkdownIt
from markdown_it.rules_core import StateCore

# What can start a bare address. The parser can look through the rest of a block at each one,
# and every address it finds is one more style run to lay out.
LINK_START = re.compile(r"@|//|\.[^\W\d_]{2}")
# Starts times the length of one block. Past it the block shows bare addresses as plain text.
_SEARCH_LIMIT = 10_000_000


def bound_link_search(parser: MarkdownIt) -> MarkdownIt:
    """*parser*, which searches no costly block for bare addresses; link syntax still works."""
    parser.core.ruler.before("inline", "lilbee_link_bound", _parse_costly_blocks)
    return parser


def screen_parser() -> MarkdownIt:
    """The parser of the Markdown widget, with the search for bare addresses bounded."""
    return bound_link_search(MarkdownIt("gfm-like"))


def _parse_costly_blocks(state: StateCore) -> None:
    """Parse each costly block without the search, and leave the other rules nothing to redo."""
    for token in state.tokens:
        if token.type != "inline" or not _costly(token.content):
            continue
        token.children = []
        searched = state.md.options["linkify"]
        state.md.options["linkify"] = False
        state.md.inline.parse(token.content, state.md, state.env, token.children)
        state.md.options["linkify"] = searched
        token.content = ""


def _costly(block: str) -> bool:
    return len(LINK_START.findall(block)) * len(block) > _SEARCH_LIMIT
