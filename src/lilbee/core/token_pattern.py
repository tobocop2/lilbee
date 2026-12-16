"""Regex source for word tokens: letters, digits, marks, and joiners between letters or marks."""

from __future__ import annotations

from typing import TypeAlias

import regex

TokenRegex: TypeAlias = regex.Pattern[str]

WORD_CLASS = r"\p{L}\p{N}\p{M}"
ZWNJ = "\u200c"
ZWJ = "\u200d"
_JOINERS = rf"{ZWNJ}{ZWJ}"
_LETTER_OR_MARK = r"\p{L}\p{M}"
# ZWNJ and ZWJ join two letters or marks (Persian stems, Indic conjuncts); anywhere else they split.
_JOINED = rf"(?<=[{_LETTER_OR_MARK}])[{_JOINERS}](?=[{_LETTER_OR_MARK}])"


def token_unit(extra_chars: str = "") -> str:
    """Regex source for one token unit: a word char, any of *extra_chars*, or a joined joiner."""
    return rf"(?:[{WORD_CLASS}{extra_chars}]|{_JOINED})"


def no_token_after(extra_chars: str = "") -> str:
    """Regex source asserting no token unit starts at the current position."""
    return rf"(?!{token_unit(extra_chars)})"


def compile_token_pattern(source: str) -> TokenRegex:
    """Compile token-class regex source, case-insensitively."""
    return regex.compile(source, regex.IGNORECASE)


def _token_run(extra_chars: str = "") -> str:
    """Regex source for a token as runs of word chars joined by single joiners."""
    run = rf"[{WORD_CLASS}{extra_chars}]+"
    return rf"{run}(?:{_JOINED}{run})*"


class TokenPattern:
    """Token matcher that uses the plain word-run pattern for text with no joiner."""

    def __init__(self, extra_chars: str = "") -> None:
        self._joined = regex.compile(_token_run(extra_chars))
        self._plain = regex.compile(rf"[{WORD_CLASS}{extra_chars}]+")

    def findall(self, text: str) -> list[str]:
        """Return every token in `text`."""
        has_joiner = any(joiner in text for joiner in _JOINERS)
        found: list[str] = (self._joined if has_joiner else self._plain).findall(text)
        return found


TOKEN_RE = TokenPattern()
TOKEN_WITH_UNDERSCORE_RE = TokenPattern("_")
