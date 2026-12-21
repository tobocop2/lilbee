"""Unicode character classes: word tokens, and the combining sequences of a slug."""

from __future__ import annotations

from dataclasses import dataclass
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
# A combining character sequence (Unicode D56): a base and its marks, or a leading run of marks.
_COMBINING_SEQUENCE_RE = regex.compile(r"(?:(?P<base>\P{M})|(?=\p{M}))(?P<marks>\p{M}*)")
_SLUG_BASE_RE = regex.compile(r"[[\p{L}\p{N}]--\p{Default_Ignorable_Code_Point}]", regex.V1)
_UNKEPT_MARK_RE = regex.compile(r"[\p{Me}\p{Default_Ignorable_Code_Point}]")
_LOGOGRAPHIC_RE = regex.compile(r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]")


@dataclass(frozen=True)
class CombiningSequence:
    """One combining character sequence; *base* is empty for a leading run of marks."""

    base: str
    marks: str

    @property
    def text(self) -> str:
        """The sequence as written."""
        return self.base + self.marks


def combining_sequences(text: str) -> list[CombiningSequence]:
    """*text* split into its combining character sequences, in order."""
    return [
        CombiningSequence(match.group("base") or "", match.group("marks"))
        for match in _COMBINING_SEQUENCE_RE.finditer(text)
    ]


def is_slug_base(char: str) -> bool:
    """Whether *char* is a letter or number that renders (not default-ignorable)."""
    return _SLUG_BASE_RE.fullmatch(char) is not None


def has_logographic_script(text: str) -> bool:
    """Whether *text* holds a Han, Hiragana, Katakana or Hangul character."""
    return _LOGOGRAPHIC_RE.search(text) is not None


def visible_combining_marks(marks: str) -> str:
    """*marks* without enclosing marks and default-ignorable ones (variation selectors, CGJ)."""
    visible: str = _UNKEPT_MARK_RE.sub("", marks)
    return visible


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
