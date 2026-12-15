"""Token estimates: a UTF-8 bytes bound for non-ASCII text, a character rule for ASCII."""

from __future__ import annotations

import re
from dataclasses import dataclass

BUDGET_CHARS_PER_TOKEN = 3
"""ASCII characters per token for a budget, rounded up."""
PROSE_CHARS_PER_TOKEN = 4
"""ASCII characters per token for a typical count, rounded down by :func:`estimate_tokens`."""

_NON_ASCII_RUN = re.compile(r"[^\x00-\x7f]+")
_UNITS_PER_TOKEN = 1
_UTF8_ERRORS = "surrogatepass"

_SIZING_NON_LATIN_RUN = re.compile(r"[^\x00-ɏ]+")
_SIZING_UNITS_PER_TOKEN = 3
_SIZING_ASTRAL_START = 0x10000
_SIZING_ASTRAL_EXTRA_UNITS = 5


@dataclass(frozen=True)
class TextWeight:
    """The ASCII characters of a text and the token units of the rest (one per UTF-8 byte)."""

    ascii_chars: int = 0
    other_units: int = 0

    def __add__(self, other: TextWeight) -> TextWeight:
        return TextWeight(
            self.ascii_chars + other.ascii_chars, self.other_units + other.other_units
        )

    def tokens(self, ascii_chars_per_token: int = BUDGET_CHARS_PER_TOKEN) -> int:
        """Tokens this weight costs, rounded up: ASCII at the given rate, others per unit."""
        numerator = _UNITS_PER_TOKEN * self.ascii_chars + ascii_chars_per_token * self.other_units
        return -(-numerator // (_UNITS_PER_TOKEN * ascii_chars_per_token))


def _run_units(run: str) -> int:
    return len(run.encode("utf-8", _UTF8_ERRORS))


def measure_text(text: str) -> TextWeight:
    """Split *text* into its ASCII characters and the units of the rest."""
    if text.isascii():
        return TextWeight(ascii_chars=len(text))
    runs = _NON_ASCII_RUN.findall(text)
    other_chars = sum(len(run) for run in runs)
    return TextWeight(
        ascii_chars=len(text) - other_chars, other_units=sum(_run_units(run) for run in runs)
    )


def estimate_tokens(text: str, ascii_chars_per_token: int = BUDGET_CHARS_PER_TOKEN) -> int:
    """Token cost of *text*, at least 1.

    Each non-ASCII character costs its UTF-8 bytes, which no byte-level BPE count exceeds.
    ASCII is a character rule, not a bound: token-dense ASCII (code, hex) can read low.
    ASCII rounds up at the budget rate and down at the prose rate.
    """
    weight = measure_text(text)
    if ascii_chars_per_token == PROSE_CHARS_PER_TOKEN:
        whole_groups = weight.ascii_chars - weight.ascii_chars % PROSE_CHARS_PER_TOKEN
        weight = TextWeight(whole_groups, weight.other_units)
    return max(1, weight.tokens(ascii_chars_per_token))


def cut_to_tokens(
    text: str, tokens: int, ascii_chars_per_token: int = BUDGET_CHARS_PER_TOKEN
) -> str:
    """The longest start of *text* whose weight is at most *tokens*."""
    if measure_text(text).tokens(ascii_chars_per_token) <= tokens:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if measure_text(text[:middle]).tokens(ascii_chars_per_token) <= tokens:
            low = middle
        else:
            high = middle - 1
    return text[:low]


def _sizing_units(run: str) -> int:
    astral = sum(1 for character in run if ord(character) >= _SIZING_ASTRAL_START)
    return len(run.encode("utf-8", _UTF8_ERRORS)) + astral * _SIZING_ASTRAL_EXTRA_UNITS


def sizing_tokens(text: str) -> int:
    """Typical token count of *text* for chunk sizing, near the real count; not a bound.

    A Latin-range character is one unit, any other its UTF-8 bytes (beyond the BMP, 9).
    """
    runs = _SIZING_NON_LATIN_RUN.findall(text)
    latin_chars = len(text) - sum(len(run) for run in runs)
    units = latin_chars + sum(_sizing_units(run) for run in runs)
    return max(1, -(-units // _SIZING_UNITS_PER_TOKEN))
