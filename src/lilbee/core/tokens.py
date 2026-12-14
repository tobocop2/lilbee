"""Script-independent token estimates that never read below the real count."""

from __future__ import annotations

import re
from dataclasses import dataclass

BUDGET_CHARS_PER_TOKEN = 3
PROSE_CHARS_PER_TOKEN = 4

_NON_LATIN_RUN = re.compile(r"[^\x00-ɏ]+")
_UNITS_PER_TOKEN = 3
_ASTRAL_START = 0x10000
_ASTRAL_UNITS = 9
_UTF8_ERRORS = "surrogatepass"


@dataclass(frozen=True)
class TextWeight:
    """Latin-range characters, and the units of every other character, in a text.

    A non-Latin character costs its UTF-8 bytes; a character beyond the BMP costs 9.
    """

    latin_chars: int = 0
    other_units: int = 0

    def __add__(self, other: TextWeight) -> TextWeight:
        return TextWeight(
            self.latin_chars + other.latin_chars, self.other_units + other.other_units
        )

    def tokens(self, latin_chars_per_token: int = BUDGET_CHARS_PER_TOKEN) -> int:
        """Tokens this weight costs: Latin at *latin_chars_per_token*, others at 3 units."""
        numerator = _UNITS_PER_TOKEN * self.latin_chars + latin_chars_per_token * self.other_units
        return -(-numerator // (_UNITS_PER_TOKEN * latin_chars_per_token))


def _run_units(run: str) -> int:
    astral = sum(1 for character in run if ord(character) >= _ASTRAL_START)
    return len(run.encode("utf-8", _UTF8_ERRORS)) + astral * (_ASTRAL_UNITS - 4)


def measure_text(text: str) -> TextWeight:
    """Split *text* into its Latin-range characters and the units of the rest."""
    if text.isascii():
        return TextWeight(latin_chars=len(text))
    runs = _NON_LATIN_RUN.findall(text)
    other_chars = sum(len(run) for run in runs)
    return TextWeight(
        latin_chars=len(text) - other_chars, other_units=sum(_run_units(run) for run in runs)
    )


def estimate_tokens(text: str, latin_chars_per_token: int = BUDGET_CHARS_PER_TOKEN) -> int:
    """Token cost of *text*, at least 1, never below the real count in any script."""
    return max(1, measure_text(text).tokens(latin_chars_per_token))


def cut_to_tokens(
    text: str, tokens: int, latin_chars_per_token: int = BUDGET_CHARS_PER_TOKEN
) -> str:
    """The longest start of *text* whose estimate is at most *tokens*."""
    if measure_text(text).tokens(latin_chars_per_token) <= tokens:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if measure_text(text[:middle]).tokens(latin_chars_per_token) <= tokens:
            low = middle
        else:
            high = middle - 1
    return text[:low]
