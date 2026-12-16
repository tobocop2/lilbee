"""Token estimates: a UTF-8 bytes bound for non-Latin text, a character rule for Latin."""

from __future__ import annotations

import re
from dataclasses import dataclass

BUDGET_CHARS_PER_TOKEN = 3
"""Latin characters per token for a budget, rounded up."""
PROSE_CHARS_PER_TOKEN = 4
"""Latin characters per token for a typical count, rounded down by :func:`estimate_tokens`."""

_NON_LATIN_RUN = re.compile(r"[^\x00-ɏ]+")
_UNITS_PER_TOKEN = 1
_UTF8_ERRORS = "surrogatepass"

_SIZING_UNITS_PER_TOKEN = 3
_SIZING_ASTRAL_START = 0x10000
_SIZING_ASTRAL_EXTRA_UNITS = 5


@dataclass(frozen=True)
class TextWeight:
    """The Latin characters of a text (below U+0250) and the token units of the rest."""

    latin_chars: int = 0
    other_units: int = 0

    def __add__(self, other: TextWeight) -> TextWeight:
        return TextWeight(
            self.latin_chars + other.latin_chars, self.other_units + other.other_units
        )

    def tokens(self, latin_chars_per_token: int = BUDGET_CHARS_PER_TOKEN) -> int:
        """Tokens this weight costs, rounded up: Latin at the given rate, others per unit."""
        numerator = _UNITS_PER_TOKEN * self.latin_chars + latin_chars_per_token * self.other_units
        return -(-numerator // (_UNITS_PER_TOKEN * latin_chars_per_token))


def _run_units(run: str) -> int:
    return len(run.encode("utf-8", _UTF8_ERRORS))


def _non_latin_runs(text: str) -> list[str]:
    return [] if text.isascii() else _NON_LATIN_RUN.findall(text)


def measure_text(text: str) -> TextWeight:
    """Split *text* into its Latin characters and the UTF-8 bytes of the rest."""
    runs = _non_latin_runs(text)
    other_chars = sum(len(run) for run in runs)
    return TextWeight(
        latin_chars=len(text) - other_chars, other_units=sum(_run_units(run) for run in runs)
    )


def estimate_tokens(text: str, latin_chars_per_token: int = BUDGET_CHARS_PER_TOKEN) -> int:
    """Token cost of *text*, at least 1.

    Each non-Latin character costs its UTF-8 bytes, which no byte-level BPE count exceeds.
    Latin is a character rule, not a bound: token-dense ASCII (code, hex) can read low.
    Latin rounds up at the budget rate and down at the prose rate.
    """
    weight = measure_text(text)
    if latin_chars_per_token == PROSE_CHARS_PER_TOKEN:
        whole_groups = weight.latin_chars - weight.latin_chars % PROSE_CHARS_PER_TOKEN
        weight = TextWeight(whole_groups, weight.other_units)
    return max(1, weight.tokens(latin_chars_per_token))


def cut_to_tokens(
    text: str, tokens: int, latin_chars_per_token: int = BUDGET_CHARS_PER_TOKEN
) -> str:
    """The longest start of *text* whose weight is at most *tokens*."""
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


def _sizing_units(run: str) -> int:
    astral = sum(1 for character in run if ord(character) >= _SIZING_ASTRAL_START)
    return len(run.encode("utf-8", _UTF8_ERRORS)) + astral * _SIZING_ASTRAL_EXTRA_UNITS


def sizing_tokens(text: str) -> int:
    """Typical token count of *text* for chunk sizing, near the real count; not a bound.

    A Latin-range character is one unit, any other its UTF-8 bytes (beyond the BMP, 9).
    """
    runs = _non_latin_runs(text)
    latin_chars = len(text) - sum(len(run) for run in runs)
    units = latin_chars + sum(_sizing_units(run) for run in runs)
    return max(1, -(-units // _SIZING_UNITS_PER_TOKEN))
