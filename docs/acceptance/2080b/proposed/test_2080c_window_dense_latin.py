"""Proposed tests for the fix round of #2294: the chat window keeps every turn the count fits.

The fix lane moves these into the chat window test file beside the tests of the count path.
The count is a stub that is additive over messages, so the most turns it fits is exact.
"""

from __future__ import annotations

import math
import random

import pytest

from lilbee.providers.windowing import fit_chat_window

BUDGET = 2944
TURNS = 61
SYSTEM = {"role": "system", "content": "Answer the question from the conversation."}
HEX_DIGITS = "0123456789abcdef"
CODE_PIECES = ["if(x[i]!=y){", "}else{", "a+=b*c;", "fn(&mut v);", "x->y.z()", "0x1f,0x2e,"]
# Tokens per character of each text under the stub count; the character estimate is 1 / 3.
RATES = {"hex": 0.75, "code": 0.5}
# One count of the character fit, then a bisection over at most 61 starts.
MOST_COUNTS = 1 + math.ceil(math.log2(TURNS)) + 1


def _text(kind: str, rng: random.Random) -> str:
    if kind == "hex":
        return "".join(rng.choice(HEX_DIGITS) for _ in range(rng.randint(40, 400)))
    return " ".join(rng.choice(CODE_PIECES) for _ in range(rng.randint(8, 60)))


def _turns(kind: str, seed: int) -> list[dict[str, str]]:
    rng = random.Random(f"{kind}:{seed}")
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": _text(kind, rng)}
        for i in range(TURNS)
    ]


def _stub_count(kept: list[dict[str, str]], rate: float) -> int:
    return sum(math.ceil(len(m["content"]) * rate) + 8 for m in kept)


def _most_turns(turns: list[dict[str, str]], rate: float) -> int:
    """The most newest turns whose count, with the system message, fits the budget."""
    return max(
        n for n in range(1, len(turns) + 1) if _stub_count([SYSTEM, *turns[-n:]], rate) <= BUDGET
    )


@pytest.mark.parametrize("kind", ["hex", "code"])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_a_dense_latin_history_keeps_every_turn_the_count_fits(kind: str, seed: int) -> None:
    rate = RATES[kind]
    turns = _turns(kind, seed)
    result = fit_chat_window([SYSTEM, *turns], None, BUDGET, lambda kept: _stub_count(kept, rate))
    assert result.fits
    assert len(result.messages) - 1 == _most_turns(turns, rate)
    assert result.messages == [SYSTEM, *turns[-_most_turns(turns, rate) :]]
    assert result.prompt_tokens == _stub_count(result.messages, rate)


@pytest.mark.parametrize("kind", ["hex", "code"])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_the_count_search_of_a_dense_history_asks_about_log2_counts(kind: str, seed: int) -> None:
    rate = RATES[kind]
    asked: list[int] = []

    def count(kept: list[dict[str, str]]) -> int:
        asked.append(len(kept))
        return _stub_count(kept, rate)

    fit_chat_window([SYSTEM, *_turns(kind, seed)], None, BUDGET, count)
    assert 1 <= len(asked) <= MOST_COUNTS
