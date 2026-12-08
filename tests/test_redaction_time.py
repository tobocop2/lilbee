"""The detector takes time in proportion to the text, whatever the text holds."""

from __future__ import annotations

import time

import pytest

from lilbee.providers.fleet.redact import redact_output

_HASH = "0123456789abcdef0123456789abcdef01234567"
# The slowest text here takes well under a second; a pattern that backtracks over the whole
# text takes a minute on the same input.
_BOUND_SECONDS = 2.0


def _timed(text: str, runs: int = 1) -> float:
    best = float("inf")
    for _ in range(runs):
        started = time.perf_counter()
        redact_output(text)
        best = min(best, time.perf_counter() - started)
    return best


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            "".join(f"commit {_HASH[:-4]}{i:04x}\n" for i in range(3000)), id="git-hashes"
        ),
        pytest.param(" ".join(_HASH[:-5] + f"{i:05x}" for i in range(3000)), id="spaced-hashes"),
        pytest.param(
            "".join(f"/usr/lib/python3/pkg{i}/{_HASH[:-5]}{i:05x}\n" for i in range(3000)),
            id="paths-with-hashes",
        ),
        pytest.param("key" * 7000, id="key-run"),
        pytest.param("token_" * 7000, id="token-run"),
        pytest.param("?" + "key" * 7000, id="query-key-run"),
        pytest.param("\\" * 50000 + "abc", id="backslash-run"),
    ],
)
def test_a_large_text_is_redacted_in_a_bounded_time(text: str) -> None:
    assert _timed(text) < _BOUND_SECONDS


def test_the_time_grows_in_proportion_to_the_text() -> None:
    small = "".join(f"commit {_HASH[:-4]}{i:04x}\n" for i in range(1500))
    large = small * 4
    ratio = _timed(large, runs=3) / max(_timed(small, runs=3), 1e-4)
    assert ratio < 12
