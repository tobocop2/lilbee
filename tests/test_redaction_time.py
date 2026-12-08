"""The detector takes time in proportion to the text, whatever the text holds."""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest

from lilbee.providers.fleet.redact import redact_output

_HASH = "0123456789abcdef0123456789abcdef01234567"
_SIZE = 1000
_GROWTH = 8
# A linear detector takes about _GROWTH times as long on a text _GROWTH times as long; a
# quadratic one takes about _GROWTH squared times as long.
_MAX_RATIO = 3 * _GROWTH


def _timed(text: str, runs: int = 3) -> float:
    best = float("inf")
    for _ in range(runs):
        started = time.perf_counter()
        redact_output(text)
        best = min(best, time.perf_counter() - started)
    return best


_BUILDERS: dict[str, Callable[[int], str]] = {
    "git-hashes": lambda n: "".join(f"commit {_HASH[:-4]}{i:04x}\n" for i in range(n)),
    "spaced-hashes": lambda n: " ".join(_HASH[:-5] + f"{i:05x}" for i in range(n)),
    "paths-with-hashes": lambda n: "".join(
        f"/usr/lib/python3/pkg{i}/{_HASH[:-5]}{i:05x}\n" for i in range(n)
    ),
    "key-run": lambda n: "key" * 4 * n,
    "token-run": lambda n: "token_" * 4 * n,
    "query-key-run": lambda n: "?" + "key" * 4 * n,
    "backslash-run": lambda n: "\\" * 16 * n + "abc",
}


@pytest.mark.parametrize("name", list(_BUILDERS))
def test_the_time_grows_in_proportion_to_the_text(name: str) -> None:
    build = _BUILDERS[name]
    small, large = build(_SIZE), build(_SIZE * _GROWTH)
    assert len(large) >= _GROWTH * len(small) * 0.9
    ratio = _timed(large) / max(_timed(small), 1e-4)
    assert ratio < _MAX_RATIO


def test_the_builders_are_not_empty() -> None:
    assert _BUILDERS
    assert all(build(_SIZE) for build in _BUILDERS.values())
