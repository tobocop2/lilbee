"""The closing stand-in for the loop runner leaves no coroutine un-awaited."""

from __future__ import annotations

import gc
import warnings

import pytest

from tests._closing_run import closing_run


async def _answer() -> int:
    return 1


def test_closing_run_returns_its_result_and_closes_the_coroutine() -> None:
    coro = _answer()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert closing_run("done")(coro) == "done"
        del coro
        gc.collect()
    assert [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)] == []


def test_closing_run_raises_its_error_after_closing_the_coroutine() -> None:
    coro = _answer()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="disk"):
            closing_run(raises=RuntimeError("disk"))(coro)
        del coro
        gc.collect()
    assert [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)] == []
