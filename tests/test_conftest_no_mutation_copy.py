"""The no_mutation_copy marker skips a test whenever the mutation key is in the environment."""

from __future__ import annotations

import pytest

pytest_plugins = ["pytester"]

_INNER_CONFTEST = """
from tests.conftest import pytest_collection_modifyitems
"""

_INNER_INI = """
[pytest]
markers =
    no_mutation_copy: skip under a mutation run
"""

_INNER_TEST = """
import pytest


@pytest.mark.no_mutation_copy
def test_marked():
    pass


def test_unmarked():
    pass
"""


def _run(pytester: pytest.Pytester) -> pytest.RunResult:
    pytester.makeini(_INNER_INI)
    pytester.makeconftest(_INNER_CONFTEST)
    pytester.makepyfile(test_inner=_INNER_TEST)
    return pytester.runpytest_inprocess("-p", "no:cacheprovider")


@pytest.mark.parametrize("value", ["", "stats", "fail", "pkg.mod.x_fn__mutant_3"])
def test_a_marked_test_skips_when_the_key_holds_any_value(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("MUTANT_UNDER_TEST", value)
    _run(pytester).assert_outcomes(passed=1, skipped=1)


def test_a_marked_test_runs_when_the_key_is_absent(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MUTANT_UNDER_TEST", raising=False)
    _run(pytester).assert_outcomes(passed=2, skipped=0)
