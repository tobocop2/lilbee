"""The no_mutation_copy marker skips a test whenever the mutation key is in the environment."""

from __future__ import annotations

import importlib.util
from pathlib import Path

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


_MARKED_FILE = """
import pytest

pytestmark = pytest.mark.no_mutation_copy


def test_module_mark_one():
    pass


def test_module_mark_two():
    pass


@pytest.mark.no_mutation_copy
class TestClassMark:
    def test_class_mark(self):
        pass


def test_unmarked():
    pass
"""

# The five rows scripts/mutation_pr.py held in its deselect list. Each row now skips itself.
_FORMER_DESELECT_ROWS = (
    (
        "tests/test_settings_reference.py",
        "TestReferenceIsCurrent",
        "test_committed_file_matches_the_generator",
    ),
    ("tests/test_settings_reference.py", "TestGeneratedFileIsMachineIndependent", None),
    ("tests/test_settings_reference.py", "TestEnvironmentOnlyVariables", None),
    ("tests/test_placement_properties.py", None, None),
    (
        "tests/test_config_startup_gap.py",
        None,
        "test_the_default_path_takes_a_write_made_before_the_product_started",
    ),
)


def test_a_module_or_class_mark_skips_every_test_under_it(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUTANT_UNDER_TEST", "pkg.mod.x_fn__mutmut_1")
    pytester.makeini(_INNER_INI)
    pytester.makeconftest(_INNER_CONFTEST)
    pytester.makepyfile(test_marks=_MARKED_FILE)
    pytester.runpytest_inprocess("-p", "no:cacheprovider").assert_outcomes(passed=1, skipped=3)


def _owner(path: str, klass: str | None, name: str | None):
    """The module, class or test a deselect row named, loaded from its file."""
    spec = importlib.util.spec_from_file_location(
        path.removesuffix(".py").replace("/", "_"), Path(__file__).resolve().parent.parent / path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    found = module
    for part in (klass, name):
        if part:
            found = getattr(found, part)
    return found


def _mark_names(owner) -> set[str]:
    """The names of the marks pytest put on a module, a class or a test."""
    try:
        marks = owner.pytestmark
    except AttributeError:
        return set()
    if not isinstance(marks, list):
        marks = [marks]
    return {mark.name for mark in marks}


class TestFormerDeselectRows:
    """Each row of the mutation script's former deselect list skips itself under the key."""

    @pytest.mark.parametrize(("path", "klass", "name"), _FORMER_DESELECT_ROWS)
    def test_the_row_carries_the_no_mutation_copy_mark(self, path, klass, name):
        assert "no_mutation_copy" in _mark_names(_owner(path, klass, name)), (
            f"{path} must skip itself when MUTANT_UNDER_TEST is set"
        )
