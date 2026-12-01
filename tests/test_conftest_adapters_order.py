"""The repo conftest hands each test the engine adapters in the order of the engine names."""

from __future__ import annotations

_INNER_CONFTEST = """
from tests._adapters_order import _adapters_keep_engine_order  # noqa: F401
"""

# The first test deletes every adapter in order and puts them back, as the picker tests do;
# monkeypatch returns the last deleted key first, so the mapping ends reversed. The second test
# runs next in the same process.
_INNER_TEST = """
from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.base import EngineName

_IN_ORDER = [name for name in EngineName if name in choice.ADAPTERS]


def test_a_test_deletes_and_restores_every_adapter(monkeypatch):
    for name in list(choice.ADAPTERS):
        monkeypatch.delitem(choice.ADAPTERS, name)
    assert list(choice.ADAPTERS) == []


def test_the_next_test_gets_the_adapters_in_order():
    assert list(choice.ADAPTERS) == _IN_ORDER
    assert len(_IN_ORDER) > 1
"""


def test_a_deleted_adapter_returns_to_its_place_for_the_next_test(pytester):
    """A key that monkeypatch restores at the end of the mapping must not outlive its test."""
    pytester.makeconftest(_INNER_CONFTEST)
    pytester.makepyfile(_INNER_TEST)

    result = pytester.runpytest_inprocess("-p", "no:cacheprovider", "-p", "no:randomly")

    result.assert_outcomes(passed=2)
