"""A pytest plugin that hands each test the engine adapters in the order of the engine names."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import Any, cast

import pytest


def put_adapters_in_engine_order() -> None:
    """Reorder ``choice.ADAPTERS`` by ``EngineName``; leave it alone when it is in order."""
    choice = sys.modules.get("lilbee.providers.fleet.engines.choice")
    if choice is None:
        return
    from lilbee.providers.fleet.engines.base import EngineName

    adapters = cast("dict[EngineName, Any]", choice.ADAPTERS)
    wanted = [name for name in EngineName if name in adapters]
    if list(adapters) == [*wanted, *(name for name in adapters if name not in wanted)]:
        return
    held = dict(adapters)
    adapters.clear()
    adapters.update({name: held.pop(name) for name in wanted})
    adapters.update(held)


@pytest.fixture(autouse=True)
def _adapters_keep_engine_order() -> Iterator[None]:
    """Hand each test ``choice.ADAPTERS`` in the order of ``EngineName``.

    ``monkeypatch.delitem`` puts a deleted key back at the end, so a test that deletes adapters
    reorders the shared mapping for every later test in the process.
    """
    put_adapters_in_engine_order()
    yield
    put_adapters_in_engine_order()
