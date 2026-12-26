"""Write the ids a test session collected, before any plugin splits the suite."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import pytest

COLLECTED_ENV = "LILBEE_TEST_SHARD_COLLECTED"


def record_collected(items: Sequence[pytest.Item]) -> None:
    """Write the ids of *items* to the file that ``COLLECTED_ENV`` names.

    The variable is removed once read, so a pytest run that a test starts does not
    overwrite the file. Under xdist each worker collects the same list, and the
    first worker alone writes it.
    """
    target = os.environ.pop(COLLECTED_ENV, None)
    if not target or os.environ.get("PYTEST_XDIST_WORKER", "gw0") != "gw0":
        return
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{item.nodeid}\n" for item in items), encoding="utf-8")
