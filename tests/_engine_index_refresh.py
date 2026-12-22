"""Wait for the background read of the published engine list."""

from __future__ import annotations

import threading

from lilbee.providers.fleet.engine_index import REFRESH_THREAD


def refresh_threads() -> list[threading.Thread]:
    """The background reads that run now."""
    return [t for t in threading.enumerate() if t.name == REFRESH_THREAD]


def wait_for_refresh() -> None:
    """Return when no background read runs."""
    for thread in refresh_threads():
        thread.join(30)
        assert not thread.is_alive()
