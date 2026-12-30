"""A fixed clock and a process time zone for the date range tests, and the clock tick."""

from __future__ import annotations

import time
from datetime import UTC, datetime

import pytest

needs_tzset = pytest.mark.skipif(not hasattr(time, "tzset"), reason="no time.tzset on this OS")

# A full wait can read this much less: on Windows time.monotonic() steps by 15 or 16 ms.
CLOCK_TICK_S = 0.017


class FrozenClock(datetime):
    """A ``datetime`` whose ``now`` is a fixed instant."""

    frozen = datetime(2026, 3, 22, 15, 30, tzinfo=UTC)

    @classmethod
    def now(cls, tz=None):
        return cls.fromtimestamp(cls.frozen.timestamp(), tz)
