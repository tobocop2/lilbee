"""Lets a test see what a closed stream leaves to the request loop."""

from __future__ import annotations

from lilbee.runtime.asyncio_loop import request_loop


def run_queued_steps() -> None:
    """Return once the request loop has started all that was queued on it before."""

    async def last_in_line() -> None:
        """The loop runs in order, so this ends after each earlier step."""

    request_loop.run(last_in_line())
