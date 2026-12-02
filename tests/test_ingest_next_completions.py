"""The ingest window waits on files and the plan prefetch together, and counts only files."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

from lilbee.data.ingest import pipeline


async def _park(gate: asyncio.Event) -> str:
    await gate.wait()
    return "done"


async def _cancel(*futures: asyncio.Future[Any]) -> None:
    for future in futures:
        future.cancel()
    for future in futures:
        with contextlib.suppress(asyncio.CancelledError):
            await future


async def test_pending_prefetch_is_not_counted_as_a_running_file() -> None:
    """A file finishes while the prefetch is unresolved: only the other file stays in the window."""
    finish_first = asyncio.Event()
    first = asyncio.ensure_future(_park(finish_first))
    second = asyncio.ensure_future(_park(asyncio.Event()))
    prefetch: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

    try:
        finish_first.set()
        completed, remaining = await pipeline._next_completions({first, second}, prefetch)

        assert set(completed) == {first}
        assert remaining == {second}
        assert not prefetch.done()
    finally:
        await _cancel(first, second, prefetch)


async def test_finished_prefetch_is_reported_and_files_keep_running() -> None:
    """The prefetch resolves first: it comes back as completed and both files stay in the window."""
    first = asyncio.ensure_future(_park(asyncio.Event()))
    second = asyncio.ensure_future(_park(asyncio.Event()))
    prefetch: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

    try:
        prefetch.set_result(None)
        completed, remaining = await pipeline._next_completions({first, second}, prefetch)

        assert set(completed) == {prefetch}
        assert remaining == {first, second}
    finally:
        await _cancel(first, second, prefetch)
