"""Blocking work that a request runs in a thread to its end."""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Callable
from typing import TypeVar

_Result = TypeVar("_Result")


async def to_thread_unbroken(work: Callable[[], _Result], *, keep_cancel: bool = True) -> _Result:
    """Run blocking *work* in a thread to its end; a cancel that arrives meanwhile waits for it.

    With *keep_cancel* the caller is cancelled again when *work* has returned, so its
    next await raises. Without it the cancels are dropped, and the caller can answer.
    """
    task = asyncio.current_task()
    earlier = 0 if task is None else task.cancelling()
    # A bare future, not a task: the loop's teardown cancels every task it still has.
    context = contextvars.copy_context()
    running = asyncio.get_running_loop().run_in_executor(None, context.run, work)
    cancelled = False
    while not running.done():
        try:
            await asyncio.shield(running)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled and task is not None:
        if keep_cancel:
            task.cancel()
        else:
            while task.cancelling() > earlier:
                task.uncancel()
    return running.result()
