"""The stop of a one-shot chat request whose client went away."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from litestar import Request
from litestar.exceptions import HTTPException

from lilbee.runtime.cancellation import TaskCancelledError

_T = TypeVar("_T")

_CLIENT_CLOSED_REQUEST = 499
"""The status for a request whose client left before the answer."""


async def until_client_leaves(
    request: Request[Any, Any, Any], work: Callable[[threading.Event], Awaitable[_T]]
) -> _T:
    """The result of *work*, which gets the event that is set once the client disconnects.

    Work that ends for that reason raises an ``HTTPException`` with status 499.
    """
    left = threading.Event()
    watch = asyncio.ensure_future(_note_disconnect(request, left))
    try:
        return await work(left)
    except TaskCancelledError as exc:
        if not left.is_set():
            raise
        raise HTTPException(
            status_code=_CLIENT_CLOSED_REQUEST, detail="The client closed the request."
        ) from exc
    finally:
        left.set()
        watch.cancel()


async def _note_disconnect(request: Request[Any, Any, Any], left: threading.Event) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass
    left.set()
