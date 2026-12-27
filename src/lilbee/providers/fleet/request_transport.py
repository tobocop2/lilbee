"""A sync httpx transport whose requests each end at their own cancel."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator
from typing import cast

import httpx

from lilbee.runtime.asyncio_loop import request_loop
from lilbee.runtime.cancellation import CancelSignal, TaskCancelledError

CANCEL_EXTENSION = "lilbee_cancel"
"""The request extension that holds the ``CancelSignal`` of one request."""
IDLE_EXTENSION = "lilbee_idle_s"
"""The request extension that bounds each later body read of a request with a cancel, in seconds."""


class RequestTransport(httpx.BaseTransport):
    """Runs a request with a cancel as one task on the request loop; sends any other directly.

    The caller's thread waits for the task. A set cancel ends that task alone, which closes
    its connection in any phase: the connect, the wait for headers, or the body.
    """

    def __init__(self, direct: httpx.BaseTransport, cancellable: httpx.AsyncBaseTransport) -> None:
        self._direct = direct
        self._cancellable = cancellable

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        cancel: CancelSignal | None = request.extensions.get(CANCEL_EXTENSION)
        if cancel is None:
            return self._direct.handle_request(request)
        opened: list[httpx.Response] = []

        async def answer() -> httpx.Response:
            resp = await self._cancellable.handle_async_request(request)
            opened.append(resp)
            return resp

        try:
            resp = request_loop.run(answer(), cancel)
        except TaskCancelledError:
            # The loop runs this after the cancel of the task, so no response comes later.
            asyncio.run_coroutine_threadsafe(_close_each(opened), request_loop.get())
            raise
        return httpx.Response(
            resp.status_code,
            headers=resp.headers,
            stream=_Body(resp, request, cancel),
            extensions=resp.extensions,
        )

    def close(self) -> None:
        self._direct.close()
        asyncio.run_coroutine_threadsafe(self._cancellable.aclose(), request_loop.get())


async def _close_each(responses: list[httpx.Response]) -> None:
    for resp in responses:
        await resp.aclose()


class _Body(httpx.SyncByteStream):
    """A response body read chunk by chunk, each read under the request's cancel."""

    def __init__(self, resp: httpx.Response, request: httpx.Request, cancel: CancelSignal) -> None:
        self._resp = resp
        self._request = request
        self._cancel = cancel
        # An async transport always answers with an async stream.
        self._chunks = cast(httpx.AsyncByteStream, resp.stream).__aiter__()

    def __iter__(self) -> Iterator[bytes]:
        while (chunk := request_loop.run(self._next(), self._cancel)) is not None:
            yield chunk

    async def _next(self) -> bytes | None:
        idle = self._request.extensions.get(IDLE_EXTENSION)
        try:
            async with asyncio.timeout(idle):
                return await anext(self._chunks, None)
        except TimeoutError as exc:
            raise httpx.ReadTimeout("No answer in time.", request=self._request) from exc

    def close(self) -> None:
        with contextlib.suppress(httpx.TransportError):
            request_loop.run(self._resp.aclose())
