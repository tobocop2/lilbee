"""A sync httpx transport whose requests each end at their own cancel or wait stop."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Iterator
from typing import cast

import httpx

from lilbee.runtime.asyncio_loop import close_logged, close_soon, request_loop
from lilbee.runtime.cancellation import (
    CancelSignal,
    EitherSet,
    TaskCancelledError,
    stop_if_set,
    wait_stop,
)

CANCEL_EXTENSION = "lilbee_cancel"
"""The request extension that holds the ``CancelSignal`` of one request."""
IDLE_EXTENSION = "lilbee_idle_s"
"""The request extension that bounds each later body read of a request with a cancel, in seconds."""

_LOADED_FOR_S = 30.0
"""How long after an answer the engine counts as loaded. An idle unload takes a minute or more."""


class RequestTransport(httpx.BaseTransport):
    """Runs a request with a cancel or a wait stop as one task on the request loop.

    Any other request is sent directly. The caller's thread waits for the task. A set cancel
    ends that task alone, which closes its connection in any phase: the connect, the wait for
    headers, or the body. A wait stop (``stop_waits_on``) refuses a new request. It ends a
    sent one only when the engine may still load its model, with no answer to a POST in the
    last ``_LOADED_FOR_S``, and only until the headers arrive.
    """

    def __init__(self, direct: httpx.BaseTransport, cancellable: httpx.AsyncBaseTransport) -> None:
        self._direct = direct
        self._cancellable = cancellable
        self._answered_at = -math.inf

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        cancel: CancelSignal | None = request.extensions.get(CANCEL_EXTENSION)
        stop = wait_stop()
        # A caller that no longer waits for this work sends the engine nothing more.
        stop_if_set(stop)
        loaded = time.monotonic() - self._answered_at < _LOADED_FOR_S
        load_stop = None if loaded else stop
        if cancel is None and load_stop is None:
            return self._noted(request, self._direct.handle_request(request))
        opened: list[httpx.Response] = []
        loop = request_loop.get()

        async def answer() -> httpx.Response:
            resp = await self._cancellable.handle_async_request(request)
            opened.append(resp)
            return resp

        try:
            resp = request_loop.run(answer(), EitherSet(cancel, load_stop))
        except TaskCancelledError:
            # The loop runs this after the cancel of the task, so no response comes later.
            asyncio.run_coroutine_threadsafe(_close_each(opened), request_loop.get())
            raise
        answered = httpx.Response(
            resp.status_code,
            headers=resp.headers,
            stream=_Body(resp, request, EitherSet(cancel), loop),
            extensions=resp.extensions,
        )
        return self._noted(request, answered)

    def _noted(self, request: httpx.Request, resp: httpx.Response) -> httpx.Response:
        if request.method == "POST" and resp.status_code == httpx.codes.OK:
            self._answered_at = time.monotonic()
        return resp

    def close(self) -> None:
        self._direct.close()
        asyncio.run_coroutine_threadsafe(self._cancellable.aclose(), request_loop.get())


async def _close_each(responses: list[httpx.Response]) -> None:
    for resp in responses:
        await resp.aclose()


class _Body(httpx.SyncByteStream):
    """A response body read chunk by chunk, each read under the request's cancel."""

    def __init__(
        self,
        resp: httpx.Response,
        request: httpx.Request,
        cancel: CancelSignal,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self._resp = resp
        self._request = request
        self._cancel = cancel
        self._loop = loop
        # An async transport always answers with an async stream.
        self._chunks = cast(httpx.AsyncByteStream, resp.stream).__aiter__()

    def __iter__(self) -> Iterator[bytes]:
        while (chunk := request_loop.run(self._next(), self._cancel)) is not None:
            yield chunk

    async def _next(self) -> bytes | None:
        idle = self._request.extensions.get(IDLE_EXTENSION)
        try:
            async with asyncio.timeout(idle):
                chunk = await anext(self._chunks, None)
        except TimeoutError as exc:
            raise httpx.ReadTimeout("No answer in time.", request=self._request) from exc
        if chunk is None:
            # The next request finds the connection back in the pool.
            await close_logged(self._resp.aclose)
        return chunk

    def close(self) -> None:
        close_soon(self._loop, self._resp.aclose)
