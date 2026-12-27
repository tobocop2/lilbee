"""The sync transport that runs each request as its own task closes what a stop leaves."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from lilbee.providers.fleet.request_transport import CANCEL_EXTENSION, RequestTransport
from lilbee.runtime.asyncio_loop import BackgroundLoop, request_loop
from lilbee.runtime.cancellation import TaskCancelledError

_WAIT_S = 30.0


class _Body(httpx.AsyncByteStream):
    """A body that tells when its connection is released."""

    def __init__(self) -> None:
        self.closed = threading.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"words"

    async def aclose(self) -> None:
        self.closed.set()


class _AnswersWhenAsked(httpx.AsyncBaseTransport):
    """An engine whose headers come at the moment the test picks."""

    def __init__(self) -> None:
        self.body = _Body()
        self.answered = threading.Event()
        self._go = asyncio.Event()

    async def handle_async_request(self, _request: httpx.Request) -> httpx.Response:
        await self._go.wait()
        # Runs after the step that ends the request, so the response is out by then.
        asyncio.get_running_loop().call_soon(self.answered.set)
        return httpx.Response(200, stream=self.body)

    def answer(self) -> None:
        request_loop.get().call_soon_threadsafe(self._go.set)
        assert self.answered.wait(_WAIT_S)


class _SetAsTheAnswerComes:
    """A cancel that turns set right after the headers arrived."""

    def __init__(self, engine: _AnswersWhenAsked) -> None:
        self._engine = engine
        self._reads = 0

    def is_set(self) -> bool:
        self._reads += 1
        if self._reads == 1:
            return False
        if self._reads == 2:
            self._engine.answer()
        return True


def test_a_response_that_arrives_together_with_the_stop_is_closed() -> None:
    engine = _AnswersWhenAsked()
    request = httpx.Request(
        "POST", "http://engine", extensions={CANCEL_EXTENSION: _SetAsTheAnswerComes(engine)}
    )
    with pytest.raises(TaskCancelledError):
        RequestTransport(httpx.MockTransport(_refuses), engine).handle_request(request)
    assert engine.body.closed.wait(_WAIT_S)


def _refuses(_request: httpx.Request) -> httpx.Response:
    raise AssertionError("the request took the other way")


def test_a_request_with_no_cancel_is_sent_on_the_callers_thread(monkeypatch) -> None:
    threads: list[threading.Thread] = []

    def answer(_request: httpx.Request) -> httpx.Response:
        threads.append(threading.current_thread())
        return httpx.Response(200, content=b"words")

    def refuse_loop(*_args: Any) -> None:
        raise AssertionError("a request with no cancel waited for the loop")

    monkeypatch.setattr(BackgroundLoop, "run", refuse_loop)
    transport = RequestTransport(httpx.MockTransport(answer), httpx.MockTransport(_refuses))
    response = httpx.Client(transport=transport).post("http://engine")
    assert (response.content, threads) == (b"words", [threading.current_thread()])


def test_a_close_ends_both_ways_to_send() -> None:
    closed = {"direct": threading.Event(), "cancellable": threading.Event()}

    class _Direct(httpx.BaseTransport):
        def close(self) -> None:
            closed["direct"].set()

    class _Cancellable(httpx.AsyncBaseTransport):
        async def aclose(self) -> None:
            closed["cancellable"].set()

    RequestTransport(_Direct(), _Cancellable()).close()
    assert all(event.wait(_WAIT_S) for event in closed.values())
