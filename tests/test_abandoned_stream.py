"""A garbage collection that closes an abandoned chat stream hangs no request."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import httpx
import pytest

from lilbee.providers.backends.liter_llm import backend as sdk_backend
from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
from lilbee.providers.fleet import request_transport
from lilbee.providers.fleet.request_transport import CANCEL_EXTENSION, RequestTransport
from lilbee.providers.sdk_llm_provider import SdkLLMProvider
from lilbee.runtime.asyncio_loop import BackgroundLoop
from tests import _fake_sdk as fakes

_LIMIT_S = 10.0


class _Words(httpx.AsyncByteStream):
    """A body with a word left to read; it tells when its connection is released."""

    def __init__(self, closed: threading.Event) -> None:
        self._closed = closed

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"first"
        yield b"second"

    async def aclose(self) -> None:
        self._closed.set()


class _Engine(httpx.AsyncBaseTransport):
    """Answers each request with the same body."""

    def __init__(self, closed: threading.Event) -> None:
        self._closed = closed

    async def handle_async_request(self, _request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_Words(self._closed))


class _Chunks:
    """The chunk stream of an SDK, which ends without a close of its own."""

    def __init__(self, closed: threading.Event) -> None:
        self._closed = closed
        self._left = [fakes.chunk("second"), fakes.chunk("first")]

    async def __anext__(self) -> Any:
        if not self._left:
            raise StopAsyncIteration
        return self._left.pop()

    async def aclose(self) -> None:
        self._closed.set()


class _Sdk(fakes.FakeSdk):
    """A remote provider with a word left to send; it tells when its stream is closed."""

    def __init__(self, closed: threading.Event) -> None:
        super().__init__()
        self._closed = closed

    def _chat_stream(self, _client: Any, _req: Any) -> Any:
        return _Chunks(self._closed)


@contextlib.contextmanager
def _engine_stream(closed: threading.Event) -> Iterator[Callable[[], Iterator[Any]]]:
    def words() -> Iterator[bytes]:
        transport = RequestTransport(httpx.HTTPTransport(), _Engine(closed))
        stop = {CANCEL_EXTENSION: threading.Event()}
        with httpx.Client(transport=transport).stream("POST", "http://a", extensions=stop) as resp:
            yield from resp.iter_raw()

    yield words


@contextlib.contextmanager
def _remote_stream(closed: threading.Event) -> Iterator[Callable[[], Iterator[Any]]]:
    question = [{"role": "user", "content": "Where are the seedlings?"}]

    def words() -> Iterator[Any]:
        provider = SdkLLMProvider(LiterLlmBackend())
        return provider.chat(
            question, stream=True, model="ollama/qwen3:0.6b", cancel=threading.Event()
        )

    with fakes.installed(_Sdk(closed)):
        yield words


_BACKENDS = {"engine": _engine_stream, "remote provider": _remote_stream}


@pytest.fixture
def loop(monkeypatch) -> Iterator[BackgroundLoop]:
    """A request loop of the test's own, so a hang stays in the test."""
    own = BackgroundLoop("test-request-loop")
    for module in (request_transport, sdk_backend):
        monkeypatch.setattr(module, "request_loop", own)
    yield own
    own.shutdown(1.0)


@pytest.fixture
def no_collection() -> Iterator[None]:
    """Only the test collects."""
    gc.disable()
    yield
    gc.enable()


def _abandon(stream: Iterator[Any]) -> None:
    """Read the first word of *stream*, then leave it in a cycle that only a collection ends."""
    assert next(stream)
    cycle: list[Any] = [stream]
    cycle.append(cycle)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_collection_inside_the_wait_of_a_request_hangs_no_request(
    monkeypatch, loop: BackgroundLoop, no_collection: None, backend: str
) -> None:
    closed, collected = threading.Event(), threading.Event()
    go = asyncio.Event()
    answers: list[str] = []

    async def answer() -> str:
        await go.wait()
        return "answered"

    asker = threading.Thread(target=lambda: answers.append(loop.run(answer())), daemon=True)
    serving, new_event = loop.get(), threading.Event

    def event() -> threading.Event:
        """The wait makes an event while it holds the lock that the answer needs."""
        if threading.current_thread() is asker and not collected.is_set():
            collected.set()
            serving.call_soon_threadsafe(go.set)
            gc.collect()
        return new_event()

    with _BACKENDS[backend](closed) as open_stream:
        _abandon(open_stream())
        assert not closed.is_set(), "the stream was closed before the collection"
        monkeypatch.setattr(threading, "Event", event)
        asker.start()
        asker.join(_LIMIT_S)
        assert (collected.is_set(), answers) == (True, ["answered"])
        assert closed.wait(_LIMIT_S), "the abandoned stream was never closed"


@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_stream_left_half_read_is_closed(loop: BackgroundLoop, backend: str) -> None:
    closed = threading.Event()
    with _BACKENDS[backend](closed) as open_stream:
        stream = open_stream()
        assert next(stream)
        stream.close()
        assert closed.wait(_LIMIT_S)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_the_read_of_the_end_closes_the_stream_itself(
    monkeypatch, loop: BackgroundLoop, backend: str
) -> None:
    closed = threading.Event()
    for module in (request_transport, sdk_backend):
        monkeypatch.setattr(module, "close_soon", lambda *_args: None)
    with _BACKENDS[backend](closed) as open_stream:
        assert len(list(open_stream())) == 2
    assert closed.is_set()


@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_close_after_the_shutdown_starts_no_loop(
    monkeypatch, loop: BackgroundLoop, backend: str
) -> None:
    with _BACKENDS[backend](threading.Event()) as open_stream:
        stream = open_stream()
        assert next(stream)
        loop.shutdown()
        started: list[None] = []
        monkeypatch.setattr(loop, "get", lambda: started.append(None))
        stream.close()
    assert started == []
