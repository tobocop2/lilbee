"""A garbage collection that closes an abandoned chat stream hangs no request."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import queue
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from lilbee.providers.backends.liter_llm import backend as sdk_backend
from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
from lilbee.providers.fleet import client as fleet_client
from lilbee.providers.fleet import provider as fleet_provider
from lilbee.providers.fleet import request_transport
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.provider import _ReservedStream
from lilbee.providers.fleet.request_transport import CANCEL_EXTENSION, RequestTransport
from lilbee.providers.roles import WorkerRole
from lilbee.providers.sdk_llm_provider import SdkLLMProvider
from lilbee.runtime.asyncio_loop import BackgroundLoop, request_loop
from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.runtime.sleep_hold import NullBackend, SleepHold
from tests import _fake_sdk as fakes
from tests._chat_turn_rig import chat_client, engine, stream_frame
from tests._exit_probe import assert_probe_exits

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


_QUESTION = [{"role": "user", "content": "Where are the seedlings?"}]


@pytest.fixture
def hold(monkeypatch) -> SleepHold:
    """A sleep hold of the test's own, so a hang keeps no lock of the process."""
    own = SleepHold(NullBackend())
    monkeypatch.setattr(fleet_client, "PROCESS_HOLD", own)
    return own


@pytest.fixture
def client(hold: SleepHold) -> Iterator[LlamaServerClient]:
    """A chat client whose engine has a word left to send."""
    frames = [stream_frame({"content": word}) for word in ("first", "second")]
    with engine(*frames) as url:
        yield chat_client(url)


def _chat(client: LlamaServerClient) -> Iterator[Any]:
    return client.chat_stream_items(_QUESTION, cancel=threading.Event())


def _reserved(client: LlamaServerClient) -> Iterator[Any]:
    client.reserve()
    return _ReservedStream(client, iter(["first", "second"]))


@pytest.mark.parametrize("open_stream", [_chat, _reserved])
@pytest.mark.parametrize("lock_of", ["request count", "sleep hold"])
def test_a_collection_under_a_lock_of_the_count_hangs_no_thread(
    client: LlamaServerClient,
    hold: SleepHold,
    no_collection: None,
    open_stream: Callable[[LlamaServerClient], Iterator[Any]],
    lock_of: str,
) -> None:
    lock = {"request count": client._in_flight_lock, "sleep hold": hold._lock}[lock_of]
    _abandon(open_stream(client))
    assert client.in_flight == 1, "the stream was closed before the collection"

    def interrupted() -> None:
        with lock:
            gc.collect()

    thread = threading.Thread(target=interrupted, daemon=True)
    thread.start()
    thread.join(_LIMIT_S)
    assert not thread.is_alive()
    assert client.wait_idle(_LIMIT_S), "the count never went down"


def test_a_collected_reservation_asks_nobody_for_its_loop(
    client: LlamaServerClient, monkeypatch
) -> None:
    """The owner of the loop gives it out under a lock that the interrupted thread can hold."""
    own = BackgroundLoop("test-reservation-loop")
    monkeypatch.setattr(fleet_provider, "request_loop", own)
    stream = _reserved(client)
    asked: list[None] = []
    monkeypatch.setattr(own, "get", lambda: asked.append(None))
    del stream
    gc.collect()
    released = client.wait_idle(_LIMIT_S)
    own.shutdown(1.0)
    assert (asked, released) == ([], True)


def test_a_closed_stream_ends_its_prefill_reading_and_its_clock_on_the_loop(
    hold: SleepHold, monkeypatch
) -> None:
    """Both take locks. A tag cut by the end of the answer is the first word after the prefill."""
    progress = {"total": 320, "cache": 0, "processed": 128, "time_ms": 50}
    prefill = stream_frame({"content": ""})[: -len("}\n\n")]
    frames = [
        f'{prefill}, "prompt_progress": {json.dumps(progress)}}}\n\n',
        stream_frame({"content": "<thi"}),
        "data: [DONE]\n\n",
    ]
    seen: list[tuple[object, str]] = []

    class Watch:
        def close(self) -> None:
            seen.append(("clock", threading.current_thread().name))

    with engine(*frames) as url:
        client = chat_client(url)
        client._on_prefill = lambda at: seen.append((at, threading.current_thread().name))
        monkeypatch.setattr(client, "_engine_limit", lambda *_args, **_kwargs: Watch())
        monkeypatch.setattr(fleet_client, "_watch_item", lambda *_args: None)
        stream = _chat(client)
        assert next(stream) == "<thi"
        del seen[:]
        stream.close()
        assert client.wait_idle(_LIMIT_S)
    loop_thread = request_loop._thread.name
    assert seen == [("clock", loop_thread), (None, loop_thread)]


_HALF_READ_AT_EXIT = """
import os, sys, threading
import httpx
from tests._chat_turn_rig import chat_client

real_close = httpx.Response.close

def close(self, ending=sys.is_finalizing, write=os.write):
    if ending():
        write(1, b"closed while Python ends")
    real_close(self)

httpx.Response.close = close
question = [{{"role": "user", "content": "Where are the seedlings?"}}]
stream = chat_client({url!r}).{call}
assert next(stream) == "first"
"""

_ROUTES = {
    "items": "chat_stream_items(question, cancel=threading.Event())",
    "text": "chat(question, stream=True)",
}


@pytest.mark.parametrize("route", _ROUTES)
def test_a_half_read_answer_is_not_closed_while_python_ends(tmp_path: Path, route: str) -> None:
    """httpx makes a timedelta at a close, which crashes Python 3.13 once its modules are gone."""
    frames = [stream_frame({"content": word}) for word in ("first", "second")]
    with engine(*frames) as url:
        probe = _HALF_READ_AT_EXIT.format(url=url, call=_ROUTES[route])
        assert_probe_exits(probe, tmp_path, "")


@pytest.mark.parametrize("route", ["items", "text"])
def test_an_abandoned_answer_is_closed_on_the_request_loop(
    client: LlamaServerClient, monkeypatch, route: str
) -> None:
    closers: queue.SimpleQueue[str] = queue.SimpleQueue()
    real_close = httpx.Response.close

    def close(self: httpx.Response) -> None:
        if closing:
            closers.put(threading.current_thread().name)
        real_close(self)

    closing = False
    monkeypatch.setattr(httpx.Response, "close", close)
    stream = _chat(client) if route == "items" else client.chat(_QUESTION, stream=True)
    assert next(stream) == "first"
    closing = True
    stream.close()
    assert closers.get(timeout=_LIMIT_S) == request_loop._thread.name


class _StalledError(httpx.AsyncByteStream):
    """The first part of an error body; the reader is stopped while it waits for the rest."""

    def __init__(self, cancel: threading.Event) -> None:
        self._cancel = cancel

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'{"error"'
        self._cancel.set()
        await asyncio.sleep(_LIMIT_S)


def test_an_answer_stopped_in_the_body_of_an_error_is_closed() -> None:
    cancel = threading.Event()
    refused: list[httpx.Response] = []

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(400, stream=_StalledError(cancel))
        return httpx.Response(404)

    def note(resp: httpx.Response) -> None:
        if resp.status_code == 400:
            refused.append(resp)

    transport = RequestTransport(httpx.MockTransport(answer), httpx.MockTransport(answer))
    with httpx.Client(
        base_url="http://engine", transport=transport, event_hooks={"response": [note]}
    ) as http:
        client = LlamaServerClient(
            "http://engine", "m", http=http, profile=LLAMA.request_profile(WorkerRole.CHAT)
        )
        with pytest.raises(TaskCancelledError):
            next(client.chat_stream_items(_QUESTION, cancel=cancel))
        assert [resp.is_closed for resp in refused] == [True]
