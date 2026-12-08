"""The embed and rerank warm requests end when their client closes."""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Callable, Iterator

import httpx
import pytest

from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import client as client_module
from lilbee.providers.fleet.client import LlamaServerClient, retry_on_gateway_error
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.fleet.provider import load_role
from lilbee.providers.fleet.rerank_pair import RerankPair
from lilbee.providers.roles import RerankMode, WorkerRole
from lilbee.runtime.cancellation import TaskCancelledError
from tests._silent_server import SilentServer

_ENDS_WITHIN_S = 5.0
_PAIR = RerankPair(head=(101,), middle=(102,), tail=(102,))


def _embed_client(url: str) -> LlamaServerClient:
    return LlamaServerClient(
        url, "embed-m", timeout=60.0, profile=LLAMA.request_profile(WorkerRole.EMBED)
    )


def _route_rerank_client(url: str) -> LlamaServerClient:
    return LlamaServerClient(
        url, "rerank-m", timeout=60.0, profile=TEI.request_profile(WorkerRole.RERANK)
    )


def _pair_rerank_client(url: str) -> LlamaServerClient:
    profile = dataclasses.replace(LLAMA.request_profile(WorkerRole.RERANK), rerank_path=None)
    return LlamaServerClient(url, "rerank-m", timeout=60.0, rerank_pair=_PAIR, profile=profile)


def _llm_rerank_client(url: str) -> LlamaServerClient:
    profile = dataclasses.replace(LLAMA.request_profile(WorkerRole.RERANK), rerank_path=None)
    return LlamaServerClient(
        url, "rerank-m", timeout=60.0, rerank_mode=RerankMode.LLM, profile=profile
    )


@pytest.fixture
def silent_server() -> Iterator[SilentServer]:
    server = SilentServer()
    yield server
    server.close()


def _run_in_thread(call: Callable[[], None]) -> tuple[threading.Thread, list[BaseException]]:
    """Run *call* on a daemon thread; the list holds what it raised."""
    caught: list[BaseException] = []

    def target() -> None:
        try:
            call()
        except BaseException as exc:
            caught.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, caught


@pytest.mark.parametrize(
    ("role", "build"),
    [
        (WorkerRole.EMBED, _embed_client),
        (WorkerRole.RERANK, _route_rerank_client),
        (WorkerRole.RERANK, _pair_rerank_client),
        (WorkerRole.RERANK, _llm_rerank_client),
    ],
    ids=["embed", "rerank-route", "rerank-cross-encoder", "rerank-llm"],
)
def test_a_close_ends_a_warm_that_the_engine_never_answers(
    silent_server: SilentServer, role: WorkerRole, build: Callable[[str], LlamaServerClient]
) -> None:
    """The warm of each role returns once its client closes, and the connection drops."""
    client = build(silent_server.url)
    warm, caught = _run_in_thread(lambda: load_role(role, client))
    assert silent_server.received_one.wait(timeout=_ENDS_WITHIN_S), "the warm sent no request"

    client.close()

    warm.join(timeout=_ENDS_WITHIN_S)
    assert not warm.is_alive(), "the warm still waits for an answer after its client closed"
    assert [type(exc) for exc in caught] == [TaskCancelledError]
    assert silent_server.client_gone.wait(timeout=_ENDS_WITHIN_S)


def test_a_close_ends_the_wait_between_gateway_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """A warm that the gateway keeps refusing stops at once when its client closes."""
    monkeypatch.setattr(client_module, "_GATEWAY_BACKOFF_BASE_S", 60.0)
    refused = threading.Event()

    def gateway_error(_request: httpx.Request) -> httpx.Response:
        refused.set()
        return httpx.Response(502, text="bad gateway")

    client = LlamaServerClient(
        "http://gpu0",
        "embed-m",
        http=httpx.Client(transport=httpx.MockTransport(gateway_error), base_url="http://gpu0"),
        async_transport=httpx.MockTransport(gateway_error),
        profile=LLAMA.request_profile(WorkerRole.EMBED),
    )
    warm, caught = _run_in_thread(lambda: load_role(WorkerRole.EMBED, client))
    assert refused.wait(timeout=_ENDS_WITHIN_S)

    client.close()

    warm.join(timeout=_ENDS_WITHIN_S)
    assert not warm.is_alive(), "the retry kept waiting after the client closed"
    assert [type(exc) for exc in caught] == [TaskCancelledError]


def test_the_retry_wait_ends_when_its_close_event_is_set() -> None:
    """A retry loop given a close event stops waiting for the next try once it is set."""
    closing = threading.Event()
    tries: list[int] = []

    def refused() -> None:
        tries.append(1)
        closing.set()
        raise ProviderError("bad gateway", kind=ProviderErrorKind.SERVER)

    with pytest.raises(TaskCancelledError):
        retry_on_gateway_error(refused, closing=closing)

    assert tries == [1]


class _Stopped(Exception):
    """Raised by a handler after it records the request that the test wants to see."""


def _recording_client(
    build: Callable[[str], LlamaServerClient], sent: list[tuple[str, bytes]], answer: bool
) -> LlamaServerClient:
    """A client of *build*'s shape whose transports record each POST and then answer or stop."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            sent.append((request.url.path, request.content))
            if not answer:
                raise _Stopped
        return httpx.Response(200, json={})

    client = build("http://gpu0")
    client._http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    client._async_transport = httpx.MockTransport(handler)
    return client


_ORACLES: list[tuple[Callable[[str], LlamaServerClient], Callable[[LlamaServerClient], object]]] = [
    (_embed_client, lambda client: client.embed(["warm"])),
    (_route_rerank_client, lambda client: client.rerank("warm", ["warm"])),
    (_pair_rerank_client, lambda client: client.rerank("warm", ["warm"])),
    (_llm_rerank_client, lambda client: client.rerank("warm", ["warm"])),
]
_WARMS: list[Callable[[LlamaServerClient], None]] = [
    lambda client: client.warm_embed("warm"),
    lambda client: client.warm_rerank("warm", "warm"),
    lambda client: client.warm_rerank("warm", "warm"),
    lambda client: client.warm_rerank("warm", "warm"),
]


@pytest.mark.parametrize(
    "case", range(len(_WARMS)), ids=["embed", "rerank-route", "rerank-cross-encoder", "rerank-llm"]
)
def test_a_warm_sends_the_first_request_of_the_call_it_replaces(case: int) -> None:
    """The warm of each role posts what ``embed`` or ``rerank`` posts first, to the same route."""
    build, call = _ORACLES[case]
    expected: list[tuple[str, bytes]] = []
    with pytest.raises(_Stopped):
        call(_recording_client(build, expected, answer=False))
    sent: list[tuple[str, bytes]] = []

    _WARMS[case](_recording_client(build, sent, answer=True))

    assert len(expected) == 1
    assert sent == expected


def test_a_warm_that_the_engine_answers_marks_the_first_answer_of_the_launch() -> None:
    sent: list[tuple[str, bytes]] = []
    client = _recording_client(_embed_client, sent, answer=True)

    client.warm_embed("warm")

    assert client._answered


def test_a_warm_that_the_engine_refuses_raises_the_engine_error() -> None:
    client = _embed_client("http://gpu0")
    refuse = httpx.MockTransport(lambda _request: httpx.Response(400, text="no such model"))
    client._http = httpx.Client(transport=refuse, base_url="http://gpu0")
    client._async_transport = refuse

    with pytest.raises(ProviderError, match="no such model"):
        client.warm_embed("warm")


def test_a_cross_encoder_without_its_special_tokens_cannot_warm() -> None:
    profile = dataclasses.replace(LLAMA.request_profile(WorkerRole.RERANK), rerank_path=None)
    client = LlamaServerClient("http://gpu0", "rerank-m", profile=profile)

    with pytest.raises(ProviderError, match="names no start or end token"):
        client.warm_rerank("warm", "warm")


def test_the_retry_wait_goes_on_to_the_next_try_while_its_close_event_is_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gateway error that clears before the close is retried, and the retry returns."""
    monkeypatch.setattr("lilbee.providers.fleet.client._GATEWAY_BACKOFF_BASE_S", 0.01)
    answers = iter([ProviderError("bad gateway", kind=ProviderErrorKind.SERVER), None])

    def flaky() -> str:
        failure = next(answers)
        if failure is not None:
            raise failure
        return "answered"

    assert retry_on_gateway_error(flaky, closing=threading.Event()) == "answered"
