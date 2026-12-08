"""The embed and rerank warm requests end when their client closes."""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Callable, Iterator

import httpx
import pytest

from lilbee.providers.base import ProviderError, ProviderErrorKind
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


def test_a_close_ends_the_wait_between_gateway_retries() -> None:
    """A warm that the gateway keeps refusing stops at once when its client closes."""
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
