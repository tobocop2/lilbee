"""The embed and rerank warm requests end when their client closes."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import threading
from collections.abc import Callable, Iterator

import httpx
import pytest

from lilbee.providers.base import ProviderError, ProviderErrorKind, WarmTimeoutError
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


def test_a_cross_encoder_without_a_tokenize_route_cannot_warm() -> None:
    profile = dataclasses.replace(
        LLAMA.request_profile(WorkerRole.RERANK), rerank_path=None, tokenize_path=None
    )
    client = LlamaServerClient("http://gpu0", "rerank-m", rerank_pair=_PAIR, profile=profile)

    no_route = re.escape("This inference engine has no tokenize route.")
    with pytest.raises(NotImplementedError, match=no_route):
        client.warm_rerank("warm", "warm")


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


_LLM_PROMPT = (
    "Judge whether the document is relevant to the query. "
    "Answer with only 'yes' or 'no'.\n\nQuery: {query}\nDocument: {document}"
)


def _llm_body(query: str, candidate: str) -> dict[str, object]:
    content = _LLM_PROMPT.format(query=query, document=candidate)
    return {
        "model": "rerank-m",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 20,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


@pytest.mark.parametrize(
    ("build", "warm", "path", "body"),
    [
        (
            _embed_client,
            lambda client: client.warm_embed("some text"),
            "/v1/embeddings",
            {
                "model": "embed-m",
                "input": ["some text"],
                "embd_normalize": -1,
                "encoding_format": "base64",
            },
        ),
        (
            _route_rerank_client,
            lambda client: client.warm_rerank("the query", "the candidate"),
            "/upstream/rerank-m/rerank",
            {"query": "the query", "texts": ["the candidate"], "truncate": False},
        ),
        (
            _pair_rerank_client,
            lambda client: client.warm_rerank("the query", "the candidate"),
            "/upstream/rerank-m/tokenize",
            {"content": "the query", "add_special": False, "parse_special": False},
        ),
        (
            _llm_rerank_client,
            lambda client: client.warm_rerank("the query", "the candidate"),
            "/v1/chat/completions",
            _llm_body("the query", "the candidate"),
        ),
    ],
    ids=["embed", "rerank-route", "rerank-cross-encoder", "rerank-llm"],
)
def test_a_warm_sends_this_route_and_body(
    build: Callable[[str], LlamaServerClient],
    warm: Callable[[LlamaServerClient], None],
    path: str,
    body: dict[str, object],
) -> None:
    """The route and every field of the warm request are pinned, query and candidate apart."""
    sent: list[tuple[str, bytes]] = []

    warm(_recording_client(build, sent, answer=True))

    assert [(route, json.loads(content)) for route, content in sent] == [(path, body)]


def test_the_llm_rerank_request_body_is_pinned_field_by_field() -> None:
    client = _llm_rerank_client("http://gpu0")

    body = client._llm_rerank_payload(_LLM_PROMPT, "the query", "the candidate")

    assert body == _llm_body("the query", "the candidate")


def test_a_close_cancels_the_pending_warm_request_before_its_http_client_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pending request is cancelled first; the http client is not closed under a live task."""
    started = threading.Event()
    seen: list[bool] = []

    async def never_answers(self: httpx.AsyncClient, *_args: object, **_kwargs: object) -> None:
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            seen.append(self.is_closed)
            raise

    monkeypatch.setattr(httpx.AsyncClient, "post", never_answers)
    client = _embed_client("http://gpu0")
    warm, caught = _run_in_thread(lambda: client.warm_embed("warm"))
    assert started.wait(timeout=_ENDS_WITHIN_S)

    client.close()

    warm.join(timeout=_ENDS_WITHIN_S)
    assert not warm.is_alive()
    assert [type(exc) for exc in caught] == [TaskCancelledError]
    assert seen == [False]


def test_a_rerank_warm_that_the_engine_never_answers_is_a_warm_timeout(
    silent_server: SilentServer,
) -> None:
    """A silent engine ends the rerank warm with the warm timeout, as the embed warm does."""
    client = LlamaServerClient(
        silent_server.url,
        "rerank-m",
        timeout=0.3,
        profile=TEI.request_profile(WorkerRole.RERANK),
    )

    with pytest.raises(WarmTimeoutError):
        client.warm_rerank("warm", "warm")


@pytest.mark.parametrize("case", [0, 1], ids=["embed", "rerank-route"])
def test_a_warm_retries_one_gateway_error_and_returns(
    monkeypatch: pytest.MonkeyPatch, case: int
) -> None:
    """A single 502 on the first warm request is retried; the warm then returns."""
    monkeypatch.setattr(client_module, "_GATEWAY_BACKOFF_BASE_S", 0.01)
    answers = iter([502, 200])
    posts: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        posts.append(1)
        return httpx.Response(next(answers), json={})

    client = (_embed_client, _route_rerank_client)[case]("http://gpu0")
    client._async_transport = httpx.MockTransport(handler)

    _WARMS[case](client)

    assert len(posts) == 2


@pytest.mark.parametrize("case", [0, 1], ids=["embed", "rerank-route"])
def test_a_warm_request_carries_the_client_timeout(case: int) -> None:
    """The warm request uses the timeout of its client, not the httpx default of 5 s."""
    seen: list[dict[str, float | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.extensions["timeout"]))
        return httpx.Response(200, json={})

    client = (_embed_client, _route_rerank_client)[case]("http://gpu0")
    client._timeout = 42.0
    client._async_transport = httpx.MockTransport(handler)

    _WARMS[case](client)

    assert seen == [{"connect": 42.0, "read": 42.0, "write": 42.0, "pool": 42.0}]
