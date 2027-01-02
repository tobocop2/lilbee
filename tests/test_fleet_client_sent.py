"""A client knows the requests it sent, whatever their URL says."""

from __future__ import annotations

import httpx

from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.roles import WorkerRole

_URL = "http://gpu0"


def _client(**kwargs: object) -> LlamaServerClient:
    return LlamaServerClient(_URL, "m", profile=LLAMA.request_profile(WorkerRole.CHAT), **kwargs)


def _answering(seen: list[httpx.Request], *statuses: int) -> httpx.Client:
    answers = iter(statuses)

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(next(answers), headers={"location": f"{_URL}/moved"})

    return httpx.Client(base_url=_URL, transport=httpx.MockTransport(answer), follow_redirects=True)


def test_a_request_of_another_client_for_the_same_url_is_not_its_own() -> None:
    seen: list[httpx.Request] = []
    first = _client(http=_answering(seen, 200))
    second = _client(http=_answering(seen, 200))

    first._http.get("/v1/models")

    assert first.sent(seen[0])
    assert not second.sent(seen[0])
    assert not first.sent(httpx.Request("GET", f"{_URL}/v1/models"))


def test_a_redirected_and_a_repeated_request_are_its_own() -> None:
    seen: list[httpx.Request] = []
    client = _client(http=_answering(seen, 307, 200, 200))

    client._http.get("/v1/models")
    client._http.get("/v1/models")

    assert len(seen) == 3
    assert all(client.sent(request) for request in seen)


async def test_a_request_on_the_async_client_is_its_own() -> None:
    seen: list[httpx.Request] = []

    async def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    client = _client(async_transport=httpx.MockTransport(answer))

    async with client._async_http() as http:
        await http.get("/v1/models")

    assert client.sent(seen[0])
