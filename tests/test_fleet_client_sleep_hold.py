"""The fleet client holds the Mac awake from the first request to the last, on every route."""

from __future__ import annotations

import dataclasses
import json
import threading
from collections.abc import Callable, Iterator

import httpx
import pytest

from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.sleep_hold import AssertionKind, SleepHold
from tests.test_fleet_client import (
    _client,
    _handler,
    _pair_client,
    _rank_body,
)
from tests.test_sleep_hold import FakePower

_MESSAGES = [{"role": "user", "content": "hi"}]


class LivePower(FakePower):
    """A FakePower that also reports how many assertions are live."""

    @property
    def live(self) -> int:
        creates = sum(1 for kind, _ in self.calls if kind == "create")
        releases = sum(1 for kind, _ in self.calls if kind == "release")
        return creates - releases


@pytest.fixture
def power(monkeypatch: pytest.MonkeyPatch) -> Iterator[LivePower]:
    fake = LivePower()
    monkeypatch.setattr("lilbee.providers.fleet.client.PROCESS_HOLD", SleepHold(fake))
    yield fake


def _watching(power: LivePower, seen: list[int]) -> Callable[[httpx.Request], httpx.Response]:
    """A handler that notes the live assertions at the moment each request arrives."""

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(power.live)
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        if request.url.path.endswith("/detokenize"):
            return httpx.Response(200, json={"content": "hi"})
        if request.url.path.endswith("/tok"):
            return httpx.Response(200, json=[[{"id": 1}]])
        return _handler(request)

    return handler


def test_a_chat_result_holds_two_assertions_and_drops_both(power: LivePower) -> None:
    seen: list[int] = []
    _client(_watching(power, seen)).chat(_MESSAGES)
    assert seen == [2]
    assert power.live == 0
    assert [call for call in power.calls if call[0] == "create"] == [
        ("create", AssertionKind.SYSTEM),
        ("create", AssertionKind.IDLE),
    ]


def test_a_chat_stream_holds_until_it_is_read_to_the_end(power: LivePower) -> None:
    seen: list[int] = []
    stream = _client(_watching(power, seen)).chat(_MESSAGES, stream=True)
    assert list(stream) == ["He", "llo"]
    assert seen == [2]
    assert power.live == 0


def test_a_stream_closed_before_the_end_drops_the_hold(power: LivePower) -> None:
    stream = _client(_watching(power, [])).chat(_MESSAGES, stream=True)
    iterator = iter(stream)
    assert next(iterator) == "He"
    assert power.live == 2
    stream.close()
    assert power.live == 0


def test_an_abortable_chat_holds_while_it_runs(power: LivePower) -> None:
    seen: list[int] = []
    _client(_watching(power, seen)).chat_abortable(_MESSAGES, deadline_s=5.0)
    assert seen == [2]
    assert power.live == 0


def test_embed_holds(power: LivePower) -> None:
    seen: list[int] = []
    _client(_watching(power, seen)).embed(["a", "b"])
    assert seen == [2]
    assert power.live == 0


def test_rerank_holds_on_every_request(power: LivePower) -> None:
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(power.live)
        n = len(json.loads(request.content)["documents"])
        return httpx.Response(200, json=_rank_body([float(i) for i in range(n)]))

    _pair_client(handler).rerank("q", ["a", "b"])
    assert seen and set(seen) == {2}
    assert power.live == 0


def test_reserve_holds_until_release(power: LivePower) -> None:
    client = _client()
    client.reserve()
    assert power.live == 2
    client.release()
    assert power.live == 0


def test_an_http_error_drops_the_hold(power: LivePower) -> None:
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(power.live)
        return httpx.Response(500, text="boom")

    with pytest.raises(ProviderError):
        _client(handler).chat(_MESSAGES)
    assert seen == [2]
    assert power.live == 0


def test_a_transport_error_drops_the_hold(power: LivePower) -> None:
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(power.live)
        raise httpx.ConnectError("refused")

    with pytest.raises(httpx.ConnectError, match="refused"):
        _client(handler).chat(_MESSAGES)
    assert seen == [2]
    assert power.live == 0


def test_a_refused_hold_does_not_leak_the_request_count(power: LivePower) -> None:
    power.refuse = {AssertionKind.IDLE}
    client = _client()
    client.chat(_MESSAGES)
    assert client.in_flight == 0


def test_an_interrupted_hold_leaves_no_request_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Interrupted(LivePower):
        def create(self, kind: AssertionKind) -> int | None:
            raise KeyboardInterrupt

    monkeypatch.setattr("lilbee.providers.fleet.client.PROCESS_HOLD", SleepHold(Interrupted()))
    client = _client()
    with pytest.raises(KeyboardInterrupt):
        client.reserve()
    assert client.in_flight == 0


def test_the_input_limit_read_holds_while_the_request_is_in_flight(power: LivePower) -> None:
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(power.live)
        return httpx.Response(200, json={"max_input_length": 512})

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://cpu0")
    profile = TEI.request_profile(WorkerRole.EMBED)
    client = LlamaServerClient("http://cpu0", "m", http=http, profile=profile)
    assert client.input_limit() == 512
    assert seen == [2]
    assert power.live == 0


def test_the_template_render_holds_while_the_request_is_in_flight(power: LivePower) -> None:
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(power.live)
        return httpx.Response(200, json={"prompt": "rendered"})

    assert _client(handler)._render_chat_prompt({"messages": _MESSAGES}, None) == "rendered"
    assert seen == [2]
    assert power.live == 0


def test_two_threads_share_one_pair_and_the_last_to_finish_drops_it(power: LivePower) -> None:
    first_in, second_in = threading.Event(), threading.Event()
    first_may_end = threading.Event()
    arrivals: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        who = request.headers.get("x-who", "")
        arrivals.append(who)
        if who == "first":
            first_in.set()
            first_may_end.wait(timeout=10)
        else:
            second_in.set()
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hello"}}]})

    def run(who: str) -> None:
        client = _client(handler)
        client._http.headers["x-who"] = who
        client.chat(_MESSAGES)

    first = threading.Thread(target=run, args=("first",))
    first.start()
    assert first_in.wait(timeout=10)
    second = threading.Thread(target=run, args=("second",))
    second.start()
    assert second_in.wait(timeout=10)
    second.join(timeout=10)
    assert power.live == 2
    assert sum(1 for kind, _ in power.calls if kind == "create") == 2
    first_may_end.set()
    first.join(timeout=10)
    assert power.live == 0


@pytest.mark.parametrize("call", ["tokenize", "detokenize"])
def test_token_routes_hold_while_the_request_is_in_flight(power: LivePower, call: str) -> None:
    seen: list[int] = []
    client = _client(_watching(power, seen))
    if call == "tokenize":
        assert client.count_tokens("abc") == 3
    else:
        assert client._detokenize([1, 2, 3]) == "hi"
    assert seen == [2]
    assert power.live == 0


def test_the_count_route_holds_while_the_request_is_in_flight(power: LivePower) -> None:
    seen: list[int] = []
    handler = _watching(power, seen)
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    profile = dataclasses.replace(
        LLAMA.request_profile(WorkerRole.CHAT), tokenize_path=None, input_count_path="/tok"
    )
    client = LlamaServerClient("http://gpu0", "test-model", http=http, profile=profile)
    assert client.count_text_tokens("abc") == 1
    assert seen == [2]
    assert power.live == 0
