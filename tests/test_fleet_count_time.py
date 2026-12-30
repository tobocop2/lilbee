"""The seconds that token counts hold a chat turn, for each way that a count can take time."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import client as client_mod
from lilbee.providers.fleet import count_gate as count_gate_mod
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.count_gate import ChatCountGate
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from lilbee.retrieval.query.compaction import compaction_due, prompt_history
from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.runtime.daemon_call import DaemonCall
from tests._recorded_waits import recording_limits
from tests.test_fleet_chat_length import (
    _GOOD,
    _TOOL,
    Counts,
    _chat,
    _client,
    _Engine,
    _fleet,
    _history,
)

# What the counts of one turn may cost it in total, with room for the test's own work.
_MOST_S = 4.1
_LONG = _history("english", 40, 700)


class _Clock:
    """A clock that the engine and each back-off move, and no test waits for."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    names = {name: getattr(time, name) for name in ("perf_counter", "time")}
    fake = SimpleNamespace(**names, monotonic=clock.monotonic, sleep=clock.sleep)

    class ClockEvent(threading.Event):
        """An event whose timed wait moves the clock and waits for nothing."""

        def wait(self, timeout: float | None = None) -> bool:
            clock.sleep(timeout or 0.0)
            return self.is_set()

    events = SimpleNamespace(**{**vars(threading), "Event": ClockEvent})
    monkeypatch.setattr(client_mod, "threading", events)
    monkeypatch.setattr(client_mod, "time", fake)
    monkeypatch.setattr(count_gate_mod, "time", fake)
    return clock


class _TimedEngine(_Engine):
    """An engine whose tokenize replies take *seconds*, or end at the client's read timeout."""

    def __init__(self, clock: _Clock, seconds: float) -> None:
        super().__init__()
        self._clock = clock
        self._seconds = seconds
        self.chat_at: float | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tokenize"):
            wait = request.extensions["timeout"]["read"]
            self._clock.now += min(self._seconds, wait)
            if self._seconds > wait:
                raise httpx.ReadTimeout("slow", request=request)
        if request.url.path.endswith("/completions") and self.chat_at is None:
            self.chat_at = self._clock.now
        return super().__call__(request)


def _turn_seconds(engine: _TimedEngine, clock: _Clock) -> float:
    """The seconds from the start of a long tool turn to its chat request."""
    provider = _fleet(engine)
    count = provider.count_chat_text_tokens
    started = clock.now
    compaction_due(_LONG[:-1], "", max_tokens=3000, count=count)
    prompt_history(_LONG[:-1], "", max_tokens=3000, count=count)
    assert _chat(provider, _LONG, [_TOOL], "plain") == "ok"
    assert engine.chat_at is not None
    return engine.chat_at - started


@pytest.mark.parametrize("seconds", [1.5, 3.0, 4.9, 7.0, 1000.0])
def test_the_slow_counts_of_a_turn_share_one_allowance(clock: _Clock, seconds: float) -> None:
    engine = _TimedEngine(clock, seconds)

    assert _turn_seconds(engine, clock) <= _MOST_S


def test_counts_that_a_healthy_engine_needs_time_for_keep_the_exact_prompt(clock: _Clock) -> None:
    fast, busy = _TimedEngine(clock, 0.0), _TimedEngine(clock, 0.9)

    _turn_seconds(fast, clock)
    assert _turn_seconds(busy, clock) > _MOST_S

    assert busy.chats == fast.chats
    assert busy.asked == fast.asked


@pytest.mark.parametrize("route", ["apply-template", "tokenize"])
def test_a_gateway_error_costs_a_turn_no_wait(clock: _Clock, route: str) -> None:
    engine = _TimedEngine(clock, 0.0)
    engine.failures[route] = (502, {"error": "bad gateway"})

    assert _turn_seconds(engine, clock) == 0.0


def test_a_gateway_error_leaves_the_next_turn_counted(clock: _Clock) -> None:
    engine = _TimedEngine(clock, 0.0)
    provider = _fleet(engine)
    engine.failures["tokenize"] = (502, {"error": "bad gateway"})
    assert _chat(provider, _LONG, [_TOOL], "plain") == "ok"
    engine.failures.clear()
    engine.asked.clear()

    assert provider.count_chat_text_tokens("two words") is not None
    assert engine.asked == ["tokenize"]


class _LoadingEngine(_TimedEngine):
    """An engine whose model loads for *load_s* inside the first request that reaches it."""

    def __init__(self, clock: _Clock, load_s: float) -> None:
        super().__init__(clock, 0.0)
        self._load_s = load_s
        self.loaded = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if not self.loaded:
            assert request.extensions["timeout"]["read"] > self._load_s
            self._clock.now += self._load_s
            self.loaded = True
        return super().__call__(request)


def _gated(engine: _LoadingEngine) -> FleetProvider:
    """A fleet whose chat client reads from *engine* whether the model is loaded."""
    provider = _fleet(engine)
    provider._clients[WorkerRole.CHAT][0]._count_gate = ChatCountGate(lambda: engine.loaded)
    return provider


@pytest.mark.parametrize("load_s", [5.0, 240.0])
def test_a_model_that_loads_inside_a_count_gets_the_exact_first_prompt(
    clock: _Clock, load_s: float
) -> None:
    engine, loaded = _LoadingEngine(clock, load_s), _TimedEngine(clock, 0.0)

    _chat(_gated(engine), _LONG, [_TOOL], "plain")
    _chat(_fleet(loaded), _LONG, [_TOOL], "plain")

    assert engine.chats == loaded.chats
    assert engine.asked == loaded.asked


def test_an_engine_that_loads_again_after_a_hang_gets_the_exact_prompt(clock: _Clock) -> None:
    engine, loaded = _LoadingEngine(clock, 60.0), _TimedEngine(clock, 0.0)
    provider = _gated(engine)
    engine.loaded = True
    engine.counts = Counts.HANG
    _chat(provider, _LONG, [_TOOL], "plain")
    engine.counts = Counts.WORK
    engine.loaded = False
    engine.chats.clear()

    _chat(provider, _LONG, [_TOOL], "plain")
    _chat(_fleet(loaded), _LONG, [_TOOL], "plain")

    assert engine.chats == loaded.chats


def _slow_probe(
    engine: _Engine, seconds: float, answered: threading.Event
) -> Callable[[httpx.Request], httpx.Response]:
    released = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        if b"probe-1" in request.content:
            released.wait(seconds)
            answered.set()
        return engine(request)

    return handler


def test_a_slow_template_probe_is_part_of_the_time_of_a_count(monkeypatch: Any) -> None:
    monkeypatch.setattr(count_gate_mod, "_CHAT_COUNT_LIMIT_S", 0.2)
    answered = threading.Event()
    provider = _fleet(_slow_probe(_Engine(), 10.0, answered))
    client = next(iter(provider._clients.values()))[0]
    client._needs_alternation = None
    limits: list[float] = []
    monkeypatch.setattr(DaemonCall, "wait", recording_limits(DaemonCall.wait, limits))

    with pytest.raises(ProviderError, match="gave no token count"):
        client.count_chat_prompt_tokens(_LONG)

    assert limits and max(limits) <= 0.2
    assert not answered.is_set()  # the count gave up with the probe still held


def test_a_spent_allowance_sends_no_template_probe(clock: _Clock) -> None:
    engine = _TimedEngine(clock, 1000.0)
    provider = _fleet(engine)
    client = next(iter(provider._clients.values()))[0]
    with pytest.raises(ProviderError, match="gave no token count"):
        client.count_chat_prompt_tokens(_LONG)
    client._needs_alternation = None

    with pytest.raises(ProviderError, match="a moment ago"):
        client.count_chat_prompt_tokens(_LONG)

    assert engine.chats == []


class _CrashedEngine(_Engine):
    """An engine whose proxy answers 502 to every route for *down_s* seconds of the clock."""

    def __init__(self, clock: _Clock, down_s: float) -> None:
        super().__init__()
        self._clock = clock
        self._up_at = clock.now + down_s
        self.refused: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self._clock.now < self._up_at:
            self.refused.append(request.url.path.rsplit("/", 1)[-1])
            return httpx.Response(502, text="Bad Gateway")
        return super().__call__(request)


_CALLS = ["plain", "stream", "tools"]
# The waits between the six sends of a request that keeps its gateway error.
_BACKOFF_S = 0.5 + 1 + 2 + 4 + 8


@pytest.mark.parametrize("call", _CALLS)
def test_a_turn_sent_right_after_an_engine_crash_is_answered(clock: _Clock, call: str) -> None:
    engine = _CrashedEngine(clock, 0.2)
    started = clock.now

    assert _chat(_fleet(engine), _LONG, [_TOOL], call) == "ok"

    assert engine.refused[-1] == "completions"
    assert set(engine.refused[:-1]) == {"apply-template"}
    assert len(engine.chats) == 1
    assert clock.now - started == 0.5


@pytest.mark.parametrize("call", _CALLS)
def test_a_gateway_error_that_stays_ends_the_turn_with_that_error(clock: _Clock, call: str) -> None:
    engine = _CrashedEngine(clock, float("inf"))
    started = clock.now

    with pytest.raises(ProviderError, match="returned HTTP 502: Bad Gateway") as excinfo:
        _chat(_fleet(engine), _LONG, [_TOOL], call)

    assert excinfo.value.kind is ProviderErrorKind.SERVER
    assert engine.refused.count("completions") == 6
    assert clock.now - started == _BACKOFF_S


_SENDS = [
    pytest.param(lambda c, **kw: c.chat_result(_GOOD, **kw), id="plain"),
    pytest.param(lambda c, **kw: list(c.chat_stream_items(_GOOD, **kw)), id="stream"),
    pytest.param(lambda c, **kw: c.chat_tools(_GOOD, tools=[_TOOL], **kw), id="tools"),
]


@pytest.mark.parametrize("end", ["stop", "close"])
@pytest.mark.parametrize("send", _SENDS)
def test_a_stop_ends_the_wait_for_the_next_send(
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    send: Callable[..., Any],
    end: str,
) -> None:
    engine = _CrashedEngine(clock, float("inf"))
    client = _client(engine)
    cancel = threading.Event()
    ends = {"stop": cancel.set, "close": client.close}
    started = clock.now
    # The user stops the turn, or the fleet shuts down, during the wait for the second send.
    monkeypatch.setattr(client_mod.time, "sleep", lambda _seconds: ends[end]())

    with pytest.raises(TaskCancelledError):
        send(client, cancel=cancel)

    assert engine.refused.count("completions") == 1
    assert clock.now == started


@pytest.mark.parametrize("send", _SENDS)
def test_a_chat_request_that_lost_its_port_is_not_sent_again(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch, send: Callable[[LlamaServerClient], Any]
) -> None:
    engine = _Engine()
    client = _client(engine)
    started = clock.now

    def lost_port(_resp: httpx.Response) -> None:
        raise ProviderError("port taken", kind=ProviderErrorKind.PORT_CONFLICT)

    monkeypatch.setattr(client, "_raise_for_status", lost_port)
    with pytest.raises(ProviderError, match="port taken"):
        send(client)

    assert len(engine.chats) == 1
    assert clock.now == started
