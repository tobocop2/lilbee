"""The clock of the chat token counts of one engine launch."""

from __future__ import annotations

import contextvars
import threading
from collections.abc import Callable

import httpx
import pytest

from lilbee.providers.base import CountUnavailableError, ProviderError, ProviderErrorKind
from lilbee.providers.fleet import count_gate as count_gate_mod
from lilbee.providers.fleet.count_gate import ChatCountGate


class _Clock:
    """A monotonic clock that a test moves."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(count_gate_mod, "time", clock)
    return clock


def _raise(exc: Exception) -> Callable[[float | None], int]:
    def ask(_limit: float | None) -> int:
        raise exc

    return ask


@pytest.mark.parametrize(("ready", "limit"), [(True, 4.0), (False, None)])
def test_only_a_ready_engine_is_held_to_the_limit(ready: bool, limit: float | None) -> None:
    assert ChatCountGate(lambda: ready).run(lambda seconds: (seconds, 7)) == (limit, 7)


def _takes(clock: _Clock, seconds: float) -> Callable[[float | None], float | None]:
    """A count that is answered after *seconds* with the limit it was given."""

    def ask(limit: float | None) -> float | None:
        clock.now += seconds
        return limit

    return ask


def _is_spent(gate: ChatCountGate) -> bool:
    try:
        gate.run(lambda _limit: 7)
    except CountUnavailableError as exc:
        return "a moment ago" in str(exc)
    return False


def test_a_timeout_stops_the_counts_for_thirty_seconds(clock: _Clock) -> None:
    gate = ChatCountGate(lambda: True)
    with pytest.raises(CountUnavailableError):
        gate.run(_raise(httpx.ReadTimeout("slow")))

    clock.now += 29.9
    assert _is_spent(gate)
    clock.now += 0.2
    assert gate.run(lambda limit: limit) == 4.0


def test_a_refused_connection_is_no_count_and_costs_no_time(clock: _Clock) -> None:
    gate = ChatCountGate(lambda: True)
    with pytest.raises(CountUnavailableError, match="gave no token count"):
        gate.run(_raise(httpx.ConnectError("gone")))

    assert gate.run(lambda limit: limit) == 4.0


def test_slow_counts_share_the_limit(clock: _Clock) -> None:
    gate = ChatCountGate(lambda: True)

    assert gate.run(_takes(clock, 1.5)) == 4.0
    assert gate.run(_takes(clock, 1.0)) == 2.5
    assert gate.run(_takes(clock, 1.5)) == 1.5
    assert _is_spent(gate)


def test_a_count_under_a_second_is_free(clock: _Clock) -> None:
    gate = ChatCountGate(lambda: True)

    assert [gate.run(_takes(clock, 0.99)) for _ in range(20)] == [4.0] * 20


def test_the_limit_is_whole_again_thirty_seconds_after_the_last_slow_count(clock: _Clock) -> None:
    gate = ChatCountGate(lambda: True)
    gate.run(_takes(clock, 1.5))
    clock.now += 28.0

    assert gate.run(_takes(clock, 1.5)) == 2.5
    clock.now += 29.0
    assert gate.run(lambda limit: limit) == 1.0
    clock.now += 1.0
    assert gate.run(lambda limit: limit) == 4.0


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ReadError("dropped"),
        ProviderError("bad gateway", kind=ProviderErrorKind.SERVER),
        ProviderError("busy", kind=ProviderErrorKind.RATE_LIMIT),
    ],
    ids=["dropped", "gateway", "busy"],
)
def test_a_slow_error_spends_its_time(clock: _Clock, exc: Exception) -> None:
    gate = ChatCountGate(lambda: True)

    def ask(_limit: float | None) -> int:
        clock.now += 3.0
        raise exc

    with pytest.raises(ProviderError):
        gate.run(ask)

    assert gate.run(lambda limit: limit) == 1.0


def test_a_cold_engine_has_no_limit_and_spends_nothing(clock: _Clock) -> None:
    ready = False
    gate = ChatCountGate(lambda: ready)

    assert gate.run(_takes(clock, 120.0)) is None
    ready = True
    assert gate.run(lambda limit: limit) == 4.0


def test_an_engine_that_went_cold_is_counted_while_the_limit_is_spent(clock: _Clock) -> None:
    ready = True
    gate = ChatCountGate(lambda: ready)
    with pytest.raises(CountUnavailableError):
        gate.run(_raise(httpx.ReadTimeout("slow")))
    assert _is_spent(gate)

    ready = False
    assert gate.run(lambda limit: (limit, 7)) == (None, 7)


@pytest.mark.parametrize("ready", [True, False])
def test_a_gateway_error_is_no_count_and_starts_no_pause(ready: bool) -> None:
    gate = ChatCountGate(lambda: ready)

    with pytest.raises(CountUnavailableError, match="bad gateway"):
        gate.run(_raise(ProviderError("bad gateway", kind=ProviderErrorKind.SERVER)))

    assert gate.run(lambda _limit: 7) == 7


@pytest.mark.parametrize(
    "kind", [kind for kind in ProviderErrorKind if kind is not ProviderErrorKind.SERVER]
)
def test_an_error_the_engine_answers_passes_through_and_starts_no_pause(
    kind: ProviderErrorKind,
) -> None:
    gate = ChatCountGate(lambda: True)
    error = ProviderError("refused", kind=kind)

    with pytest.raises(ProviderError) as excinfo:
        gate.run(_raise(error))

    assert excinfo.value is error
    assert gate.run(lambda _limit: 7) == 7


def test_a_timeout_on_a_ready_engine_is_a_count_that_is_not_available() -> None:
    with pytest.raises(CountUnavailableError, match="gave no token count"):
        ChatCountGate(lambda: True).run(_raise(httpx.ReadTimeout("slow")))


def test_a_timeout_of_a_cold_engine_keeps_its_own_error() -> None:
    with pytest.raises(httpx.ReadTimeout, match="slow"):
        ChatCountGate(lambda: False).run(_raise(httpx.ReadTimeout("slow")))


@pytest.mark.parametrize("ready", [True, False])
def test_a_count_reads_the_context_of_its_caller(ready: bool) -> None:
    caller: contextvars.ContextVar[str] = contextvars.ContextVar("caller", default="none")
    token = caller.set("turn")
    try:
        assert ChatCountGate(lambda: ready).run(lambda _limit: caller.get()) == "turn"
    finally:
        caller.reset(token)


def test_a_count_that_never_ends_is_left_at_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(count_gate_mod, "_CHAT_COUNT_LIMIT_S", 0.05)
    never = threading.Event()
    gate = ChatCountGate(lambda: True)

    with pytest.raises(CountUnavailableError, match="gave no token count"):
        gate.run(lambda _limit: never.wait(30))
    never.set()

    assert _is_spent(gate)


def test_a_count_waits_while_another_spends_its_time(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = ChatCountGate(lambda: True)
    caller = threading.current_thread()
    read = clock.monotonic
    others: list[threading.Thread] = []
    waited: list[bool] = []

    def read_beside_another_count() -> float:
        if threading.current_thread() is caller:
            other = threading.Thread(target=gate.run, args=(lambda _limit: 7,))
            other.start()
            other.join(0.2)
            waited.append(other.is_alive())
            others.append(other)
        return read()

    monkeypatch.setattr(clock, "monotonic", read_beside_another_count)
    gate.run(_takes(clock, 1.5))
    for other in others:
        other.join(5)

    # The last clock read of a slow count is the one that spends its time.
    assert waited[-1] is True
    assert not any(other.is_alive() for other in others)
