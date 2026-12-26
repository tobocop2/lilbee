"""Each way an engine answers a request tells the pool that asked."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.client import DeviceRefusedError
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole


def _client() -> MagicMock:
    return MagicMock(in_flight=0, healthy=True, restart_message=None)


def _fails_once(error: Exception | None, answer: Callable[[], Any]) -> Callable[[object], Any]:
    pending = [error] if error is not None else []

    def call(_client: object) -> Any:
        if pending:
            raise pending.pop()
        return answer()

    return call


def _stream() -> Any:
    yield "token"


def _pool(told: list[bool], replicas: list[Any]) -> prov_mod._LivePool[Any]:
    return prov_mod._LivePool(
        threading.Lock(), lambda: replicas, lambda: None, on_answer=lambda: told.append(True)
    )


@pytest.mark.parametrize(
    ("send", "error", "answer"),
    [
        pytest.param(prov_mod._stream_reserved, None, _stream, id="stream"),
        pytest.param(
            prov_mod._stream_reserved, DeviceRefusedError("other card"), _stream, id="stream-retry"
        ),
        pytest.param(prov_mod._call_reserved, None, str, id="reserved"),
        pytest.param(
            prov_mod._call_reserved, DeviceRefusedError("other card"), str, id="reserved-retry"
        ),
        pytest.param(prov_mod._call_with_failover, None, str, id="failover"),
        pytest.param(
            prov_mod._call_with_failover, httpx.ConnectError("gone"), str, id="failover-retry"
        ),
    ],
)
def test_an_answered_request_tells_once(
    send: Callable[..., Any], error: Exception | None, answer: Callable[[], Any]
) -> None:
    told: list[bool] = []
    send(_pool(told, [_client(), _client()]), _fails_once(error, answer))
    assert told == [True]


@pytest.mark.parametrize("error", [None, httpx.ConnectError("gone")], ids=["first", "retry"])
def test_an_answered_page_tells_once(error: Exception | None) -> None:
    told: list[bool] = []
    replicas = [prov_mod._VisionReplica(_client(), 1) for _ in range(2)]
    prov_mod._dispatch_vision(_pool(told, replicas), _fails_once(error, str))
    assert told == [True]


def test_a_request_that_fails_tells_nothing() -> None:
    told: list[bool] = []
    with pytest.raises(ValueError, match="bad"):
        prov_mod._call_reserved(_pool(told, [_client()]), _fails_once(ValueError("bad"), str))
    assert told == []


@pytest.mark.parametrize(
    ("build", "role"),
    [
        pytest.param(lambda p: p._live_pool(WorkerRole.EMBED), WorkerRole.EMBED, id="embed"),
        pytest.param(lambda p: p._live_vision_pool(None), WorkerRole.VISION, id="vision"),
    ],
)
def test_the_pool_of_a_role_tells_the_listeners_of_that_role(
    build: Callable[[FleetProvider], prov_mod._LivePool[Any]], role: WorkerRole
) -> None:
    provider = FleetProvider()
    told: list[WorkerRole] = []
    provider.add_spawn_listener(on_spawned=told.append)
    build(provider).answered(_client())
    assert told == [role]


def test_the_chat_pool_of_a_held_model_tells_the_listeners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = FleetProvider()
    monkeypatch.setattr(provider, "_chat_serves", lambda wanted: True)
    told: list[WorkerRole] = []
    provider.add_spawn_listener(on_spawned=told.append)
    provider._chat_pool(MagicMock(wanted="org/repo/model.gguf")).answered(_client())
    assert told == [WorkerRole.CHAT]
