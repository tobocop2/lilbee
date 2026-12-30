"""An embed request is answered by a server of the model its Config names, or by none."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from unittest.mock import MagicMock

import pytest

from lilbee.core.config import cfg
from lilbee.core.config.context import published_config_scope, request_config_scope
from lilbee.providers.base import (
    SERVER_STOPPING_MESSAGE,
    EmbeddingModelChangedError,
    ProviderError,
    ProviderErrorKind,
)
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from tests.test_fleet_provider import _counting_client, _provider_with_clients

OLD, NEW = "acme/old-GGUF/old.gguf", "acme/new-GGUF/new.gguf"
_JOIN_S = 10.0

CALLS = {
    "embed": lambda provider: provider.embed(["x"]),
    "count_tokens": lambda provider: provider.count_tokens("x"),
}
each_call = pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)


@pytest.fixture(autouse=True)
def old_model_configured() -> Iterator[None]:
    before = cfg.embedding_model
    cfg.embedding_model = OLD
    yield
    cfg.embedding_model = before


def _server_of(model: str | None) -> MagicMock:
    """A client whose answers name the model its server runs."""
    client = _counting_client()
    client.model_ref = model
    client.embed.side_effect = lambda texts: [model for _ in texts]
    client.count_tokens.side_effect = lambda _text: model
    return client


def _fleet(*clients: MagicMock, working: bool = False) -> FleetProvider:
    """A running fleet with *clients* for the embed role; *working* leaves a reload unfinished."""
    provider = _provider_with_clients({WorkerRole.EMBED: list(clients)})
    if working:
        provider._fleet_work = MagicMock()
    return provider


def _end_the_reload(provider: FleetProvider, *clients: MagicMock) -> None:
    with provider._lock:
        provider._clients[WorkerRole.EMBED] = list(clients)
        provider._end_fleet_work(None)
        provider._reload_done.notify_all()


def _during_the_wait(provider: FleetProvider, act: Callable[[], None]) -> None:
    """Run *act* on another thread once a request waits for the reload."""
    waits = threading.Event()
    wait_for = provider._reload_done.wait_for

    def entered(predicate: Callable[[], bool], timeout: float | None = None) -> bool:
        if not predicate():
            waits.set()
        return wait_for(predicate, timeout)

    provider._reload_done.wait_for = entered  # type: ignore[method-assign]

    def run() -> None:
        if waits.wait(_JOIN_S):
            act()

    threading.Thread(target=run, daemon=True).start()


def _answer_of(reply: object) -> object:
    return reply[0] if isinstance(reply, list) else reply


@each_call
def test_a_request_waits_for_the_owed_server_of_the_new_model(call) -> None:
    old, new = _server_of(OLD), _server_of(NEW)
    provider = _fleet(old, working=True)
    cfg.embedding_model = NEW
    _during_the_wait(provider, lambda: _end_the_reload(provider, new))

    assert _answer_of(call(provider)) == NEW
    old.embed.assert_not_called()
    old.count_tokens.assert_not_called()


def test_a_server_that_comes_up_before_the_reload_ends_answers_at_once() -> None:
    provider = _fleet(_server_of(OLD), working=True)
    cfg.embedding_model = NEW

    def adopt() -> None:
        with provider._lock:
            provider._clients[WorkerRole.EMBED] = [_server_of(NEW)]
            provider._reload_done.notify_all()

    _during_the_wait(provider, adopt)

    assert provider.embed(["x"]) == [NEW]
    assert provider._fleet_work is not None


@each_call
def test_a_request_pinned_to_the_old_model_is_refused_by_the_new_server(call) -> None:
    new = _server_of(NEW)
    provider = _fleet(new)
    with request_config_scope():
        with published_config_scope():
            cfg.embedding_model = NEW
        with pytest.raises(EmbeddingModelChangedError, match="The embedding model changed") as info:
            call(provider)

    assert info.value.kind is ProviderErrorKind.STARTING
    assert info.value.client_message == str(info.value)
    new.embed.assert_not_called()
    new.count_tokens.assert_not_called()


def test_a_request_pinned_to_the_old_model_uses_the_old_server_while_it_lives() -> None:
    provider = _fleet(_server_of(OLD), working=True)
    with request_config_scope():
        with published_config_scope():
            cfg.embedding_model = NEW
        assert provider.embed(["x"]) == [OLD]


def test_a_reload_that_ends_with_another_model_refuses_the_request() -> None:
    old = _server_of(OLD)
    provider = _fleet(old, working=True)
    cfg.embedding_model = NEW
    _during_the_wait(provider, lambda: _end_the_reload(provider, old))

    with pytest.raises(EmbeddingModelChangedError):
        provider.embed(["x"])
    old.embed.assert_not_called()


def test_a_reload_that_ends_with_no_server_gives_the_error_of_a_missing_server(monkeypatch) -> None:
    provider = _fleet(_server_of(OLD), working=True)
    monkeypatch.setattr(provider, "_ensure_fleet", lambda _roles: False)
    cfg.embedding_model = NEW
    _during_the_wait(provider, lambda: _end_the_reload(provider))

    with pytest.raises(ProviderError, match="No embed model server is running") as info:
        provider.embed(["x"])
    assert not isinstance(info.value, EmbeddingModelChangedError)


@each_call
def test_a_reload_that_never_ends_stops_the_request_at_the_limit(monkeypatch, call) -> None:
    monkeypatch.setattr(prov_mod, "_RELOAD_GAP_WAIT_S", 0.05)
    old = _server_of(OLD)
    provider = _fleet(old, working=True)
    cfg.embedding_model = NEW

    with pytest.raises(ProviderError, match="embed model server is still restarting") as info:
        call(provider)
    assert info.value.client_message == str(info.value)
    old.embed.assert_not_called()


def test_a_stuck_server_at_the_limit_says_that_it_was_restarted(monkeypatch) -> None:
    monkeypatch.setattr(prov_mod, "_RELOAD_GAP_WAIT_S", 0.05)
    provider = _fleet(_server_of(OLD), working=True)
    provider._stuck_roles = frozenset({WorkerRole.EMBED})
    cfg.embedding_model = NEW

    with pytest.raises(ProviderError, match="stopped answering and was restarted") as info:
        provider.embed(["x"])
    assert info.value.client_message == str(info.value)


def test_a_role_that_leaves_the_fleet_during_the_wait_gives_the_error_of_a_missing_server(
    monkeypatch,
) -> None:
    provider = _fleet(_server_of(OLD), working=True)
    monkeypatch.setattr(provider, "_ensure_fleet", lambda _roles: False)
    cfg.embedding_model = NEW

    def leave() -> None:
        with provider._lock:
            del provider._clients[WorkerRole.EMBED]
            provider._end_fleet_work(None)
            provider._reload_done.notify_all()

    _during_the_wait(provider, leave)

    with pytest.raises(ProviderError, match="No embed model server is running"):
        provider.embed(["x"])


@each_call
def test_a_stop_of_lilbee_ends_the_wait_for_the_new_model(call) -> None:
    provider = _fleet(_server_of(OLD), working=True)
    cfg.embedding_model = NEW
    _during_the_wait(provider, provider.stop_waiting)

    with pytest.raises(ProviderError) as info:
        call(provider)
    assert str(info.value) == SERVER_STOPPING_MESSAGE


def test_only_the_replicas_of_the_configured_model_are_picked() -> None:
    idle_other, busy_named = _server_of(NEW), _server_of(OLD)
    busy_named.in_flight = 5

    assert _fleet(idle_other, busy_named).embed(["x"]) == [OLD]


def test_another_spelling_of_the_configured_model_is_the_same_model() -> None:
    assert _fleet(_server_of(f"{OLD}#gguf")).embed(["x"]) == [f"{OLD}#gguf"]


def test_a_client_that_names_no_model_is_not_checked() -> None:
    assert _fleet(_server_of(None)).embed(["x"]) == [None]


def test_a_refusal_is_not_recorded_as_a_failed_load(monkeypatch) -> None:
    provider = _fleet(_server_of(NEW))
    monkeypatch.setattr(provider, "role_ready", lambda _role: False)

    with pytest.raises(EmbeddingModelChangedError):
        provider.embed(["x"])
    assert WorkerRole.EMBED not in provider._warm_errors
