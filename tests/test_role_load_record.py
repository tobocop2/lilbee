"""Which requests leave a failed load on a role, and which answers drop it."""

from __future__ import annotations

import base64
import struct
from collections.abc import Callable
from typing import Any, NoReturn
from unittest.mock import MagicMock

import httpx
import pytest

from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.roles import RoleState, WorkerRole
from lilbee.providers.warm_progress import WarmPhase
from lilbee.runtime.cancellation import TaskCancelledError
from tests import test_status_role_table as table_tests
from tests.test_status_role_table import (
    CHAT,
    EMBED,
    FIELDS,
    GROUPS,
    MODELS,
    RERANK,
    ROLES,
    VISION,
    Engines,
)

# The fixture is shared by assignment: pytest finds it by module attribute.
engines = table_tests.engines

OTHER_MODEL = "org/otherrepo/otherweights.gguf"
REASON = "the model did not load"


def _during_a_load(
    engines: Engines, monkeypatch: pytest.MonkeyPatch, act: Callable[[WorkerRole], Any]
) -> None:
    """Build the servers; each later request runs *act* in place of its load."""
    engines.build()
    monkeypatch.setattr(engines, "_load", lambda role, answer: act(role))


def _switch(role: WorkerRole) -> None:
    setattr(cfg, FIELDS[role], OTHER_MODEL)


@pytest.mark.parametrize("role", ROLES)
def test_a_first_request_that_fails_leaves_the_role_failed(
    engines: Engines, role: WorkerRole
) -> None:
    engines.broken_after_the_build()
    engines.ask(role)
    states = {each: engines.provider.role_state(each) for each in ROLES}
    assert states == {**dict.fromkeys(ROLES, RoleState.NOT_STARTED), role: RoleState.FAILED}


def test_a_token_count_that_fails_to_load_the_model_leaves_embed_failed(engines: Engines) -> None:
    engines.broken_after_the_build()
    with pytest.raises(RuntimeError, match=REASON):
        engines.provider.count_tokens("hi")
    assert engines.provider.role_state(EMBED) is RoleState.FAILED


def test_an_engine_that_counts_no_tokens_leaves_embed_not_started(
    engines: Engines, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_role: WorkerRole) -> NoReturn:
        raise NotImplementedError("no count route")

    _during_a_load(engines, monkeypatch, refuse)
    with pytest.raises(NotImplementedError):
        engines.provider.count_tokens("hi")
    assert engines.provider.role_state(EMBED) is RoleState.NOT_STARTED


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("error", [TaskCancelledError, KeyboardInterrupt])
def test_a_stopped_request_leaves_the_role_not_started(
    engines: Engines,
    monkeypatch: pytest.MonkeyPatch,
    role: WorkerRole,
    error: type[BaseException],
) -> None:
    def stop(_role: WorkerRole) -> NoReturn:
        raise error

    _during_a_load(engines, monkeypatch, stop)
    with pytest.raises(error):
        engines._send(role)
    assert engines.provider.role_state(role) is RoleState.NOT_STARTED


@pytest.mark.parametrize("role", ROLES)
def test_a_request_that_a_shutdown_ends_records_no_failure(
    engines: Engines, monkeypatch: pytest.MonkeyPatch, role: WorkerRole
) -> None:
    def shut_down(_role: WorkerRole) -> NoReturn:
        engines.provider._shut_down = True
        raise RuntimeError(REASON)

    _during_a_load(engines, monkeypatch, shut_down)
    with pytest.raises(RuntimeError, match=REASON):
        engines._send(role)
    assert engines.provider.role_state(role) is RoleState.NOT_STARTED


@pytest.mark.parametrize("role", ROLES)
def test_a_request_that_a_model_switch_ends_leaves_the_new_model_not_started(
    engines: Engines, monkeypatch: pytest.MonkeyPatch, role: WorkerRole
) -> None:
    def switch(asked: WorkerRole) -> NoReturn:
        _switch(asked)
        raise RuntimeError(REASON)

    _during_a_load(engines, monkeypatch, switch)
    with pytest.raises(RuntimeError, match=REASON):
        engines._send(role)
    assert engines.provider.role_state(role) is RoleState.NOT_STARTED


@pytest.mark.parametrize("role", ROLES)
def test_a_late_answer_of_the_model_before_keeps_the_failure_of_the_new_one(
    engines: Engines, monkeypatch: pytest.MonkeyPatch, role: WorkerRole
) -> None:
    def switch(asked: WorkerRole) -> object:
        _switch(asked)
        engines.provider._warm_errors[asked] = REASON
        engines.provider._load_answered(asked, MODELS[asked])
        return [0.5]

    _during_a_load(engines, monkeypatch, switch)
    engines._send(role)
    assert engines.provider.role_state(role) is RoleState.FAILED


@pytest.mark.parametrize("role", ROLES)
def test_an_answer_of_a_server_with_another_model_keeps_the_failure(
    engines: Engines, role: WorkerRole
) -> None:
    engines.build()
    launch = InstanceLaunch(role=role, argv=[], env_overrides={}, model=OTHER_MODEL)
    engines.provider._launches[GROUPS[role]] = (launch,)
    engines.provider._warm_errors[role] = REASON
    engines.ask(role)
    assert engines.provider.role_state(role) is RoleState.FAILED


@pytest.mark.parametrize("role", ROLES)
def test_a_request_that_fails_on_a_loaded_model_records_no_failure(
    engines: Engines, monkeypatch: pytest.MonkeyPatch, role: WorkerRole
) -> None:
    def refuse(asked: WorkerRole) -> NoReturn:
        engines.loaded.add(asked)
        raise RuntimeError("bad request")

    _during_a_load(engines, monkeypatch, refuse)
    with pytest.raises(RuntimeError, match="bad request"):
        engines._send(role)
    engines.idle_unload()
    assert engines.provider.role_state(role) is RoleState.NOT_STARTED


def test_a_page_with_no_free_slot_records_the_reason_the_user_reads(
    engines: Engines, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.build()
    monkeypatch.setattr(
        prov_mod, "_ocr_dispatch", MagicMock(side_effect=prov_mod._PageBudgetExhausted)
    )
    with pytest.raises(ProviderError, match="free vision slot"):
        engines._send(VISION)
    assert "free vision slot" in str(engines.provider._warm_errors[VISION])


def _real_client(
    engines: Engines,
    role: WorkerRole,
    engine: EngineName,
    reply: dict[str, Any],
    status: int = 200,
) -> list[str]:
    """Give *role* its real client, for an *engine* that answers *reply*; the paths it is sent."""
    provider = engines.provider
    sent: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.path)
        return httpx.Response(status, json=reply)

    launch = InstanceLaunch(role=role, argv=[], env_overrides={}, model=MODELS[role], engine=engine)
    with provider._lock:
        swap = provider._swaps[GROUPS[role]]
        swap.endpoint.return_value = "http://127.0.0.1:1"
        provider._adopt_group(GROUPS[role], swap, [launch])
        client = provider._clients[role][0]
    transport = httpx.MockTransport(answer)
    client._http = httpx.Client(base_url="http://127.0.0.1:1", transport=transport)
    return sent


def _failed(engines: Engines, role: WorkerRole) -> None:
    """The first request of *role* fails to load its model."""
    engines.broken_after_the_build()
    engines.ask(role)
    engines.broken = False


SILENT_CALLS = {
    "embed-of-no-text": (EMBED, EngineName.LLAMA, lambda p: p.embed([])),
    "rerank-of-no-candidate": (RERANK, EngineName.LLAMA, lambda p: p.rerank("q", [])),
    "chat-count-with-no-route": (
        CHAT,
        EngineName.MISTRAL,
        lambda p: p.count_chat_text_tokens("hi"),
    ),
}


@pytest.mark.parametrize("name", SILENT_CALLS)
def test_a_call_that_asks_no_engine_keeps_the_failure(engines: Engines, name: str) -> None:
    role, engine, call = SILENT_CALLS[name]
    _failed(engines, role)
    sent = _real_client(engines, role, engine, {})
    call(engines.provider)
    assert sent == []
    assert engines.provider.role_state(role) is RoleState.FAILED


def test_a_chat_count_that_asks_no_engine_keeps_the_report_of_a_failed_warm(
    engines: Engines,
) -> None:
    engines.warm_breaks()
    before = engines.provider.warm_progress()
    _real_client(engines, CHAT, EngineName.MISTRAL, {})
    engines.provider.count_chat_text_tokens("hi")
    after = engines.provider.warm_progress()
    assert before is not None and after is not None
    assert (after.phase, after.error) == (WarmPhase.ERROR, before.error)
    assert engines.provider.role_state(CHAT) is RoleState.FAILED


VECTOR = base64.b64encode(struct.pack("<f", 1.0)).decode()
ANSWERED_CALLS = {
    "embed": (EMBED, {"data": [{"index": 0, "embedding": VECTOR}]}, lambda p: p.embed(["hi"])),
    "embed-count": (EMBED, {"tokens": [1]}, lambda p: p.count_tokens("hi")),
    "chat-count": (CHAT, {"tokens": [1]}, lambda p: p.count_chat_text_tokens("hi")),
}


@pytest.mark.parametrize("name", ANSWERED_CALLS)
def test_an_answer_drops_the_failure_with_no_read_of_the_role(engines: Engines, name: str) -> None:
    role, reply, call = ANSWERED_CALLS[name]
    _failed(engines, role)
    sent = _real_client(engines, role, EngineName.LLAMA, reply)
    call(engines.provider)
    assert sent
    # The server is gone again before the first read.
    assert engines.provider.role_state(role) is RoleState.NOT_STARTED


def test_a_refused_request_is_no_answer(engines: Engines) -> None:
    _failed(engines, EMBED)
    sent = _real_client(engines, EMBED, EngineName.LLAMA, {}, status=400)
    with pytest.raises(ProviderError):
        engines.provider._clients[EMBED][0].count_tokens("hi")
    assert sent
    assert engines.provider.role_state(EMBED) is RoleState.FAILED


@pytest.mark.parametrize("role", ROLES)
def test_a_load_with_no_answer_ends_not_started_after_the_idle_unload(
    engines: Engines, role: WorkerRole
) -> None:
    _failed(engines, role)
    read = engines.provider.role_state
    assert [read(role), read(role)] == [RoleState.FAILED, RoleState.FAILED]
    engines.loaded.add(role)
    assert read(role) is RoleState.RUNNING
    engines.idle_unload()
    assert read(role) is RoleState.NOT_STARTED


@pytest.mark.parametrize("role", ROLES)
def test_a_load_of_the_other_roles_keeps_the_failure(engines: Engines, role: WorkerRole) -> None:
    _failed(engines, role)
    engines.loaded.update(set(ROLES) - {role})
    states = {each: engines.provider.role_state(each) for each in ROLES}
    assert states == {**dict.fromkeys(ROLES, RoleState.RUNNING), role: RoleState.FAILED}


@pytest.mark.parametrize("role", ROLES)
def test_a_stopped_request_keeps_the_failure_before_it(
    engines: Engines, monkeypatch: pytest.MonkeyPatch, role: WorkerRole
) -> None:
    def stop(_role: WorkerRole) -> NoReturn:
        assert engines.provider.role_state(role) is RoleState.FAILED
        raise TaskCancelledError

    _failed(engines, role)
    monkeypatch.setattr(engines, "_load", lambda asked, answer: stop(asked))
    with pytest.raises(TaskCancelledError):
        engines._send(role)
    assert engines.provider.role_state(role) is RoleState.FAILED


def test_a_prompt_count_on_an_engine_with_no_route_leaves_chat_not_started(
    engines: Engines,
) -> None:
    engines.build()
    sent = _real_client(engines, CHAT, EngineName.MISTRAL, {})
    with pytest.raises(NotImplementedError):
        engines.provider.count_chat_prompt_tokens([{"role": "user", "content": "hi"}])
    assert sent == []
    assert engines.provider.role_state(CHAT) is RoleState.NOT_STARTED
