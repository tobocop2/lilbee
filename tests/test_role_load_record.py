"""Which requests leave a failed load on a role, and which answers drop it."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NoReturn
from unittest.mock import MagicMock

import pytest

from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.roles import RoleState, WorkerRole
from lilbee.runtime.cancellation import TaskCancelledError
from tests import test_status_role_table as table_tests
from tests.test_status_role_table import EMBED, FIELDS, GROUPS, ROLES, VISION, Engines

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
    assert "free vision slot" in engines.provider._warm_errors[VISION]
