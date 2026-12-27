"""A llama-swap that stops on its own is started again by the next request, once."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import planning as planning_mod
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from tests import test_fleet_reload_plan as plan_tests
from tests.test_fleet_reload_plan import (
    _JOIN_S,
    _START_REFUSED,
    _ask,
    _EngineSwap,
    _fail_first_starts,
    _join_fleet_threads,
)

# The fixtures are shared by assignment: pytest finds them by module attribute.
engine_fleet = plan_tests.engine_fleet
real_planner = plan_tests.real_planner

CHAT = WorkerRole.CHAT
EMBED = WorkerRole.EMBED
FleetFixture = tuple[FleetProvider, list[_EngineSwap]]


def _stop_on_its_own(
    provider: FleetProvider, role: WorkerRole, monkeypatch: pytest.MonkeyPatch
) -> _EngineSwap:
    """End the llama-swap of *role* the way a kill does: nothing tells the provider."""
    swap = provider._swap_for(role)
    assert isinstance(swap, _EngineSwap)  # the fixture builds every swap
    swap.engine.stop()
    swap.running = False
    monkeypatch.setattr(swap, "role_ready", lambda _role: False)
    return swap


@pytest.mark.fleet_warm_up
@pytest.mark.parametrize("role", [CHAT, EMBED], ids=lambda role: role.value)
def test_a_warm_up_after_the_stop_replaces_only_the_stopped_llama_swap(
    engine_fleet: FleetFixture, role: WorkerRole, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, swaps = engine_fleet
    before = {other: provider._swap_for(other) for other in (CHAT, EMBED)}
    _stop_on_its_own(provider, role, monkeypatch)

    provider._asked_roles = set(WorkerRole)
    provider.warm_up_pool()
    _join_fleet_threads()

    after = {other: provider._swap_for(other) for other in (CHAT, EMBED)}
    assert after[role] is swaps[-1]
    assert [other for other in before if after[other] is not before[other]] == [role]


def test_the_servers_left_behind_are_reaped_before_the_new_start(
    engine_fleet: FleetFixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    steps: list[object] = []
    monkeypatch.setattr(prov_mod, "reap_stale", lambda engine_dir: steps.append(engine_dir))
    real_start = _EngineSwap.start

    def start(self: _EngineSwap, launches: list[object], **kwargs: object) -> None:
        steps.append("start")
        real_start(self, launches, **kwargs)

    monkeypatch.setattr(_EngineSwap, "start", start)
    _stop_on_its_own(provider, CHAT, monkeypatch)
    assert provider._ensure_fleet((CHAT,)) is True
    _join_fleet_threads()
    assert steps == [tmp_path, "start"]


def test_a_chat_after_the_stop_is_answered_and_keeps_the_other_servers(
    engine_fleet: FleetFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, swaps = engine_fleet
    embed = provider._swap_for(EMBED)
    _stop_on_its_own(provider, CHAT, monkeypatch)
    assert _ask(provider).text == "the answer"
    assert swaps[-1].engine.requests == 1
    assert provider._swap_for(EMBED) is embed


def test_a_call_that_never_retries_gets_a_client_of_the_new_llama_swap(
    engine_fleet: FleetFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Page OCR asks for its clients once and does not send a failed page again."""
    provider, _swaps = engine_fleet
    stale = provider._clients[CHAT][0]
    _stop_on_its_own(provider, CHAT, monkeypatch)
    clients = provider._require_clients(CHAT)
    _join_fleet_threads()
    assert clients
    assert stale not in clients


def test_two_chats_at_the_same_moment_start_one_llama_swap(
    engine_fleet: FleetFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, _swaps = engine_fleet
    starts = _fail_first_starts(monkeypatch, 0)
    _stop_on_its_own(provider, CHAT, monkeypatch)
    together = threading.Barrier(2)
    answers: list[str] = []

    def ask() -> None:
        together.wait(_JOIN_S)
        answers.append(_ask(provider).text)

    callers = [threading.Thread(target=ask, daemon=True) for _ in range(2)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(_JOIN_S)
    _join_fleet_threads()

    assert answers == ["the answer"] * 2
    assert len(starts) == 1


def test_a_llama_swap_that_never_starts_gets_one_start_per_ask_and_its_error(
    engine_fleet: FleetFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, _swaps = engine_fleet
    starts = _fail_first_starts(monkeypatch, 100)
    _stop_on_its_own(provider, CHAT, monkeypatch)
    for asked in (1, 2):
        with pytest.raises(ProviderError, match=_START_REFUSED):
            provider._ensure_fleet((CHAT,))
        _join_fleet_threads()
        assert len(starts) == asked


def test_ten_callers_that_wait_for_a_failed_start_share_it_and_its_error(
    engine_fleet: FleetFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, _swaps = engine_fleet
    callers = 10
    all_wait = threading.Event()
    waiting: list[None] = []
    real_owed = provider._owed_clients
    starts: list[_EngineSwap] = []

    def owed(role: WorkerRole) -> list[object]:
        waiting.append(None)
        # The first caller waits in the join of the pass, every other one here.
        if len(waiting) == callers - 1:
            all_wait.set()
        return real_owed(role)

    def refuse(self: _EngineSwap, _launches: list[object], **_kwargs: object) -> None:
        starts.append(self)
        all_wait.wait(_JOIN_S)
        raise ProviderError(_START_REFUSED)

    monkeypatch.setattr(provider, "_owed_clients", owed)
    monkeypatch.setattr(_EngineSwap, "start", refuse)
    _stop_on_its_own(provider, CHAT, monkeypatch)
    heard: list[str] = []
    threads = [
        threading.Thread(target=lambda: heard.append(str(_ask(provider))), daemon=True)
        for _ in range(callers)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(_JOIN_S)
    _join_fleet_threads()

    assert heard == [_START_REFUSED] * callers
    assert len(starts) == 1


def test_a_stopped_llama_swap_is_started_after_another_reload_failed(
    engine_fleet: FleetFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, swaps = engine_fleet
    provider._asked_roles = {CHAT, EMBED}
    _stop_on_its_own(provider, EMBED, monkeypatch)
    with monkeypatch.context() as broken:

        def no_plan(**_kwargs: object) -> object:
            raise ProviderError("The engine binary is missing.")

        broken.setattr(planning_mod, "plan_all_launches", no_plan)
        provider.reload_role(CHAT)
        _join_fleet_threads()
    assert provider._swap_for(EMBED) is None

    assert provider._require_clients(EMBED)
    _join_fleet_threads()
    assert provider._swap_for(EMBED) is swaps[-1]


def test_a_request_for_a_running_role_does_not_wait_for_a_stopped_one(
    engine_fleet: FleetFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, swaps = engine_fleet
    provider._asked_roles = {CHAT, EMBED}
    embed_clients = provider._clients[EMBED]
    built = len(swaps)

    def refuse(_self: _EngineSwap, _launches: list[object], **_kwargs: object) -> None:
        raise ProviderError(_START_REFUSED)

    monkeypatch.setattr(_EngineSwap, "start", refuse)
    _stop_on_its_own(provider, CHAT, monkeypatch)
    assert provider._require_clients(EMBED) == embed_clients
    assert len(swaps) == built
    with pytest.raises(ProviderError, match=_START_REFUSED):
        provider._require_clients(CHAT)
    _join_fleet_threads()
    assert provider._require_clients(EMBED) == embed_clients


def test_a_stopped_llama_swap_whose_model_is_unset_leaves_the_fleet(
    engine_fleet: FleetFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, _swaps = engine_fleet
    stopped = _stop_on_its_own(provider, CHAT, monkeypatch)
    cfg.chat_model = ""
    provider.reload_role(CHAT)
    _join_fleet_threads()
    assert stopped.shutdowns == 1
    assert provider._swap_for(CHAT) is None
    assert provider._swap_for(EMBED) is not None


def test_a_bound_llama_swap_that_stopped_is_looked_for_again(
    engine_fleet: FleetFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, swaps = engine_fleet
    for swap in swaps:
        swap.bound = True
    rebinds: list[str] = []

    def rebind() -> list[WorkerRole]:
        rebinds.append("rebind")
        return []

    monkeypatch.setattr(provider, "_rebind_or_overflow", rebind)
    _stop_on_its_own(provider, CHAT, monkeypatch)
    assert provider._ensure_fleet((CHAT,)) is True
    _join_fleet_threads()
    assert rebinds == ["rebind"]
