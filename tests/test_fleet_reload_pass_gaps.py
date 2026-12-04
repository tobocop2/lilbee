"""What a reload pass leaves behind: no stuck roles, and the preload of the roles it restarted."""

from __future__ import annotations

import threading

import pytest

from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from tests import test_fleet_reload_plan as plan_tests
from tests.test_fleet_reload_gap import _SignalCondition
from tests.test_fleet_reload_plan import (
    _JOIN_S,
    _OTHER_CHAT_REF,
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

_RELOAD_TIMEOUT_TEXT = (
    "The embed model server is still restarting after a settings change. "
    "Wait for the restart to finish, then try again."
)


@pytest.mark.parametrize("start_fails", [False, True], ids=["pass-succeeds", "pass-fails"])
def test_a_request_after_a_reload_pass_for_a_role_with_no_server_hears_the_reload_timeout(
    engine_fleet: FleetFixture, monkeypatch: pytest.MonkeyPatch, start_fails: bool
) -> None:
    provider, _swaps = engine_fleet
    if start_fails:
        _fail_first_starts(monkeypatch, 1)
    cfg.chat_model = _OTHER_CHAT_REF
    provider.reload_role(CHAT)
    _join_fleet_threads()
    monkeypatch.setattr(prov_mod, "_RELOAD_GAP_WAIT_S", 0.05)
    with provider._lock:
        provider._clients.pop(EMBED, None)
        provider._reload_owed = frozenset({EMBED})

    with pytest.raises(ProviderError) as heard:
        provider._require_clients(EMBED)

    assert str(heard.value) == _RELOAD_TIMEOUT_TEXT


def test_a_reload_on_a_shared_engine_preloads_the_roles_the_rebind_restarted(
    engine_fleet: FleetFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, _swaps = engine_fleet
    for swap in provider._swaps.values():
        swap.bound = True
    monkeypatch.setattr(provider, "_rebind_or_overflow", lambda: [CHAT])
    preloaded: list[frozenset[WorkerRole]] = []
    done = threading.Event()

    def preload(*, roles: frozenset[WorkerRole]) -> None:
        preloaded.append(roles)
        done.set()

    monkeypatch.setattr(provider, "_preload_roles", preload)
    cfg.chat_model = _OTHER_CHAT_REF

    provider.reload_role(CHAT)
    _join_fleet_threads()

    assert done.wait(_JOIN_S)
    assert preloaded == [frozenset({CHAT})]


@pytest.mark.parametrize("hold", ["stop", "start"])
def test_a_request_during_an_in_place_rebuild_waits_and_is_served(
    engine_fleet: FleetFixture, monkeypatch: pytest.MonkeyPatch, hold: str
) -> None:
    provider, _swaps = engine_fleet
    gate = _SignalCondition(provider._lock)
    provider._reload_done = gate
    old_client = provider._clients[CHAT][0]
    starting = threading.Event()
    release = threading.Event()

    class _HeldSwap(_EngineSwap):
        def start(self, *args: object, **kwargs: object) -> None:
            if hold == "start":
                starting.set()
                assert release.wait(_JOIN_S)
            super().start(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        prov_mod, "SwapManager", lambda _dir, _group: _HeldSwap(answers_at_once=True)
    )
    if hold == "stop":
        real_stop = provider._stop_groups

        def held_stop(*args: object, **kwargs: object) -> object:
            starting.set()
            assert release.wait(_JOIN_S)
            return real_stop(*args, **kwargs)

        monkeypatch.setattr(provider, "_stop_groups", held_stop)
    rebuild = threading.Thread(target=lambda: provider._rebuild_role(CHAT), daemon=True)
    rebuild.start()
    assert starting.wait(_JOIN_S)

    served: list[object] = []
    request = threading.Thread(
        target=lambda: served.append(_ask_for_clients(provider)), daemon=True
    )
    request.start()
    assert gate.entered.wait(_JOIN_S)
    release.set()
    request.join(_JOIN_S)
    rebuild.join(_JOIN_S)
    _join_fleet_threads()

    assert len(served) == 1
    assert isinstance(served[0], list)
    assert served[0][0] is not old_client


def _ask_for_clients(provider: FleetProvider) -> object:
    """The chat clients a request gets, or the error it raised."""
    try:
        return provider._require_clients(CHAT)
    except ProviderError as err:
        return err
