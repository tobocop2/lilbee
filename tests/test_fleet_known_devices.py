"""The cards a display shows before its own device read ends."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lilbee.app.placement import known_gpus
from lilbee.providers.fleet import planning
from lilbee.providers.fleet.devices import FleetDevice

GIB = 1024**3


@pytest.fixture
def stores(monkeypatch):  # type: ignore[no-untyped-def]
    cache = planning._ReadDeviceCache(60.0, 60.0)
    plan = planning._PlanProbeStore()
    monkeypatch.setattr(planning, "_read_device_cache", cache)
    monkeypatch.setattr(planning, "_plan_probe_store", plan)
    return cache, plan


def _card(index: int) -> FleetDevice:
    return FleetDevice("CUDA", index, "NVIDIA A40", 44 * GIB, 40 * GIB)


def test_nothing_is_known_before_a_read(stores) -> None:
    assert known_gpus() == ()


def test_the_last_read_answers_while_the_next_one_holds_the_lock(stores) -> None:
    cache, _plan = stores
    cache._reading = SimpleNamespace(devices=[_card(0)])

    with cache._lock:
        gpus = known_gpus()

    assert [(g.label, g.total_bytes, g.free_bytes) for g in gpus] == [("CUDA0", 0, 0)]


def test_the_fleet_plan_answers_when_no_read_is_held(stores) -> None:
    _cache, plan = stores
    plan.capture({"llama.cpp": SimpleNamespace(devices=(_card(1),))})

    assert [g.label for g in known_gpus()] == ["CUDA1"]


def test_a_last_read_with_no_card_hides_the_plan_cards(stores) -> None:
    cache, plan = stores
    plan.capture({"llama.cpp": SimpleNamespace(devices=(_card(1),))})
    cache._reading = SimpleNamespace(devices=[])

    assert known_gpus() == ()
