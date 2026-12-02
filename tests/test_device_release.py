"""A replacement fleet loads only after the cards show the memory it is charged."""

from __future__ import annotations

import pytest

from lilbee.core.config import cfg
from lilbee.providers.fleet import device_release as release_mod
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.device_release import await_cards_free
from lilbee.providers.fleet.devices import MIB, FleetDevice
from lilbee.providers.fleet.gpu_stats import GpuStat
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.roles import WorkerRole
from tests import test_fleet_reload_plan as plan_tests
from tests.test_fleet_reload_plan import _OTHER_CHAT_REF, _EngineSwap, _join_fleet_threads

engine_fleet = plan_tests.engine_fleet
real_planner = plan_tests.real_planner

GIB = 1024 * MIB
CARD = FleetDevice("CUDA", 0, "NVIDIA A40", 24 * GIB, 24 * GIB)
UNIFIED = FleetDevice("Metal", 0, "Apple M2", 16 * GIB, 16 * GIB, unified=True)


def _launch(charge: dict[str, int]) -> InstanceLaunch:
    return InstanceLaunch(
        role=WorkerRole.CHAT, argv=[], env_overrides={}, model="m", est_vram_by_device=charge
    )


class _Clock:
    """A clock that a sleep advances, so a wait runs without real time."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps = 0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(release_mod.time, "monotonic", fake.monotonic)
    monkeypatch.setattr(release_mod.time, "sleep", fake.sleep)
    return fake


def _readings(monkeypatch: pytest.MonkeyPatch, free_by_read: list[int]) -> list[int]:
    """Make each probe answer the next free figure of card 0; the list records the reads."""
    reads: list[int] = []

    def probe(devices: object) -> dict[int, GpuStat]:
        free = free_by_read[min(len(reads), len(free_by_read) - 1)]
        reads.append(free)
        return {0: GpuStat(0, None, free, 24 * GIB)}

    monkeypatch.setattr(release_mod, "probe_gpu_stats", probe)
    return reads


def test_the_wait_ends_once_the_card_shows_its_charge(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    reads = _readings(monkeypatch, [4 * GIB, 8 * GIB, 20 * GIB])

    freed = await_cards_free([_launch({"CUDA0": 18 * GIB})], lambda: [CARD])

    assert freed is True
    assert reads == [4 * GIB, 8 * GIB, 20 * GIB]
    assert clock.sleeps == 2


def test_the_wait_gives_up_after_its_limit_and_names_the_card(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock, caplog: pytest.LogCaptureFixture
) -> None:
    _readings(monkeypatch, [4 * GIB])

    freed = await_cards_free([_launch({"CUDA0": 18 * GIB})], lambda: [CARD], wait_s=3.0)

    assert freed is False
    assert clock.now >= 3.0
    assert "CUDA0" in caplog.text


def test_a_launch_with_no_charge_reads_no_device(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    reads = _readings(monkeypatch, [0])

    def devices() -> list[FleetDevice]:
        raise AssertionError("no card is read for an uncharged launch")

    assert await_cards_free([_launch({})], devices) is True
    assert reads == []


def test_a_unified_card_is_not_waited_on(monkeypatch: pytest.MonkeyPatch, clock: _Clock) -> None:
    reads = _readings(monkeypatch, [0])

    assert await_cards_free([_launch({"Metal0": 8 * GIB})], lambda: [UNIFIED]) is True
    assert clock.sleeps == 0
    assert reads == []


def test_charges_of_launches_on_one_card_add_up() -> None:
    charged = release_mod.charged_per_card(
        [_launch({"CUDA0": 3 * GIB}), _launch({"CUDA0": 2 * GIB, "CUDA1": GIB})]
    )

    assert dict(charged) == {"CUDA0": 5 * GIB, "CUDA1": GIB}


def test_a_reload_loads_the_replacement_only_after_the_wait_that_follows_the_stop(
    engine_fleet: tuple[object, list[_EngineSwap]], monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, _swaps = engine_fleet
    events: list[str] = []
    old_shutdown = _EngineSwap.shutdown
    old_start = _EngineSwap.start

    def shutdown(self: _EngineSwap) -> None:
        events.append("stop")
        old_shutdown(self)

    def start(self: _EngineSwap, launches: list, **kwargs: object) -> None:
        events.append("start")
        old_start(self, launches, **kwargs)

    def wait(engines: object, starting: list) -> None:
        events.append("wait")

    monkeypatch.setattr(_EngineSwap, "shutdown", shutdown)
    monkeypatch.setattr(_EngineSwap, "start", start)
    monkeypatch.setattr(prov_mod, "_await_release", wait)
    cfg.chat_model = _OTHER_CHAT_REF
    provider.reload_role(WorkerRole.CHAT)
    _join_fleet_threads()

    assert events[events.index("stop") :][:3] == ["stop", "wait", "start"]


def test_the_restart_wait_reads_the_cards_of_the_planned_engines_once_each(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    class _Engine:
        name = "llama"

    asked: list[object] = []

    def probed(engine: object) -> tuple[FleetDevice, ...]:
        asked.append(engine)
        return (CARD,)

    engine = _Engine()
    monkeypatch.setattr(prov_mod.planning, "probed_devices", probed)
    monkeypatch.setattr(prov_mod.planning, "_planned_engines", lambda engines: dict(engines))
    reads = _readings(monkeypatch, [2 * GIB, 20 * GIB])
    engines = {WorkerRole.CHAT: engine, WorkerRole.EMBED: engine}

    prov_mod._await_release(engines, [(_launch({"CUDA0": 10 * GIB}),)])

    assert asked == [engine]
    assert reads == [2 * GIB, 20 * GIB]
