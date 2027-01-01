"""The share of a card that ``usable_vram_fraction`` keeps free, in the plan and in the launch."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from lilbee.core.config import cfg
from lilbee.core.config.enums import KvCacheType
from lilbee.providers.fleet import planning as planning_mod
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.devices import DeviceProbe, FleetDevice
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines import llama as llama_mod
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.placement import (
    ModelPlacementInput,
    Placement,
    PlacementError,
    PlacementSpec,
    placement_from_spec,
    plan_placement,
)
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.engine_lock import hold_user_lock
from tests._fleet_engines import engines_for_all_roles
from tests.test_fleet_live_peer import (
    _PEER_PID,
    _apply_settings_write,
    _pick_reranker,
    _process,
    box,
    real_planner,
)

__all__ = ["box", "real_planner"]

GIB = 1 << 30
CARD = 24 * GIB


def _card(total: int, free: int, index: int = 0) -> FleetDevice:
    return FleetDevice("CUDA", index, f"gpu{index}", total, free)


def _targets(monkeypatch: pytest.MonkeyPatch, share: float, *cards: FleetDevice) -> tuple[int, ...]:
    """The fit target of a chat on *cards* at *share*."""
    monkeypatch.setattr(cfg, "usable_vram_fraction", share)
    monkeypatch.setattr(type(LLAMA), "supports_fit_target", lambda _self, _binary: True)
    return planning_mod._chat_fit_target_mib(Path("/no/llama-server"), cards, {}, engine=LLAMA)


class TestFitTarget:
    @pytest.mark.parametrize("free", [CARD, 9 * GIB])
    @pytest.mark.parametrize(("share", "mib"), [(0.5, 12288), (0.7, 7373), (0.89, 2704)])
    def test_a_share_below_the_default_sets_it_from_the_card_size(
        self, monkeypatch, share, mib, free
    ) -> None:
        assert _targets(monkeypatch, share, _card(CARD, free)) == (mib,)

    @pytest.mark.parametrize("share", [0.9, 0.95, 1.0])
    def test_the_default_share_and_above_keep_the_engine_margin(self, monkeypatch, share) -> None:
        assert _targets(monkeypatch, share, _card(CARD, CARD)) == (1024,)

    @pytest.mark.parametrize(("total", "mib"), [(4 * GIB, 1024), (16 * GIB, 1803)])
    def test_a_small_card_keeps_at_least_the_engine_margin(self, monkeypatch, total, mib) -> None:
        assert _targets(monkeypatch, 0.89, _card(total, total)) == (mib,)

    def test_each_card_of_a_split_chat_keeps_its_own_share(self, monkeypatch) -> None:
        cards = (_card(CARD, CARD), _card(12 * GIB, 12 * GIB, 1))
        assert _targets(monkeypatch, 0.5, *cards) == (12288, 6144)


class TestPlanOfASharedCard:
    """Another program holds a part of the card, so its free memory is less than its size."""

    @pytest.mark.parametrize(("free", "tight"), [(16, True), (18, False)])
    def test_the_auto_plan_keeps_the_memory_free_that_the_engine_keeps(
        self, monkeypatch, free, tight
    ) -> None:
        # At 0.7 the 24 GiB card keeps 7.2 GiB free: 8.8 GiB are left of 16, and 10.8 of 18.
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.7)
        monkeypatch.setattr(llama_mod, "resolve_llama_server", lambda: Path("/no/llama-server"))
        card = _card(CARD, free * GIB)
        placed = planning_mod._resolve_placement(
            None,
            [ModelPlacementInput(WorkerRole.CHAT, 10 * GIB)],
            {WorkerRole.CHAT: "ref"},
            [card],
            unified_budget=None,
            host_cards=planning_mod.HostCards([card]),
            charge_against_free=True,
            engines=engines_for_all_roles(LLAMA),
        )
        assert (WorkerRole.CHAT in placed.tight_roles) is tight

    def test_a_spilling_chat_is_charged_what_the_engine_loads_on_the_card(
        self, monkeypatch
    ) -> None:
        # At 0.7 the engine leaves 7373 MiB of the 24 GiB card free, so 18 GiB do not fit.
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.7)
        placed = plan_placement(
            [ModelPlacementInput(WorkerRole.CHAT, 18 * GIB, engine_fits=True)],
            [(0, CARD)],
            estimate_peak=lambda _role, _ratio, _cards: (18 * GIB,),
        )
        past_the_card = 18 * GIB - (CARD - 7373 * 1024**2)
        assert placed.tight_roles == {WorkerRole.CHAT: pytest.approx(past_the_card, abs=2)}

    @staticmethod
    def _pinned(chat_gib: int) -> Placement:
        """A chat pinned to a 24 GiB card, of which another program holds 8 GiB."""
        return placement_from_spec(
            PlacementSpec.from_json('{"chat": {"devices": [0]}}'),
            (WorkerRole.CHAT,),
            {0: 16 * GIB},
            estimate_peak=lambda _role, _ratio, _cards: (chat_gib * GIB,),
            outside={0: 8 * GIB},
        )

    def test_a_pinned_chat_is_charged_the_share_of_the_free_memory(self, monkeypatch) -> None:
        # 11.2 GiB, where the auto plan charges 8.8. A lower limit for a pin is one that
        # the next reload does not repeat, and the chat would then move to its pinned card.
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.7)
        assert [plan.devices for plan in self._pinned(10).instances] == [(0,)]
        with pytest.raises(PlacementError, match=r"device 0 has 11\.2 GiB usable"):
            self._pinned(12)

    @pytest.mark.parametrize(("pinned", "left"), [(4, 12.0), (10, 7.2)])
    def test_an_auto_role_beside_a_pin_gets_the_room_that_the_pin_leaves(
        self, monkeypatch, pinned, left
    ) -> None:
        # 7.2 GiB of the 24 GiB card stay free. A pin of 4 leaves 4.8 of 16 GiB above them,
        # and a pin of 10 leaves none, so the auto role gets only the kept part.
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.7)
        seen: list[dict[int, int]] = []

        def plan_auto(cards: dict[int, int], _on_cards: frozenset[WorkerRole]) -> Placement:
            seen.append(cards)
            return Placement(instances=(), unplaceable_roles=())

        placement_from_spec(
            PlacementSpec.from_json('{"chat": {"devices": [0]}, "embed": {"target": "auto"}}'),
            (WorkerRole.CHAT, WorkerRole.EMBED),
            {0: 16 * GIB},
            estimate_peak=lambda _role, _ratio, _cards: (pinned * GIB,),
            plan_auto=plan_auto,
            outside={0: 8 * GIB},
        )
        assert seen == [{0: pytest.approx(left * GIB, abs=1)}]

    def test_a_model_past_the_share_is_refused_with_what_the_card_can_hold(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.5)
        card = _card(CARD, 15 * GIB)
        reasons = planning_mod._unplaceable_reasons(
            Placement(instances=(), unplaceable_roles=(WorkerRole.CHAT,)),
            {WorkerRole.CHAT: "ref"},
            engines_for_all_roles(LLAMA),
            [ModelPlacementInput(WorkerRole.CHAT, 5 * GIB)],
            [card],
            planning_mod.HostCards([card]),
            unified_budget=None,
            capacity={0: 15 * GIB},
        )
        assert "more than any one GPU can hold (3.0 GiB usable)" in reasons[WorkerRole.CHAT]


def _chat_of(box) -> tuple[int, int]:
    """The process id and the fit target of the chat that the machine engine records."""
    state = box.records["slot"][SwapGroup.CHAT]
    (launch,) = prov_mod.decoded_launches(state)
    argv = list(launch.argv)
    return state.pid, int(argv[argv.index("--fit-target") + 1])


class TestReloadBesideAnotherEngine:
    """Another process owns the embed engine, and this process started the chat beside it."""

    @pytest.fixture
    def started(self, real_planner, box, monkeypatch) -> Iterator[FleetProvider]:
        """A provider whose chat started at a share of 0.5 and filled the card up to it."""
        free = [20 * GIB]
        monkeypatch.setattr(type(LLAMA), "supports_fit_target", lambda _self, _binary: True)
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe(
                [_card(CARD, free[0])], "Available devices:\n", spoke_protocol=True
            ),
        )
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.5)
        planning_mod.clear_plan_probe()
        planning_mod.clear_read_device_cache()
        planning_mod.capture_plan_probe({WorkerRole.CHAT: LLAMA})
        box.seed_roles(box.slot, (WorkerRole.EMBED,))
        planning_mod.clear_plan_probe()
        planning_mod.clear_read_device_cache()
        hold = hold_user_lock(box.slot, pid=_PEER_PID)
        provider = _process(monkeypatch)
        assert provider._acquire_engine(box.root) is True
        free[0] = 12 * GIB
        planning_mod.clear_read_device_cache()
        yield provider
        provider.shutdown()
        hold.release_and_check_last()

    def test_an_unrelated_reload_keeps_the_chat(self, started, box, monkeypatch, tmp_path) -> None:
        before = _chat_of(box)
        _pick_reranker(monkeypatch, tmp_path)
        _apply_settings_write(monkeypatch, started, {"reranker_model"})
        assert SwapGroup.RERANK in box.records["slot"]
        assert _chat_of(box) == before
        assert before[1] == 12288

    def test_a_changed_chat_restarts_with_the_target_of_its_first_start(
        self, started, box, monkeypatch
    ) -> None:
        pid, _target = _chat_of(box)
        other = KvCacheType.F16 if cfg.kv_cache_type is KvCacheType.Q8_0 else KvCacheType.Q8_0
        monkeypatch.setattr(cfg, "kv_cache_type", other)
        _apply_settings_write(monkeypatch, started, {"kv_cache_type"})
        new_pid, target = _chat_of(box)
        assert new_pid != pid
        assert target == 12288

    def test_a_written_share_restarts_the_chat_with_the_new_target(
        self, started, box, monkeypatch
    ) -> None:
        pid, _target = _chat_of(box)
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.7)
        _apply_settings_write(monkeypatch, started, {"usable_vram_fraction"})
        new_pid, target = _chat_of(box)
        assert new_pid != pid
        assert target == 7373
