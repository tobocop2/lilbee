"""A refusal names the role that holds a card's room, on real files of real size."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from lilbee.app import placement as app_placement
from lilbee.app.engine_choice import BookReading
from lilbee.cli.placement import placement_app
from lilbee.cli.tui.widgets import gpu_fleet_panel
from lilbee.core.config import cfg
from lilbee.mcp_server import get_placement_tool
from lilbee.providers.fleet import planning
from lilbee.providers.fleet.devices import DeviceProbe, FleetDevice
from lilbee.providers.fleet.engines.mistral import MistralAdapter
from lilbee.providers.fleet.placement import (
    InstancePlan,
    Placement,
    RoomHolder,
    card_refusal,
    placement_from_spec,
)
from lilbee.providers.fleet.placement_spec import PlacementError, PlacementSpec, RolePlacement
from lilbee.providers.roles import WorkerRole
from lilbee.server.routes.placement import placement_route
from tests._async_wait import wait_until
from tests._fleet_engines import CardEngine, Role, cards_of, engines_for_all_roles, prepare_host
from tests._litestar_test_client import create_test_client
from tests._stated_sizes import state_size
from tests.test_tui_fleet_drawer import _DrawerApp

pytestmark = pytest.mark.usefixtures("stated_sizes")

GIB = 1024**3
CHAT_REF = "org/repo/chat.gguf"
EMBED_REF = "org/repo/embed.gguf"
ROOM_OF_24 = 23192823398  # 0.9 of 24 GiB is this figure plus 0.4 byte.
PIN_BOTH_AND_CPU_RERANK = (
    '{"chat": {"devices": [0]}, "embed": {"devices": [0]}, "rerank": {"target": "cpu"}}'
)
AUTO_CHAT_CPU_EMBED = '{"chat": {"target": "auto"}, "embed": {"target": "cpu"}}'


class _RealSizeEngine(MistralAdapter):
    """The real adapter, which reads each model's true size, on cards this host lacks."""

    def __init__(
        self, binary: Path, cards: tuple[int, ...], integrated_gib: tuple[int, ...] = ()
    ) -> None:
        super().__init__()
        self._binary = binary
        self._cards = cards
        self._integrated_gib = integrated_gib

    def binary(self) -> Path:
        return self._binary

    def discover_devices(self, binary: Path) -> DeviceProbe:
        integrated = [
            FleetDevice(
                "CUDA", len(self._cards) + n, f"igpu{n}", gib * GIB, gib * GIB, unified=True
            )
            for n, gib in enumerate(self._integrated_gib)
        ]
        return DeviceProbe(devices=[*cards_of(self._cards), *integrated], output="")


def plan_real_sizes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    chat: int,
    embed: int,
    card_gib: int,
    spec: str | None = None,
    *,
    more_cards_gib: tuple[int, ...] = (),
    integrated_gib: tuple[int, ...] = (),
):
    """Plan a chat and an embed GGUF of these byte sizes through the real adapter.

    An integrated card is listed after the discrete ones: the auto planner leaves it alone.
    """
    prepare_host(
        monkeypatch, tmp_path, (Role(WorkerRole.CHAT, 1), Role(WorkerRole.EMBED, 1)), 64 * GIB
    )
    for name, size in (("chat.gguf", chat), ("embed.gguf", embed)):
        state_size(tmp_path / name, size)
    monkeypatch.setattr(cfg, "placement", spec)
    binary = tmp_path / "engine-server"
    binary.write_text("", encoding="utf-8")
    engine = _RealSizeEngine(binary, (card_gib, *more_cards_gib), integrated_gib)
    return planning.plan_all_launches(engines=dict.fromkeys(WorkerRole, engine))


def _launched(plan) -> set[WorkerRole]:
    return {launch.role for launch in plan.launches}


class TestAChatRefusedBesideAnEmbed:
    def test_a_drained_card_names_the_embed_and_sends_the_user_to_it(
        self, tmp_path, monkeypatch
    ) -> None:
        plan = plan_real_sizes(monkeypatch, tmp_path, GIB, 8 * GIB, 8)
        assert _launched(plan) == {WorkerRole.EMBED}
        assert plan.refused_roles[WorkerRole.CHAT] == (
            f"The chat model {CHAT_REF} needs 1.0 GiB but device 0 has 0 MiB usable "
            "(8.0 GiB total, 90% headroom). "
            f"The embed model {EMBED_REF} (8.0 GiB) holds the rest. "
            "Use a smaller embed model, or set the target of one of these models to cpu."
        )

    def test_a_partly_full_card_names_the_embed_with_the_true_room(
        self, tmp_path, monkeypatch
    ) -> None:
        plan = plan_real_sizes(monkeypatch, tmp_path, 14 * GIB, 8 * GIB, 24)
        reason = plan.refused_roles[WorkerRole.CHAT]
        assert "needs 14.0 GiB but device 0 has 13.6 GiB usable" in reason
        assert f"The embed model {EMBED_REF} (8.0 GiB) holds the rest." in reason
        assert "Use a smaller embed model" in reason

    def test_a_chat_too_big_for_its_card_alone_is_told_to_shrink_the_chat(
        self, tmp_path, monkeypatch
    ) -> None:
        plan = plan_real_sizes(monkeypatch, tmp_path, 30 * GIB, 8 * GIB, 24)
        reason = plan.refused_roles[WorkerRole.CHAT]
        assert "Use a smaller model, or set its target to cpu." in reason
        assert f"The embed model {EMBED_REF} (8.0 GiB) holds the rest." in reason
        assert "smaller embed model" not in reason

    def test_a_pair_that_fits_launches_both(self, tmp_path, monkeypatch) -> None:
        plan = plan_real_sizes(monkeypatch, tmp_path, 4 * GIB, 4 * GIB, 24)
        assert _launched(plan) == {WorkerRole.CHAT, WorkerRole.EMBED}
        assert plan.refused_roles == {}

    def test_a_chat_with_a_small_neighbour_on_a_card_it_overflows_keeps_todays_remedy(
        self, tmp_path, monkeypatch
    ) -> None:
        plan = plan_real_sizes(monkeypatch, tmp_path, 22 * GIB, 4096, 24)
        reason = plan.refused_roles[WorkerRole.CHAT]
        assert reason.startswith(f"The chat model {CHAT_REF} needs 22.0 GiB")
        assert "Use a smaller model, or set its target to cpu." in reason


class TestAnAutoChatOnATwoCardHost:
    def test_the_remedy_keeps_the_other_card(self, tmp_path, monkeypatch) -> None:
        # The embed is pinned to the big card; the chat fits neither card beside it.
        plan = plan_real_sizes(
            monkeypatch,
            tmp_path,
            21 * GIB,
            8 * GIB,
            24,
            '{"embed": {"devices": [0]}}',
            more_cards_gib=(4,),
        )
        assert WorkerRole.CHAT not in _launched(plan)
        reason = plan.refused_roles[WorkerRole.CHAT]
        assert f"The embed model {EMBED_REF} (8.0 GiB) holds the rest." in reason
        assert reason.endswith("to cpu or another card.")


class TestACardTheAutoPlannerDoesNotPack:
    """The host lists the card, so a pin can name it, so the remedy may offer it.

    The auto planner packs only the discrete card; the integrated one is listed but
    holds no capacity. The count of cards is the listed count, never the packed count.
    """

    def test_the_remedy_offers_a_listed_integrated_card(self, tmp_path, monkeypatch) -> None:
        plan = plan_real_sizes(
            monkeypatch,
            tmp_path,
            21 * GIB,
            8 * GIB,
            24,
            '{"embed": {"devices": [0]}}',
            integrated_gib=(4,),
        )
        assert WorkerRole.CHAT not in _launched(plan)
        reason = plan.refused_roles[WorkerRole.CHAT]
        assert f"The embed model {EMBED_REF} (8.0 GiB) holds the rest." in reason
        assert reason.endswith("to cpu or another card.")

    def test_a_lone_discrete_card_offers_no_other_card(self, tmp_path, monkeypatch) -> None:
        plan = plan_real_sizes(
            monkeypatch, tmp_path, 21 * GIB, 8 * GIB, 24, '{"embed": {"devices": [0]}}'
        )
        reason = plan.refused_roles[WorkerRole.CHAT]
        assert reason.endswith("to cpu.")


class TestAPinnedChatBesideAPinnedEmbed:
    def test_the_refusal_names_the_pinned_embed_and_its_model(self, tmp_path, monkeypatch) -> None:
        roles = (Role(WorkerRole.EMBED, 6), Role(WorkerRole.CHAT, 4), Role(WorkerRole.RERANK, 1))
        prepare_host(monkeypatch, tmp_path, roles, 64 * GIB)
        monkeypatch.setattr(cfg, "placement", PIN_BOTH_AND_CPU_RERANK)
        engine = CardEngine("engine-a", tmp_path / "engine-server", roles, cards_of((8,)))
        plan = planning.plan_all_launches(engines=engines_for_all_roles(engine))
        assert WorkerRole.CHAT not in _launched(plan)
        reason = plan.refused_roles[WorkerRole.CHAT]
        assert reason.startswith("chat pinned to device 0 needs 4.0 GiB but device 0 has 1.2 GiB")
        assert f"The embed model {EMBED_REF} (6.0 GiB) holds the rest." in reason
        assert "Use a smaller embed model" in reason
        assert reason.endswith("to cpu.")
        assert "another card" not in reason

    def test_a_two_card_host_keeps_the_other_card_in_the_remedy(
        self, tmp_path, monkeypatch
    ) -> None:
        roles = (Role(WorkerRole.EMBED, 6), Role(WorkerRole.CHAT, 4), Role(WorkerRole.RERANK, 1))
        prepare_host(monkeypatch, tmp_path, roles, 64 * GIB)
        monkeypatch.setattr(cfg, "placement", PIN_BOTH_AND_CPU_RERANK)
        engine = CardEngine("engine-a", tmp_path / "engine-server", roles, cards_of((8, 8)))
        plan = planning.plan_all_launches(engines=engines_for_all_roles(engine))
        assert WorkerRole.CHAT not in _launched(plan)
        reason = plan.refused_roles[WorkerRole.CHAT]
        assert "Use a smaller embed model" in reason
        assert "to cpu or another card." in reason


class TestTheShortfallIsExact:
    def test_under_one_byte_past_the_room_is_refused(self, tmp_path, monkeypatch) -> None:
        # The embed stays off this card, so the room is the whole usable share.
        plan = plan_real_sizes(monkeypatch, tmp_path, ROOM_OF_24 + 1, 4096, 24, AUTO_CHAT_CPU_EMBED)
        assert WorkerRole.CHAT not in _launched(plan)
        assert plan.refused_roles[WorkerRole.CHAT] == (
            f"The chat model {CHAT_REF} needs 21.6 GiB but device 0 has 21.6 GiB usable "
            "(24.0 GiB total, 90% headroom). Use a smaller model, or set its target to cpu."
        )

    def test_the_last_whole_byte_of_the_room_launches(self, tmp_path, monkeypatch) -> None:
        plan = plan_real_sizes(monkeypatch, tmp_path, ROOM_OF_24, 4096, 24, AUTO_CHAT_CPU_EMBED)
        assert WorkerRole.CHAT in _launched(plan)

    def test_both_sites_agree_on_the_same_bytes(self) -> None:
        over = ROOM_OF_24 + 1
        assert card_refusal("chat", 0, over, ROOM_OF_24 + 0.4, 24 * GIB, fix=True) is not None
        assert card_refusal("chat", 0, ROOM_OF_24, ROOM_OF_24 + 0.4, 24 * GIB, fix=True) is None


class TestTheText:
    def test_no_holder_keeps_the_text_of_a_lone_model(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        assert card_refusal("m", 0, 22 * GIB, 21.6 * GIB, 24 * GIB, fix=True) == (
            "m needs 22.0 GiB but device 0 has 21.6 GiB usable "
            "(24.0 GiB total, 90% headroom). Use a smaller model, or set its target to cpu."
        )

    def test_a_card_with_40_mib_left_names_mib_not_zero_gib(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        reason = card_refusal("m", 0, 2 * GIB, 40 * 1024**2, 8 * GIB, fix=True)
        assert reason is not None
        assert "has 40 MiB usable" in reason
        assert "0.0 GiB" not in reason

    def test_a_small_holder_is_named_in_mib(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        holders = (RoomHolder(WorkerRole.EMBED, "e", 300 * 1024**2),)
        reason = card_refusal("m", 0, 2 * GIB, 0.2 * GIB, 8 * GIB, fix=False, holders=holders)
        assert reason is not None
        assert "The embed model e (300 MiB) holds the rest." in reason

    def test_two_holders_are_both_named_with_their_roles(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        holders = (
            RoomHolder(WorkerRole.EMBED, "e", 4 * GIB),
            RoomHolder(WorkerRole.RERANK, "r", 3 * GIB),
        )
        reason = card_refusal("m", 0, 2 * GIB, 0.2 * GIB, 8 * GIB, fix=True, holders=holders)
        assert reason is not None
        assert (
            "The embed model e (4.0 GiB) and the rerank model r (3.0 GiB) hold the rest." in reason
        )
        assert "Use a smaller embed or rerank model" in reason

    def test_the_remedy_names_another_card_only_when_one_exists(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        holders = (RoomHolder(WorkerRole.EMBED, "e", 4 * GIB),)
        lone = card_refusal("m", 0, 5 * GIB, 3.2 * GIB, 8 * GIB, fix=True, holders=holders)
        assert lone == (
            "m needs 5.0 GiB but device 0 has 3.2 GiB usable (8.0 GiB total, 90% headroom). "
            "The embed model e (4.0 GiB) holds the rest. "
            "Use a smaller embed model, or set the target of one of these models to cpu."
        )
        pair = card_refusal(
            "m",
            0,
            5 * GIB,
            3.2 * GIB,
            8 * GIB,
            fix=True,
            holders=holders,
            cards=2,
        )
        assert pair == (
            "m needs 5.0 GiB but device 0 has 3.2 GiB usable (8.0 GiB total, 90% headroom). "
            "The embed model e (4.0 GiB) holds the rest. "
            "Use a smaller embed model, or set the target of one of these models "
            "to cpu or another card."
        )

    def test_a_refusal_with_a_fallback_names_the_holder_and_offers_no_fix(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        holders = (RoomHolder(WorkerRole.EMBED, "e", 4 * GIB),)
        assert card_refusal("m", 0, 5 * GIB, 3.2 * GIB, 8 * GIB, fix=False, holders=holders) == (
            "m needs 5.0 GiB but device 0 has 3.2 GiB usable (8.0 GiB total, 90% headroom). "
            "The embed model e (4.0 GiB) holds the rest."
        )


class TestEachSurfaceReadsTheRefusal:
    """The saved spec refuses the pinned chat; each surface shows the planner's text."""

    EXPECTED = (
        "chat pinned to device 0 needs 4.0 GiB but device 0 has 1.2 GiB usable "
        "(8.0 GiB total, 90% headroom). "
        f"The embed model {EMBED_REF} (6.0 GiB) holds the rest. "
        "Use a smaller embed model, or set the target of one of these models to cpu."
    )

    @pytest.fixture
    def saved_refusal(self, tmp_path, monkeypatch) -> None:
        roles = (Role(WorkerRole.EMBED, 6), Role(WorkerRole.CHAT, 4), Role(WorkerRole.RERANK, 1))
        prepare_host(monkeypatch, tmp_path, roles, 64 * GIB)
        monkeypatch.setenv("LILBEE_PLACEMENT", PIN_BOTH_AND_CPU_RERANK)
        monkeypatch.setattr(cfg, "placement", PIN_BOTH_AND_CPU_RERANK)
        engine = CardEngine("engine-a", tmp_path / "engine-server", roles, cards_of((8,)))
        reading = BookReading(adapters=engines_for_all_roles(engine), notices={})
        monkeypatch.setattr(app_placement, "_planning_engines", lambda: reading)

    @pytest.mark.usefixtures("saved_refusal")
    def test_the_cli_prints_the_text(self) -> None:
        result = CliRunner().invoke(placement_app, ["show"])
        assert result.exit_code == 0
        assert self.EXPECTED in " ".join(result.output.split())

    @pytest.mark.usefixtures("saved_refusal")
    def test_the_rest_route_returns_the_text(self) -> None:
        with create_test_client(route_handlers=[placement_route]) as client:
            response = client.get("/api/placement")
        assert response.status_code == 200
        assert response.json()["refusal"] == self.EXPECTED

    @pytest.mark.usefixtures("saved_refusal")
    def test_the_mcp_tool_returns_the_text(self) -> None:
        assert get_placement_tool()["refusal"] == self.EXPECTED

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("saved_refusal")
    async def test_the_tui_drawer_renders_the_text(self, monkeypatch) -> None:
        monkeypatch.setattr(gpu_fleet_panel, "probe_gpu_stats", lambda devices: {})
        app = _DrawerApp()
        async with app.run_test(size=(200, 40)) as pilot:
            await pilot.press("ctrl+g")

            def shown() -> str:
                found = app.screen.query("#placement-skipped")
                return " ".join(str(found.first().render()).split()) if found else ""

            assert await wait_until(pilot, lambda: self.EXPECTED in shown())


class TestWhoHoldsTheRoom:
    def test_only_one_entry_per_other_role_resident_on_that_card_is_named(self) -> None:
        chat = InstancePlan(WorkerRole.CHAT, (0,))
        placement = Placement(
            instances=(
                chat,
                InstancePlan(WorkerRole.VISION, (0,)),
                InstancePlan(WorkerRole.EMBED, (0,)),
                InstancePlan(WorkerRole.EMBED, (0,), replica=1),
                InstancePlan(WorkerRole.RERANK, (1,)),
            ),
            unplaceable_roles=(),
            swap_classes=(frozenset({WorkerRole.CHAT}), frozenset({WorkerRole.VISION})),
        )
        charged = dict.fromkeys(WorkerRole, GIB)
        refs = {role: role.value for role in WorkerRole}
        assert planning._room_holders(chat, 0, placement, charged, refs) == (
            RoomHolder(WorkerRole.EMBED, "embed", GIB),
        )

    def test_a_role_outside_the_swap_group_is_named_though_a_group_exists(self) -> None:
        chat = InstancePlan(WorkerRole.CHAT, (0,))
        placement = Placement(
            instances=(chat, InstancePlan(WorkerRole.VISION, (0,))),
            unplaceable_roles=(),
            swap_classes=(frozenset({WorkerRole.EMBED, WorkerRole.VISION}),),
        )
        charged = dict.fromkeys(WorkerRole, GIB)
        refs = {role: role.value for role in WorkerRole}
        assert planning._room_holders(chat, 0, placement, charged, refs) == (
            RoomHolder(WorkerRole.VISION, "vision", GIB),
        )


MIB = 1024**2
EMBED_TWICE_ON_THE_CARD = '{"chat": {"target": "cpu"}, "embed": {"devices": [0], "replicas": 2}}'
EMBED_THREE_TIMES_ON_THE_CARD = (
    '{"chat": {"target": "cpu"}, "embed": {"devices": [0], "replicas": 3}}'
)
CHAT_PINNED_EMBED_ON_CPU = '{"chat": {"devices": [0]}, "embed": {"target": "cpu"}}'
CHAT_AUTO_EMBED_ON_CPU = '{"chat": {"target": "auto"}, "embed": {"target": "cpu"}}'
EMBED_PINNED_CHAT_AUTO = '{"embed": {"devices": [0]}, "chat": {"target": "auto"}}'


class _CardWithATenant(_RealSizeEngine):
    """The real adapter on one 8 GiB card whose free memory another process has taken."""

    def __init__(self, binary: Path, free: int) -> None:
        super().__init__(binary, (8,))
        self._free = free

    def discover_devices(self, binary: Path) -> DeviceProbe:
        card = FleetDevice("CUDA", 0, "gpu0", 8 * GIB, self._free)
        return DeviceProbe(devices=[card], output="")


def plan_beside_a_tenant(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    free: int,
    spec: str | None,
    embed: int = GIB,
    share: float = 0.9,
):
    """Plan a 1 GiB chat and an *embed* of this size on a card with *free* bytes left."""
    prepare_host(
        monkeypatch, tmp_path, (Role(WorkerRole.CHAT, 1), Role(WorkerRole.EMBED, 1)), 64 * GIB
    )
    for name, size in (("chat.gguf", GIB), ("embed.gguf", embed)):
        state_size(tmp_path / name, size)
    monkeypatch.setattr(cfg, "placement", spec)
    monkeypatch.setattr(cfg, "usable_vram_fraction", share)
    binary = tmp_path / "engine-server"
    binary.write_text("", encoding="utf-8")
    engines = dict.fromkeys(WorkerRole, _CardWithATenant(binary, free))
    planning.capture_plan_probe(engines)
    return planning.plan_all_launches(engines=engines)


class TestARoleDrainsItsOwnCard:
    def test_the_refused_replica_names_the_replica_that_took_the_card(
        self, tmp_path, monkeypatch
    ) -> None:
        plan = plan_real_sizes(monkeypatch, tmp_path, GIB, 7360 * MIB, 8, EMBED_TWICE_ON_THE_CARD)
        assert plan.refused_roles[WorkerRole.EMBED] == (
            "embed pinned to device 0 needs 7.2 GiB but device 0 has 13 MiB usable "
            "(8.0 GiB total, 90% headroom). "
            f"This role's other replica of the embed model {EMBED_REF} (7.2 GiB) holds the rest. "
            "Use a smaller embed model, or set the target of one of these models to cpu."
        )

    def test_the_third_replica_counts_the_two_before_it(self, tmp_path, monkeypatch) -> None:
        plan = plan_real_sizes(
            monkeypatch, tmp_path, GIB, 3 * GIB, 8, EMBED_THREE_TIMES_ON_THE_CARD
        )
        reason = plan.refused_roles[WorkerRole.EMBED]
        assert "device 0 has 1.2 GiB usable" in reason
        assert f"This role's 2 other replicas of the embed model {EMBED_REF} (6.0 GiB)" in reason

    def test_a_replica_that_fits_names_nothing(self, tmp_path, monkeypatch) -> None:
        plan = plan_real_sizes(monkeypatch, tmp_path, GIB, 3 * GIB, 8, EMBED_TWICE_ON_THE_CARD)
        assert plan.refused_roles == {}
        assert _launched(plan) == {WorkerRole.CHAT, WorkerRole.EMBED}

    def test_a_neighbour_is_named_by_its_role_beside_the_replicas_of_the_refused_one(
        self,
    ) -> None:
        reason = card_refusal(
            "embed pinned to device 0",
            0,
            3 * GIB,
            GIB,
            8 * GIB,
            fix=False,
            holders=(
                RoomHolder(WorkerRole.CHAT, "c", 2 * GIB),
                RoomHolder(WorkerRole.EMBED, "e", 3 * GIB),
            ),
            refused=WorkerRole.EMBED,
        )
        assert reason is not None
        assert reason.endswith(
            "The chat model c (2.0 GiB) and this role's other replica of the embed model e "
            "(3.0 GiB) hold the rest."
        )

    def test_a_role_with_no_model_name_is_named_by_its_role(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        spec = PlacementSpec({WorkerRole.EMBED: RolePlacement(devices=(0,), replicas=2)})
        with pytest.raises(PlacementError) as refused:
            placement_from_spec(
                spec,
                (WorkerRole.EMBED,),
                {0: 8 * GIB},
                estimate_peak=lambda role, ratio, _cards: (5 * GIB,),
            )
        assert str(refused.value) == (
            "embed pinned to device 0 needs 5.0 GiB but device 0 has 2.2 GiB usable "
            "(8.0 GiB total, 90% headroom). "
            "This role's other replica of the embed model embed (5.0 GiB) holds the rest."
        )


class TestAnotherProcessHoldsTheCard:
    def test_an_auto_chat_names_the_process_and_shows_the_room_in_mib(
        self, tmp_path, monkeypatch
    ) -> None:
        plan = plan_beside_a_tenant(monkeypatch, tmp_path, 50 * MIB, CHAT_AUTO_EMBED_ON_CPU)
        assert plan.refused_roles[WorkerRole.CHAT] == (
            f"The chat model {CHAT_REF} needs 1.0 GiB but device 0 has 45 MiB usable "
            "(8.0 GiB total, 90% headroom). Use a smaller model, or set its target to cpu. "
            "Another process (8.0 GiB) holds the rest."
        )

    def test_a_pinned_chat_names_the_process_too(self, tmp_path, monkeypatch) -> None:
        plan = plan_beside_a_tenant(monkeypatch, tmp_path, 50 * MIB, CHAT_PINNED_EMBED_ON_CPU)
        assert plan.refused_roles[WorkerRole.CHAT] == (
            "chat pinned to device 0 needs 1.0 GiB but device 0 has 45 MiB usable "
            "(8.0 GiB total, 90% headroom). Use a smaller model, or set its target to cpu. "
            "Another process (8.0 GiB) holds the rest."
        )

    def test_a_role_and_the_process_are_named_together(self, tmp_path, monkeypatch) -> None:
        plan = plan_beside_a_tenant(monkeypatch, tmp_path, 50 * MIB, None)
        assert plan.refused_roles[WorkerRole.CHAT].endswith(
            f"The embed model {EMBED_REF} (1.0 GiB) and another process (8.0 GiB) hold the rest."
        )

    @pytest.mark.parametrize(
        ("spec", "embed", "remedy"),
        [
            pytest.param(
                PIN_BOTH_AND_CPU_RERANK,
                1536 * MIB,
                "Use a smaller embed model, or set the target of one of these models to cpu.",
                id="pins-charge-the-share-of-the-free-memory",
            ),
            pytest.param(
                None,
                512 * MIB,
                "Use a smaller model, or set its target to cpu.",
                id="the-auto-plan-charges-the-share-of-the-card",
            ),
        ],
    )
    def test_the_remedy_below_the_default_share_is_one_that_helps(
        self, tmp_path, monkeypatch, spec, embed, remedy
    ) -> None:
        # Half of 4.75 GiB free is 2.375 for pins; less 4 GiB kept is 0.75 for the auto plan.
        plan = plan_beside_a_tenant(monkeypatch, tmp_path, 4864 * MIB, spec, embed, share=0.5)
        assert remedy in plan.refused_roles[WorkerRole.CHAT]

    def test_a_card_with_no_tenant_names_no_process(self, tmp_path, monkeypatch) -> None:
        plan = plan_beside_a_tenant(monkeypatch, tmp_path, 8 * GIB, None, embed=8 * GIB)
        assert "another process" not in plan.refused_roles[WorkerRole.CHAT].lower()

    def test_what_other_processes_hold_is_the_total_less_the_capacity_charged(self) -> None:
        cards = [
            FleetDevice("CUDA", 0, "full", 8 * GIB, 8 * GIB),
            FleetDevice("CUDA", 1, "shared", 8 * GIB, 5 * GIB),
            FleetDevice("CUDA", 2, "not packed", 8 * GIB, 1 * GIB),
        ]
        capacity = {0: 8 * GIB, 1: 5 * GIB}
        assert planning._held_outside(cards, capacity) == {1: 3 * GIB}

    def test_one_byte_held_by_another_process_is_still_named(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        reason = card_refusal("m", 0, 2 * GIB, 0.0, 8 * GIB, fix=False, outside=1)
        assert reason is not None
        assert reason.endswith("Another process (under 1 MiB) holds the rest.")


class TestTheShareLeavesNoRoomForAnyModel:
    """Other programs hold 5 GiB of an 8 GiB card, and a share of 0.5 keeps 4 GiB of it free."""

    NO_ROOM = (
        "needs 1.0 GiB but device 0 has 0 MiB usable (8.0 GiB total, 50% headroom). "
        "Other programs hold 5.0 GiB of this GPU, and usable_vram_fraction (0.5) keeps 4.0 GiB "
        "of it free, so no model fits. Raise usable_vram_fraction, or free GPU memory in the "
        "other programs."
    )

    def test_an_auto_chat_names_the_share_and_the_programs(self, tmp_path, monkeypatch) -> None:
        plan = plan_beside_a_tenant(
            monkeypatch, tmp_path, 3 * GIB, CHAT_AUTO_EMBED_ON_CPU, share=0.5
        )
        assert plan.refused_roles[WorkerRole.CHAT] == f"The chat model {CHAT_REF} {self.NO_ROOM}"

    def test_an_auto_chat_beside_a_pin_names_them_and_keeps_the_cpu_remedy(
        self, tmp_path, monkeypatch
    ) -> None:
        plan = plan_beside_a_tenant(
            monkeypatch, tmp_path, 3 * GIB, EMBED_PINNED_CHAT_AUTO, share=0.5
        )
        assert plan.refused_roles[WorkerRole.CHAT] == (
            f"chat: {self.NO_ROOM} You can also set its target to cpu."
        )

    def test_an_auto_chat_that_the_pin_leaves_no_room_keeps_the_text_of_the_pin(
        self, tmp_path, monkeypatch
    ) -> None:
        # 4.5 GiB free leave 0.5 GiB above the kept part, which the pinned embed takes.
        plan = plan_beside_a_tenant(
            monkeypatch, tmp_path, 4608 * MIB, EMBED_PINNED_CHAT_AUTO, share=0.5
        )
        assert plan.refused_roles[WorkerRole.CHAT] == (
            "chat: needs 1.0 GiB, which does not fit in the memory left beside embed. "
            "Use a smaller model, or set its target to cpu."
        )

    def test_shared_memory_keeps_the_text_of_the_pin(self, tmp_path, monkeypatch) -> None:
        # The memory budget is the cause there: the share is no limit of an integrated GPU.
        roles = (Role(WorkerRole.CHAT, 1), Role(WorkerRole.EMBED, 1))
        prepare_host(monkeypatch, tmp_path, roles, 3 * GIB // 2)
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.5)
        monkeypatch.setattr(cfg, "placement", EMBED_PINNED_CHAT_AUTO)
        shared = FleetDevice("CUDA", 0, "igpu0", 8 * GIB, 3 * GIB, unified=True)
        engines = dict.fromkeys(
            WorkerRole, CardEngine("engine-a", tmp_path / "engine-a", roles, [shared])
        )
        planning.capture_plan_probe(engines)
        plan = planning.plan_all_launches(engines=engines)
        assert "memory left beside embed." in plan.refused_roles[WorkerRole.CHAT]

    @staticmethod
    def _mixed(monkeypatch, tmp_path, share: float, *cards: tuple[int, int]):
        """Plan a chat and an embed of 1 GiB on two engines and *cards* of (total, free) bytes."""
        roles = (Role(WorkerRole.CHAT, 1), Role(WorkerRole.EMBED, 1))
        prepare_host(monkeypatch, tmp_path, roles, 64 * GIB)
        monkeypatch.setattr(cfg, "usable_vram_fraction", share)
        devices = [
            FleetDevice("CUDA", index, f"gpu{index}", total, free)
            for index, (total, free) in enumerate(cards)
        ]
        first = CardEngine("engine-a", tmp_path / "engine-a", roles, devices)
        second = CardEngine("engine-b", tmp_path / "engine-b", roles, devices)
        engines = {WorkerRole.CHAT: first, WorkerRole.EMBED: second}
        planning.capture_plan_probe(engines)
        return planning.plan_all_launches(engines=engines)

    def test_two_engines_name_the_share_and_the_programs(self, tmp_path, monkeypatch) -> None:
        plan = self._mixed(monkeypatch, tmp_path, 0.5, (8 * GIB, 3 * GIB))
        assert plan.refused_roles == {
            WorkerRole.CHAT: f"chat model {CHAT_REF} (engine-a) {self.NO_ROOM}",
            WorkerRole.EMBED: f"embed model {EMBED_REF} (engine-b) {self.NO_ROOM}",
        }

    def test_two_cards_without_room_name_the_one_with_the_most_free_memory(
        self, tmp_path, monkeypatch
    ) -> None:
        plan = self._mixed(monkeypatch, tmp_path, 0.5, (8 * GIB, 2 * GIB), (8 * GIB, 3 * GIB))
        assert plan.refused_roles[WorkerRole.CHAT] == (
            f"chat model {CHAT_REF} (engine-a) {self.NO_ROOM.replace('device 0', 'device 1')}"
        )

    @pytest.mark.parametrize(
        ("share", "free", "usable"),
        [(0.9, 50 * MIB, "45 MiB"), (0.9, 0, "0 MiB"), (0.5, 4608 * MIB, "512 MiB")],
        ids=["default-share", "default-share-full-card", "a-smaller-model-fits"],
    )
    def test_two_engines_with_another_cause_keep_the_text_of_the_model(
        self, tmp_path, monkeypatch, share, free, usable
    ) -> None:
        plan = self._mixed(monkeypatch, tmp_path, share, (8 * GIB, free))
        assert plan.refused_roles[WorkerRole.CHAT] == (
            f"chat model {CHAT_REF} (engine-a) needs 1.0 GiB, more than any one GPU can hold "
            f"({usable} usable), and no split across the GPUs holds it, so it will not be served. "
            "Use a smaller model."
        )


class _TenantedCards(_RealSizeEngine):
    """The real adapter on cards given as (total, free) bytes; another process holds the rest."""

    def __init__(self, binary: Path, cards: tuple[tuple[int, int], ...]) -> None:
        super().__init__(binary, tuple(total // GIB for total, _free in cards))
        self._tenanted = cards

    def discover_devices(self, binary: Path) -> DeviceProbe:
        devices = [
            FleetDevice("CUDA", index, f"gpu{index}", total, free)
            for index, (total, free) in enumerate(self._tenanted)
        ]
        return DeviceProbe(devices=devices, output="")


class TestTheProcessHoldingACardIsTheOneTheRefusalNames:
    """The figure is the refused card's own, not card 0's and not the sum over cards."""

    def test_an_auto_chat_refused_on_card_one_names_what_card_one_holds(
        self, tmp_path, monkeypatch
    ) -> None:
        prepare_host(
            monkeypatch, tmp_path, (Role(WorkerRole.CHAT, 1), Role(WorkerRole.EMBED, 1)), 64 * GIB
        )
        for name, size in (("chat.gguf", 4 * GIB), ("embed.gguf", GIB)):
            state_size(tmp_path / name, size)
        monkeypatch.setattr(cfg, "placement", CHAT_AUTO_EMBED_ON_CPU)
        binary = tmp_path / "engine-server"
        binary.write_text("", encoding="utf-8")
        # Another process holds 1.0 GiB of card 0 and 0.5 GiB of card 1. Card 1 has more room,
        # so the oversize chat lands there.
        cards = ((5 * GIB // 2, 3 * GIB // 2), (3 * GIB, 5 * GIB // 2))
        engines = dict.fromkeys(WorkerRole, _TenantedCards(binary, cards))
        planning.capture_plan_probe(engines)
        plan = planning.plan_all_launches(engines=engines)
        reason = plan.refused_roles[WorkerRole.CHAT]
        assert "device 1 has" in reason
        assert reason.endswith("Another process (512 MiB) holds the rest.")

    def test_a_pinned_role_refused_on_card_one_names_what_card_one_holds(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        spec = PlacementSpec({WorkerRole.EMBED: RolePlacement(devices=(1,))})
        with pytest.raises(PlacementError) as refused:
            placement_from_spec(
                spec,
                (WorkerRole.EMBED,),
                {0: 7 * GIB, 1: 6 * GIB},
                estimate_peak=lambda role, ratio, _cards: (7 * GIB,),
                outside={0: GIB, 1: 2 * GIB},
            )
        assert str(refused.value).endswith("Another process (2.0 GiB) holds the rest.")
        assert "(8.0 GiB total, 90% headroom)" in str(refused.value)

    def test_a_card_held_only_by_another_process_gets_the_plain_remedy(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        reason = card_refusal("m", 0, 2 * GIB, GIB, 8 * GIB, fix=True, outside=4 * GIB)
        assert reason == (
            "m needs 2.0 GiB but device 0 has 1.0 GiB usable (12.0 GiB total, 90% headroom). "
            "Use a smaller model, or set its target to cpu. "
            "Another process (4.0 GiB) holds the rest."
        )

    def test_a_card_with_holders_and_no_process_names_the_holders_remedy(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        holders = (RoomHolder(WorkerRole.EMBED, "e", 4 * GIB),)
        reason = card_refusal("m", 0, 2 * GIB, GIB, 8 * GIB, fix=True, holders=holders)
        assert reason is not None
        assert "Use a smaller embed model" in reason


class TestTheReplicasOfOneRoleAreNamedOnce:
    def test_the_third_replica_names_the_earlier_two_as_one_holder(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        spec = PlacementSpec({WorkerRole.EMBED: RolePlacement(devices=(0,), replicas=3)})
        with pytest.raises(PlacementError) as refused:
            placement_from_spec(
                spec,
                (WorkerRole.EMBED,),
                {0: 8 * GIB},
                estimate_peak=lambda role, ratio, _cards: (3 * GIB,),
                model_refs={WorkerRole.EMBED: EMBED_REF},
            )
        assert str(refused.value) == (
            "embed pinned to device 0 needs 3.0 GiB but device 0 has 1.2 GiB usable "
            "(8.0 GiB total, 90% headroom). "
            f"This role's 2 other replicas of the embed model {EMBED_REF} (6.0 GiB) holds the rest."
        )


class TestASmallSizeIsNotZero:
    def test_a_room_above_zero_reads_in_mib(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        reason = card_refusal("m", 0, 9 * GIB, GIB // 40, 16 * GIB, fix=False)
        assert reason is not None
        assert "has 26 MiB usable" in reason

    def test_a_small_holder_is_shown_in_mib(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        holders = (RoomHolder(WorkerRole.EMBED, "e", 20 * MIB),)
        reason = card_refusal("m", 0, 2 * GIB, 0.0, 8 * GIB, fix=False, holders=holders)
        assert reason is not None
        assert reason.endswith("The embed model e (20 MiB) holds the rest.")

    def test_a_need_equal_to_the_usable_card_still_sends_the_user_to_the_holder(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.5)
        holders = (RoomHolder(WorkerRole.EMBED, "e", 4 * GIB),)
        reason = card_refusal("m", 0, 5 * GIB, GIB, 10 * GIB, fix=True, holders=holders)
        assert reason is not None
        assert "Use a smaller embed model" in reason


class TestEachSurfaceReadsTheReplicaRefusal(TestEachSurfaceReadsTheRefusal):
    """The saved spec refuses the second embed replica; each surface shows the planner's text."""

    EXPECTED = (
        "embed pinned to device 0 needs 7.2 GiB but device 0 has 13 MiB usable "
        "(8.0 GiB total, 90% headroom). "
        f"This role's other replica of the embed model {EMBED_REF} (7.2 GiB) holds the rest. "
        "Use a smaller embed model, or set the target of one of these models to cpu."
    )

    @pytest.fixture
    def saved_refusal(self, tmp_path, monkeypatch) -> None:
        roles = (Role(WorkerRole.EMBED, 7360 / 1024, 2), Role(WorkerRole.CHAT, 1))
        prepare_host(monkeypatch, tmp_path, roles, 64 * GIB)
        monkeypatch.setenv("LILBEE_PLACEMENT", EMBED_TWICE_ON_THE_CARD)
        monkeypatch.setattr(cfg, "placement", EMBED_TWICE_ON_THE_CARD)
        engine = CardEngine("engine-a", tmp_path / "engine-server", roles, cards_of((8,)))
        reading = BookReading(adapters=engines_for_all_roles(engine), notices={})
        monkeypatch.setattr(app_placement, "_planning_engines", lambda: reading)
