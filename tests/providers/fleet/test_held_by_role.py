"""The provider reports what the OS says each running role holds, summed over its replicas."""

from __future__ import annotations

from lilbee.providers.base import LLMProvider
from lilbee.providers.fleet.gpu_backends.process_memory import HeldMemory
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.provider import FleetProvider, _sum_held
from lilbee.providers.roles import WorkerRole
from lilbee.providers.routing_provider import RoutingProvider

_CARD_A = "0000:03:00.0"
_CARD_B = "0000:04:00.0"


def _launch(role: WorkerRole, replica: int = 0) -> InstanceLaunch:
    return InstanceLaunch(role=role, argv=[], env_overrides={}, model="m", replica=replica)


class _Swap:
    def __init__(self, held: dict[str, HeldMemory | None]) -> None:
        self._held = held

    def held(self) -> dict[str, HeldMemory | None]:
        return self._held


def _provider(group: SwapGroup, swap: _Swap, launches: list[InstanceLaunch]) -> FleetProvider:
    provider = FleetProvider()
    provider._swaps[group] = swap  # type: ignore[assignment]
    provider._launches[group] = tuple(launches)
    return provider


def test_replicas_of_one_role_are_added_per_card() -> None:
    first, second = _launch(WorkerRole.CHAT, 0), _launch(WorkerRole.CHAT, 1)
    swap = _Swap(
        {
            first.model_id: HeldMemory({_CARD_A: 10, _CARD_B: 1}),
            second.model_id: HeldMemory({_CARD_A: 5}),
        }
    )
    held = _provider(SwapGroup.CHAT, swap, [first, second]).held_by_role()
    assert held == {WorkerRole.CHAT: HeldMemory({_CARD_A: 15, _CARD_B: 1})}


def test_a_role_with_no_reading_maps_to_none_not_zero() -> None:
    launch = _launch(WorkerRole.EMBED)
    held = _provider(SwapGroup.EMBED, _Swap({launch.model_id: None}), [launch]).held_by_role()
    assert held == {WorkerRole.EMBED: None}


def test_a_launch_the_swap_did_not_start_has_no_entry() -> None:
    launch = _launch(WorkerRole.EMBED)
    assert _provider(SwapGroup.EMBED, _Swap({}), [launch]).held_by_role() == {}


def test_a_provider_with_no_engine_holds_nothing() -> None:
    assert FleetProvider().held_by_role() == {}


def test_a_reading_beside_a_missing_one_is_unknown() -> None:
    reading = HeldMemory({_CARD_A: 3})
    assert _sum_held(reading, None) is None
    assert _sum_held(None, reading) is None
    assert _sum_held(None, None) is None


def test_a_role_with_one_unread_replica_is_none_not_a_partial_sum() -> None:
    first, second = _launch(WorkerRole.CHAT, 0), _launch(WorkerRole.CHAT, 1)
    swap = _Swap(
        {
            first.model_id: HeldMemory({_CARD_A: 100}),
            second.model_id: None,
        }
    )
    held = _provider(SwapGroup.CHAT, swap, [first, second]).held_by_role()
    assert held == {WorkerRole.CHAT: None}


def test_an_unread_replica_first_keeps_the_role_none() -> None:
    first, second = _launch(WorkerRole.CHAT, 0), _launch(WorkerRole.CHAT, 1)
    swap = _Swap(
        {
            first.model_id: None,
            second.model_id: HeldMemory({_CARD_A: 100}),
        }
    )
    held = _provider(SwapGroup.CHAT, swap, [first, second]).held_by_role()
    assert held == {WorkerRole.CHAT: None}


def test_an_unread_replica_in_the_middle_keeps_the_role_none() -> None:
    launches = [_launch(WorkerRole.CHAT, index) for index in range(3)]
    reading = HeldMemory({_CARD_A: 1})
    swap = _Swap(
        {launches[0].model_id: reading, launches[1].model_id: None, launches[2].model_id: reading}
    )
    held = _provider(SwapGroup.CHAT, swap, launches).held_by_role()
    assert held == {WorkerRole.CHAT: None}


def test_a_card_only_the_second_replica_holds_is_added_as_it_is() -> None:
    first = HeldMemory({_CARD_A: 10})
    second = HeldMemory({_CARD_B: 5})
    both = HeldMemory({_CARD_A: 10, _CARD_B: 5})
    assert _sum_held(first, second) == both


def test_a_swap_group_with_no_launches_adds_no_role() -> None:
    provider = FleetProvider()
    provider._swaps[SwapGroup.CHAT] = _Swap({})  # type: ignore[assignment]
    assert provider.held_by_role() == {}


def test_a_launch_the_swap_did_not_start_does_not_hide_the_launches_after_it() -> None:
    not_started, started = _launch(WorkerRole.CHAT, 0), _launch(WorkerRole.CHAT, 1)
    reading = HeldMemory({_CARD_A: 7})
    swap = _Swap({started.model_id: reading})
    held = _provider(SwapGroup.CHAT, swap, [not_started, started]).held_by_role()
    assert held == {WorkerRole.CHAT: reading}


def test_a_role_not_launched_has_no_key_beside_a_role_with_none() -> None:
    chat, embed = _launch(WorkerRole.CHAT), _launch(WorkerRole.EMBED)
    swap = _Swap({chat.model_id: None})
    held = _provider(SwapGroup.CHAT, swap, [chat, embed]).held_by_role()
    assert held == {WorkerRole.CHAT: None}
    assert WorkerRole.EMBED not in held


def test_the_routing_provider_asks_the_local_engine_once_it_exists() -> None:
    routing = RoutingProvider()
    assert routing.held_by_role() == {}
    local = FleetProvider()
    launch = _launch(WorkerRole.CHAT)
    local._swaps[SwapGroup.CHAT] = _Swap({launch.model_id: None})  # type: ignore[assignment]
    local._launches[SwapGroup.CHAT] = (launch,)
    routing._local = local
    assert routing.held_by_role() == {WorkerRole.CHAT: None}


def test_a_provider_without_a_local_engine_holds_nothing() -> None:
    class _Bare(LLMProvider): ...

    assert _Bare().held_by_role() == {}


def test_asking_the_routing_provider_does_not_start_the_local_engine() -> None:
    routing = RoutingProvider()
    routing.held_by_role()
    assert routing._local is None


def _two_groups(
    chat_swap: _Swap, embed_swap: _Swap, chat: InstanceLaunch, embed: InstanceLaunch
) -> FleetProvider:
    provider = FleetProvider()
    provider._swaps[SwapGroup.CHAT] = chat_swap  # type: ignore[assignment]
    provider._swaps[SwapGroup.EMBED] = embed_swap  # type: ignore[assignment]
    provider._launches[SwapGroup.CHAT] = (chat,)
    provider._launches[SwapGroup.EMBED] = (embed,)
    return provider


def test_each_swap_group_reports_its_own_role_beside_the_other_group() -> None:
    chat, embed = _launch(WorkerRole.CHAT), _launch(WorkerRole.EMBED)
    chat_swap = _Swap({chat.model_id: HeldMemory({_CARD_A: 10})})
    embed_swap = _Swap({embed.model_id: HeldMemory({_CARD_B: 2})})
    held = _two_groups(chat_swap, embed_swap, chat, embed).held_by_role()
    assert held == {
        WorkerRole.CHAT: HeldMemory({_CARD_A: 10}),
        WorkerRole.EMBED: HeldMemory({_CARD_B: 2}),
    }


def test_a_swap_is_asked_only_about_the_launches_of_its_own_group() -> None:
    """The embed swap holds a model id of the chat role; the chat launch must not read it."""
    chat, embed = _launch(WorkerRole.CHAT), _launch(WorkerRole.EMBED)
    embed_swap = _Swap(
        {embed.model_id: HeldMemory({_CARD_B: 2}), chat.model_id: HeldMemory({_CARD_A: 999})}
    )
    chat_swap = _Swap({chat.model_id: HeldMemory({_CARD_A: 10})})
    provider = _two_groups(chat_swap, embed_swap, chat, embed)
    assert provider.held_by_role()[WorkerRole.CHAT] == HeldMemory({_CARD_A: 10})
    assert provider.held_by_role()[WorkerRole.EMBED] == HeldMemory({_CARD_B: 2})


def test_a_group_with_no_launch_adds_nothing_beside_a_group_with_one() -> None:
    chat = _launch(WorkerRole.CHAT)
    reading = HeldMemory({_CARD_A: 4})
    provider = FleetProvider()
    provider._swaps[SwapGroup.CHAT] = _Swap({chat.model_id: reading})  # type: ignore[assignment]
    provider._swaps[SwapGroup.EMBED] = _Swap({})  # type: ignore[assignment]
    provider._launches[SwapGroup.CHAT] = (chat,)
    assert provider.held_by_role() == {WorkerRole.CHAT: reading}
