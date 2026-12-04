"""``runs_on_one_card`` names the engines the planner never splits over several cards."""

from __future__ import annotations

from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.base import EngineName, runs_on_one_card
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.fleet.memory_types import MemoryKind
from lilbee.providers.fleet.placement import ModelPlacementInput, plan_placement
from lilbee.providers.roles import WorkerRole

_GIB = 1024**3
_CARDS = [(0, 8 * _GIB), (1, 8 * _GIB)]


def test_tei_is_the_one_engine_that_runs_on_one_card() -> None:
    one_card = {name for name, adapter in choice.ADAPTERS.items() if runs_on_one_card(adapter)}
    assert one_card == {EngineName.TEI}


def test_the_planner_places_a_tei_encoder_on_no_pair_of_cards() -> None:
    """The TEI estimate has no share per card, so a 12 GiB encoder fits neither 8 GiB card."""
    estimate = TEI.estimate_pull_memory({"F16": 6 * _GIB}, {})
    model = ModelPlacementInput(
        role=WorkerRole.EMBED, est_vram_bytes=estimate.device_bytes, kind=MemoryKind.FIXED_RESERVE
    )
    placed = plan_placement(
        [model],
        _CARDS,
        estimate_peak=lambda _role, _ratio, _cards: estimate.per_device,
        refuse_oversize=True,
    )
    assert placed.unplaceable_roles == (WorkerRole.EMBED,)


def test_the_planner_splits_an_estimate_that_gives_a_share_per_card() -> None:
    model = ModelPlacementInput(
        role=WorkerRole.EMBED, est_vram_bytes=12 * _GIB, kind=MemoryKind.SIZED
    )
    placed = plan_placement(
        [model],
        _CARDS,
        estimate_peak=lambda _role, ratio, _cards: (6 * _GIB,) * len(ratio),
        refuse_oversize=True,
    )
    assert placed.instances[0].devices == (0, 1)
