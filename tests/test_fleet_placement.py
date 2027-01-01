"""Tests for the multi-GPU placement planner."""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil
from typing import ClassVar

import pytest

from lilbee.core.config import active_config, cfg
from lilbee.providers.fleet import placement as placement_mod
from lilbee.providers.fleet.placement import (
    InstancePlan,
    ModelPlacementInput,
    PeakEstimator,
    Placement,
    _equalized_ratio,
    _fit_charges,
    _place_elastic,
    _place_replicas,
    _place_spilling,
    _place_tight,
    _ratios_to_try,
    _split_ratio_candidates,
    _SwapGroup,
    card_budget,
    plan_placement,
)
from lilbee.providers.roles import WorkerRole

_GB = 1024**3
_CHAT = frozenset({WorkerRole.CHAT})
_RERANK = frozenset({WorkerRole.RERANK})
_VISION = frozenset({WorkerRole.VISION})
_CHAT_RERANK = frozenset({WorkerRole.CHAT, WorkerRole.RERANK})
_FOUR_24GB_CARDS = [(0, 24 * _GB), (1, 24 * _GB), (2, 24 * _GB), (3, 24 * _GB)]


def _fits_any_count(model: ModelPlacementInput) -> PeakEstimator:
    """Estimator whose even per-device share fits a 24 GB card at every split count."""

    def estimate_peak(
        role: WorkerRole, ratio: tuple[int, ...], _cards: tuple[int, ...]
    ) -> tuple[int, ...]:
        return tuple(model.est_vram_bytes // len(ratio) for _ in ratio)

    return estimate_peak


class _CtxByCount:
    """Fake chat-context fitter returning a fixed served ctx per shard card count,
    recording the per-device budgets it was asked about."""

    def __init__(self, served_by_count: dict[int, int]) -> None:
        self._served_by_count = served_by_count
        self.calls: list[list[int]] = []

    def __call__(self, ratio: tuple[int, ...], per_device_budget_bytes: Sequence[int]) -> int:
        self.calls.append(list(per_device_budget_bytes))
        return self._served_by_count[len(ratio)]


def _never(_role: WorkerRole, _ratio: tuple[int, ...], _cards: tuple[int, ...]) -> tuple[int, ...]:
    """Estimator that fails if invoked: a placement that fits single cards never splits."""
    raise AssertionError(
        "estimate_peak called unexpectedly; this placement should not tensor-split"
    )


def _no_split_fits(
    _role: WorkerRole, ratio: tuple[int, ...], _cards: tuple[int, ...]
) -> tuple[int, ...]:
    """Estimator whose 20 GiB per-card peak fits no card the plans below list."""
    return tuple(20 * _GB for _ in ratio)


def _even(*models: ModelPlacementInput) -> PeakEstimator:
    """Fake estimator: each model's footprint split evenly across the cards, no overhead."""
    by_role = {m.role: m.est_vram_bytes for m in models}

    def estimate_peak(
        role: WorkerRole, ratio: tuple[int, ...], _cards: tuple[int, ...]
    ) -> tuple[int, ...]:
        return tuple(by_role[role] // len(ratio) for _ in ratio)

    return estimate_peak


class TestPlanPlacement:
    def test_single_model_fits_one_gpu(self) -> None:
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.CHAT, 10 * _GB)],
            [(0, 24 * _GB)],
            estimate_peak=_never,
        )
        assert plan == Placement(
            instances=(InstancePlan(WorkerRole.CHAT, (0,)),),
            unplaceable_roles=(),
        )

    def test_search_role_placed_before_chat_on_constrained_host(self) -> None:
        """When chat and an essential search role can't both fit, the search role
        wins its placement instead of being starved by the larger chat model
        placed first (bb-7jg1.6)."""
        chat = ModelPlacementInput(WorkerRole.CHAT, 20 * _GB)
        embed = ModelPlacementInput(WorkerRole.EMBED, 18 * _GB)
        # One 24 GB card (21.6 GB usable): either model fits alone, not both. Embed
        # keeps its full charge; chat (never phase-disjoint from embed, so nothing
        # to swap with) loads tight into the leftover instead of being refused.
        plan = plan_placement([chat, embed], [(0, 24 * _GB)], estimate_peak=_even(chat, embed))
        placed = {i.role for i in plan.instances}
        assert placed == {WorkerRole.EMBED, WorkerRole.CHAT}
        assert plan.tight_roles.keys() == {WorkerRole.CHAT}

    def test_colocates_small_models_on_one_gpu(self) -> None:
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.EMBED, 1 * _GB),
                ModelPlacementInput(WorkerRole.RERANK, 1 * _GB),
            ],
            [(0, 24 * _GB)],
            estimate_peak=_never,
        )
        assert plan.unplaceable_roles == ()
        assert {i.role for i in plan.instances} == {WorkerRole.EMBED, WorkerRole.RERANK}
        assert all(i.devices == (0,) for i in plan.instances)

    def test_tensor_splits_model_too_big_for_one_gpu(self) -> None:
        # 30 GB > 24*0.9 per GPU, but each card's even share fits -> split across both.
        model = ModelPlacementInput(WorkerRole.CHAT, 30 * _GB)
        plan = plan_placement(
            [model],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=_even(model),
        )
        # Equal cards -> equal proportion (int(24*0.9 GiB) = 21 each).
        assert plan.instances == (InstancePlan(WorkerRole.CHAT, (0, 1), (21, 21)),)
        assert plan.unplaceable_roles == ()

    def test_tensor_split_is_proportional_on_unequal_gpus(self) -> None:
        # 28 GB splits across a 24 GB + 16 GB pair; the ratio must follow free VRAM
        # (int(24*0.9)=21, int(16*0.9)=14), not an even 1:1 that would OOM the small card.
        model = ModelPlacementInput(WorkerRole.CHAT, 28 * _GB)
        plan = plan_placement(
            [model],
            [(0, 24 * _GB), (1, 16 * _GB)],
            estimate_peak=_even(model),
        )
        assert plan.instances[0].devices == (0, 1)
        assert plan.instances[0].tensor_split == (21, 14)

    def test_model_that_fits_nowhere_loads_tight_across_every_card(self) -> None:
        # An oversize model still gets a server, and gets every card rather than
        # the most-free one: pinned to a card it does not fit on, the tight
        # placement would only be a slower refusal.
        model = ModelPlacementInput(WorkerRole.CHAT, 100 * _GB)
        plan = plan_placement(
            [model],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=_even(model),
        )
        assert len(plan.instances) == 1
        assert plan.instances[0].role is WorkerRole.CHAT
        assert plan.instances[0].devices == (0, 1)
        assert plan.unplaceable_roles == ()
        # Short by its estimate minus both cards' 90% headroom.
        assert plan.tight_roles == {WorkerRole.CHAT: ceil(100 * _GB - 2 * 24 * _GB * 0.9)}

    def test_no_gpu_devices_places_every_role_on_cpu(self) -> None:
        # A GPU-less host (or a probe that found nothing): each role runs as a
        # single un-pinned CPU instance so a fleet-of-one works without a GPU.
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.CHAT, 5 * _GB),
                ModelPlacementInput(WorkerRole.EMBED, 1 * _GB),
            ],
            [],
            estimate_peak=_never,
        )
        assert {i.role for i in plan.instances} == {WorkerRole.CHAT, WorkerRole.EMBED}
        assert all(i.devices == () and i.tensor_split == () for i in plan.instances)
        assert plan.unplaceable_roles == ()

    def test_unified_budget_places_roles_that_fit_unpinned(self) -> None:
        # No discrete GPU but a measured shared-RAM budget (Apple Silicon / CPU):
        # roles that fit run un-pinned; system RAM is the shared pool.
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.CHAT, 8 * _GB),
                ModelPlacementInput(WorkerRole.EMBED, 1 * _GB),
            ],
            [],
            estimate_peak=_never,
            unified_budget=12 * _GB,
        )
        assert {i.role for i in plan.instances} == {WorkerRole.CHAT, WorkerRole.EMBED}
        assert all(i.devices == () for i in plan.instances)
        assert plan.unplaceable_roles == ()

    def test_unified_budget_marks_oversize_role_unplaceable(self) -> None:
        # A model larger than free system RAM must NOT load (it would force the OS
        # into an OOM livelock): it is unplaceable, gets no server, calls error.
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.CHAT, 20 * _GB)],
            [],
            estimate_peak=_never,
            unified_budget=11 * _GB,
        )
        assert plan.instances == ()
        assert plan.unplaceable_roles == (WorkerRole.CHAT,)

    def test_unified_budget_marks_an_oversize_pinned_role_unplaceable(self) -> None:
        # Chat is charged last through its own path, so the pinned tier needs its own
        # oversize case: an embedder larger than free RAM gets no server either.
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.CHAT, 2 * _GB),
                ModelPlacementInput(WorkerRole.EMBED, 20 * _GB),
            ],
            [],
            estimate_peak=_never,
            unified_budget=11 * _GB,
        )
        assert plan.unplaceable_roles == (WorkerRole.EMBED,)
        assert {i.role for i in plan.instances} == {WorkerRole.CHAT}

    def test_shared_pool_reserves_search_roles_before_chat(self) -> None:
        # Search-first: embed is reserved before the elastic chat, so a chat that
        # would consume the whole 12 GB pool is dropped instead of starving search
        # (the proven embed-starvation bug on Apple Silicon).
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.CHAT, 10 * _GB),
                ModelPlacementInput(WorkerRole.EMBED, 4 * _GB),
            ],
            [],
            estimate_peak=_never,
            unified_budget=12 * _GB,
        )
        assert {i.role for i in plan.instances} == {WorkerRole.EMBED}
        assert plan.unplaceable_roles == (WorkerRole.CHAT,)

    def test_search_role_placed_first_then_chat(self) -> None:
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.EMBED, 5 * _GB),
                ModelPlacementInput(WorkerRole.CHAT, 20 * _GB),
            ],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=_never,
        )
        by_role = {i.role: i.devices for i in plan.instances}
        # Search-first: embed claims device 0, then chat lands on the emptier
        # device 1. Each is a single-GPU instance (bb-7jg1.6).
        assert by_role == {WorkerRole.EMBED: (0,), WorkerRole.CHAT: (1,)}
        assert plan.unplaceable_roles == ()


class TestPerDeviceSplit:
    """The split decision fits and charges each card on its own share, not the summed pool."""

    def test_reserves_more_cards_when_per_device_peak_exceeds_combined_fit(self) -> None:
        # Two cards' combined 90% headroom (43.2 GiB) "fits" the 32 GB single-device
        # estimate, so a combined-scalar planner would cram onto 2 and OOM device 0.
        # The replicated compute buffer makes each card's real share overflow at 2;
        # only a 3-way split fits -> the per-device planner must reserve 3 cards.
        model = ModelPlacementInput(WorkerRole.CHAT, 32 * _GB)

        def peak(
            _role: WorkerRole, ratio: tuple[int, ...], _cards: tuple[int, ...]
        ) -> tuple[int, ...]:
            return tuple(18 * _GB // len(ratio) + 14 * _GB for _ in ratio)

        plan = plan_placement(
            [model],
            [(0, 24 * _GB), (1, 24 * _GB), (2, 24 * _GB)],
            estimate_peak=peak,
        )
        assert plan.unplaceable_roles == ()
        assert plan.instances[0].devices == (0, 1, 2)

    def test_charges_each_card_its_own_share(self) -> None:
        # Chat splits with an uneven per-device charge (20 GiB, 2 GiB). The elastic
        # embed replica, placed after chat, fits only the less-charged card. A summed
        # charge (22 GiB on both) would leave it nowhere to go.
        chat = ModelPlacementInput(WorkerRole.CHAT, 30 * _GB)
        embed = ModelPlacementInput(WorkerRole.EMBED, 6 * _GB, replicas=2)

        def peak(
            _role: WorkerRole, _ratio: tuple[int, ...], _cards: tuple[int, ...]
        ) -> tuple[int, ...]:
            return (20 * _GB, 2 * _GB)

        plan = plan_placement(
            [chat, embed],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=peak,
        )
        elastic = next(i for i in plan.instances if i.role is WorkerRole.EMBED and i.replica == 1)
        assert elastic.devices == (0,)  # card 0 (charged 2) has room; card 1 (charged 20) does not
        assert plan.co_tenants == frozenset()

    def test_loads_tight_when_per_device_never_fits(self) -> None:
        model = ModelPlacementInput(WorkerRole.CHAT, 40 * _GB)

        def peak(
            _role: WorkerRole, ratio: tuple[int, ...], _cards: tuple[int, ...]
        ) -> tuple[int, ...]:
            return tuple(30 * _GB for _ in ratio)  # 30 > 24*0.9 at any card count

        plan = plan_placement(
            [model],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=peak,
        )
        assert len(plan.instances) == 1
        assert plan.tight_roles.keys() == {WorkerRole.CHAT}

    def test_skips_count_when_estimator_returns_wrong_cardinality(self) -> None:
        # A malformed estimate (cardinality != device count) is skipped, not crashed.
        model = ModelPlacementInput(WorkerRole.CHAT, 30 * _GB)

        def peak(
            _role: WorkerRole, _ratio: tuple[int, ...], _cards: tuple[int, ...]
        ) -> tuple[int, ...]:
            return (5 * _GB,)  # always one entry, never matching a 2-card split

        plan = plan_placement(
            [model],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=peak,
        )
        assert plan.tight_roles.keys() == {WorkerRole.CHAT}


class TestContextAwareChatSplit:
    """A chat tensor-split widens onto idle cards when a tighter shard would starve
    KV below the context target, instead of always bin-packing onto the fewest GPUs."""

    def test_widens_onto_idle_cards_when_fewest_starves_context(self) -> None:
        # 60 GB chat: a 2-card split overflows, 3 cards fits but only serves 4096,
        # 4 cards serves 16384. Target 8192 -> the planner widens to all four cards
        # rather than stopping at the first (3-card) shard that merely fits.
        chat = ModelPlacementInput(WorkerRole.CHAT, 60 * _GB)
        plan = plan_placement(
            [chat],
            _FOUR_24GB_CARDS,
            estimate_peak=_fits_any_count(chat),
            chat_ctx_fit=_CtxByCount({3: 4096, 4: 16384}),
            chat_ctx_target=8192,
        )
        assert plan.instances[0].devices == (0, 1, 2, 3)
        assert plan.unplaceable_roles == ()

    def test_stays_at_fewest_when_context_is_already_usable(self) -> None:
        # A 2-card split already serves 16384 >= target, so it does NOT over-spread
        # onto the idle cards (preserving inference speed and residual VRAM).
        chat = ModelPlacementInput(WorkerRole.CHAT, 30 * _GB)
        plan = plan_placement(
            [chat],
            _FOUR_24GB_CARDS,
            estimate_peak=_fits_any_count(chat),
            chat_ctx_fit=_CtxByCount({2: 16384, 3: 24576, 4: 32768}),
            chat_ctx_target=8192,
        )
        assert plan.instances[0].devices == (0, 1)

    def test_maximizes_context_when_target_unreachable(self) -> None:
        # No shard reaches the 8192 target; the planner falls back to the shard that
        # serves the MOST context (all cards) rather than the fewest.
        chat = ModelPlacementInput(WorkerRole.CHAT, 30 * _GB)
        plan = plan_placement(
            [chat],
            _FOUR_24GB_CARDS,
            estimate_peak=_fits_any_count(chat),
            chat_ctx_fit=_CtxByCount({2: 512, 3: 1024, 4: 2048}),
            chat_ctx_target=8192,
        )
        assert plan.instances[0].devices == (0, 1, 2, 3)

    def test_fitter_receives_the_room_each_chosen_card_has_left_for_chat(self) -> None:
        # The fitter gets the figure the split's shares are checked against: the
        # usable share of the card, less the embed server that sits on it.
        chat = ModelPlacementInput(WorkerRole.CHAT, 30 * _GB)
        embed = ModelPlacementInput(WorkerRole.EMBED, 4 * _GB)
        fit = _CtxByCount({2: 16384})
        plan_placement(
            [chat, embed],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=_fits_any_count(chat),
            chat_ctx_fit=fit,
            chat_ctx_target=8192,
        )
        usable_card = int(24 * _GB * 0.9)
        assert sorted(fit.calls[0]) == [usable_card - 4 * _GB, usable_card]

    def test_the_fitter_budget_starts_from_the_budget_basis_not_the_card_total(self) -> None:
        # A warm box charges against total, but the chat budget reads the smaller of total
        # and free, as the launch does: 24 GiB total with 18 free gives 0.9 x 18, not 0.9 x 24.
        chat = ModelPlacementInput(WorkerRole.CHAT, 30 * _GB)
        fit = _CtxByCount({2: 16384})
        plan_placement(
            [chat],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=_fits_any_count(chat),
            chat_ctx_fit=fit,
            chat_ctx_target=8192,
            budget_basis={0: 18 * _GB, 1: 18 * _GB},
        )
        assert fit.calls[0] == [int(0.9 * (18 * _GB))] * 2

    def test_the_fitter_budget_charges_the_embed_replicas_that_fit_beside_the_shard(self) -> None:
        # Replicas are placed after chat, but the launch reserves them against chat, so
        # the budget counts the replica that lands on a shard card.
        chat = ModelPlacementInput(WorkerRole.CHAT, 30 * _GB)
        embed = ModelPlacementInput(WorkerRole.EMBED, 4 * _GB, replicas=3)
        fit = _CtxByCount({2: 16384})
        plan = plan_placement(
            [chat, embed],
            [(0, 24 * _GB), (1, 24 * _GB), (2, 24 * _GB)],
            estimate_peak=_fits_any_count(chat),
            chat_ctx_fit=fit,
            chat_ctx_target=8192,
        )
        usable_card = int(24 * _GB * 0.9)
        assert sorted(fit.calls[0]) == [usable_card - 4 * _GB, usable_card]
        assert len([i for i in plan.instances if i.role is WorkerRole.EMBED]) == 3

    def test_the_fitter_budget_charges_an_embed_at_two_replicas(self) -> None:
        # Two replicas is one elastic copy past the persistent one; it still counts.
        chat = ModelPlacementInput(WorkerRole.CHAT, 30 * _GB)
        embed = ModelPlacementInput(WorkerRole.EMBED, 4 * _GB, replicas=2)
        fit = _CtxByCount({2: 16384})
        plan_placement(
            [chat, embed],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=_fits_any_count(chat),
            chat_ctx_fit=fit,
            chat_ctx_target=8192,
        )
        assert fit.calls[0] == [card_budget(24 * _GB, 4 * _GB)] * 2

    def test_the_replica_room_is_what_the_shard_leaves_on_each_card(self) -> None:
        # A 32 GiB chat takes 16 GiB per card. The embed card keeps 1.6 GiB, too little for
        # the replica, so the replica sits on the other card and both are charged 4 GiB.
        chat = ModelPlacementInput(WorkerRole.CHAT, 32 * _GB)
        embed = ModelPlacementInput(WorkerRole.EMBED, 4 * _GB, replicas=2)
        fit = _CtxByCount({2: 16384})
        plan_placement(
            [chat, embed],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=_fits_any_count(chat),
            chat_ctx_fit=fit,
            chat_ctx_target=8192,
        )
        assert fit.calls[0] == [card_budget(24 * _GB, 4 * _GB)] * 2

    def test_the_fitter_keeps_a_vision_replica_off_the_card_of_replica_zero(self) -> None:
        # Vision replica 0 takes card 0 and the shard leaves it the most room, but a second
        # vision server never joins the first, so the replica is charged to card 1.
        chat = ModelPlacementInput(WorkerRole.CHAT, 30 * _GB)
        vision = ModelPlacementInput(WorkerRole.VISION, 4 * _GB, replicas=2)
        fit = _CtxByCount({2: 16384})

        def peak(
            _role: WorkerRole, _ratio: tuple[int, ...], _cards: tuple[int, ...]
        ) -> tuple[int, ...]:
            return (16 * _GB, 4 * _GB)

        plan_placement(
            [chat, vision],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=peak,
            chat_ctx_fit=fit,
            chat_ctx_target=8192,
        )
        assert fit.calls[0] == [card_budget(24 * _GB, 4 * _GB)] * 2

    def test_the_refusing_packer_keeps_a_vision_replica_off_the_card_of_replica_zero(self) -> None:
        # The refusing packer hands its fitter the roles it placed, as the plain packer does.
        chat = ModelPlacementInput(WorkerRole.CHAT, 30 * _GB)
        vision = ModelPlacementInput(WorkerRole.VISION, 4 * _GB, replicas=2)
        fit = _CtxByCount({2: 16384})

        def peak(
            _role: WorkerRole, _ratio: tuple[int, ...], _cards: tuple[int, ...]
        ) -> tuple[int, ...]:
            return (16 * _GB, 4 * _GB)

        plan_placement(
            [chat, vision],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=peak,
            chat_ctx_fit=fit,
            chat_ctx_target=8192,
            refuse_oversize=True,
        )
        assert fit.calls[0] == [card_budget(24 * _GB, 4 * _GB)] * 2

    def test_the_fitter_budget_equals_the_launch_reservation_figure(self) -> None:
        # Placement and launch read one figure: card_budget of the card's basis less the
        # reservation of every other role in the finished plan, replicas included.
        from lilbee.providers.fleet import planning

        chat = ModelPlacementInput(WorkerRole.CHAT, 30 * _GB)
        embed = ModelPlacementInput(WorkerRole.EMBED, 4 * _GB, replicas=3)
        fit = _CtxByCount({2: 16384})
        plan = plan_placement(
            [chat, embed],
            [(0, 24 * _GB), (1, 24 * _GB), (2, 24 * _GB)],
            estimate_peak=_fits_any_count(chat),
            chat_ctx_fit=fit,
            chat_ctx_target=8192,
        )
        chat_plan = next(i for i in plan.instances if i.role is WorkerRole.CHAT)
        reserved = planning._non_chat_reservation(plan.instances, [chat, embed], plan.swap_classes)
        launch = [card_budget(24 * _GB, reserved.get(d, 0)) for d in chat_plan.devices]
        assert sorted(fit.calls[-1]) == sorted(launch)

    def test_card_budget_is_the_usable_share_less_what_is_charged(self) -> None:
        assert card_budget(20 * _GB, 0) == int(0.9 * (20 * _GB))
        assert card_budget(20 * _GB, 4 * _GB) == int(0.9 * (20 * _GB)) - 4 * _GB

    def test_card_budget_of_a_card_held_by_other_roles_is_zero(self) -> None:
        assert card_budget(10 * _GB, 10 * _GB) == 0

    def test_non_chat_split_ignores_the_chat_fitter(self) -> None:
        # The context-aware widening is chat-only: a vision split still takes the
        # fewest fitting cards even when a chat fitter is passed.
        vision = ModelPlacementInput(WorkerRole.VISION, 30 * _GB)
        plan = plan_placement(
            [vision],
            _FOUR_24GB_CARDS,
            estimate_peak=_fits_any_count(vision),
            chat_ctx_fit=_CtxByCount({2: 1, 3: 1, 4: 1}),
            chat_ctx_target=8192,
        )
        assert plan.instances[0].devices == (0, 1)  # fewest, unaffected by the fitter

    def test_default_no_fitter_keeps_first_fit_behavior(self) -> None:
        # Without a fitter (the planner's generic callers / tests), a chat split
        # still takes the fewest fitting cards exactly as before.
        chat = ModelPlacementInput(WorkerRole.CHAT, 30 * _GB)
        plan = plan_placement([chat], _FOUR_24GB_CARDS, estimate_peak=_fits_any_count(chat))
        assert plan.instances[0].devices == (0, 1)


class _LinearChat:
    """A chat whose peak on each card is a fixed overhead plus its share of one size."""

    def __init__(self, size: int, overhead: int) -> None:
        self.size = size
        self.overhead = overhead

    def peaks(self, ratio: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(self.size * part // sum(ratio) + self.overhead for part in ratio)

    def estimate_peak(
        self, _role: WorkerRole, ratio: tuple[int, ...], _cards: tuple[int, ...]
    ) -> tuple[int, ...]:
        return self.peaks(ratio)

    def served(self, ratio: tuple[int, ...], budgets: Sequence[int]) -> int:
        fits = all(peak <= room for peak, room in zip(self.peaks(ratio), budgets, strict=True))
        return 32768 if fits else 512


class TestSlackEqualizedSplit:
    """A tight split that no fixed ratio holds is placed at the ratio that leaves each card
    the same fraction of its room free."""

    _CARDS: ClassVar[list[tuple[int, int]]] = [
        (0, 32 * _GB),
        (1, 32 * _GB),
        (2, 24 * _GB),
        (3, 16 * _GB),
    ]
    _OVERHEAD = int(0.6 * _GB)

    def _place(self, spare_gb: float) -> tuple[Placement, _LinearChat]:
        usable = sum(vram for _, vram in self._CARDS) * 0.9
        chat = _LinearChat(int(usable - 4 * self._OVERHEAD - spare_gb * _GB), self._OVERHEAD)
        model = ModelPlacementInput(WorkerRole.CHAT, chat.size + 4 * self._OVERHEAD)
        placed = plan_placement(
            [model],
            self._CARDS,
            estimate_peak=chat.estimate_peak,
            chat_ctx_fit=chat.served,
            chat_ctx_target=32768,
        )
        return placed, chat

    def test_four_cards_with_half_a_gib_spare_reach_the_context_target(self) -> None:
        placed, chat = self._place(0.5)
        plan = placed.instances[0]
        assert placed.tight_roles == {}
        assert plan.devices == (0, 1, 2, 3)
        budgets = [card_budget(vram, 0) for _, vram in self._CARDS]
        assert chat.served(plan.tensor_split, budgets) == 32768

    def test_the_ratio_follows_each_cards_room_less_its_overhead(self) -> None:
        placed, _ = self._place(0.5)
        split = placed.instances[0].tensor_split
        room = [round((0.9 * vram - self._OVERHEAD) / 1024**2) for _, vram in self._CARDS]
        assert split == tuple(room)

    def test_a_model_the_cards_cannot_hold_stays_tight(self) -> None:
        placed, _ = self._place(-1.0)
        assert placed.tight_roles.keys() == {WorkerRole.CHAT}

    def _measure(self, chat: _LinearChat, *ratios: tuple[int, ...]) -> dict:
        return {ratio: chat.peaks(ratio) for ratio in ratios}

    def test_the_equalized_ratio_is_room_less_overhead_in_mib(self) -> None:
        chat = _LinearChat(int(27.5 * _GB), _GB)
        remaining = {0: 20.0 * _GB, 1: 10.0 * _GB}
        measured = self._measure(chat, (2, 1), (1, 1))
        assert _equalized_ratio([0, 1], remaining, measured) == (19 * 1024, 9 * 1024)

    def test_one_measured_split_gives_no_ratio(self) -> None:
        chat = _LinearChat(int(27.5 * _GB), _GB)
        remaining = {0: 20.0 * _GB, 1: 10.0 * _GB}
        assert _equalized_ratio([0, 1], remaining, self._measure(chat, (2, 1))) is None

    def test_a_measured_split_that_fits_gives_no_ratio(self) -> None:
        chat = _LinearChat(int(27.5 * _GB), _GB)
        remaining = {0: 20.0 * _GB, 1: 10.0 * _GB}
        measured = self._measure(chat, (1, 1), (19, 9))
        assert _equalized_ratio([0, 1], remaining, measured) is None

    def test_a_measure_that_is_not_one_figure_per_card_is_ignored(self) -> None:
        chat = _LinearChat(int(27.5 * _GB), _GB)
        remaining = {0: 20.0 * _GB, 1: 10.0 * _GB}
        measured = {(1, 1, 1): (0, 0, 0), (1, 2, 1): (0, 0, 0)}
        measured.update(self._measure(chat, (1, 1)))
        assert _equalized_ratio([0, 1], remaining, measured) is None

    def test_the_same_proportion_measured_twice_gives_no_ratio(self) -> None:
        chat = _LinearChat(int(27.5 * _GB), _GB)
        remaining = {0: 20.0 * _GB, 1: 10.0 * _GB}
        assert _equalized_ratio([0, 1], remaining, self._measure(chat, (1, 1), (2, 2))) is None

    def test_peaks_that_fall_as_the_share_grows_give_no_ratio(self) -> None:
        remaining = {0: 4.0 * _GB, 1: 4.0 * _GB}
        measured = {(2, 1): (5 * _GB, 12 * _GB), (1, 1): (9 * _GB, 8 * _GB)}
        assert _equalized_ratio([0, 1], remaining, measured) is None

    def test_a_card_with_no_room_beyond_its_overhead_gives_no_ratio(self) -> None:
        chat = _LinearChat(10 * _GB, _GB)
        remaining = {0: 20.0 * _GB, 1: 1.0 * _GB}
        assert _equalized_ratio([0, 1], remaining, self._measure(chat, (2, 1), (1, 1))) is None

    def test_a_negative_size_gives_no_ratio_though_every_card_has_room(self) -> None:
        gib = _GB
        measured = {
            (2, 14, 7): (4 * gib, 26 * gib + gib // 2, 7 * gib),
            (1, 5, 9): (26 * gib + gib // 2, 22 * gib, 3 * gib),
        }
        remaining = {0: 19.0 * gib, 1: 26.0 * gib, 2: 8.5 * gib}
        assert _equalized_ratio([0, 1, 2], remaining, measured) is None

    def test_cards_that_cannot_hold_the_size_give_no_ratio(self) -> None:
        chat = _LinearChat(int(40 * _GB), _GB)
        remaining = {0: 20.0 * _GB, 1: 10.0 * _GB}
        assert _equalized_ratio([0, 1], remaining, self._measure(chat, (2, 1), (1, 1))) is None

    def test_the_ladder_ends_with_the_equalized_ratio(self) -> None:
        chat = _LinearChat(int(27.5 * _GB), _GB)
        remaining = {0: 20.0 * _GB, 1: 10.0 * _GB}
        ladder = _split_ratio_candidates([0, 1], remaining)
        measured = self._measure(chat, *ladder)
        walked = list(_ratios_to_try([0, 1], remaining, measured, equal_only=False))
        assert walked == [*ladder, (19 * 1024, 9 * 1024)]

    def test_an_engine_that_takes_equal_shares_gets_no_equalized_ratio(self) -> None:
        chat = _LinearChat(int(27.5 * _GB), _GB)
        remaining = {0: 20.0 * _GB, 1: 10.0 * _GB}
        ladder = _split_ratio_candidates([0, 1], remaining, equal_only=True)
        measured = self._measure(chat, (2, 1), (1, 1))
        walked = list(_ratios_to_try([0, 1], remaining, measured, equal_only=True))
        assert walked == list(ladder)

    def test_an_equal_share_model_is_only_asked_for_equal_splits(self) -> None:
        usable = sum(vram for _, vram in self._CARDS) * 0.9
        chat = _LinearChat(int(usable - 4 * self._OVERHEAD - 0.5 * _GB), self._OVERHEAD)
        asked: list[tuple[int, ...]] = []

        def estimate(
            role: WorkerRole, ratio: tuple[int, ...], cards: tuple[int, ...]
        ) -> tuple[int, ...]:
            asked.append(ratio)
            return chat.estimate_peak(role, ratio, cards)

        model = ModelPlacementInput(
            WorkerRole.CHAT, chat.size + 4 * self._OVERHEAD, equal_split_only=True
        )
        placed = plan_placement(
            [model],
            self._CARDS,
            estimate_peak=estimate,
            chat_ctx_fit=chat.served,
            chat_ctx_target=32768,
        )
        assert asked
        assert all(len(set(ratio)) == 1 for ratio in asked)
        assert placed.tight_roles.keys() == {WorkerRole.CHAT}


class TestReplicas:
    """Data-parallel replicas: N instances of a role spread one-per-GPU for throughput."""

    def _embeds(self, plan: Placement) -> list[InstancePlan]:
        return [i for i in plan.instances if i.role is WorkerRole.EMBED]

    def test_replicas_spread_one_per_distinct_gpu(self) -> None:
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.EMBED, 1 * _GB, replicas=3)],
            [(0, 24 * _GB), (1, 24 * _GB), (2, 24 * _GB)],
            estimate_peak=_never,
        )
        embeds = self._embeds(plan)
        assert len(embeds) == 3
        assert {i.devices[0] for i in embeds} == {0, 1, 2}  # one per distinct card
        assert {i.replica for i in embeds} == {0, 1, 2}  # distinct replica indices
        assert plan.unplaceable_roles == ()

    def test_replicas_wrap_to_colocate_when_more_than_gpus(self) -> None:
        # embed ~10GB, 2x24GB (21.6 usable) fits 2 per card -> 4 of 8 requested place.
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.EMBED, 10 * _GB, replicas=8)],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=_never,
        )
        embeds = self._embeds(plan)
        assert len(embeds) == 4  # two per card, then no room
        assert sorted(i.devices[0] for i in embeds) == [0, 0, 1, 1]
        assert {i.replica for i in embeds} == {0, 1, 2, 3}

    def _visions(self, plan: Placement) -> list[tuple[int, ...]]:
        return sorted(i.devices for i in plan.instances if i.role is WorkerRole.VISION)

    @pytest.mark.parametrize(
        ("cards_gb", "chat_gb", "replicas", "expected"),
        [
            ([24, 8], 0, 2, [(0,), (1,)]),
            ([48, 12, 8], 0, 3, [(0,), (1,), (2,)]),
            ([24, 24], 20, 2, [(0,)]),
        ],
        ids=["unequal-cards", "three-unequal-cards", "chat-fills-the-other-card"],
    )
    def test_vision_replica_avoids_the_card_of_replica_zero(
        self, cards_gb: list[int], chat_gb: int, replicas: int, expected: list[tuple[int, ...]]
    ) -> None:
        models = [ModelPlacementInput(WorkerRole.VISION, 4 * _GB, replicas=replicas)]
        if chat_gb:
            models.insert(0, ModelPlacementInput(WorkerRole.CHAT, chat_gb * _GB))
        plan = plan_placement(
            models, [(i, gb * _GB) for i, gb in enumerate(cards_gb)], estimate_peak=_never
        )
        assert self._visions(plan) == expected

    @pytest.mark.parametrize(
        ("cards_gb", "vision_gb", "replicas", "expected"),
        [
            ([24], 4, 4, [(0,)]),
            ([24, 24], 2, 5, [(0,), (1,)]),
        ],
        ids=["one-card", "two-cards"],
    )
    def test_vision_replicas_above_cards_place_one_per_card_not_wrapped(
        self, cards_gb: list[int], vision_gb: int, replicas: int, expected: list[tuple[int, ...]]
    ) -> None:
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.VISION, vision_gb * _GB, replicas=replicas)],
            [(i, gb * _GB) for i, gb in enumerate(cards_gb)],
            estimate_peak=_never,
        )
        assert self._visions(plan) == expected
        assert {i.replica for i in plan.instances} == set(range(len(expected)))

    def test_refusing_packer_places_one_vision_per_card(self) -> None:
        vision = ModelPlacementInput(WorkerRole.VISION, 4 * _GB, replicas=4)
        unequal = plan_placement(
            [vision],
            [(0, 24 * _GB), (1, 8 * _GB)],
            estimate_peak=_never,
            refuse_oversize=True,
        )
        one_card = plan_placement(
            [vision], [(0, 24 * _GB)], estimate_peak=_never, refuse_oversize=True
        )
        assert self._visions(unequal) == [(0,), (1,)]
        assert self._visions(one_card) == [(0,)]

    def test_split_vision_replica_zero_holds_both_cards_against_a_second_server(self) -> None:
        vision = ModelPlacementInput(WorkerRole.VISION, 30 * _GB, replicas=2)
        plan = plan_placement([vision], [(0, 24 * _GB), (1, 24 * _GB)], estimate_peak=_even(vision))
        assert self._visions(plan) == [(0, 1)]

    def test_unified_pool_runs_one_vision_server(self) -> None:
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.VISION, 2 * _GB, replicas=3)],
            [],
            estimate_peak=_never,
            unified_budget=16 * _GB,
        )
        assert [i.role for i in plan.instances] == [WorkerRole.VISION]

    def test_oversize_replicated_role_loads_one_tight_instance(self) -> None:
        # The persistent single loads tight; the drained card leaves the elastic
        # replica nowhere to go, so exactly one instance serves the role.
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.EMBED, 100 * _GB, replicas=2)],
            [(0, 24 * _GB)],
            estimate_peak=_never,
        )
        assert [i.role for i in plan.instances] == [WorkerRole.EMBED]
        assert plan.tight_roles.keys() == {WorkerRole.EMBED}

    def test_chat_placed_before_replicas_then_replicas_fill_remaining(self) -> None:
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.CHAT, 20 * _GB),  # single, claims a card first
                ModelPlacementInput(WorkerRole.EMBED, 1 * _GB, replicas=2),
            ],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=_never,
        )
        assert len([i for i in plan.instances if i.role is WorkerRole.CHAT]) == 1
        assert len(self._embeds(plan)) == 2
        assert plan.unplaceable_roles == ()

    def test_unified_budget_runs_replicas_as_coresident_processes(self) -> None:
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.EMBED, 2 * _GB, replicas=3)],
            [],
            estimate_peak=_never,
            unified_budget=10 * _GB,
        )
        embeds = self._embeds(plan)
        assert len(embeds) == 3  # 3x2GB <= 10GB
        assert all(i.devices == () for i in embeds)
        assert {i.replica for i in embeds} == {0, 1, 2}

    def test_unified_budget_caps_replicas_to_what_fits(self) -> None:
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.EMBED, 4 * _GB, replicas=5)],
            [],
            estimate_peak=_never,
            unified_budget=10 * _GB,
        )
        assert len(self._embeds(plan)) == 2  # 2x4=8<=10; a third (12) overruns

    def test_no_gpu_no_budget_expands_every_replica(self) -> None:
        # GPU-less + ungated legacy path: each replica becomes an un-pinned instance.
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.EMBED, 1 * _GB, replicas=2)],
            [],
            estimate_peak=_never,
        )
        embeds = self._embeds(plan)
        assert len(embeds) == 2
        assert {i.replica for i in embeds} == {0, 1}


class TestReplicaPlacers:
    """_place_replicas and _place_elastic called directly."""

    def test_a_call_without_start_places_replica_zero(self) -> None:
        model = ModelPlacementInput(WorkerRole.EMBED, 4 * _GB, replicas=2)
        plans = _place_replicas(model, {0: 24.0 * _GB, 1: 24.0 * _GB})
        assert [plan.replica for plan in plans] == [0, 1]

    def test_a_role_without_the_card_limit_shares_the_one_card_with_room(self) -> None:
        model = ModelPlacementInput(WorkerRole.EMBED, 4 * _GB, replicas=2)
        plans = _place_replicas(model, {0: 9.0 * _GB, 1: 1.0 * _GB})
        assert [plan.devices for plan in plans] == [(0,), (0,)]

    def test_a_capped_co_tenant_gets_no_elastic_replica_and_the_next_role_still_does(self) -> None:
        vision = ModelPlacementInput(WorkerRole.VISION, 4 * _GB, replicas=2)
        embed = ModelPlacementInput(WorkerRole.EMBED, 4 * _GB, replicas=2)
        placed = [
            InstancePlan(role=WorkerRole.VISION, devices=(0,)),
            InstancePlan(role=WorkerRole.EMBED, devices=(0,)),
        ]
        plans = _place_elastic(
            [vision, embed], placed, {0: 20.0 * _GB, 1: 24.0 * _GB}, frozenset({WorkerRole.VISION})
        )
        assert [(plan.role, plan.devices) for plan in plans] == [(WorkerRole.EMBED, (1,))]


class TestPersistentSingleElasticSplit:
    """A replicated embed/vision role reserves replica 0 as a persistent single in the
    singles phase, then places the extra replicas into the residual VRAM."""

    def _embeds(self, plan: Placement) -> list[InstancePlan]:
        return [i for i in plan.instances if i.role is WorkerRole.EMBED]

    def test_replica_zero_is_a_persistent_single_before_the_elastic_batch(self) -> None:
        # embed replicas=3: replica 0 is reserved as the persistent query embedder,
        # alongside chat/rerank, and replicas 1..2 are the elastic ingest pool.
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.CHAT, 5 * _GB),
                ModelPlacementInput(WorkerRole.EMBED, 1 * _GB, replicas=3),
            ],
            [(0, 24 * _GB), (1, 24 * _GB), (2, 24 * _GB)],
            estimate_peak=_never,
        )
        embeds = self._embeds(plan)
        assert {i.replica for i in embeds} == {0, 1, 2}
        # All three placed: one persistent single (replica 0) + two elastic.
        assert len(embeds) == 3
        assert plan.unplaceable_roles == ()

    def test_query_embedder_persists_when_chat_claims_the_reserved_room(self) -> None:
        # One card. Persistent fleet (chat + embed-0) is reserved first, so the
        # query embedder always exists; the elastic replicas get only the residual,
        # which here is exhausted, so embed-1/embed-2 never place.
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.EMBED, 8 * _GB, replicas=3),
                ModelPlacementInput(WorkerRole.CHAT, 10 * _GB),
            ],
            [(0, 24 * _GB)],  # 21.6 usable: embed-0 8 + chat 10 = 18, residual 3.6 < 8
            estimate_peak=_never,
        )
        embeds = self._embeds(plan)
        assert {i.replica for i in embeds} == {0}  # only the persistent query embedder
        chat = [i for i in plan.instances if i.role is WorkerRole.CHAT]
        assert len(chat) == 1
        assert plan.unplaceable_roles == ()

    def test_elastic_batch_capped_by_residual_vram(self) -> None:
        # 2 cards (21.6 usable each). embed-0 single + chat take card room; the
        # elastic batch fills only what residual VRAM is left, not all replicas.
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.CHAT, 18 * _GB),
                ModelPlacementInput(WorkerRole.EMBED, 10 * _GB, replicas=4),
            ],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=_never,
        )
        embeds = self._embeds(plan)
        # embed-0 single lands on one card; chat lands on the other (18 fits, 21.6);
        # residual on embed-0's card is 11.6 -> one elastic 10GB replica fits there.
        assert 0 in {i.replica for i in embeds}  # persistent single always present
        assert len(embeds) < 4  # capped by residual, not all 4 requested
        assert plan.unplaceable_roles == ()

    def test_oversize_persistent_single_loads_tight_without_elastic_replicas(self) -> None:
        # Replica 0 (the persistent single) fits nowhere: it loads tight and drains
        # the card, so the elastic batch places nothing on top of it.
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.EMBED, 100 * _GB, replicas=2)],
            [(0, 24 * _GB)],
            estimate_peak=_never,
        )
        embeds = self._embeds(plan)
        assert len(embeds) == 1
        assert embeds[0].replica == 0
        assert plan.tight_roles.keys() == {WorkerRole.EMBED}

    def test_single_replica_role_is_unchanged(self) -> None:
        # replicas=1 still places exactly one replica-0 single, no elastic batch.
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.EMBED, 1 * _GB, replicas=1)],
            [(0, 24 * _GB)],
            estimate_peak=_never,
        )
        embeds = self._embeds(plan)
        assert len(embeds) == 1
        assert embeds[0].replica == 0


class TestChatVisionCoTenancy:
    """A chat model that crowds out vision makes the pair swap tenants, not unplaceable."""

    def _search(self) -> list[ModelPlacementInput]:
        return [
            ModelPlacementInput(WorkerRole.EMBED, 1 * _GB),
            ModelPlacementInput(WorkerRole.RERANK, 1 * _GB),
        ]

    def _roles(self, plan: Placement) -> set[WorkerRole]:
        return {i.role for i in plan.instances}

    def test_chat_giant_makes_vision_a_co_tenant_instead_of_unplaceable(self) -> None:
        # One 24GB card (21.6 usable): embed+rerank pin 2GB, vision needs 4, chat 18.
        # Chat alone leaves no room for vision, so the pair share a swap group.
        models = [
            ModelPlacementInput(WorkerRole.CHAT, 18 * _GB),
            *self._search(),
            ModelPlacementInput(WorkerRole.VISION, 4 * _GB),
        ]
        plan = plan_placement(models, [(0, 24 * _GB)], estimate_peak=_never)

        assert plan.unplaceable_roles == ()
        assert self._roles(plan) == {
            WorkerRole.CHAT,
            WorkerRole.EMBED,
            WorkerRole.RERANK,
            WorkerRole.VISION,
        }
        assert plan.co_tenants == frozenset({WorkerRole.CHAT, WorkerRole.VISION})

    def test_chat_and_vision_that_both_fit_stay_pinned(self) -> None:
        # An 80GB card holds everything at once: no swap group, no eviction.
        models = [
            ModelPlacementInput(WorkerRole.CHAT, 18 * _GB),
            *self._search(),
            ModelPlacementInput(WorkerRole.VISION, 4 * _GB),
        ]
        plan = plan_placement(models, [(0, 80 * _GB)], estimate_peak=_never)

        assert plan.unplaceable_roles == ()
        assert plan.co_tenants == frozenset()

    def test_vision_too_big_even_for_ingest_alone_loads_tight(self) -> None:
        # Vision does not fit even beside the embedder alone: 8GB card is 7.2
        # usable; embed 1 + vision 8 overflows even with rerank and chat refunded.
        # Vision anchors the swap group tight (short by 1.8) instead of refused.
        models = [
            ModelPlacementInput(WorkerRole.CHAT, 3 * _GB),
            *self._search(),
            ModelPlacementInput(WorkerRole.VISION, 8 * _GB),
        ]
        plan = plan_placement(models, [(0, 8 * _GB)], estimate_peak=_never)

        assert plan.unplaceable_roles == ()
        assert self._roles(plan) == {
            WorkerRole.CHAT,
            WorkerRole.EMBED,
            WorkerRole.RERANK,
            WorkerRole.VISION,
        }
        assert plan.co_tenants == frozenset({WorkerRole.CHAT, WorkerRole.RERANK, WorkerRole.VISION})
        # Short by its 8GB estimate minus what refunding rerank freed (7.2 - embed 1).
        assert plan.tight_roles == {WorkerRole.VISION: ceil(8 * _GB - (8 * _GB * 0.9 - 1 * _GB))}

    def test_vision_that_fits_ingest_pulls_rerank_into_the_swap_group(self) -> None:
        # 8GB card (7.2 usable): embed 1 + rerank 1 + vision 6 = 8 overflows, but the
        # ingest working set embed 1 + vision 6 = 7 fits. The in-process pool served
        # this ingest (chat/rerank never loaded), so the planner must not refuse
        # vision: rerank (query-only) and chat join vision's swap group.
        models = [
            ModelPlacementInput(WorkerRole.CHAT, 3 * _GB),
            *self._search(),
            ModelPlacementInput(WorkerRole.VISION, 6 * _GB),
        ]
        plan = plan_placement(models, [(0, 8 * _GB)], estimate_peak=_never)

        assert plan.unplaceable_roles == ()
        assert self._roles(plan) == {
            WorkerRole.CHAT,
            WorkerRole.EMBED,
            WorkerRole.RERANK,
            WorkerRole.VISION,
        }
        assert plan.co_tenants == frozenset({WorkerRole.CHAT, WorkerRole.RERANK, WorkerRole.VISION})
        # Chat and rerank (4GB together) fit inside vision's 6GB slot: one class.
        assert plan.swap_classes == (_CHAT_RERANK, _VISION)

    def test_a_class_that_outgrows_the_slot_stays_apart(self) -> None:
        # Rerank 4 + chat 3 = 7GB would grow the 6GB vision slot past the 0.2GB left
        # on the card, so each of them takes its own turn.
        models = [
            ModelPlacementInput(WorkerRole.CHAT, 3 * _GB),
            ModelPlacementInput(WorkerRole.EMBED, 1 * _GB),
            ModelPlacementInput(WorkerRole.RERANK, 4 * _GB),
            ModelPlacementInput(WorkerRole.VISION, 6 * _GB),
        ]
        plan = plan_placement(models, [(0, 8 * _GB)], estimate_peak=_never)

        assert plan.unplaceable_roles == ()
        assert plan.swap_classes == (_CHAT, _RERANK, _VISION)

    def test_swap_group_slot_holds_vram_for_its_largest_member(self) -> None:
        # 6GB card (5.4 usable): embed 0.4 (2 replicas), vision 5.0 fits exactly,
        # chat 3.0 joins by refunding vision. The group must stay charged at vision's
        # 5.0 (its largest member), not chat's 3.0, or the elastic embed replica
        # claims the difference and vision OOMs when it swaps back in.
        models = [
            ModelPlacementInput(WorkerRole.EMBED, int(0.4 * _GB), replicas=2),
            ModelPlacementInput(WorkerRole.VISION, 5 * _GB),
            ModelPlacementInput(WorkerRole.CHAT, 3 * _GB),
        ]
        plan = plan_placement(models, [(0, 6 * _GB)], estimate_peak=_never)

        embeds = [i for i in plan.instances if i.role is WorkerRole.EMBED]
        assert plan.co_tenants == frozenset({WorkerRole.CHAT, WorkerRole.VISION})
        assert len(embeds) == 1

    def test_large_llm_reranker_cannot_crowd_out_the_embedder(self) -> None:
        # The embedder runs in every phase, so nothing can swap with it; it charges
        # before same-rank single-phase roles. A 5GB LLM reranker on a 6GB card
        # cannot take the embedder's charge: it loads tight into the leftover
        # (short by 0.2) and every role still gets a server.
        models = [
            ModelPlacementInput(WorkerRole.EMBED, int(0.6 * _GB)),
            ModelPlacementInput(WorkerRole.RERANK, 5 * _GB),
            ModelPlacementInput(WorkerRole.VISION, 2 * _GB),
            ModelPlacementInput(WorkerRole.CHAT, 3 * _GB),
        ]
        plan = plan_placement(models, [(0, 6 * _GB)], estimate_peak=_never)

        assert plan.unplaceable_roles == ()
        assert self._roles(plan) == {
            WorkerRole.EMBED,
            WorkerRole.RERANK,
            WorkerRole.VISION,
            WorkerRole.CHAT,
        }
        assert plan.tight_roles.keys() == {WorkerRole.RERANK}
        assert plan.co_tenants == frozenset({WorkerRole.CHAT, WorkerRole.RERANK, WorkerRole.VISION})
        # A tight role holds what is left of its card, so chat never merges with it.
        assert plan.swap_classes == (_CHAT, _RERANK, _VISION)

    def test_vision_swap_group_forms_without_chat_when_chat_is_disabled(self) -> None:
        # No chat model configured: on a tight card vision still cannot sit beside the
        # full search tier, so it co-tenants with the query-only rerank alone.
        models = [
            *self._search(),
            ModelPlacementInput(WorkerRole.VISION, 6 * _GB),
        ]
        plan = plan_placement(models, [(0, 8 * _GB)], estimate_peak=_never)

        assert plan.unplaceable_roles == ()
        assert plan.co_tenants == frozenset({WorkerRole.RERANK, WorkerRole.VISION})

    def test_co_tenant_vision_runs_a_single_replica(self) -> None:
        # swap:true evicts same-group siblings, so a second vision replica in the
        # co-tenant group would evict the first. The planner must not emit one.
        models = [
            ModelPlacementInput(WorkerRole.CHAT, 18 * _GB),
            *self._search(),
            ModelPlacementInput(WorkerRole.VISION, 4 * _GB, replicas=2),
        ]
        plan = plan_placement(models, [(0, 24 * _GB)], estimate_peak=_never)

        visions = [i for i in plan.instances if i.role is WorkerRole.VISION]
        assert plan.co_tenants == frozenset({WorkerRole.CHAT, WorkerRole.VISION})
        assert len(visions) == 1
        assert visions[0].replica == 0

    def test_chat_that_fits_nowhere_loads_tight_in_visions_swap_group(self) -> None:
        # Refunding vision still does not make room: chat is genuinely oversize.
        # Chat loads tight; the refunded vision shares its swap group.
        models = [
            ModelPlacementInput(WorkerRole.CHAT, 200 * _GB),
            *self._search(),
            ModelPlacementInput(WorkerRole.VISION, 4 * _GB),
        ]
        plan = plan_placement(models, [(0, 24 * _GB)], estimate_peak=_never)

        assert plan.unplaceable_roles == ()
        assert plan.tight_roles.keys() == {WorkerRole.CHAT}
        assert plan.co_tenants == frozenset({WorkerRole.CHAT, WorkerRole.VISION})
        assert WorkerRole.VISION in self._roles(plan)


class TestTightPlacement:
    """The estimate never refuses a role: a model that fits nowhere loads tight
    (best-effort) on the emptiest card with its shortfall reported."""

    def test_inflated_vision_estimate_still_gets_a_server(self) -> None:
        # Vision's estimate exceeds the whole card and embed (same phase) cannot
        # be refunded: vision anchors the swap group tight; chat joins by
        # refunding that slot.
        models = [
            ModelPlacementInput(WorkerRole.CHAT, 3 * _GB),
            ModelPlacementInput(WorkerRole.EMBED, int(0.5 * _GB)),
            ModelPlacementInput(WorkerRole.RERANK, 1 * _GB),
            ModelPlacementInput(WorkerRole.VISION, 18 * _GB),
        ]
        plan = plan_placement(models, [(0, 16 * _GB)], estimate_peak=_never)

        assert plan.unplaceable_roles == ()
        assert {i.role for i in plan.instances} == {
            WorkerRole.CHAT,
            WorkerRole.EMBED,
            WorkerRole.RERANK,
            WorkerRole.VISION,
        }
        assert plan.co_tenants == frozenset({WorkerRole.CHAT, WorkerRole.RERANK, WorkerRole.VISION})
        # Short by the estimate minus the card's headroom less the embedder's charge.
        assert plan.tight_roles == {
            WorkerRole.VISION: ceil(18 * _GB - (16 * _GB * 0.9 - 0.5 * _GB))
        }

    def test_lone_tight_role_forms_no_swap_group(self) -> None:
        # Nothing charged is phase-disjoint from vision (the embedder shares ingest):
        # the tight role stays a plain pinned instance, no co-tenancy.
        models = [
            ModelPlacementInput(WorkerRole.EMBED, int(0.5 * _GB)),
            ModelPlacementInput(WorkerRole.VISION, 18 * _GB),
        ]
        plan = plan_placement(models, [(0, 16 * _GB)], estimate_peak=_never)

        assert {i.role for i in plan.instances} == {WorkerRole.EMBED, WorkerRole.VISION}
        assert plan.co_tenants == frozenset()
        assert plan.tight_roles.keys() == {WorkerRole.VISION}

    def test_tight_role_takes_both_cards_emptiest_first(self) -> None:
        # Two unequal cards: the tight model takes both, most-free first so the
        # split's main device is the roomiest.
        models = [
            ModelPlacementInput(WorkerRole.EMBED, 4 * _GB),
            ModelPlacementInput(WorkerRole.VISION, 40 * _GB),
        ]
        plan = plan_placement(models, [(0, 8 * _GB), (1, 24 * _GB)], estimate_peak=_even(*models))

        vision = next(i for i in plan.instances if i.role is WorkerRole.VISION)
        embed = next(i for i in plan.instances if i.role is WorkerRole.EMBED)
        assert embed.devices == (1,)  # most-free single placement charges card 1 first
        assert vision.devices == (1, 0)  # both cards, the roomier one leading
        assert plan.tight_roles.keys() == {WorkerRole.VISION}

    def test_tight_role_drains_its_card_so_replicas_cannot_pile_on(self) -> None:
        # The tight slot consumes the card's whole headroom: no room remains for
        # an elastic embed replica.
        models = [
            ModelPlacementInput(WorkerRole.EMBED, 1 * _GB, replicas=2),
            ModelPlacementInput(WorkerRole.VISION, 40 * _GB),
        ]
        plan = plan_placement(models, [(0, 16 * _GB)], estimate_peak=_never)

        embeds = [i for i in plan.instances if i.role is WorkerRole.EMBED]
        assert len(embeds) == 1


class TestMergeLeavesTheBasePlan:
    """A class merges only into room left after every role is placed."""

    @pytest.mark.parametrize(
        ("card_gb", "chat_gb", "vision_gb", "rerank_gb"),
        [(8, 2.0, 1.0, 5.0), (6, 3.0, 1.0, 2.0)],
        ids=["gpu8", "gpu6"],
    )
    def test_refusing_mode_places_every_role_the_base_places(
        self, card_gb: int, chat_gb: float, vision_gb: float, rerank_gb: float
    ) -> None:
        models = [
            ModelPlacementInput(WorkerRole.CHAT, int(chat_gb * _GB)),
            ModelPlacementInput(WorkerRole.VISION, int(vision_gb * _GB)),
            ModelPlacementInput(WorkerRole.EMBED, int(0.6 * _GB)),
            ModelPlacementInput(WorkerRole.RERANK, int(rerank_gb * _GB)),
        ]
        plan = plan_placement(
            models, [(0, card_gb * _GB)], estimate_peak=_never, refuse_oversize=True
        )

        assert plan.unplaceable_roles == ()
        assert plan.co_tenants == frozenset({WorkerRole.CHAT, WorkerRole.RERANK, WorkerRole.VISION})

    def test_refusing_mode_merges_chat_and_rerank_that_fit_the_vision_slot(self) -> None:
        # The same card and roles as the persistent plan, which merges them into one class.
        models = [
            ModelPlacementInput(WorkerRole.CHAT, 3 * _GB),
            ModelPlacementInput(WorkerRole.EMBED, 1 * _GB),
            ModelPlacementInput(WorkerRole.RERANK, 1 * _GB),
            ModelPlacementInput(WorkerRole.VISION, 6 * _GB),
        ]
        plan = plan_placement(models, [(0, 8 * _GB)], estimate_peak=_never, refuse_oversize=True)

        assert plan.unplaceable_roles == ()
        assert plan.swap_classes == (_CHAT_RERANK, _VISION)

    def _group(self, tight: frozenset[WorkerRole] = frozenset()) -> _SwapGroup:
        own = {
            WorkerRole.CHAT: {0: 3.0 * _GB},
            WorkerRole.RERANK: {0: 1.0 * _GB},
            WorkerRole.VISION: {0: 6.0 * _GB},
        }
        group = _SwapGroup(tight=set(tight))
        group.form(own, WorkerRole.VISION, {0: 10.0 * _GB})
        return group

    def test_a_formed_group_is_one_class_per_member(self) -> None:
        assert self._group().classes == (_CHAT, _RERANK, _VISION)

    def test_merge_joins_the_members_that_share_a_phase_when_the_growth_fits(self) -> None:
        group = self._group()
        remaining = {0: 0.0}
        group.merge(remaining)
        assert group.classes == (_CHAT_RERANK, _VISION)
        assert remaining == {0: 0.0}

    def test_merge_leaves_classes_apart_when_the_growth_does_not_fit(self) -> None:
        group = self._group()
        group.own[WorkerRole.RERANK] = {0: 4.0 * _GB}
        remaining = {0: 0.5 * _GB}
        group.merge(remaining)
        assert group.classes == (_CHAT, _RERANK, _VISION)
        assert remaining == {0: 0.5 * _GB}

    def test_merge_charges_the_growth_beyond_the_old_slot(self) -> None:
        group = self._group()
        group.own[WorkerRole.RERANK] = {0: 4.0 * _GB}
        remaining = {0: 2.0 * _GB}
        group.merge(remaining)
        assert group.classes == (_CHAT_RERANK, _VISION)
        assert remaining == {0: 1.0 * _GB}

    def test_a_tight_member_joins_no_class(self) -> None:
        group = self._group(tight=frozenset({WorkerRole.RERANK}))
        group.merge({0: 50.0 * _GB})
        assert group.classes == (_CHAT, _RERANK, _VISION)


class TestSharedMemoryCoTenancy:
    """The unified-memory path reaches the same verdict as the discrete-GPU path."""

    def test_chat_giant_co_tenants_with_vision_in_shared_memory(self) -> None:
        models = [
            ModelPlacementInput(WorkerRole.CHAT, 18 * _GB),
            ModelPlacementInput(WorkerRole.EMBED, 1 * _GB),
            ModelPlacementInput(WorkerRole.RERANK, 1 * _GB),
            ModelPlacementInput(WorkerRole.VISION, 4 * _GB),
        ]
        plan = plan_placement(models, [], estimate_peak=_never, unified_budget=22 * _GB)

        assert plan.unplaceable_roles == ()
        assert plan.co_tenants == frozenset({WorkerRole.CHAT, WorkerRole.VISION})

    def test_shared_swap_group_is_charged_at_its_largest_member(self) -> None:
        # 6GB budget: a 5GB LLM reranker is refunded by a 2GB vision trigger. The
        # group must hold the reranker's 5GB slot, which forces the 3GB chat to join
        # the group as well instead of pinning persistently in VRAM the evicted
        # reranker needs to swap back into.
        models = [
            ModelPlacementInput(WorkerRole.EMBED, int(0.6 * _GB)),
            ModelPlacementInput(WorkerRole.RERANK, 5 * _GB),
            ModelPlacementInput(WorkerRole.VISION, 2 * _GB),
            ModelPlacementInput(WorkerRole.CHAT, 3 * _GB),
        ]
        plan = plan_placement(models, [], estimate_peak=_never, unified_budget=6 * _GB)

        assert plan.unplaceable_roles == ()
        assert plan.co_tenants == frozenset({WorkerRole.CHAT, WorkerRole.RERANK, WorkerRole.VISION})
        persistent = [i.role for i in plan.instances if i.role not in plan.co_tenants]
        assert persistent == [WorkerRole.EMBED]
        assert plan.swap_classes == (_CHAT, _RERANK, _VISION)

    def test_shared_memory_merges_chat_and_rerank_that_fit_the_vision_slot(self) -> None:
        models = [
            ModelPlacementInput(WorkerRole.CHAT, 3 * _GB),
            ModelPlacementInput(WorkerRole.EMBED, 1 * _GB),
            ModelPlacementInput(WorkerRole.RERANK, 1 * _GB),
            ModelPlacementInput(WorkerRole.VISION, 6 * _GB),
        ]
        plan = plan_placement(models, [], estimate_peak=_never, unified_budget=7 * _GB)

        assert plan.unplaceable_roles == ()
        assert plan.swap_classes == (_CHAT_RERANK, _VISION)

    def test_co_tenant_vision_keeps_one_server_in_shared_memory(self) -> None:
        # Vision takes one server in the pool; chat then needs vision's room, so the two
        # share a swap group and vision stays at its single instance.
        models = [
            ModelPlacementInput(WorkerRole.CHAT, 21 * _GB),
            ModelPlacementInput(WorkerRole.VISION, 2 * _GB, replicas=3),
        ]
        plan = plan_placement(models, [], estimate_peak=_never, unified_budget=22 * _GB)

        visions = [i for i in plan.instances if i.role is WorkerRole.VISION]
        assert plan.co_tenants == frozenset({WorkerRole.CHAT, WorkerRole.VISION})
        assert [i.replica for i in visions] == [0]
        assert WorkerRole.CHAT in {i.role for i in plan.instances}


class TestUnsizableModelPlacement:
    def test_unsizable_split_falls_to_tight_single(self) -> None:
        # estimate_peak raising (the estimator cannot parse the model) must not
        # crash the plan: split options are skipped and the model places tight.
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        model = ModelPlacementInput(WorkerRole.CHAT, 40 * _GB)

        def boom(
            _role: WorkerRole, _ratio: tuple[int, ...], _cards: tuple[int, ...]
        ) -> tuple[int, ...]:
            raise ProviderError("unparseable", kind=ProviderErrorKind.SERVER)

        plan = plan_placement([model], [(0, 24 * _GB), (1, 24 * _GB)], estimate_peak=boom)
        assert len(plan.instances) == 1
        assert plan.tight_roles.keys() == {WorkerRole.CHAT}


class TestAnIntegratedGpuIsOnePoolNotAGpuToPackAgainst:
    """A unified host's device heap and its system RAM are the same memory.

    Bin-packing it per device reads one pool as several, and the GPU branch never
    refuses a role: one that fits nowhere is placed tight with a warning. So a
    role set too large for the machine was admitted, loaded, and swap-livelocked
    it, which is exactly what the shared-memory budget exists to prevent and what
    an empty device list already refused.
    """

    # The reported laptop: 15.32 GiB Tiger Lake, ~4.6 GiB already in use, so the
    # iGPU advertises the whole of RAM as its heap while ~9 GiB is really free.
    _IGPU = ((0, 15 * _GB),)
    _FREE_RAM = 9 * _GB

    def test_an_oversize_role_set_is_refused_not_placed_tight(self) -> None:
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.CHAT, 10 * _GB),
                ModelPlacementInput(WorkerRole.EMBED, 4 * _GB),
            ],
            self._IGPU,
            estimate_peak=_never,
            unified_budget=self._FREE_RAM,
        )

        assert WorkerRole.CHAT in plan.unplaceable_roles

    def test_what_fits_the_shared_pool_is_still_placed(self) -> None:
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.EMBED, 2 * _GB)],
            self._IGPU,
            estimate_peak=_never,
            unified_budget=self._FREE_RAM,
        )

        assert plan.unplaceable_roles == ()
        assert [i.role for i in plan.instances] == [WorkerRole.EMBED]

    def test_unified_roles_are_not_pinned_to_a_device(self) -> None:
        """One pool, one GPU: a pin says nothing and the shared path owns sizing."""
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.EMBED, 2 * _GB)],
            self._IGPU,
            estimate_peak=_never,
            unified_budget=self._FREE_RAM,
        )

        assert all(i.devices == () for i in plan.instances)

    def test_a_discrete_card_still_bin_packs_per_device(self) -> None:
        """The routing must key on the budget, not merely on a device being present."""
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.CHAT, 10 * _GB)],
            [(0, 24 * _GB)],
            estimate_peak=_never,
            unified_budget=None,
        )

        assert plan.instances == (InstancePlan(WorkerRole.CHAT, (0,)),)


class TestAFitMovedChatIsPlacedPastItsCard:
    """A chat whose engine fit moves layers off the card is placed, not refused, past the card."""

    SEVENTY_B = 44 * _GB

    @staticmethod
    def _chat(footprint: int, *, engine_fits: bool) -> ModelPlacementInput:
        return ModelPlacementInput(WorkerRole.CHAT, footprint, engine_fits=engine_fits)

    def test_a_70b_chat_on_one_24_gib_card_is_placed_when_the_engine_fit_moves_layers(self) -> None:
        plan = plan_placement(
            [self._chat(self.SEVENTY_B, engine_fits=True)],
            [(0, 24 * _GB)],
            estimate_peak=_never,
            refuse_oversize=True,
        )

        assert plan.unplaceable_roles == ()
        assert plan.instances == (InstancePlan(WorkerRole.CHAT, (0,)),)

    def test_the_same_chat_is_refused_when_no_engine_fit_moves_its_layers(self) -> None:
        plan = plan_placement(
            [self._chat(self.SEVENTY_B, engine_fits=False)],
            [(0, 24 * _GB)],
            estimate_peak=_never,
            refuse_oversize=True,
        )

        assert plan.unplaceable_roles == (WorkerRole.CHAT,)
        assert plan.instances == ()

    def test_the_chat_takes_the_card_with_the_most_room_left_after_the_embedder(self) -> None:
        models = [
            self._chat(self.SEVENTY_B, engine_fits=True),
            ModelPlacementInput(WorkerRole.EMBED, 10 * _GB),
        ]
        plan = plan_placement(
            models,
            [(0, 24 * _GB), (1, 16 * _GB)],
            estimate_peak=lambda _role, _ratio, _cards: (40 * _GB, 40 * _GB),
            refuse_oversize=True,
        )

        assert plan.unplaceable_roles == ()
        by_role = {inst.role: inst.devices for inst in plan.instances}
        assert by_role == {WorkerRole.EMBED: (0,), WorkerRole.CHAT: (1,)}

    # A 24 GiB card: the fit may fill 2.4 GiB past the packer's usable share, less its 1 GiB margin.
    FIT_ROOM_PAST_USABLE = 1.4 * _GB
    SLACK: ClassVar[dict[int, float]] = {0: 1.4 * _GB, 1: 1.4 * _GB}

    def test_a_chat_that_fits_a_card_is_charged_its_footprint_not_the_whole_card(self) -> None:
        remaining = {0: 20.0 * _GB, 1: 5.0 * _GB}
        placed = _place_spilling(self._chat(8 * _GB, engine_fits=True), remaining, self.SLACK)

        assert placed is not None
        assert placed.charges == {0: float(8 * _GB)}
        assert remaining == {0: 12.0 * _GB, 1: 5.0 * _GB}

    def test_a_chat_past_the_roomiest_card_is_charged_the_bytes_the_fit_places(self) -> None:
        remaining = {0: 6.0 * _GB, 1: 9.0 * _GB}
        placed = _place_spilling(
            self._chat(self.SEVENTY_B, engine_fits=True), remaining, self.SLACK
        )

        assert placed is not None
        assert placed.plan.devices == (1,)
        assert placed.charges == {1: pytest.approx(9.0 * _GB + self.FIT_ROOM_PAST_USABLE)}
        assert remaining == {0: 6.0 * _GB, 1: pytest.approx(-self.FIT_ROOM_PAST_USABLE)}

    def test_a_chat_between_the_usable_room_and_the_fit_room_is_charged_in_full(self) -> None:
        remaining = {0: 9.0 * _GB}
        placed = _place_spilling(self._chat(10 * _GB, engine_fits=True), remaining, self.SLACK)

        assert placed is not None
        assert placed.charges == {0: float(10 * _GB)}

    def test_a_small_card_charges_less_than_its_room_because_the_fit_keeps_its_margin(self) -> None:
        remaining = {0: 5.0 * _GB}
        placed = _place_spilling(
            self._chat(self.SEVENTY_B, engine_fits=True), remaining, {0: -0.2 * _GB}
        )

        assert placed is not None
        assert placed.charges == {0: pytest.approx(4.8 * _GB)}

    def test_a_card_the_fit_leaves_no_room_places_nothing(self) -> None:
        remaining = {0: -self.FIT_ROOM_PAST_USABLE}

        assert (
            _place_spilling(self._chat(self.SEVENTY_B, engine_fits=True), remaining, self.SLACK)
            is None
        )
        assert remaining == {0: -self.FIT_ROOM_PAST_USABLE}

    def test_a_spilled_chat_on_a_real_card_reports_no_negative_room(self) -> None:
        plan = plan_placement(
            [self._chat(22 * _GB, engine_fits=True)],
            [(0, 24 * _GB)],
            estimate_peak=_never,
            refuse_oversize=True,
        )

        assert plan.unplaceable_roles == ()
        assert plan.room_left == {0: 0.0}

    def test_a_spilled_chat_on_an_8_gib_card_leaves_the_room_the_fit_does_not_fill(self) -> None:
        # The fit fills 7 GiB of the 8 GiB card; the packer's share is 7.2 GiB.
        plan = plan_placement(
            [self._chat(self.SEVENTY_B, engine_fits=True)],
            [(0, 8 * _GB)],
            estimate_peak=_never,
            refuse_oversize=True,
        )

        assert plan.unplaceable_roles == ()
        assert plan.room_left == {0: pytest.approx(0.2 * _GB)}

    def test_the_non_refusing_plan_charges_the_tight_chat_what_the_fit_places(self) -> None:
        plan = plan_placement(
            [self._chat(self.SEVENTY_B, engine_fits=True)],
            [(0, 24 * _GB)],
            estimate_peak=_never,
        )

        assert plan.tight_roles == {WorkerRole.CHAT: pytest.approx(21 * _GB, abs=2)}

    def test_the_non_refusing_plan_charges_a_tight_chat_on_two_cards_the_fit_room_of_each(
        self,
    ) -> None:
        chat = self._chat(100 * _GB, engine_fits=True)
        plan = plan_placement(
            [chat],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=_even(chat),
        )

        assert plan.tight_roles == {WorkerRole.CHAT: pytest.approx(54 * _GB, abs=2)}

    def test_a_chat_the_fit_places_whole_is_placed_and_not_tight(self) -> None:
        plan = plan_placement(
            [self._chat(22 * _GB, engine_fits=True)],
            [(0, 24 * _GB)],
            estimate_peak=_never,
        )

        assert plan.instances == (InstancePlan(WorkerRole.CHAT, (0,)),)
        assert plan.tight_roles == {}

    def test_a_chat_the_fit_places_whole_shares_a_class_with_the_rerank_it_runs_with(self) -> None:
        # Rerank 4 and vision 6 share a swap group. The 10 GiB chat takes the group's
        # room, and the fit places all of it, so the merge joins it to rerank's class.
        swap = _SwapGroup()
        remaining = {0: 20.0 * _GB}
        swap.form(
            {WorkerRole.RERANK: {0: 4.0 * _GB}, WorkerRole.VISION: {0: 6.0 * _GB}},
            WorkerRole.VISION,
            remaining,
        )

        _placed, shortfall = _place_tight(
            self._chat(10 * _GB, engine_fits=True), remaining, {}, swap, {0: 1.4 * _GB}
        )
        swap.merge(remaining)

        assert shortfall is None
        assert WorkerRole.CHAT not in swap.tight
        assert swap.classes == (_CHAT_RERANK, _VISION)

    def test_a_whole_fit_chat_joins_the_rerank_class_from_a_plan(self) -> None:
        # Two cards under 10 GiB, where the 1 GiB fit margin tops the 10% headroom:
        # the fit places less than the packer's room, so a card keeps room after a
        # whole placement. Rerank and vision share card 0, vision fitting only once
        # rerank's charge is refunded, so the two form the swap group; the fit places
        # the 8 GiB chat whole, 7 GiB on card 0 and 1 GiB on card 1, and the merge
        # joins it to rerank's class.
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.RERANK, _GB // 10),
                ModelPlacementInput(WorkerRole.VISION, int(7.15 * _GB)),
                self._chat(8 * _GB, engine_fits=True),
            ],
            [(0, 8 * _GB), (1, int(6.5 * _GB))],
            estimate_peak=_no_split_fits,
        )

        assert plan.instances == (
            InstancePlan(WorkerRole.RERANK, (0,)),
            InstancePlan(WorkerRole.VISION, (0,)),
            InstancePlan(WorkerRole.CHAT, (0, 1)),
        )
        assert plan.tight_roles == {}
        assert plan.swap_classes == (_CHAT_RERANK, _VISION)

    def test_a_tight_fit_chat_stays_out_of_the_rerank_class_from_a_plan(self) -> None:
        # The same cards and swap group with a 14 GiB chat: the fit places 12.5 GiB
        # of it, short by 1.5 GiB, so the tight placement adds the chat to the
        # swap group's tight set and the merge leaves it its own class.
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.RERANK, _GB // 10),
                ModelPlacementInput(WorkerRole.VISION, int(7.15 * _GB)),
                self._chat(14 * _GB, engine_fits=True),
            ],
            [(0, 8 * _GB), (1, int(6.5 * _GB))],
            estimate_peak=_no_split_fits,
        )

        assert plan.instances[-1] == InstancePlan(WorkerRole.CHAT, (0, 1))
        assert plan.tight_roles == {WorkerRole.CHAT: ceil(14 * _GB - 12.5 * _GB)}
        assert plan.swap_classes == (_CHAT, _RERANK, _VISION)

    def test_the_same_chat_without_an_engine_fit_is_still_tight(self) -> None:
        plan = plan_placement(
            [self._chat(22 * _GB, engine_fits=False)],
            [(0, 24 * _GB)],
            estimate_peak=_never,
        )

        assert plan.tight_roles == {WorkerRole.CHAT: pytest.approx(0.4 * _GB, abs=2)}

    def test_a_tight_card_with_less_room_than_the_fit_margin_is_charged_nothing(self) -> None:
        # Card 1 has 0.5 GiB left and the fit keeps 1 GiB free there: it takes no layer.
        remaining = {0: 10.0 * _GB, 1: 0.5 * _GB}
        slack = {0: 1.4 * _GB, 1: -1.0 * _GB}
        placed, shortfall = _place_tight(
            self._chat(100 * _GB, engine_fits=True), remaining, {}, _SwapGroup(), slack
        )

        assert placed.charges == {0: pytest.approx(11.4 * _GB), 1: 0.0}
        assert remaining[1] == 0.5 * _GB
        assert shortfall == pytest.approx(88.6 * _GB, abs=2)

    def test_the_fit_fills_cards_in_turn_and_carries_the_rest_to_the_next(self) -> None:
        # 30 GiB over two 24 GiB cards: the first takes 24, the second takes the 6 left.
        charges = _fit_charges(30 * _GB, (0, 1), {0: 24.0 * _GB, 1: 24.0 * _GB}, {0: 0.0, 1: 0.0})

        assert charges == {0: 24.0 * _GB, 1: 6.0 * _GB}

    def test_a_fit_placed_tight_chat_leaves_the_rest_of_its_card_unclaimed(self) -> None:
        remaining = {0: 12.0 * _GB}
        placed, shortfall = _place_tight(
            self._chat(10 * _GB, engine_fits=True), remaining, {}, _SwapGroup(), {0: 1.4 * _GB}
        )

        assert placed.charges == {0: 10.0 * _GB}
        assert remaining == {0: 2.0 * _GB}
        assert shortfall is None

    def test_a_tight_chat_with_no_engine_fit_drains_every_card_it_takes(self) -> None:
        remaining = {0: 10.0 * _GB, 1: 5.0 * _GB}
        swap = _SwapGroup()
        placed, shortfall = _place_tight(
            self._chat(24 * _GB, engine_fits=False), remaining, {}, swap, {0: 0.0, 1: 0.0}
        )

        assert placed.charges == {0: 10.0 * _GB, 1: 5.0 * _GB}
        assert remaining == {0: 0.0, 1: 0.0}
        assert shortfall == 9 * _GB
        assert swap.tight == {WorkerRole.CHAT}

    def test_a_short_fit_chat_is_tight_and_leaves_the_swap_classes(self) -> None:
        swap = _SwapGroup()
        _placed, shortfall = _place_tight(
            self._chat(100 * _GB, engine_fits=True), {0: 10.0 * _GB}, {}, swap, {0: 1.4 * _GB}
        )

        assert shortfall == pytest.approx(88.6 * _GB, abs=2)
        assert swap.tight == {WorkerRole.CHAT}

    @pytest.mark.parametrize(
        ("missing_bytes", "shortfall"),
        [(1.0, None), (2.0, 2)],
    )
    def test_a_fit_chat_one_byte_short_is_whole_and_two_bytes_short_is_tight(
        self, missing_bytes: float, shortfall: int | None
    ) -> None:
        # The fit places the footprint less *missing_bytes*; one byte is the rounding slack.
        slack = {0: 1.0 * _GB - missing_bytes}
        _placed, got = _place_tight(
            self._chat(10 * _GB, engine_fits=True), {0: 9.0 * _GB}, {}, _SwapGroup(), slack
        )

        assert got == shortfall

    def test_a_spill_of_a_fraction_of_a_byte_is_still_placed(self) -> None:
        remaining = {0: 10.0 * _GB}
        placed = _place_spilling(
            self._chat(5 * _GB, engine_fits=True), remaining, {0: 0.5 - 10.0 * _GB}
        )

        assert placed is not None
        assert placed.charges == {0: 0.5}
        assert remaining == {0: 10.0 * _GB - 0.5}


class TestTheRefusingPackerReportsTheRoomItLeft:
    """``room_left`` is each card's usable bytes after the packer charged every placed role."""

    USABLE = 0.9

    def test_a_spilled_chat_leaves_no_room_on_its_card(self) -> None:
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.CHAT, 44 * _GB, engine_fits=True),
                ModelPlacementInput(WorkerRole.EMBED, 10 * _GB),
                ModelPlacementInput(WorkerRole.VISION, 15 * _GB),
            ],
            [(0, 24 * _GB)],
            estimate_peak=_never,
            refuse_oversize=True,
        )

        assert plan.unplaceable_roles == (WorkerRole.VISION,)
        assert plan.room_left == {0: 0.0}

    def test_roles_on_one_card_are_charged_their_sum(self) -> None:
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.CHAT, 40 * _GB),
                ModelPlacementInput(WorkerRole.EMBED, 5 * _GB),
                ModelPlacementInput(WorkerRole.VISION, 3 * _GB),
            ],
            [(0, 24 * _GB)],
            estimate_peak=_never,
            refuse_oversize=True,
        )

        assert plan.unplaceable_roles == (WorkerRole.CHAT,)
        assert plan.room_left == {0: pytest.approx(24 * _GB * self.USABLE - 8 * _GB)}

    def test_every_replica_of_a_role_is_charged(self) -> None:
        plan = plan_placement(
            [
                ModelPlacementInput(WorkerRole.CHAT, 60 * _GB),
                ModelPlacementInput(WorkerRole.EMBED, 5 * _GB, replicas=2),
            ],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=lambda _role, ratio, _cards: tuple(60 * _GB for _ in ratio),
            refuse_oversize=True,
        )

        assert plan.unplaceable_roles == (WorkerRole.CHAT,)
        assert sorted(inst.devices for inst in plan.instances) == [(0,), (1,)]
        assert plan.room_left == {
            0: pytest.approx(24 * _GB * self.USABLE - 5 * _GB),
            1: pytest.approx(24 * _GB * self.USABLE - 5 * _GB),
        }

    def test_a_split_role_is_charged_its_share_on_each_card(self) -> None:
        chat = ModelPlacementInput(WorkerRole.CHAT, 30 * _GB)
        plan = plan_placement(
            [chat],
            [(0, 24 * _GB), (1, 24 * _GB)],
            estimate_peak=_fits_any_count(chat),
            refuse_oversize=True,
        )

        assert plan.unplaceable_roles == ()
        assert plan.room_left == {
            0: pytest.approx(24 * _GB * self.USABLE - 15 * _GB),
            1: pytest.approx(24 * _GB * self.USABLE - 15 * _GB),
        }

    def test_the_packer_that_never_refuses_reports_its_room_too(self) -> None:
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.EMBED, 10 * _GB)],
            [(0, 24 * _GB)],
            estimate_peak=_never,
        )

        assert plan.room_left == {0: pytest.approx(24 * _GB * self.USABLE - 10 * _GB)}


@pytest.mark.parametrize(
    ("usable", "role", "footprint", "engine_fits", "tight", "bound"),
    [
        # Past half of 24 GiB, within the 23 GiB that the default leaves the engine.
        (0.5, WorkerRole.CHAT, 20 * _GB, True, True, True),
        # Past the card at any share.
        (0.5, WorkerRole.CHAT, 30 * _GB, True, True, False),
        (0.9, WorkerRole.CHAT, 30 * _GB, True, True, False),
        # A role that the engine does not fit is bounded by the usable share itself.
        (0.5, WorkerRole.VISION, 18 * _GB, False, True, True),
        (0.5, WorkerRole.VISION, 30 * _GB, False, True, False),
        (0.5, WorkerRole.CHAT, 10 * _GB, True, False, False),
    ],
)
def test_a_tight_role_is_share_bound_where_the_default_share_would_hold_it(
    monkeypatch: pytest.MonkeyPatch,
    usable: float,
    role: WorkerRole,
    footprint: int,
    engine_fits: bool,
    tight: bool,
    bound: bool,
) -> None:
    monkeypatch.setattr(cfg, "usable_vram_fraction", usable)

    plan = plan_placement(
        [ModelPlacementInput(role, footprint, engine_fits=engine_fits)],
        [(0, 24 * _GB)],
        estimate_peak=lambda *_a: (footprint,),
    )

    assert (role in plan.tight_roles) is tight
    assert plan.share_bound == (frozenset({role}) if bound else frozenset())


def test_the_default_share_plan_differs_from_the_first_in_the_share_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cfg, "usable_vram_fraction", 0.5)
    second: list = []
    plan = placement_mod.plan_placement

    def _spy(models, devices, **kwargs):
        second.append((models, devices, kwargs, active_config().usable_vram_fraction))
        return plan(models, devices, **kwargs)

    monkeypatch.setattr(placement_mod, "plan_placement", _spy)
    models = [ModelPlacementInput(WorkerRole.CHAT, 20 * _GB, engine_fits=True)]
    devices = [(0, 24 * _GB)]
    peak = lambda *_a: (20 * _GB,)  # noqa: E731
    fitter = lambda *_a, **_k: 4096  # noqa: E731
    basis = {0: 24 * _GB}

    plan(
        models,
        devices,
        estimate_peak=peak,
        chat_ctx_fit=fitter,
        chat_ctx_target=2048,
        budget_basis=basis,
    )

    ((got_models, got_devices, kwargs, share),) = second
    assert (got_models, got_devices, share) == (models, devices, 0.9)
    assert kwargs == {
        "estimate_peak": peak,
        "chat_ctx_fit": fitter,
        "chat_ctx_target": 2048,
        "budget_basis": basis,
    }
