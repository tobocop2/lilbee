import pytest

from lilbee.providers.fleet.placement import (
    InstancePlan,
    ModelPlacementInput,
    placement_from_spec,
    plan_placement,
)
from lilbee.providers.fleet.placement_spec import (
    PlacementError,
    PlacementSpec,
    RolePlacement,
    TargetRefusedError,
)
from lilbee.providers.roles import RoleTarget, WorkerRole

GIB = 1024**3


def _peak(per_device_gib):
    # estimate_peak(role, ratio, cards) -> per-device byte vector aligned to ratio length.
    def estimate(role, ratio, _cards):
        return tuple(per_device_gib[role][i] * GIB for i in range(len(ratio)))

    return estimate


def test_builds_plans_from_spec():
    spec = PlacementSpec(
        {
            WorkerRole.CHAT: RolePlacement(devices=(0, 1), tensor_split=(1, 1)),
            WorkerRole.EMBED: RolePlacement(devices=(2,)),
        }
    )
    est = _peak({WorkerRole.CHAT: [30, 30], WorkerRole.EMBED: [4]})
    placement = placement_from_spec(
        spec,
        (WorkerRole.CHAT, WorkerRole.EMBED),
        {0: 80 * GIB, 1: 80 * GIB, 2: 80 * GIB},
        estimate_peak=est,
    )
    assert placement.unplaceable_roles == ()
    assert (
        InstancePlan(role=WorkerRole.CHAT, devices=(0, 1), tensor_split=(1, 1))
        in placement.instances
    )
    assert InstancePlan(role=WorkerRole.EMBED, devices=(2,)) in placement.instances


def test_errors_when_active_role_missing_from_spec():
    spec = PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(0,))})
    with pytest.raises(
        PlacementError,
        match=(
            r"embed has a model but the placement has no entry for it\. "
            r"Add an entry for embed with devices or a target, or clear the placement\."
        ),
    ):
        placement_from_spec(
            spec,
            (WorkerRole.CHAT, WorkerRole.EMBED),
            {0: 80 * GIB},
            estimate_peak=_peak({WorkerRole.CHAT: [4]}),
        )


def test_a_spec_off_the_cards_refuses_the_missing_role_alone():
    spec = PlacementSpec(
        {
            WorkerRole.CHAT: RolePlacement(devices=(0,)),
            WorkerRole.RERANK: RolePlacement(devices=(), target=RoleTarget.CPU),
        }
    )
    with pytest.raises(TargetRefusedError) as caught:
        placement_from_spec(
            spec,
            (WorkerRole.CHAT, WorkerRole.EMBED),
            {0: 80 * GIB},
            estimate_peak=_peak({WorkerRole.CHAT: [4]}),
        )
    assert list(caught.value.reasons) == [WorkerRole.EMBED]


def test_a_spec_of_cards_leaves_the_missing_role_to_the_automatic_plan():
    spec = PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(0,))})
    with pytest.raises(PlacementError, match="embed has a model") as caught:
        placement_from_spec(
            spec,
            (WorkerRole.CHAT, WorkerRole.EMBED),
            {0: 80 * GIB},
            estimate_peak=_peak({WorkerRole.CHAT: [4]}),
        )
    assert not isinstance(caught.value, TargetRefusedError)


def test_errors_on_nonexistent_device():
    spec = PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(5,))})
    with pytest.raises(
        PlacementError, match=r"chat is pinned to device 5, but this machine lists only device 0\."
    ):
        placement_from_spec(
            spec, (WorkerRole.CHAT,), {0: 80 * GIB}, estimate_peak=_peak({WorkerRole.CHAT: [4]})
        )


def test_errors_as_placement_error_when_the_estimate_has_no_per_device_split():
    """An estimate that does not break down per device is a PlacementError, not a raw zip error.

    gguf-parser returns no ``vrams[]`` breakdown for some models, leaving the
    per-device vector empty. The auto planner already skips such a candidate; the
    manual path must refuse in the same currency, so a saved pin degrades to
    automatic placement instead of taking the fleet down.
    """
    spec = PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(0,))})
    with pytest.raises(PlacementError, match="chat is pinned to 1 device"):
        placement_from_spec(
            spec, (WorkerRole.CHAT,), {0: 80 * GIB}, estimate_peak=lambda role, ratio, _cards: ()
        )


def test_errors_when_does_not_fit_naming_card():
    spec = PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(0,))})
    est = _peak({WorkerRole.CHAT: [70]})
    with pytest.raises(
        PlacementError,
        match=r"chat .* device 0 .* 70.0 GiB .* 36.0 GiB usable .*40.0 GiB total",
    ):
        placement_from_spec(spec, (WorkerRole.CHAT,), {0: 40 * GIB}, estimate_peak=est)


def test_errors_when_two_roles_overbook_one_card():
    spec = PlacementSpec(
        {
            WorkerRole.CHAT: RolePlacement(devices=(0,)),
            WorkerRole.EMBED: RolePlacement(devices=(0,)),
        }
    )
    est = _peak({WorkerRole.CHAT: [50], WorkerRole.EMBED: [40]})
    with pytest.raises(PlacementError, match="device 0"):
        placement_from_spec(
            spec, (WorkerRole.CHAT, WorkerRole.EMBED), {0: 80 * GIB}, estimate_peak=est
        )


def _proportional_peak(totals_gib):
    # Like the real estimator: a role's total bytes split proportionally to ratio.
    def estimate(role, ratio, _cards):
        total = totals_gib[role] * GIB
        s = sum(ratio)
        return tuple(int(total * r / s) for r in ratio)

    return estimate


def test_derives_planner_style_split_when_spec_has_none():
    # bb-lt7: three 48 GiB cards with the embedder resident on card 0. An even
    # chat split (~36.7 GiB per card) overflows card 0 (43.2 usable minus 8.5
    # embed = 34.7), so the even-split validator rejects the exact layout the
    # auto planner serves. A remaining-proportional split shrinks card 0's
    # shard and the same layout fits.
    spec = PlacementSpec(
        {
            WorkerRole.EMBED: RolePlacement(devices=(0,)),
            WorkerRole.CHAT: RolePlacement(devices=(0, 1, 2)),
        }
    )
    est = _proportional_peak({WorkerRole.CHAT: 110, WorkerRole.EMBED: 8.5})
    placement = placement_from_spec(
        spec,
        (WorkerRole.EMBED, WorkerRole.CHAT),  # planning registers non-chat roles first
        {0: 48 * GIB, 1: 48 * GIB, 2: 48 * GIB},
        estimate_peak=est,
    )
    assert placement.unplaceable_roles == ()
    chat = next(i for i in placement.instances if i.role is WorkerRole.CHAT)
    assert len(chat.tensor_split) == 3
    assert chat.tensor_split[0] < chat.tensor_split[1]  # co-resident card takes the smaller shard


def test_explicit_tensor_split_still_wins():
    # A spec that names its own split is honored verbatim, even when uneven.
    spec = PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(0, 1), tensor_split=(3, 1))})
    est = _proportional_peak({WorkerRole.CHAT: 40})
    placement = placement_from_spec(
        spec, (WorkerRole.CHAT,), {0: 80 * GIB, 1: 80 * GIB}, estimate_peak=est
    )
    chat = next(i for i in placement.instances if i.role is WorkerRole.CHAT)
    assert chat.tensor_split == (3, 1)


def _recording_peak(seen):
    def fn(role, ratio, cards):
        seen.append(cards)
        return tuple(4 * GIB for _ in ratio)

    return fn


def test_a_spec_sizes_the_role_against_the_card_it_names():
    seen = []
    spec = PlacementSpec({WorkerRole.VISION: RolePlacement(devices=(1,))})
    placement_from_spec(
        spec,
        (WorkerRole.VISION,),
        {0: 10 * GIB, 1: 40 * GIB},
        estimate_peak=_recording_peak(seen),
    )
    assert seen == [(1,)]


def test_a_tensor_split_sizes_the_role_against_the_cards_it_spans():
    seen = []
    model = ModelPlacementInput(role=WorkerRole.VISION, est_vram_bytes=15 * GIB)
    placement = plan_placement(
        [model], [(0, 10 * GIB), (1, 10 * GIB)], estimate_peak=_recording_peak(seen)
    )
    assert placement.unplaceable_roles == ()
    assert seen
    assert all(sorted(cards) == [0, 1] for cards in seen)


def test_a_refusing_search_answers_a_repeated_question_once():
    calls = []

    def fn(role, ratio, cards):
        calls.append((role, ratio, cards))
        return tuple(12 * GIB for _ in ratio)

    model = ModelPlacementInput(role=WorkerRole.VISION, est_vram_bytes=15 * GIB)
    placed = plan_placement(
        [model], [(0, 10 * GIB), (1, 10 * GIB)], estimate_peak=fn, refuse_oversize=True
    )
    assert placed.unplaceable_roles == (WorkerRole.VISION,)
    assert calls
    assert all(sorted(cards) == [0, 1] for _, _, cards in calls)
    assert len(calls) == len(set(calls))
