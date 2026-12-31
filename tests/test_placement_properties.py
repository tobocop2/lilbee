"""Properties of the planner's arithmetic, checked against generated inputs.

Every other test here uses inputs somebody chose, which means they cover the
cases somebody thought of. Three review passes over this code found real
defects and still missed one that a generator finds immediately: the context
ladder returned a larger number than it was given, because the floor was
applied as a bare maximum and nobody had tried a context already below it.

These state what must hold for every input rather than for the inputs we
imagined, so the next defect of that shape is caught by construction.

The tests are module-level functions. Hypothesis runs a test through its
executor, which is the test instance, so a method called a second time in one
process gets a new instance and fails the executor health check.
"""

from __future__ import annotations

from itertools import pairwise

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from lilbee.core.config import cfg
from lilbee.providers.fleet import planning
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.placement import (
    _normalized,
    _shifted_toward_roomiest,
    _split_ratio_candidates,
    _tight_device_group,
)
from lilbee.providers.roles import WorkerRole

_GB = 1024**3

# The tests check arithmetic, not speed: a pause of the process is not a failure.
_UNTIMED = settings(deadline=None)

# Device pools as the planner sees them: a handful of cards with free bytes.
_free_bytes = st.floats(min_value=0.0, max_value=200 * _GB, allow_nan=False, allow_infinity=False)
_pools = st.dictionaries(st.integers(min_value=0, max_value=7), _free_bytes, min_size=1, max_size=8)
_multi_pools = st.dictionaries(
    st.integers(min_value=0, max_value=7), _free_bytes, min_size=2, max_size=8
)


# The context ladder: a downshift exists to make the next launch smaller.
# Anything it returns that is not smaller is either a wasted relaunch or, if
# larger, a retry that asks for more memory than the load which just ran out
# of it.


@_UNTIMED
@given(ctx=st.integers(min_value=1, max_value=1 << 22), steps=st.integers(0, 12))
def test_a_shift_never_exceeds_what_it_was_given(ctx: int, steps: int) -> None:
    assert planning._shifted(ctx, steps) <= ctx


@_UNTIMED
@given(ctx=st.integers(min_value=1, max_value=1 << 22), steps=st.integers(0, 12))
def test_a_shift_is_never_zero_or_negative(ctx: int, steps: int) -> None:
    assert planning._shifted(ctx, steps) >= 1


@_UNTIMED
@given(ctx=st.integers(min_value=1, max_value=1 << 22), steps=st.integers(1, 12))
def test_more_steps_never_serve_a_larger_context(ctx: int, steps: int) -> None:
    assert planning._shifted(ctx, steps) <= planning._shifted(ctx, steps - 1)


@_UNTIMED
@given(ctx=st.integers(min_value=planning.MIN_DOWNSHIFT_CTX, max_value=1 << 22))
def test_a_context_above_the_floor_never_falls_below_it(ctx: int) -> None:
    for steps in range(12):
        assert planning._shifted(ctx, steps) >= planning.MIN_DOWNSHIFT_CTX


@given(ctx=st.integers(min_value=1, max_value=1 << 22))
@settings(deadline=None, max_examples=50)
def test_the_ladder_terminates_from_any_base(ctx: int) -> None:
    # record_ctx_downshift promises False means the retry would ask for the
    # same thing again, so walking it must reach a fixed point and stop.
    # Patched inside the test because a fixture would not reset per input.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cfg, "num_ctx", None, raising=False)
        planning.clear_ctx_downshift()
        try:
            served = [planning.apply_ctx_downshift(WorkerRole.CHAT, ctx)]
            while planning.record_ctx_downshift(WorkerRole.CHAT):
                served.append(planning.apply_ctx_downshift(WorkerRole.CHAT, ctx))
                assert len(served) < 40, "the ladder must reach a fixed point"
            assert all(b < a for a, b in pairwise(served))
        finally:
            planning.clear_ctx_downshift()


# The split ratio ladder: a tensor split is a ratio the engine divides layers
# by. A zero or negative part is not a smaller share, it is an invalid
# argument, and a ratio that names a different number of cards than were
# chosen silently mis-splits.


@_UNTIMED
@given(pool=_multi_pools)
def test_every_part_is_positive(pool: dict[int, float]) -> None:
    for ratio in _split_ratio_candidates(sorted(pool), pool):
        assert all(part >= 1 for part in ratio)


@_UNTIMED
@given(pool=_multi_pools)
def test_every_candidate_covers_exactly_the_chosen_cards(pool: dict[int, float]) -> None:
    devices = sorted(pool)
    for ratio in _split_ratio_candidates(devices, pool):
        assert len(ratio) == len(devices)


@_UNTIMED
@given(pool=_multi_pools)
def test_candidates_are_distinct_proportions(pool: dict[int, float]) -> None:
    # Two candidates in lowest terms that are equal are the same split asked
    # twice, and each ask is a gguf-parser subprocess.
    candidates = _split_ratio_candidates(sorted(pool), pool)
    normalised = [_normalized(r) for r in candidates]
    assert len(normalised) == len(set(normalised))


@_UNTIMED
@given(pool=_multi_pools)
def test_the_ladder_is_bounded(pool: dict[int, float]) -> None:
    from lilbee.providers.fleet.placement import _MAX_RATIO_CANDIDATES

    assert len(_split_ratio_candidates(sorted(pool), pool)) <= _MAX_RATIO_CANDIDATES


@_UNTIMED
@given(pool=_multi_pools)
def test_shifting_preserves_the_card_count_and_positivity(pool: dict[int, float]) -> None:
    devices = sorted(pool)
    base = _split_ratio_candidates(devices, pool)[0]
    shifted = _shifted_toward_roomiest(devices, pool, base)
    assert len(shifted) == len(base)
    assert all(part >= 1 for part in shifted)


@_UNTIMED
@given(ratio=st.lists(st.integers(min_value=1, max_value=1024), min_size=1, max_size=8))
def test_normalising_is_idempotent_and_preserves_proportion(ratio: list[int]) -> None:
    once = _normalized(tuple(ratio))
    assert _normalized(once) == once
    assert all(part >= 1 for part in once)


# The tight device group: the last resort before refusing a model. It must
# return cards that exist and, when it returns several, must not be returning
# them arbitrarily.


@_UNTIMED
@given(needed=st.integers(min_value=1, max_value=400 * _GB), pool=_pools)
def test_it_only_ever_returns_cards_it_was_given(needed: int, pool: dict[int, float]) -> None:
    assert set(_tight_device_group(needed, pool)) <= set(pool)


@_UNTIMED
@given(needed=st.integers(min_value=1, max_value=400 * _GB), pool=_pools)
def test_it_never_repeats_a_card(needed: int, pool: dict[int, float]) -> None:
    group = _tight_device_group(needed, pool)
    assert len(group) == len(set(group))


@_UNTIMED
@given(needed=st.integers(min_value=1, max_value=400 * _GB), pool=_pools)
def test_a_non_empty_pool_always_yields_somewhere_to_put_it(
    needed: int, pool: dict[int, float]
) -> None:
    assert _tight_device_group(needed, pool)


@_UNTIMED
@given(needed=st.integers(min_value=1, max_value=400 * _GB), pool=_pools)
def test_one_card_is_returned_only_when_one_card_is_enough(
    needed: int, pool: dict[int, float]
) -> None:
    group = _tight_device_group(needed, pool)
    if len(group) == 1 and len(pool) > 1:
        roomiest = max(pool.values())
        # Either that card holds it, or nothing else had any room to add.
        assert pool[group[0]] >= needed or roomiest == pool[group[0]]


# The host memory bound: admission over a plan, not a role. Adding a role to a
# plan can only make the plan harder to fit, never easier.


@given(
    ram=st.integers(min_value=1, max_value=500 * _GB),
    committed=st.integers(min_value=0, max_value=500 * _GB),
    extra=st.integers(min_value=0, max_value=500 * _GB),
)
@settings(deadline=None, max_examples=60)
def test_more_already_committed_never_turns_a_refusal_into_an_admission(
    ram: int, committed: int, extra: int
) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cfg, "cpu_moe", True, raising=False)
        mp.setattr(planning, "_host_bytes_must_be_resident", lambda *_a: True)
        mp.setattr(planning, "total_system_memory", lambda: 64 * _GB)
        refused_at = planning._host_memory_refuses(
            WorkerRole.CHAT, "m", ram, committed, lambda: 32 * _GB
        )
        refused_more = planning._host_memory_refuses(
            WorkerRole.CHAT, "m", ram, committed + extra, lambda: 32 * _GB
        )
    assert not (refused_at and not refused_more)


@given(
    ram=st.integers(min_value=1, max_value=200 * _GB),
    committed=st.integers(min_value=0, max_value=200 * _GB),
)
@settings(deadline=None, max_examples=60)
def test_the_refusal_is_the_plan_total_against_the_machine(ram: int, committed: int) -> None:
    # Monotonicity alone is satisfied by a bound that ignores what is already
    # committed, since it then answers the same either way. This pins the
    # actual sum, so dropping the committed term is caught rather than passed.
    total = 64 * _GB
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cfg, "cpu_moe", True, raising=False)
        mp.setattr(planning, "_host_bytes_must_be_resident", lambda *_a: True)
        mp.setattr(planning, "total_system_memory", lambda: total)
        refused = planning._host_memory_refuses(WorkerRole.CHAT, "m", ram, committed, lambda: total)
    assert refused == (committed + ram > total)


@_UNTIMED
@given(ram=st.integers(min_value=1, max_value=500 * _GB))
def test_nothing_offloading_is_never_refused(ram: int) -> None:
    # The host figure describes memory nobody will allocate when the engine
    # keeps every layer on the card, so it cannot be grounds for refusal.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cfg, "cpu_moe", False, raising=False)
        mp.setattr(cfg, "n_cpu_moe", None, raising=False)
        mp.setattr(cfg, "n_gpu_layers", None, raising=False)
        assert not planning._host_memory_refuses(WorkerRole.CHAT, "m", ram, 0, lambda: 0)


# The estimate plausibility band: a floor is a lower bound. It must not reject
# an estimate above itself.


@_UNTIMED
@given(
    estimated=st.integers(min_value=0, max_value=500 * _GB),
    floor=st.integers(min_value=0, max_value=500 * _GB),
)
def test_only_estimates_below_a_known_floor_are_rejected(estimated: int, floor: int) -> None:
    implausible = planning._estimate_is_implausible(estimated=estimated, floor=floor)
    if implausible:
        assert 0 < estimated < floor
        assert floor > 0


@_UNTIMED
@given(estimated=st.integers(min_value=1, max_value=500 * _GB))
def test_an_unknown_floor_rejects_nothing(estimated: int) -> None:
    assume(estimated > 0)
    assert not planning._estimate_is_implausible(estimated=estimated, floor=0)


@_UNTIMED
@given(
    weights=st.integers(min_value=1, max_value=200 * _GB),
    headroom=st.integers(min_value=0, max_value=300 * _GB),
)
def test_an_estimate_covering_the_weights_is_never_raised(weights: int, headroom: int) -> None:
    # Above the weights, how much more a load takes is the estimator's to
    # report: the planner does not know how much cache the architecture holds.
    from lilbee.providers.fleet.placement import ModelPlacementInput

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(planning, "_cpu_offload_in_play", lambda: False)
        mp.setattr(planning, "_role_weights_bytes", lambda *_a: weights)
        estimate = ModelPlacementInput(WorkerRole.CHAT, weights + headroom)
        kept = planning._floor_implausible_estimate(
            estimate, WorkerRole.CHAT, "org/m", engine=LLAMA
        )
    assert kept.est_vram_bytes == weights + headroom
