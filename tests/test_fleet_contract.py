"""The bind contract: models + engine pin decide sharing; derived values do not."""

import pytest

from lilbee.providers.fleet.contract import (
    NO_SETTINGS,
    chat_ctx_covers,
    vision_slots_cover,
)
from lilbee.providers.fleet.contract import contract_matches as _contract_matches
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.swap_manager import SwapState
from lilbee.providers.roles import WorkerRole


def contract_matches(state: SwapState, wanted, pin: str) -> bool:
    """The models-and-pin contract, with no settings demanded."""
    return _contract_matches(state, wanted, pin, NO_SETTINGS)


def _launch(
    role: WorkerRole,
    model: str,
    *,
    ctx: int = 0,
    built_ctx_target: int = 0,
    slots: int = 1,
    built_slots_target: int = 0,
) -> InstanceLaunch:
    return InstanceLaunch(
        role=role,
        argv=["/bin/llama-server"],
        env_overrides={},
        model=model,
        ctx=ctx,
        built_ctx_target=built_ctx_target,
        slots=slots,
        built_slots_target=built_slots_target,
    )


def _state(*launches: InstanceLaunch, pin: str = "pin-a") -> SwapState:
    return SwapState(
        pid=1,
        pgid=None,
        proxy_port=4100,
        launches=tuple(launch.to_state() for launch in launches),
        engine_pin=pin,
    )


def test_same_models_and_pin_match() -> None:
    state = _state(_launch(WorkerRole.CHAT, "m-chat"), _launch(WorkerRole.EMBED, "m-embed"))
    wanted = [(WorkerRole.CHAT, "m-chat"), (WorkerRole.EMBED, "m-embed")]
    assert contract_matches(state, wanted, "pin-a") is True


def test_pin_mismatch_refuses() -> None:
    state = _state(_launch(WorkerRole.CHAT, "m-chat"), pin="pin-b")
    assert contract_matches(state, [(WorkerRole.CHAT, "m-chat")], "pin-a") is False


def test_model_mismatch_refuses() -> None:
    state = _state(_launch(WorkerRole.CHAT, "m-other"))
    assert contract_matches(state, [(WorkerRole.CHAT, "m-chat")], "pin-a") is False


def test_wanted_role_missing_from_engine_refuses() -> None:
    state = _state(_launch(WorkerRole.CHAT, "m-chat"))
    wanted = [(WorkerRole.CHAT, "m-chat"), (WorkerRole.EMBED, "m-embed")]
    assert contract_matches(state, wanted, "pin-a") is False


def test_engine_serving_extra_roles_still_matches() -> None:
    state = _state(_launch(WorkerRole.CHAT, "m-chat"), _launch(WorkerRole.EMBED, "m-embed"))
    assert contract_matches(state, [(WorkerRole.CHAT, "m-chat")], "pin-a") is True


def test_derived_ctx_difference_does_not_refuse() -> None:
    state = _state(_launch(WorkerRole.CHAT, "m-chat", ctx=8192))
    assert contract_matches(state, [(WorkerRole.CHAT, "m-chat")], "pin-a") is True


def test_undecodable_contract_refuses() -> None:
    state = SwapState(
        pid=1,
        pgid=None,
        proxy_port=4100,
        launches=({"junk": True},),
        engine_pin="pin-a",
    )
    assert contract_matches(state, [(WorkerRole.CHAT, "m-chat")], "pin-a") is False


def test_empty_engine_contract_refuses() -> None:
    state = _state(pin="pin-a")
    assert contract_matches(state, [(WorkerRole.CHAT, "m-chat")], "pin-a") is False


def test_chat_ctx_covers_adopts_a_larger_live_window() -> None:
    launches = [_launch(WorkerRole.CHAT, "m-chat", ctx=12288)]
    assert chat_ctx_covers(launches, 8192) is True


def test_chat_ctx_covers_accepts_an_equal_window() -> None:
    launches = [_launch(WorkerRole.CHAT, "m-chat", ctx=12288)]
    assert chat_ctx_covers(launches, 12288) is True


def test_chat_ctx_covers_refuses_a_window_smaller_than_the_demand() -> None:
    launches = [_launch(WorkerRole.CHAT, "m-chat", ctx=8192)]
    assert chat_ctx_covers(launches, 12288) is False


def test_chat_ctx_covers_accepts_with_no_demand() -> None:
    launches = [_launch(WorkerRole.CHAT, "m-chat", ctx=8192)]
    assert chat_ctx_covers(launches, 0) is True


def test_chat_ctx_covers_adopts_when_builder_aimed_at_least_as_high() -> None:
    """A window below the demand still covers when the builder's target reached
    it: the same planner already aimed that high and achieved this window, so
    a replace would rebuild the identical window in a loop (model ceiling or
    tight cards)."""
    launches = [_launch(WorkerRole.CHAT, "m-chat", ctx=16384, built_ctx_target=24576)]
    assert chat_ctx_covers(launches, 24576) is True


def test_chat_ctx_covers_refuses_when_builder_aimed_lower() -> None:
    """A builder that aimed lower than this demand may have left window on the
    table (the multi-GPU deflation case); refusing rebuilds at the higher
    target exactly once, and the new record then covers."""
    launches = [_launch(WorkerRole.CHAT, "m-chat", ctx=16384, built_ctx_target=16384)]
    assert chat_ctx_covers(launches, 65536) is False


def test_chat_ctx_covers_refuses_pre_field_records_below_demand() -> None:
    """Old records without built_ctx_target keep the plain window rule: one
    rebuild after upgrade records the target and converges."""
    launches = [_launch(WorkerRole.CHAT, "m-chat", ctx=16384)]
    assert chat_ctx_covers(launches, 24576) is False


def test_chat_ctx_covers_accepts_an_unrecorded_live_window() -> None:
    # A record from before ctx was persisted carries 0; adopt, never restart.
    launches = [_launch(WorkerRole.CHAT, "m-chat", ctx=0)]
    assert chat_ctx_covers(launches, 12288) is True


def test_chat_ctx_covers_ignores_non_chat_launches() -> None:
    launches = [_launch(WorkerRole.EMBED, "m-embed", ctx=512)]
    assert chat_ctx_covers(launches, 12288) is True


def test_empty_wanted_binds_a_pin_equal_nonempty_engine() -> None:
    # provider._bind_all_in_dir calls contract_matches(state, (), pin) as "is this a
    # pin-equal, decodable, non-empty engine we could bind?". The vacuous all() over
    # empty wanted must stay gated on the pin, decodability, and non-empty-served
    # checks, so an early-return-True refactor for empty wanted would fail here.
    state = _state(_launch(WorkerRole.CHAT, "m-chat"))
    assert contract_matches(state, (), "pin-a") is True
    assert contract_matches(state, (), "pin-b") is False  # pin still gates
    assert contract_matches(_state(pin="pin-a"), (), "pin-a") is False  # empty served refused


@pytest.mark.parametrize(
    ("slots", "built_slots_target", "demanded", "expected"),
    [
        pytest.param(4, 4, 2, True, id="larger-live-count"),
        pytest.param(4, 4, 4, True, id="equal-live-count"),
        pytest.param(4, 4, 8, False, id="ceiling-below-demand"),
        pytest.param(2, 8, 8, True, id="memory-capped-fit-under-a-covering-ceiling"),
        pytest.param(2, 0, 8, False, id="pre-field-record-below-demand"),
        pytest.param(2, 0, 0, True, id="no-demand"),
    ],
)
def test_vision_slots_cover(
    slots: int, built_slots_target: int, demanded: int, expected: bool
) -> None:
    launches = [
        _launch(WorkerRole.VISION, "m-vision", slots=slots, built_slots_target=built_slots_target)
    ]
    assert vision_slots_cover(launches, demanded) is expected


def test_vision_slots_cover_ignores_non_vision_launches() -> None:
    launches = [_launch(WorkerRole.CHAT, "m-chat", slots=1)]
    assert vision_slots_cover(launches, 8) is True


def test_built_slots_target_round_trips_through_the_state_file() -> None:
    launch = _launch(WorkerRole.VISION, "m-vision", slots=2, built_slots_target=8)
    assert InstanceLaunch.from_state(launch.to_state()).built_slots_target == 8
    legacy = launch.to_state()
    del legacy["built_slots_target"]
    assert InstanceLaunch.from_state(legacy).built_slots_target == 0


def test_share_bound_round_trips_through_the_state_file() -> None:
    launch = _launch(WorkerRole.CHAT, "m-chat", slots=1)
    launch.share_bound = True
    assert InstanceLaunch.from_state(launch.to_state()).share_bound is True
    legacy = launch.to_state()
    del legacy["share_bound"]
    assert InstanceLaunch.from_state(legacy).share_bound is False


def test_the_card_reading_round_trips_through_the_state_file() -> None:
    launch = _launch(WorkerRole.CHAT, "m-chat", slots=1)
    launch.card_free_bytes = 3 << 30
    assert InstanceLaunch.from_state(launch.to_state()).card_free_bytes == 3 << 30
    legacy = launch.to_state()
    del legacy["card_free_bytes"]
    assert InstanceLaunch.from_state(legacy).card_free_bytes == 0


def test_est_host_bytes_round_trips_through_the_state_file() -> None:
    launch = _launch(WorkerRole.CHAT, "m-chat", slots=1)
    launch.est_host_bytes = 3 << 30
    assert InstanceLaunch.from_state(launch.to_state()).est_host_bytes == 3 << 30
    legacy = launch.to_state()
    del legacy["est_host_bytes"]
    assert InstanceLaunch.from_state(legacy).est_host_bytes == 0


def test_server_binary_round_trips_through_the_state_file() -> None:
    launch = _launch(WorkerRole.CHAT, "m-chat", slots=1)
    launch.argv = ["/usr/bin/env", "X=1", "/b/llama-server"]
    launch.server_binary = "/b/llama-server"
    assert InstanceLaunch.from_state(launch.to_state()).server_binary == "/b/llama-server"
    legacy = launch.to_state()
    del legacy["server_binary"]
    assert InstanceLaunch.from_state(legacy).server_binary == ""


def test_swap_class_round_trips_through_the_state_file() -> None:
    launch = _launch(WorkerRole.CHAT, "m-chat", slots=1)
    launch.swap_class = "1"
    assert InstanceLaunch.from_state(launch.to_state()).swap_class == "1"
    legacy = launch.to_state()
    del legacy["swap_class"]
    assert InstanceLaunch.from_state(legacy).swap_class == ""


def test_swap_extras_and_settings_round_trip_through_the_state_file() -> None:
    launch = _launch(WorkerRole.CHAT, "m-chat", slots=1)
    launch.swap_extras = {"ttl": 30}
    launch.settings = "--flash-attn on"
    restored = InstanceLaunch.from_state(launch.to_state())
    assert dict(restored.swap_extras) == {"ttl": 30}
    assert restored.settings == "--flash-attn on"
    legacy = launch.to_state()
    del legacy["swap_extras"]
    assert dict(InstanceLaunch.from_state(legacy).swap_extras) == {}
