"""A setting write leaves every running group bindable by a new process on the new config.

The plan, the launch diff, the contract and the bind ladder are real. Only the process and
the health probe are fake.
"""

from __future__ import annotations

import dataclasses
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lilbee.app.settings import _reload_changed_roles
from lilbee.core.config import cfg
from lilbee.core.config.enums import KvCacheType
from lilbee.providers import engine_params
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import planning as planning_mod
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.binary import engine_pin
from lilbee.providers.fleet.contract import contract_matches
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines import llama as llama_mod
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.provider import FleetProvider, _launches_by_group
from lilbee.providers.fleet.swap_manager import SwapState
from lilbee.providers.roles import RerankMode, WorkerRole
from tests._fleet_engines import engines_for_all_roles
from tests.test_fleet_provider import _connection_error, _fake_client, _FakeSwap
from tests.test_fleet_reload_plan import (
    _CHAT_REF,
    _NOTES_CHUNK_OVERLAP,
    _NOTES_CHUNK_SIZE,
    _apply_settings_write,
    _join_fleet_threads,
    real_planner,
)

__all__ = ["real_planner"]

_OTHER_CHAT_REF = "Qwen/Qwen3-1B-GGUF/Qwen3-1B-Q8_0.gguf"
_VISION_REF = "ggml-org/vision-GGUF/vision-Q4_K_M.gguf"
_States = dict[SwapGroup, SwapState]


def _record(states: _States, group: SwapGroup, launches: list[InstanceLaunch]) -> None:
    """Write the state a real start writes: the launches and the current engine pin."""
    states[group] = SwapState(
        pid=len(states) + 1,
        pgid=1,
        launches=tuple(launch.to_state() for launch in launches),
        engine_pin=engine_pin(),
    )


def _owner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[FleetProvider, _States]:
    """A provider that owns the fleet; each start records state as the real manager does."""
    states: _States = {}

    class _RecordingSwap(_FakeSwap):
        def __init__(self, group: SwapGroup) -> None:
            super().__init__()
            self._group = group

        def start(self, launches: list[InstanceLaunch], **kwargs: object) -> None:
            super().start(launches, **kwargs)
            _record(states, self._group, launches)

    monkeypatch.setattr(prov_mod, "SwapManager", lambda _dir, group: _RecordingSwap(group))
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _dir, **_kw: None)
    monkeypatch.setattr(prov_mod, "LlamaServerClient", lambda _e, _m, **_kw: _fake_client())
    provider = FleetProvider()
    monkeypatch.setattr(provider, "_preload_roles", lambda roles=None: None)
    monkeypatch.setattr(provider, "_reload_dir", lambda: tmp_path)
    with provider._lock:
        for group, launches in _launches_by_group(
            planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))
        ).items():
            provider._adopt_group(group, _FakeSwap(), list(launches))
            provider._group_dirs[group] = tmp_path
            _record(states, group, list(launches))
    return provider, states


def _new_process_ladder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, states: _States
) -> tuple[bool | None, FleetProvider]:
    """Run the real ladder as a new process on the current config, with live users present."""
    monkeypatch.setattr(prov_mod, "_healthy_states", lambda _dir, **_kw: dict(states))
    monkeypatch.setattr(prov_mod, "live_users_exist", lambda _dir, **_kw: True)
    monkeypatch.setattr(prov_mod, "_watch_bound_engine", lambda _dir: None)
    monkeypatch.setattr(prov_mod, "_can_build_engine", lambda _wanted, _engine: True)
    # The owner ran the reload, so it holds the dir and its shutdown at teardown stops
    # the engine as the last user. Only a stop during the ladder is a defect.
    stopped: list[Path] = []
    monkeypatch.setattr(prov_mod, "stop_engine", stopped.append)

    class _BindingSwap(_FakeSwap):
        def bind(self, _state: SwapState) -> bool:
            self.bound = True
            return True

    monkeypatch.setattr(prov_mod, "SwapManager", lambda _dir, _group: _BindingSwap())
    peer = FleetProvider()
    monkeypatch.setattr(peer, "_hold_membership", lambda _dir: None)
    monkeypatch.setattr(peer, "_plan_and_spawn", lambda _dir: pytest.fail("built a second fleet"))
    result = peer._acquire_in_dir(
        tmp_path,
        engine_pin(),
        prov_mod._placeable_demand(LLAMA, engines_for_all_roles(LLAMA), list(WorkerRole)),
        overflow_dir=tmp_path / "private",
        wait_until=time.monotonic() + prov_mod._OWNER_CATCH_UP_WAIT_S,
    )
    assert stopped == [], "stopped the fleet"
    return result, peer


def _assert_new_process_binds_all(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, states: _States
) -> None:
    result, peer = _new_process_ladder(monkeypatch, tmp_path, states)
    assert result is True
    assert set(peer._swaps) == set(states)
    assert all(swap.bound for swap in peer._swaps.values())


def test_a_new_process_binds_with_no_write(real_planner, monkeypatch, tmp_path: Path) -> None:
    _provider, states = _owner(monkeypatch, tmp_path)
    _assert_new_process_binds_all(monkeypatch, tmp_path, states)


def test_a_new_process_binds_after_a_chunk_size_write(
    real_planner, monkeypatch, tmp_path: Path
) -> None:
    provider, states = _owner(monkeypatch, tmp_path)
    kept_chat = states[SwapGroup.CHAT]
    moved_embed = states[SwapGroup.EMBED]
    cfg.chunk_size = _NOTES_CHUNK_SIZE
    _apply_settings_write(monkeypatch, provider, {"chunk_size"})
    assert states[SwapGroup.CHAT] is kept_chat
    assert states[SwapGroup.EMBED] is not moved_embed
    _assert_new_process_binds_all(monkeypatch, tmp_path, states)


def test_a_new_process_binds_after_a_profile_apply(
    real_planner, monkeypatch, tmp_path: Path
) -> None:
    provider, states = _owner(monkeypatch, tmp_path)
    kept_chat = states[SwapGroup.CHAT]
    cfg.chunk_size = _NOTES_CHUNK_SIZE
    cfg.chunk_overlap = _NOTES_CHUNK_OVERLAP
    cfg.ocr = "off"
    _apply_settings_write(monkeypatch, provider, {"chunk_size", "chunk_overlap", "ocr"})
    assert states[SwapGroup.CHAT] is kept_chat
    _assert_new_process_binds_all(monkeypatch, tmp_path, states)


def test_a_new_process_binds_after_a_model_role_write(
    real_planner, monkeypatch, tmp_path: Path
) -> None:
    resolve = engine_params.resolve_model_path
    chat_path = resolve(_CHAT_REF)
    monkeypatch.setattr(
        engine_params,
        "resolve_model_path",
        lambda ref: chat_path if ref == _OTHER_CHAT_REF else resolve(ref),
    )
    provider, states = _owner(monkeypatch, tmp_path)
    kept_embed = states[SwapGroup.EMBED]
    moved_chat = states[SwapGroup.CHAT]
    cfg.chat_model = _OTHER_CHAT_REF
    provider.reload_role(WorkerRole.CHAT, wait=True)
    _join_fleet_threads()
    assert states[SwapGroup.EMBED] is kept_embed
    assert states[SwapGroup.CHAT] is not moved_chat
    _assert_new_process_binds_all(monkeypatch, tmp_path, states)


@pytest.mark.parametrize(
    ("key", "value"),
    [("flash_attention", True), ("cpu_moe", True), ("reranker_type", "llm")],
)
def test_a_setting_no_launch_uses_keeps_every_group_and_the_bind(
    real_planner, monkeypatch, tmp_path: Path, key: str, value: object
) -> None:
    provider, states = _owner(monkeypatch, tmp_path)
    before = dict(states)
    monkeypatch.setattr(cfg, key, value)
    _apply_settings_write(monkeypatch, provider, {key})
    assert states == before
    _assert_new_process_binds_all(monkeypatch, tmp_path, states)


def test_a_setting_a_launch_uses_restarts_only_that_group(
    real_planner, monkeypatch, tmp_path: Path
) -> None:
    provider, states = _owner(monkeypatch, tmp_path)
    kept_embed = states[SwapGroup.EMBED]
    moved_chat = states[SwapGroup.CHAT]
    monkeypatch.setattr(cfg, "flash_attention", False)
    _apply_settings_write(monkeypatch, provider, {"flash_attention"})
    assert states[SwapGroup.EMBED] is kept_embed
    assert states[SwapGroup.CHAT] is not moved_chat
    _assert_new_process_binds_all(monkeypatch, tmp_path, states)


def test_a_peer_on_the_old_chunk_size_never_binds_the_moved_window(
    real_planner, monkeypatch, tmp_path: Path
) -> None:
    provider, states = _owner(monkeypatch, tmp_path)
    old_chunk_size = cfg.chunk_size
    cfg.chunk_size = _NOTES_CHUNK_SIZE
    _apply_settings_write(monkeypatch, provider, {"chunk_size"})
    cfg.chunk_size = old_chunk_size
    result, peer = _new_process_ladder(monkeypatch, tmp_path, states)
    assert result is None
    assert not peer._swaps


def test_a_new_build_never_binds_a_kept_group(real_planner, monkeypatch, tmp_path: Path) -> None:
    provider, states = _owner(monkeypatch, tmp_path)
    monkeypatch.setattr("lilbee.providers.fleet.binary.engine_build_id", lambda: "upgraded")
    cfg.chunk_size = _NOTES_CHUNK_SIZE
    _apply_settings_write(monkeypatch, provider, {"chunk_size"})
    result, _peer = _new_process_ladder(monkeypatch, tmp_path, states)
    assert result is None


def test_an_ocr_change_with_a_vision_model_stops_vision_and_keeps_the_rest_bindable(
    real_planner, monkeypatch, tmp_path: Path
) -> None:
    resolve = engine_params.resolve_model_path
    read = llama_mod.read_gguf_metadata
    vision_path = tmp_path / "vision.gguf"
    vision_path.write_bytes(b"weights")
    monkeypatch.setattr(
        engine_params,
        "resolve_model_path",
        lambda ref: vision_path if ref == _VISION_REF else resolve(ref),
    )
    monkeypatch.setattr(
        llama_mod,
        "read_gguf_metadata",
        lambda path: {"general.architecture": "clip"} if Path(path) == vision_path else read(path),
    )
    monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _ref: vision_path)
    monkeypatch.setattr(cfg, "vision_model", _VISION_REF)
    provider, states = _owner(monkeypatch, tmp_path)
    assert SwapGroup.VISION in states
    kept = {group: states[group] for group in (SwapGroup.CHAT, SwapGroup.EMBED)}
    cfg.ocr = "off"
    _apply_settings_write(monkeypatch, provider, {"ocr"})
    assert SwapGroup.VISION not in provider._swaps
    del states[SwapGroup.VISION]
    assert states == kept
    _assert_new_process_binds_all(monkeypatch, tmp_path, states)


def _settings(role: WorkerRole, rerank_mode: RerankMode | None, meta: dict[str, str] | None) -> str:
    return planning_mod.launch_settings(role, rerank_mode, meta, Path("model.gguf"), engine=LLAMA)


@pytest.mark.parametrize(
    ("key", "value", "moved", "kept"),
    [
        ("chunk_size", 126, WorkerRole.EMBED, WorkerRole.CHAT),
        ("chunk_size", 126, WorkerRole.RERANK, WorkerRole.VISION),
        ("flash_attention", False, WorkerRole.CHAT, WorkerRole.EMBED),
        ("flash_attention", False, WorkerRole.VISION, WorkerRole.RERANK),
        ("kv_cache_type", KvCacheType.F16, WorkerRole.CHAT, WorkerRole.VISION),
        ("placement", '{"chat": {"devices": [1]}}', WorkerRole.CHAT, WorkerRole.EMBED),
        ("n_gpu_layers", 10, WorkerRole.CHAT, WorkerRole.EMBED),
    ],
)
def test_a_setting_moves_only_the_settings_of_the_roles_that_use_it(
    monkeypatch, key: str, value: object, moved: WorkerRole, kept: WorkerRole
) -> None:
    before = {role: _settings(role, None, None) for role in (moved, kept)}
    monkeypatch.setattr(cfg, key, value)
    assert _settings(moved, None, None) != before[moved]
    assert _settings(kept, None, None) == before[kept]


def test_n_cpu_moe_moves_the_settings_of_a_moe_model_only(monkeypatch) -> None:
    moe = {"expert_count": "8"}
    before_moe = _settings(WorkerRole.CHAT, None, moe)
    before_dense = _settings(WorkerRole.CHAT, None, None)
    monkeypatch.setattr(cfg, "n_cpu_moe", 6)
    assert _settings(WorkerRole.CHAT, None, moe) != before_moe
    assert _settings(WorkerRole.CHAT, None, None) == before_dense


def test_a_chunk_size_the_trained_window_clamps_leaves_the_embed_settings(monkeypatch) -> None:
    clamped = {"context_length": "256"}
    before = _settings(WorkerRole.EMBED, None, clamped)
    monkeypatch.setattr(cfg, "chunk_size", cfg.chunk_size + 100)
    assert _settings(WorkerRole.EMBED, None, clamped) == before


def test_the_rerank_mode_moves_the_settings() -> None:
    role = WorkerRole.RERANK
    assert _settings(role, RerankMode.LLM, None) != _settings(role, None, None)


def test_the_cross_encoder_pair_layout_moves_the_rerank_settings_only() -> None:
    # A running reranker recorded with no pair layout must not bind: its client
    # would have no layout to build pairs with.
    bert = {"tokenizer_model": "bert", "bos_token_id": "101", "eos_token_id": "102"}
    xlmr = {"tokenizer_model": "t5", "bos_token_id": "0", "eos_token_id": "2"}
    rerank, cross = WorkerRole.RERANK, RerankMode.CROSS_ENCODER
    assert "rerank_pair=RerankPair(" in _settings(rerank, cross, bert)
    assert _settings(rerank, cross, bert) != _settings(rerank, cross, xlmr)
    assert "rerank_pair=None" in _settings(rerank, RerankMode.LLM, xlmr)
    assert "rerank_pair" not in _settings(WorkerRole.EMBED, None, xlmr)


@pytest.mark.parametrize("template", [None, "{query} against {document}"])
def test_a_reranker_recorded_before_the_template_field_does_not_bind(template) -> None:
    role = WorkerRole.RERANK
    meta = {"tokenizer_model": "t5", "bos_token_id": "0", "eos_token_id": "2"}
    if template is not None:
        meta["rerank_template"] = template
    now = _settings(role, RerankMode.CROSS_ENCODER, meta)
    before = now.replace(f", template={template!r}", "")
    launch = InstanceLaunch(
        role=role, argv=["llama-server"], env_overrides={}, model="m", settings=before
    )
    record = launch.to_state()
    record["rerank_pair"] = {"head": [0], "middle": [2, 2], "tail": [2]}
    state = SwapState(pid=1, pgid=1, launches=(record,), engine_pin="pin")
    assert contract_matches(state, [(role, "m")], "pin", {role: before})
    assert not contract_matches(state, [(role, "m")], "pin", {role: now})


@pytest.mark.parametrize("role", list(WorkerRole))
def test_gpu_devices_moves_every_role_and_ctx_sizing_moves_none(monkeypatch, role) -> None:
    before = _settings(role, None, None)
    monkeypatch.setattr(cfg, "num_ctx", 4096)
    monkeypatch.setattr(cfg, "num_ctx_max", 16384)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 49152)
    assert _settings(role, None, None) == before
    monkeypatch.setattr(cfg, "gpu_devices", "1")
    assert _settings(role, None, None) != before


def test_expert_offload_moves_the_settings_only_for_a_moe_model(monkeypatch) -> None:
    moe = {"expert_count": "8"}
    before_plain = _settings(WorkerRole.CHAT, None, None)
    before_moe = _settings(WorkerRole.CHAT, None, moe)
    monkeypatch.setattr(cfg, "cpu_moe", True)
    assert _settings(WorkerRole.CHAT, None, None) == before_plain
    assert _settings(WorkerRole.CHAT, None, moe) != before_moe


def test_an_llm_reranker_carries_flash_attention(monkeypatch) -> None:
    before = _settings(WorkerRole.RERANK, RerankMode.LLM, None)
    pooled = _settings(WorkerRole.RERANK, RerankMode.CROSS_ENCODER, None)
    monkeypatch.setattr(cfg, "flash_attention", False)
    assert _settings(WorkerRole.RERANK, RerankMode.LLM, None) != before
    assert _settings(WorkerRole.RERANK, RerankMode.CROSS_ENCODER, None) == pooled


def test_the_contract_refuses_a_launch_with_other_settings() -> None:
    launch = InstanceLaunch(WorkerRole.CHAT, ["x"], {}, "m", settings="a")
    state = SwapState(pid=1, pgid=1, launches=(launch.to_state(),), engine_pin="pin")
    assert contract_matches(state, (), "pin", {WorkerRole.CHAT: "a"})
    assert not contract_matches(state, (), "pin", {WorkerRole.CHAT: "b"})
    assert contract_matches(state, (), "pin", {WorkerRole.EMBED: "b"})


@pytest.mark.parametrize("role", list(WorkerRole))
def test_two_files_for_one_reference_give_two_settings_and_no_bind(
    tmp_path: Path, role: WorkerRole
) -> None:
    first, second = tmp_path / "root-a" / "chat.gguf", tmp_path / "root-b" / "chat.gguf"
    for path in (first, second):
        path.parent.mkdir()
        path.write_bytes(b"weights")
    text_a = planning_mod.launch_settings(role, None, None, first, engine=LLAMA)
    text_b = planning_mod.launch_settings(role, None, None, second, engine=LLAMA)
    assert text_a != text_b
    launch = InstanceLaunch(role, ["x"], {}, "ref", settings=text_a)
    state = SwapState(pid=1, pgid=1, launches=(launch.to_state(),), engine_pin="pin")
    assert contract_matches(state, [(role, "ref")], "pin", {role: text_a})
    assert not contract_matches(state, [(role, "ref")], "pin", {role: text_b})


@pytest.mark.skipif(sys.platform == "win32", reason="a symlink needs a privilege on Windows")
def test_a_symlink_and_its_target_give_one_settings_text(tmp_path: Path) -> None:
    target = tmp_path / "real" / "chat.gguf"
    target.parent.mkdir()
    target.write_bytes(b"weights")
    link = tmp_path / "link.gguf"
    link.symlink_to(target)
    via_link = planning_mod.launch_settings(WorkerRole.CHAT, None, None, link, engine=LLAMA)
    direct = planning_mod.launch_settings(WorkerRole.CHAT, None, None, target, engine=LLAMA)
    assert via_link == direct
    assert f"model_file={target.resolve()}" in direct


def test_a_process_whose_chat_model_resolves_to_another_file_never_binds(
    real_planner, monkeypatch, tmp_path: Path
) -> None:
    _provider, states = _owner(monkeypatch, tmp_path)
    resolve, read = engine_params.resolve_model_path, llama_mod.read_gguf_metadata
    own_file = tmp_path / "root-b" / "chat.gguf"
    own_file.parent.mkdir()
    own_file.write_bytes(b"weights")
    chat_file = resolve(_CHAT_REF)
    monkeypatch.setattr(
        engine_params,
        "resolve_model_path",
        lambda ref: own_file if ref == _CHAT_REF else resolve(ref),
    )
    monkeypatch.setattr(
        llama_mod,
        "read_gguf_metadata",
        lambda path: read(chat_file if Path(path) == own_file else path),
    )
    result, _peer = _new_process_ladder(monkeypatch, tmp_path, states)
    assert result is None


def test_the_restart_log_names_each_launch_field_that_moved() -> None:
    before = InstanceLaunch(WorkerRole.EMBED, ["x"], {}, "m", ctx=2048)
    after = InstanceLaunch(WorkerRole.EMBED, ["x"], {}, "m", ctx=1536)
    assert prov_mod._launch_changes((before,), (after,)) == "ctx 2048 -> 1536"
    assert prov_mod._launch_changes((before,), (before,)) == "no launch field moved"
    assert prov_mod._launch_changes((), (after,)) == "replicas 0 -> 1"


def test_the_restart_log_skips_a_field_outside_the_launch_plan() -> None:
    before = InstanceLaunch(WorkerRole.CHAT, ["x"], {}, "m", ctx=2048, trained_ctx=0)
    after = InstanceLaunch(WorkerRole.CHAT, ["x"], {}, "m", ctx=1536, trained_ctx=4096)
    assert prov_mod._launch_changes((before,), (after,)) == "ctx 2048 -> 1536"
    same_plan = InstanceLaunch(WorkerRole.CHAT, ["x"], {}, "m", ctx=2048, trained_ctx=4096)
    assert prov_mod._launch_changes((before,), (same_plan,)) == "no launch field moved"


def test_a_new_read_rate_reading_moves_no_launch() -> None:
    # The rate is measured, and two readings of one volume differ. A reload that
    # restarted on each new reading would drop a loaded model for nothing.
    before = InstanceLaunch(WorkerRole.CHAT, ["x"], {}, "m", read_bytes_per_s=25 * 1024**2)
    after = InstanceLaunch(WorkerRole.CHAT, ["x"], {}, "m", read_bytes_per_s=31 * 1024**2)
    assert prov_mod._launch_moves((before,), (after,)) == []


def test_the_read_rate_reaches_a_process_that_binds_to_the_engine() -> None:
    # A guest's client timeout and the bind deadline read the launch from the state file.
    launch = InstanceLaunch(WorkerRole.CHAT, ["x"], {}, "m", read_bytes_per_s=25 * 1024**2)
    assert InstanceLaunch.from_state(launch.to_state()).read_bytes_per_s == 25 * 1024**2


def test_a_reload_keeps_a_group_whose_launches_differ_only_outside_the_plan(
    real_planner, monkeypatch, tmp_path: Path
) -> None:
    provider, states = _owner(monkeypatch, tmp_path)
    kept = dict(states)
    with provider._lock:
        for group, launches in list(provider._launches.items()):
            provider._launches[group] = tuple(
                dataclasses.replace(launch, trained_ctx=launch.trained_ctx + 4096)
                for launch in launches
            )
        assert provider._launches
    provider._reload_pass()
    assert all(states[group] is kept[group] for group in kept)
    assert set(states) == set(kept)
    with provider._lock:
        provider._launches[SwapGroup.CHAT] = tuple(
            dataclasses.replace(launch, ctx=launch.ctx + 1)
            for launch in provider._launches[SwapGroup.CHAT]
        )
    provider._reload_pass()
    assert states[SwapGroup.CHAT] is not kept[SwapGroup.CHAT]


def test_every_launch_field_but_the_plan_time_one_is_in_the_plan_record() -> None:
    fields = {field.name for field in dataclasses.fields(InstanceLaunch)}
    record = set(InstanceLaunch(WorkerRole.CHAT, ["x"], {}, "m").to_state())
    assert fields
    assert fields - record == {"trained_ctx"}
    assert record <= fields


@pytest.mark.parametrize(
    ("keys", "roles", "replans"),
    [
        ({"chunk_size"}, 0, 1),
        ({"chunk_size", "num_ctx", "flash_attention"}, 0, 1),
        ({"chunk_size", "chat_model"}, 1, 0),
    ],
)
def test_a_settings_write_runs_one_reload(monkeypatch, keys, roles: int, replans: int) -> None:
    services = MagicMock()
    monkeypatch.setattr("lilbee.app.services.peek_services", lambda: services)
    _reload_changed_roles(keys)
    assert services.reload_role.call_count == roles
    assert services.provider.replan_fleet.call_count == replans


def test_a_thread_that_cannot_start_leaves_no_reload_in_flight(
    real_planner, monkeypatch, tmp_path: Path
) -> None:
    provider, _states = _owner(monkeypatch, tmp_path)

    def refuse(_thread: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refuse)
    with pytest.raises(RuntimeError, match="start new thread"):
        provider.replan_fleet()
    assert provider._fleet_work is None
    assert provider._reload_owed == frozenset()


def test_a_request_never_waits_on_a_reload_that_could_not_start(
    real_planner, monkeypatch, tmp_path: Path
) -> None:
    provider, _states = _owner(monkeypatch, tmp_path)
    monkeypatch.setattr(prov_mod, "_RELOAD_GAP_WAIT_S", 0.2)

    def refuse(_thread: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refuse)
    with pytest.raises(RuntimeError, match="start new thread"):
        provider.replan_fleet()
    provider._clients[WorkerRole.CHAT] = []
    with pytest.raises(ProviderError, match="No chat model server is running"):
        provider._require_clients(WorkerRole.CHAT)


def _peer_mid_call_over_an_owner_restart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, flash_attention: bool
) -> tuple[FleetProvider, _States, list[Path]]:
    """A peer bound on flash_attention on; the owner then restarts its fleet on *flash_attention*.

    The owner writes config.toml first, so the restart records the launches of the new
    value. The peer still holds the old value in memory. Returns the peer, the shared
    state and the dirs the peer built a private fleet in.
    """
    monkeypatch.setattr(cfg, "flash_attention", True)
    _owner_provider, states = _owner(monkeypatch, tmp_path)
    result, peer = _new_process_ladder(monkeypatch, tmp_path, states)
    assert result is True
    monkeypatch.setattr(cfg, "flash_attention", flash_attention)
    for group, launches in _launches_by_group(
        planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))
    ).items():
        _record(states, group, list(launches))
    monkeypatch.setattr(cfg, "flash_attention", True)
    monkeypatch.setattr(prov_mod, "machine_engine_dir", lambda: tmp_path)
    monkeypatch.setattr(prov_mod, "kernel_arbitrates_locks", lambda _d: True)
    # Only the machine dir has a live fleet; a private dir is free, so a peer that cannot
    # bind builds there.
    monkeypatch.setattr(prov_mod, "live_users_exist", lambda d, **_kw: Path(d) == tmp_path)
    monkeypatch.setattr(
        prov_mod, "_healthy_states", lambda d, **_kw: dict(states) if Path(d) == tmp_path else {}
    )
    monkeypatch.setattr(prov_mod, "reap_stale", lambda _d: None)
    monkeypatch.setattr(prov_mod, "engine_record_exists", lambda _d: False)
    built: list[Path] = []
    monkeypatch.setattr(peer, "_plan_and_spawn", lambda data_dir: built.append(data_dir) or True)
    return peer, states, built


def _call_failing_once_then_binding(peer: FleetProvider) -> Callable[[], bool]:
    """The call in flight: the old proxy is gone, so the first try fails to connect."""
    tries = {"n": 0}

    def call() -> bool:
        tries["n"] += 1
        if tries["n"] == 1:
            raise _connection_error()
        return peer._ensure_fleet(list(WorkerRole))

    return call


def test_a_call_in_flight_over_an_owner_restart_rebinds_on_the_new_value(
    real_planner, monkeypatch, tmp_path: Path
) -> None:
    peer, states, built = _peer_mid_call_over_an_owner_restart(
        monkeypatch, tmp_path, flash_attention=False
    )
    takes: list[bool] = []

    def take_the_owner_write() -> None:
        takes.append(bool(peer._swaps))
        cfg.flash_attention = False
        _apply_settings_write(monkeypatch, peer, {"flash_attention"})

    monkeypatch.setattr(peer, "_config_refresh", take_the_owner_write, raising=False)
    assert peer._with_rediscover(_call_failing_once_then_binding(peer)) is True
    assert built == []  # no private fleet: the peer bound the owner's
    assert takes == [True]  # once, before the drop starts the build
    assert set(peer._swaps) == set(states)
    assert all(swap.bound for swap in peer._swaps.values())


def test_a_call_in_flight_over_a_restart_with_no_change_rebinds_as_before(
    real_planner, monkeypatch, tmp_path: Path
) -> None:
    peer, states, built = _peer_mid_call_over_an_owner_restart(
        monkeypatch, tmp_path, flash_attention=True
    )
    takes: list[int] = []
    monkeypatch.setattr(peer, "_config_refresh", lambda: takes.append(1), raising=False)
    assert peer._with_rediscover(_call_failing_once_then_binding(peer)) is True
    assert takes == [1]
    assert built == []
    assert set(peer._swaps) == set(states)
    assert cfg.flash_attention is True
