"""Tests for fleet launch planning: VRAM estimate, placement, argv, device probe."""

from __future__ import annotations

import logging
import re
import sys
import traceback
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lilbee.core.client_text import full_text, full_texts
from lilbee.core.config import cfg
from lilbee.core.config.enums import KvCacheType, OcrMode, RerankerType
from lilbee.providers import engine_params, model_cache
from lilbee.providers.fleet import adapters as adapters_mod
from lilbee.providers.fleet import binary as binary_mod
from lilbee.providers.fleet import model_memory as model_memory_mod
from lilbee.providers.fleet import planning as planning_mod
from lilbee.providers.fleet.devices import (
    VULKAN_BACKEND,
    DeviceProbe,
    FleetDevice,
    visible_env,
)
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines import llama as llama_mod
from lilbee.providers.fleet.engines.mistral import MISTRAL, MistralAdapter
from lilbee.providers.fleet.gpu_env import ENGINE_TELEMETRY_OPT_OUT
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.memory_types import MemoryEstimate, MemoryKind
from lilbee.providers.fleet.placement import (
    InstancePlan,
    ModelPlacementInput,
    Placement,
    plan_placement,
)
from lilbee.providers.fleet.vram import GgufVramEstimate
from lilbee.providers.roles import EngineBackend, RerankMode, RoleTarget, WorkerRole
from tests._fleet_engines import (
    CardEngine,
    Role,
    cards_of,
    engines_for_all_roles,
    loader_card,
    prepare_host,
)
from tests._gguf_fixture import GGUF_MAGIC
from tests._safetensors import safetensors_bytes
from tests._stated_sizes import state_size

_GB = 1024**3


@pytest.fixture(autouse=True)
def _unconstrained_cpu(monkeypatch) -> None:
    """Launch argv must not depend on the CPU limit of the host running the tests."""
    monkeypatch.setattr(adapters_mod, "engine_thread_count", lambda: None)


def _card(total_bytes: int, *, index: int = 0) -> FleetDevice:
    """A discrete card of *total_bytes*, the memory sizing budgets come from."""
    return FleetDevice("CUDA", index, f"gpu{index}", total_bytes, total_bytes)


_ENGINE_ID = "/bin/llama-server@512-1"


def _pin_snapshot(
    monkeypatch,
    devices: tuple[FleetDevice, ...] = (),
    *,
    engine_devices_all_refused: bool = False,
    backend: EngineBackend = EngineBackend.UNKNOWN,
) -> None:
    """Serve a plan snapshot of *devices*, taken against the engine that is there."""
    probe = planning_mod._PlanProbe(
        devices=devices,
        sizing_budget=0,
        free_system=0,
        engine=_ENGINE_ID,
        engine_devices_all_refused=engine_devices_all_refused,
        backend=backend,
    )
    monkeypatch.setattr(planning_mod._plan_probe_store, "_probes", {LLAMA.name: probe})
    monkeypatch.setattr(planning_mod, "_engine_identity", lambda engine: _ENGINE_ID)


def _fixed_estimator(*, vram: int = 1024, unified: int | None = None):
    """A gguf-parser stand-in returning a constant footprint (no subprocess)."""
    total_unified = vram if unified is None else unified

    def _est(model_path, **_kwargs) -> GgufVramEstimate:
        return GgufVramEstimate(vram_bytes=vram, ram_bytes=0, unified_bytes=total_unified)

    return _est


def _slotted_estimator(*, base: int, per_slot: int):
    """A gguf-parser stand-in whose footprint grows with the slot count, so the
    slot-fit loop steps down deterministically under a fixed budget."""

    def _est(model_path, *, slots: int, **_kwargs) -> GgufVramEstimate:
        total = base + per_slot * slots
        return GgufVramEstimate(vram_bytes=total, ram_bytes=0, unified_bytes=total)

    return _est


def _drafted(build):
    """A stand-in for the plan loop's launch draft, from a stand-in that returns the launch.

    The draft keeps no prompts, so the plan hands the launch back unchanged.
    """

    def draft(*args, **kwargs):
        return SimpleNamespace(
            launch=build(*args, **kwargs),
            held_bytes=0,
            checkpoint_bytes=0,
            keeps_prompts=False,
            card_fit=planning_mod._CardFit(),
        )

    return draft


@pytest.fixture(autouse=True)
def _stub_bundled_engine(monkeypatch) -> None:
    """A launch reads the binary from its adapter, so a default host has the bundled one."""
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.resolve_llama_server",
        lambda: Path("/bin/llama-server"),
    )


@pytest.fixture(autouse=True)
def _stub_estimator(monkeypatch) -> None:
    """Default: a cheap fixed footprint so tests never shell out to gguf-parser.
    Tests that exercise sizing override this with their own estimator."""
    monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _fixed_estimator())


def test_vision_mmproj_returns_path_when_found(monkeypatch) -> None:
    monkeypatch.setattr(
        "lilbee.providers.engine_params.resolve_model_path", lambda _r: Path("/m/v.gguf")
    )
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.find_mmproj_for_model",
        lambda _p: Path("/m/mmproj.gguf"),
    )
    assert planning_mod.vision_mmproj("ref") == Path("/m/mmproj.gguf")


def test_vision_mmproj_returns_none_when_absent(monkeypatch) -> None:
    from lilbee.providers.base import ProviderError

    monkeypatch.setattr(
        "lilbee.providers.engine_params.resolve_model_path", lambda _r: Path("/m/v.gguf")
    )

    def _raise(_p: Path) -> Path:
        raise ProviderError("no mmproj")

    monkeypatch.setattr("lilbee.providers.gguf_meta.find_mmproj_for_model", _raise)
    assert planning_mod.vision_mmproj("ref") is None


def test_role_ctx_chat_honors_configured_num_ctx(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "num_ctx", 16384)
    assert planning_mod._role_ctx(WorkerRole.CHAT, Path("/m/c.gguf"), None, engine=LLAMA) == 16384


def test_role_ctx_chat_uses_dynamic_picker_when_unset(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "num_ctx", None)
    monkeypatch.setattr(
        "lilbee.providers.engine_params.resolve_chat_ctx", lambda _p, _m, **_kw: 4096
    )
    assert planning_mod._role_ctx(WorkerRole.CHAT, Path("/m/c.gguf"), None, engine=LLAMA) == 4096


def test_role_ctx_embed_covers_chunk_size_plus_margin(monkeypatch) -> None:
    # A 32K-trained embedder (and a plain non-LLM reranker) is sized to a chunk of
    # tokens plus the input headroom and the truncation margin, not its full context,
    # so its placement estimate doesn't balloon (200GB+) and starve the role alongside a giant.
    monkeypatch.setattr(
        "lilbee.providers.engine_params.train_ctx_from_meta",
        lambda _meta, *, fallback, model_path: 32768,
    )
    monkeypatch.setattr(cfg, "chunk_size", 512)
    assert planning_mod._role_ctx(WorkerRole.EMBED, Path("/m/e.gguf"), {}, engine=LLAMA) == 648
    assert planning_mod._role_ctx(WorkerRole.RERANK, Path("/m/r.gguf"), {}, engine=LLAMA) == 648


def test_embed_ctx_token_cap_fits_full_chunk(monkeypatch) -> None:
    # The embed input truncates at ctx - _EMBED_CTX_MARGIN, so the server must
    # be sized so a full chunk_size input survives (token_cap >= chunk_size), not 8 short.
    from lilbee.providers.engine_params import _EMBED_CTX_MARGIN, resolve_embed_ctx

    monkeypatch.setattr(
        "lilbee.providers.engine_params.train_ctx_from_meta",
        lambda _meta, *, fallback, model_path: 32768,
    )
    monkeypatch.setattr(cfg, "chunk_size", 512)
    ctx = resolve_embed_ctx({}, Path("/m/e.gguf"))
    assert ctx - _EMBED_CTX_MARGIN >= cfg.chunk_size


def test_role_ctx_embed_uses_train_ctx_when_below_chunk_size(monkeypatch) -> None:
    # A small-context embedder caps at what it was trained for, never above it.
    monkeypatch.setattr(
        "lilbee.providers.engine_params.train_ctx_from_meta",
        lambda _meta, *, fallback, model_path: 256,
    )
    monkeypatch.setattr(cfg, "chunk_size", 512)
    assert planning_mod._role_ctx(WorkerRole.EMBED, Path("/m/e.gguf"), {}, engine=LLAMA) == 256


def test_role_gpu_layers_marks_embed_roles(monkeypatch) -> None:
    seen: dict[str, bool] = {}

    def _fake(*, embedding: bool) -> int:
        seen["embedding"] = embedding
        return 7

    monkeypatch.setattr("lilbee.providers.engine_params.resolve_n_gpu_layers", _fake)
    assert planning_mod._role_gpu_layers(WorkerRole.RERANK) == 7
    assert seen["embedding"] is True  # rerank is embedding-class
    assert planning_mod._role_gpu_layers(WorkerRole.CHAT) == 7
    assert seen["embedding"] is False  # chat honors cfg.n_gpu_layers


def test_role_gpu_layers_vision_offloads_all_layers(monkeypatch) -> None:
    # The mtmd vision loader hardcodes n_gpu_layers=-1; the fleet must too,
    # not honor cfg.n_gpu_layers for vision.
    seen: dict[str, bool] = {}

    def _fake(*, embedding: bool) -> int:
        seen["embedding"] = embedding
        return -1

    monkeypatch.setattr("lilbee.providers.engine_params.resolve_n_gpu_layers", _fake)
    assert planning_mod._role_gpu_layers(WorkerRole.VISION) == -1
    assert seen["embedding"] is True  # vision => all layers


def test_role_ctx_vision_uses_vision_picker(monkeypatch) -> None:
    # Vision must use the vision loader's training-ctx picker, not cfg.num_ctx
    # or the chat-ctx dynamic picker.
    monkeypatch.setattr(cfg, "num_ctx", 16384)  # would be wrong for vision
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_vision_ctx", lambda _p: 4321)
    assert planning_mod._role_ctx(WorkerRole.VISION, Path("/m/v.gguf"), {}, engine=LLAMA) == 4321


def testflash_attn_flag_on_by_default(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "flash_attention", None)
    assert planning_mod.flash_attn_flag(engine=LLAMA) == "on"
    monkeypatch.setattr(cfg, "flash_attention", True)
    assert planning_mod.flash_attn_flag(engine=LLAMA) == "on"


def testflash_attn_flag_off_when_disabled(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "flash_attention", False)
    assert planning_mod.flash_attn_flag(engine=LLAMA) == "off"


def test_slots_for_aux_roles_are_single_slot() -> None:
    # Embed and cross-encoder rerank batch request-side, so their server is
    # single-slot (and never invoke the estimator).
    assert planning_mod._slots_for(WorkerRole.EMBED, Path("/m/e.gguf"), 0, engine=LLAMA) == 1
    assert planning_mod._slots_for(WorkerRole.RERANK, Path("/m/r.gguf"), 0, engine=LLAMA) == 1


def test_slots_for_cross_encoder_rerank_stays_single_slot() -> None:
    n = planning_mod._slots_for(
        WorkerRole.RERANK,
        Path("/m/r.gguf"),
        1024,
        rerank_mode=RerankMode.CROSS_ENCODER,
        engine=LLAMA,
    )
    assert n == 1


def test_slots_for_llm_rerank_uses_full_fanout_when_vram_ample(monkeypatch) -> None:
    from lilbee.providers.fleet.adapters import LLM_RERANK_CONCURRENCY

    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.75)
    monkeypatch.setattr(
        model_memory_mod,
        "estimate_instance_footprint",
        _slotted_estimator(base=10**8, per_slot=10**7),
    )
    n = planning_mod._slots_for(
        WorkerRole.RERANK,
        Path("/m/r.gguf"),
        1024,
        rerank_mode=RerankMode.LLM,
        device=_card(10**12),
        engine=LLAMA,
    )
    assert n == LLM_RERANK_CONCURRENCY


def test_slots_for_llm_rerank_steps_down_when_vram_tight(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.75)
    # budget = 1e9 * 0.75 * _LLM_RERANK_VRAM_FRACTION(0.5) = 3.75e8; 4e8 base fits only 1.
    monkeypatch.setattr(
        model_memory_mod,
        "estimate_instance_footprint",
        _slotted_estimator(base=4 * 10**8, per_slot=2 * 10**8),
    )
    n = planning_mod._slots_for(
        WorkerRole.RERANK,
        Path("/m/r.gguf"),
        1024,
        rerank_mode=RerankMode.LLM,
        device=_card(10**9),
        engine=LLAMA,
    )
    assert n == 1


def test_slots_for_chat_is_vram_aware(monkeypatch) -> None:
    # Chat is no longer a fixed 4: a giant on a ~24GB Metal budget steps down.
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.75)
    # budget = 24e9 * 0.75 = 18e9; a 17e9 base leaves no room for a second slot.
    monkeypatch.setattr(
        model_memory_mod,
        "estimate_instance_footprint",
        _slotted_estimator(base=17 * 10**9, per_slot=2 * 10**9),
    )
    assert (
        planning_mod._slots_for(
            WorkerRole.CHAT, Path("/m/c.gguf"), 65536, device=_card(24 * 10**9), engine=LLAMA
        )
        == 1
    )


def test_resolve_chat_slots_uses_ceiling_when_vram_is_ample(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.75)
    monkeypatch.setattr(
        model_memory_mod,
        "estimate_instance_footprint",
        _slotted_estimator(base=17 * 10**9, per_slot=10**9),
    )
    assert (
        planning_mod._resolve_chat_slots(
            Path("/m/c.gguf"), 65536, device=_card(10**12), engine=LLAMA
        )
        == 4
    )


def test_resolve_chat_slots_drops_to_one_on_constrained_gpu(monkeypatch) -> None:
    # 17 GB base footprint at >1 slots overruns a ~24GB Metal budget (18e9) -> 1.
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.75)
    monkeypatch.setattr(
        model_memory_mod,
        "estimate_instance_footprint",
        _slotted_estimator(base=17 * 10**9, per_slot=2 * 10**9),
    )
    assert (
        planning_mod._resolve_chat_slots(
            Path("/m/c.gguf"), 65536, device=_card(24 * 10**9), engine=LLAMA
        )
        == 1
    )


def test_resolve_chat_slots_steps_down_to_fit_unified_budget(monkeypatch) -> None:
    # Ample VRAM keeps 4 slots, but a tight free-RAM budget forces the count down
    # so the model loads at fewer slots instead of being refused at placement.
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.75)
    monkeypatch.setattr(
        model_memory_mod,
        "estimate_instance_footprint",
        _slotted_estimator(base=17 * 10**9, per_slot=10**9),
    )
    card = _card(64 * 10**9)
    assert (
        planning_mod._resolve_chat_slots(Path("/m/c.gguf"), 65536, device=card, engine=LLAMA) == 4
    )
    assert (
        planning_mod._resolve_chat_slots(
            Path("/m/c.gguf"), 65536, unified_budget=13 * 10**9, device=card, engine=LLAMA
        )
        == 1
    )


def test_resolve_chat_slots_claims_the_whole_serve_budget(monkeypatch) -> None:
    # The card that fits a second slot must be granted one. gpu_memory_fraction is
    # already the serve margin; charging a second fraction on top held back a fifth
    # of the card for co-located roles that the reservation below accounts for
    # exactly, and that here do not exist.
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.75)
    monkeypatch.setattr(
        model_memory_mod,
        "estimate_instance_footprint",
        _slotted_estimator(base=17 * 10**9, per_slot=7 * 10**9),
    )
    # 45e9 card -> 33.75e9 serve budget. Two slots cost 31e9 and fit; the old
    # 0.8 cut the budget to 27e9 and refused them.
    assert (
        planning_mod._resolve_chat_slots(
            Path("/m/c.gguf"), 65536, device=_card(45 * 10**9), engine=LLAMA
        )
        == 2
    )


def test_resolve_chat_slots_still_yields_to_the_search_reservation(monkeypatch) -> None:
    # The room for embed/rerank comes from their measured footprint, not from a
    # flat fraction, so a reservation that leaves no space for the second slot
    # still takes it away.
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.75)
    monkeypatch.setattr(
        model_memory_mod,
        "estimate_instance_footprint",
        _slotted_estimator(base=17 * 10**9, per_slot=7 * 10**9),
    )
    assert (
        planning_mod._resolve_chat_slots(
            Path("/m/c.gguf"),
            65536,
            chat_reservation=5 * 10**9,
            device=_card(45 * 10**9),
            engine=LLAMA,
        )
        == 1
    )


def test_resolve_chat_slots_reservation_shrinks_budget(monkeypatch) -> None:
    # The search reservation is subtracted from the chat budget, so a chat that
    # fits 4 slots with no reservation steps down once embed/rerank are held back.
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.75)
    monkeypatch.setattr(
        model_memory_mod,
        "estimate_instance_footprint",
        _slotted_estimator(base=30 * 10**9, per_slot=2 * 10**9),
    )
    # Budget = 64e9 * 0.75 = 48e9. No reservation: 4 slots (38e9) fits.
    card = _card(64 * 10**9)
    assert (
        planning_mod._resolve_chat_slots(Path("/m/c.gguf"), 65536, device=card, engine=LLAMA) == 4
    )
    # Reserve 15e9 for search -> budget 33e9; even 2 slots (34e9) overruns -> 1.
    assert (
        planning_mod._resolve_chat_slots(
            Path("/m/c.gguf"), 65536, chat_reservation=15 * 10**9, device=card, engine=LLAMA
        )
        == 1
    )


def test_unified_memory_budget_none_when_discrete_gpu_present() -> None:
    # Discrete GPUs load into dedicated VRAM, so system RAM isn't the gate.
    gpu = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 24 * _GB)
    assert planning_mod._unified_memory_budget([gpu], engine=LLAMA) is None


def test_unified_memory_budget_subtracts_os_floor_when_no_gpu(monkeypatch) -> None:
    # No enumerated GPU (Apple Silicon / CPU): budget = free RAM minus the OS floor.
    monkeypatch.setattr("lilbee.providers.model_cache.free_system_memory", lambda: 20 * 10**9)
    monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: 64 * 10**9)
    assert (
        planning_mod._unified_memory_budget([], engine=LLAMA)
        == 20 * 10**9 - model_cache.system_memory_floor()
    )


def test_unified_memory_budget_scales_floor_down_on_small_hosts(monkeypatch) -> None:
    # An 8 GB host keeps a quarter of RAM for the OS, not the full 4 GiB cap;
    # otherwise a CI-runner-sized machine refuses to serve even an 80 MB model.
    total = 8 * 10**9
    monkeypatch.setattr("lilbee.providers.model_cache.free_system_memory", lambda: 4 * 10**9)
    monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: total)
    assert planning_mod._unified_memory_budget([], engine=LLAMA) == 4 * 10**9 - total // 4


def test_unified_memory_budget_floors_at_zero_under_pressure(monkeypatch) -> None:
    # Less free than the floor -> budget 0 -> every model unplaceable (no freeze).
    monkeypatch.setattr("lilbee.providers.model_cache.free_system_memory", lambda: 1 * 10**9)
    monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: 64 * 10**9)
    assert planning_mod._unified_memory_budget([], engine=LLAMA) == 0


def test_resolve_vision_slots_uses_ceiling_when_vram_is_ample(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "vision_ocr_concurrency", 4)
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.9)
    monkeypatch.setattr(
        model_memory_mod,
        "estimate_instance_footprint",
        _slotted_estimator(base=2 * 10**9, per_slot=10**9),
    )
    assert (
        planning_mod._resolve_vision_slots(
            Path("/m/v.gguf"), 16384, device=_card(10**12), engine=LLAMA
        )
        == 4
    )


def test_resolve_vision_slots_drops_to_one_on_small_gpu(monkeypatch) -> None:
    # A tiny VRAM budget can't fit multiple slots of vision footprint -> falls back to 1.
    monkeypatch.setattr(cfg, "vision_ocr_concurrency", 4)
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.9)
    monkeypatch.setattr(
        model_memory_mod,
        "estimate_instance_footprint",
        _slotted_estimator(base=2 * 10**9, per_slot=10**9),
    )
    assert (
        planning_mod._resolve_vision_slots(
            Path("/m/v.gguf"), 16384, device=_card(3 * 10**9), engine=LLAMA
        )
        == 1
    )


def test_resolve_vision_slots_ceiling_one_short_circuits(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "vision_ocr_concurrency", 1)
    # Even with huge VRAM, a ceiling of 1 means strictly sequential OCR.
    assert (
        planning_mod._resolve_vision_slots(
            Path("/m/v.gguf"), 16384, device=_card(10**12), engine=LLAMA
        )
        == 1
    )


def test_cache_type_flag_is_absent_for_f16(monkeypatch) -> None:
    from lilbee.core.config.enums import KvCacheType

    monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.F16)

    assert planning_mod.chat_cache_type_flag(engine=LLAMA) is None


def test_cache_type_flag_uses_the_enum_value(monkeypatch) -> None:
    from lilbee.core.config.enums import KvCacheType

    monkeypatch.setattr(planning_mod, "_fleet_backend", lambda engine: "CUDA")
    monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q8_0)
    monkeypatch.setattr(cfg, "flash_attention", None)

    assert planning_mod.chat_cache_type_flag(engine=LLAMA) == "q8_0"


def test_the_kv_cache_falls_back_to_f16_without_flash_attention(monkeypatch) -> None:
    # llama.cpp refuses a quantized V cache without flash attention, and K follows V.
    from lilbee.core.config.enums import KvCacheType

    monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q8_0)
    monkeypatch.setattr(cfg, "flash_attention", False)

    assert planning_mod.chat_cache_type_flag(engine=LLAMA) is None
    assert planning_mod._role_kv_cache_type(WorkerRole.CHAT, engine=LLAMA) is KvCacheType.F16


def test_server_model_inputs_filters_to_requested_roles(monkeypatch) -> None:
    monkeypatch.setattr(
        planning_mod, "_estimate_role", lambda role, ref, **_k: ModelPlacementInput(role, _GB)
    )
    monkeypatch.setattr(cfg, "chat_model", "org/repo/chat.gguf")
    monkeypatch.setattr(cfg, "embedding_model", "org/repo/embed.gguf")
    # Only EMBED requested -> chat is filtered out even though it is configured.
    _inputs, refs, _res, _skipped = planning_mod._server_model_inputs(
        (WorkerRole.EMBED,), engines=engines_for_all_roles(LLAMA)
    )
    assert set(refs) == {WorkerRole.EMBED}


def test_server_model_inputs_skips_sdk_routed_roles(monkeypatch, caplog) -> None:
    """A remote-ref role gets no local server plan and no misleading warning.

    Regression: a cloud chat model (API key set) was fed to the local planner,
    which warned 'is not installed' and left chat unplaced, so the chat surface
    reported an engine error for a model that never needed the engine.
    """
    import logging

    monkeypatch.setattr(
        planning_mod, "_estimate_role", lambda role, ref, **_k: ModelPlacementInput(role, _GB)
    )
    monkeypatch.setattr(cfg, "chat_model", "gemini/gemini-2.0-flash")
    monkeypatch.setattr(cfg, "reranker_model", "ollama/bge-reranker")
    monkeypatch.setattr(cfg, "embedding_model", "org/repo/embed.gguf")
    with caplog.at_level(logging.WARNING, logger="lilbee.providers.fleet.planning"):
        _inputs, refs, _res, skipped = planning_mod._server_model_inputs(
            (WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK),
            engines=engines_for_all_roles(LLAMA),
        )
    assert WorkerRole.CHAT not in refs
    assert WorkerRole.CHAT not in skipped
    assert WorkerRole.RERANK not in refs  # ollama-managed server, not the fleet's
    assert WorkerRole.RERANK not in skipped
    assert WorkerRole.EMBED in refs
    assert "is not installed" not in caplog.text


def test_server_model_inputs_reserves_search_before_chat_on_shared_host(monkeypatch) -> None:
    # The blocker fix: on a shared-memory host, chat is sized against the budget
    # minus the embed+rerank footprint so a large chat can never starve search.
    monkeypatch.setattr(cfg, "chat_model", "org/chat.gguf")
    monkeypatch.setattr(cfg, "embedding_model", "org/embed.gguf")
    monkeypatch.setattr(cfg, "reranker_model", "org/rerank.gguf")
    monkeypatch.setattr(cfg, "vision_model", "")
    seen: dict[str, int] = {}
    sizes = {WorkerRole.EMBED: 2 * _GB, WorkerRole.RERANK: 3 * _GB}

    def _estimate(role, ref, *, unified_budget=None, chat_reservation=0, device_count=0, engine):
        if role is WorkerRole.CHAT:
            seen["chat_reservation"] = chat_reservation
        return ModelPlacementInput(role, sizes.get(role, 10 * _GB))

    monkeypatch.setattr(planning_mod, "_estimate_role", _estimate)
    _inputs, _refs, reservation, _skipped = planning_mod._server_model_inputs(
        unified_budget=20 * _GB, engines=engines_for_all_roles(LLAMA)
    )
    assert reservation == 5 * _GB  # embed (2) + rerank (3)
    assert seen["chat_reservation"] == 5 * _GB


def test_server_model_inputs_no_reservation_on_discrete_gpu(monkeypatch) -> None:
    # Discrete GPUs pin each role to its own VRAM and pack independently, so chat
    # is sized with no search reservation (the FFD bin-pack handles co-location).
    monkeypatch.setattr(cfg, "chat_model", "org/chat.gguf")
    monkeypatch.setattr(cfg, "embedding_model", "org/embed.gguf")
    monkeypatch.setattr(cfg, "reranker_model", "")
    monkeypatch.setattr(cfg, "vision_model", "")
    seen: dict[str, int] = {}

    def _estimate(role, ref, *, unified_budget=None, chat_reservation=0, device_count=0, engine):
        if role is WorkerRole.CHAT:
            seen["chat_reservation"] = chat_reservation
        return ModelPlacementInput(role, 2 * _GB)

    monkeypatch.setattr(planning_mod, "_estimate_role", _estimate)
    _inputs, _refs, reservation, _skipped = planning_mod._server_model_inputs(
        unified_budget=None, engines=engines_for_all_roles(LLAMA)
    )
    assert reservation == 0
    assert seen["chat_reservation"] == 0


def test_replica_count_reads_per_role_knobs(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "embed_replicas", 3)
    monkeypatch.setattr(cfg, "vision_replicas", 2)
    assert planning_mod._replica_count(WorkerRole.EMBED, device_count=4) == 3
    assert planning_mod._replica_count(WorkerRole.VISION, device_count=4) == 2
    assert (
        planning_mod._replica_count(WorkerRole.CHAT, device_count=4) == 1
    )  # chat never replicates
    assert planning_mod._replica_count(WorkerRole.RERANK, device_count=4) == 1  # rerank never


def test_vision_replica_knob_is_capped_at_the_device_count(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "vision_replicas", 4)
    monkeypatch.setattr(cfg, "embed_replicas", 4)
    assert planning_mod._replica_count(WorkerRole.VISION, device_count=2) == 2
    assert planning_mod._replica_count(WorkerRole.VISION, device_count=1) == 1
    assert planning_mod._replica_count(WorkerRole.EMBED, device_count=2) == 4


def test_replica_count_auto_uses_device_count(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "embed_replicas", 0)  # 0 = auto = one per GPU
    monkeypatch.setattr(cfg, "vision_replicas", 0)
    assert planning_mod._replica_count(WorkerRole.EMBED, device_count=4) == 4
    assert planning_mod._replica_count(WorkerRole.VISION, device_count=3) == 3
    # An explicit positive knob wins over the auto device count.
    monkeypatch.setattr(cfg, "embed_replicas", 2)
    assert planning_mod._replica_count(WorkerRole.EMBED, device_count=4) == 2
    # Auto on a GPU-less host still resolves to at least one instance.
    monkeypatch.setattr(cfg, "embed_replicas", 0)
    assert planning_mod._replica_count(WorkerRole.EMBED, device_count=0) == 1
    assert planning_mod._replica_count(WorkerRole.CHAT, device_count=4) == 1


def test_estimate_role_carries_replica_count(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(cfg, "embed_replicas", 4)
    model = tmp_path / "e.gguf"
    model.write_bytes(b"x" * 1000)
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
    monkeypatch.setattr("lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {})
    monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
    monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _fixed_estimator(vram=10))
    inp = planning_mod._estimate_role(
        WorkerRole.EMBED, "ref", slots=1, device_count=2, engine=LLAMA
    )
    assert inp.replicas == 4  # explicit knob wins over the device count


def test_estimate_role_auto_replicas_follow_device_count(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(cfg, "embed_replicas", 0)  # 0 = auto = one per GPU
    model = tmp_path / "e.gguf"
    model.write_bytes(b"x" * 1000)
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
    monkeypatch.setattr("lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {})
    monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
    monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _fixed_estimator(vram=10))
    inp = planning_mod._estimate_role(
        WorkerRole.EMBED, "ref", slots=1, device_count=3, engine=LLAMA
    )
    assert inp.replicas == 3


def test_search_reservation_scales_with_replicas() -> None:
    inputs = {
        WorkerRole.EMBED: ModelPlacementInput(WorkerRole.EMBED, 2 * _GB, replicas=3),
        WorkerRole.RERANK: ModelPlacementInput(WorkerRole.RERANK, 1 * _GB),
    }
    # 3 embed replicas + 1 rerank are all reserved ahead of chat.
    assert planning_mod._search_reservation(inputs) == 3 * 2 * _GB + 1 * _GB


def test_placement_estimate_ctx_chat_reserves_target(monkeypatch) -> None:
    """A long-context model reserves the chat ctx target, not its full trained ceiling.

    Reserving the full ceiling over-charges KV and can wrongly reject a split; the
    target is the context we intend to serve, capped by the model and floored at a
    usable minimum.
    """
    monkeypatch.setattr(cfg, "num_ctx", None)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 24576)
    monkeypatch.setattr("lilbee.providers.engine_params.chat_ctx_ceiling", lambda _m, _p: 131072)
    assert (
        planning_mod._placement_estimate_ctx(WorkerRole.CHAT, Path("/m.gguf"), {}, engine=LLAMA)
        == 24576
    )


def test_placement_estimate_ctx_chat_floored_when_target_tiny(monkeypatch) -> None:
    """A tiny target is floored at the usable minimum so placement still reserves room."""
    monkeypatch.setattr(cfg, "num_ctx", None)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 1024)
    monkeypatch.setattr("lilbee.providers.engine_params.chat_ctx_ceiling", lambda _m, _p: 131072)
    assert (
        planning_mod._placement_estimate_ctx(WorkerRole.CHAT, Path("/m.gguf"), {}, engine=LLAMA)
        == planning_mod._MIN_USABLE_CHAT_CTX
    )


def test_placement_estimate_ctx_chat_capped_by_short_ceiling(monkeypatch) -> None:
    """A short-context model reserves only its ceiling, below the usable floor."""
    monkeypatch.setattr(cfg, "num_ctx", None)
    monkeypatch.setattr("lilbee.providers.engine_params.chat_ctx_ceiling", lambda _m, _p: 2048)
    assert (
        planning_mod._placement_estimate_ctx(WorkerRole.CHAT, Path("/m.gguf"), {}, engine=LLAMA)
        == 2048
    )


def test_planned_chat_ctx_without_a_trained_window_stops_at_the_default_window(
    monkeypatch,
) -> None:
    """A model with no header window is planned at 8192 under the 16384 target."""
    assert cfg.num_ctx is None
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 16384)
    assert planning_mod.planned_chat_ctx(Path("/m"), None, engine=LLAMA) == 8192


def test_planned_chat_ctx_is_the_target_under_a_longer_trained_window(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 16384)
    assert (
        planning_mod.planned_chat_ctx(Path("/m"), {"context_length": "40960"}, engine=LLAMA)
        == 16384
    )


def test_a_fixed_reserve_chat_placement_estimate_is_the_planned_chat_ctx(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 2048)
    meta = {"context_length": "40960"}
    estimate = planning_mod._placement_estimate_ctx(
        WorkerRole.CHAT, Path("/m"), meta, engine=MISTRAL
    )
    assert estimate == planning_mod.planned_chat_ctx(Path("/m"), meta, engine=MISTRAL) == 2048


def test_planned_chat_ctx_has_no_floor_under_a_tiny_target(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "num_ctx", None)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 1024)
    assert (
        planning_mod.planned_chat_ctx(Path("/m"), {"context_length": "40960"}, engine=LLAMA) == 1024
    )


def test_configured_chat_ctx_is_the_pin_when_set(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "num_ctx", 1024)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 24576)
    assert planning_mod.configured_chat_ctx() == 1024


def test_configured_chat_ctx_is_the_target_above_the_usable_floor(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "num_ctx", None)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 24576)
    assert planning_mod.configured_chat_ctx() == 24576


def test_configured_chat_ctx_floors_a_tiny_target(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "num_ctx", None)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 1024)
    assert planning_mod.configured_chat_ctx() == planning_mod._MIN_USABLE_CHAT_CTX


def test_placement_estimate_ctx_chat_honors_num_ctx_pin(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "num_ctx", 16384)
    assert (
        planning_mod._placement_estimate_ctx(WorkerRole.CHAT, Path("/m.gguf"), {}, engine=LLAMA)
        == 16384
    )


def test_estimate_role_chat_footprint_sized_at_target_ctx(monkeypatch) -> None:
    """The single-instance chat footprint reserves KV for the target ctx, not the
    single-card dynamic ctx (which collapses when a big model barely fits one card).

    Regression for bb-9rn: sizing at the target is what lets a too-tight single-card
    placement fall through to a tensor-split instead of a 512-token corner.
    """
    captured: dict[str, int] = {}

    def _est(model_path, *, ctx, slots, **_kwargs) -> GgufVramEstimate:
        captured["ctx"] = ctx
        return GgufVramEstimate(vram_bytes=10**8, ram_bytes=0, unified_bytes=10**8)

    monkeypatch.setattr(cfg, "num_ctx", None)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 24576)
    monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _est)
    monkeypatch.setattr(planning_mod, "_slots_for", lambda *a, **k: 1)
    monkeypatch.setattr(
        "lilbee.providers.engine_params.resolve_model_path", lambda _r: Path("/m/c.gguf")
    )
    monkeypatch.setattr("lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {})
    monkeypatch.setattr("lilbee.providers.engine_params.chat_ctx_ceiling", lambda _m, _p: 262144)

    planning_mod._estimate_role(WorkerRole.CHAT, "org/chat.gguf", engine=LLAMA)
    assert captured["ctx"] == 24576


def test_estimate_role_sends_the_file_derived_expert_patterns_to_the_estimator(
    monkeypatch, tmp_path
) -> None:
    from lilbee.providers.fleet.adapters import expert_offload_patterns

    names = ("blk.0.moe_custom_experts.weight", "blk.1.moe_custom_experts.weight")
    captured: dict[str, object] = {}

    def _est(model_path, **kwargs) -> GgufVramEstimate:
        captured.update(kwargs)
        return GgufVramEstimate(vram_bytes=10**8, ram_bytes=0, unified_bytes=10**8)

    model = tmp_path / "moe.gguf"
    model.write_bytes(b"x" * 1000)
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.read_gguf_metadata",
        lambda _p: {"expert_count": "8"},
    )
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_expert_tensor_names", lambda _p, _count: names
    )
    monkeypatch.setattr(cfg, "cpu_moe", True)
    monkeypatch.setattr(cfg, "n_cpu_moe", None)
    monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
    monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _est)
    planning_mod._estimate_role(WorkerRole.CHAT, "ref", slots=1, engine=LLAMA)
    expected = expert_offload_patterns(names, cpu_moe=True, n_cpu_moe=None)
    assert expected
    assert captured["expert_offload"] == expected


def test_placement_estimate_ctx_non_chat_delegates_to_aux_role_ctx(monkeypatch) -> None:
    monkeypatch.setattr(planning_mod, "_aux_role_ctx", lambda _r, _p, _m: 512)
    assert (
        planning_mod._placement_estimate_ctx(WorkerRole.EMBED, Path("/m.gguf"), {}, engine=LLAMA)
        == 512
    )


def _slots_of(role: WorkerRole, meta: dict[str, str]) -> int:
    return planning_mod._placement_estimate_slots(
        role, meta, model_path=Path("/m/v.gguf"), ctx=16384, mmproj_path=None, engine=LLAMA
    )


def test_placement_estimate_slots_per_role(monkeypatch) -> None:
    # A tensor-split chat reserves for one full-context sequence, not _CHAT_SLOTS.
    assert _slots_of(WorkerRole.CHAT, {}) == planning_mod._SPLIT_CHAT_SLOTS
    monkeypatch.setattr(cfg, "vision_ocr_concurrency", 3)
    monkeypatch.setattr(planning_mod, "_resolve_vision_slots", lambda *_a, **_k: 2)
    assert _slots_of(WorkerRole.VISION, {}) == 2
    assert _slots_of(WorkerRole.EMBED, {}) == planning_mod._AUX_SLOTS


def test_placement_estimate_slots_of_an_unreadable_vision_model_is_one(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "vision_ocr_concurrency", 4)
    assert (
        planning_mod._placement_estimate_slots(
            WorkerRole.VISION, None, model_path=None, ctx=0, mmproj_path=None, engine=LLAMA
        )
        == 1
    )


def test_placement_estimate_slots_rerank_modes(monkeypatch) -> None:
    monkeypatch.setattr(planning_mod, "_rerank_mode_for", lambda _m: RerankMode.LLM)
    monkeypatch.setattr(planning_mod, "_resolve_llm_rerank_slots", lambda *_a, **_k: 5)
    assert _slots_of(WorkerRole.RERANK, {}) == 5
    monkeypatch.setattr(planning_mod, "_rerank_mode_for", lambda _m: RerankMode.CROSS_ENCODER)
    assert _slots_of(WorkerRole.RERANK, {}) == planning_mod._AUX_SLOTS


_VISION_MMPROJ = Path("/m/mmproj.gguf")


def _vision_world(monkeypatch, tmp_path, cards, *, mmproj=None):
    """A vision model whose footprint grows with slots, context and a projector.

    A card of 10 GB holds 2 of the 4 requested slots at the launch context, 1 with
    the projector, and 4 at a context of one token; a card of 40 GB holds all 4.
    A card of 14 GB holds 3 slots with the projector and 4 without it. Returns the
    slot counts the estimator was asked about, in order.
    """
    from lilbee.providers.fleet import vram as vram_mod

    model = tmp_path / "v.gguf"
    model.write_bytes(b"x" * 64)
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
    monkeypatch.setattr("lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {})
    monkeypatch.setattr(cfg, "vision_ocr_concurrency", 4)
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.9)
    monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
    monkeypatch.setattr(planning_mod, "_aux_role_ctx", lambda _r, _p, _m: 4096)
    monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: mmproj)
    monkeypatch.setattr(planning_mod, "_live_sizing_devices", lambda _engine: cards)
    monkeypatch.setattr(vram_mod, "resolve_gguf_parser", lambda: Path("/fake/gguf-parser"))
    asked: list[int] = []

    def _est(_path, *, slots: int, ctx: int, mmproj_path=None, **_k) -> GgufVramEstimate:
        asked.append(slots)
        total = 2 * 10**9 + slots * (5 * 10**8 + ctx * 10**5) + (10**9 if mmproj_path else 0)
        return GgufVramEstimate(vram_bytes=total, ram_bytes=0, unified_bytes=total)

    monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _est)
    return asked


def _launch_slots(card_index: int, cards, role: WorkerRole = WorkerRole.VISION) -> int:
    plan = InstancePlan(role=role, devices=(card_index,))
    by_index = {card.index: card for card in cards}
    return planning_mod._launch_for(plan, "ref", by_index, engine=LLAMA).slots


@pytest.mark.parametrize(("placed_on", "slots"), [(0, 2), (1, 4)], ids=["small-card", "large-card"])
def test_placement_books_the_vision_slots_the_launch_starts_on_each_card(
    monkeypatch, tmp_path, placed_on, slots
) -> None:
    cards = [_card(10 * 10**9, index=0), _card(40 * 10**9, index=1)]
    asked = _vision_world(monkeypatch, tmp_path, cards)
    peak = planning_mod._peak_estimator(
        {WorkerRole.VISION: "ref"}, engines=engines_for_all_roles(LLAMA), devices=cards
    )
    peak(WorkerRole.VISION, (1,), (placed_on,))
    booked = asked[-1]
    assert booked == _launch_slots(placed_on, cards) == slots


def test_a_vision_role_split_over_cards_is_sized_against_the_smallest_card(
    monkeypatch, tmp_path
) -> None:
    cards = [_card(40 * 10**9, index=0), _card(10 * 10**9, index=1)]
    asked = _vision_world(monkeypatch, tmp_path, cards)
    planning_mod._peak_estimator(
        {WorkerRole.VISION: "ref"}, engines=engines_for_all_roles(LLAMA), devices=cards
    )(WorkerRole.VISION, (1, 1), (0, 1))
    booked = asked[-1]
    plan = InstancePlan(role=WorkerRole.VISION, devices=(0, 1), tensor_split=(1, 1))
    launch = planning_mod._launch_for(plan, "ref", {c.index: c for c in cards}, engine=LLAMA)
    assert booked == launch.slots == 2


@pytest.mark.parametrize(("placed_on", "slots"), [(0, 2), (1, 8)], ids=["small-card", "large-card"])
def test_placement_books_the_rerank_slots_the_launch_starts_on_each_card(
    monkeypatch, tmp_path, placed_on, slots
) -> None:
    cards = [_card(10 * 10**9, index=0), _card(40 * 10**9, index=1)]
    asked = _vision_world(monkeypatch, tmp_path, cards)
    monkeypatch.setattr(planning_mod, "_rerank_mode_for", lambda _m: RerankMode.LLM)
    peak = planning_mod._peak_estimator(
        {WorkerRole.RERANK: "ref"}, engines=engines_for_all_roles(LLAMA), devices=cards
    )
    peak(WorkerRole.RERANK, (1,), (placed_on,))
    booked = asked[-1]
    assert booked == _launch_slots(placed_on, cards, WorkerRole.RERANK) == slots


@pytest.mark.parametrize(
    ("architecture", "slots"),
    [("qwen3", 5), ("bert", planning_mod._AUX_SLOTS)],
    ids=["llm", "cross-encoder"],
)
def test_placement_reads_the_rerank_mode_from_the_model_header(
    monkeypatch, architecture, slots
) -> None:
    monkeypatch.setattr(cfg, "reranker_type", RerankerType.AUTO)
    monkeypatch.setattr(planning_mod, "_resolve_llm_rerank_slots", lambda *_a, **_k: 5)
    assert _slots_of(WorkerRole.RERANK, {"architecture": architecture}) == slots


def test_placement_estimate_slots_of_an_unreadable_llm_rerank_model_is_one(monkeypatch) -> None:
    monkeypatch.setattr(planning_mod, "_rerank_mode_for", lambda _m: RerankMode.LLM)
    assert (
        planning_mod._placement_estimate_slots(
            WorkerRole.RERANK, None, model_path=None, ctx=0, mmproj_path=None, engine=LLAMA
        )
        == 1
    )


def test_placement_books_the_projector_in_the_vision_slot_fit(monkeypatch, tmp_path) -> None:
    cards = [_card(14 * 10**9)]
    asked = _vision_world(monkeypatch, tmp_path, cards, mmproj=_VISION_MMPROJ)
    planning_mod._peak_estimator(
        {WorkerRole.VISION: "ref"}, engines=engines_for_all_roles(LLAMA), devices=cards
    )(WorkerRole.VISION, (1,), (0,))
    assert asked[-1] == _launch_slots(0, cards) == 3


def test_the_fallback_floor_reserves_the_vision_slots_the_launch_starts(
    monkeypatch, tmp_path
) -> None:
    cards = [_card(14 * 10**9)]
    _vision_world(monkeypatch, tmp_path, cards, mmproj=_VISION_MMPROJ)
    seen: dict = {}

    def _floor(weights, *, role, meta, ctx, slots, engine) -> int:
        seen.update(ctx=ctx, slots=slots)
        return weights

    monkeypatch.setattr(planning_mod, "_analytic_footprint_floor", _floor)
    planning_mod._fallback_floor_for(WorkerRole.VISION, "ref", 10**9, engine=LLAMA)
    assert seen == {"ctx": 4096, "slots": _launch_slots(0, cards)}
    assert seen["slots"] == 3


def test_the_fallback_floor_reserves_the_rerank_slots_the_launch_starts(
    monkeypatch, tmp_path
) -> None:
    cards = [_card(10 * 10**9)]
    _vision_world(monkeypatch, tmp_path, cards)
    monkeypatch.setattr(planning_mod, "_rerank_mode_for", lambda _m: RerankMode.LLM)
    seen: dict = {}

    def _floor(weights, *, role, meta, ctx, slots, engine) -> int:
        seen.update(ctx=ctx, slots=slots)
        return weights

    monkeypatch.setattr(planning_mod, "_analytic_footprint_floor", _floor)
    planning_mod._fallback_floor_for(WorkerRole.RERANK, "ref", 10**9, engine=LLAMA)
    assert seen == {"ctx": 4096, "slots": _launch_slots(0, cards, WorkerRole.RERANK)}
    assert seen["slots"] == 2


def test_peak_estimator_returns_per_device_vector(monkeypatch) -> None:
    monkeypatch.setattr(
        "lilbee.providers.engine_params.resolve_model_path", lambda _r: Path("/m/c.gguf")
    )
    monkeypatch.setattr("lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {})
    monkeypatch.setattr(planning_mod, "_placement_estimate_slots", lambda _r, _m, **_k: 2)
    monkeypatch.setattr(planning_mod, "_placement_estimate_ctx", lambda _r, _p, _m, *, engine: 1000)
    seen: dict = {}

    def _est(_path, *, ctx, slots, tensor_split, mmproj_path=None, **_k) -> GgufVramEstimate:
        seen.update(ctx=ctx, slots=slots, ratio=tensor_split, mmproj=mmproj_path)
        return GgufVramEstimate(
            vram_bytes=0, ram_bytes=0, unified_bytes=0, per_device_vram=(11, 22)
        )

    monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _est)
    estimate = planning_mod._peak_estimator(
        {WorkerRole.CHAT: "ref"}, engines=engines_for_all_roles(LLAMA)
    )
    assert estimate(WorkerRole.CHAT, (1, 1), ()) == (11, 22)
    # Per-slot context in; the estimator turns it into a total for the parser.
    assert seen["ctx"] == 1000 and seen["slots"] == 2 and seen["ratio"] == (1, 1)
    assert seen["mmproj"] is None  # chat carries no projector


def test_peak_estimator_sizes_an_uneven_split_for_llama_cpp(monkeypatch) -> None:
    monkeypatch.setattr(
        "lilbee.providers.engine_params.resolve_model_path", lambda _r: Path("/m/c.gguf")
    )
    monkeypatch.setattr("lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {})
    monkeypatch.setattr(planning_mod, "_placement_estimate_ctx", lambda _r, _p, _m, *, engine: 1000)
    seen: dict = {}

    def _est(_path, *, tensor_split, **_k) -> GgufVramEstimate:
        seen["ratio"] = tensor_split
        return GgufVramEstimate(
            vram_bytes=0, ram_bytes=0, unified_bytes=0, per_device_vram=(33, 11)
        )

    monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _est)
    estimate = planning_mod._peak_estimator(
        {WorkerRole.CHAT: "ref"}, engines=engines_for_all_roles(LLAMA)
    )
    assert estimate(WorkerRole.CHAT, (3, 1), ()) == (33, 11)
    assert seen["ratio"] == (3, 1)


def test_peak_estimator_vision_passes_mmproj(monkeypatch) -> None:
    monkeypatch.setattr(
        "lilbee.providers.engine_params.resolve_model_path", lambda _r: Path("/m/v.gguf")
    )
    monkeypatch.setattr("lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {})
    monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: Path("/m/mmproj.gguf"))
    monkeypatch.setattr(planning_mod, "_placement_estimate_slots", lambda _r, _m, **_k: 1)
    monkeypatch.setattr(planning_mod, "_placement_estimate_ctx", lambda _r, _p, _m, *, engine: 100)
    seen: dict = {}

    def _est(_path, *, mmproj_path=None, **_k) -> GgufVramEstimate:
        seen["mmproj"] = mmproj_path
        return GgufVramEstimate(vram_bytes=0, ram_bytes=0, unified_bytes=0, per_device_vram=(5, 5))

    monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _est)
    estimate = planning_mod._peak_estimator(
        {WorkerRole.VISION: "ref"}, engines=engines_for_all_roles(LLAMA)
    )
    assert estimate(WorkerRole.VISION, (1, 1), ()) == (5, 5)
    assert seen["mmproj"] == Path("/m/mmproj.gguf")


def test_peak_estimator_reserves_single_sequence_total_for_split_chat(monkeypatch) -> None:
    # Regression (bb-xly): a tensor-split chat reserves the per-sequence ceiling as the
    # total --ctx-size (slots=1), not ceiling x _CHAT_SLOTS, which would over-reserve KV
    # no launch allocates and wrongly mark a large-context giant unplaceable.
    monkeypatch.setattr(
        "lilbee.providers.engine_params.resolve_model_path", lambda _r: Path("/m/c.gguf")
    )
    monkeypatch.setattr("lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {})
    monkeypatch.setattr(
        planning_mod, "_placement_estimate_ctx", lambda _r, _p, _m, *, engine: 196608
    )
    seen: dict = {}

    def _est(_path, *, ctx, slots, tensor_split, **_k) -> GgufVramEstimate:
        seen.update(ctx=ctx, slots=slots)
        return GgufVramEstimate(
            vram_bytes=0, ram_bytes=0, unified_bytes=0, per_device_vram=(5, 5, 5)
        )

    monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _est)
    planning_mod._peak_estimator({WorkerRole.CHAT: "ref"}, engines=engines_for_all_roles(LLAMA))(
        WorkerRole.CHAT, (1, 1, 1), ()
    )
    assert seen["slots"] == planning_mod._SPLIT_CHAT_SLOTS
    assert seen["ctx"] == 196608  # ceiling x 1, not ceiling x _CHAT_SLOTS


class TestBuildFleetWiring:
    def test_server_model_inputs_skips_unconfigured_optional_roles(self, monkeypatch) -> None:
        monkeypatch.setattr(
            planning_mod,
            "_estimate_role",
            lambda role, ref, **_k: ModelPlacementInput(role, 5 * _GB),
        )
        monkeypatch.setattr(cfg, "chat_model", "owner/chat-GGUF/chat.Q4_K_M.gguf")
        monkeypatch.setattr(cfg, "embedding_model", "owner/embed-GGUF/embed.Q8_0.gguf")
        monkeypatch.setattr(cfg, "reranker_model", "")  # unconfigured -> skipped
        monkeypatch.setattr(cfg, "vision_model", "")
        inputs, refs, _res, _skipped = planning_mod._server_model_inputs(
            engines=engines_for_all_roles(LLAMA)
        )
        assert {i.role for i in inputs} == {WorkerRole.CHAT, WorkerRole.EMBED}
        assert set(refs) == {WorkerRole.CHAT, WorkerRole.EMBED}

    def test_server_model_inputs_skips_role_whose_model_is_not_installed(self, monkeypatch) -> None:
        # Search-only indexing must not require an installed chat model: a
        # configured-but-missing chat model is skipped, not fatal, so the embed
        # server still gets planned.
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        def _estimate(role, ref, **_k):
            if role is WorkerRole.CHAT:
                raise ProviderError("not installed", kind=ProviderErrorKind.NOT_FOUND)
            return ModelPlacementInput(role, _GB)

        monkeypatch.setattr(planning_mod, "_estimate_role", _estimate)
        monkeypatch.setattr(cfg, "chat_model", "org/repo/missing-chat.gguf")
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/embed.gguf")
        monkeypatch.setattr(cfg, "reranker_model", "")
        monkeypatch.setattr(cfg, "vision_model", "")
        inputs, refs, _res, skipped = planning_mod._server_model_inputs(
            engines=engines_for_all_roles(LLAMA)
        )
        assert WorkerRole.CHAT not in refs
        assert {i.role for i in inputs} == {WorkerRole.EMBED}
        # The missing chat model is reported as not-installed so a surface can say so.
        assert skipped == {WorkerRole.CHAT: "org/repo/missing-chat.gguf"}

    def test_server_model_inputs_distinguishes_sizing_failure_from_missing(
        self, monkeypatch, caplog
    ) -> None:
        # A sizing failure (estimator errored) must not be reported as "not
        # installed" -- that misdirects debugging toward the registry when the
        # real fault is the memory estimator.
        import logging

        from lilbee.providers.base import ProviderError, ProviderErrorKind

        def _estimate(role, ref, **_k):
            if role is WorkerRole.EMBED:
                raise ProviderError(
                    "no file for ref",
                    kind=ProviderErrorKind.NOT_FOUND,
                )
            raise ProviderError(
                "unexpected estimator output",
                kind=ProviderErrorKind.SERVER,
            )

        monkeypatch.setattr(planning_mod, "_estimate_role", _estimate)
        monkeypatch.setattr(cfg, "chat_model", "org/repo/chat.gguf")
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/embed.gguf")
        monkeypatch.setattr(cfg, "reranker_model", "")
        monkeypatch.setattr(cfg, "vision_model", "")
        with caplog.at_level(logging.WARNING):
            inputs, refs, _res, _skipped = planning_mod._server_model_inputs(
                engines=engines_for_all_roles(LLAMA)
            )
        assert not refs and not inputs
        # The genuinely-missing embed model says so; the chat sizing failure
        # names the estimator instead of misdirecting toward the registry.
        assert "model 'org/repo/embed.gguf' is not installed" in caplog.text
        assert "could not size model 'org/repo/chat.gguf'" in caplog.text
        assert "could not size model 'org/repo/embed.gguf'" not in caplog.text
        assert "model 'org/repo/chat.gguf' is not installed" not in caplog.text

    def test_server_model_inputs_includes_configured_rerank(self, monkeypatch) -> None:
        monkeypatch.setattr(
            planning_mod, "_estimate_role", lambda role, ref, **_k: ModelPlacementInput(role, _GB)
        )
        monkeypatch.setattr(cfg, "reranker_model", "some/reranker.gguf")
        monkeypatch.setattr(cfg, "vision_model", "")
        _inputs, refs, _res, _skipped = planning_mod._server_model_inputs(
            engines=engines_for_all_roles(LLAMA)
        )
        assert WorkerRole.RERANK in refs

    def test_server_model_inputs_includes_vision_only_with_mmproj(self, monkeypatch) -> None:
        monkeypatch.setattr(
            planning_mod, "_estimate_role", lambda role, ref, **_k: ModelPlacementInput(role, _GB)
        )
        monkeypatch.setattr(cfg, "reranker_model", "")
        monkeypatch.setattr(cfg, "vision_model", "some/vision.gguf")

        monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: None)
        assert (
            WorkerRole.VISION
            not in planning_mod._server_model_inputs(engines=engines_for_all_roles(LLAMA))[1]
        )

        monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: Path("/m/mmproj.gguf"))
        assert (
            WorkerRole.VISION
            in planning_mod._server_model_inputs(engines=engines_for_all_roles(LLAMA))[1]
        )

    @pytest.mark.parametrize(
        ("ocr_on", "granted", "planned"),
        [(False, False, False), (False, True, True), (True, False, True)],
    )
    def test_plan_all_launches_plans_vision_only_when_ocr_can_use_it(
        self, monkeypatch, ocr_on: bool, granted: bool, planned: bool
    ) -> None:
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(planning_mod, "_plan_devices", lambda _binary, engine: [])
        planned_roles: list[tuple[WorkerRole, ...] | None] = []

        def _plan(roles, *_args, engines) -> planning_mod.FleetPlan:
            planned_roles.append(roles)
            return planning_mod.FleetPlan(())

        monkeypatch.setattr(planning_mod, "plan_launches", _plan)
        monkeypatch.setattr(cfg, "vision_model", "some/vision.gguf")
        monkeypatch.setattr(cfg, "ocr", OcrMode.AUTO if ocr_on else OcrMode.OFF)
        if granted:
            planning_mod.grant_vision_on_request()
        try:
            planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))
        finally:
            planning_mod.revoke_vision_on_request()
        (roles,) = planned_roles
        assert roles is not None and WorkerRole.CHAT in roles  # the other roles plan either way
        assert (WorkerRole.VISION in roles) is planned

    def test_plan_all_launches_places_only_the_roles_the_engine_serves(self, monkeypatch) -> None:
        from tests.conformance.fake_adapter import FAKE

        monkeypatch.setattr(planning_mod, "_plan_devices", lambda _binary, _engine: [])
        planned_roles: list[tuple[WorkerRole, ...]] = []

        def _plan(roles, *_args, **_kw) -> planning_mod.FleetPlan:
            planned_roles.append(roles)
            return planning_mod.FleetPlan(())

        monkeypatch.setattr(planning_mod, "plan_launches", _plan)
        monkeypatch.setattr(cfg, "vision_model", "some/vision.gguf")
        monkeypatch.setattr(cfg, "ocr", OcrMode.AUTO)
        planning_mod.plan_all_launches(engines=engines_for_all_roles(FAKE))
        (roles,) = planned_roles
        assert set(roles) == {WorkerRole.CHAT, WorkerRole.EMBED}
        assert WorkerRole.RERANK not in FAKE.served_roles
        assert set(planning_mod._launched_roles(engines_for_all_roles(LLAMA))) == set(WorkerRole)

    @pytest.mark.parametrize(
        ("asked", "planned"),
        [
            ((WorkerRole.EMBED,), (WorkerRole.EMBED,)),
            ((WorkerRole.EMBED, WorkerRole.CHAT), (WorkerRole.EMBED, WorkerRole.CHAT)),
            ((WorkerRole.VISION,), ()),
        ],
    )
    def test_plan_all_launches_plans_only_the_roles_asked_for(
        self, monkeypatch, asked: tuple[WorkerRole, ...], planned: tuple[WorkerRole, ...]
    ) -> None:
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(planning_mod, "_plan_devices", lambda _binary, engine: [])
        planned_roles: list[tuple[WorkerRole, ...]] = []

        def _plan(roles, *_args, engines) -> planning_mod.FleetPlan:
            planned_roles.append(roles)
            return planning_mod.FleetPlan(())

        monkeypatch.setattr(planning_mod, "plan_launches", _plan)
        monkeypatch.setattr(cfg, "ocr", OcrMode.OFF)
        planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA), roles=asked)
        (roles,) = planned_roles
        assert set(roles) == set(planned)

    def test_plan_all_launches_refuses_an_empty_set_of_roles(self, monkeypatch) -> None:
        from lilbee.providers.base import ProviderError

        with pytest.raises(ProviderError, match="No role was asked for"):
            planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA), roles=())

    def test_placement_inputs_keep_vision_with_ocr_off(self, monkeypatch) -> None:
        # A saved placement edited while OCR is off must still carry the vision pin.
        monkeypatch.setattr(
            planning_mod, "_estimate_role", lambda role, ref, **_k: ModelPlacementInput(role, _GB)
        )
        monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: Path("/m/mmproj.gguf"))
        monkeypatch.setattr(cfg, "reranker_model", "")
        monkeypatch.setattr(cfg, "vision_model", "some/vision.gguf")
        monkeypatch.setattr(cfg, "ocr", OcrMode.OFF)
        assert (
            WorkerRole.VISION
            in planning_mod._server_model_inputs(engines=engines_for_all_roles(LLAMA))[1]
        )

    def test_estimate_role_vision_forwards_mmproj(self, tmp_path, monkeypatch) -> None:
        # gguf-parser counts the projector, so the estimator must receive its path.
        model = tmp_path / "v.gguf"
        model.write_bytes(b"x" * 1000)
        mmproj = tmp_path / "mmproj.gguf"
        mmproj.write_bytes(b"y" * 500)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: mmproj)
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
        seen: dict[str, object] = {}

        def _est(model_path, *, mmproj_path=None, **_k):
            seen["mmproj"] = mmproj_path
            return GgufVramEstimate(vram_bytes=1500, ram_bytes=0, unified_bytes=1500)

        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _est)
        inp = planning_mod._estimate_role(WorkerRole.VISION, "ref", slots=1, engine=LLAMA)
        assert seen["mmproj"] == mmproj
        assert inp.est_vram_bytes == 1500

    def test_estimate_role_resolves_slots_when_unspecified(self, tmp_path, monkeypatch) -> None:
        # With no explicit slots, the estimate sizes them via _slots_for (vision
        # is memory-aware), so placement and the launched --parallel stay consistent.
        model = tmp_path / "v.gguf"
        model.write_bytes(b"x" * 1000)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: None)
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", _fixed_estimator(vram=4242)
        )
        inp = planning_mod._estimate_role(
            WorkerRole.VISION, "ref", engine=LLAMA
        )  # slots resolved internally
        assert inp.role is WorkerRole.VISION
        assert inp.est_vram_bytes == 4242

    def test_estimate_role_aux_uses_f16_kv_and_no_flash(self, tmp_path, monkeypatch) -> None:
        # Aux roles run f16 KV regardless of cfg.kv_cache_type and apply no flash
        # attention, so the estimator must be told so (only chat passes --cache-type).
        model = tmp_path / "e.gguf"
        model.write_bytes(b"x" * 1000)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 512)
        monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q8_0)  # would be wrong for embed
        seen: dict[str, object] = {}

        def _est(model_path, *, kv_cache_type, flash_attn, **_k):
            seen["kv"] = kv_cache_type
            seen["flash"] = flash_attn
            return GgufVramEstimate(vram_bytes=10, ram_bytes=0, unified_bytes=10)

        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _est)
        planning_mod._estimate_role(WorkerRole.EMBED, "ref", slots=1, engine=LLAMA)
        assert seen["kv"] is KvCacheType.F16
        assert seen["flash"] is False

    def test_estimate_role_charges_unified_footprint_on_shared_host(
        self, tmp_path, monkeypatch
    ) -> None:
        # A shared-memory host charges the unified footprint; a discrete GPU the VRAM one.
        model = tmp_path / "m.gguf"
        model.write_bytes(b"x" * 1000)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
        monkeypatch.setattr(
            model_memory_mod,
            "estimate_instance_footprint",
            _fixed_estimator(vram=9000, unified=900),
        )
        shared = planning_mod._estimate_role(
            WorkerRole.EMBED, "ref", slots=1, unified_budget=10**9, engine=LLAMA
        )
        discrete = planning_mod._estimate_role(WorkerRole.EMBED, "ref", slots=1, engine=LLAMA)
        assert shared.est_vram_bytes == 900
        assert discrete.est_vram_bytes == 9000

    def test_estimate_role_chat_without_engine_fit_charged_at_serve_budget(
        self, monkeypatch
    ) -> None:
        """A chat the engine fit does not place is scaled up by the placement/serve
        budget ratio, so a model that would starve its KV on one card is tensor-split.

        Regression for bb-9rn: without this, a 17GB model fits one 24GB card at the 0.9
        placement headroom but its served ctx (sized at 0.75) collapses to ~512 tokens.
        """
        monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.75)
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path", lambda _r: Path("/m/c.gguf")
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
        monkeypatch.setattr(planning_mod, "_slots_for", lambda *a, **k: 1)
        monkeypatch.setattr(planning_mod, "_engine_fits_chat_offload", lambda *_a: False)
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", _fixed_estimator(vram=10000)
        )

        chat = planning_mod._estimate_role(WorkerRole.CHAT, "ref", engine=LLAMA)
        embed = planning_mod._estimate_role(WorkerRole.EMBED, "ref", engine=LLAMA)
        # chat charged at the serve budget: 10000 * (usable fraction / 0.75); embed raw.
        assert chat.est_vram_bytes == int(10000 * (planning_mod.usable_vram_fraction() / 0.75))
        assert embed.est_vram_bytes == 10000

    def test_estimate_role_chat_the_engine_fit_places_is_charged_its_footprint(
        self, monkeypatch
    ) -> None:
        """With the engine fit placing the chat, the serve-budget scale (0.9 / 0.75) is skipped."""
        monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.75)
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path", lambda _r: Path("/m/c.gguf")
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
        monkeypatch.setattr(planning_mod, "_slots_for", lambda *a, **k: 1)
        monkeypatch.setattr(planning_mod, "_engine_fits_chat_offload", lambda *_a: True)
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", _fixed_estimator(vram=10000)
        )

        chat = planning_mod._estimate_role(WorkerRole.CHAT, "ref", engine=LLAMA)
        assert chat.est_vram_bytes == 10000

    @pytest.mark.parametrize(
        ("role", "engine_fits", "marked"),
        [
            (WorkerRole.CHAT, True, True),
            (WorkerRole.CHAT, False, False),
            (WorkerRole.EMBED, True, False),
        ],
        ids=["chat-fit", "chat-no-fit", "embed-fit"],
    )
    def test_estimate_role_marks_only_a_chat_whose_engine_fit_moves_layers(
        self, monkeypatch, role, engine_fits, marked
    ) -> None:
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path", lambda _r: Path("/m/c.gguf")
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
        monkeypatch.setattr(planning_mod, "_slots_for", lambda *a, **k: 1)
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", _fixed_estimator(vram=10000)
        )
        monkeypatch.setattr(
            planning_mod, "_engine_fits_chat_offload", lambda _path, _binary, _engine: engine_fits
        )

        sized = planning_mod._estimate_role(role, "ref", engine=LLAMA)

        assert sized.engine_fits is marked

    def _estimate_chat_with_fit(self, monkeypatch, *, binary, kind, unified_budget=None):
        """A chat estimate whose engine fit check reads *binary*, sized as *kind*."""
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path", lambda _r: Path("/m/c.gguf")
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
        monkeypatch.setattr(planning_mod, "_slots_for", lambda *a, **k: 1)
        monkeypatch.setattr(
            type(LLAMA),
            "estimate_memory",
            lambda _self, _request: MemoryEstimate(
                kind=kind, device_bytes=10000, host_bytes=0, shared_bytes=10000
            ),
        )
        monkeypatch.setattr(planning_mod, "_engine_binary", lambda _engine: binary)
        monkeypatch.setattr(
            planning_mod,
            "_engine_fits_chat_offload",
            lambda _path, found, _engine: found is not None,
        )
        return planning_mod._estimate_role(
            WorkerRole.CHAT, "ref", engine=LLAMA, unified_budget=unified_budget
        )

    def test_estimate_role_marks_a_sized_chat_on_a_card_whose_engine_binary_is_found(
        self, monkeypatch
    ) -> None:
        sized = self._estimate_chat_with_fit(
            monkeypatch, binary=Path("/bin/llama-server"), kind=MemoryKind.SIZED
        )
        assert sized.engine_fits is True

    def test_estimate_role_does_not_mark_a_chat_when_the_engine_binary_is_missing(
        self, monkeypatch
    ) -> None:
        sized = self._estimate_chat_with_fit(monkeypatch, binary=None, kind=MemoryKind.SIZED)
        assert sized.engine_fits is False

    def test_estimate_role_does_not_mark_a_chat_with_a_fixed_reserve(self, monkeypatch) -> None:
        sized = self._estimate_chat_with_fit(
            monkeypatch, binary=Path("/bin/llama-server"), kind=MemoryKind.FIXED_RESERVE
        )
        assert sized.engine_fits is False

    def test_estimate_role_does_not_mark_a_chat_charged_to_one_shared_pool(
        self, monkeypatch
    ) -> None:
        sized = self._estimate_chat_with_fit(
            monkeypatch,
            binary=Path("/bin/llama-server"),
            kind=MemoryKind.SIZED,
            unified_budget=10**9,
        )
        assert sized.engine_fits is False

    def test_a_70b_chat_on_one_24_gib_card_is_placed_with_a_mixed_fleet_packer(
        self, monkeypatch
    ) -> None:
        """The estimate's mark reaches the refusing packer, which places the chat past its card."""
        monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.75)
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path", lambda _r: Path("/m/c.gguf")
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
        monkeypatch.setattr(planning_mod, "_slots_for", lambda *a, **k: 1)
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", _fixed_estimator(vram=44 * _GB)
        )
        monkeypatch.setattr(
            planning_mod, "_engine_fits_chat_offload", lambda _path, _binary, _engine: True
        )
        chat = planning_mod._estimate_role(WorkerRole.CHAT, "ref", engine=LLAMA)

        plan = plan_placement(
            [chat],
            [(0, 24 * _GB)],
            estimate_peak=lambda _role, _ratio, _cards: (44 * _GB,),
            refuse_oversize=True,
        )

        assert plan.unplaceable_roles == ()
        assert [inst.devices for inst in plan.instances] == [(0,)]

    def test_launch_for_vision_passes_mmproj(self, tmp_path, monkeypatch) -> None:
        model = tmp_path / "v.gguf"
        model.write_bytes(b"x" * 1000)
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path",
            lambda _r: model,
        )
        monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: Path("/m/mmproj.gguf"))
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
        plan = InstancePlan(role=WorkerRole.VISION, devices=(0,))
        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        launch = planning_mod._launch_for(plan, "ref", {0: device}, engine=LLAMA)
        assert "--mmproj" in launch.argv
        assert str(Path("/m/mmproj.gguf")) in launch.argv

    def test_estimate_role_uses_gguf_parser_footprint(self, tmp_path, monkeypatch) -> None:
        model = tmp_path / "m.gguf"
        model.write_bytes(b"x" * 1000)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _ref: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", _fixed_estimator(vram=7777)
        )
        inp = planning_mod._estimate_role(WorkerRole.EMBED, "ref", slots=2, engine=LLAMA)
        assert inp.role == WorkerRole.EMBED
        assert inp.est_vram_bytes == 7777

    def test_launch_for_builds_instance_with_pinning(self, tmp_path, monkeypatch) -> None:
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path",
            lambda ref: model,
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
        # Pin the runtime env to empty: the real one reflects whatever CUDA
        # wheels the host venv has installed, and the assertion below checks
        # exact env equality for the pinning keys.
        monkeypatch.setattr(llama_mod, "llama_server_runtime_env", lambda binary: {})
        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0,))
        launch = planning_mod._launch_for(plan, "ref", {0: device}, engine=LLAMA)
        assert launch.role == WorkerRole.CHAT
        assert launch.env_overrides == {**visible_env((device,)), **ENGINE_TELEMETRY_OPT_OUT}
        assert "--model" in launch.argv
        assert "--port" not in launch.argv  # claimed at spawn, not here
        assert launch.weights_bytes == 2048  # model file size scales the ready timeout

    def test_launch_for_carries_the_measured_read_rate_of_the_model(
        self, tmp_path, monkeypatch
    ) -> None:
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda ref: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
        measured: list[Path] = []

        def _rate(path: Path) -> int:
            measured.append(path)
            return 25 * 1024**2

        monkeypatch.setattr(planning_mod, "measured_read_rate", _rate)
        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0,))
        launch = planning_mod._launch_for(plan, "ref", {0: device}, engine=LLAMA)
        assert measured == [model]
        assert launch.read_bytes_per_s == 25 * 1024**2

    def test_launch_for_carries_the_telemetry_opt_outs_into_the_instance_launch(
        self, tmp_path, monkeypatch
    ) -> None:
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda ref: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=())
        launch = planning_mod._launch_for(plan, "ref", {}, engine=LLAMA)
        for var, value in ENGINE_TELEMETRY_OPT_OUT.items():
            assert launch.env_overrides[var] == value

    @staticmethod
    def _chat_launch(
        tmp_path,
        monkeypatch,
        *,
        num_ctx: int | None,
        advertised: bool = True,
        reserved: dict[int, int] | None = None,
        after_chat: dict[int, int] | None = None,
        usable: float = 0.9,
        total_gib: int = 24,
        free_gib: int = 24,
        cards: int = 1,
    ) -> tuple[InstanceLaunch, list]:
        """A chat launch on *cards* equal cards whose window fit answers 12288."""
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.engine_advertises", lambda _b, _flag: advertised
        )
        calls: list = []

        def _fit(*_a, **kwargs):
            calls.append(kwargs.get("available_bytes"))
            return 12288

        monkeypatch.setattr("lilbee.providers.engine_params.resolve_chat_ctx", _fit)
        monkeypatch.setattr(cfg, "num_ctx", num_ctx)
        monkeypatch.setattr(cfg, "usable_vram_fraction", usable)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=tuple(range(cards)))
        by_index = {
            i: FleetDevice("CUDA", i, "gpu", total_gib * _GB, free_gib * _GB) for i in range(cards)
        }
        launch = planning_mod._launch_for(
            plan,
            "ref",
            by_index,
            reserved_by_device=reserved,
            reserved_after_chat=after_chat,
            engine=LLAMA,
        )
        return launch, calls

    def test_launch_for_chat_sends_the_configured_offload_for_the_engine_to_fit(
        self, tmp_path, monkeypatch
    ) -> None:
        # The layer count is the engine's: lilbee sends auto and the window.
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        launch, calls = self._chat_launch(tmp_path, monkeypatch, num_ctx=None)
        assert launch.argv[launch.argv.index("--n-gpu-layers") + 1] == "-1"
        assert launch.ctx == 12288
        assert calls == [int(24 * _GB * cfg.gpu_memory_fraction)]

    def test_launch_for_chat_keeps_a_user_set_offload(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "n_gpu_layers", 12)
        launch, _calls = self._chat_launch(tmp_path, monkeypatch, num_ctx=None)
        assert launch.argv[launch.argv.index("--n-gpu-layers") + 1] == "12"

    def test_launch_for_chat_keeps_full_offload_under_a_num_ctx_pin(
        self, tmp_path, monkeypatch
    ) -> None:
        # A pin skips the window fit entirely.
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        launch, calls = self._chat_launch(tmp_path, monkeypatch, num_ctx=4096)
        assert launch.argv[launch.argv.index("--n-gpu-layers") + 1] == "-1"
        assert calls == []

    def test_launch_for_carries_the_swap_keys_the_engine_asks_for(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            type(LLAMA), "swap_extras", lambda _self, _launch: {"checkEndpoint": "/live"}
        )
        launch, _calls = self._chat_launch(tmp_path, monkeypatch, num_ctx=None)
        assert launch.swap_extras == {"checkEndpoint": "/live"}

    def test_launch_for_records_the_server_binary_it_was_built_for(
        self, tmp_path, monkeypatch
    ) -> None:
        launch, _calls = self._chat_launch(tmp_path, monkeypatch, num_ctx=None)
        assert launch.server_binary == str(LLAMA.binary())
        assert launch.server_binary != ""

    @pytest.mark.parametrize(
        ("usable", "total_gib", "free_gib", "target"),
        [
            # The default and above keep the engine's own margin.
            (0.9, 24, 24, "1024"),
            (0.95, 24, 24, "1024"),
            (1.0, 24, 24, "1024"),
            # One step below the default, the part past the share stays free.
            (0.89, 24, 24, "2704"),
            (0.5, 24, 24, "12288"),
            # Another process holds 4 GiB: the share is of the free memory.
            (0.5, 24, 20, "10240"),
            # 11% of 8 GiB is under the engine margin.
            (0.89, 8, 8, "1024"),
        ],
    )
    def test_launch_for_chat_fit_target_leaves_free_the_part_past_the_usable_share(
        self, tmp_path, monkeypatch, usable, total_gib, free_gib, target
    ) -> None:
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        launch, _calls = self._chat_launch(
            tmp_path,
            monkeypatch,
            num_ctx=None,
            usable=usable,
            total_gib=total_gib,
            free_gib=free_gib,
        )
        assert launch.argv[launch.argv.index("--fit-target") + 1] == target

    def test_launch_for_chat_fit_target_keeps_the_usable_share_on_each_of_two_cards(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        launch, _calls = self._chat_launch(
            tmp_path, monkeypatch, num_ctx=4096, usable=0.5, cards=2, after_chat={1: _GB}
        )
        assert launch.argv[launch.argv.index("--fit-target") + 1] == "12288,13312"

    def test_launch_for_chat_fit_target_holds_back_its_own_card_only(
        self, tmp_path, monkeypatch
    ) -> None:
        # The engine's 1024 MiB margin plus the 1 GiB vision that loads after chat
        # on this card. The 5 GiB held on card 1 is another card's and is not charged.
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        launch, _calls = self._chat_launch(
            tmp_path, monkeypatch, num_ctx=None, after_chat={0: _GB, 1: 5 * _GB}
        )
        assert launch.argv[launch.argv.index("--fit-target") + 1] == "2048"

    def test_launch_for_chat_fit_target_skips_roles_resident_before_chat(
        self, tmp_path, monkeypatch
    ) -> None:
        # 8 GiB embed and 1 GiB rerank warm before chat on its 24 GiB card, so the
        # engine's live free memory already excludes them: only its own margin.
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        launch, _calls = self._chat_launch(
            tmp_path, monkeypatch, num_ctx=None, reserved={0: 9 * _GB}
        )
        assert launch.argv[launch.argv.index("--fit-target") + 1] == "1024"

    def test_launch_for_chat_fit_target_charges_vision_but_not_the_resident_embed(
        self, tmp_path, monkeypatch
    ) -> None:
        # Embed (8 GiB, resident) and vision (3 GiB, loads on the first OCR) on one
        # card: the embed held back for the split headroom is not charged twice.
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        launch, _calls = self._chat_launch(
            tmp_path, monkeypatch, num_ctx=None, reserved={0: 11 * _GB}, after_chat={0: 3 * _GB}
        )
        assert launch.argv[launch.argv.index("--fit-target") + 1] == str(1024 + 3 * 1024)

    @staticmethod
    def _launch_window_needs(monkeypatch, need_gib: float | None) -> None:
        """Make chat's launch window need *need_gib* of card memory; None when unsized."""
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        monkeypatch.setattr(planning_mod, "plan_sizing_is_unified", lambda engine: False)
        estimate = (
            None
            if need_gib is None
            else SimpleNamespace(device_bytes=int(need_gib * _GB), host_bytes=0)
        )
        monkeypatch.setattr(planning_mod, "_chat_estimate", lambda *_a, **_k: estimate)

    # At a share of 0.5 the fit leaves 12 of 24 GiB; at the default it leaves 1 GiB.
    @pytest.mark.parametrize(
        ("usable", "need_gib", "kwargs", "share_bound"),
        [
            (0.5, 10, {}, False),
            (0.5, 18, {}, True),
            (0.5, 23.5, {}, False),
            (0.9, 18, {}, False),
            (0.5, 18, {"cards": 2}, False),
            (0.5, None, {}, False),
            # 9 GiB of embed loads before chat, so 3 GiB stay under the share.
            (0.5, 4, {"reserved": {0: 9 * _GB}}, True),
            # 3 GiB of vision loads after chat: the target holds it, once.
            (0.5, 10, {"reserved": {0: 3 * _GB}, "after_chat": {0: 3 * _GB}}, True),
            (0.5, 8, {"reserved": {0: 3 * _GB}, "after_chat": {0: 3 * _GB}}, False),
            # The default share also holds the later role, so 21 GiB fit neither.
            (0.5, 21, {"reserved": {0: 3 * _GB}, "after_chat": {0: 3 * _GB}}, False),
        ],
    )
    def test_launch_for_chat_marks_a_fit_that_only_the_usable_share_limits(
        self, tmp_path, monkeypatch, usable, need_gib, kwargs, share_bound
    ) -> None:
        self._launch_window_needs(monkeypatch, need_gib)
        launch, _calls = self._chat_launch(
            tmp_path, monkeypatch, num_ctx=4096, usable=usable, **kwargs
        )
        assert launch.share_bound is share_bound

    @pytest.mark.parametrize(
        ("need_gib", "tight", "share_bound"),
        [(10, False, False), (18, True, True), (23.5, True, False)],
    )
    def test_a_chat_is_tight_only_where_its_launch_window_leaves_the_card(
        self, tmp_path, monkeypatch, need_gib, tight, share_bound
    ) -> None:
        self._launch_window_needs(monkeypatch, need_gib)
        launched, _calls = self._chat_launch(tmp_path, monkeypatch, num_ctx=4096, usable=0.5)
        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 24 * _GB)
        # Placement priced chat at a wider window than the launch uses.
        placement = Placement(
            instances=(InstancePlan(role=WorkerRole.CHAT, devices=(0,)),),
            unplaceable_roles=(),
            tight_roles={WorkerRole.CHAT: _GB},
        )

        _launches, refused, as_launched = planning_mod._launches_and_refusals(
            placement,
            [ModelPlacementInput(WorkerRole.CHAT, 20 * _GB, engine_fits=True)],
            {WorkerRole.CHAT: launched.model},
            {0: device},
            engines={WorkerRole.CHAT: LLAMA},
            unified_budget=None,
            chat_reservation=0,
            capacity={0: 24 * _GB},
            clean_box=False,
        )

        assert refused == {}
        assert (WorkerRole.CHAT in as_launched.tight_roles) is tight
        assert (WorkerRole.CHAT in as_launched.share_bound) is share_bound

    @staticmethod
    def _card_fit(
        monkeypatch,
        *,
        usable: float = 0.5,
        index: int = 0,
        need_gib: float = 4,
        reserved: dict[int, int] | None = None,
        after_chat: dict[int, int] | None = None,
    ) -> tuple[bool, bool]:
        """The card fit of a chat on card *index*: keeps every layer, and share bound."""
        TestBuildFleetWiring._launch_window_needs(monkeypatch, need_gib)
        monkeypatch.setattr(cfg, "usable_vram_fraction", usable)
        # The launch's target: the excluded share plus the roles that load after chat.
        later = (after_chat or {}).get(index, 0)
        target = planning_mod.fit_target_mib((1 - usable) * 24 * _GB, later)
        request = SimpleNamespace(
            fit_target_mib=(target,),
            model_path=Path("chat.gguf"),
            slots=1,
            mmproj=None,
            ubatch_size=None,
        )
        fit = planning_mod._chat_card_fit(
            request,
            (FleetDevice("CUDA", index, "gpu", 24 * _GB, 24 * _GB),),
            reserved or {},
            after_chat or {},
            ctx=4096,
            engine=LLAMA,
        )
        return fit.keeps_every_layer, fit.share_bound

    @pytest.mark.parametrize("usable", [0.9, 0.95, 1.0])
    def test_the_card_fit_is_empty_from_the_default_share_up(self, monkeypatch, usable) -> None:
        assert self._card_fit(monkeypatch, usable=usable) == (False, False)

    # Card 1 holds 8 GiB of roles that load before chat and 3 GiB that load after.
    @pytest.mark.parametrize(("need_gib", "expected"), [(0.5, (True, False)), (4, (False, True))])
    def test_the_card_fit_reads_the_roles_of_the_card_chat_is_on(
        self, monkeypatch, need_gib, expected
    ) -> None:
        fit = self._card_fit(
            monkeypatch,
            index=1,
            need_gib=need_gib,
            reserved={1: 11 * _GB},
            after_chat={1: 3 * _GB},
        )
        assert fit == expected

    def test_a_chat_its_window_clears_carries_no_share_mark(self, monkeypatch) -> None:
        self._launch_window_needs(monkeypatch, 10)
        placement = Placement(
            instances=(),
            unplaceable_roles=(),
            tight_roles={WorkerRole.CHAT: _GB},
            share_bound=frozenset({WorkerRole.CHAT}),
        )
        draft = SimpleNamespace(
            launch=SimpleNamespace(role=WorkerRole.CHAT),
            card_fit=planning_mod._CardFit(keeps_every_layer=True),
        )

        judged = planning_mod._as_launched(placement, [draft])

        assert judged.tight_roles == {}
        assert judged.share_bound == frozenset()

    def test_the_card_fit_asks_the_engine_for_the_launch_as_it_starts(self, monkeypatch) -> None:
        asked: list = []
        values = {
            "_disk_tensors": object(),
            "_role_gpu_layers": object(),
            "_role_flash": object(),
            "_role_kv_cache_type": object(),
            "_role_expert_offload": object(),
            "_role_mtp_layers": object(),
        }
        for name, value in values.items():
            monkeypatch.setattr(planning_mod, name, lambda *_a, _v=value, **_k: _v)
        monkeypatch.setattr(
            planning_mod, "MemoryRequest", lambda **kwargs: SimpleNamespace(**kwargs)
        )
        monkeypatch.setattr(cfg, "usable_vram_fraction", 0.5)
        engine = SimpleNamespace(
            estimate_memory=lambda request: (
                asked.append(request)
                or SimpleNamespace(size_known=True, device_bytes=_GB, host_bytes=0)
            )
        )
        request = SimpleNamespace(
            fit_target_mib=(12288,),
            model_path=Path("chat.gguf"),
            slots=3,
            mmproj=Path("mmproj.gguf"),
            ubatch_size=777,
        )

        planning_mod._chat_card_fit(
            request,
            (FleetDevice("CUDA", 0, "gpu", 24 * _GB, 24 * _GB),),
            {},
            {},
            ctx=4096,
            engine=engine,
        )

        assert [vars(sent) for sent in asked] == [
            {
                "model_path": Path("chat.gguf"),
                "ctx": 4096,
                "slots": 3,
                "mmproj_path": Path("mmproj.gguf"),
                "ubatch_size": 777,
                "gpu_layers": values["_role_gpu_layers"],
                "disk_tensors": values["_disk_tensors"],
                "flash_attn": values["_role_flash"],
                "kv_cache_type": values["_role_kv_cache_type"],
                "expert_offload": values["_role_expert_offload"],
                "mtp_layers": values["_role_mtp_layers"],
                "role": WorkerRole.CHAT,
            }
        ]

    def test_a_chat_launch_is_judged_at_its_own_window_slots_and_batch(
        self, tmp_path, monkeypatch
    ) -> None:
        asked: list = []

        def _estimate(*args, **kwargs):
            asked.append((args, kwargs))

        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        monkeypatch.setattr(planning_mod, "plan_sizing_is_unified", lambda engine: False)
        monkeypatch.setattr(planning_mod, "_chat_estimate", _estimate)
        launch, _calls = self._chat_launch(tmp_path, monkeypatch, num_ctx=4096, usable=0.5)

        def _flag(name: str) -> int:
            return int(launch.argv[launch.argv.index(name) + 1])

        judged = [(args, kwargs) for args, kwargs in asked if "ubatch_size" in kwargs]
        assert [(args[1], args[2], args[3], kwargs["ubatch_size"]) for args, kwargs in judged] == [
            (4096, _flag("--parallel"), LLAMA, _flag("--ubatch-size"))
        ]

    def test_launch_for_chat_carries_the_host_estimate_where_the_engine_fits(
        self, tmp_path, monkeypatch
    ) -> None:
        # The readback says chat spilled when the host holds more than this.
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        estimate = GgufVramEstimate(vram_bytes=4 * _GB, ram_bytes=900 << 20, unified_bytes=5 * _GB)
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", lambda *_a, **_k: estimate
        )
        monkeypatch.setattr(planning_mod, "plan_sizing_is_unified", lambda engine: False)
        launch, _calls = self._chat_launch(tmp_path, monkeypatch, num_ctx=None)
        assert launch.est_host_bytes == 900 << 20

    def test_launch_for_chat_under_a_user_offload_carries_no_host_estimate(
        self, tmp_path, monkeypatch
    ) -> None:
        # A numeric layer count stops the engine's fit: the host holds what the user asked.
        monkeypatch.setattr(cfg, "n_gpu_layers", 12)
        estimate = GgufVramEstimate(vram_bytes=4 * _GB, ram_bytes=900 << 20, unified_bytes=5 * _GB)
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", lambda *_a, **_k: estimate
        )
        monkeypatch.setattr(planning_mod, "plan_sizing_is_unified", lambda engine: False)
        launch, _calls = self._chat_launch(tmp_path, monkeypatch, num_ctx=None)
        assert launch.est_host_bytes == 0

    def test_launch_for_chat_unsized_by_the_estimator_carries_no_host_estimate(
        self, tmp_path, monkeypatch
    ) -> None:
        from lilbee.providers.base import ProviderError

        def _unsized(*_a, **_k):
            raise ProviderError("gguf-parser could not read the file")

        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _unsized)
        monkeypatch.setattr(planning_mod, "plan_sizing_is_unified", lambda engine: False)
        launch, _calls = self._chat_launch(tmp_path, monkeypatch, num_ctx=None)
        assert launch.est_host_bytes == 0

    def test_launch_for_chat_shares_one_kv_pool_capped_at_its_window(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        launch, _calls = self._chat_launch(tmp_path, monkeypatch, num_ctx=None)
        assert "--kv-unified" in launch.argv
        assert launch.argv[launch.argv.index("--kv-unified-per-slot") + 1] == "12288"
        slots = int(launch.argv[launch.argv.index("--parallel") + 1])
        assert launch.argv[launch.argv.index("--ctx-size") + 1] == str(12288 * slots)

    def test_launch_for_chat_on_shared_memory_leaves_the_fit_target_alone(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.engine_advertises", lambda _b, _flag: True
        )
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_chat_ctx", lambda *a, **k: 8192)
        monkeypatch.setattr(cfg, "num_ctx", None)
        device = FleetDevice("Metal", 0, "M3", 24 * _GB, 24 * _GB, unified=True)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0,))
        launch = planning_mod._launch_for(plan, "ref", {0: device}, engine=LLAMA)
        assert "--fit-target" not in launch.argv
        assert "--kv-unified" in launch.argv

    def test_launch_for_chat_on_an_engine_without_the_flags_sends_neither(
        self, tmp_path, monkeypatch
    ) -> None:
        # The cu121 cell's engine (upstream b9665) has no --kv-unified-per-slot.
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        launch, _calls = self._chat_launch(tmp_path, monkeypatch, num_ctx=None, advertised=False)
        for flag in ("--fit-target", "--kv-unified", "--kv-unified-per-slot"):
            assert flag not in launch.argv

    def test_launch_for_split_chat_sizes_ctx_against_each_cards_budget(
        self, tmp_path, monkeypatch
    ) -> None:
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(cfg, "num_ctx", None)
        seen: dict = {}

        def _fit(_model_path, *, slots, ratio, per_device_budget_bytes, **_k) -> int:
            # Only one full window fits (a tight split): more slots shrink the fit,
            # so the chooser keeps a single full-context sequence.
            seen.update(ratio=ratio, budgets=per_device_budget_bytes)
            return 5000 if slots == 1 else 4000

        monkeypatch.setattr("lilbee.providers.fleet.ctx.fit_split_ctx", _fit)
        d0 = FleetDevice("CUDA", 0, "gpu", 80 * _GB, 70 * _GB)
        d1 = FleetDevice("CUDA", 1, "gpu", 80 * _GB, 60 * _GB)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0, 1), tensor_split=(1, 1))
        launch = planning_mod._launch_for(plan, "ref", {0: d0, 1: d1}, engine=LLAMA)
        assert launch.ctx == 5000
        assert seen["ratio"] == (1, 1)
        # Each card's usable share of its own memory, not the summed pool.
        assert seen["budgets"] == [int(0.9 * (70 * _GB)), int(0.9 * (60 * _GB))]
        assert launch.slots == 1  # tight split: one full-context sequence
        assert launch.argv[launch.argv.index("--ctx-size") + 1] == str(5000)

    def test_launch_for_split_chat_serves_multiple_slots_when_headroom_holds_them(
        self, tmp_path, monkeypatch
    ) -> None:
        # A split whose cards hold several full windows serves that many agents
        # concurrently: the reel/multi-agent case on 2 big cards.
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(cfg, "num_ctx", None)

        # Every slot count still reaches the full window: 4 agents fit.
        monkeypatch.setattr("lilbee.providers.fleet.ctx.fit_split_ctx", lambda *_a, **_k: 65536)
        d0 = FleetDevice("CUDA", 0, "gpu", 143 * _GB, 130 * _GB)
        d1 = FleetDevice("CUDA", 1, "gpu", 143 * _GB, 130 * _GB)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0, 1), tensor_split=(1, 1))
        launch = planning_mod._launch_for(plan, "ref", {0: d0, 1: d1}, engine=LLAMA)
        assert launch.slots == planning_mod._CHAT_SLOTS  # all four full windows fit
        assert launch.ctx == 65536  # each agent keeps the full window
        # --ctx-size is the per-slot window times the slot count.
        total = 65536 * planning_mod._CHAT_SLOTS
        assert launch.argv[launch.argv.index("--ctx-size") + 1] == str(total)

    def test_launch_for_warns_on_oversize_network_fs_chat(self, tmp_path, monkeypatch, caplog):
        # A chat model served from a network volume that can't fit host RAM keeps
        # mmap, which can hang the load; warn to advise local staging.
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
        monkeypatch.setattr(planning_mod, "is_network_path", lambda _p: True)
        monkeypatch.setattr(planning_mod, "_weights_bytes", lambda _p: 200 * 10**9)
        monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: 100 * 10**9)
        device = FleetDevice("CUDA", 0, "gpu", 80 * _GB, 70 * _GB)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0,))
        with caplog.at_level("WARNING", logger="lilbee.providers.fleet.planning"):
            launch = planning_mod._launch_for(plan, "ref", {0: device}, engine=LLAMA)
        assert "network filesystem" in caplog.text.lower()
        assert "--no-mmap" not in launch.argv  # too big to malloc; mmap kept

    @pytest.mark.parametrize(
        ("help_line", "expected"),
        [
            ("-lm,   --load-mode MODE   model loading mode", ["--load-mode", "none"]),
            ("--mmap, --no-mmap   whether to memory-map model", ["--no-mmap"]),
            ("--port PORT   port to listen", []),
        ],
        ids=["load-mode-build", "no-mmap-build", "neither"],
    )
    def test_launch_for_network_fs_chat_sends_the_listed_no_mmap_flag(
        self, tmp_path, monkeypatch, help_line: str, expected: list[str]
    ) -> None:
        # A chat model on a network volume that fits RAM loads without mmap, with
        # the flag the binary lists: each build refuses the other's flag at startup.
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
        monkeypatch.setattr(planning_mod, "is_network_path", lambda _p: True)
        monkeypatch.setattr(planning_mod, "_weights_bytes", lambda _p: 10 * 10**9)
        monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: 100 * 10**9)
        monkeypatch.setattr(
            binary_mod.subprocess,
            "run",
            lambda *_a, **_k: SimpleNamespace(stdout=help_line, stderr=""),
        )
        device = FleetDevice("CUDA", 0, "gpu", 80 * _GB, 70 * _GB)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0,))
        launch = planning_mod._launch_for(plan, "ref", {0: device}, engine=LLAMA)
        got = [t for t in launch.argv if t in ("--no-mmap", "--load-mode", "none")]
        assert got == expected

    def test_launch_for_split_chat_subtracts_reserved_headroom(self, tmp_path, monkeypatch) -> None:
        # An embed/rerank server on a shared card leaves less room for the chat KV
        # than the card's usable share; sizing the split against that share over-commits
        # and OOMs at launch. The reservation is subtracted once per device, after the
        # usable fraction.
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(cfg, "num_ctx", None)
        seen: dict = {}

        def _fit(_model_path, *, per_device_budget_bytes, **_k) -> int:
            seen["budgets"] = per_device_budget_bytes
            return 5000

        monkeypatch.setattr("lilbee.providers.fleet.ctx.fit_split_ctx", _fit)
        d0 = FleetDevice("CUDA", 0, "gpu", 80 * _GB, 70 * _GB)
        d1 = FleetDevice("CUDA", 1, "gpu", 80 * _GB, 60 * _GB)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0, 1), tensor_split=(1, 1))
        planning_mod._launch_for(
            plan,
            "ref",
            {0: d0, 1: d1},
            reserved_by_device={0: 10 * _GB},
            engine=LLAMA,  # an embed server sits on card 0
        )
        # Card 0 is reduced by the 10 GiB embed server, once.
        assert seen["budgets"] == [int(0.9 * (70 * _GB)) - 10 * _GB, int(0.9 * (60 * _GB))]

    def test_launch_for_warns_on_pcie_split_chat(self, tmp_path, monkeypatch, caplog):
        # A chat model tensor-split across GPUs with no NVLink is all-reduce bound;
        # warn so the slow-generation cause is visible.
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(cfg, "num_ctx", None)
        monkeypatch.setattr(planning_mod, "host_lacks_nvlink", lambda: True)
        monkeypatch.setattr("lilbee.providers.fleet.ctx.fit_split_ctx", lambda *_a, **_k: 5000)
        d0 = FleetDevice("CUDA", 0, "gpu", 80 * _GB, 70 * _GB)
        d1 = FleetDevice("CUDA", 1, "gpu", 80 * _GB, 60 * _GB)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0, 1), tensor_split=(1, 1))
        with caplog.at_level("WARNING", logger="lilbee.providers.fleet.planning"):
            planning_mod._launch_for(plan, "ref", {0: d0, 1: d1}, engine=LLAMA)
        assert "nvlink" in caplog.text.lower()

    def test_a_plan_warns_once_for_each_network_chat_model(self, tmp_path, monkeypatch, caplog):
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
        monkeypatch.setattr(planning_mod, "is_network_path", lambda _p: True)
        monkeypatch.setattr(planning_mod, "_weights_bytes", lambda _p: 200 * 10**9)
        monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: 100 * 10**9)
        device = FleetDevice("CUDA", 0, "gpu", 80 * _GB, 70 * _GB)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0,))
        with (
            caplog.at_level("WARNING", logger="lilbee.providers.fleet.planning"),
            planning_mod._one_warning_per_plan(),
        ):
            for ref in ("ref-a", "ref-a", "ref-b"):
                planning_mod._launch_for(plan, ref, {0: device}, engine=LLAMA)
        lines = [r.getMessage() for r in caplog.records if "network filesystem" in r.getMessage()]
        assert [ln.split()[2] for ln in lines] == ["ref-a", "ref-b"]

    def test_a_plan_warns_once_for_each_split_of_a_chat_model(self, tmp_path, monkeypatch, caplog):
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(cfg, "num_ctx", None)
        monkeypatch.setattr(planning_mod, "host_lacks_nvlink", lambda: True)
        monkeypatch.setattr("lilbee.providers.fleet.ctx.fit_split_ctx", lambda *_a, **_k: 5000)
        devices = {
            index: FleetDevice("CUDA", index, "gpu", 80 * _GB, 70 * _GB) for index in range(3)
        }
        with (
            caplog.at_level("WARNING", logger="lilbee.providers.fleet.planning"),
            planning_mod._one_warning_per_plan(),
        ):
            for pair in ((0, 1), (0, 1), (1, 2)):
                plan = InstancePlan(role=WorkerRole.CHAT, devices=pair, tensor_split=(1, 1))
                planning_mod._launch_for(plan, "ref", devices, engine=LLAMA)
        lines = [r.getMessage() for r in caplog.records if "without NVLink" in r.getMessage()]
        assert [ln.split("GPUs ")[1].split(" on")[0] for ln in lines] == ["[0, 1]", "[1, 2]"]

    def test_non_chat_reservation_sums_per_device(self) -> None:
        instances = [
            InstancePlan(role=WorkerRole.CHAT, devices=(0, 1), tensor_split=(1, 1)),
            InstancePlan(role=WorkerRole.EMBED, devices=(0,)),
            InstancePlan(role=WorkerRole.EMBED, devices=(0,), replica=1),
            InstancePlan(role=WorkerRole.RERANK, devices=(1,)),
        ]
        inputs = [
            ModelPlacementInput(WorkerRole.CHAT, 40 * _GB),
            ModelPlacementInput(WorkerRole.EMBED, 3 * _GB),
            ModelPlacementInput(WorkerRole.RERANK, 2 * _GB),
        ]
        reserved = planning_mod._non_chat_reservation(instances, inputs)
        # Chat is excluded (it sizes its own weights); two embed replicas stack on card 0.
        assert reserved == {0: 6 * _GB, 1: 2 * _GB}

    def test_non_chat_reservation_excludes_chats_co_tenants(self) -> None:
        # A co-tenant vision is evicted while chat is resident, so its VRAM must not
        # be held back from the chat shard's KV; only the pinned embed is reserved.
        instances = [
            InstancePlan(role=WorkerRole.CHAT, devices=(0,)),
            InstancePlan(role=WorkerRole.VISION, devices=(0,)),
            InstancePlan(role=WorkerRole.EMBED, devices=(0,)),
        ]
        inputs = [
            ModelPlacementInput(WorkerRole.CHAT, 40 * _GB),
            ModelPlacementInput(WorkerRole.VISION, 6 * _GB),
            ModelPlacementInput(WorkerRole.EMBED, 3 * _GB),
        ]
        reserved = planning_mod._non_chat_reservation(
            instances, inputs, (frozenset({WorkerRole.CHAT}), frozenset({WorkerRole.VISION}))
        )
        assert reserved == {0: 3 * _GB}

    def test_non_chat_reservation_charges_chats_class_mates(self) -> None:
        # Rerank stays loaded beside chat (one class), so its VRAM is held back from
        # the chat shard's KV; only the evicted vision is not.
        instances = [
            InstancePlan(role=WorkerRole.CHAT, devices=(0,)),
            InstancePlan(role=WorkerRole.RERANK, devices=(0,)),
            InstancePlan(role=WorkerRole.VISION, devices=(0,)),
        ]
        inputs = [
            ModelPlacementInput(WorkerRole.CHAT, 40 * _GB),
            ModelPlacementInput(WorkerRole.RERANK, 2 * _GB),
            ModelPlacementInput(WorkerRole.VISION, 6 * _GB),
        ]
        reserved = planning_mod._non_chat_reservation(
            instances,
            inputs,
            (frozenset({WorkerRole.CHAT, WorkerRole.RERANK}), frozenset({WorkerRole.VISION})),
        )
        assert reserved == {0: 2 * _GB}

    def test_non_chat_reservation_charges_a_co_tenant_group_without_chat(self) -> None:
        # A vision/rerank swap group that excludes chat runs behind its own process
        # and can be resident beside a chat shard, so its members are charged (not
        # treated as chat's to reclaim); only chat itself is excluded.
        instances = [
            InstancePlan(role=WorkerRole.CHAT, devices=(0,)),
            InstancePlan(role=WorkerRole.VISION, devices=(0,)),
            InstancePlan(role=WorkerRole.RERANK, devices=(0,)),
            InstancePlan(role=WorkerRole.EMBED, devices=(0,)),
        ]
        inputs = [
            ModelPlacementInput(WorkerRole.CHAT, 40 * _GB),
            ModelPlacementInput(WorkerRole.VISION, 6 * _GB),
            ModelPlacementInput(WorkerRole.RERANK, 2 * _GB),
            ModelPlacementInput(WorkerRole.EMBED, 3 * _GB),
        ]
        reserved = planning_mod._non_chat_reservation(
            instances, inputs, (frozenset({WorkerRole.VISION}), frozenset({WorkerRole.RERANK}))
        )
        assert reserved == {0: (6 + 2 + 3) * _GB}

    def test_launch_for_pinned_multi_card_chat_runs_one_slot(self, tmp_path, monkeypatch) -> None:
        # A cfg.num_ctx pin skips the fit, but a multi-card chat still serves one slot
        # so --ctx-size matches the single-sequence footprint the planner reserved.
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(cfg, "num_ctx", 8192)

        def _fail(*_a, **_k) -> int:
            raise AssertionError("fit_split_ctx must not run when cfg.num_ctx pins the context")

        monkeypatch.setattr("lilbee.providers.fleet.ctx.fit_split_ctx", _fail)
        d0 = FleetDevice("CUDA", 0, "gpu", 80 * _GB, 70 * _GB)
        d1 = FleetDevice("CUDA", 1, "gpu", 80 * _GB, 60 * _GB)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0, 1), tensor_split=(1, 1))
        launch = planning_mod._launch_for(plan, "ref", {0: d0, 1: d1}, engine=LLAMA)
        assert launch.ctx == 8192
        assert launch.slots == planning_mod._SPLIT_CHAT_SLOTS

    def _launch_role(self, tmp_path, monkeypatch, role: WorkerRole, ctx: int = 4096) -> list[str]:
        return self._launch_for_role(tmp_path, monkeypatch, role, ctx).argv

    def test_launch_for_chat_sets_flash_and_cache_type(self, tmp_path, monkeypatch) -> None:
        from lilbee.core.config.enums import KvCacheType

        monkeypatch.setattr(cfg, "flash_attention", None)
        monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q8_0)
        argv = self._launch_role(tmp_path, monkeypatch, WorkerRole.CHAT)
        assert argv[argv.index("--flash-attn") + 1] == "on"
        assert argv[argv.index("--cache-type-k") + 1] == "q8_0"
        assert argv[argv.index("--cache-type-v") + 1] == "q8_0"
        assert "--batch-size" not in argv  # chat is not an embedding role
        assert "--threads" not in argv

    def test_launch_for_chat_f16_omits_cache_type(self, tmp_path, monkeypatch) -> None:
        from lilbee.core.config.enums import KvCacheType

        monkeypatch.setattr(cfg, "flash_attention", False)
        monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.F16)
        argv = self._launch_role(tmp_path, monkeypatch, WorkerRole.CHAT)
        assert argv[argv.index("--flash-attn") + 1] == "off"
        assert "--cache-type-k" not in argv

    @pytest.mark.parametrize("role", [WorkerRole.EMBED, WorkerRole.RERANK])
    def test_launch_for_embed_roles_raise_batch_to_ctx(self, tmp_path, monkeypatch, role) -> None:
        argv = self._launch_role(tmp_path, monkeypatch, role, ctx=8192)
        # full-context embeddings: both batch and ubatch raised (server caps at ubatch)
        assert argv[argv.index("--batch-size") + 1] == "8192"
        assert argv[argv.index("--ubatch-size") + 1] == "8192"
        assert "--flash-attn" not in argv  # embedding path applies no flash attn
        assert "--cache-type-k" not in argv

    def test_chat_on_a_discrete_card_raises_the_micro_batch_and_reuses_prompts(
        self, tmp_path, monkeypatch
    ) -> None:
        argv = self._launch_role(tmp_path, monkeypatch, WorkerRole.CHAT)
        assert argv[argv.index("--ubatch-size") + 1] == "1024"
        assert "--batch-size" not in argv
        assert argv[argv.index("--cache-reuse") + 1] == "256"

    @pytest.mark.parametrize("role", [WorkerRole.EMBED, WorkerRole.RERANK, WorkerRole.VISION])
    def test_other_roles_send_no_prompt_reuse_and_no_chat_micro_batch(
        self, tmp_path, monkeypatch, role
    ) -> None:
        argv = self._launch_role(tmp_path, monkeypatch, role, ctx=8192)
        assert "--cache-reuse" not in argv
        assert argv.count("--ubatch-size") <= 1
        if "--ubatch-size" in argv:
            assert argv[argv.index("--ubatch-size") + 1] == "8192"

    def test_chat_on_shared_memory_keeps_the_engine_micro_batch(
        self, tmp_path, monkeypatch
    ) -> None:
        device = FleetDevice("Metal", 0, "gpu", 24 * _GB, 23 * _GB, unified=True)
        argv = self._launch_for_role(
            tmp_path, monkeypatch, WorkerRole.CHAT, device=device, unified_budget=16 * _GB
        ).argv
        assert "--ubatch-size" not in argv
        assert argv[argv.index("--cache-reuse") + 1] == "256"

    def test_chat_with_no_layer_on_a_card_keeps_the_engine_micro_batch(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "n_gpu_layers", 0)
        argv = self._launch_role(tmp_path, monkeypatch, WorkerRole.CHAT)
        assert "--ubatch-size" not in argv

    def test_every_role_turns_the_web_page_off(self, tmp_path, monkeypatch) -> None:
        for role in (WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK, WorkerRole.VISION):
            argv = self._launch_role(tmp_path, monkeypatch, role)
            assert argv.count("--no-webui") == 1, role

    def _moe_launch(self, tmp_path, monkeypatch, **kwargs):
        monkeypatch.setattr(
            "lilbee.providers.gguf_meta.read_expert_tensor_names",
            lambda _path, _count: ("blk.0.ffn_up_exps.weight",),
        )
        monkeypatch.setattr(cfg, "cpu_moe", False)
        monkeypatch.setattr(cfg, "n_cpu_moe", kwargs.pop("n_cpu_moe", 4))
        monkeypatch.setattr(planning_mod, "usable_vram_fraction", lambda: 0.5)
        kwargs.setdefault("est_vram_bytes", 4 * _GB)
        return self._launch_for_role(
            tmp_path, monkeypatch, WorkerRole.CHAT, meta={"expert_count": "8"}, **kwargs
        )

    def test_offloaded_experts_get_the_spare_card_memory_as_a_cache(
        self, tmp_path, monkeypatch
    ) -> None:
        launch = self._moe_launch(tmp_path, monkeypatch)
        # 23 GiB free at half usable, less 4 GiB estimated and 1 GiB fit margin.
        spare_mib = (23 * _GB // 2 - 4 * _GB - 1024 * 1024**2) // 1024**2
        assert spare_mib == 6656
        assert launch.argv[launch.argv.index("--moe-cache-mib") + 1] == str(spare_mib)
        assert launch.est_vram_bytes == 4 * _GB + spare_mib * 1024**2

    def test_the_launch_keeps_the_same_experts_in_system_memory_as_the_estimate(
        self, tmp_path, monkeypatch
    ) -> None:
        from lilbee.providers.fleet.adapters import expert_offload_patterns, override_tensor_value

        launch = self._moe_launch(tmp_path, monkeypatch)
        names = ("blk.0.ffn_up_exps.weight",)
        patterns = expert_offload_patterns(names, cpu_moe=False, n_cpu_moe=4)
        assert patterns
        assert launch.argv[launch.argv.index("--override-tensor") + 1] == override_tensor_value(
            patterns
        )
        assert "--cpu-moe" not in launch.argv
        assert "--n-cpu-moe" not in launch.argv

    def test_no_expert_cache_without_an_offload(self, tmp_path, monkeypatch) -> None:
        launch = self._moe_launch(tmp_path, monkeypatch, n_cpu_moe=None)
        assert "--moe-cache-mib" not in launch.argv
        assert launch.est_vram_bytes == 4 * _GB

    def test_no_expert_cache_on_shared_memory(self, tmp_path, monkeypatch) -> None:
        device = FleetDevice("Metal", 0, "gpu", 24 * _GB, 23 * _GB, unified=True)
        launch = self._moe_launch(tmp_path, monkeypatch, device=device, unified_budget=16 * _GB)
        assert "--moe-cache-mib" not in launch.argv

    def test_no_expert_cache_when_the_estimate_leaves_no_spare(self, tmp_path, monkeypatch) -> None:
        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 8 * _GB)
        launch = self._moe_launch(tmp_path, monkeypatch, device=device)
        assert "--moe-cache-mib" not in launch.argv

    def test_no_expert_cache_when_the_launch_has_no_estimate(self, tmp_path, monkeypatch) -> None:
        launch = self._moe_launch(tmp_path, monkeypatch, est_vram_bytes=None)
        assert "--moe-cache-mib" not in launch.argv

    def test_no_expert_cache_when_no_layer_is_on_the_card(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "n_gpu_layers", 0)
        launch = self._moe_launch(tmp_path, monkeypatch)
        assert "--moe-cache-mib" not in launch.argv

    def test_roles_reserved_before_chat_shrink_the_expert_cache(
        self, tmp_path, monkeypatch
    ) -> None:
        launch = self._moe_launch(tmp_path, monkeypatch, reserved_by_device={0: 3 * _GB})
        assert launch.argv[launch.argv.index("--moe-cache-mib") + 1] == "3584"

    def test_roles_reserved_after_chat_shrink_the_expert_cache(self, tmp_path, monkeypatch) -> None:
        launch = self._moe_launch(tmp_path, monkeypatch, reserved_after_chat={0: 2 * _GB})
        assert launch.argv[launch.argv.index("--moe-cache-mib") + 1] == "4608"

    @pytest.mark.parametrize("role", [WorkerRole.EMBED, WorkerRole.RERANK, WorkerRole.VISION])
    def test_only_chat_gets_an_expert_cache(self, tmp_path, monkeypatch, role) -> None:
        monkeypatch.setattr(
            "lilbee.providers.gguf_meta.read_expert_tensor_names",
            lambda _path, _count: ("blk.0.ffn_up_exps.weight",),
        )
        monkeypatch.setattr(cfg, "cpu_moe", False)
        monkeypatch.setattr(cfg, "n_cpu_moe", 4)
        monkeypatch.setattr(planning_mod, "usable_vram_fraction", lambda: 0.5)
        launch = self._launch_for_role(
            tmp_path, monkeypatch, role, meta={"expert_count": "8"}, est_vram_bytes=4 * _GB
        )
        assert "--override-tensor" in launch.argv
        assert "--moe-cache-mib" not in launch.argv

    def test_a_shared_memory_card_without_a_budget_keeps_the_engine_micro_batch(
        self, tmp_path, monkeypatch
    ) -> None:
        device = FleetDevice("Metal", 0, "gpu", 24 * _GB, 23 * _GB, unified=True)
        argv = self._launch_for_role(
            tmp_path, monkeypatch, WorkerRole.CHAT, device=device, unified_budget=None
        ).argv
        assert "--ubatch-size" not in argv

    def _launch_for_role(
        self,
        tmp_path,
        monkeypatch,
        role: WorkerRole,
        ctx: int = 4096,
        meta: dict[str, str] | None = None,
        device: FleetDevice | None = None,
        unified_budget: int | None = None,
        est_vram_bytes: int | None = None,
        reserved_by_device: dict[int, int] | None = None,
        reserved_after_chat: dict[int, int] | None = None,
    ):
        model = tmp_path / "m.gguf"
        # The engine reads a header only from a file that starts with the GGUF magic.
        model.write_bytes((b"GGUF" if meta else b"") + b"x" * 1000)
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path",
            lambda _r: model,
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: meta or {}
        )
        monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: Path("/m/mmproj.gguf"))
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: ctx)
        monkeypatch.setattr(planning_mod, "_aux_role_ctx", lambda _r, _p, _m: ctx)
        device = device or FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        plan = InstancePlan(role=role, devices=(0,))
        return planning_mod._launch_for(
            plan,
            "ref",
            {0: device},
            unified_budget=unified_budget,
            est_vram_bytes=est_vram_bytes,
            reserved_by_device=reserved_by_device,
            reserved_after_chat=reserved_after_chat,
            engine=LLAMA,
        )

    def test_launch_for_chat_records_the_trained_window(self, tmp_path, monkeypatch) -> None:
        launch = self._launch_for_role(
            tmp_path, monkeypatch, WorkerRole.CHAT, meta={"context_length": "2048"}
        )
        assert launch.trained_ctx == 2048

    def test_launch_for_chat_without_a_header_window_records_none(
        self, tmp_path, monkeypatch
    ) -> None:
        launch = self._launch_for_role(tmp_path, monkeypatch, WorkerRole.CHAT)
        assert launch.trained_ctx == 0

    def test_launch_for_chat_with_an_unreadable_header_window_records_none(
        self, tmp_path, monkeypatch
    ) -> None:
        launch = self._launch_for_role(
            tmp_path, monkeypatch, WorkerRole.CHAT, meta={"context_length": "junk"}
        )
        assert launch.trained_ctx == 0

    @pytest.mark.parametrize(
        ("meta", "expected"),
        [
            ({"context_length": "4096"}, 4096),
            ({"context_length": "1"}, 1),
            ({"context_length": "0"}, None),
            ({"context_length": "junk"}, None),
            ({}, None),
            (None, None),
        ],
    )
    def test_trained_chat_window_reads_the_header_value(self, meta, expected) -> None:
        assert planning_mod._trained_chat_window(Path("m.gguf"), meta) == expected

    @pytest.mark.parametrize(
        ("num_ctx_max", "meta", "expected"),
        [
            (None, {"context_length": "junk"}, None),
            (None, {"context_length": "1"}, 1),
            (2048, {"context_length": "4096"}, 2048),
            (8192, {"context_length": "4096"}, 4096),
        ],
    )
    def test_known_chat_ceiling_is_the_smaller_positive_limit(
        self, monkeypatch, num_ctx_max, meta, expected
    ) -> None:
        monkeypatch.setattr(cfg, "num_ctx_max", num_ctx_max)
        assert planning_mod._known_chat_ceiling(Path("m.gguf"), meta) == expected

    def test_launch_for_embed_does_not_record_a_trained_window(self, tmp_path, monkeypatch) -> None:
        launch = self._launch_for_role(
            tmp_path, monkeypatch, WorkerRole.EMBED, meta={"context_length": "2048"}
        )
        assert launch.trained_ctx == 0

    @pytest.mark.parametrize("role", [WorkerRole.EMBED, WorkerRole.RERANK])
    def test_launch_for_embed_roles_set_token_cap(self, tmp_path, monkeypatch, role) -> None:
        from lilbee.providers.engine_params import _EMBED_CTX_MARGIN

        launch = self._launch_for_role(tmp_path, monkeypatch, role, ctx=8192)
        # Truncate a few tokens below the per-slot ctx so the server's re-added BOS fits.
        assert launch.token_cap == 8192 - _EMBED_CTX_MARGIN

    @pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.VISION])
    def test_launch_for_non_embed_roles_have_no_token_cap(
        self, tmp_path, monkeypatch, role
    ) -> None:
        launch = self._launch_for_role(tmp_path, monkeypatch, role)
        assert launch.token_cap is None

    def test_planned_embed_token_cap_matches_the_launch(self, tmp_path, monkeypatch) -> None:
        """The cap the chunker bounds to is the cap the embed launch will serve."""
        from lilbee.providers import engine_params

        launch = self._launch_for_role(tmp_path, monkeypatch, WorkerRole.EMBED, ctx=512)
        monkeypatch.setattr(engine_params, "resolve_model_path", lambda _r: tmp_path / "m.gguf")
        assert (
            planning_mod.planned_embed_token_cap("org/repo/m.gguf", engine=LLAMA)
            == launch.token_cap
            == 504
        )

    def test_planned_embed_token_cap_follows_a_recorded_downshift(
        self, tmp_path, monkeypatch
    ) -> None:
        """The retry after a load OOM halves the embed window, and so does the planned cap."""
        from lilbee.providers import engine_params
        from lilbee.providers.engine_params import _EMBED_CTX_MARGIN

        monkeypatch.setattr(planning_mod, "_ctx_downshift_store", planning_mod._CtxDownshiftStore())
        assert planning_mod.record_ctx_downshift(WorkerRole.EMBED)
        launch = self._launch_for_role(tmp_path, monkeypatch, WorkerRole.EMBED, ctx=8192)
        monkeypatch.setattr(engine_params, "resolve_model_path", lambda _r: tmp_path / "m.gguf")
        planned = planning_mod.planned_embed_token_cap("org/repo/m.gguf", engine=LLAMA)
        assert planned == launch.token_cap == 4096 - _EMBED_CTX_MARGIN

    def test_planned_embed_token_cap_is_none_for_an_unresolvable_ref(self, monkeypatch) -> None:
        from lilbee.providers import engine_params
        from lilbee.providers.base import ProviderError

        def _missing(_ref: str) -> Path:
            raise ProviderError("not installed")

        monkeypatch.setattr(engine_params, "resolve_model_path", _missing)
        assert planning_mod.planned_embed_token_cap("org/repo/missing.gguf", engine=LLAMA) is None

    def test_launch_for_vision_leaves_the_thread_count_to_the_engine(
        self, tmp_path, monkeypatch
    ) -> None:
        """os.cpu_count() counts SMT siblings, efficiency cores and the host's cores
        inside a cgroup-limited container. llama.cpp counts physical math cores and
        skips efficiency cores deliberately, so the override was strictly worse
        informed than the default it replaced.
        """
        argv = self._launch_role(tmp_path, monkeypatch, WorkerRole.VISION)
        assert "--threads" not in argv
        assert "--threads-batch" not in argv
        assert "--batch-size" not in argv

    def test_launch_for_vision_enables_flash_attn(self, tmp_path, monkeypatch) -> None:
        # Vision OCR pages are slow without flash attention; the in-process path
        # enables it for vision, so the fleet must too (no KV quant either side).
        monkeypatch.setattr(cfg, "flash_attention", None)
        argv = self._launch_role(tmp_path, monkeypatch, WorkerRole.VISION)
        assert argv[argv.index("--flash-attn") + 1] == "on"
        assert "--cache-type-k" not in argv  # vision applies no KV quant, like the oracle
        monkeypatch.setattr(cfg, "flash_attention", False)
        argv = self._launch_role(tmp_path, monkeypatch, WorkerRole.VISION)
        assert argv[argv.index("--flash-attn") + 1] == "off"

    def _launch_rerank(self, tmp_path, monkeypatch, arch: str | None, **tokenizer: str):
        model = tmp_path / "r.gguf"
        model.write_bytes(GGUF_MAGIC + b"x" * 1000)
        meta = {"architecture": arch, **tokenizer} if arch is not None else {}
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: meta
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        plan = InstancePlan(role=WorkerRole.RERANK, devices=(0,))
        return planning_mod._launch_for(plan, "ref", {0: device}, engine=LLAMA)

    def test_launch_for_rerank_decoder_arch_serves_generatively(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "reranker_type", RerankerType.AUTO)
        monkeypatch.setattr(cfg, "flash_attention", None)
        launch = self._launch_rerank(tmp_path, monkeypatch, "qwen3")
        assert launch.rerank_mode is RerankMode.LLM
        assert "--jinja" in launch.argv
        assert "--pooling" not in launch.argv
        assert "--batch-size" not in launch.argv  # generative, not pooled embeddings
        assert launch.token_cap is None  # LLM path relies on ctx headroom, no truncation
        assert launch.argv[launch.argv.index("--flash-attn") + 1] == "on"

    def test_launch_for_rerank_encoder_arch_stays_cross_encoder(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "reranker_type", RerankerType.AUTO)
        launch = self._launch_rerank(tmp_path, monkeypatch, "bert")
        assert launch.rerank_mode is RerankMode.CROSS_ENCODER
        assert launch.argv[launch.argv.index("--pooling") + 1] == "rank"
        assert "--batch-size" in launch.argv
        assert "--jinja" not in launch.argv

    def test_launch_for_a_cross_encoder_carries_the_pair_layout_of_its_gguf(
        self, tmp_path, monkeypatch
    ) -> None:
        from lilbee.providers.fleet.rerank_pair import RerankPair

        monkeypatch.setattr(cfg, "reranker_type", RerankerType.AUTO)
        facts = {"tokenizer_model": "t5", "bos_token_id": "0", "eos_token_id": "2"}
        launch = self._launch_rerank(tmp_path, monkeypatch, "bert", **facts)
        assert launch.rerank_pair == RerankPair(head=(0,), middle=(2, 2), tail=(2,))

    def test_launch_for_a_decoder_served_as_a_cross_encoder_carries_its_rerank_template(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "reranker_type", RerankerType.CROSS_ENCODER)
        facts = {"tokenizer_model": "gpt2", "bos_token_id": "1", "eos_token_id": "2"}
        template = "{query} against {document}"
        launch = self._launch_rerank(
            tmp_path, monkeypatch, "qwen3", rerank_template=template, **facts
        )
        assert launch.rerank_pair is not None
        assert launch.rerank_pair.template == template

    def test_launch_for_an_llm_reranker_carries_no_pair_layout(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "reranker_type", RerankerType.AUTO)
        facts = {"tokenizer_model": "gpt2", "bos_token_id": "1", "eos_token_id": "2"}
        launch = self._launch_rerank(tmp_path, monkeypatch, "qwen3", **facts)
        assert launch.rerank_pair is None

    def test_launch_for_rerank_override_forces_llm_on_encoder(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "reranker_type", RerankerType.LLM)
        launch = self._launch_rerank(tmp_path, monkeypatch, "bert")
        assert launch.rerank_mode is RerankMode.LLM
        assert "--jinja" in launch.argv

    def test_launch_for_llm_rerank_parallel_matches_fanout(self, tmp_path, monkeypatch) -> None:
        from lilbee.providers.fleet.adapters import LLM_RERANK_CONCURRENCY

        # a 24 GiB card + the autouse fixed-footprint estimator => the full fan-out fits
        monkeypatch.setattr(cfg, "reranker_type", RerankerType.AUTO)
        launch = self._launch_rerank(tmp_path, monkeypatch, "qwen3")
        assert launch.argv[launch.argv.index("--parallel") + 1] == str(LLM_RERANK_CONCURRENCY)

    def test_estimate_role_rerank_threads_llm_mode_to_slots(self, tmp_path, monkeypatch) -> None:
        model = tmp_path / "r.gguf"
        model.write_bytes(GGUF_MAGIC + b"x" * 1000)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata",
            lambda _p: {"architecture": "qwen3"},
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda *a, **k: 1024)
        monkeypatch.setattr(cfg, "reranker_type", RerankerType.AUTO)
        captured: dict[str, object] = {}

        def _fake_slots(role, path, ctx, **kw):
            captured["rerank_mode"] = kw.get("rerank_mode")
            return 8

        monkeypatch.setattr(planning_mod, "_slots_for", _fake_slots)
        planning_mod._estimate_role(WorkerRole.RERANK, "ref", engine=LLAMA)
        assert captured["rerank_mode"] is RerankMode.LLM

    def test_role_ctx_rerank_llm_uses_llm_rerank_ctx(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "reranker_type", RerankerType.LLM)
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_llm_rerank_ctx", lambda _m, _p: 1024
        )
        ctx = planning_mod._role_ctx(
            WorkerRole.RERANK, tmp_path / "r.gguf", {"architecture": "qwen3"}, engine=LLAMA
        )
        assert ctx == 1024

    def test_resolve_llm_rerank_ctx_adds_query_headroom(self, tmp_path, monkeypatch) -> None:
        from lilbee.providers import engine_params

        monkeypatch.setattr(cfg, "chunk_size", 512)
        monkeypatch.setattr(engine_params, "train_ctx_from_meta", lambda *a, **k: 40960)
        ctx = engine_params.resolve_llm_rerank_ctx({"architecture": "qwen3"}, tmp_path / "m.gguf")
        assert ctx == 512 + engine_params._LLM_RERANK_HEADROOM

    def test_resolve_llm_rerank_ctx_capped_by_train_ctx(self, tmp_path, monkeypatch) -> None:
        from lilbee.providers import engine_params

        monkeypatch.setattr(cfg, "chunk_size", 512)
        monkeypatch.setattr(engine_params, "train_ctx_from_meta", lambda *a, **k: 600)
        assert engine_params.resolve_llm_rerank_ctx({}, tmp_path / "m.gguf") == 600

    def test_plan_all_launches_resolves_devices_and_plans(self, monkeypatch) -> None:
        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([device], "Available devices:\n", spoke_protocol=True),
        )
        monkeypatch.setattr(
            planning_mod,
            "_server_model_inputs",
            lambda *_roles, **_kw: (
                [ModelPlacementInput(WorkerRole.CHAT, 5 * _GB)],
                {WorkerRole.CHAT: "ref"},
                0,
                {},
            ),
        )
        monkeypatch.setattr(
            planning_mod,
            "plan_placement",
            lambda inputs, devices, *, estimate_peak, unified_budget=None, **_kw: Placement(
                instances=(InstancePlan(WorkerRole.CHAT, (0,)),), unplaceable_roles=()
            ),
        )
        sentinel = MagicMock()
        monkeypatch.setattr(planning_mod, "_draft_launch", _drafted(lambda *a, **kw: sentinel))
        assert planning_mod.plan_all_launches(
            engines=engines_for_all_roles(LLAMA)
        ) == planning_mod.FleetPlan((sentinel,))

    def test_plan_all_launches_carries_skipped_not_installed(self, monkeypatch) -> None:
        # The plan surfaces a configured-but-missing chat model so the provider's
        # warm path can fail with a named reason instead of spinning.
        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([device], "Available devices:\n", spoke_protocol=True),
        )
        monkeypatch.setattr(
            planning_mod,
            "_server_model_inputs",
            lambda *_roles, **_kw: (
                [ModelPlacementInput(WorkerRole.EMBED, 1 * _GB)],
                {WorkerRole.EMBED: "eref"},
                0,
                {WorkerRole.CHAT: "org/repo/missing-chat.gguf"},
            ),
        )
        monkeypatch.setattr(
            planning_mod,
            "plan_placement",
            lambda inputs, devices, *, estimate_peak, unified_budget=None, **_kw: Placement(
                instances=(InstancePlan(WorkerRole.EMBED, (0,)),), unplaceable_roles=()
            ),
        )
        monkeypatch.setattr(planning_mod, "_draft_launch", _drafted(lambda *a, **kw: MagicMock()))
        plan = planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))
        assert plan.skipped_not_installed == {WorkerRole.CHAT: "org/repo/missing-chat.gguf"}

    def test_plan_all_launches_drops_a_chat_launch_with_an_unusable_window(
        self, monkeypatch, caplog
    ) -> None:
        # A chat window the fit collapsed to the floor cannot hold any grounded
        # prompt; serving it defers the failure to query time, so the launch is
        # dropped and the reason recorded with the numbers.
        import logging

        from lilbee.providers.engine_params import min_usable_chat_ctx
        from lilbee.providers.fleet.launch import InstanceLaunch

        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([device], "Available devices:\n", spoke_protocol=True),
        )
        monkeypatch.setattr(
            planning_mod,
            "_server_model_inputs",
            lambda *_roles, **_kw: (
                [ModelPlacementInput(WorkerRole.CHAT, 5 * _GB)],
                {WorkerRole.CHAT: "org/repo/chat.gguf"},
                0,
                {},
            ),
        )
        monkeypatch.setattr(
            planning_mod,
            "plan_placement",
            lambda inputs, devices, *, estimate_peak, unified_budget=None, **_kw: Placement(
                instances=(InstancePlan(WorkerRole.CHAT, (0,)),), unplaceable_roles=()
            ),
        )
        collapsed = InstanceLaunch(
            role=WorkerRole.CHAT, argv=[], env_overrides={}, model="org/repo/chat.gguf", ctx=512
        )
        monkeypatch.setattr(planning_mod, "_draft_launch", _drafted(lambda *a, **kw: collapsed))
        monkeypatch.setattr(cfg, "num_ctx", None)

        with caplog.at_level(logging.WARNING, logger="lilbee.providers.fleet.planning"):
            plan = planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))

        assert plan.launches == ()
        reason = plan.refused_roles[WorkerRole.CHAT]
        assert "512" in reason
        assert str(min_usable_chat_ctx()) in reason
        assert "org/repo/chat.gguf" in reason
        assert reason in caplog.text

    def test_a_reranker_on_a_build_without_pooling_is_refused_and_chat_still_plans(
        self, monkeypatch
    ) -> None:
        from lilbee.providers.engine_params import min_usable_chat_ctx
        from lilbee.providers.fleet import adapters as adapters_mod
        from lilbee.providers.fleet.adapters import ROLE_SPECS, build_server_argv
        from lilbee.providers.fleet.launch import InstanceLaunch

        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([device], "Available devices:\n", spoke_protocol=True),
        )
        refs = {WorkerRole.CHAT: "org/repo/chat.gguf", WorkerRole.RERANK: "org/repo/rank.gguf"}
        monkeypatch.setattr(
            planning_mod,
            "_server_model_inputs",
            lambda *_roles, **_kw: (
                [
                    ModelPlacementInput(WorkerRole.CHAT, 5 * _GB),
                    ModelPlacementInput(WorkerRole.RERANK, 1 * _GB),
                ],
                refs,
                0,
                {},
            ),
        )
        monkeypatch.setattr(
            planning_mod,
            "plan_placement",
            lambda inputs, devices, *, estimate_peak, unified_budget=None, **_kw: Placement(
                instances=(
                    InstancePlan(WorkerRole.RERANK, (0,)),
                    InstancePlan(WorkerRole.CHAT, (0,)),
                ),
                unplaceable_roles=(),
            ),
        )
        # The build lists no --pooling; the stand-in runs the real argv builder per role.
        monkeypatch.setattr(adapters_mod, "engine_help", lambda _binary: "  --model X  the model\n")

        def launch_with_real_argv(plan, model, *_a, **_kw):
            argv = build_server_argv(
                binary=Path("/bin/llama-server"),
                spec=ROLE_SPECS[plan.role],
                model_path=Path("/m.gguf"),
                devices=(0,),
                n_gpu_layers=-1,
                slots=1,
                ctx_per_slot=512,
            )
            return InstanceLaunch(
                role=plan.role,
                argv=argv,
                env_overrides={},
                model=model,
                ctx=min_usable_chat_ctx() * 4,
            )

        monkeypatch.setattr(planning_mod, "_draft_launch", _drafted(launch_with_real_argv))
        monkeypatch.setattr(cfg, "num_ctx", None)

        plan = planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))

        assert [launch.role for launch in plan.launches] == [WorkerRole.CHAT]
        assert set(plan.refused_roles) == {WorkerRole.RERANK}
        assert "does not list --pooling" in full_text(plan.refused_roles[WorkerRole.RERANK])

    def test_a_refused_chat_keeps_planning_the_roles_placed_after_it(self, monkeypatch) -> None:
        from lilbee.providers.engine_params import min_usable_chat_ctx

        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([device], "Available devices:\n", spoke_protocol=True),
        )
        refs = {
            WorkerRole.CHAT: "org/repo/chat.gguf",
            WorkerRole.EMBED: "org/repo/embed.gguf",
            WorkerRole.RERANK: "org/repo/rank.gguf",
        }
        monkeypatch.setattr(
            planning_mod,
            "_server_model_inputs",
            lambda *_roles, **_kw: (
                [
                    ModelPlacementInput(WorkerRole.CHAT, 5 * _GB),
                    ModelPlacementInput(WorkerRole.EMBED, 1 * _GB),
                    ModelPlacementInput(WorkerRole.RERANK, 1 * _GB),
                ],
                refs,
                0,
                {},
            ),
        )
        # The chat is placed first, so every role the plan lists after it follows the refusal.
        monkeypatch.setattr(
            planning_mod,
            "plan_placement",
            lambda inputs, devices, *, estimate_peak, unified_budget=None, **_kw: Placement(
                instances=(
                    InstancePlan(WorkerRole.CHAT, (0,)),
                    InstancePlan(WorkerRole.EMBED, (0,)),
                    InstancePlan(WorkerRole.RERANK, (0,)),
                ),
                unplaceable_roles=(),
            ),
        )

        def launch_with_chat_window_below_the_floor(plan, model, *_a, **_kw):
            window = 512 if plan.role is WorkerRole.CHAT else min_usable_chat_ctx() * 4
            return InstanceLaunch(
                role=plan.role, argv=[], env_overrides={}, model=model, ctx=window
            )

        monkeypatch.setattr(
            planning_mod, "_draft_launch", _drafted(launch_with_chat_window_below_the_floor)
        )
        monkeypatch.setattr(cfg, "num_ctx", None)
        engines = engines_for_all_roles(LLAMA)

        plan = planning_mod.plan_all_launches(engines=engines)
        resolved = planning_mod.resolve_placement_plan(None, engines=engines)

        assert [launch.role for launch in plan.launches] == [WorkerRole.EMBED, WorkerRole.RERANK]
        assert set(plan.refused_roles) == {WorkerRole.CHAT}
        assert [inst.role for inst in resolved.instances] == [WorkerRole.EMBED, WorkerRole.RERANK]
        assert set(resolved.unlaunched_roles) == {WorkerRole.CHAT}

    def test_plan_all_launches_refusal_names_the_trained_window(self, monkeypatch) -> None:
        from lilbee.providers.engine_params import min_usable_chat_ctx
        from lilbee.providers.fleet.launch import InstanceLaunch

        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([device], "Available devices:\n", spoke_protocol=True),
        )
        monkeypatch.setattr(
            planning_mod,
            "_server_model_inputs",
            lambda *_roles, **_kw: (
                [ModelPlacementInput(WorkerRole.CHAT, 5 * _GB)],
                {WorkerRole.CHAT: "org/repo/chat.gguf"},
                0,
                {},
            ),
        )
        monkeypatch.setattr(
            planning_mod,
            "plan_placement",
            lambda inputs, devices, *, estimate_peak, unified_budget=None, **_kw: Placement(
                instances=(InstancePlan(WorkerRole.CHAT, (0,)),), unplaceable_roles=()
            ),
        )
        short = InstanceLaunch(
            role=WorkerRole.CHAT,
            argv=[],
            env_overrides={},
            model="org/repo/chat.gguf",
            ctx=2048,
            trained_ctx=2048,
        )
        monkeypatch.setattr(planning_mod, "_draft_launch", _drafted(lambda *a, **kw: short))
        monkeypatch.setattr(cfg, "num_ctx", None)

        plan = planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))

        assert plan.launches == ()
        reason = plan.refused_roles[WorkerRole.CHAT]
        assert "was trained for a 2048-token window" in reason
        assert str(min_usable_chat_ctx()) in reason
        assert "memory" not in reason

    def test_plan_all_launches_serves_a_pinned_chat_window_unchecked(self, monkeypatch) -> None:
        # An explicit num_ctx pin is the user's override (and the documented
        # escape hatch), so a small pinned window is served as asked.
        from lilbee.providers.fleet.launch import InstanceLaunch

        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([device], "Available devices:\n", spoke_protocol=True),
        )
        monkeypatch.setattr(
            planning_mod,
            "_server_model_inputs",
            lambda *_roles, **_kw: (
                [ModelPlacementInput(WorkerRole.CHAT, 5 * _GB)],
                {WorkerRole.CHAT: "org/repo/chat.gguf"},
                0,
                {},
            ),
        )
        monkeypatch.setattr(
            planning_mod,
            "plan_placement",
            lambda inputs, devices, *, estimate_peak, unified_budget=None, **_kw: Placement(
                instances=(InstancePlan(WorkerRole.CHAT, (0,)),), unplaceable_roles=()
            ),
        )
        pinned = InstanceLaunch(
            role=WorkerRole.CHAT, argv=[], env_overrides={}, model="org/repo/chat.gguf", ctx=1024
        )
        monkeypatch.setattr(planning_mod, "_draft_launch", _drafted(lambda *a, **kw: pinned))
        monkeypatch.setattr(cfg, "num_ctx", 1024)

        plan = planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))
        assert plan.launches == (pinned,)
        assert plan.refused_roles == {}

    def test_plan_launches_reports_co_tenant_roles(self, monkeypatch, caplog) -> None:
        # Co-tenancy changes how the box behaves (one model resident at a time), so it
        # is stated in the log rather than being inferred from a silent plan.
        import logging

        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([device], "Available devices:\n", spoke_protocol=True),
        )
        monkeypatch.setattr(
            planning_mod,
            "_server_model_inputs",
            lambda *_roles, **_kw: (
                [ModelPlacementInput(WorkerRole.CHAT, 5 * _GB)],
                {WorkerRole.CHAT: "ref", WorkerRole.VISION: "vref"},
                0,
                {},
            ),
        )
        monkeypatch.setattr(
            planning_mod,
            "plan_placement",
            lambda inputs, devices, *, estimate_peak, unified_budget=None, **_kw: Placement(
                instances=(InstancePlan(WorkerRole.CHAT, (0,)),),
                unplaceable_roles=(),
                swap_classes=(frozenset({WorkerRole.CHAT}), frozenset({WorkerRole.VISION})),
            ),
        )
        monkeypatch.setattr(planning_mod, "_draft_launch", _drafted(lambda *a, **kw: MagicMock()))

        with caplog.at_level(logging.INFO):
            plan = planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))

        assert plan.co_tenants == frozenset({WorkerRole.CHAT, WorkerRole.VISION})
        assert "chat, vision: share memory, one loaded at a time" in caplog.text

    @staticmethod
    def _chat_launch_kwargs(monkeypatch, sizes: dict[WorkerRole, int]) -> dict:
        """The kwargs plan_all_launches hands chat's launch on a one-card 24 GiB host."""
        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 24 * _GB)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([device], "Available devices:\n", spoke_protocol=True),
        )
        roles = tuple(sizes)
        monkeypatch.setattr(
            planning_mod,
            "_server_model_inputs",
            lambda *_roles, **_kw: (
                [ModelPlacementInput(role, sizes[role] * _GB) for role in roles],
                {role: f"{role.value}-ref" for role in roles},
                0,
                {},
            ),
        )
        monkeypatch.setattr(
            planning_mod,
            "plan_placement",
            lambda inputs, devices, *, estimate_peak, unified_budget=None, **_kw: Placement(
                instances=tuple(InstancePlan(role, (0,)) for role in roles),
                unplaceable_roles=(),
            ),
        )
        seen: dict[WorkerRole, dict] = {}

        def _launch(plan, *_a, **kw):
            seen[plan.role] = kw
            return MagicMock()

        monkeypatch.setattr(planning_mod, "_draft_launch", _drafted(_launch))
        planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))
        return seen[WorkerRole.CHAT]

    def test_plan_charges_chat_fit_target_for_a_later_role_on_a_card_short_of_room(
        self, monkeypatch
    ) -> None:
        # Embed and rerank warm before chat on card 0 and vision loads later: the
        # split headroom holds all three, and the 30 GiB plan (17 + 12 + 1 margin) is
        # past the 24 GiB card, so chat's fit target still holds back vision.
        kwargs = self._chat_launch_kwargs(
            monkeypatch,
            {
                WorkerRole.CHAT: 17,
                WorkerRole.EMBED: 8,
                WorkerRole.RERANK: 1,
                WorkerRole.VISION: 3,
            },
        )
        assert kwargs["reserved_by_device"] == {0: 12 * _GB}
        assert kwargs["reserved_after_chat"] == {0: 3 * _GB}

    def test_plan_charges_chat_fit_target_nothing_when_the_plan_fits_the_card(
        self, monkeypatch
    ) -> None:
        # 10 + 12 GiB and the 1 GiB margin fit the 24 GiB card, so the engine's free
        # memory leaves vision its room whichever of vision and chat loads first.
        kwargs = self._chat_launch_kwargs(
            monkeypatch,
            {
                WorkerRole.CHAT: 10,
                WorkerRole.EMBED: 8,
                WorkerRole.RERANK: 1,
                WorkerRole.VISION: 3,
            },
        )
        assert kwargs["reserved_by_device"] == {0: 12 * _GB}
        assert kwargs["reserved_after_chat"] == {}

    @pytest.mark.parametrize(
        ("split", "chat_gib", "held"),
        [
            # 16 GiB chat split 1:1 puts 8 GiB on card 1, past its 8 GiB with the margin.
            ((1, 1), 16, {1: 2 * _GB}),
            # With no split, each card takes an equal 3 GiB share and the card has room.
            ((), 6, {}),
            # All-zero weights give equal shares, as no split does.
            ((0, 0), 6, {}),
        ],
    )
    def test_reservation_past_the_card_charges_a_split_chat_per_card(
        self, split, chat_gib, held
    ) -> None:
        chat = InstancePlan(WorkerRole.CHAT, (0, 1), tensor_split=split)
        result = planning_mod._reservation_past_the_card(
            {1: 2 * _GB},
            (chat,),
            {WorkerRole.CHAT: chat_gib * _GB},
            {1: 2 * _GB},
            {0: 8 * _GB, 1: 8 * _GB},
        )
        assert result == held

    def test_reservation_past_the_card_keeps_the_charge_on_every_card_the_chat_spans(
        self,
    ) -> None:
        # A 1:3 split of 16 GiB puts 4 GiB on card 0, which fits, and 12 GiB on card 1,
        # which does not. The engine moves card 1's overflow onto card 0, so card 0
        # keeps its vision charge. Card 2 holds no chat and fits, so it drops the charge.
        chat = InstancePlan(WorkerRole.CHAT, (0, 1), tensor_split=(1, 3))
        result = planning_mod._reservation_past_the_card(
            {0: 2 * _GB, 2: 2 * _GB},
            (chat,),
            {WorkerRole.CHAT: 16 * _GB},
            {0: 2 * _GB, 2: 2 * _GB},
            {0: 8 * _GB, 1: 8 * _GB, 2: 8 * _GB},
        )
        assert result == {0: 2 * _GB}

    def test_reservation_past_the_card_counts_the_engine_margin(self) -> None:
        # Chat 6.5 GiB plus 1 GiB reserved fits an 8 GiB card, but not with the 1 GiB margin.
        chat = InstancePlan(WorkerRole.CHAT, (0,))
        result = planning_mod._reservation_past_the_card(
            {0: _GB},
            (chat,),
            {WorkerRole.CHAT: int(6.5 * _GB)},
            {0: _GB},
            {0: 8 * _GB},
        )
        assert result == {0: _GB}

    def test_reservation_past_the_card_keeps_the_charge_without_a_chat_role(self) -> None:
        after = {0: 2 * _GB}
        assert planning_mod._reservation_past_the_card(after, (), {}, {}, {0: 24 * _GB}) == after

    def test_roles_loaded_before_chat_are_the_ones_the_warm_up_loads_first(self) -> None:
        # The fit target leans on the warm-up order: every role it skips must load
        # before chat on a shared card, and vision, which it charges, is not warmed.
        from lilbee.providers.fleet import provider as provider_mod

        shared = frozenset({"CUDA_VISIBLE_DEVICES=0"})
        roles = list(WorkerRole)
        chains = provider_mod._warm_chains(roles, dict.fromkeys(roles, shared))
        assert len(chains) == 1
        chain = chains[0]
        assert planning_mod._LOADED_BEFORE_CHAT
        for role in planning_mod._LOADED_BEFORE_CHAT:
            assert chain.index(role) < chain.index(WorkerRole.CHAT)
        later = set(WorkerRole) - planning_mod._LOADED_BEFORE_CHAT - {WorkerRole.CHAT}
        assert later == {WorkerRole.VISION}
        client = MagicMock()
        provider_mod._warm_role(WorkerRole.VISION, client)
        assert client.mock_calls == []

    def test_plan_all_launches_falls_back_to_vulkan_probe(self, monkeypatch) -> None:
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        # The engine could not answer at all, which is the only case the fallback
        # is for; a clean run listing nothing is a verdict and gets believed.
        monkeypatch.setattr(
            llama_mod, "probe_devices", lambda _binary: DeviceProbe([], "", spoke_protocol=False)
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.gpu_select._enumerate_vulkan_devices",
            lambda: [loader_card(0, 24 * _GB, free=20 * _GB)],
        )
        seen: dict[str, list] = {}
        monkeypatch.setattr(
            planning_mod,
            "_server_model_inputs",
            lambda *_roles, **_kw: (
                [ModelPlacementInput(WorkerRole.CHAT, 5 * _GB)],
                {WorkerRole.CHAT: "ref"},
                0,
                {},
            ),
        )

        def _capture(inputs, devices, *, estimate_peak, unified_budget=None, **_kw):
            seen["devices"] = devices
            return Placement(instances=(), unplaceable_roles=(WorkerRole.CHAT,))

        monkeypatch.setattr(planning_mod, "plan_placement", _capture)
        planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))
        assert seen["devices"] == [(0, 24 * _GB)]  # synthesized from the Vulkan fallback


class TestBudgetBasis:
    """The memory a card's chat budget starts from is the smaller of total and free."""

    def test_it_is_the_smaller_of_total_and_free(self) -> None:
        held = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 20 * _GB)
        assert planning_mod._budget_basis(held) == 20 * _GB
        odd = FleetDevice("CUDA", 1, "gpu", 16 * _GB, 20 * _GB)
        assert planning_mod._budget_basis(odd) == 16 * _GB


class TestChatSplitCtxObjective:
    """The chat split's context fitter/target wiring and the bb-a8f charging basis."""

    def test_no_chat_model_yields_no_objective(self) -> None:
        fit, target = planning_mod._chat_split_ctx_objective(
            {WorkerRole.EMBED: "e"}, engines=engines_for_all_roles(LLAMA)
        )
        assert fit is None
        assert target == 0

    def test_fitter_delegates_to_fit_split_ctx_with_launch_sizing(self, monkeypatch) -> None:
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path", lambda _ref: Path("/m.gguf")
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {"arch": "x"}
        )
        monkeypatch.setattr(planning_mod, "_placement_estimate_ctx", lambda *_a, **_k: 8192)
        captured: dict[str, object] = {}

        def _fake_fit(model_path, **kw):
            captured.update(kw)
            captured["model_path"] = model_path
            return 4096

        monkeypatch.setattr("lilbee.providers.fleet.ctx.fit_split_ctx", _fake_fit)
        fit, target = planning_mod._chat_split_ctx_objective(
            {WorkerRole.CHAT: "ref"}, engines=engines_for_all_roles(LLAMA)
        )
        assert target == 8192
        assert fit is not None
        assert fit((21, 21), [24 * _GB, 18 * _GB]) == 4096
        assert captured["model_path"] == Path("/m.gguf")
        assert captured["ratio"] == (21, 21)
        assert captured["per_device_budget_bytes"] == [24 * _GB, 18 * _GB]
        assert captured["slots"] == planning_mod._SPLIT_CHAT_SLOTS
        # The fit is bounded by the planned working context (bb-ev9), not the model max.
        assert captured["ctx_ceiling"] == 8192

    def test_resolve_placement_wires_objective_and_keeps_total_charging(self, monkeypatch) -> None:
        # Charging stays on TOTAL capacity (bb-a8f), so a warm fleet's own residents
        # aren't double-counted.
        devices = [
            FleetDevice("CUDA", 0, "gpu", 24 * _GB, 20 * _GB),
            FleetDevice("CUDA", 1, "gpu", 24 * _GB, 18 * _GB),
        ]
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path", lambda _ref: Path("/m.gguf")
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {"arch": "x"}
        )
        monkeypatch.setattr(planning_mod, "_placement_estimate_ctx", lambda *_a, **_k: 8192)
        monkeypatch.setattr(
            planning_mod, "_peak_estimator", lambda _refs, engine, devices: lambda *_a: (1,)
        )
        captured: dict[str, object] = {}

        def _capture(inputs, devs, *, estimate_peak, unified_budget=None, **kw):
            captured.update(kw)
            captured["devs"] = devs
            return Placement(instances=(), unplaceable_roles=())

        monkeypatch.setattr(planning_mod, "plan_placement", _capture)
        planning_mod._resolve_placement(
            None,
            [],
            {WorkerRole.CHAT: "ref"},
            devices,
            unified_budget=None,
            host_cards=planning_mod.HostCards(devices),
            engines=engines_for_all_roles(LLAMA),
        )
        assert captured["chat_ctx_target"] == 8192
        assert callable(captured["chat_ctx_fit"])
        assert captured["devs"] == [(0, 24 * _GB), (1, 24 * _GB)]
        # The budget starts from the smaller of total and live free, as the launch does.
        assert captured["budget_basis"] == {0: 20 * _GB, 1: 18 * _GB}


class TestResolveDevicesProbeFailureWarning:
    def test_warns_when_probe_finds_nothing_on_an_nvidia_host(self, monkeypatch, caplog) -> None:
        # A driver hiccup on a CUDA pod must not silently fall into the unified
        # shared-memory path; the operator needs a loud signal of what to check.
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([], "Available devices:\n", spoke_protocol=True),
        )
        # Any installed GPU vendor triggers it now, not only NVIDIA.
        monkeypatch.setattr(
            "lilbee.providers.fleet.gpu_hardware.installed_gpu_vendor_ids",
            lambda: frozenset({0x10DE}),
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.gpu_select._enumerate_vulkan_devices", lambda: []
        )
        with caplog.at_level("WARNING", logger=planning_mod.__name__):
            devices = planning_mod.resolve_devices(Path("/bin/llama-server"), engine=LLAMA)
        assert devices == []
        assert any("shared-memory mode" in record.message for record in caplog.records)

    def test_no_warning_without_any_gpu(self, monkeypatch, caplog) -> None:
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([], "Available devices:\n", spoke_protocol=True),
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.gpu_hardware.installed_gpu_vendor_ids", frozenset
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.gpu_select._enumerate_vulkan_devices", lambda: []
        )
        with caplog.at_level("WARNING", logger=planning_mod.__name__):
            planning_mod.resolve_devices(Path("/bin/llama-server"), engine=LLAMA)
        assert not any("shared-memory mode" in record.message for record in caplog.records)

    def test_no_warning_when_probe_succeeds(self, monkeypatch, caplog) -> None:
        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([device], "Available devices:\n", spoke_protocol=True),
        )
        with caplog.at_level("WARNING", logger=planning_mod.__name__):
            assert planning_mod.resolve_devices(Path("/bin/llama-server"), engine=LLAMA) == [device]
        assert not caplog.records

    def test_raises_when_cuda_build_enumerates_no_device(self, monkeypatch) -> None:
        # The bb-3xnx failure: a CUDA-linked engine + an NVIDIA GPU, but the probe
        # sees nothing (a runtime the probe can't load). Must hard-fail, not fall back.
        from lilbee.providers.base import ProviderError
        from lilbee.providers.fleet import cuda_runtime

        monkeypatch.setattr(cuda_runtime.sys, "platform", "linux")
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([], "Available devices:\n", spoke_protocol=True),
        )
        monkeypatch.setattr("lilbee.providers.model_cache.has_nvidia_gpu", lambda: True)
        monkeypatch.setattr(cuda_runtime, "_links_cuda_runtime", lambda *_a: True)
        with pytest.raises(ProviderError, match="no CUDA-capable device"):
            planning_mod.resolve_devices(Path("/bin/llama-server"), engine=LLAMA)

    def test_resolve_devices_raises_when_runtime_cuda_module_enumerates_no_device(
        self, monkeypatch, tmp_path
    ) -> None:
        from lilbee.providers.base import ProviderError
        from lilbee.providers.fleet import cuda_runtime

        (tmp_path / "libggml-cuda.so").write_bytes(b"")
        binary = tmp_path / "llama-server"
        binary.write_bytes(b"")
        monkeypatch.setattr(cuda_runtime.sys, "platform", "linux")
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([], "Available devices:\n", spoke_protocol=True),
        )
        monkeypatch.setattr("lilbee.providers.model_cache.has_nvidia_gpu", lambda: True)
        monkeypatch.setattr(cuda_runtime, "ldd_output", lambda *_a: "")
        with pytest.raises(ProviderError, match="no CUDA-capable device"):
            planning_mod.resolve_devices(binary, engine=LLAMA)

    def test_an_engine_that_never_answered_is_not_accused_of_a_broken_driver(
        self, monkeypatch
    ) -> None:
        """The fail-loud guard reads an empty device list as a driver that would
        not initialize. A binary with no --list-devices support enumerated
        nothing because it was never asked, so accusing its driver is both wrong
        and fatal, and it pre-empts the fallback that rescues those engines."""
        from lilbee.providers.fleet import cuda_runtime, gpu_select

        monkeypatch.setattr(cuda_runtime.sys, "platform", "linux")
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe(
                [], "error: invalid argument: --list-devices\n", spoke_protocol=False
            ),
        )
        monkeypatch.setattr("lilbee.providers.model_cache.has_nvidia_gpu", lambda: True)
        monkeypatch.setattr(cuda_runtime, "_links_cuda_runtime", lambda *_a: True)
        monkeypatch.setattr(
            gpu_select, "_enumerate_vulkan_devices", lambda: [loader_card(0, 8 * _GB)]
        )
        monkeypatch.setattr(gpu_select, "integrated_vulkan_indices", frozenset)

        devices = planning_mod.resolve_devices(Path("/bin/llama-server"), engine=LLAMA)

        assert [(d.backend, d.index) for d in devices] == [("Vulkan", 0)]

    def test_probe_timeout_propagates_without_vulkan_fallback(self, monkeypatch) -> None:
        # A wedged probe raises; falling into the in-process Vulkan probe there
        # could hang this thread unkillably against the same wedged driver.
        from lilbee.providers.base import ProviderError

        def _wedged(_binary: Path) -> DeviceProbe:
            raise ProviderError("The GPU device probe did not respond")

        def _must_not_run() -> list[tuple[int, int]]:
            raise AssertionError("Vulkan fallback must not run after a probe timeout")

        monkeypatch.setattr(llama_mod, "probe_devices", _wedged)
        monkeypatch.setattr(
            "lilbee.providers.fleet.gpu_select._enumerate_vulkan_devices", _must_not_run
        )
        with pytest.raises(ProviderError, match="did not respond"):
            planning_mod.resolve_devices(Path("/bin/llama-server"), engine=LLAMA)


class TestReadDeviceCacheFailure:
    """A probe failure is cached and re-raised so a wedged host is not re-probed per poll."""

    def _cache(self) -> planning_mod._ReadDeviceCache:
        return planning_mod._ReadDeviceCache(ttl_s=0.0, failure_ttl_s=60.0)

    def test_failure_is_cached_and_reraised(self, monkeypatch) -> None:
        from lilbee.providers.base import ProviderError

        calls = {"n": 0}

        def _wedged(_binary: Path, engine) -> planning_mod.DeviceReading:
            calls["n"] += 1
            raise ProviderError("probe wedged")

        monkeypatch.setattr(planning_mod, "_read_devices", _wedged)
        cache = self._cache()
        for _ in range(3):
            with pytest.raises(ProviderError, match="probe wedged"):
                cache.get(Path("/bin/llama-server"), engine=LLAMA)
        assert calls["n"] == 1  # later reads served from the cached failure

    def test_each_read_of_the_cached_failure_keeps_only_its_own_frames(self, monkeypatch) -> None:
        from lilbee.providers.base import ProviderError

        def _wedged(_binary: Path, engine) -> planning_mod.DeviceReading:
            raise ProviderError("probe wedged")

        monkeypatch.setattr(planning_mod, "_read_devices", _wedged)
        cache = self._cache()
        with pytest.raises(ProviderError):
            cache.get(Path("/bin/llama-server"), engine=LLAMA)
        depths = []
        for _ in range(3):
            with pytest.raises(ProviderError) as later:
                cache.get(Path("/bin/llama-server"), engine=LLAMA)
            depths.append(len(traceback.extract_tb(later.value.__traceback__)))
        assert depths == [depths[0]] * 3

    def test_clear_drops_the_cached_failure(self, monkeypatch) -> None:
        from lilbee.providers.base import ProviderError

        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        outcomes: list[object] = [ProviderError("probe wedged"), _reading([device])]

        def _next(_binary: Path, engine) -> planning_mod.DeviceReading:
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(planning_mod, "_read_devices", _next)
        cache = self._cache()
        with pytest.raises(ProviderError):
            cache.get(Path("/bin/llama-server"), engine=LLAMA)
        cache.clear()
        assert cache.get(Path("/bin/llama-server"), engine=LLAMA).devices == [device]

    def test_success_after_expired_failure_clears_it(self, monkeypatch) -> None:
        from lilbee.providers.base import ProviderError

        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        outcomes: list[object] = [ProviderError("probe wedged"), _reading([device])]

        def _next(_binary: Path, engine) -> planning_mod.DeviceReading:
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(planning_mod, "_read_devices", _next)
        cache = planning_mod._ReadDeviceCache(ttl_s=0.0, failure_ttl_s=0.0)
        with pytest.raises(ProviderError):
            cache.get(Path("/bin/llama-server"), engine=LLAMA)
        assert cache.get(Path("/bin/llama-server"), engine=LLAMA).devices == [device]


def _reading(devices, backend: EngineBackend = EngineBackend.UNKNOWN):
    """A device reading as one ``--list-devices`` run would answer it."""
    return planning_mod.DeviceReading(list(devices), backend)


def _parse_flags(argv: list[str]) -> dict[str, str | None]:
    """Map each ``--flag`` in *argv* to its value token (None for bare flags)."""
    flags: dict[str, str | None] = {}
    for position, token in enumerate(argv):
        if not token.startswith("--"):
            continue
        following = argv[position + 1] if position + 1 < len(argv) else None
        flags[token] = None if following is None or following.startswith("--") else following
    return flags


# Launch flags with no memory-sizing effect; everything else must map below.
_NON_SIZING_LAUNCH_FLAGS = {
    "--model",
    "--host",
    "--cont-batching",
    "--jinja",
    "--no-mmap",
    "--load-mode",
    "--no-prefill-assistant",
    "--no-context-shift",
    "--reasoning-format",
    "--reasoning-budget-message",
    "--embeddings",
    "--pooling",
    "--threads",
    "--sse-ping-interval",
    "--no-webui",
    "--cache-reuse",
    # Host heap that the plan charges apart, as the launch's host cache charge.
    "--cache-ram",
    "--ctx-checkpoints",
}
# Sizing-relevant launch flag -> the gguf-parser flag that must carry the same value.
_SIZING_FLAG_TO_ESTIMATOR_FLAG = {
    "--ctx-size": "--ctx-size",
    "--parallel": "--parallel",
    "--n-gpu-layers": "--gpu-layers",
    "--batch-size": "--batch-size",
    "--ubatch-size": "--ubatch-size",
    "--tensor-split": "--tensor-split",
    "--cache-type-k": "--cache-type-k",
    "--cache-type-v": "--cache-type-v",
    "--mmproj": "--mmproj-path",
}
_FLASH_LAUNCH_FLAG = "--flash-attn"


class TestEstimateLaunchParity:
    """Every sizing-relevant flag the launch argv carries must be reflected in the
    gguf-parser argv the placement estimate ran with, or the estimate diverges
    from what the server allocates (the embed/rerank ubatch OOM)."""

    @pytest.mark.parametrize(
        "role",
        [WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK, WorkerRole.VISION],
    )
    @pytest.mark.parametrize("backend", ["CUDA", "Vulkan"])
    @pytest.mark.parametrize("threads", [None, 8])
    def test_launch_sizing_flags_reflected_in_estimator_argv(
        self, role: WorkerRole, backend: str, threads: int | None, tmp_path, monkeypatch
    ) -> None:
        from lilbee.providers.fleet import vram as vram_mod

        monkeypatch.setattr(adapters_mod, "engine_thread_count", lambda: threads)

        model = tmp_path / "m.gguf"
        model.write_bytes(b"x" * 64)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata",
            lambda _p: {"architecture": "bert"},
        )
        monkeypatch.setattr(cfg, "num_ctx", 4096)
        monkeypatch.setattr(cfg, "vision_ocr_concurrency", 1)
        monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q8_0)
        # Vulkan leaves the KV cache unquantized; the estimate has to carry the
        # same type or it sizes a cache the launch will not allocate.
        monkeypatch.setattr(planning_mod, "_fleet_backend", lambda engine: backend)
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
        monkeypatch.setattr(planning_mod, "_aux_role_ctx", lambda _r, _p, _m: 4096)
        mmproj = Path("/m/mmproj.gguf") if role in (WorkerRole.VISION, WorkerRole.CHAT) else None
        monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: mmproj)
        monkeypatch.setattr(vram_mod, "resolve_gguf_parser", lambda: Path("/fake/gguf-parser"))
        captured: dict[str, object] = {}

        def _capture(path, **kwargs) -> GgufVramEstimate:
            captured.update(kwargs, path=path)
            return GgufVramEstimate(
                vram_bytes=1, ram_bytes=0, unified_bytes=1, per_device_vram=(1, 1)
            )

        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _capture)
        is_chat = role is WorkerRole.CHAT
        ratio = (1, 1) if is_chat else ()
        planning_mod._peak_estimator({role: "ref"}, engines=engines_for_all_roles(LLAMA))(
            role, ratio, ()
        )
        devices = (0, 1) if is_chat else (0,)
        by_index = {
            0: FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB),
            1: FleetDevice("CUDA", 1, "gpu", 24 * _GB, 23 * _GB),
        }
        plan = InstancePlan(role=role, devices=devices, tensor_split=ratio)
        launch = planning_mod._launch_for(plan, "ref", by_index, engine=LLAMA)
        estimator_argv = vram_mod.estimator_argv(
            str(captured["path"]),
            ctx=captured["ctx"],  # type: ignore[arg-type]
            slots=captured["slots"],  # type: ignore[arg-type]
            gpu_layers=captured["gpu_layers"],  # type: ignore[arg-type]
            flash_attn=captured["flash_attn"],  # type: ignore[arg-type]
            kv_cache_type=captured["kv_cache_type"].value,  # type: ignore[union-attr]
            mmproj=str(captured["mmproj_path"]) if captured.get("mmproj_path") else None,
            tensor_split=captured.get("tensor_split", ()),  # type: ignore[arg-type]
            batch_size=captured.get("batch_size"),  # type: ignore[arg-type]
            ubatch_size=captured.get("ubatch_size"),  # type: ignore[arg-type]
        )
        launch_flags = _parse_flags(launch.argv)
        estimator_flags = _parse_flags(estimator_argv)
        assert launch_flags.get("--threads") == (None if threads is None else str(threads))
        assert "--threads" not in estimator_flags
        for flag, value in launch_flags.items():
            if flag in _NON_SIZING_LAUNCH_FLAGS:
                continue
            if flag == _FLASH_LAUNCH_FLAG:
                expected = "--flash-attention" if value == "on" else "--no-flash-attention"
                assert expected in estimator_argv, f"{role}: flash mismatch"
                continue
            estimator_flag = _SIZING_FLAG_TO_ESTIMATOR_FLAG.get(flag)
            assert estimator_flag is not None, (
                f"{role}: launch flag {flag} is unclassified; add it to the sizing map "
                "(and thread it into the gguf-parser estimate) or the non-sizing set"
            )
            if flag == "--n-gpu-layers" and value == "-1":
                # The server fits the auto count itself; the parser sizes a full offload.
                value = "-2"
            assert estimator_flags.get(estimator_flag) == value, (
                f"{role}: launch {flag}={value} not reflected as estimator "
                f"{estimator_flag}={estimator_flags.get(estimator_flag)}"
            )
        # The loop above walks launch flags, so it cannot see an estimator flag
        # with no launch counterpart. That direction matters for the KV types:
        # an estimator sizing a q8_0 V cache the launch leaves at f16 reserves
        # less memory than the server will allocate.
        for kv_flag in ("--cache-type-k", "--cache-type-v"):
            assert estimator_flags.get(kv_flag, "f16") == launch_flags.get(kv_flag, "f16"), (
                f"{role}/{backend}: estimator {kv_flag}={estimator_flags.get(kv_flag)} "
                f"but launch {kv_flag}={launch_flags.get(kv_flag)}"
            )

    def test_multi_slot_context_is_charged_once_on_both_sides(self, tmp_path, monkeypatch) -> None:
        """A single-slot fleet cannot tell the two conventions apart.

        With one slot the per-slot context and the total are the same number, so
        the comparison above holds whichever side does the multiply. Run a role
        that really batches, where a missing multiply reserves an eighth of the
        KV the server allocates.
        """
        from lilbee.providers.fleet import vram as vram_mod
        from lilbee.providers.fleet.adapters import LLM_RERANK_CONCURRENCY

        model = tmp_path / "m.gguf"
        model.write_bytes(b"x" * 64)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata",
            lambda _p: {"architecture": "qwen3"},
        )
        monkeypatch.setattr(cfg, "reranker_type", RerankerType.LLM)
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
        monkeypatch.setattr(vram_mod, "resolve_gguf_parser", lambda: Path("/fake/gguf-parser"))
        captured: dict[str, object] = {}

        def _capture(path, **kwargs) -> GgufVramEstimate:
            captured.update(kwargs, path=path)
            return GgufVramEstimate(vram_bytes=1, ram_bytes=0, unified_bytes=1)

        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _capture)
        device = FleetDevice("CUDA", 0, "gpu", 80 * _GB, 80 * _GB)
        plan = InstancePlan(role=WorkerRole.RERANK, devices=(0,))
        launch = planning_mod._launch_for(plan, "ref", {0: device}, engine=LLAMA)

        assert launch.slots == LLM_RERANK_CONCURRENCY > 1, "need a batching role to tell them apart"
        estimator_argv = vram_mod.estimator_argv(
            str(captured["path"]),
            ctx=captured["ctx"],  # type: ignore[arg-type]
            slots=captured["slots"],  # type: ignore[arg-type]
            gpu_layers=captured["gpu_layers"],  # type: ignore[arg-type]
            flash_attn=captured["flash_attn"],  # type: ignore[arg-type]
            kv_cache_type=captured["kv_cache_type"].value,  # type: ignore[union-attr]
            mmproj=None,
            tensor_split=(),
            batch_size=captured.get("batch_size"),  # type: ignore[arg-type]
        )
        launch_flags = _parse_flags(launch.argv)
        estimator_flags = _parse_flags(estimator_argv)
        assert launch_flags["--ctx-size"] == str(4096 * LLM_RERANK_CONCURRENCY)
        assert estimator_flags["--ctx-size"] == launch_flags["--ctx-size"]
        assert estimator_flags["--parallel"] == launch_flags["--parallel"]


class TestWeightsBytes:
    """The cold-load timeout scales with the model's total on-disk weights."""

    def test_single_file_uses_its_own_size(self, tmp_path) -> None:
        model = tmp_path / "m.gguf"
        model.write_bytes(b"x" * 100)
        assert planning_mod._weights_bytes(model) == 100

    def test_a_cut_off_safetensors_folder_keeps_its_on_disk_size(self, tmp_path) -> None:
        (tmp_path / "model.safetensors").write_bytes(safetensors_bytes(4000)[:1000])
        assert planning_mod._weights_bytes(tmp_path) == 1000

    def test_split_gguf_sums_all_sibling_shards(self, tmp_path) -> None:
        first = tmp_path / "big-00001-of-00003.gguf"
        first.write_bytes(b"x" * 100)
        (tmp_path / "big-00002-of-00003.gguf").write_bytes(b"x" * 200)
        (tmp_path / "big-00003-of-00003.gguf").write_bytes(b"x" * 300)
        (tmp_path / "other-00001-of-00002.gguf").write_bytes(b"x" * 999)  # different model
        (tmp_path / "big.gguf").write_bytes(b"x" * 50)  # not a shard
        assert planning_mod._weights_bytes(first) == 600

    def test_launch_for_split_model_sums_shards(self, tmp_path, monkeypatch) -> None:
        model = tmp_path / "chat-00001-of-00002.gguf"
        model.write_bytes(b"x" * 1024)
        (tmp_path / "chat-00002-of-00002.gguf").write_bytes(b"x" * 1024)
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path",
            lambda _ref: model,
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0,))
        launch = planning_mod._launch_for(plan, "ref", {0: device}, engine=LLAMA)
        assert launch.weights_bytes == 2048  # both shards, not just the served file


def test_llama_role_spec_embed_decoder_forces_last_pooling() -> None:
    spec = LLAMA.role_spec(WorkerRole.EMBED, None, {"architecture": "qwen3"})
    assert spec.extra_args == ("--embeddings", "--pooling", "last")


def test_llama_role_spec_embed_honors_declared_pooling() -> None:
    spec = LLAMA.role_spec(WorkerRole.EMBED, None, {"architecture": "qwen3", "pooling_type": "1"})
    assert spec.extra_args == ("--embeddings", "--pooling", "mean")


def test_llama_role_spec_embed_without_meta_is_plain() -> None:
    from lilbee.providers.fleet.adapters import ROLE_SPECS

    spec = LLAMA.role_spec(WorkerRole.EMBED, None, None)
    assert spec is ROLE_SPECS[WorkerRole.EMBED]


def test_llama_role_spec_rerank_uses_rerank_spec() -> None:
    from lilbee.providers.fleet.adapters import ROLE_SPECS

    spec = LLAMA.role_spec(WorkerRole.RERANK, RerankMode.CROSS_ENCODER, None)
    assert spec is ROLE_SPECS[WorkerRole.RERANK]


def test_llama_role_spec_rerank_sets_the_pair_flags_from_the_model_file() -> None:
    meta = {"tokenizer_model": "t5", "bos_token_id": "0", "eos_token_id": "2"}

    spec = LLAMA.role_spec(WorkerRole.RERANK, RerankMode.CROSS_ENCODER, meta)

    assert "tokenizer.ggml.add_sep_token=bool:true" in spec.extra_args


def test_llama_role_spec_other_role_uses_role_default() -> None:
    from lilbee.providers.fleet.adapters import ROLE_SPECS

    spec = LLAMA.role_spec(WorkerRole.CHAT, None, None)
    assert spec is ROLE_SPECS[WorkerRole.CHAT]


class TestChatNoMmap:
    def test_local_disk_always_mmaps(self, monkeypatch) -> None:
        # Local disk keeps mmap regardless of size: --no-mmap's buffered read only
        # wins on an already-hot cache and pessimizes the cold-start first token.
        monkeypatch.setattr(
            "lilbee.providers.model_cache.total_system_memory", lambda: 1000 * 10**9
        )
        assert planning_mod._chat_no_mmap(112 * 10**9) is False
        assert planning_mod._chat_no_mmap(20 * 10**9) is False

    def test_network_fs_uses_no_mmap_only_when_host_copy_fits(self, monkeypatch) -> None:
        # A network filesystem prefers a buffered read (mmap page faults over the
        # wire can wedge the loader), but only when the malloc'd copy fits the RAM
        # fraction; an oversized model still mmaps. The same model on local disk
        # keeps mmap either way.
        monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: 100 * 10**9)
        assert planning_mod._chat_no_mmap(70 * 10**9, on_network_fs=True) is True
        assert planning_mod._chat_no_mmap(90 * 10**9, on_network_fs=True) is False
        assert planning_mod._chat_no_mmap(70 * 10**9) is False


class TestPlanProbe:
    """The clean-box plan snapshot: reloads size against it, never a live probe."""

    @pytest.fixture(autouse=True)
    def _reset_probe(self):
        planning_mod.clear_plan_probe()
        yield
        planning_mod.clear_plan_probe()

    @staticmethod
    def _live_card(monkeypatch, total: int, free: int) -> None:
        """What a probe run right now would report, snapshot or no snapshot."""
        card = FleetDevice("CUDA", 0, "A", total, free)
        monkeypatch.setattr(
            type(planning_mod._read_device_cache),
            "get",
            staticmethod(lambda _b, engine: _reading([card])),
        )
        monkeypatch.setattr(planning_mod, "resolve_devices", lambda _b, engine: [card])

    def _capture(self, monkeypatch, *, total_vram: int, free_vram: int, free_ram: int) -> None:
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server", lambda: Path("/bin/srv")
        )
        # The capture takes devices and the all-refused fact from one probe run.
        monkeypatch.setattr(
            planning_mod,
            "_read_devices",
            lambda _b, engine: _reading([FleetDevice("CUDA", 0, "A", total_vram, free_vram)]),
        )
        self._live_card(monkeypatch, total_vram, free_vram)
        monkeypatch.setattr("lilbee.providers.model_cache.free_system_memory", lambda: free_ram)
        planning_mod.capture_plan_probe({WorkerRole.CHAT: LLAMA})

    def test_readers_serve_the_snapshot_not_the_live_state(self, monkeypatch) -> None:
        self._capture(monkeypatch, total_vram=24 * _GB, free_vram=20 * _GB, free_ram=64 * _GB)
        # The box "fills up" (a loaded fleet) and the card it reports shrinks...
        monkeypatch.setattr("lilbee.providers.model_cache.free_system_memory", lambda: 1 * _GB)
        self._live_card(monkeypatch, 8 * _GB, 1 * _GB)
        # ...but the plan paths keep the clean-box numbers.
        assert planning_mod.plan_sizing_budget(engine=LLAMA) == int(
            24 * _GB * cfg.gpu_memory_fraction
        )
        assert planning_mod._plan_free_system_memory(engine=LLAMA) == 64 * _GB
        assert planning_mod._plan_devices(Path("/bin/srv"), engine=LLAMA)[0].free_bytes == 20 * _GB

    def test_clear_returns_readers_to_live_state(self, monkeypatch) -> None:
        self._capture(monkeypatch, total_vram=24 * _GB, free_vram=20 * _GB, free_ram=64 * _GB)
        planning_mod.clear_plan_probe()
        self._live_card(monkeypatch, 8 * _GB, 3 * _GB)
        monkeypatch.setattr("lilbee.providers.model_cache.free_system_memory", lambda: 2 * _GB)
        assert planning_mod.plan_sizing_budget(engine=LLAMA) == int(
            8 * _GB * cfg.gpu_memory_fraction
        )
        assert planning_mod._plan_free_system_memory(engine=LLAMA) == 2 * _GB

    def test_uncaptured_readers_pass_through_live_state(self, monkeypatch) -> None:
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server", lambda: Path("/bin/srv")
        )
        self._live_card(monkeypatch, 8 * _GB, 7 * _GB)
        monkeypatch.setattr("lilbee.providers.model_cache.free_system_memory", lambda: 5 * _GB)
        assert planning_mod.plan_sizing_budget(engine=LLAMA) == int(
            8 * _GB * cfg.gpu_memory_fraction
        )
        assert planning_mod._plan_free_system_memory(engine=LLAMA) == 5 * _GB

    def test_an_unreadable_probe_sizes_against_system_memory(self, monkeypatch) -> None:
        # No snapshot and no engine to ask: the fleet runs on the CPU, where system
        # memory is the honest budget rather than a stale guess at a card.
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server", lambda: Path("/bin/srv")
        )

        def _no_engine(_binary, engine):
            raise OSError("no engine")

        monkeypatch.setattr(type(planning_mod._read_device_cache), "get", staticmethod(_no_engine))
        monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: 32 * _GB)
        assert planning_mod.plan_sizing_budget(engine=LLAMA) == int(
            32 * _GB * cfg.gpu_memory_fraction
        )


class TestPlanSizingIsUnified:
    """Which memory model a single-device ctx fit charges its estimate against."""

    def _live(self, monkeypatch, devices) -> None:
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server", lambda: Path("/bin/srv")
        )
        monkeypatch.setattr(
            type(planning_mod._read_device_cache),
            "get",
            staticmethod(lambda _b, engine: _reading(devices)),
        )

    def test_a_dedicated_card_is_charged_its_vram(self, monkeypatch) -> None:
        self._live(monkeypatch, [FleetDevice("CUDA", 0, "A", 24 * _GB, 24 * _GB)])
        assert not planning_mod.plan_sizing_is_unified(engine=LLAMA)

    def test_a_shared_memory_device_is_charged_its_whole_footprint(self, monkeypatch) -> None:
        self._live(monkeypatch, [FleetDevice("Metal", 0, "M", 24 * _GB, 24 * _GB, unified=True)])
        assert planning_mod.plan_sizing_is_unified(engine=LLAMA)

    def test_one_dedicated_card_among_shared_ones_decides(self, monkeypatch) -> None:
        # Mixed hosts plan as dedicated, the same call placement makes, so the two
        # cannot disagree about which pool a role is charged to.
        self._live(
            monkeypatch,
            [
                FleetDevice("Vulkan", 0, "igpu", 8 * _GB, 8 * _GB, unified=True),
                FleetDevice("Vulkan", 1, "card", 16 * _GB, 16 * _GB),
            ],
        )
        assert not planning_mod.plan_sizing_is_unified(engine=LLAMA)

    def test_a_box_with_no_gpu_is_shared_memory(self, monkeypatch) -> None:
        # The fleet runs on the CPU; its "VRAM" is the system's RAM.
        self._live(monkeypatch, [])
        assert planning_mod.plan_sizing_is_unified(engine=LLAMA)

    def test_the_plan_snapshot_wins_over_a_live_probe(self, monkeypatch) -> None:
        monkeypatch.setattr(
            planning_mod,
            "_read_devices",
            lambda _b, engine: _reading(
                [FleetDevice("Metal", 0, "M", 24 * _GB, 24 * _GB, unified=True)]
            ),
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server", lambda: Path("/bin/srv")
        )
        monkeypatch.setattr("lilbee.providers.model_cache.free_system_memory", lambda: 32 * _GB)
        planning_mod.capture_plan_probe({WorkerRole.CHAT: LLAMA})
        try:
            self._live(monkeypatch, [FleetDevice("CUDA", 0, "A", 24 * _GB, 24 * _GB)])
            assert planning_mod.plan_sizing_is_unified(engine=LLAMA)
        finally:
            planning_mod.clear_plan_probe()


class TestFitChatCtx:
    """The chat role's arguments to the single-device fit."""

    def test_it_sizes_one_slot_at_the_launch_flags(self, monkeypatch, tmp_path) -> None:
        # Slots stay at one because _slots_for grows the count afterwards, against
        # what this window leaves; passing more here would charge the cache twice.
        from lilbee.core.config.enums import KvCacheType

        seen: dict = {}

        def _fit(path, **kwargs):
            seen.update(model_path=path, **kwargs)
            return 32768

        monkeypatch.setattr(planning_mod.fleet_ctx, "fit_single_ctx", _fit)
        monkeypatch.setattr(planning_mod, "plan_sizing_is_unified", lambda engine: False)
        monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q4_0)
        monkeypatch.setattr(cfg, "flash_attention", True)
        model = tmp_path / "m.gguf"
        meta = {"arch": "x"}

        assert (
            planning_mod.fit_chat_ctx(
                model, meta, available_bytes=40 * _GB, ctx_ceiling=262144, engine=LLAMA
            )
            == 32768
        )
        assert seen["model_path"] == model
        assert seen["meta"] == meta
        assert seen["slots"] == 1
        assert seen["available_bytes"] == 40 * _GB
        assert seen["ctx_ceiling"] == 262144
        assert seen["unified"] is False
        assert seen["kv_cache_type"] is KvCacheType.Q4_0


class TestChatWindowLeftToTheEngineFit:
    """A window too small for a grounded prompt is raised, and the engine fits the layers."""

    @staticmethod
    def _fit(window: int):
        """A gguf-parser fit that answers *window* and records the offload it was priced at."""
        probed: list[int] = []

        def _fit(_path, *, gpu_layers: int, **_kwargs) -> int:
            probed.append(gpu_layers)
            return window

        return _fit, probed

    @pytest.fixture(autouse=True)
    def _flags(self, monkeypatch, tmp_path):
        monkeypatch.setattr(planning_mod, "plan_sizing_is_unified", lambda engine: False)
        monkeypatch.setattr(planning_mod, "_role_expert_offload", lambda _p, *, engine: ())
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        self.advertised: list[str] = []

        def _advertises(_binary, flag: str) -> bool:
            self.advertised.append(flag)
            return True

        monkeypatch.setattr("lilbee.providers.fleet.engines.llama.engine_advertises", _advertises)
        self.model = tmp_path / "chat.gguf"
        self.model.write_bytes(b"x" * 1024)
        self.meta = {"block_count": "28"}
        self.needed = planning_mod.engine_params.min_usable_chat_ctx()

    def _window(self, ctx_ceiling: int = 16384) -> int:
        return planning_mod.fit_chat_ctx(
            self.model, self.meta, available_bytes=2 * _GB, ctx_ceiling=ctx_ceiling, engine=LLAMA
        )

    def test_a_short_window_is_raised_to_a_grounded_prompt(self, monkeypatch) -> None:
        # Full offload leaves KV room for 512 tokens. The launch asks for the
        # smallest window that answers and the engine's fit moves the layers.
        fit, probed = self._fit(512)
        monkeypatch.setattr(planning_mod.fleet_ctx, "fit_single_ctx", fit)
        window = self._window()
        assert self.needed <= window < self.needed + 256
        assert window % 256 == 0
        assert probed == [-1]
        assert self.advertised == ["--fit-target"]

    def test_an_engine_without_the_fit_keeps_the_window(self, monkeypatch) -> None:
        # A bring-your-own llama-server older than the fit loads every layer, so
        # a raised window would not fit beside them: it starts with the base window.
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.engine_advertises", lambda _b, _flag: False
        )
        fit, _probed = self._fit(512)
        monkeypatch.setattr(planning_mod.fleet_ctx, "fit_single_ctx", fit)
        assert self._window() == 512

    def test_no_engine_binary_keeps_the_window(self, monkeypatch) -> None:
        from lilbee.providers.base import ProviderError

        def _missing() -> Path:
            raise ProviderError("llama-server binary not found.")

        monkeypatch.setattr("lilbee.providers.fleet.engines.llama.resolve_llama_server", _missing)
        fit, _probed = self._fit(512)
        monkeypatch.setattr(planning_mod.fleet_ctx, "fit_single_ctx", fit)
        assert self._window() == 512

    def test_a_cap_just_above_the_minimum_bounds_the_raise(self, monkeypatch) -> None:
        # The raise rounds 1000 up to 1024; a cap of 1010 sits between the two and wins.
        monkeypatch.setattr(planning_mod.engine_params, "min_usable_chat_ctx", lambda: 1000)
        fit, _probed = self._fit(512)
        monkeypatch.setattr(planning_mod.fleet_ctx, "fit_single_ctx", fit)
        assert self._window(ctx_ceiling=1010) == 1010

    def test_a_window_that_holds_a_grounded_prompt_is_kept(self, monkeypatch) -> None:
        fit, probed = self._fit(12288)
        monkeypatch.setattr(planning_mod.fleet_ctx, "fit_single_ctx", fit)
        assert self._window() == 12288
        assert probed == [-1]

    def test_a_weights_overflow_is_raised_for_the_engine_to_spill(self, monkeypatch) -> None:
        # A mixture-of-experts model bigger than the card: the engine keeps the
        # dense layers on the card and spills experts, so the window is served.
        fit, _probed = self._fit(512)
        monkeypatch.setattr(planning_mod.fleet_ctx, "fit_single_ctx", fit)
        weights = self.model.stat().st_size
        window = planning_mod.fit_chat_ctx(
            self.model,
            {"architecture": "qwen3moe", "expert_count": "128"},
            available_bytes=weights // 2,
            ctx_ceiling=16384,
            engine=LLAMA,
        )
        assert window >= self.needed

    def test_a_window_the_user_capped_below_the_minimum_is_not_raised(self, monkeypatch) -> None:
        fit, _probed = self._fit(512)
        monkeypatch.setattr(planning_mod.fleet_ctx, "fit_single_ctx", fit)
        assert self._window(ctx_ceiling=1024) == 512

    def test_a_user_set_offload_is_not_raised(self, monkeypatch) -> None:
        # The engine's fit stops at a numeric layer count, so nothing would move.
        monkeypatch.setattr(cfg, "n_gpu_layers", 20)
        fit, probed = self._fit(512)
        monkeypatch.setattr(planning_mod.fleet_ctx, "fit_single_ctx", fit)
        assert self._window() == 512
        assert probed == [20]

    def test_a_user_set_expert_offload_is_not_raised(self, monkeypatch) -> None:
        # The fit stops at user tensor overrides as well.
        monkeypatch.setattr(
            planning_mod, "_role_expert_offload", lambda _p, *, engine: ("exps=CPU",)
        )
        fit, _probed = self._fit(512)
        monkeypatch.setattr(planning_mod.fleet_ctx, "fit_single_ctx", fit)
        assert self._window() == 512

    def test_shared_memory_is_not_raised(self, monkeypatch) -> None:
        # Moving a layer off a unified-memory device frees nothing.
        monkeypatch.setattr(planning_mod, "plan_sizing_is_unified", lambda engine: True)
        fit, _probed = self._fit(512)
        monkeypatch.setattr(planning_mod.fleet_ctx, "fit_single_ctx", fit)
        assert self._window() == 512


class TestPlacementChargesAgainstFreeMemory:
    """VRAM another process is holding is not headroom the fleet can plan into."""

    @pytest.fixture(autouse=True)
    def _reset_probe(self):
        planning_mod.clear_plan_probe()
        yield
        planning_mod.clear_plan_probe()

    @staticmethod
    def _snapshot(monkeypatch, devices: list[FleetDevice]) -> None:
        """Capture the clean-box snapshot, where free bytes exclude only other tenants."""
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server", lambda: Path("/bin/srv")
        )
        monkeypatch.setattr(planning_mod, "_read_devices", lambda _b, engine: _reading(devices))
        monkeypatch.setattr("lilbee.providers.model_cache.free_system_memory", lambda: 64 * _GB)
        planning_mod.capture_plan_probe({WorkerRole.CHAT: LLAMA})

    def test_a_tenant_holding_vram_is_not_planned_over(self, monkeypatch) -> None:
        # A desktop compositor and a browser hold 20 of the card's 24 GiB. Charged
        # against total capacity the card reads as empty, so a 10 GiB model is
        # planned onto 4 GiB of real headroom and OOMs at load.
        held = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 4 * _GB)
        self._snapshot(monkeypatch, [held])
        placement = planning_mod._resolve_placement(
            None,
            [ModelPlacementInput(WorkerRole.CHAT, 10 * _GB)],
            {WorkerRole.CHAT: "ref"},
            [held],
            unified_budget=None,
            host_cards=planning_mod.HostCards([held]),
            charge_against_free=True,
            engines=engines_for_all_roles(LLAMA),
        )
        assert WorkerRole.CHAT in placement.tight_roles

    def test_an_empty_card_is_still_charged_at_its_usable_capacity(self, monkeypatch) -> None:
        idle = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 24 * _GB)
        self._snapshot(monkeypatch, [idle])
        placement = planning_mod._resolve_placement(
            None,
            [ModelPlacementInput(WorkerRole.CHAT, 10 * _GB)],
            {WorkerRole.CHAT: "ref"},
            [idle],
            unified_budget=None,
            host_cards=planning_mod.HostCards([idle]),
            charge_against_free=True,
            engines=engines_for_all_roles(LLAMA),
        )
        assert placement.tight_roles == {}
        assert placement.instances == (InstancePlan(WorkerRole.CHAT, (0,)),)

    def test_a_live_probe_keeps_charging_total_capacity(self, monkeypatch) -> None:
        """Without the clean-box snapshot, free bytes include the fleet's own models.

        The placement view re-resolves on a warm box, where the fleet's own
        residency is exactly what free memory is missing. Charging it there would
        report the running plan as unplaceable.
        """
        warm = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 1 * _GB)
        placement = planning_mod._resolve_placement(
            None,
            [ModelPlacementInput(WorkerRole.CHAT, 10 * _GB)],
            {WorkerRole.CHAT: "ref"},
            [warm],
            unified_budget=None,
            host_cards=planning_mod.HostCards([warm]),
            charge_against_free=False,
            engines=engines_for_all_roles(LLAMA),
        )
        assert placement.tight_roles == {}


class TestFlashAttentionParity:
    """One decision feeds both the estimate and the launch.

    The estimate's role set and the launch's disagreed: an LLM reranker is
    generative and launches with flash attention, but the registry marks RERANK
    as a non-flash role, so it was always sized as though it had none.
    """

    def test_an_llm_reranker_is_estimated_with_the_flash_it_launches_with(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "flash_attention", True)
        monkeypatch.setattr(planning_mod, "_fleet_backend", lambda engine: "CUDA")
        assert planning_mod.flash_attn_flag(engine=LLAMA) == "on"
        assert planning_mod._role_flash(WorkerRole.RERANK, RerankMode.LLM, engine=LLAMA) is True

    def test_a_cross_encoder_reranker_is_still_estimated_without_flash(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "flash_attention", True)
        monkeypatch.setattr(planning_mod, "_fleet_backend", lambda engine: "CUDA")
        assert (
            planning_mod._role_flash(WorkerRole.RERANK, RerankMode.CROSS_ENCODER, engine=LLAMA)
            is False
        )

    @pytest.mark.parametrize(
        ("flash", "backend", "on_cpu", "role", "mode", "expected"),
        [
            pytest.param(True, "CUDA", False, WorkerRole.CHAT, None, True, id="on-card"),
            pytest.param(True, "CUDA", True, WorkerRole.CHAT, None, True, id="on-cpu"),
            pytest.param(None, "Vulkan", False, WorkerRole.CHAT, None, False, id="auto-card"),
            pytest.param(None, "Vulkan", True, WorkerRole.CHAT, None, True, id="auto-cpu"),
            pytest.param(False, "CUDA", True, WorkerRole.CHAT, None, False, id="off-cpu"),
            pytest.param(None, "Vulkan", True, WorkerRole.EMBED, None, False, id="auto-cpu-embed"),
            pytest.param(
                None,
                "Vulkan",
                True,
                WorkerRole.RERANK,
                RerankMode.CROSS_ENCODER,
                False,
                id="auto-cpu-cross-encoder",
            ),
            pytest.param(
                None,
                "Vulkan",
                True,
                WorkerRole.RERANK,
                RerankMode.LLM,
                True,
                id="auto-cpu-llm-reranker",
            ),
        ],
    )
    def test_auto_is_assumed_on_only_where_the_weights_load_on_the_cpu(
        self,
        monkeypatch,
        flash: bool | None,
        backend: str,
        on_cpu: bool,
        role: WorkerRole,
        mode: RerankMode | None,
        expected: bool,
    ) -> None:
        monkeypatch.setattr(cfg, "flash_attention", flash)
        monkeypatch.setattr(planning_mod, "_fleet_backend", lambda engine: backend)
        assert planning_mod._role_flash(role, mode, engine=LLAMA, on_cpu=on_cpu) is expected

    def test_auto_is_still_estimated_as_though_off(self, monkeypatch) -> None:
        # Under auto the engine decides at load, so the estimate must assume the
        # larger no-flash cache rather than the one it might not get.
        monkeypatch.setattr(cfg, "flash_attention", None)
        monkeypatch.setattr(planning_mod, "_fleet_backend", lambda engine: "Vulkan")
        assert planning_mod.flash_attn_flag(engine=LLAMA) == "auto"
        assert planning_mod._role_flash(WorkerRole.CHAT, engine=LLAMA) is False


class TestSlotsAreChargedOnce:
    """The estimator is given a per-slot context and does the multiply itself.

    llama-server divides --ctx-size across --parallel slots, and the estimator
    ignores --parallel entirely, so whoever builds its command line has to carry
    the total. Leaving that to each caller had two of four sites passing the
    per-slot figure, which under-reserves KV by the whole slot count.
    """

    def test_estimator_argv_carries_the_total_context(self, monkeypatch) -> None:
        from lilbee.providers.fleet import vram as vram_mod

        # The argv names the parser's path, so a host with no gguf-parser on
        # PATH cannot build one. Stated here rather than inherited from whatever
        # the developer happens to have installed.
        monkeypatch.setattr(vram_mod, "resolve_gguf_parser", lambda: Path("/fake/gguf-parser"))
        argv = vram_mod.estimator_argv(
            "/m/m.gguf",
            ctx=4096,
            slots=4,
            gpu_layers=-1,
            flash_attn=True,
            kv_cache_type="q8_0",
            mmproj=None,
            tensor_split=(),
            batch_size=None,
        )
        assert argv[argv.index("--ctx-size") + 1] == "16384"
        assert argv[argv.index("--parallel") + 1] == "4"

    def test_the_slot_fit_can_step_down(self, tmp_path, monkeypatch) -> None:
        # Charged per slot, every probe in the descending search costs the same,
        # so the search can only ever answer its ceiling or 1.
        import json

        from lilbee.providers.fleet import vram as vram_mod

        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF")
        vram_mod._cached_footprint.cache_clear()
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", vram_mod.estimate_instance_footprint
        )
        monkeypatch.setattr(vram_mod, "resolve_gguf_parser", lambda: Path("/fake/gguf-parser"))

        def _priced_by_context(argv: list[str], _path: str) -> str:
            total = 10**9 + int(argv[argv.index("--ctx-size") + 1]) * 10**5
            return json.dumps(
                {
                    "metadata": {"fileSize": 0},
                    "estimate": {
                        "items": [
                            {"ram": {"uma": 0, "nonuma": 0}, "vrams": [{"uma": 0, "nonuma": total}]}
                        ]
                    },
                }
            )

        monkeypatch.setattr(vram_mod, "_run_parser", _priced_by_context)
        # 1e9 of weights plus 1e5 per token: two slots of 4096 fit, three do not.
        assert (
            planning_mod._fit_slots(
                4,
                WorkerRole.CHAT,
                model,
                4096,
                mmproj_path=None,
                unified=False,
                budget=10**9 + 8192 * 10**5,
                engine=LLAMA,
            )
            == 2
        )


class TestTheSharedPoolBacksTheMappedWeights:
    """One rule for the charge, the slot fit and the ctx fit on a shared pool."""

    @staticmethod
    def _parser(monkeypatch, tmp_path, *, file_size: int, per_token: int) -> Path:
        import json

        from lilbee.providers.fleet import vram as vram_mod

        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF")
        vram_mod._cached_footprint.cache_clear()
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", vram_mod.estimate_instance_footprint
        )
        monkeypatch.setattr(vram_mod, "resolve_gguf_parser", lambda: Path("/fake/gguf-parser"))

        def _priced_by_context(argv: list[str], _path: str) -> str:
            total = int(argv[argv.index("--ctx-size") + 1]) * per_token
            return json.dumps(
                {
                    "metadata": {"fileSize": file_size},
                    "estimate": {
                        "items": [
                            {
                                "ram": {"uma": 0, "nonuma": 0},
                                "vrams": [{"uma": total, "nonuma": total}],
                            }
                        ]
                    },
                }
            )

        monkeypatch.setattr(vram_mod, "_run_parser", _priced_by_context)
        return model

    def test_the_slot_fit_counts_the_weights_on_a_shared_pool_only(
        self, tmp_path, monkeypatch
    ) -> None:
        # The unified figure alone backs three slots in 1.5e9 bytes. The 1e9 bytes of
        # weights it leaves out leave room for one. A card keeps the three.
        model = self._parser(monkeypatch, tmp_path, file_size=10**9, per_token=10**5)

        def fit(*, unified: bool) -> int:
            return planning_mod._fit_slots(
                4,
                WorkerRole.CHAT,
                model,
                4096,
                mmproj_path=None,
                unified=unified,
                budget=int(1.5e9),
                engine=LLAMA,
            )

        assert fit(unified=True) == 1
        assert fit(unified=False) == 3

    def test_the_charge_is_the_unified_figure_plus_the_weights_on_a_shared_pool_only(
        self, tmp_path, monkeypatch
    ) -> None:
        model = self._parser(monkeypatch, tmp_path, file_size=5000, per_token=1)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
        shared = planning_mod._estimate_role(
            WorkerRole.EMBED, "ref", slots=1, unified_budget=10**9, engine=LLAMA
        )
        card = planning_mod._estimate_role(WorkerRole.EMBED, "ref", slots=1, engine=LLAMA)
        # The parser prices one token of context at one byte, so the figure is the ctx.
        assert shared.est_vram_bytes == card.est_vram_bytes + 5000
        assert card.est_vram_bytes > 0

    def test_the_slot_sizing_gets_the_shared_budget_and_the_chat_reservation(
        self, tmp_path, monkeypatch
    ) -> None:
        model = self._parser(monkeypatch, tmp_path, file_size=5000, per_token=1000)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
        seen: dict[str, object] = {}

        def _slots(*_a: object, **kw: object) -> int:
            seen.update(kw)
            return 1

        monkeypatch.setattr(planning_mod, "_slots_for", _slots)
        planning_mod._estimate_role(
            WorkerRole.EMBED,
            "ref",
            slots=None,
            unified_budget=7000,
            chat_reservation=3000,
            engine=LLAMA,
        )
        assert seen["unified_budget"] == 7000
        assert seen["chat_reservation"] == 3000

    def test_the_admission_path_hands_the_shared_budget_to_the_sizing(
        self, tmp_path, monkeypatch
    ) -> None:
        # The charge that admission records comes from the sizing step, so the shared
        # budget has to reach it: without it the weights drop out of the charge.
        model = self._parser(monkeypatch, tmp_path, file_size=5000, per_token=1000)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
        monkeypatch.setattr(planning_mod, "_cpu_offload_in_play", lambda: False)
        monkeypatch.setattr(planning_mod, "_role_weights_bytes", lambda *_a: 5000)

        def admit(unified_budget: int | None):
            return planning_mod._estimate_or_fallback(
                WorkerRole.EMBED,
                "ref",
                engine=LLAMA,
                unified_budget=unified_budget,
                chat_reservation=0,
                device_count=0,
                total_vram=0,
                skipped_not_installed={},
            )

        shared = admit(10**9)
        card = admit(None)
        assert shared is not None and card is not None
        assert shared.est_vram_bytes == card.est_vram_bytes + 5000


class TestSizingBudgetComesFromTheDevice:
    """ctx and slots are sized against the GPU that will run the model."""

    @pytest.fixture(autouse=True)
    def _reset_probe(self):
        planning_mod.clear_plan_probe()
        yield
        planning_mod.clear_plan_probe()

    @staticmethod
    def _capture(monkeypatch, devices: list[FleetDevice], *, host_ram: int) -> None:
        """Snapshot *devices* on a host with *host_ram* bytes of system RAM."""
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server", lambda: Path("/bin/srv")
        )
        monkeypatch.setattr(planning_mod, "_read_devices", lambda _b, engine: _reading(devices))
        monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: host_ram)
        monkeypatch.setattr("lilbee.providers.model_cache.free_system_memory", lambda: host_ram)

        # Nothing here may fall back to the host-memory read; reaching it is the
        # defect these tests exist to catch, so make it loud rather than plausible.
        def _host_read(*_a, **_k):
            raise AssertionError("sizing budget fell back to the host-memory read")

        monkeypatch.setattr("lilbee.providers.model_cache.get_available_memory", _host_read)
        planning_mod.capture_plan_probe({WorkerRole.CHAT: LLAMA})

    def test_discrete_card_is_not_sized_against_host_ram(self, monkeypatch) -> None:
        # A 24 GiB AMD card in a 128 GiB host. There is no AMD VRAM query, so the
        # host-RAM read hands the planner a budget four times the card.
        self._capture(
            monkeypatch,
            [FleetDevice("ROCm", 0, "gfx1100", 24 * _GB, 24 * _GB)],
            host_ram=128 * _GB,
        )
        assert planning_mod.plan_sizing_budget(engine=LLAMA) == int(
            24 * _GB * cfg.gpu_memory_fraction
        )

    def test_unified_device_is_sized_against_its_own_working_set(self, monkeypatch) -> None:
        # Metal reports recommendedMaxWorkingSetSize, which is below installed RAM.
        self._capture(
            monkeypatch,
            [FleetDevice("Metal", 0, "M3 Max", 48 * _GB, 48 * _GB, unified=True)],
            host_ram=64 * _GB,
        )
        assert planning_mod.plan_sizing_budget(engine=LLAMA) == int(
            48 * _GB * cfg.gpu_memory_fraction
        )

    def test_host_ram_still_sizes_a_gpu_less_host(self, monkeypatch) -> None:
        self._capture(monkeypatch, [], host_ram=32 * _GB)
        assert planning_mod.plan_sizing_budget(engine=LLAMA) == int(
            32 * _GB * cfg.gpu_memory_fraction
        )

    def test_launch_sizes_ctx_against_the_placed_card(self, tmp_path, monkeypatch) -> None:
        model = tmp_path / "chat.gguf"
        model.write_bytes(b"x" * 2048)
        small = FleetDevice("CUDA", 0, "3090", 24 * _GB, 24 * _GB)
        large = FleetDevice("CUDA", 1, "A6000", 48 * _GB, 48 * _GB)
        self._capture(monkeypatch, [small, large], host_ram=128 * _GB)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(cfg, "num_ctx", None)
        seen: list[int] = []

        def _record_fit(_path, _meta, *, available_bytes=None, engine):
            seen.append(available_bytes)
            return 4096

        monkeypatch.setattr("lilbee.providers.engine_params.resolve_chat_ctx", _record_fit)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(1,))
        planning_mod._launch_for(plan, "ref", {0: small, 1: large}, engine=LLAMA)
        assert seen == [int(48 * _GB * cfg.gpu_memory_fraction)]

    def test_unified_budgets_cap_at_the_devices_own_memory(self, monkeypatch) -> None:
        # An iGPU addressing 8 GiB of a 64 GiB host cannot host 60 GiB of models
        # just because the host has the RAM.
        igpu = FleetDevice("Vulkan", 0, "Radeon 780M", 8 * _GB, 8 * _GB, unified=True)
        self._capture(monkeypatch, [igpu], host_ram=64 * _GB)
        assert planning_mod._unified_memory_budget([igpu], engine=LLAMA) == 8 * _GB
        assert planning_mod._unified_admission_budget([igpu], engine=LLAMA) == 8 * _GB


class TestEmbedSlotsGuard:
    """The embed launch keeps one slot: batched requests on more slots return unequal vectors."""

    @staticmethod
    def _launch(role: WorkerRole, slots: int):
        from lilbee.providers.fleet.launch import InstanceLaunch

        return InstanceLaunch(
            role=role, argv=[], env_overrides={}, model="org/embed.gguf", slots=slots
        )

    @staticmethod
    def _plan_with_embed_slots(monkeypatch, slots: int):
        return TestEmbedSlotsGuard._plan_role_with_slots(monkeypatch, WorkerRole.EMBED, slots)

    @staticmethod
    def _plan_role_with_slots(monkeypatch, role: WorkerRole, slots: int):
        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([device], "Available devices:\n", spoke_protocol=True),
        )
        monkeypatch.setattr(
            planning_mod,
            "_server_model_inputs",
            lambda *_roles, **_kw: (
                [ModelPlacementInput(role, 1 * _GB)],
                {role: "org/embed.gguf"},
                0,
                {},
            ),
        )
        monkeypatch.setattr(
            planning_mod,
            "plan_placement",
            lambda inputs, devices, *, estimate_peak, unified_budget=None, **_kw: Placement(
                instances=(InstancePlan(role, (0,)),), unplaceable_roles=()
            ),
        )
        monkeypatch.setattr(
            planning_mod,
            "_draft_launch",
            _drafted(lambda *a, **kw: TestEmbedSlotsGuard._launch(role, slots)),
        )
        return planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))

    def test_the_default_embed_launch_keeps_one_slot(self) -> None:
        assert planning_mod._AUX_SLOTS == 1
        assert planning_mod._embed_slots_reason(self._launch(WorkerRole.EMBED, 1)) is None

    def test_an_embed_launch_with_four_slots_is_refused_with_the_count(self) -> None:
        reason = planning_mod._embed_slots_reason(self._launch(WorkerRole.EMBED, 4))
        assert reason is not None
        assert "org/embed.gguf" in reason
        assert "4 slots" in reason

    def test_other_roles_are_not_held_to_one_slot(self) -> None:
        assert planning_mod._embed_slots_reason(self._launch(WorkerRole.CHAT, 4)) is None

    def test_the_plan_refuses_an_embed_launch_with_more_than_one_slot(self, monkeypatch) -> None:
        plan = self._plan_with_embed_slots(monkeypatch, 4)
        assert plan.launches == ()
        assert "4 slots" in plan.refused_roles[WorkerRole.EMBED]

    def test_the_plan_keeps_an_embed_launch_with_one_slot(self, monkeypatch) -> None:
        plan = self._plan_with_embed_slots(monkeypatch, 1)
        assert [launch.role for launch in plan.launches] == [WorkerRole.EMBED]
        assert plan.refused_roles == {}

    @pytest.mark.parametrize("role", [WorkerRole.RERANK, WorkerRole.VISION])
    def test_the_plan_keeps_a_rerank_or_vision_launch_at_four_slots(
        self, monkeypatch, role: WorkerRole
    ) -> None:
        plan = self._plan_role_with_slots(monkeypatch, role, 4)
        assert [(launch.role, launch.slots) for launch in plan.launches] == [(role, 4)]
        assert plan.refused_roles == {}

    @pytest.mark.parametrize("role", [WorkerRole.RERANK, WorkerRole.VISION])
    def test_a_rerank_or_vision_launch_with_two_slots_has_no_reason(self, role) -> None:
        assert planning_mod._embed_slots_reason(self._launch(role, 2)) is None

    def test_an_embed_launch_with_no_slot_is_refused(self, monkeypatch) -> None:
        reason = planning_mod._embed_slots_reason(self._launch(WorkerRole.EMBED, 0))
        assert reason is not None
        assert "0 slots" in reason
        plan = self._plan_with_embed_slots(monkeypatch, 0)
        assert plan.launches == ()
        assert plan.refused_roles == {WorkerRole.EMBED: reason}

    def test_the_refusal_reason_reads_in_full(self) -> None:
        reason = planning_mod._embed_slots_reason(self._launch(WorkerRole.EMBED, 4))
        assert reason == (
            "The embed model org/embed.gguf would run on 4 slots, and batched requests then "
            "return different vectors for the same text. The embed server runs 1 slot, so it "
            "will not be served."
        )

    def test_the_embed_threshold_is_one_slot_and_so_is_the_rerank_default(self) -> None:
        assert planning_mod._embed_slots_reason(self._launch(WorkerRole.EMBED, 2)) is not None
        for role in (WorkerRole.EMBED, WorkerRole.RERANK):
            slots = planning_mod._slots_for(role, Path("/m/x.gguf"), 512, engine=LLAMA)
            assert slots == 1

    def test_the_refusal_reaches_the_caller_as_a_bad_request_with_the_same_text(
        self, monkeypatch
    ) -> None:
        from lilbee.providers.base import ProviderError, ProviderErrorKind
        from lilbee.providers.fleet.provider import FleetProvider

        plan = self._plan_with_embed_slots(monkeypatch, 4)
        provider = FleetProvider()
        provider._refused_roles = dict(plan.refused_roles)
        with pytest.raises(ProviderError) as raised:
            provider._raise_no_clients(WorkerRole.EMBED)
        assert str(raised.value) == plan.refused_roles[WorkerRole.EMBED]
        assert raised.value.kind is ProviderErrorKind.BAD_REQUEST

    def test_a_default_embed_launch_planned_for_real_keeps_one_slot(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        roles = (Role(WorkerRole.EMBED, 1),)
        prepare_host(monkeypatch, tmp_path, roles, 64 * _GB)
        engine = CardEngine("engine-e", tmp_path / "e", roles, cards_of((24,)))
        plan = planning_mod.plan_all_launches(engines=engines_for_all_roles(engine))
        assert [(launch.role, launch.slots) for launch in plan.launches] == [(WorkerRole.EMBED, 1)]
        assert plan.refused_roles == {}


class TestUnusableChatCtxReason:
    """A chat window below the minimum grounded prompt is refused, not served."""

    @staticmethod
    def _launch(role: WorkerRole, ctx: int, weights_bytes: int = 0):
        from lilbee.providers.fleet.launch import InstanceLaunch

        return InstanceLaunch(
            role=role,
            argv=[],
            env_overrides={},
            model="org/m.gguf",
            ctx=ctx,
            weights_bytes=weights_bytes,
        )

    def test_collapsed_window_names_the_numbers(self, monkeypatch) -> None:
        from lilbee.providers.engine_params import min_usable_chat_ctx

        monkeypatch.setattr(cfg, "num_ctx", None)
        reason = planning_mod._unusable_chat_ctx_reason(self._launch(WorkerRole.CHAT, 512), [])
        assert reason is not None
        assert "512" in reason
        assert str(min_usable_chat_ctx()) in reason
        assert "loads, but" in reason

    def test_weights_larger_than_the_free_memory_do_not_fit(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "num_ctx", None)
        card = FleetDevice("CUDA", 0, "gpu", 8 * _GB, 1 * _GB)
        launch = self._launch(WorkerRole.CHAT, 512, weights_bytes=6 * _GB)
        reason = planning_mod._unusable_chat_ctx_reason(launch, [card])
        assert reason is not None
        assert "does not fit" in reason
        assert "loads" not in reason

    def test_weights_within_the_free_memory_load(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "num_ctx", None)
        card = FleetDevice("CUDA", 0, "gpu", 8 * _GB, 7 * _GB)
        launch = self._launch(WorkerRole.CHAT, 512, weights_bytes=6 * _GB)
        reason = planning_mod._unusable_chat_ctx_reason(launch, [card])
        assert reason is not None
        assert "loads, but" in reason

    def test_trained_window_below_the_minimum_names_the_window(self, monkeypatch) -> None:
        from lilbee.providers.engine_params import min_usable_chat_ctx

        monkeypatch.setattr(cfg, "num_ctx", None)
        card = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        launch = replace(self._launch(WorkerRole.CHAT, 512, weights_bytes=1 * _GB), trained_ctx=512)
        reason = planning_mod._unusable_chat_ctx_reason(launch, [card])
        assert reason is not None
        assert reason == (
            "The chat model org/m.gguf was trained for a 512-token window, and a grounded "
            f"answer needs about {min_usable_chat_ctx()} tokens (system prompt, a retrieved "
            "source, the question, and room for the answer), so it will not be served. "
            "Use a model with a larger trained window."
        )

    def test_a_one_token_trained_window_names_the_window(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "num_ctx", None)
        launch = replace(self._launch(WorkerRole.CHAT, 1), trained_ctx=1)
        reason = planning_mod._unusable_chat_ctx_reason(launch, [])
        assert reason is not None
        assert "was trained for a 1-token window" in reason

    def test_trained_window_that_holds_a_prompt_blames_memory(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "num_ctx", None)
        launch = replace(self._launch(WorkerRole.CHAT, 512), trained_ctx=32768)
        reason = planning_mod._unusable_chat_ctx_reason(launch, [])
        assert reason is not None
        assert "memory left after its weights backs only a 512-token context" in reason
        assert "trained" not in reason

    def test_trained_window_equal_to_the_minimum_blames_memory(self, monkeypatch) -> None:
        from lilbee.providers.engine_params import min_usable_chat_ctx

        monkeypatch.setattr(cfg, "num_ctx", None)
        launch = replace(self._launch(WorkerRole.CHAT, 512), trained_ctx=min_usable_chat_ctx())
        reason = planning_mod._unusable_chat_ctx_reason(launch, [])
        assert reason is not None
        assert "memory left after its weights backs only a 512-token context" in reason
        assert "trained" not in reason

    def test_two_cards_name_the_cards_memory_in_gib(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "num_ctx", None)
        cards = [
            FleetDevice("CUDA", 0, "gpu", 8 * _GB, 1 * _GB),
            FleetDevice("CUDA", 1, "gpu", 8 * _GB, 1 * _GB),
        ]
        launch = self._launch(WorkerRole.CHAT, 512, weights_bytes=1 * _GB)
        reason = planning_mod._unusable_chat_ctx_reason(launch, cards)
        assert reason is not None
        assert "Other processes hold 14.0 GiB of the cards' 16.0 GiB." in reason

    def test_a_card_with_little_memory_left_prints_in_mib_not_zero_gib(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "num_ctx", None)
        cards = [FleetDevice("CUDA", 0, "gpu", 512 * 1024**2, 100 * 1024**2)]
        launch = self._launch(WorkerRole.CHAT, 512, weights_bytes=1)
        reason = planning_mod._unusable_chat_ctx_reason(launch, cards)
        assert reason is not None
        assert "Other processes hold 412 MiB of the card's 512 MiB." in reason
        assert " 0.0 GiB" not in reason

    def test_usable_window_passes(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "num_ctx", None)
        launch = self._launch(WorkerRole.CHAT, 8192)
        assert planning_mod._unusable_chat_ctx_reason(launch, []) is None

    def test_num_ctx_pin_bypasses_the_check(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "num_ctx", 512)
        launch = self._launch(WorkerRole.CHAT, 512)
        assert planning_mod._unusable_chat_ctx_reason(launch, []) is None

    def test_sub_minimum_target_is_an_explicit_choice(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "num_ctx", None)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 1024)
        launch = self._launch(WorkerRole.CHAT, 1024)
        assert planning_mod._unusable_chat_ctx_reason(launch, []) is None

    def test_sub_minimum_num_ctx_max_is_an_explicit_choice(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "num_ctx", None)
        monkeypatch.setattr(cfg, "num_ctx_max", 1024)
        launch = self._launch(WorkerRole.CHAT, 512)
        assert planning_mod._unusable_chat_ctx_reason(launch, []) is None

    def test_non_chat_roles_are_ignored(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "num_ctx", None)
        launch = self._launch(WorkerRole.EMBED, 512)
        assert planning_mod._unusable_chat_ctx_reason(launch, []) is None


class TestPlacementFindingsLog:
    """plan_launches tells the user about tight and unservable placements."""

    def test_tight_role_logs_a_memory_is_tight_warning(self, caplog) -> None:
        import logging

        placement = Placement(
            instances=(InstancePlan(role=WorkerRole.VISION, devices=(0,)),),
            unplaceable_roles=(),
            tight_roles={WorkerRole.VISION: int(4.1 * _GB)},
        )
        with caplog.at_level(logging.WARNING, logger="lilbee.providers.fleet.planning"):
            planning_mod._log_placement_findings(
                placement,
                {WorkerRole.VISION: "org/ocr.gguf"},
            )
        assert "Memory is tight for the vision model org/ocr.gguf" in caplog.text
        assert "4.1 GiB" in caplog.text
        assert "will still load on demand" in caplog.text

    def test_unplaceable_shared_memory_role_still_warns_it_gets_no_server(self, caplog) -> None:
        import logging

        placement = Placement(
            instances=(),
            unplaceable_roles=(WorkerRole.CHAT,),
        )
        with caplog.at_level(logging.WARNING, logger="lilbee.providers.fleet.planning"):
            planning_mod._log_refused_roles(
                placement,
                {WorkerRole.CHAT: "org/chat.gguf"},
                engines_for_all_roles(LLAMA),
                [],
                [],
                planning_mod.HostCards([]),
                unified_budget=_GB,
                capacity={},
            )
        assert "will not be served" in caplog.text

    def test_tiny_shortfall_never_reads_as_zero(self, caplog) -> None:
        import logging

        placement = Placement(
            instances=(InstancePlan(role=WorkerRole.VISION, devices=(0,)),),
            unplaceable_roles=(),
            tight_roles={WorkerRole.VISION: 10 * 1024 * 1024},
        )
        with caplog.at_level(logging.WARNING, logger="lilbee.providers.fleet.planning"):
            planning_mod._log_placement_findings(
                placement,
                {WorkerRole.VISION: "org/ocr.gguf"},
            )
        assert "0.0 GiB" not in caplog.text
        assert "0.1 GiB" in caplog.text


class TestSizingFailureFallsBackToAnAnalyticFloor:
    """A model the estimator cannot size is enrolled at weights plus the cache and
    buffers it will allocate, not at weight bytes alone: the engine allocates all
    three, and charging only the first fits models that cannot fit. Weight bytes
    remain a physics bound: weights alone exceeding total VRAM refuses with a
    clear message."""

    @pytest.fixture
    def _sizing_boom(self, tmp_path, monkeypatch):
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        model = tmp_path / "unsizable.gguf"
        model.write_bytes(b"G" * 4096)

        def boom(role, ref, **_k):
            if role is WorkerRole.CHAT:
                raise ProviderError(
                    "unexpected estimator output",
                    kind=ProviderErrorKind.SERVER,
                )
            return ModelPlacementInput(role, 512)

        monkeypatch.setattr(planning_mod, "_estimate_role", boom)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(cfg, "chat_model", "org/repo/unsizable.gguf")
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/embed.gguf")
        monkeypatch.setattr(cfg, "reranker_model", "")
        monkeypatch.setattr(cfg, "vision_model", "")
        return model

    def test_unsizable_model_enrolls_above_its_file_size(self, _sizing_boom, caplog) -> None:
        import logging

        with caplog.at_level(logging.WARNING):
            inputs, _refs, _res, _skipped = planning_mod._server_model_inputs(
                total_vram=24 * _GB, engines=engines_for_all_roles(LLAMA)
            )
        by_role = {i.role: i for i in inputs}
        # The file is 4096 bytes; the KV cache it will allocate dwarfs that.
        assert by_role[WorkerRole.CHAT].est_vram_bytes > 4096
        assert "floor rather than an estimate" in caplog.text

    def test_a_cut_off_weights_folder_is_still_enrolled_at_its_on_disk_size(
        self, _sizing_boom, tmp_path, monkeypatch, caplog
    ) -> None:
        import logging

        folder = tmp_path / "cut-folder"
        folder.mkdir()
        (folder / "model.safetensors").write_bytes(safetensors_bytes(4000)[:1000])
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: folder)
        with caplog.at_level(logging.WARNING):
            inputs, _refs, _res, _skipped = planning_mod._server_model_inputs(
                total_vram=24 * _GB, engines=engines_for_all_roles(LLAMA)
            )
        assert WorkerRole.CHAT in {i.role for i in inputs}
        assert "could not size model" not in caplog.text

    def test_a_cut_off_weights_folder_on_the_cpu_charges_its_on_disk_size(
        self, _sizing_boom, tmp_path, monkeypatch
    ) -> None:
        folder = tmp_path / "cut-folder"
        folder.mkdir()
        (folder / "model.safetensors").write_bytes(safetensors_bytes(4000)[:1000])
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: folder)
        charged = planning_mod._estimate_cpu_role(
            WorkerRole.CHAT, "org/repo/unsizable.gguf", engine=LLAMA, skipped_not_installed={}
        )
        assert charged is not None
        assert (charged.est_vram_bytes, charged.est_ram_bytes) == (0, 1000)

    def test_weights_beyond_every_pool_refuse_with_a_clear_message(
        self, _sizing_boom, monkeypatch, caplog
    ) -> None:
        import logging

        # Past VRAM and system memory together there is nowhere for a layer to
        # go; short of that the engine spills and the role is still served.
        monkeypatch.setattr(planning_mod.model_cache, "total_system_memory", lambda: 1024)
        with caplog.at_level(logging.WARNING):
            inputs, _refs, _res, _skipped = planning_mod._server_model_inputs(
                total_vram=1024, engines=engines_for_all_roles(LLAMA)
            )
        assert WorkerRole.CHAT not in {i.role for i in inputs}
        assert "nowhere for its layers to go" in caplog.text

    def test_weights_bound_stands_down_under_partial_offload(
        self, _sizing_boom, monkeypatch, caplog
    ) -> None:
        import logging

        monkeypatch.setattr(cfg, "n_gpu_layers", 10)
        with caplog.at_level(logging.WARNING):
            inputs, _refs, _res, _skipped = planning_mod._server_model_inputs(
                total_vram=1024, engines=engines_for_all_roles(LLAMA)
            )
        assert WorkerRole.CHAT in {i.role for i in inputs}
        assert "weights alone" not in caplog.text

    def test_unresolvable_file_still_skips(self, tmp_path, monkeypatch, caplog) -> None:
        import logging

        from lilbee.providers.base import ProviderError, ProviderErrorKind

        def boom(role, ref, **_k):
            raise ProviderError(
                "unexpected estimator output",
                kind=ProviderErrorKind.SERVER,
            )

        def no_path(_r):
            raise ProviderError("no file", kind=ProviderErrorKind.NOT_FOUND)

        monkeypatch.setattr(planning_mod, "_estimate_role", boom)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", no_path)
        monkeypatch.setattr(cfg, "chat_model", "org/repo/ghost.gguf")
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/embed.gguf")
        monkeypatch.setattr(cfg, "reranker_model", "")
        monkeypatch.setattr(cfg, "vision_model", "")
        with caplog.at_level(logging.WARNING):
            inputs, _refs, _res, _skipped = planning_mod._server_model_inputs(
                engines=engines_for_all_roles(LLAMA)
            )
        assert inputs == []
        assert "could not size" in caplog.text

    def test_unsizable_vision_model_counts_its_mmproj(self, tmp_path, monkeypatch, caplog) -> None:
        import logging

        from lilbee.providers.base import ProviderError, ProviderErrorKind

        model = tmp_path / "vl.gguf"
        model.write_bytes(b"G" * 4096)
        mmproj = tmp_path / "mmproj.gguf"
        mmproj.write_bytes(b"G" * 1024)

        def boom(role, ref, **_k):
            if role is WorkerRole.VISION:
                raise ProviderError(
                    "unexpected estimator output",
                    kind=ProviderErrorKind.SERVER,
                )
            return ModelPlacementInput(role, 512)

        monkeypatch.setattr(planning_mod, "_estimate_role", boom)
        monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: mmproj)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(cfg, "chat_model", "org/repo/chat.gguf")
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/embed.gguf")
        monkeypatch.setattr(cfg, "reranker_model", "")
        monkeypatch.setattr(cfg, "vision_model", "org/repo/vl.gguf")
        with caplog.at_level(logging.WARNING):
            inputs, _refs, _res, _skipped = planning_mod._server_model_inputs(
                total_vram=24 * _GB, engines=engines_for_all_roles(LLAMA)
            )
        by_role = {i.role: i for i in inputs}
        # The projector still counts toward the weights the floor is built on.
        assert by_role[WorkerRole.VISION].est_vram_bytes > 4096 + 1024

    def test_fit_slots_returns_single_slot_when_estimator_fails(
        self, tmp_path, monkeypatch
    ) -> None:
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        def boom(*_a, **_k):
            raise ProviderError("unparseable", kind=ProviderErrorKind.SERVER)

        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", boom)
        slots = planning_mod._fit_slots(
            4,
            WorkerRole.CHAT,
            tmp_path / "m.gguf",
            2048,
            mmproj_path=None,
            unified=False,
            budget=8 * _GB,
            engine=LLAMA,
        )
        assert slots == 1


def _moe_request(**fields):
    from lilbee.providers.fleet.engines.base import LaunchRequest

    return LaunchRequest(
        binary=Path("/bin/llama-server"),
        model_path=Path("/m.gguf"),
        devices=(0,),
        slots=1,
        ctx_per_slot=4096,
        **{"n_gpu_layers": -1, **fields},
    )


class TestMoeCacheSizing:
    _CARD = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 20 * _GB)

    @pytest.fixture(autouse=True)
    def _whole_card(self, monkeypatch) -> None:
        monkeypatch.setattr(planning_mod, "usable_vram_fraction", lambda: 1.0)

    def test_spare_is_the_card_less_the_estimate_the_other_roles_and_the_margin(self) -> None:
        request = _moe_request(expert_offload=("exps_a",))
        mib = planning_mod._moe_cache_mib(request, self._CARD, 10 * _GB, 2 * _GB)
        assert mib == (20 - 10 - 2 - 1) * 1024

    def test_a_cpu_moe_launch_gets_the_cache_too(self) -> None:
        request = _moe_request(expert_offload=("exps_a",))
        mib = planning_mod._moe_cache_mib(request, self._CARD, 10 * _GB, 0)
        assert mib == (20 - 10 - 1) * 1024

    def test_no_cache_without_an_offload(self) -> None:
        assert planning_mod._moe_cache_mib(_moe_request(), self._CARD, 10 * _GB, 0) is None

    @pytest.mark.parametrize("estimate", [None, 0])
    def test_no_cache_without_a_real_estimate(self, estimate) -> None:
        request = _moe_request(expert_offload=("exps_a",))
        assert planning_mod._moe_cache_mib(request, self._CARD, estimate, 0) is None

    def test_no_cache_when_no_layer_is_on_the_card(self) -> None:
        request = _moe_request(expert_offload=("exps_a",), n_gpu_layers=0)
        assert planning_mod._moe_cache_mib(request, self._CARD, 10 * _GB, 0) is None

    def test_no_cache_without_a_single_card(self) -> None:
        request = _moe_request(expert_offload=("exps_a",))
        assert planning_mod._moe_cache_mib(request, None, 10 * _GB, 0) is None

    def test_no_cache_on_a_cpu_target(self) -> None:
        request = _moe_request(expert_offload=("exps_a",), target=RoleTarget.CPU)
        assert planning_mod._moe_cache_mib(request, self._CARD, 10 * _GB, 0) is None

    def test_no_cache_when_less_than_a_mebibyte_is_spare(self) -> None:
        request = _moe_request(expert_offload=("exps_a",))
        assert planning_mod._moe_cache_mib(request, self._CARD, 19 * _GB, 0) is None
        assert planning_mod._moe_cache_mib(request, self._CARD, 19 * _GB - 1024, 0) is None


def test_expert_offload_is_ignored_on_a_dense_model(monkeypatch) -> None:
    # No expert tensors to move, so the flag would be a silent no-op.
    monkeypatch.setattr(cfg, "cpu_moe", True)
    assert planning_mod.expert_offload_all({"architecture": "qwen3"}) is False


def test_expert_offload_applies_to_a_sparse_model(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "cpu_moe", True)
    assert planning_mod.expert_offload_all({"expert_count": "128"}) is True


def test_expert_offload_layer_count_applies_to_a_sparse_model(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "n_cpu_moe", 16)
    assert planning_mod.expert_offload_layers({"expert_count": "128"}) == 16


def test_expert_offload_survives_unparsable_expert_count(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "cpu_moe", True)
    assert planning_mod.expert_offload_all({"expert_count": "many"}) is False


def test_expert_offload_lets_a_sparse_model_bigger_than_vram_through(monkeypatch) -> None:
    # Oversize weights are legitimate once a sparse model's experts live in RAM.
    monkeypatch.setattr(cfg, "cpu_moe", True)
    monkeypatch.setattr(cfg, "n_gpu_layers", None)
    assert planning_mod._weights_exceed_hardware(80 * 1024**3, 24 * 1024**3, is_moe=True) is False


def test_expert_offload_still_refuses_a_dense_model_over_vram(monkeypatch) -> None:
    # A dense model gains no offload flags, so its weights really must fit: keep
    # the guided refusal instead of a raw load-time OOM.
    monkeypatch.setattr(cfg, "cpu_moe", True)
    monkeypatch.setattr(cfg, "n_gpu_layers", None)
    monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: 16 * 1024**3)
    assert planning_mod._weights_exceed_hardware(80 * 1024**3, 24 * 1024**3, is_moe=False) is True


def test_oversize_model_is_still_refused_without_expert_offload(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "cpu_moe", False)
    monkeypatch.setattr(cfg, "n_cpu_moe", None)
    monkeypatch.setattr(cfg, "n_gpu_layers", None)
    monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: 16 * 1024**3)
    assert planning_mod._weights_exceed_hardware(80 * 1024**3, 24 * 1024**3, is_moe=True) is True


def test_zero_n_cpu_moe_is_not_effective_offload(monkeypatch) -> None:
    # n_cpu_moe <= 0 moves nothing; treat it as no offload, so
    # a dense OR sparse model over VRAM is still refused rather than silently OOM.
    monkeypatch.setattr(cfg, "cpu_moe", False)
    monkeypatch.setattr(cfg, "n_cpu_moe", 0)
    monkeypatch.setattr(cfg, "n_gpu_layers", None)
    monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: 16 * 1024**3)
    assert planning_mod._expert_offload_configured() is False
    assert planning_mod._weights_exceed_hardware(80 * 1024**3, 24 * 1024**3, is_moe=True) is True
    assert planning_mod.expert_offload_layers({"expert_count": "128"}) is None


def test_a_model_past_every_pool_names_both_pools(caplog) -> None:
    # No setting rearranges layers into memory that does not exist, so the
    # message names the sizes rather than a knob to turn.
    with caplog.at_level("WARNING"):
        planning_mod._warn_weights_exceed(WorkerRole.CHAT, "m/huge", 800 * 1024**3, 24 * 1024**3)
    assert "GPU memory" in caplog.text
    assert "system memory" in caplog.text
    assert "cpu_moe" not in caplog.text
    assert "n_gpu_layers" not in caplog.text


def test_a_model_past_only_vram_is_told_it_will_spill(caplog) -> None:
    with caplog.at_level("WARNING"):
        planning_mod._warn_weights_spill(WorkerRole.CHAT, "m/dense", 80 * 1024**3, 24 * 1024**3)
    assert "system memory" in caplog.text
    assert "slower" in caplog.text


def test_ref_is_moe_reads_the_model_metadata(monkeypatch) -> None:
    monkeypatch.setattr(planning_mod, "_is_moe", lambda _meta: True)
    monkeypatch.setattr(
        "lilbee.providers.engine_params.resolve_model_path", lambda _ref: Path("/m/moe.gguf")
    )
    monkeypatch.setattr("lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {})
    assert planning_mod._ref_is_moe("m/moe", engine=LLAMA) is True


def test_ref_is_moe_is_false_for_an_unresolvable_model(monkeypatch) -> None:
    # The caller is already reporting a failure; a metadata read must not raise
    # over the top of it.
    def _boom(_ref):
        raise OSError("gone")

    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", _boom)
    assert planning_mod._ref_is_moe("m/missing", engine=LLAMA) is False


def test_estimator_argv_has_no_override_tensor_without_offload(monkeypatch) -> None:
    from lilbee.providers.fleet import vram as vram_mod

    # Resolve no real binary: this pins argv construction, and CI runners have no
    # bundled gguf-parser (resolve would raise and fail the test environmentally).
    monkeypatch.setattr(vram_mod, "resolve_gguf_parser", lambda: Path("/fake/gguf-parser"))
    argv = vram_mod.estimator_argv(
        "/m/m.gguf",
        ctx=4096,
        slots=1,
        gpu_layers=-1,
        flash_attn=True,
        kv_cache_type="q8_0",
        mmproj=None,
        tensor_split=(),
        batch_size=None,
    )
    assert "--override-tensor" not in argv


def test_estimator_argv_charges_offloaded_experts_to_cpu(monkeypatch) -> None:
    # Without this the estimate charges the GPU for experts the launch keeps in
    # system memory, and the planner sizes slots against a footprint that never exists.
    from lilbee.providers.fleet import vram as vram_mod

    # Resolve no real binary: this pins argv construction, and CI runners have no
    # bundled gguf-parser (resolve would raise and fail the test environmentally).
    monkeypatch.setattr(vram_mod, "resolve_gguf_parser", lambda: Path("/fake/gguf-parser"))
    argv = vram_mod.estimator_argv(
        "/m/m.gguf",
        ctx=4096,
        slots=1,
        gpu_layers=-1,
        flash_attn=True,
        kv_cache_type="q8_0",
        mmproj=None,
        tensor_split=(),
        batch_size=None,
        expert_offload=(r"blk\.0\.ffn_x", r"blk\.1\.ffn_x"),
    )
    value = argv[argv.index("--override-tensor") + 1]
    assert value == r"blk\.0\.ffn_x=CPU,blk\.1\.ffn_x=CPU"


def test_estimator_argv_keeps_the_rest_of_the_command_after_the_override(monkeypatch) -> None:
    from lilbee.providers.fleet import vram as vram_mod

    monkeypatch.setattr(vram_mod, "resolve_gguf_parser", lambda: Path("/fake/gguf-parser"))
    argv = vram_mod.estimator_argv(
        "/m/m.gguf",
        ctx=4096,
        slots=1,
        gpu_layers=-1,
        flash_attn=True,
        kv_cache_type="q8_0",
        mmproj="/m/proj.gguf",
        tensor_split=(),
        batch_size=None,
        expert_offload=(r"blk\.0\.ffn_x",),
    )
    at = argv.index("--override-tensor")
    assert argv[0] == str(Path("/fake/gguf-parser"))
    assert argv[argv.index("--path") + 1] == "/m/m.gguf"
    assert argv[argv.index("--ctx-size") + 1] == "4096"
    assert argv[at:] == [
        "--override-tensor",
        r"blk\.0\.ffn_x=CPU",
        vram_mod._FLAG_MMPROJ,
        "/m/proj.gguf",
    ]


@pytest.mark.parametrize(
    ("count", "expected"), [("1", True), ("8", True), ("0", False), ("junk", False), (None, False)]
)
def test_a_model_is_moe_when_the_file_declares_at_least_one_expert(count, expected) -> None:
    assert planning_mod._is_moe({} if count is None else {"expert_count": count}) is expected
    assert planning_mod._is_moe(None) is False


_PROBE_EXPERTS = ("blk.0.moe_custom_experts.weight", "blk.1.moe_custom_experts.weight")


def _probe_expert_sites(monkeypatch, tmp_path: Path, *, devices: int) -> dict[str, object]:
    """Launch a chat on *devices* cards and record the experts each estimate site is given."""
    from lilbee.providers.fleet.adapters import expert_offload_patterns

    model = tmp_path / "moe.gguf"
    model.write_bytes(GGUF_MAGIC + b"x" * 2048)
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.read_gguf_metadata",
        lambda p: {"expert_count": "8"} if p == model else {},
    )
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_expert_tensor_names",
        lambda p, _count: _PROBE_EXPERTS if p == model else (),
    )
    monkeypatch.setattr(cfg, "num_ctx", None)
    monkeypatch.setattr(cfg, "cpu_moe", True)
    monkeypatch.setattr(cfg, "n_cpu_moe", None)
    seen: dict[str, object] = {
        "expected": expert_offload_patterns(_PROBE_EXPERTS, cpu_moe=True, n_cpu_moe=None)
    }

    def _fit(_model_path, *, expert_offload, **_k) -> int:
        seen["fit"] = expert_offload
        return 4096

    def _reserve(_engine, request, *, unified) -> int:
        seen["reserve"] = request.expert_offload
        return 4 * _GB

    def _held(_engine, request, *, one_pool, weights_bytes) -> tuple[int, int]:
        seen["held"] = request.expert_offload
        return 0, 0

    monkeypatch.setattr("lilbee.providers.fleet.ctx.fit_split_ctx", _fit)
    monkeypatch.setattr(planning_mod, "_declared_reserve", _reserve)
    monkeypatch.setattr(planning_mod, "_held_host_memory", _held)
    cards = {i: FleetDevice("CUDA", i, "gpu", 80 * _GB, 70 * _GB) for i in range(devices)}
    plan = InstancePlan(
        role=WorkerRole.CHAT,
        devices=tuple(cards),
        tensor_split=(1,) * devices if devices > 1 else (),
    )
    planning_mod._launch_for(plan, "ref", cards, engine=LLAMA)
    return seen


def test_the_split_chat_ctx_fit_sees_the_experts_the_file_declares(monkeypatch, tmp_path) -> None:
    seen = _probe_expert_sites(monkeypatch, tmp_path, devices=2)
    assert seen["expected"]
    assert seen["fit"] == seen["expected"]


def test_the_declared_reserve_estimate_sees_the_experts_the_file_declares(
    monkeypatch, tmp_path
) -> None:
    seen = _probe_expert_sites(monkeypatch, tmp_path, devices=1)
    assert seen["reserve"] == seen["expected"]


def test_the_held_host_memory_estimate_sees_the_experts_the_file_declares(
    monkeypatch, tmp_path
) -> None:
    seen = _probe_expert_sites(monkeypatch, tmp_path, devices=2)
    assert seen["held"] == seen["expected"]


def test_estimate_offload_charges_the_tensors_the_file_marks_as_experts(
    monkeypatch, tmp_path: Path
) -> None:
    # The estimate moves the tensors the file declares as routed experts,
    # whatever their names are, and leaves the shared expert and the router on the GPU.
    import json

    model = tmp_path / "moe.gguf"
    model.write_bytes(GGUF_MAGIC + b"x" * 64)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.read_gguf_metadata",
        lambda _p: {"expert_count": "4"},
    )

    def tensor(name: str, *dims: int) -> dict[str, object]:
        return {"name": name, "nDimensions": len(dims), "dimensions": list(dims), "type": 0}

    tensors = [
        tensor("blk.0.ffn_up_exps.weight", 8, 6, 4),
        tensor("blk.0.moe_custom_experts.weight", 8, 3, 4),
        tensor("blk.0.ffn_up_shexp.weight", 8, 6),
        tensor("blk.0.ffn_gate_inp.weight", 8, 4),
    ]
    monkeypatch.setattr(
        "lilbee.providers.fleet.binary.resolve_gguf_parser", lambda: Path("/fake/gguf-parser")
    )
    monkeypatch.setattr(
        "lilbee.providers.fleet.proc.run_bounded",
        lambda *_a, **_k: (json.dumps({"header": {"metadataKV": []}, "tensorInfos": tensors}), 0),
    )
    monkeypatch.setattr(cfg, "cpu_moe", True)
    monkeypatch.setattr(cfg, "n_cpu_moe", None)
    patterns = planning_mod._role_expert_offload(model, engine=LLAMA)
    charged = {t["name"] for t in tensors if any(re.search(p, str(t["name"])) for p in patterns)}
    assert charged == {"blk.0.ffn_up_exps.weight", "blk.0.moe_custom_experts.weight"}


def test_estimate_offload_for_a_layer_count_stops_at_that_block(
    monkeypatch, tmp_path: Path
) -> None:
    model = tmp_path / "moe.gguf"
    model.write_bytes(GGUF_MAGIC + b"x" * 64)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.read_gguf_metadata",
        lambda _p: {"expert_count": "4"},
    )
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_expert_tensor_names",
        lambda _p, _n: ("blk.0.a_exps.weight", "blk.1.a_exps.weight", "blk.2.a_exps.weight"),
    )
    monkeypatch.setattr(cfg, "cpu_moe", False)
    monkeypatch.setattr(cfg, "n_cpu_moe", 2)
    assert planning_mod._role_expert_offload(model, engine=LLAMA) == (
        r"^blk\.0\.(?:a_exps\.weight)$",
        r"^blk\.1\.(?:a_exps\.weight)$",
    )


def test_estimate_offloads_nothing_for_a_dense_model(monkeypatch, tmp_path: Path) -> None:
    model = tmp_path / "dense.gguf"
    model.write_bytes(b"x" * 64)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.read_gguf_metadata",
        lambda _p: {"architecture": "qwen3"},
    )
    monkeypatch.setattr(cfg, "cpu_moe", True)
    assert planning_mod._role_expert_offload(model, engine=LLAMA) == ()


def test_resolve_split_chat_slots_uses_all_when_every_window_fits() -> None:
    # fit_fn returns the full window at every slot count -> take the max.
    slots, ctx = planning_mod._resolve_split_chat_slots(lambda _n: 65536)
    assert slots == planning_mod._CHAT_SLOTS
    assert ctx == 65536


def test_resolve_split_chat_slots_falls_to_one_on_a_tight_split() -> None:
    # More slots shrink the per-slot window below the single-slot full window.
    def fit(n: int) -> int:
        return 65536 if n == 1 else 20000

    slots, ctx = planning_mod._resolve_split_chat_slots(fit)
    assert slots == 1
    assert ctx == 65536


def test_resolve_split_chat_slots_bounds_the_expensive_probes() -> None:
    """Every fit_fn call is a full search whose probes shell out to gguf-parser.

    They run while this process holds the cross-process build lock other lilbee
    starts wait on without a deadline, so the count must grow with the log of
    the slot ceiling, not with the ceiling itself. The tight split is the case
    that used to pay for every count.
    """
    import math

    probes: list[int] = []

    def fit(n: int) -> int:
        probes.append(n)
        return 65536 if n == 1 else 20000  # nothing above one slot fits

    slots, _ctx = planning_mod._resolve_split_chat_slots(fit)
    assert slots == 1
    budget = 1 + math.ceil(math.log2(planning_mod._CHAT_SLOTS))
    assert len(probes) <= budget, f"{len(probes)} searches, expected at most {budget}"


def test_resolve_split_chat_slots_picks_the_largest_fitting_count() -> None:
    # Two full windows fit but not three or four.
    def fit(n: int) -> int:
        return 40000 if n <= 2 else 12000

    slots, _ctx = planning_mod._resolve_split_chat_slots(fit)
    assert slots == 2


def test_resolve_split_chat_slots_stays_single_when_the_fit_is_the_floor() -> None:
    # A degenerate floor fit is a give-up value, not a verified fit; never multiply it.
    from lilbee.providers.model_cache import _DYNAMIC_CTX_FLOOR

    slots, ctx = planning_mod._resolve_split_chat_slots(lambda _n: _DYNAMIC_CTX_FLOOR)
    assert slots == 1
    assert ctx == _DYNAMIC_CTX_FLOOR


def test_role_model_placeable_true_for_installed_fitting_model(monkeypatch) -> None:
    monkeypatch.setattr(planning_mod, "_vision_without_mmproj", lambda _r, _ref: False)
    monkeypatch.setattr(planning_mod, "_role_weights_bytes", lambda _r, _ref: 10 * 1024**3)
    monkeypatch.setattr(planning_mod, "_weights_exceed_hardware", lambda _w, _v, **_k: False)
    monkeypatch.setattr(planning_mod, "_ref_is_moe", lambda _ref, *, engine: False)
    _ref = type("R", (), {"is_remote": False})()
    monkeypatch.setattr(planning_mod, "parse_model_ref", lambda _r: _ref)
    assert planning_mod.role_model_placeable(
        WorkerRole.CHAT, "org/repo/m.gguf", 80 * 1024**3, engine=LLAMA
    )


def test_role_model_placeable_false_when_not_installed(monkeypatch) -> None:
    monkeypatch.setattr(planning_mod, "_vision_without_mmproj", lambda _r, _ref: False)
    monkeypatch.setattr(planning_mod, "_role_weights_bytes", lambda _r, _ref: 0)  # not installed
    _ref = type("R", (), {"is_remote": False})()
    monkeypatch.setattr(planning_mod, "parse_model_ref", lambda _r: _ref)
    assert not planning_mod.role_model_placeable(
        WorkerRole.EMBED, "org/repo/m.gguf", 80 * 1024**3, engine=LLAMA
    )


def test_role_model_placeable_false_when_weights_exceed_vram(monkeypatch) -> None:
    monkeypatch.setattr(planning_mod, "_vision_without_mmproj", lambda _r, _ref: False)
    monkeypatch.setattr(planning_mod, "_role_weights_bytes", lambda _r, _ref: 200 * 1024**3)
    monkeypatch.setattr(planning_mod, "_weights_exceed_hardware", lambda w, v, **_k: w > v)
    monkeypatch.setattr(planning_mod, "_ref_is_moe", lambda _ref, *, engine: False)
    _ref = type("R", (), {"is_remote": False})()
    monkeypatch.setattr(planning_mod, "parse_model_ref", lambda _r: _ref)
    assert not planning_mod.role_model_placeable(
        WorkerRole.CHAT, "org/repo/m.gguf", 80 * 1024**3, engine=LLAMA
    )


def test_role_model_placeable_false_for_a_remote_ref(monkeypatch) -> None:
    # A remote (SDK-routed) ref is never placed on the local engine.
    _ref = type("R", (), {"is_remote": True})()
    monkeypatch.setattr(planning_mod, "parse_model_ref", lambda _r: _ref)
    assert not planning_mod.role_model_placeable(
        WorkerRole.CHAT, "openrouter/gpt", 80 * 1024**3, engine=LLAMA
    )


@pytest.mark.parametrize(
    ("remote", "projector", "weights", "exceeds", "words"),
    [
        (True, False, 1, False, "runs on a remote service"),
        (False, True, 1, False, "has no projector file"),
        (False, False, 0, False, "no weight files that lilbee can read"),
        (False, False, 1, True, "needs more memory than this computer has"),
        (False, False, 1, False, "needs more memory than this computer has"),
    ],
    ids=["remote", "projector", "weights", "memory", "placeable-falls-back-to-memory"],
)
def test_role_unplaceable_reason_names_the_cause_and_the_role(
    monkeypatch, remote: bool, projector: bool, weights: int, exceeds: bool, words: str
) -> None:
    _ref = type("R", (), {"is_remote": remote})()
    monkeypatch.setattr(planning_mod, "parse_model_ref", lambda _r: _ref)
    monkeypatch.setattr(planning_mod, "_vision_lacks_mmproj", lambda _r, _ref: projector)
    monkeypatch.setattr(planning_mod, "_role_weights_bytes", lambda _r, _ref: weights)
    monkeypatch.setattr(planning_mod, "_weights_exceed_hardware", lambda _w, _v, **_k: exceeds)
    monkeypatch.setattr(planning_mod, "_ref_is_moe", lambda _ref, *, engine: False)
    reason = planning_mod.role_unplaceable_reason(WorkerRole.VISION, "org/m", 1, engine=LLAMA)
    assert words in reason
    assert "org/m" in reason


def test_a_vision_role_without_a_projector_logs_the_projector_warning_once(
    monkeypatch, caplog
) -> None:
    monkeypatch.setattr(planning_mod, "_vision_ref_needs_projector", lambda _ref: True)
    monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _ref: None)
    with caplog.at_level("WARNING"):
        assert not planning_mod.role_model_placeable(WorkerRole.VISION, "org/m", 1, engine=LLAMA)
        reason = planning_mod.role_unplaceable_reason(WorkerRole.VISION, "org/m", 1, engine=LLAMA)
    assert "no projector file" in reason
    assert sum("no mmproj" in message for message in caplog.messages) == 1


def test_placeable_total_vram_reuses_the_captured_probe(monkeypatch) -> None:
    _pin_snapshot(monkeypatch, (_card(40 * _GB), _card(40 * _GB, index=1)))
    assert planning_mod.placeable_total_vram(engine=LLAMA) == 80 * _GB


def test_placeable_total_vram_zero_when_unprobeable(monkeypatch) -> None:
    from lilbee.providers.base import ProviderError

    monkeypatch.setattr(
        type(planning_mod._plan_probe_store), "captured", staticmethod(lambda: False)
    )

    def _boom(*_a, **_k):
        raise ProviderError("no binary")

    monkeypatch.setattr("lilbee.providers.fleet.engines.llama.resolve_llama_server", _boom)
    assert planning_mod.placeable_total_vram(engine=LLAMA) == 0


def test_assert_engine_probeable_probes_without_capturing_a_snapshot(monkeypatch) -> None:
    # The build precondition enumerates devices (surfacing a wedge) but must not
    # store a plan snapshot; that stays with the clean-box capture after the stop.
    called: list[bool] = []
    monkeypatch.setattr(
        planning_mod,
        "_read_devices",
        lambda binary, engine: (
            called.append(True),
            planning_mod.DeviceReading([], EngineBackend.UNKNOWN),
        )[1],
    )
    planning_mod._plan_probe_store.clear()
    planning_mod.assert_engine_probeable(engine=LLAMA)
    assert called == [True]  # it enumerated devices...
    assert planning_mod._plan_probe_store.get(LLAMA.name) is None  # ...but took no snapshot


def test_integrated_gpu_keeps_the_shared_ram_budget(monkeypatch) -> None:
    """An iGPU's reported total is system RAM, not headroom on top of it."""
    monkeypatch.setattr("lilbee.providers.model_cache.free_system_memory", lambda: 10 * 10**9)
    monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: 15 * 10**9)
    igpu = FleetDevice("Vulkan", 0, "Iris Xe", 15 * 10**9, 15 * 10**9, unified=True)
    assert planning_mod._unified_memory_budget([igpu], engine=LLAMA) is not None


def test_apple_silicon_keeps_the_shared_ram_budget(monkeypatch) -> None:
    """Metal reports a working-set slice of system RAM, so the same holds."""
    monkeypatch.setattr("lilbee.providers.model_cache.free_system_memory", lambda: 20 * 10**9)
    monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: 34 * 10**9)
    metal = FleetDevice("MTL", 0, "Apple M1 Pro", 22 * 10**9, 22 * 10**9, unified=True)
    assert planning_mod._unified_memory_budget([metal], engine=LLAMA) is not None


def test_a_discrete_card_beside_an_igpu_still_lifts_the_budget() -> None:
    """One device with memory of its own is enough; VRAM is the constraint then."""
    igpu = FleetDevice("Vulkan", 0, "Iris Xe", 15 * 10**9, 15 * 10**9, unified=True)
    dgpu = FleetDevice("Vulkan", 1, "RTX 4090", 24 * 10**9, 24 * 10**9)
    assert planning_mod._unified_memory_budget([igpu, dgpu], engine=LLAMA) is None


def test_metal_devices_are_recognised_as_unified(monkeypatch) -> None:
    """The Apple case is decided by backend, since the size ratio cannot decide it."""
    from lilbee.providers.fleet import gpu_select
    from lilbee.providers.fleet.devices import _is_unified

    # The CUDA leg asks the host's real Vulkan loader otherwise, so this passed
    # on macOS and CI (no loader) and failed on any Linux box with mesa.
    monkeypatch.setattr(gpu_select, "vulkan_device_types_by_name", dict)

    assert _is_unified("MTL", "Apple M3 Max") is True
    assert _is_unified("Metal", "Apple M3 Max") is True
    assert _is_unified("CUDA", "NVIDIA RTX A5000") is False


def test_engine_reporting_no_devices_is_believed_over_the_host_loader(monkeypatch) -> None:
    """A CPU-only build on a desktop with mesa must plan as CPU, not as a GPU box.

    --list-devices prints every non-CPU device the engine can use, so an empty
    list is a fact. Fabricating devices from the host loader plans a fleet onto
    GPUs the engine cannot see: the pins are no-ops, the shared-RAM guard is off
    because the list looked non-empty, and every role loads full weights into
    RAM while running on the CPU anyway.
    """
    from pathlib import Path as _Path

    from lilbee.providers.fleet import gpu_select

    probe = SimpleNamespace(
        devices=[],
        output="Available devices:\n",
        spoke_protocol=True,
        refused_all=False,
        backend=EngineBackend.CPU,
        has_listing=True,
    )
    monkeypatch.setattr(llama_mod, "probe_devices", lambda _b: probe)
    monkeypatch.setattr(planning_mod.model_cache, "has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(
        "lilbee.providers.fleet.cuda_runtime.assert_cuda_devices_usable", lambda *_a: None
    )
    # The host loader can see a GPU; the engine still cannot use it.
    monkeypatch.setattr(
        gpu_select, "_enumerate_vulkan_devices", lambda: [loader_card(0, 8 * 10**9)]
    )

    assert planning_mod.resolve_devices(_Path("/fake/llama-server"), engine=LLAMA) == []


def test_a_probe_that_could_not_run_still_falls_back(monkeypatch) -> None:
    """No output means no information, which is the one case worth guessing in."""
    from pathlib import Path as _Path

    from lilbee.providers.fleet import gpu_select

    probe = SimpleNamespace(
        devices=[],
        output="",
        spoke_protocol=False,
        refused_all=False,
        backend=EngineBackend.UNKNOWN,
        has_listing=True,
    )
    monkeypatch.setattr(llama_mod, "probe_devices", lambda _b: probe)
    monkeypatch.setattr(planning_mod.model_cache, "has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(
        "lilbee.providers.fleet.cuda_runtime.assert_cuda_devices_usable", lambda *_a: None
    )
    monkeypatch.setattr(
        gpu_select, "_enumerate_vulkan_devices", lambda: [loader_card(0, 8 * 10**9)]
    )
    monkeypatch.setattr(gpu_select, "integrated_vulkan_indices", frozenset)

    devices = planning_mod.resolve_devices(_Path("/fake/llama-server"), engine=LLAMA)
    assert [(d.backend, d.index) for d in devices] == [("Vulkan", 0)]


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in engine is a shell script")
def test_a_build_without_list_devices_falls_back_to_the_host_loader(
    monkeypatch, tmp_path, caplog
) -> None:
    """A real child process that prints usage text and exits 1, as a build without the flag does."""
    from lilbee.providers.fleet import gpu_select

    engine = tmp_path / "llama-server"
    engine.write_text(
        "#!/bin/sh\necho 'error: invalid argument: --list-devices'\nexit 1\n", encoding="utf-8"
    )
    engine.chmod(0o755)
    monkeypatch.setattr(planning_mod.model_cache, "has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(
        gpu_select, "_enumerate_vulkan_devices", lambda: [loader_card(0, 8 * 10**9)]
    )
    monkeypatch.setattr(gpu_select, "integrated_vulkan_indices", frozenset)

    with caplog.at_level("WARNING"):
        devices = planning_mod.resolve_devices(engine, engine=LLAMA)

    assert [(d.backend, d.index, d.from_loader) for d in devices] == [("Vulkan", 0, True)]
    assert any("does not appear to support the flag" in r.getMessage() for r in caplog.records)
    assert any("device probe returned nothing" in r.getMessage() for r in caplog.records)


def test_an_engine_with_no_device_listing_gets_no_loader_warning(monkeypatch, caplog) -> None:
    """ik_llama.cpp never runs a listing, so "the probe returned nothing" would be false."""
    from pathlib import Path as _Path

    from lilbee.providers.fleet import gpu_select
    from lilbee.providers.fleet.engines.ik_llama import IK_LLAMA

    monkeypatch.setattr(
        gpu_select, "_enumerate_vulkan_devices", lambda: [loader_card(0, 8 * 10**9)]
    )
    monkeypatch.setattr(gpu_select, "integrated_vulkan_indices", frozenset)

    with caplog.at_level("WARNING"):
        devices = planning_mod.resolve_devices(_Path("/fake/ik-server"), engine=IK_LLAMA)

    assert [(d.backend, d.index, d.from_loader) for d in devices] == [("Vulkan", 0, True)]
    assert caplog.records == []


def test_an_engine_that_does_not_know_the_flag_still_reaches_the_fallback(monkeypatch) -> None:
    """A build predating --list-devices prints usage text and exits non-zero.

    The probe merges stderr into stdout, so gating the fallback on "no output"
    read that usage text as an authoritative empty device list and planned a GPU
    host as CPU-only, which is a regression against what these users had.
    """
    from pathlib import Path as _Path

    from lilbee.providers.fleet import gpu_select

    probe = SimpleNamespace(
        devices=[],
        output="error: invalid argument: --list-devices\n",
        spoke_protocol=False,
        refused_all=False,
        backend=EngineBackend.UNKNOWN,
        has_listing=True,
    )
    monkeypatch.setattr(llama_mod, "probe_devices", lambda _b: probe)
    monkeypatch.setattr(planning_mod.model_cache, "has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(
        "lilbee.providers.fleet.cuda_runtime.assert_cuda_devices_usable", lambda *_a: None
    )
    monkeypatch.setattr(
        gpu_select, "_enumerate_vulkan_devices", lambda: [loader_card(0, 8 * 10**9)]
    )
    monkeypatch.setattr(gpu_select, "integrated_vulkan_indices", frozenset)

    devices = planning_mod.resolve_devices(_Path("/fake/llama-server"), engine=LLAMA)

    assert [(d.backend, d.index) for d in devices] == [("Vulkan", 0)]


def test_vulkan_launches_pin_by_name_not_by_raw_index() -> None:
    """--device takes the names --list-devices printed, the space we parsed from."""
    from lilbee.providers.fleet.planning import _device_names

    vulkan = (FleetDevice("Vulkan", 0, "", 0, 0), FleetDevice("Vulkan", 2, "", 0, 0))
    assert _device_names(vulkan) == ("Vulkan0", "Vulkan2")


def test_non_vulkan_backends_keep_pinning_through_env() -> None:
    """CUDA, ROCm and SYCL compose their variables in the probe's own space."""
    from lilbee.providers.fleet.planning import _device_names

    assert _device_names((FleetDevice("CUDA", 0, "", 0, 0),)) == ()
    assert _device_names((FleetDevice("ROCm", 0, "", 0, 0),)) == ()
    assert _device_names(()) == ()


class TestFlashAttentionIsBackendAware:
    """Forcing --flash-attn on took the decision away from the engine everywhere.

    llama.cpp's Vulkan flash-attn coverage lags CUDA's and has been incomplete on
    Intel's mesa driver, which is what a Tiger Lake laptop reported as a chat
    slowdown. Under 'auto' a quantized V cache makes llama.cpp force flash
    attention on, so the KV cache stays f16 there.
    """

    def _on_backend(self, monkeypatch, backend: str | None) -> None:
        monkeypatch.setattr(planning_mod, "_fleet_backend", lambda engine: backend)
        monkeypatch.setattr(cfg, "flash_attention", None)
        monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q8_0)

    @pytest.mark.parametrize("backend", ["CUDA", "ROCm", "HIP", "Metal", "MTL"])
    def test_backends_with_full_coverage_are_unchanged(self, monkeypatch, backend: str) -> None:
        """Every host that works today must keep the argv it has now."""
        self._on_backend(monkeypatch, backend)
        assert planning_mod.flash_attn_flag(engine=LLAMA) == "on"
        assert planning_mod.chat_cache_type_flag(engine=LLAMA) == "q8_0"

    def test_an_unknown_backend_keeps_todays_behaviour(self, monkeypatch) -> None:
        self._on_backend(monkeypatch, None)
        assert planning_mod.flash_attn_flag(engine=LLAMA) == "on"
        assert planning_mod.chat_cache_type_flag(engine=LLAMA) == "q8_0"

    @pytest.mark.parametrize("backend", ["Vulkan", "SYCL"])
    def test_lagging_backends_defer_to_the_engine_and_leave_the_cache_unquantized(
        self, monkeypatch, backend: str
    ) -> None:
        """A quantized V would make the engine force flash attention on under auto."""
        self._on_backend(monkeypatch, backend)
        assert planning_mod.flash_attn_flag(engine=LLAMA) == "auto"
        assert planning_mod.chat_cache_type_flag(engine=LLAMA) is None

    def test_explicit_off_no_longer_asks_for_an_impossible_v_cache(self, monkeypatch) -> None:
        """flash_attention=false with a quantized KV type asked llama-server for
        'V cache quantization requires flash_attn', so it never started."""
        self._on_backend(monkeypatch, "CUDA")
        monkeypatch.setattr(cfg, "flash_attention", False)
        assert planning_mod.flash_attn_flag(engine=LLAMA) == "off"
        assert planning_mod.chat_cache_type_flag(engine=LLAMA) is None

    def test_the_estimate_does_not_assume_flash_attention_under_auto(self, monkeypatch) -> None:
        """The engine decides at load; assuming it would size KV below what the
        launch may need."""
        self._on_backend(monkeypatch, "Vulkan")
        assert planning_mod._role_flash(WorkerRole.CHAT, engine=LLAMA) is False
        self._on_backend(monkeypatch, "CUDA")
        assert planning_mod._role_flash(WorkerRole.CHAT, engine=LLAMA) is True


def test_clearing_the_device_cache_also_clears_what_the_loader_said(monkeypatch) -> None:
    """The loader's answers are held for the process lifetime otherwise, so a
    driver reload or a newly plugged eGPU would never be noticed."""
    from lilbee.providers.fleet import gpu_select

    readings = iter(
        [
            [gpu_select.VulkanDevice(0, gpu_select.VkDeviceType.INTEGRATED_GPU, "iGPU", 0, 0)],
            [gpu_select.VulkanDevice(0, gpu_select.VkDeviceType.DISCRETE_GPU, "eGPU", 0, 0)],
        ]
    )
    monkeypatch.setattr(gpu_select, "_enumerate_vulkan_devices", lambda: next(readings))
    gpu_select.vulkan_device_types_by_name.cache_clear()
    gpu_select.integrated_vulkan_indices.cache_clear()
    try:
        assert gpu_select.vulkan_device_types_by_name() == {
            "iGPU": gpu_select.VkDeviceType.INTEGRATED_GPU
        }

        planning_mod.clear_read_device_cache()

        assert gpu_select.vulkan_device_types_by_name() == {
            "eGPU": gpu_select.VkDeviceType.DISCRETE_GPU
        }
    finally:
        gpu_select.vulkan_device_types_by_name.cache_clear()
        gpu_select.integrated_vulkan_indices.cache_clear()


class TestLoaderDerivedDevicesAreSizedAgainstButNeverPinned:
    """The fallback holds raw loader ordinals; --device speaks the engine's own
    post-filter naming.

    Loader order [llvmpipe, iGPU] leaves the iGPU at raw index 1, so a pin would
    say Vulkan1 while a Vulkan-capable engine names its only device Vulkan0: an
    invalid-device error, or the wrong adapter where there are more.
    """

    def test_a_loader_derived_device_is_not_pinned(self) -> None:
        from lilbee.providers.fleet.planning import _device_names

        loader = (FleetDevice(VULKAN_BACKEND, 1, "", 8 * _GB, 8 * _GB, from_loader=True),)

        assert _device_names(loader) == ()

    def test_engine_parsed_devices_are_still_pinned_by_name(self) -> None:
        from lilbee.providers.fleet.planning import _device_names

        parsed = (
            FleetDevice(VULKAN_BACKEND, 0, "Card A", 8 * _GB, 8 * _GB),
            FleetDevice(VULKAN_BACKEND, 2, "Card C", 8 * _GB, 8 * _GB),
        )

        assert _device_names(parsed) == ("Vulkan0", "Vulkan2")

    def test_the_fallback_marks_what_it_builds(self, monkeypatch) -> None:
        """The flag has to be set where the devices are invented, or the rule
        above is decoration."""
        from pathlib import Path as _Path

        from lilbee.providers.fleet import gpu_select

        probe = SimpleNamespace(
            devices=[],
            output="",
            spoke_protocol=False,
            refused_all=False,
            backend=EngineBackend.UNKNOWN,
            has_listing=True,
        )
        monkeypatch.setattr(llama_mod, "probe_devices", lambda _b: probe)
        monkeypatch.setattr(planning_mod.model_cache, "has_nvidia_gpu", lambda: False)
        monkeypatch.setattr(
            gpu_select, "_enumerate_vulkan_devices", lambda: [loader_card(1, 8 * _GB)]
        )
        monkeypatch.setattr(gpu_select, "integrated_vulkan_indices", frozenset)

        devices = planning_mod.resolve_devices(_Path("/fake/llama-server"), engine=LLAMA)

        assert [d.from_loader for d in devices] == [True]
        assert planning_mod._device_names(tuple(devices)) == ()


class TestARefusedDeviceIsAlsoKeptFromTheEngine:
    """A CPU-shaped plan does not make the engine use the CPU.

    Without a pin, ggml's fallback takes the first non-CPU adapter, i.e. the one
    lilbee refused, and offloads every layer onto it while placement budgeted
    against system RAM.
    """

    def test_the_launch_names_no_device(self, monkeypatch) -> None:
        _pin_snapshot(monkeypatch, engine_devices_all_refused=True)

        assert planning_mod._no_device_pin(engine=LLAMA) == ("none",)

    def test_a_plain_cpu_host_is_left_unpinned(self, monkeypatch) -> None:
        """Nothing was refused, so there is nothing to keep the engine off."""
        _pin_snapshot(monkeypatch, engine_devices_all_refused=False)

        assert planning_mod._no_device_pin(engine=LLAMA) == ()

    def test_no_snapshot_means_no_claim(self, monkeypatch) -> None:
        monkeypatch.setattr(
            type(planning_mod._plan_probe_store), "captured", staticmethod(lambda: False)
        )

        assert planning_mod._no_device_pin(engine=LLAMA) == ()

    def test_a_placed_gpu_still_wins_over_the_cpu_pin(self, monkeypatch) -> None:
        """The refusal pin is a fallback for an empty device list, not an override."""
        _pin_snapshot(monkeypatch, engine_devices_all_refused=True)
        chosen = (FleetDevice(VULKAN_BACKEND, 0, "Card A", 8 * _GB, 8 * _GB),)

        names = planning_mod._device_names(chosen) or (planning_mod._no_device_pin(engine=LLAMA))

        assert names == ("Vulkan0",)


def test_capturing_the_plan_snapshot_probes_the_engine_once(monkeypatch) -> None:
    """--list-devices is a subprocess against a driver that may be wedged, with a
    minute-long timeout. Devices and the all-refused fact come from one run."""
    from lilbee.providers.fleet.devices import DeviceProbe

    runs: list[int] = []

    def _counting(_binary, **_kw) -> DeviceProbe:
        runs.append(1)
        return DeviceProbe(
            [FleetDevice("CUDA", 0, "A", 24 * _GB, 20 * _GB)],
            "Available devices:\n",
            spoke_protocol=True,
        )

    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.resolve_llama_server", lambda: Path("/bin/srv")
    )
    monkeypatch.setattr(
        "lilbee.providers.fleet.cuda_runtime.assert_cuda_devices_usable", lambda *_a: None
    )
    monkeypatch.setattr(
        "lilbee.providers.fleet.rocm_runtime.assert_rocm_devices_usable", lambda *_a: None
    )
    monkeypatch.setattr(llama_mod, "probe_devices", _counting)
    monkeypatch.setattr("lilbee.providers.model_cache.free_system_memory", lambda: 64 * _GB)
    planning_mod.clear_plan_probe()
    try:
        planning_mod.capture_plan_probe({WorkerRole.CHAT: LLAMA})
    finally:
        planning_mod.clear_plan_probe()

    assert len(runs) == 1, f"ran --list-devices {len(runs)} times for one snapshot"


class TestTheFleetBackendWithoutAPlanSnapshot:
    """Flash-attention and KV choices ask which backend the host plans onto.

    Outside a planning pass there is no snapshot, so the question falls to the
    read cache, and a probe that cannot run must answer "unknown" rather than
    propagate out of a flag decision.
    """

    def test_the_read_cache_answers_when_no_snapshot_exists(self, monkeypatch) -> None:
        monkeypatch.setattr(
            type(planning_mod._plan_probe_store), "captured", staticmethod(lambda: False)
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server", lambda: Path("/bin/srv")
        )
        monkeypatch.setattr(
            type(planning_mod._read_device_cache),
            "get",
            staticmethod(
                lambda _b, engine: _reading([FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)])
            ),
        )

        assert planning_mod._fleet_backend(engine=LLAMA) == "CUDA"

    def test_a_probe_that_cannot_run_yields_no_backend(self, monkeypatch) -> None:
        from lilbee.providers.base import ProviderError

        def _boom(_b, engine):
            raise ProviderError("probe wedged")

        monkeypatch.setattr(
            type(planning_mod._plan_probe_store), "captured", staticmethod(lambda: False)
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server", lambda: Path("/bin/srv")
        )
        monkeypatch.setattr(type(planning_mod._read_device_cache), "get", staticmethod(_boom))

        assert planning_mod._fleet_backend(engine=LLAMA) is None

    def test_a_host_with_no_devices_yields_no_backend(self, monkeypatch) -> None:
        monkeypatch.setattr(
            type(planning_mod._plan_probe_store), "captured", staticmethod(lambda: False)
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server", lambda: Path("/bin/srv")
        )
        monkeypatch.setattr(
            type(planning_mod._read_device_cache),
            "get",
            staticmethod(lambda _b, engine: _reading([])),
        )

        assert planning_mod._fleet_backend(engine=LLAMA) is None


class TestTheFleetBackendFromThePlanSnapshot:
    """Inside a planning pass the backend comes from the snapshot, so a whole
    pass answers consistently even as the live probe changes underneath it."""

    def test_the_snapshot_names_the_backend(self, monkeypatch) -> None:
        _pin_snapshot(monkeypatch, (FleetDevice("ROCm", 0, "AMD", 24 * _GB, 23 * _GB),))

        assert planning_mod._fleet_backend(engine=LLAMA) == "ROCm"

    def test_a_snapshot_of_a_gpu_less_host_names_none(self, monkeypatch) -> None:
        _pin_snapshot(monkeypatch)

        assert planning_mod._fleet_backend(engine=LLAMA) is None

    def test_the_snapshot_wins_over_the_live_probe(self, monkeypatch) -> None:
        """A live read under a loaded fleet can disagree; the pass must not."""
        _pin_snapshot(monkeypatch, (FleetDevice("CUDA", 0, "NVIDIA", 24 * _GB, 23 * _GB),))

        def _must_not_run(_b, engine):
            raise AssertionError("the live probe was consulted despite a snapshot")

        monkeypatch.setattr(
            type(planning_mod._read_device_cache), "get", staticmethod(_must_not_run)
        )

        assert planning_mod._fleet_backend(engine=LLAMA) == "CUDA"


class TestABusyUnifiedHostStillServesASmallModel:
    """Admission and sizing ask different questions of the same RAM.

    Routing unified hosts to the refusing path made admission read instantaneous
    free RAM, so CI refused a 0.6B chat model on a macOS runner that was merely
    busy: "does not fit available memory and will not be served". The plan
    defines the whole intended residency, so what it must fit is the machine,
    not the machine's current moment.
    """

    def _host(self, monkeypatch, *, total: int, free: int) -> list[FleetDevice]:
        monkeypatch.setattr("lilbee.providers.model_cache.total_system_memory", lambda: total)
        monkeypatch.setattr(planning_mod, "_plan_free_system_memory", lambda engine: free)
        return [FleetDevice("MTL", 0, "Apple M2", total, free, unified=True)]

    def test_admission_charges_the_machine_not_the_moment(self, monkeypatch) -> None:
        devices = self._host(monkeypatch, total=16 * _GB, free=1 * _GB)

        assert planning_mod._unified_admission_budget(devices, engine=LLAMA) > 8 * _GB

    def test_sizing_still_charges_what_is_free(self, monkeypatch) -> None:
        """Context and slots must fit what can actually be backed right now."""
        devices = self._host(monkeypatch, total=16 * _GB, free=1 * _GB)

        assert planning_mod._unified_memory_budget(devices, engine=LLAMA) < 2 * _GB

    def test_a_dedicated_host_has_neither_budget(self, monkeypatch) -> None:
        devices = [FleetDevice("CUDA", 0, "NVIDIA", 24 * _GB, 23 * _GB)]

        assert planning_mod._unified_memory_budget(devices, engine=LLAMA) is None
        assert planning_mod._unified_admission_budget(devices, engine=LLAMA) is None

    def test_a_model_larger_than_the_machine_is_still_refused(self, monkeypatch) -> None:
        """The refusal the routing change exists for has to survive the fix."""
        from lilbee.providers.fleet.placement import ModelPlacementInput, plan_placement

        devices = self._host(monkeypatch, total=16 * _GB, free=8 * _GB)
        budget = planning_mod._unified_admission_budget(devices, engine=LLAMA)

        assert budget is not None
        plan = plan_placement(
            [ModelPlacementInput(WorkerRole.CHAT, 40 * _GB)],
            [(0, 16 * _GB)],
            estimate_peak=lambda _r, ratio, _cards: tuple(40 * _GB for _ in ratio),
            unified_budget=budget,
        )

        assert WorkerRole.CHAT in plan.unplaceable_roles


class TestDeviceProbeEmptyRetry:
    """A transient empty device probe on a GPU host is re-probed before it is
    treated as fatal; a persistently empty probe still fails loud, and a CPU
    host (no GPU) is not retried."""

    _EMPTY = DeviceProbe(
        devices=[], output="ggml_cuda_init: initialization error", spoke_protocol=True
    )
    _OK = DeviceProbe(devices=[_card(24_000_000_000)], output="", spoke_protocol=True)

    def _gpu_present(self, monkeypatch, present=True):
        monkeypatch.setattr(
            "lilbee.providers.fleet.gpu_hardware.installed_gpu_vendor_ids",
            lambda: {"nvidia"} if present else set(),
        )
        monkeypatch.setattr(planning_mod.time, "sleep", lambda *_: None)

    def test_transient_empty_probe_recovers(self, monkeypatch):
        self._gpu_present(monkeypatch)
        seq = [self._EMPTY, self._OK]
        monkeypatch.setattr(llama_mod, "probe_devices", lambda *a, **k: seq.pop(0))
        assert [d.index for d in planning_mod.resolve_devices(Path("/x"), engine=LLAMA)] == [0]

    def test_persistent_empty_still_raises(self, monkeypatch):
        from lilbee.providers.base import ProviderError

        self._gpu_present(monkeypatch)
        calls = {"n": 0}

        def _probe(*a, **k):
            calls["n"] += 1
            return self._EMPTY

        monkeypatch.setattr(llama_mod, "probe_devices", _probe)

        def _raise(*a, **k):
            raise ProviderError("no cuda device")

        monkeypatch.setattr(
            "lilbee.providers.fleet.cuda_runtime.assert_cuda_devices_usable", _raise
        )
        with pytest.raises(ProviderError):
            planning_mod.resolve_devices(Path("/x"), engine=LLAMA)
        assert calls["n"] == 5  # 1 initial + 4 retries, then fatal

    def test_healthy_probe_not_retried(self, monkeypatch):
        self._gpu_present(monkeypatch)
        calls = {"n": 0}

        def _probe(*a, **k):
            calls["n"] += 1
            return self._OK

        monkeypatch.setattr(llama_mod, "probe_devices", _probe)
        planning_mod.resolve_devices(Path("/x"), engine=LLAMA)
        assert calls["n"] == 1  # devices found first try, no retry

    def test_cpu_host_empty_not_retried(self, monkeypatch):
        self._gpu_present(monkeypatch, present=False)
        calls = {"n": 0}

        def _probe(*a, **k):
            calls["n"] += 1
            return self._EMPTY

        monkeypatch.setattr(llama_mod, "probe_devices", _probe)
        monkeypatch.setattr(
            "lilbee.providers.fleet.cuda_runtime.assert_cuda_devices_usable", lambda *a, **k: None
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.rocm_runtime.assert_rocm_devices_usable", lambda *a, **k: None
        )
        planning_mod.resolve_devices(Path("/x"), engine=LLAMA)
        assert calls["n"] == 1  # no GPU present, empty is authoritative


class TestATightSplitSizesPerDeviceButLaunchesWithoutARatio:
    """The tight group's two halves disagree on purpose.

    The launch withholds ``--tensor-split`` so the engine runs its own fit pass
    and can spill what does not fit (see test_tight_split_lets_the_engine_fit).
    The estimate cannot: the ratio is its only device-count signal, and without
    one gguf-parser sizes the whole model as a single card, so the context fit
    rejects every window down to its floor and the chat launch is refused.
    """

    # 40 GiB of weights over two 23 GiB cards: one shard clears the 0.9 headroom,
    # the whole model on one card does not. That gap is what the fit turns on.
    _WEIGHTS = 40 * _GB
    _KV_PER_TOKEN = 65536

    @classmethod
    def _tight_chat_launch(cls, monkeypatch) -> tuple[InstanceLaunch, list[tuple[int, ...]]]:
        seen: list[tuple[int, ...]] = []

        def _capture(_path, **kwargs) -> GgufVramEstimate:
            ratio: tuple[int, ...] = kwargs.get("tensor_split", ())
            seen.append(ratio)
            # gguf-parser reports one entry per split proportion, and with no
            # proportions it sizes the instance as a single device.
            shards = len(ratio) or 1
            kv = int(kwargs["ctx"]) * int(kwargs["slots"]) * cls._KV_PER_TOKEN
            per_device = tuple((cls._WEIGHTS + kv) // shards for _ in range(shards))
            return GgufVramEstimate(
                vram_bytes=sum(per_device),
                ram_bytes=0,
                unified_bytes=sum(per_device),
                per_device_vram=per_device,
            )

        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _capture)
        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _capture)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "_weights_bytes", lambda _p: 40 * _GB)
        monkeypatch.setattr(
            planning_mod.engine_params, "resolve_model_path", lambda _r: Path("/m/m.gguf")
        )
        by_index = {
            0: FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB),
            1: FleetDevice("CUDA", 1, "gpu", 24 * _GB, 23 * _GB),
        }
        # devices without a ratio is what _place_tight emits.
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0, 1), tensor_split=())
        launch = planning_mod._launch_for(plan, "ref", by_index, engine=LLAMA)
        return launch, seen

    def test_the_estimate_gets_a_two_card_ratio(self, monkeypatch) -> None:
        _launch, seen = self._tight_chat_launch(monkeypatch)
        assert seen, "the context fit never estimated"
        assert all(len(ratio) == 2 for ratio in seen), seen

    def test_the_launch_still_withholds_the_flag(self, monkeypatch) -> None:
        launch, _seen = self._tight_chat_launch(monkeypatch)
        assert "--tensor-split" not in launch.argv

    def test_the_window_clears_the_floor(self, monkeypatch) -> None:
        from lilbee.providers.model_cache import _DYNAMIC_CTX_FLOOR

        launch, _seen = self._tight_chat_launch(monkeypatch)
        assert launch.ctx > _DYNAMIC_CTX_FLOOR


class TestWarnWhenChatDownsized:
    """The downsize warning names the granted shape against the requested one."""

    def _launch(self, *, slots: int, ctx: int, target: int) -> InstanceLaunch:
        return InstanceLaunch(
            role=WorkerRole.CHAT,
            argv=[],
            env_overrides={},
            model="org/m.gguf",
            slots=slots,
            ctx=ctx,
            built_ctx_target=target,
        )

    def test_warns_when_the_embed_window_is_below_the_chunk_size(self, caplog, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "chunk_size", 512)
        launch = self._launch(slots=1, ctx=512, target=0)
        launch.token_cap = 504
        with caplog.at_level("WARNING", logger="lilbee.providers.fleet.planning"):
            planning_mod.warn_when_embed_window_below_chunk(launch, engine=LLAMA)
        assert [r.message for r in caplog.records] == [
            "The embedding model accepts 504 tokens per input; chunk_size 512 does not fit. "
            "Set chunk_size to 376 or lower."
        ]

    def test_stays_quiet_when_the_embed_window_holds_the_chunk_size(
        self, caplog, monkeypatch
    ) -> None:
        monkeypatch.setattr(cfg, "chunk_size", 512)
        launch = self._launch(slots=1, ctx=648, target=0)
        launch.token_cap = 640
        with caplog.at_level("WARNING", logger="lilbee.providers.fleet.planning"):
            planning_mod.warn_when_embed_window_below_chunk(launch, engine=LLAMA)
            planning_mod.warn_when_embed_window_below_chunk(
                self._launch(slots=1, ctx=1, target=0), engine=LLAMA
            )
        assert caplog.records == []

    def test_warns_when_window_is_below_target(self, caplog) -> None:
        with caplog.at_level("WARNING", logger="lilbee.providers.fleet.planning"):
            planning_mod.warn_when_chat_downsized(self._launch(slots=1, ctx=41472, target=65536))
        assert any("downsized" in r.message for r in caplog.records)
        message = caplog.records[0].message
        assert "41472" in message
        assert "65536" in message

    def test_warns_when_only_slots_fall_short(self, caplog) -> None:
        with caplog.at_level("WARNING", logger="lilbee.providers.fleet.planning"):
            planning_mod.warn_when_chat_downsized(self._launch(slots=2, ctx=65536, target=65536))
        assert any("downsized" in r.message for r in caplog.records)

    def test_quiet_at_the_full_requested_shape(self, caplog) -> None:
        with caplog.at_level("WARNING", logger="lilbee.providers.fleet.planning"):
            planning_mod.warn_when_chat_downsized(self._launch(slots=4, ctx=65536, target=65536))
        assert not caplog.records

    def test_quiet_when_a_larger_window_was_granted(self, caplog) -> None:
        # A num_ctx pin below the granted window must not read as a downsize.
        with caplog.at_level("WARNING", logger="lilbee.providers.fleet.planning"):
            planning_mod.warn_when_chat_downsized(self._launch(slots=4, ctx=131072, target=65536))
        assert not caplog.records


class TestProbedDevices:
    """The read-only device view the launch log and the flash decision share."""

    def test_prefers_the_plan_snapshot(self, monkeypatch) -> None:
        card = _card(8 * _GB)
        _pin_snapshot(monkeypatch, (card,))
        assert planning_mod.probed_devices(engine=LLAMA) == (card,)

    def test_falls_back_to_the_read_cache(self, monkeypatch) -> None:
        card = _card(8 * _GB)
        monkeypatch.setattr(
            type(planning_mod._plan_probe_store), "captured", staticmethod(lambda: False)
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            type(planning_mod._read_device_cache),
            "get",
            staticmethod(lambda _binary, engine: _reading([card])),
        )
        assert planning_mod.probed_devices(engine=LLAMA) == (card,)

    def test_empty_when_the_devices_cannot_be_read(self, monkeypatch) -> None:
        from lilbee.providers.base import ProviderError

        def _boom() -> Path:
            raise ProviderError("no engine binary")

        monkeypatch.setattr(
            type(planning_mod._plan_probe_store), "captured", staticmethod(lambda: False)
        )
        monkeypatch.setattr("lilbee.providers.fleet.engines.llama.resolve_llama_server", _boom)
        assert planning_mod.probed_devices(engine=LLAMA) == ()


class TestLogEngineLaunch:
    """Every launch says which engine binary, build, backend and cards serve it."""

    def _launch(self) -> InstanceLaunch:
        return InstanceLaunch(
            role=WorkerRole.EMBED,
            argv=["/opt/lilbee/llama-server", "--model", "/models/embed.gguf"],
            env_overrides={},
            model="org/repo/embed.gguf",
        )

    @pytest.fixture(autouse=True)
    def _known_engine(self, monkeypatch) -> None:
        monkeypatch.setattr(planning_mod, "engine_backend", lambda engine: EngineBackend.VULKAN)
        monkeypatch.setattr(
            planning_mod,
            "probed_devices",
            lambda engine: (
                FleetDevice(VULKAN_BACKEND, 0, "NVIDIA GeForce RTX 3090", 24 * _GB, 24 * _GB),
            ),
        )

    @pytest.fixture(autouse=True)
    def _known_build(self, monkeypatch) -> None:
        monkeypatch.setattr(planning_mod, "engine_build_id", lambda: "wheel:0.6.91")
        monkeypatch.setattr(
            llama_mod, "engine_binary_identity", lambda binary: f"{binary}@sha256-of-bytes"
        )

    _DEVICES = "backend vulkan, devices: Vulkan0: NVIDIA GeForce RTX 3090)"
    # The build names the binary as a path of this platform; the launch keeps its argv text.
    _BUILT_FROM = Path("/opt/lilbee/llama-server")

    def test_a_fresh_launch_names_the_engine_it_started(self, caplog) -> None:
        with caplog.at_level("INFO", logger="lilbee.providers.fleet.planning"):
            planning_mod.log_engine_launch(self._launch(), engine=LLAMA)
        assert caplog.records[0].message == (
            "Launched embed-0 serving org/repo/embed.gguf on /opt/lilbee/llama-server "
            f"(engine llama.cpp, build wheel:0.6.91 {self._BUILT_FROM}@sha256-of-bytes, "
            f"{self._DEVICES}"
        )

    def test_an_openvino_launch_names_its_own_build_not_the_llama_pack(self, caplog) -> None:
        from lilbee.providers.fleet.engines import openvino as openvino_mod
        from lilbee.providers.fleet.engines.openvino import OpenvinoAdapter

        with caplog.at_level("INFO", logger="lilbee.providers.fleet.planning"):
            planning_mod.log_engine_launch(self._launch(), engine=OpenvinoAdapter())
        assert caplog.records[0].message == (
            "Launched embed-0 serving org/repo/embed.gguf on /opt/lilbee/llama-server "
            f"(engine openvino, build openvino {openvino_mod._VERSION} {self._BUILT_FROM}, "
            f"{self._DEVICES}"
        )

    def test_an_ik_llama_launch_shows_the_ik_release_not_the_llama_pin(self, caplog) -> None:
        from lilbee.providers.fleet.engines.ik_llama import VERSION, IkLlamaAdapter

        with caplog.at_level("INFO", logger="lilbee.providers.fleet.planning"):
            planning_mod.log_engine_launch(self._launch(), engine=IkLlamaAdapter())
        assert caplog.records[0].message == (
            "Launched embed-0 serving org/repo/embed.gguf on /opt/lilbee/llama-server "
            f"(engine ik_llama.cpp, build {VERSION} "
            f"{self._BUILT_FROM}@sha256-of-bytes, "
            f"{self._DEVICES}"
        )

    def test_an_adopted_launch_names_the_engine_owner(self, caplog) -> None:
        with caplog.at_level("INFO", logger="lilbee.providers.fleet.planning"):
            planning_mod.log_engine_launch(self._launch(), owner_pid=4242, engine=LLAMA)
        assert caplog.records[0].message == (
            "Adopted embed-0 serving org/repo/embed.gguf from engine pid 4242 on "
            "/opt/lilbee/llama-server "
            f"(engine llama.cpp, build wheel:0.6.91 {self._BUILT_FROM}@sha256-of-bytes, "
            f"{self._DEVICES}"
        )

    def test_an_unreadable_host_still_logs(self, caplog, monkeypatch) -> None:
        # An unreadable host still names its binary and build, and says the
        # backend is unknown rather than claiming CPU.
        monkeypatch.setattr(planning_mod, "probed_devices", lambda engine: ())
        monkeypatch.setattr(planning_mod, "engine_backend", lambda engine: EngineBackend.UNKNOWN)
        with caplog.at_level("INFO", logger="lilbee.providers.fleet.planning"):
            planning_mod.log_engine_launch(self._launch(), engine=LLAMA)
        message = caplog.records[0].message
        assert "backend unknown" in message
        assert "devices: none" in message


class TestTheOneEngineBackendAnswer:
    """The backend every plan read reports, never inferred from the device list."""

    def test_a_cpu_host_and_an_unreadable_one_differ(self, monkeypatch) -> None:
        """Both report no device. Only the first is CPU.

        A surface that read the empty device list instead would call a CUDA box
        whose probe failed a CPU box, which is what a diagnostics export is for.
        """
        monkeypatch.setattr(
            type(planning_mod._plan_probe_store), "captured", staticmethod(lambda: False)
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server", lambda: Path("/bin/srv")
        )

        monkeypatch.setattr(
            type(planning_mod._read_device_cache),
            "get",
            staticmethod(lambda _b, engine: _reading([], EngineBackend.CPU)),
        )
        assert planning_mod.engine_backend(engine=LLAMA) is EngineBackend.CPU

        monkeypatch.setattr(
            type(planning_mod._read_device_cache),
            "get",
            staticmethod(lambda _b, engine: _reading([], EngineBackend.UNKNOWN)),
        )
        assert planning_mod.engine_backend(engine=LLAMA) is EngineBackend.UNKNOWN

    def test_the_plan_snapshot_answers_during_a_planning_pass(self, monkeypatch) -> None:
        """A live read under a loaded fleet can disagree; the pass must not."""
        _pin_snapshot(monkeypatch, backend=EngineBackend.METAL)

        def _must_not_run(_b, engine):
            raise AssertionError("the live probe was consulted despite a snapshot")

        monkeypatch.setattr(
            type(planning_mod._read_device_cache), "get", staticmethod(_must_not_run)
        )

        assert planning_mod.engine_backend(engine=LLAMA) is EngineBackend.METAL

    def test_a_snapshot_from_another_engine_binary_re_probes(self, monkeypatch) -> None:
        """The backend restates on an engine swap, whichever reader asks first.

        Reading the store directly made the answer depend on call order: the
        stale backend came back until some other reader happened to restate the
        snapshot, and only the caller that asked for devices first hid it.
        """
        _pin_snapshot(monkeypatch, backend=EngineBackend.CPU)
        monkeypatch.setattr(
            planning_mod, "_engine_identity", lambda engine: "/bin/llama-server@999-2"
        )
        monkeypatch.setattr(
            planning_mod,
            "_probe_engine_devices_and_identity",
            lambda engine: ("/bin/llama-server@999-2", _reading([], EngineBackend.CUDA)),
        )
        monkeypatch.setattr(planning_mod, "clear_read_device_cache", lambda: None)

        assert planning_mod.engine_backend(engine=LLAMA) is EngineBackend.CUDA

    @pytest.mark.parametrize(
        ("binary", "held"), [(_ENGINE_ID, True), ("/bin/llama-server@999-2", False)]
    )
    def test_a_start_holds_a_reading_only_of_the_binary_it_starts(
        self, monkeypatch, binary: str, held: bool
    ) -> None:
        _pin_snapshot(monkeypatch)
        reading = dict(planning_mod._plan_probe_store._probes)
        monkeypatch.setattr(planning_mod, "_engine_identity", lambda engine: binary)
        probe = planning_mod._held_probe(LLAMA, reading)
        assert probe == (reading[LLAMA.name] if held else None)

    def test_a_wedged_probe_claims_nothing(self, monkeypatch) -> None:
        from lilbee.providers.base import ProviderError

        def _boom(_b, engine):
            raise ProviderError("probe wedged")

        monkeypatch.setattr(
            type(planning_mod._plan_probe_store), "captured", staticmethod(lambda: False)
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server", lambda: Path("/bin/srv")
        )
        monkeypatch.setattr(type(planning_mod._read_device_cache), "get", staticmethod(_boom))

        assert planning_mod.engine_backend(engine=LLAMA) is EngineBackend.UNKNOWN


class TestEnginePerRole:
    """Each role is sized, launched and gated by its own engine in the mapping."""

    def test_each_role_is_sized_by_its_own_engine(self, monkeypatch) -> None:
        from tests.conformance.fake_adapter import FAKE

        sized: dict[WorkerRole, object] = {}

        def _estimate(role, ref, *, engine, **_kw) -> ModelPlacementInput:
            sized[role] = engine
            return ModelPlacementInput(role, _GB)

        monkeypatch.setattr(planning_mod, "_estimate_role", _estimate)
        monkeypatch.setattr(cfg, "chat_model", "org/repo/chat.gguf")
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/embed.gguf")
        monkeypatch.setattr(cfg, "reranker_model", "")
        monkeypatch.setattr(cfg, "vision_model", "")
        engines = {
            **engines_for_all_roles(LLAMA),
            WorkerRole.CHAT: FAKE,
        }
        _inputs, refs, _res, _skipped = planning_mod._server_model_inputs(engines=engines)
        assert set(refs) == {WorkerRole.CHAT, WorkerRole.EMBED}
        assert sized == {WorkerRole.CHAT: FAKE, WorkerRole.EMBED: LLAMA}

    def test_a_role_without_an_engine_is_not_planned(self, monkeypatch) -> None:
        monkeypatch.setattr(
            planning_mod, "_estimate_role", lambda role, ref, **_k: ModelPlacementInput(role, _GB)
        )
        monkeypatch.setattr(cfg, "chat_model", "org/repo/chat.gguf")
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/embed.gguf")
        _inputs, refs, _res, skipped = planning_mod._server_model_inputs(
            engines={WorkerRole.EMBED: LLAMA}
        )
        assert set(refs) == {WorkerRole.EMBED}
        assert skipped == {}

    def test_launches_come_from_the_engine_of_each_role(self, monkeypatch) -> None:
        from tests.conformance.fake_adapter import FAKE

        launched: dict[WorkerRole, object] = {}
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            planning_mod,
            "_server_model_inputs",
            lambda roles, *, engines, **_k: (
                [ModelPlacementInput(role, _GB) for role in (WorkerRole.CHAT, WorkerRole.EMBED)],
                {WorkerRole.CHAT: "org/repo/c.gguf", WorkerRole.EMBED: "org/repo/e.gguf"},
                0,
                {},
            ),
        )

        def _launch(plan, _ref, _by_index, *, engine, **_kw):
            launched[plan.role] = engine
            return SimpleNamespace(role=plan.role, slots=1)

        monkeypatch.setattr(planning_mod, "_draft_launch", _drafted(_launch))
        monkeypatch.setattr(
            planning_mod, "_unusable_chat_ctx_reason", lambda _launch, _devices: None
        )
        monkeypatch.setattr(
            planning_mod, "_plan_devices", lambda _binary, _engine: [_card(24 * _GB)]
        )
        engines = {**engines_for_all_roles(LLAMA), WorkerRole.EMBED: FAKE}
        card = _card(24 * _GB)
        plan = planning_mod.plan_launches(None, {0: card}, [card], engines=engines)
        assert {launch.role for launch in plan.launches} == {WorkerRole.CHAT, WorkerRole.EMBED}
        assert launched == {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE}

    def test_a_role_is_launched_only_if_its_engine_serves_it(self) -> None:
        from tests.conformance.fake_adapter import FAKE

        engines = {
            WorkerRole.CHAT: LLAMA,
            WorkerRole.EMBED: FAKE,
            WorkerRole.RERANK: FAKE,
        }
        assert set(planning_mod._launched_roles(engines)) == {WorkerRole.CHAT, WorkerRole.EMBED}

    def test_a_role_on_a_gated_engine_is_launched(self) -> None:
        from lilbee.providers.fleet.engines.openvino import OPENVINO

        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: OPENVINO, WorkerRole.RERANK: OPENVINO}
        assert set(planning_mod._launched_roles(engines)) == {
            WorkerRole.CHAT,
            WorkerRole.EMBED,
            WorkerRole.RERANK,
        }

    @pytest.fixture
    def gated_embed(self, monkeypatch) -> list[tuple[object, WorkerRole, Path, RoleTarget]]:
        """A one-card host where the embed role is gated; the list records each canary run."""
        device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            llama_mod,
            "probe_devices",
            lambda _binary: DeviceProbe([device], "Available devices:\n", spoke_protocol=True),
        )
        roles = (WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK)
        refs = {role: f"org/repo/{role.value}.gguf" for role in roles}
        monkeypatch.setattr(
            planning_mod,
            "_server_model_inputs",
            lambda *_roles, **_kw: (
                [ModelPlacementInput(role, 1 * _GB) for role in roles],
                refs,
                0,
                {},
            ),
        )
        monkeypatch.setattr(
            planning_mod,
            "plan_placement",
            lambda inputs, devices, *, estimate_peak, unified_budget=None, **_kw: Placement(
                instances=tuple(InstancePlan(role, (0,)) for role in refs), unplaceable_roles=()
            ),
        )
        monkeypatch.setattr(
            planning_mod,
            "_draft_launch",
            _drafted(
                lambda plan, model, *_a, **_kw: InstanceLaunch(
                    role=plan.role, argv=[], env_overrides={}, model=model, ctx=8192
                )
            ),
        )
        monkeypatch.setattr(planning_mod, "gates", lambda _name, role: role is WorkerRole.EMBED)
        monkeypatch.setattr(engine_params, "resolve_model_path", lambda ref: Path(ref))
        runs: list[tuple[object, WorkerRole, Path, RoleTarget]] = []

        def _refuse(engine, role, model, target) -> None:
            from lilbee.providers.base import ProviderError

            runs.append((engine, role, model, target))
            raise ProviderError("Engine openvino is refused for embed: no.")

        monkeypatch.setattr(planning_mod.canary, "require_pass", _refuse)
        return runs

    def test_a_refused_canary_refuses_its_role_and_the_other_roles_launch(
        self, gated_embed
    ) -> None:
        plan = planning_mod.plan_all_launches(engines=engines_for_all_roles(LLAMA))
        assert [launch.role for launch in plan.launches] == [WorkerRole.CHAT, WorkerRole.RERANK]
        assert full_texts(plan.refused_roles) == {
            WorkerRole.EMBED: "Engine openvino is refused for embed: no."
        }
        assert gated_embed == [
            (LLAMA, WorkerRole.EMBED, Path("org/repo/embed.gguf"), RoleTarget.GPU)
        ]

    def test_the_real_gate_sends_only_a_gated_engine_role_to_the_canary(self, monkeypatch) -> None:
        from lilbee.providers.base import ProviderError
        from lilbee.providers.fleet.engines.openvino import OPENVINO

        asked: list[tuple[object, WorkerRole]] = []

        def _refuse(engine, role, _model, _target) -> None:
            asked.append((engine, role))
            raise ProviderError("refused")

        monkeypatch.setattr(planning_mod.canary, "require_pass", _refuse)
        monkeypatch.setattr(engine_params, "resolve_model_path", lambda ref: Path(ref))
        roles = (WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK)
        placement = Placement(
            instances=tuple(InstancePlan(role, (0,)) for role in roles), unplaceable_roles=()
        )
        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: OPENVINO, WorkerRole.RERANK: LLAMA}
        refs = {role: f"org/repo/{role.value}.gguf" for role in roles}
        kept, refused = planning_mod._without_failed_canaries(placement, refs, engines)
        assert asked == [(OPENVINO, WorkerRole.EMBED)]
        assert full_texts(refused) == {WorkerRole.EMBED: "refused"}
        assert [inst.role for inst in kept.instances] == [WorkerRole.CHAT, WorkerRole.RERANK]

    def test_the_placement_view_keeps_a_role_whose_canary_is_never_run(self, gated_embed) -> None:
        resolved = planning_mod.resolve_placement_plan(None, engines=engines_for_all_roles(LLAMA))
        assert WorkerRole.EMBED in [inst.role for inst in resolved.instances]
        assert gated_embed == []

    def test_one_engine_is_the_snapshot_engine_without_a_probe(self, monkeypatch) -> None:
        def _no_probe(_binary, _engine):
            raise AssertionError("one engine needs no comparison")

        monkeypatch.setattr(planning_mod, "_plan_devices", _no_probe)
        engines = engines_for_all_roles(LLAMA)
        assert planning_mod.snapshot_engine(engines) is LLAMA

    def test_the_snapshot_engine_sees_the_least_free_memory(self, monkeypatch) -> None:
        from tests.conformance.fake_adapter import FAKE

        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        free = {id(LLAMA): _card(24 * _GB), id(FAKE): _card(8 * _GB)}
        monkeypatch.setattr(
            planning_mod, "_plan_devices", lambda _binary, engine: [free[id(engine)]]
        )
        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE}
        assert planning_mod.snapshot_engine(engines) is FAKE


class TestSnapshotEngineWithMixedReadings:
    """The device snapshot ignores engines without a GPU and names an engine that fails."""

    @staticmethod
    def _devices(monkeypatch, by_engine: dict) -> None:
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            planning_mod, "_plan_devices", lambda _binary, engine: by_engine[id(engine)]
        )

    @staticmethod
    def _no_launches(monkeypatch) -> None:
        monkeypatch.setattr(
            planning_mod, "_planned_launches", lambda *_a, **_k: planning_mod.FleetPlan(launches=())
        )

    @pytest.mark.parametrize("cpu_first", [True, False])
    def test_a_cpu_only_engine_does_not_hide_the_gpu(self, monkeypatch, cpu_first) -> None:
        from tests.conformance.fake_adapter import FAKE

        self._devices(monkeypatch, {id(LLAMA): [_card(40 * _GB)], id(FAKE): []})
        roles = [WorkerRole.CHAT, WorkerRole.EMBED]
        pair = [FAKE, LLAMA] if cpu_first else [LLAMA, FAKE]
        assert planning_mod.snapshot_engine(dict(zip(roles, pair, strict=True))) is LLAMA

    def test_two_gpu_engines_still_take_the_tighter_one(self, monkeypatch) -> None:
        from tests.conformance.fake_adapter import FAKE

        self._devices(monkeypatch, {id(LLAMA): [_card(40 * _GB)], id(FAKE): [_card(8 * _GB)]})
        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE}
        assert planning_mod.snapshot_engine(engines) is FAKE

    def test_a_plan_picks_its_engine_on_the_reading_it_got(self, monkeypatch) -> None:
        """A later reading that turns the two engines around changes no choice."""
        from tests.conformance.fake_adapter import FAKE

        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        free = {LLAMA.name: 40 * _GB, FAKE.name: 8 * _GB}

        def _probe(engine):
            devices = [_card(free[engine.name])]
            return planning_mod.DeviceReading(devices, planning_mod.EngineBackend.CUDA)

        monkeypatch.setattr(planning_mod, "_probe_engine_devices", _probe)
        chosen: list = []

        def _launches(*args):
            chosen.append(args[-1])
            return planning_mod.FleetPlan(launches=())

        monkeypatch.setattr(planning_mod, "_planned_launches", _launches)
        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE}
        reading = planning_mod.capture_plan_probe(engines)
        free.update({LLAMA.name: 8 * _GB, FAKE.name: 40 * _GB})
        planning_mod.capture_plan_probe(engines)
        planning_mod.plan_all_launches(engines=engines, reading=reading)
        planning_mod.plan_all_launches(engines=engines)
        assert chosen == [FAKE, LLAMA]

    def test_no_engine_with_a_gpu_gives_a_cpu_plan(self, monkeypatch) -> None:
        from tests.conformance.fake_adapter import FAKE

        self._devices(monkeypatch, {id(LLAMA): [], id(FAKE): []})
        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE}
        chosen = planning_mod.snapshot_engine(engines)
        assert chosen in (LLAMA, FAKE)
        assert planning_mod._plan_devices(Path("/bin/x"), chosen) == []

    def test_plan_all_launches_plans_against_the_gpu_beside_a_cpu_engine(self, monkeypatch) -> None:
        from tests.conformance.fake_adapter import FAKE

        card = _card(40 * _GB)
        self._devices(monkeypatch, {id(LLAMA): [card], id(FAKE): []})
        seen: dict[str, object] = {}

        def _plan(roles, _by_index, devices, *, engines):
            seen["devices"] = devices
            return planning_mod.FleetPlan(launches=())

        monkeypatch.setattr(planning_mod, "plan_launches", _plan)
        monkeypatch.setattr(planning_mod, "_launched_roles", lambda _engines: ())
        planning_mod.plan_all_launches(engines={WorkerRole.CHAT: FAKE, WorkerRole.EMBED: LLAMA})
        assert seen["devices"] == [card]

    def test_an_engine_that_fails_to_read_is_named(self, monkeypatch) -> None:
        from lilbee.providers.base import ProviderError
        from tests.conformance.fake_adapter import FAKE

        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )

        def _read(_binary, engine):
            if engine is FAKE:
                raise RuntimeError("driver wedged")
            return [_card(8 * _GB)]

        monkeypatch.setattr(planning_mod, "_plan_devices", _read)
        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE}
        with pytest.raises(ProviderError, match=f"Cannot read the GPUs of the {FAKE.name} engine"):
            planning_mod.snapshot_engine(engines)

    def test_an_engine_error_that_ends_in_a_period_leaves_no_double_period(
        self, monkeypatch
    ) -> None:
        from lilbee.providers.base import ProviderError
        from tests.conformance.fake_adapter import FAKE

        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )

        def _read(_binary, engine):
            if engine is FAKE:
                raise ProviderError("The runtime is missing. Install it from https://x/redist.")
            return [_card(8 * _GB)]

        monkeypatch.setattr(planning_mod, "_plan_devices", _read)
        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE}
        with pytest.raises(ProviderError) as caught:
            planning_mod.snapshot_engine(engines)
        assert ".." not in str(caught.value)
        assert "https://x/redist." in str(caught.value)
        assert "Check that the engine is installed and works" in str(caught.value)

    @staticmethod
    def _models(monkeypatch, **refs: str) -> None:
        """Set the four role models; a role not named has no model."""
        for field in ("chat_model", "embedding_model", "reranker_model", "vision_model"):
            monkeypatch.setattr(cfg, field, refs.get(field, ""))
        monkeypatch.setattr(planning_mod, "vision_role_wanted", lambda _ref: False)

    @staticmethod
    def _missing_llama(monkeypatch, reads: list) -> None:
        """Reading the llama.cpp engine raises; every other engine reads as a CPU host."""
        from lilbee.providers.base import ProviderError

        def _read(_binary, engine):
            reads.append(engine)
            if engine is LLAMA:
                raise ProviderError(
                    "llama-server binary not found. Engine llama.cpp is not installed"
                )
            return []

        monkeypatch.setattr(planning_mod, "_plan_devices", _read)

    def test_a_role_with_no_model_does_not_make_its_engine_part_of_the_plan(
        self, monkeypatch
    ) -> None:
        from tests.conformance.fake_adapter import FAKE

        self._models(monkeypatch, embedding_model="org/repo/embed.safetensors")
        reads: list = []
        self._missing_llama(monkeypatch, reads)
        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE}
        assert planning_mod.snapshot_engine(engines) is FAKE
        assert LLAMA not in reads

    def test_the_clean_box_snapshot_reads_only_the_engines_of_roles_with_a_model(
        self, monkeypatch
    ) -> None:
        from tests.conformance.fake_adapter import FAKE

        self._models(monkeypatch, embedding_model="org/repo/embed.safetensors")
        read: list = []

        def _probe(engine):
            read.append(engine)
            return planning_mod.DeviceReading([], EngineBackend.UNKNOWN, False)

        monkeypatch.setattr(planning_mod, "_probe_engine_devices", _probe)
        monkeypatch.setattr(planning_mod, "_engine_identity", lambda engine: engine.name)
        planning_mod.capture_plan_probe({WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE})
        assert read == [FAKE]

    def test_a_plan_with_only_an_embed_model_never_reads_the_llama_engine(
        self, monkeypatch
    ) -> None:
        from tests.conformance.fake_adapter import FAKE

        self._models(monkeypatch, embedding_model="org/repo/embed.safetensors")
        reads: list = []
        self._missing_llama(monkeypatch, reads)
        self._no_launches(monkeypatch)
        planning_mod.plan_all_launches(engines={WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE})
        assert LLAMA not in reads

    def test_a_role_with_a_model_still_names_its_engine_that_cannot_be_read(
        self, monkeypatch
    ) -> None:
        from lilbee.providers.base import ProviderError
        from tests.conformance.fake_adapter import FAKE

        self._models(
            monkeypatch,
            chat_model="org/repo/chat.gguf",
            embedding_model="org/repo/embed.safetensors",
        )
        self._missing_llama(monkeypatch, [])
        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE}
        with pytest.raises(ProviderError, match=r"Cannot read the GPUs of the llama\.cpp engine"):
            planning_mod.snapshot_engine(engines)

    def test_a_remote_chat_model_does_not_make_the_llama_engine_part_of_the_plan(
        self, monkeypatch
    ) -> None:
        from tests.conformance.fake_adapter import FAKE

        self._models(
            monkeypatch, chat_model="openai/gpt-x", embedding_model="org/repo/embed.safetensors"
        )
        self._missing_llama(monkeypatch, [])
        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE}
        assert planning_mod.snapshot_engine(engines) is FAKE

    def test_with_no_model_at_all_every_engine_still_takes_part(self, monkeypatch) -> None:
        from lilbee.providers.base import ProviderError
        from tests.conformance.fake_adapter import FAKE

        self._models(monkeypatch)
        self._missing_llama(monkeypatch, [])
        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE}
        with pytest.raises(ProviderError, match=r"Cannot read the GPUs of the llama\.cpp engine"):
            planning_mod.snapshot_engine(engines)

    def test_every_configured_role_without_an_engine_is_listed_past_a_role_that_is_skipped(
        self, monkeypatch
    ) -> None:
        self._models(
            monkeypatch,
            chat_model="org/repo/chat.gguf",
            reranker_model="org/repo/rerank.gguf",
            vision_model="org/repo/vision.gguf",
        )
        monkeypatch.setattr(
            planning_mod, "vision_role_wanted", lambda ref: ref == "org/repo/vision.gguf"
        )
        missing = planning_mod._roles_without_engine(None, {WorkerRole.CHAT: LLAMA})
        assert missing == {
            WorkerRole.RERANK: "org/repo/rerank.gguf",
            WorkerRole.VISION: "org/repo/vision.gguf",
        }

    def test_only_the_asked_roles_are_checked_for_an_engine(self, monkeypatch) -> None:
        self._models(
            monkeypatch,
            embedding_model="org/repo/embed.gguf",
            reranker_model="org/repo/rerank.gguf",
        )
        missing = planning_mod._roles_without_engine((WorkerRole.RERANK,), {})
        assert missing == {WorkerRole.RERANK: "org/repo/rerank.gguf"}

    def test_a_vision_role_that_is_not_wanted_does_not_end_the_check(self, monkeypatch) -> None:
        self._models(
            monkeypatch, reranker_model="org/repo/rerank.gguf", vision_model="org/repo/vision.gguf"
        )
        missing = planning_mod._roles_without_engine((WorkerRole.VISION, WorkerRole.RERANK), {})
        assert missing == {WorkerRole.RERANK: "org/repo/rerank.gguf"}

    def test_a_role_with_no_model_does_not_make_a_fleet_mixed(self, monkeypatch) -> None:
        from tests.conformance.fake_adapter import FAKE

        self._models(monkeypatch, embedding_model="org/repo/embed.safetensors")
        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE}
        assert planning_mod._is_mixed(engines) is False

    def test_two_roles_with_a_model_on_two_engines_are_a_mixed_fleet(self, monkeypatch) -> None:
        from tests.conformance.fake_adapter import FAKE

        self._models(
            monkeypatch,
            chat_model="org/repo/chat.gguf",
            embedding_model="org/repo/embed.safetensors",
        )
        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: FAKE}
        assert planning_mod._is_mixed(engines) is True

    def test_an_empty_mapping_is_refused_in_plain_words(self) -> None:
        from lilbee.providers.base import ProviderError

        with pytest.raises(ProviderError, match="No engine is assigned to any role"):
            planning_mod.snapshot_engine({})

    def test_the_refusal_for_no_engine_names_the_install_advice_not_the_list_command(
        self, monkeypatch
    ) -> None:
        from lilbee.providers.base import ProviderError

        monkeypatch.setattr(planning_mod, "install_any_advice", lambda _host: "Run the advice.")
        with pytest.raises(ProviderError) as refused:
            planning_mod.snapshot_engine({})
        assert str(refused.value) == (
            "No engine is assigned to any role, so there is nothing to plan. Run the advice."
        )

    def test_a_configured_role_without_an_engine_is_recorded(self, monkeypatch, caplog) -> None:
        self._devices(monkeypatch, {id(LLAMA): [_card(8 * _GB)]})
        monkeypatch.setattr(cfg, "chat_model", "org/repo/chat.gguf")
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/embed.gguf")
        monkeypatch.setattr(cfg, "reranker_model", "openai/rerank-x")
        monkeypatch.setattr(cfg, "vision_model", "org/repo/vision.gguf")
        monkeypatch.setattr(planning_mod, "vision_role_wanted", lambda _ref: False)
        self._no_launches(monkeypatch)
        with caplog.at_level(logging.WARNING, logger="lilbee.providers.fleet.planning"):
            plan = planning_mod.plan_all_launches(engines={WorkerRole.EMBED: LLAMA})
        assert plan.skipped_no_engine == {WorkerRole.CHAT: "org/repo/chat.gguf"}
        assert "skipped_no_engine" not in repr(plan)
        assert (
            "The chat model org/repo/chat.gguf has no engine assigned and will not be served"
            in caplog.text
        )

    def test_a_direct_call_that_lacks_a_role_reports_it(self, monkeypatch, caplog) -> None:
        monkeypatch.setattr(cfg, "chat_model", "org/repo/chat.gguf")
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/embed.gguf")
        monkeypatch.setattr(cfg, "reranker_model", "")
        monkeypatch.setattr(cfg, "vision_model", "org/repo/vision.gguf")
        monkeypatch.setattr(planning_mod, "vision_role_wanted", lambda _ref: False)
        monkeypatch.setattr(
            planning_mod, "_planned_launches", lambda *_a, **_k: planning_mod.FleetPlan(launches=())
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        card = _card(8 * _GB)
        with caplog.at_level(logging.WARNING, logger="lilbee.providers.fleet.planning"):
            plan = planning_mod.plan_launches(
                None,
                {0: card},
                [card],
                engines={WorkerRole.EMBED: LLAMA},
            )
        assert plan.skipped_no_engine == {WorkerRole.CHAT: "org/repo/chat.gguf"}
        assert "The chat model org/repo/chat.gguf has no engine assigned" in caplog.text
        assert "embed model" not in caplog.text
        assert "vision model" not in caplog.text

    def test_a_wanted_vision_role_without_an_engine_is_recorded(self, monkeypatch) -> None:
        self._devices(monkeypatch, {id(LLAMA): [_card(8 * _GB)]})
        monkeypatch.setattr(cfg, "chat_model", "")
        monkeypatch.setattr(cfg, "embedding_model", "")
        monkeypatch.setattr(cfg, "reranker_model", "")
        monkeypatch.setattr(cfg, "vision_model", "org/repo/vision.gguf")
        monkeypatch.setattr(planning_mod, "vision_role_wanted", lambda _ref: True)
        self._no_launches(monkeypatch)
        plan = planning_mod.plan_all_launches(engines={WorkerRole.CHAT: LLAMA})
        assert plan.skipped_no_engine == {WorkerRole.VISION: "org/repo/vision.gguf"}


class _FolderEngine(MistralAdapter):
    """The real folder engine, on a host with one known binary and known cards."""

    def __init__(self, binary_path: Path, devices: list[FleetDevice]) -> None:
        self._binary = binary_path
        self._devices = devices

    def binary(self) -> Path:
        return self._binary

    def discover_devices(self, binary: Path) -> DeviceProbe:
        return DeviceProbe(devices=self._devices, output="")


def _plan_folder_chat(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    gib: int,
    *,
    cards: tuple[int, ...] = (24,),
    fraction: float = 0.75,
    usable: float = 0.9,
):
    """Plan one chat model folder of *gib* GiB through the planner's real entry."""
    prepare_host(monkeypatch, tmp_path, (Role(WorkerRole.CHAT, gib),), 256 * _GB)
    folder = tmp_path / "chat-folder"
    folder.mkdir()
    # Windows fills a truncated file with real zeros (20 GiB), so state the size instead.
    state_size(folder / "model.safetensors", gib * _GB)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(engine_params, "resolve_model_path", lambda _ref: folder)
    monkeypatch.setattr(cfg, "gpu_memory_fraction", fraction)
    monkeypatch.setattr(cfg, "usable_vram_fraction", usable)
    engine = _FolderEngine(tmp_path / "engine-server", cards_of(cards))
    (tmp_path / "engine-server").write_text("", encoding="utf-8")
    return planning_mod.plan_all_launches(engines=engines_for_all_roles(engine))


@pytest.mark.usefixtures("stated_sizes")
class TestAFolderFitsByTheUsableShareOfItsCard:
    """The window target of gpu_memory_fraction has no bearing on a fixed reserve."""

    @pytest.mark.parametrize("fraction", [0.75, 0.5])
    def test_a_folder_under_the_usable_share_launches_at_the_full_window(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fraction: float
    ) -> None:
        plan = _plan_folder_chat(monkeypatch, tmp_path, 20, fraction=fraction)
        assert plan.refused_roles == {}
        [launch] = plan.launches
        assert launch.est_vram_bytes == 20 * _GB
        assert launch.ctx >= engine_params.min_usable_chat_ctx()

    def test_a_folder_over_the_usable_share_is_refused_with_both_figures(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        plan = _plan_folder_chat(monkeypatch, tmp_path, 22)
        assert plan.launches == ()
        assert plan.refused_roles == {
            WorkerRole.CHAT: "The chat model org/repo/chat.gguf needs 22.0 GiB but device 0 "
            "has 21.6 GiB usable (24.0 GiB total, 90% headroom). "
            "Use a smaller model, or set its target to cpu."
        }

    def test_the_refusal_prints_the_usable_share_that_applied(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        plan = _plan_folder_chat(monkeypatch, tmp_path, 22, usable=0.8)
        reason = plan.refused_roles[WorkerRole.CHAT]
        assert "has 19.2 GiB usable (24.0 GiB total, 80% headroom)" in reason

    def test_a_raised_usable_share_admits_the_same_folder(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        plan = _plan_folder_chat(monkeypatch, tmp_path, 22, usable=1.0)
        assert plan.refused_roles == {}
        assert [launch.est_vram_bytes for launch in plan.launches] == [22 * _GB]

    def test_a_folder_on_a_host_with_no_card_launches_with_no_card_figure(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        plan = _plan_folder_chat(monkeypatch, tmp_path, 22, cards=())
        assert plan.refused_roles == {}
        assert [launch.role for launch in plan.launches] == [WorkerRole.CHAT]

    def _tight(self, monkeypatch: pytest.MonkeyPatch, shortfall: int) -> None:
        real = planning_mod.plan_placement

        def tight(*args, **kwargs):
            return replace(real(*args, **kwargs), tight_roles={WorkerRole.CHAT: shortfall})

        monkeypatch.setattr(planning_mod, "plan_placement", tight)

    def test_a_tight_chat_with_no_shortfall_launches(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._tight(monkeypatch, 0)
        plan = _plan_folder_chat(monkeypatch, tmp_path, 20)
        assert plan.refused_roles == {}
        assert [launch.role for launch in plan.launches] == [WorkerRole.CHAT]

    def test_a_tight_chat_that_fits_keeps_the_refusal_of_a_low_window(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._tight(monkeypatch, 0)
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda *_args, **_kwargs: 512)
        plan = _plan_folder_chat(monkeypatch, tmp_path, 20)
        assert "backs only a 512-token context" in plan.refused_roles[WorkerRole.CHAT]

    def test_a_folder_past_each_of_two_cards_takes_one_card_and_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        plan = _plan_folder_chat(monkeypatch, tmp_path, 30, cards=(24, 24))
        assert (
            "needs 30.0 GiB but device 0 has 21.6 GiB usable"
            in (plan.refused_roles[WorkerRole.CHAT])
        )


class TestChatMicroBatchInTheSizingPaths:
    """The sizing paths send the chat ``--ubatch-size`` only when layers sit on a discrete card."""

    _MICRO_BATCH = 1024

    @staticmethod
    def _capture(monkeypatch) -> list[int | None]:
        sent: list[int | None] = []

        def _est(_path, **kw) -> GgufVramEstimate:
            sent.append(kw.get("ubatch_size"))
            return GgufVramEstimate(
                vram_bytes=1, ram_bytes=0, unified_bytes=1, per_device_vram=(1,)
            )

        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _est)
        return sent

    @staticmethod
    def _stub_model(monkeypatch) -> None:
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path", lambda _r: Path("/m/c.gguf")
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(
            planning_mod, "_placement_estimate_ctx", lambda _r, _p, _m, *, engine: 1000
        )

    def test_the_role_estimate_keeps_the_engine_micro_batch_with_no_layer_on_the_card(
        self, monkeypatch
    ) -> None:
        sent = self._capture(monkeypatch)
        self._stub_model(monkeypatch)
        monkeypatch.setattr(cfg, "n_gpu_layers", 0)
        planning_mod._estimate_role(WorkerRole.CHAT, "ref", slots=1, engine=LLAMA)
        assert sent == [None]

    def test_the_role_estimate_sends_the_micro_batch_for_chat_layers_on_a_discrete_card(
        self, monkeypatch
    ) -> None:
        sent = self._capture(monkeypatch)
        self._stub_model(monkeypatch)
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        planning_mod._estimate_role(WorkerRole.CHAT, "ref", slots=1, engine=LLAMA)
        assert sent == [self._MICRO_BATCH]

    def test_the_role_estimate_keeps_the_engine_micro_batch_on_a_shared_memory_card(
        self, monkeypatch
    ) -> None:
        sent = self._capture(monkeypatch)
        self._stub_model(monkeypatch)
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        planning_mod._estimate_role(
            WorkerRole.CHAT, "ref", slots=1, unified_budget=10**9, engine=LLAMA
        )
        assert sent == [None]

    def test_the_peak_estimate_keeps_the_engine_micro_batch_with_no_layer_on_the_card(
        self, monkeypatch
    ) -> None:
        sent = self._capture(monkeypatch)
        self._stub_model(monkeypatch)
        monkeypatch.setattr(planning_mod, "_placement_estimate_slots", lambda _r, _m, **_k: 1)
        monkeypatch.setattr(cfg, "n_gpu_layers", 0)
        planning_mod._peak_estimator(
            {WorkerRole.CHAT: "ref"}, engines=engines_for_all_roles(LLAMA)
        )(WorkerRole.CHAT, (1, 1), ())
        assert sent == [None]

    def test_the_slot_fit_keeps_the_engine_micro_batch_for_a_cpu_target(
        self, tmp_path, monkeypatch
    ) -> None:
        sent = self._capture(monkeypatch)
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        planning_mod._fit_slots(
            2,
            WorkerRole.CHAT,
            tmp_path / "m.gguf",
            2048,
            mmproj_path=None,
            unified=False,
            budget=8 * _GB,
            engine=LLAMA,
            cpu_target=True,
        )
        assert sent == [None]

    def test_the_slot_fit_keeps_the_engine_micro_batch_on_a_shared_memory_card(
        self, tmp_path, monkeypatch
    ) -> None:
        sent = self._capture(monkeypatch)
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        planning_mod._fit_slots(
            2,
            WorkerRole.CHAT,
            tmp_path / "m.gguf",
            2048,
            mmproj_path=None,
            unified=True,
            budget=8 * _GB,
            engine=LLAMA,
        )
        assert sent == [None]

    def test_the_slot_fit_sends_the_micro_batch_for_chat_layers_on_a_discrete_card(
        self, tmp_path, monkeypatch
    ) -> None:
        sent = self._capture(monkeypatch)
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        planning_mod._fit_slots(
            2,
            WorkerRole.CHAT,
            tmp_path / "m.gguf",
            2048,
            mmproj_path=None,
            unified=False,
            budget=8 * _GB,
            engine=LLAMA,
        )
        assert sent == [self._MICRO_BATCH]


def test_the_moe_cache_is_set_when_exactly_one_mebibyte_is_spare(monkeypatch) -> None:
    monkeypatch.setattr(planning_mod, "usable_vram_fraction", lambda: 1.0)
    card = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 20 * _GB)
    # 20 GiB less 19 GiB less the 1 GiB margin, plus the 1 MiB back.
    estimate = 19 * _GB - 1024 * 1024
    request = _moe_request(expert_offload=("exps_a",))
    assert planning_mod._moe_cache_mib(request, card, estimate, 0) == 1


class TestChatProjector:
    """The chat server starts with the model's vision projector, and sizes memory with it."""

    @staticmethod
    def _chat_launch(monkeypatch, tmp_path, mmproj):
        model = tmp_path / "m.gguf"
        model.write_bytes(b"x" * 64)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata",
            lambda _p: {"architecture": "llama"},
        )
        monkeypatch.setattr(cfg, "num_ctx", 4096)
        monkeypatch.setattr(planning_mod, "chat_mmproj", lambda _r: mmproj)
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
        by_index = {0: FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)}
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0,), tensor_split=())
        return planning_mod._launch_for(plan, "ref", by_index, engine=LLAMA)

    def test_a_chat_model_with_a_projector_launches_with_it(self, tmp_path, monkeypatch) -> None:
        mmproj = tmp_path / "mmproj.gguf"
        mmproj.write_bytes(b"y" * 500)
        launch = self._chat_launch(monkeypatch, tmp_path, mmproj)
        assert launch.argv[launch.argv.index("--mmproj") + 1] == str(mmproj)

    def test_the_projector_weights_are_not_reported_by_the_engine(
        self, tmp_path, monkeypatch
    ) -> None:
        mmproj = tmp_path / "mmproj.gguf"
        mmproj.write_bytes(b"y" * 500)
        launch = self._chat_launch(monkeypatch, tmp_path, mmproj)
        assert launch.est_unreported_bytes == 500

    def test_a_chat_model_with_no_projector_launches_without_the_flag(
        self, tmp_path, monkeypatch
    ) -> None:
        launch = self._chat_launch(monkeypatch, tmp_path, None)
        assert "--mmproj" not in launch.argv
        assert launch.est_unreported_bytes == 0

    def test_a_text_role_never_asks_for_a_projector(self, tmp_path, monkeypatch) -> None:
        asked: list[str] = []

        def _spy(ref):
            asked.append(ref)
            return Path("/m/mmproj.gguf")

        monkeypatch.setattr(planning_mod, "chat_mmproj", _spy)
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path", lambda _r: tmp_path / "e.gguf"
        )
        (tmp_path / "e.gguf").write_bytes(b"x" * 64)
        assert planning_mod._role_weights_bytes(WorkerRole.EMBED, "ref") == 64
        assert asked == []

    def test_the_weights_floor_of_a_chat_model_counts_its_projector(
        self, tmp_path, monkeypatch
    ) -> None:
        model = tmp_path / "m.gguf"
        model.write_bytes(b"x" * 64)
        mmproj = tmp_path / "mmproj.gguf"
        mmproj.write_bytes(b"y" * 500)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(planning_mod, "chat_mmproj", lambda _r: mmproj)
        assert planning_mod._role_weights_bytes(WorkerRole.CHAT, "ref") == 564

    def test_the_placement_peak_of_a_chat_model_carries_its_projector(self, monkeypatch) -> None:
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path", lambda _r: Path("/m/c.gguf")
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "chat_mmproj", lambda _r: Path("/m/mmproj.gguf"))
        monkeypatch.setattr(planning_mod, "_placement_estimate_slots", lambda _r, _m, **_k: 1)
        monkeypatch.setattr(
            planning_mod, "_placement_estimate_ctx", lambda _r, _p, _m, *, engine: 100
        )
        seen: dict = {}

        def _est(_path, *, mmproj_path=None, **_k) -> GgufVramEstimate:
            seen["mmproj"] = mmproj_path
            return GgufVramEstimate(
                vram_bytes=0, ram_bytes=0, unified_bytes=0, per_device_vram=(5, 5)
            )

        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _est)
        planning_mod._peak_estimator(
            {WorkerRole.CHAT: "ref"}, engines=engines_for_all_roles(LLAMA)
        )(WorkerRole.CHAT, (1, 1), ())
        assert seen["mmproj"] == Path("/m/mmproj.gguf")

    def test_the_single_instance_estimate_of_a_chat_model_carries_its_projector(
        self, tmp_path, monkeypatch
    ) -> None:
        model = tmp_path / "c.gguf"
        model.write_bytes(b"x" * 1000)
        mmproj = tmp_path / "mmproj.gguf"
        mmproj.write_bytes(b"y" * 500)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning_mod, "chat_mmproj", lambda _r: mmproj)
        monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 16)
        seen: dict[str, object] = {}

        def _est(_path, *, mmproj_path=None, **_k):
            seen["mmproj"] = mmproj_path
            return GgufVramEstimate(vram_bytes=1500, ram_bytes=0, unified_bytes=1500)

        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _est)
        planning_mod._estimate_role(WorkerRole.CHAT, "ref", slots=1, engine=LLAMA)
        assert seen["mmproj"] == mmproj

    def test_a_text_model_beside_another_models_projector_gets_no_projector(
        self, tmp_path, monkeypatch
    ) -> None:
        text = tmp_path / "text-only-Q4.gguf"
        text.write_bytes(b"x" * 64)
        (tmp_path / "mmproj-OtherVision-F16.gguf").write_bytes(b"y" * 64)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: text)
        assert planning_mod.chat_mmproj("ref") is None
        assert planning_mod._role_mmproj(WorkerRole.CHAT, "ref") is None

    def test_a_chat_model_gets_the_projector_of_its_own_repository(
        self, tmp_path, monkeypatch
    ) -> None:
        repo = tmp_path / "models--org--repo"
        (repo / "blobs").mkdir(parents=True)
        snapshot = repo / "snapshots" / "abc"
        snapshot.mkdir(parents=True)
        blob = repo / "blobs" / "deadbeef"
        blob.write_bytes(b"x" * 64)
        projector = snapshot / "mmproj-F16.gguf"
        projector.write_bytes(b"y" * 64)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: blob)
        assert planning_mod.chat_mmproj("ref") == projector

    def test_a_model_folder_gets_no_chat_projector(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path", lambda _r: tmp_path
        )
        assert planning_mod.chat_mmproj("ref") is None

    def test_a_model_folder_in_a_cache_blob_dir_gets_no_chat_projector(
        self, tmp_path, monkeypatch
    ) -> None:
        repo = tmp_path / "models--org--repo"
        folder = repo / "blobs" / "model-folder"
        folder.mkdir(parents=True)
        snapshot = repo / "snapshots" / "abc"
        snapshot.mkdir(parents=True)
        (snapshot / "mmproj-F16.gguf").write_bytes(b"y" * 64)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: folder)
        assert planning_mod.chat_mmproj("ref") is None

    def test_a_projector_of_another_repository_is_never_taken(self, tmp_path, monkeypatch) -> None:
        mine = tmp_path / "models--org--mine"
        (mine / "blobs").mkdir(parents=True)
        (mine / "snapshots" / "abc").mkdir(parents=True)
        blob = mine / "blobs" / "deadbeef"
        blob.write_bytes(b"x" * 64)
        other = tmp_path / "models--org--other"
        (other / "snapshots" / "abc").mkdir(parents=True)
        (other / "snapshots" / "abc" / "mmproj-F16.gguf").write_bytes(b"y" * 64)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: blob)
        assert planning_mod.chat_mmproj("ref") is None

    def test_an_unresolved_chat_model_gets_no_projector(self, monkeypatch) -> None:
        def _missing(_ref):
            raise KeyError("ref")

        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", _missing)
        assert planning_mod.chat_mmproj("ref") is None

    @pytest.mark.parametrize("role", [WorkerRole.EMBED, WorkerRole.RERANK])
    def test_embed_and_rerank_never_take_a_projector(self, role, monkeypatch) -> None:
        monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: Path("/m/mmproj.gguf"))
        monkeypatch.setattr(planning_mod, "chat_mmproj", lambda _r: Path("/m/mmproj.gguf"))
        assert planning_mod._role_mmproj(role, "ref") is None

    def test_the_vision_role_keeps_its_own_projector_lookup(self, monkeypatch) -> None:
        monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: Path("/m/v.gguf"))
        monkeypatch.setattr(planning_mod, "chat_mmproj", lambda _r: Path("/m/c.gguf"))
        assert planning_mod._role_mmproj(WorkerRole.VISION, "ref") == Path("/m/v.gguf")


class TestRoomShortfall:
    """The check of a plan beside the engine of another instance."""

    _CARD = "CUDA0"

    @staticmethod
    def _launch(
        size: int,
        cards: dict[str, int] | None = None,
        swap_class: str = "",
        host: int = 0,
        host_cache: int = 0,
    ) -> InstanceLaunch:
        return InstanceLaunch(
            role=WorkerRole.CHAT,
            argv=[],
            env_overrides={},
            model="m",
            est_vram_bytes=size,
            est_vram_by_device=cards or {},
            swap_class=swap_class,
            est_host_bytes=host,
            est_host_cache_bytes=host_cache,
        )

    @staticmethod
    def _probe(monkeypatch, *devices: FleetDevice, free_system: int = 0) -> None:
        _pin_snapshot(monkeypatch, devices)
        probes = planning_mod._plan_probe_store._probes
        probes[LLAMA.name] = replace(probes[LLAMA.name], free_system=free_system)

    def _short(self, launches, unloaded=()):
        return planning_mod.room_shortfall(
            launches, unloaded, planning_mod._plan_probe_store._probes
        )

    def test_a_card_holds_what_exactly_fits_and_no_more(self, monkeypatch):
        self._probe(monkeypatch, FleetDevice("CUDA", 0, "gpu", 1000, 500), free_system=1)
        assert self._short([self._launch(500, {self._CARD: 500})]) is None
        short = self._short([self._launch(501, {self._CARD: 501})])
        assert short == planning_mod.RoomShortfall(needed=501, free=500)

    def test_the_host_bytes_of_a_launch_on_a_card_need_system_memory(self, monkeypatch):
        card = FleetDevice("CUDA", 0, "gpu", 1000, 500)
        launch = self._launch(500, {self._CARD: 500}, host=300, host_cache=9000)
        self._probe(monkeypatch, card, free_system=300)
        assert self._short([launch]) is None
        self._probe(monkeypatch, card, free_system=299)
        assert self._short([launch]) == planning_mod.RoomShortfall(needed=300, free=299)

    def test_the_host_bytes_that_the_other_engine_still_loads_take_their_room(self, monkeypatch):
        self._probe(monkeypatch, FleetDevice("CUDA", 0, "gpu", 1000, 500), free_system=500)
        other = [self._launch(1, {self._CARD: 1}, host=300)]
        assert self._short([self._launch(200)], other) is None
        short = self._short([self._launch(201)], other)
        assert short == planning_mod.RoomShortfall(needed=201, free=200)

    def test_shared_memory_is_charged_once(self, monkeypatch):
        shared = FleetDevice("Metal", 0, "gpu", 1000, 5000, unified=True)
        self._probe(monkeypatch, shared, free_system=700)
        assert self._short([self._launch(700, {"Metal0": 700}, host=300)]) is None

    def test_the_models_that_the_other_engine_still_loads_take_their_room(self, monkeypatch):
        self._probe(monkeypatch, FleetDevice("CUDA", 0, "gpu", 1000, 500))
        other = [self._launch(200, {self._CARD: 200})]
        assert self._short([self._launch(300, {self._CARD: 300})], other) is None
        short = self._short([self._launch(301, {self._CARD: 301})], other)
        assert short == planning_mod.RoomShortfall(needed=301, free=300)
        full = [self._launch(900, {self._CARD: 900})]
        crowded = self._short([self._launch(1, {self._CARD: 1})], full)
        assert crowded == planning_mod.RoomShortfall(needed=1, free=0)

    @pytest.mark.parametrize("cards", [{}, {"Metal0": 700}], ids=["host", "shared-memory-card"])
    def test_a_launch_without_a_card_of_its_own_needs_system_memory(self, monkeypatch, cards):
        shared = FleetDevice("Metal", 0, "gpu", 1000, 5000, unified=True)
        self._probe(monkeypatch, shared, free_system=600)
        short = self._short([self._launch(700, cards)])
        assert short == planning_mod.RoomShortfall(needed=700, free=600)

    def test_classes_that_evict_each_other_need_only_the_largest(self, monkeypatch):
        self._probe(monkeypatch, free_system=600)
        launches = [
            self._launch(100),
            self._launch(300, swap_class="0"),
            self._launch(200, swap_class="0"),
            self._launch(400, swap_class="1"),
        ]
        assert self._short(launches) is None
        self._probe(monkeypatch, free_system=599)
        assert self._short(launches) == planning_mod.RoomShortfall(needed=600, free=599)

    def test_a_full_card_holds_nothing_more(self, monkeypatch):
        self._probe(monkeypatch, FleetDevice("CUDA", 0, "gpu", 1000, 0), free_system=5000)
        short = self._short([self._launch(700, {self._CARD: 700})])
        assert short == planning_mod.RoomShortfall(needed=700, free=0)

    def test_full_system_memory_holds_nothing_more(self, monkeypatch):
        self._probe(monkeypatch, free_system=0)
        assert self._short([self._launch(9)]) == planning_mod.RoomShortfall(needed=9, free=0)

    def test_a_card_that_the_snapshot_does_not_hold_is_not_checked(self, monkeypatch):
        self._probe(monkeypatch, FleetDevice("CUDA", 0, "gpu", 1000, 500), free_system=500)
        absent = {"CUDA1": 900}
        assert self._short([self._launch(900, absent)], [self._launch(900, absent)]) is None

    def test_with_no_snapshot_nothing_is_checked(self, monkeypatch):
        self._probe(monkeypatch, FleetDevice("CUDA", 0, "gpu", 1000, 0), free_system=0)
        planning_mod.clear_plan_probe()
        assert self._short([self._launch(700, {self._CARD: 700}), self._launch(9)]) is None
