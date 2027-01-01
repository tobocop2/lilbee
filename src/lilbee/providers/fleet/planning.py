"""Launch planning for the fleet: device probe, VRAM estimate, placement, argv."""

from __future__ import annotations

import contextvars
import functools
import logging
import operator
import re
import threading
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple, TypeAlias

from lilbee.catalog.header_probe import SPLIT_GGUF_NAME
from lilbee.core.client_text import (
    client_words,
    for_client,
    full_text,
    recorded,
    split_text,
)
from lilbee.core.config import active_config
from lilbee.core.config.enums import KV_CACHE_TYPE_BYTES, KvCacheType
from lilbee.core.system import is_network_path
from lilbee.providers import engine_params, model_cache
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import ctx as fleet_ctx
from lilbee.providers.fleet import gpu_hardware
from lilbee.providers.fleet.adapters import (
    CACHE_REUSE_TOKENS,
    FLAG_CACHE_RAM,
    FLAG_CTX_CHECKPOINTS,
    LLM_RERANK_CONCURRENCY,
    NO_DEVICE,
    RankPoolingMissingError,
    RoleServerSpec,
    SpecType,
    resolve_rerank_mode,
)
from lilbee.providers.fleet.binary import engine_binary_identity, engine_build_id
from lilbee.providers.fleet.contract import decoded_launches
from lilbee.providers.fleet.devices import (
    MIB,
    VULKAN_BACKEND,
    EngineDllMissingError,
    EngineIllegalInstructionError,
    FleetDevice,
    host_lacks_nvlink,
    visible_env,
)
from lilbee.providers.fleet.engines import EngineAdapter, LaunchRequest, canary
from lilbee.providers.fleet.engines.base import (
    EngineName,
    SplitChecked,
    engine_label,
    gates,
    role_meta,
    serves,
)
from lilbee.providers.fleet.engines.choice import install_any_advice
from lilbee.providers.fleet.engines.ik_llama import VERSION as IK_LLAMA_VERSION
from lilbee.providers.fleet.gpu_backends import resolve_backend, util_backend_name
from lilbee.providers.fleet.gpu_backends.nvidia import card_rows as nvidia_card_rows
from lilbee.providers.fleet.gpu_env import (
    CUDA_VISIBLE_VAR,
    ENGINE_TELEMETRY_OPT_OUT,
    HIP_VISIBLE_VAR,
    ONEAPI_SELECTOR_VAR,
    ROCR_VISIBLE_VAR,
)
from lilbee.providers.fleet.gpu_select import PCIVendorID, vulkan_adapters_of
from lilbee.providers.fleet.groups import class_label, class_roles, swap_summary
from lilbee.providers.fleet.launch import CtxLimit, CtxStep, InstanceLaunch, ctx_steps_text
from lilbee.providers.fleet.memory_types import (
    NO_DISK_TENSORS,
    DiskTensors,
    MemoryEstimate,
    MemoryKind,
    MemoryRequest,
    chat_ubatch_size,
)
from lilbee.providers.fleet.model_memory import (
    UNKNOWN_SIZE_RESERVE_BYTES,
    installed_folder_weight_bytes,
    low_free_memory_text,
    memory_size_text,
    tight_memory_text,
    unknown_size_text,
)
from lilbee.providers.fleet.openvino_listing import OPENVINO_BACKEND
from lilbee.providers.fleet.placement import (
    InstancePlan,
    LostCardWording,
    LowFreeMemory,
    ModelPlacementInput,
    PeakEstimator,
    Placement,
    RoomHolder,
    SplitCtxFitter,
    card_budget,
    card_refusal,
    dropped_pins_sentence,
    look_alike_card_reason,
    lost_card_reason,
    no_gpu_reason,
    placement_from_spec,
    plan_placement,
    refuse_role_without_entry,
    unseen_card_reason,
)
from lilbee.providers.fleet.placement_spec import (
    PlacementError,
    PlacementSpec,
    TargetRefusedError,
)
from lilbee.providers.fleet.read_rate import measured_read_rate
from lilbee.providers.fleet.readback import device_label
from lilbee.providers.fleet.replicas import resolve_replica_count
from lilbee.providers.fleet.rerank_pair import RerankPair, rerank_pair_from_meta
from lilbee.providers.fleet.vram import (
    fit_target_mib,
    usable_share_bounds_fit,
    usable_vram_fraction,
)
from lilbee.providers.gguf_meta import (
    declares_vision_config,
    needs_sidecar_projector,
    train_ctx_from_meta,
)
from lilbee.providers.model_cache import total_system_memory
from lilbee.providers.model_ref import parse_model_ref
from lilbee.providers.roles import (
    ROLE_REGISTRY,
    EngineBackend,
    RerankMode,
    RoleTarget,
    RunsOn,
    WorkerRole,
)
from lilbee.runtime.engine_lock import machine_engine_dir, private_engine_dir
from lilbee.runtime.progress.types import OcrBackendUsed

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence

    from lilbee.providers.fleet.gpu_select import IcdChoice

# Fleet-only concurrency: continuous-batching slots (--parallel) per server.
_CHAT_SLOTS = 4
# Roles the warm-up loads before chat on a card they share (provider._warm_chains).
# Their memory is gone from the card's free memory when chat's fit runs.
_LOADED_BEFORE_CHAT = frozenset({WorkerRole.EMBED, WorkerRole.RERANK})
# Stand-in in the launch log for a host whose devices could not be read.
_NO_DEVICES = "none"
# The memory pool of the host, beside the pools of the dedicated cards.
_SYSTEM_POOL = "system"


def log_engine_launch(
    launch: InstanceLaunch, *, engine: EngineAdapter, owner_pid: int | None = None
) -> None:
    """Log the binary, build, backend and devices serving *launch*.

    *owner_pid* is the engine's owner when this process adopted it rather than
    spawned it.
    """
    if owner_pid is None:
        log.info(
            "Launched %s serving %s on %s",
            launch.model_id,
            launch.model,
            _engine_id(launch, engine),
        )
        return
    log.info(
        "Adopted %s serving %s from engine pid %d on %s",
        launch.model_id,
        launch.model,
        owner_pid,
        _engine_id(launch, engine),
    )


def log_role_launches(
    launches: Iterable[InstanceLaunch],
    *,
    engines: Mapping[WorkerRole, EngineAdapter],
    owner_pid: int | None = None,
) -> None:
    """Log each launch with the engine of its role; a role with no engine now logs nothing."""
    for launch in launches:
        engine = engines.get(launch.role)
        if engine is not None:
            log_engine_launch(launch, engine=engine, owner_pid=owner_pid)


def _engine_id(launch: InstanceLaunch, engine: EngineAdapter) -> str:
    """*launch*'s binary with its engine, the build of that binary, backend, and probed devices.

    The build is the engine's own identity of the binary the process runs. The two
    engines whose identity is a bare digest also show their release pin in front.
    """
    devices = probed_devices(engine)
    names = ", ".join(f"{d.backend}{d.index}: {d.name}" for d in devices) or _NO_DEVICES
    identity = engine.identity(Path(launch.binary))
    pin = _release_pin(engine)
    build = f"{pin} {identity}" if pin else identity
    return (
        f"{launch.binary} (engine {engine.name}, build {build}, "
        f"backend {engine_backend(engine).value}, devices: {names})"
    )


def _release_pin(engine: EngineAdapter) -> str | None:
    """The release of a llama.cpp or ik_llama.cpp engine, whose identity holds only a digest."""
    if engine.name == EngineName.LLAMA:
        return engine_build_id()
    if engine.name == EngineName.IK_LLAMA:
        return IK_LLAMA_VERSION
    return None


def warn_when_embed_window_below_chunk(launch: InstanceLaunch, *, engine: EngineAdapter) -> None:
    """Log when the embed engine's input cap cannot hold one chunk (ingest refuses then).

    Runs at engine adoption so the serving process's own log names the window
    it serves; the health route carries the same warning for clients.
    """
    if launch.token_cap is None:
        return
    window = embed_model_window(launch.model, engine=engine)
    size = engine_params.chunk_size_for(window, active_config())
    warning = engine_params.embed_window_warning(launch.token_cap, size)
    if warning is not None:
        log.warning("%s %s", warning.message, warning.remedy)


def warn_when_chat_downsized(launch: InstanceLaunch) -> None:
    """Log when a chat engine's granted shape ends below the requested one.

    Runs at engine adoption so the warning lands on the serving process's
    own log, where the operator of that engine reads it.
    """
    below_ctx = launch.built_ctx_target > 0 and launch.ctx < launch.built_ctx_target
    below_slots = launch.slots < _CHAT_SLOTS
    if not (below_ctx or below_slots):
        return
    # A pre-field launch record carries built_ctx_target=0; show the granted
    # window as the requested one rather than "x 0 context". The remedy names
    # both target knobs because the recorded target does not say which of
    # num_ctx (pin) or chat_n_ctx_target produced it.
    requested_ctx = launch.built_ctx_target or launch.ctx
    reason = ctx_steps_text(launch.ctx_steps)
    log.warning(
        "Chat engine downsized: serving %d slot(s) x %d context "
        "(requested: up to %d slots x %d context). %sRequests beyond %d at once "
        "wait for a free slot, so parallel agents can look stalled. "
        "A smaller model or a lower context target (num_ctx or "
        "chat_n_ctx_target) frees room for more slots.",
        launch.slots,
        launch.ctx,
        _CHAT_SLOTS,
        requested_ctx,
        f"{reason} " if reason else "",
        launch.slots,
    )


def _ctx_steps(
    model_path: Path, meta: dict[str, str] | None, *, ctx: int, engine_cap: int | None
) -> tuple[CtxStep, ...]:
    """The steps that lowered a chat window of *ctx* below its target, each as it applied.

    The trained window, the ``num_ctx_max`` ceiling and the engine's own cap each lower the
    target when they bind; a limit above another binds nothing and is not named. A load retry
    is named when its halving changed the window that was sized, and *ctx* is that window.
    """
    target = pinned_or_target_chat_ctx()
    limits = {
        CtxLimit.TRAINED_WINDOW: _trained_chat_window(model_path, meta),
        CtxLimit.CEILING: active_config().num_ctx_max,
        CtxLimit.NPU_CAP: engine_cap,
    }
    known = {limit: value for limit, value in limits.items() if value}
    bound = min(known.values(), default=target)
    steps = [CtxStep(limit, value) for limit, value in known.items() if value == bound < target]
    if any(step.limit is CtxLimit.NPU_CAP for step in steps):
        steps = [step for step in steps if step.limit is CtxLimit.NPU_CAP]
    sized = _ctx_downshift_store.base(WorkerRole.CHAT)
    if sized is not None and ctx < sized and ctx == downshifted_ctx(WorkerRole.CHAT, sized):
        steps.append(CtxStep(CtxLimit.LOAD_RETRY, _ctx_downshift_store.steps(WorkerRole.CHAT)))
    return tuple(steps)


# Slots the PLACEMENT estimate reserves KV for on a tensor-split chat: one full
# window, the minimum any split must hold. The launch may serve more than this
# (see _resolve_split_chat_slots) when the cards measurably have room for several
# full windows, so this is a planning floor, not the served slot count.
_SPLIT_CHAT_SLOTS = 1
# The context checkpoints each completion slot keeps, at most: the current turn and the
# three answers before it, which a follow-up and a fork at an answer return to. The
# engine's own default is 32, and one 4B sliding-window checkpoint is 116 MiB at f16.
_CHECKPOINT_CAP = 4
# The engine's own --cache-ram default, in MiB; the plan never grants a cache more.
_CACHE_RAM_CEILING_MIB = 8192
# The prompt caches share this fraction of the free room (1/2); the other half is the
# margin for estimate error and for lilbee itself.
_CACHE_ROOM_DIVISOR = 2
# Floor context the PLACEMENT estimate of a sized engine reserves KV for, so a large model is never
# single-carded into a KV corner too small for real use (a 17GB model on a 24GB
# card leaves ~no KV room -> n_ctx collapses to a few hundred tokens). Sizing the
# placement reserve against this floor forces a tensor-split when one card cannot
# hold weights + a usable context; the served ctx is then grown by resolve_chat_ctx
# (single) / fit_split_ctx (split) toward the cards' budgets, with each
# sequence capped at the working-context target. A split may then serve several
# such sequences, so the served total can exceed the single-window reserve; the
# per-card budget test in fit_split_ctx is what bounds it. A fit still at
# its floor after the forced split is refused by plan_launches
# (_unusable_chat_ctx_reason).
_MIN_USABLE_CHAT_CTX = 8192
# Embed and cross-encoder rerank serve one request at a time. Raising it was
# tried and measured worse: on 8xA40 with an 8B Q8 embedder and one ~100-token
# passage per request, --parallel 1 gave 133 docs/sec at 81% SM while
# --parallel 8 gave 100 at 63%. At one slot the card is already busy, so there is
# no stall for slot-batching to reclaim and the extra slots only add
# continuous-batching and KV-fragmentation overhead. Batch on the request side
# (embed_batch_sequences) instead.
_AUX_SLOTS = 1
# A tensor-split needs at least this many GPUs; below it the chat context objective
# (a gguf read) is pointless because the model can only single-card or stay unplaced.
_MIN_SPLIT_GPUS = 2
# Pooled single-slot search roles (embed/cross-encoder rerank) whose whole input
# batches in one pass; derived from the role registry.
_EMBED_ROLES = tuple(role for role, info in ROLE_REGISTRY.items() if info.pooled)
# Roles whose loaders offload every layer regardless of cfg.n_gpu_layers; only
# chat honors cfg.n_gpu_layers.
_ALL_LAYER_ROLES = tuple(role for role, info in ROLE_REGISTRY.items() if info.offload_all_layers)
_FLASH_ON = "on"
_FLASH_OFF = "off"
_FLASH_AUTO = "auto"
_TARGET_REFUSED = {
    RoleTarget.CPU: (
        "this engine's installed build cannot run on the CPU. "
        "Choose a GPU or install the CPU build."
    ),
    RoleTarget.GPU: (
        "this engine's installed build cannot run on a GPU. Choose the CPU or install a GPU build."
    ),
    RoleTarget.NPU: "this engine's installed build cannot run on an NPU. Choose a GPU or the CPU.",
}
_NO_TARGET_REFUSED = (
    "this engine's installed build lists no device that it can run on. "
    "Use another engine for this role."
)
_PIN_REFUSED = (
    "this engine cannot be told which GPU to use. "
    "Set its target to cpu, or use another engine for this role."
)
# Backends pinned by the name the engine printed rather than through an env var,
# because their variables index a different space than --list-devices reports.
_NAME_PINNED_BACKENDS = frozenset({VULKAN_BACKEND, "SYCL"})
# Backends whose flash-attention coverage in llama.cpp is complete enough to ask
# for it outright. Vulkan and SYCL are behind CUDA's and have been incomplete on
# Intel's mesa driver, so those are left to the engine's own auto, which enables
# flash attention only where the backend really supports it. An OpenVINO build takes
# flash attention outright.
_TRUSTED_FLASH_BACKENDS = frozenset({"CUDA", "ROCm", "HIP", "MTL", "Metal", OPENVINO_BACKEND})
_CPU_CHARGED_BACKENDS = frozenset({EngineBackend.CPU, EngineBackend.OPENVINO})
# Roles to which flash attention applies; embed/rerank run without it.
_FLASH_ROLES = tuple(role for role, info in ROLE_REGISTRY.items() if info.flash_attn)


# Cap vision's own KV footprint at this fraction of usable VRAM when sizing its
# batching slots, leaving room for the weights and any co-located role.
_VISION_VRAM_FRACTION = 0.5

# Cap an LLM reranker's footprint at this fraction of usable VRAM when sizing its
# slots; its per-slot ctx is tiny, so a normal GPU fits the full fan-out and a
# small one steps down toward 1.
_LLM_RERANK_VRAM_FRACTION = 0.5

# A network filesystem makes mmap dangerous (page faults served over the wire can
# wedge the loader in uninterruptible I/O), so the chat server loads its weights
# into a malloc'd host copy (the no-mmap flag the binary lists, --load-mode none
# or --no-mmap) whenever that copy fits in this fraction of total system RAM.
# Local disk keeps mmap: its lazy paging gives a faster first token on a cold
# cache -- the common desktop first launch -- and the no-mmap buffered full read
# only wins on an already-hot cache (#474: 33s vs 43s for a 112GB model on 3
# GPUs) while pessimizing cold start. Keyed on TOTAL memory
# (stable), not free (fluctuates), so replans do not flap the launch argv. The
# exact ceiling is tuned on a network-volume host.
_NO_MMAP_NETWORK_RAM_FRACTION = 0.85


def _weights_bytes(model_path: Path) -> int:
    """Total weights size on disk; a folder sums its shards, a split GGUF its sibling shards."""
    if model_path.is_dir():
        return installed_folder_weight_bytes(model_path)
    match = SPLIT_GGUF_NAME.fullmatch(model_path.name)
    if match is None:
        return model_path.stat().st_size
    return sum(
        sibling.stat().st_size
        for sibling in model_path.parent.iterdir()
        if _is_sibling_shard(sibling.name, match)
    )


def _is_sibling_shard(name: str, match: re.Match[str]) -> bool:
    """Whether *name* is a shard of the same split GGUF as *match*."""
    shard = SPLIT_GGUF_NAME.fullmatch(name)
    return (
        shard is not None
        and shard["prefix"] == match["prefix"]
        and shard["total"] == match["total"]
    )


def _slots_for(
    role: WorkerRole,
    model_path: Path,
    ctx: int,
    *,
    engine: EngineAdapter,
    mmproj_path: Path | None = None,
    unified_budget: int | None = None,
    chat_reservation: int = 0,
    rerank_mode: RerankMode | None = None,
    device: FleetDevice | None = None,
    cpu_target: bool = False,
) -> int:
    """Continuous-batching slots (--parallel) for a role's server.

    Chat batches concurrent turns; vision batches concurrent OCR pages since a
    one-page decode underutilizes the GPU; an LLM reranker batches its per-candidate
    chat requests; embed and cross-encoder rerank are single-slot (their batching is
    request-side). The memory-aware roles drop toward 1 on a small or shared host
    instead of overcommitting. ``unified_budget`` caps sizing against free system RAM
    with no discrete GPU; ``chat_reservation`` is the search-role footprint held back
    from chat; ``device`` is the card the role was placed on, whose memory the
    budget comes from once placement has chosen one. ``cpu_target`` sizes a role pinned
    to the CPU against free system memory, with no layer on a card.
    """
    if role is WorkerRole.CHAT:
        return _resolve_chat_slots(
            model_path,
            ctx,
            engine=engine,
            mmproj_path=mmproj_path,
            unified_budget=unified_budget,
            chat_reservation=chat_reservation,
            device=device,
            cpu_target=cpu_target,
        )
    if role is WorkerRole.VISION:
        return _resolve_vision_slots(
            model_path,
            ctx,
            engine=engine,
            mmproj_path=mmproj_path,
            unified_budget=unified_budget,
            device=device,
            cpu_target=cpu_target,
        )
    if role is WorkerRole.RERANK and rerank_mode is RerankMode.LLM:
        return _resolve_llm_rerank_slots(
            model_path,
            ctx,
            engine=engine,
            unified_budget=unified_budget,
            device=device,
            cpu_target=cpu_target,
        )
    return _AUX_SLOTS


def _resolve_split_chat_slots(fit_fn: Callable[[int], int]) -> tuple[int, int]:
    """Largest split-chat slot count whose sequences each keep the full window.

    ``fit_fn(n)`` is the per-slot context that fits when serving ``n`` sequences
    (``fit_split_ctx``, capped at the working target and verified against real
    per-card budget). More slots divide the KV, so a split whose cards hold
    several full windows can serve that many agents concurrently instead of one.
    Returns ``(slots, per_slot_ctx)``, falling to one slot when only one full
    window fits (or the fit degenerated to the floor), which preserves the
    max-context single-sequence behaviour on a tight card.

    Found by bisection rather than a scan because every ``fit_fn`` call is a
    complete binary search whose probes each shell out to gguf-parser, and the
    whole thing runs while this process holds the cross-process build lock that
    every other lilbee start waits on without a deadline. A descending scan paid
    for all of ``_CHAT_SLOTS - 1`` searches in exactly the tight-card case where
    none of them fit. Bisection is sound here because the fit is non-increasing
    in the slot count: more sequences divide the same headroom, so once a count
    fails no larger one can succeed.
    """
    full = fit_fn(1)
    if full <= model_cache._DYNAMIC_CTX_FLOOR:
        return 1, full
    low, high = 1, _CHAT_SLOTS
    while low < high:
        mid = (low + high + 1) // 2
        if fit_fn(mid) >= full:
            low = mid
        else:
            high = mid - 1
    return low, full


def _resolve_chat_slots(
    model_path: Path,
    ctx: int,
    *,
    engine: EngineAdapter,
    mmproj_path: Path | None = None,
    unified_budget: int | None = None,
    chat_reservation: int = 0,
    device: FleetDevice | None = None,
    cpu_target: bool = False,
) -> int:
    """Largest chat slot count (<= ``_CHAT_SLOTS``) whose footprint fits the budget
    after reserving the search roles; steps to 1 when none fit.

    The budget is the whole serve budget less the search roles' measured
    footprint. ``cfg.gpu_memory_fraction`` is already the margin held back from
    the card, and the room for co-located embed/rerank is ``chat_reservation``,
    which is what those servers were sized at rather than a flat share. A second
    fraction on top charged that room twice and left a fifth of the card unused
    on a box with no search roles at all.
    """
    budget = (
        _slot_budget(unified_budget, device, engine=engine, cpu_target=cpu_target)
        - chat_reservation
    )
    return _fit_slots(
        _CHAT_SLOTS,
        WorkerRole.CHAT,
        model_path,
        ctx,
        mmproj_path=mmproj_path,
        unified=unified_budget is not None or cpu_target,
        budget=budget,
        engine=engine,
        cpu_target=cpu_target,
    )


def _resolve_vision_slots(
    model_path: Path,
    ctx: int,
    *,
    engine: EngineAdapter,
    mmproj_path: Path | None = None,
    unified_budget: int | None = None,
    device: FleetDevice | None = None,
    cpu_target: bool = False,
) -> int:
    """Largest OCR batching slot count (<= ``cfg.vision_ocr_concurrency``) that fits
    the memory budget; 1 when the ceiling is 1 or nothing larger fits."""
    ceiling = max(1, active_config().vision_ocr_concurrency)
    if ceiling == 1:
        return 1
    return _fit_slots(
        ceiling,
        WorkerRole.VISION,
        model_path,
        ctx,
        mmproj_path=mmproj_path,
        unified=unified_budget is not None or cpu_target,
        budget=_slot_budget(
            unified_budget,
            device,
            engine=engine,
            vram_fraction=_VISION_VRAM_FRACTION,
            cpu_target=cpu_target,
        ),
        engine=engine,
        cpu_target=cpu_target,
    )


def _resolve_llm_rerank_slots(
    model_path: Path,
    ctx: int,
    *,
    engine: EngineAdapter,
    unified_budget: int | None = None,
    device: FleetDevice | None = None,
    cpu_target: bool = False,
) -> int:
    """Largest LLM-reranker slot count (<= ``LLM_RERANK_CONCURRENCY``) that fits the
    memory budget; 1 when nothing larger fits. Matches the client's request fan-out."""
    return _fit_slots(
        LLM_RERANK_CONCURRENCY,
        WorkerRole.RERANK,
        model_path,
        ctx,
        mmproj_path=None,
        unified=unified_budget is not None or cpu_target,
        budget=_slot_budget(
            unified_budget,
            device,
            engine=engine,
            vram_fraction=_LLM_RERANK_VRAM_FRACTION,
            cpu_target=cpu_target,
        ),
        engine=engine,
        rerank_mode=RerankMode.LLM,
        cpu_target=cpu_target,
    )


def _slot_budget(
    unified_budget: int | None,
    device: FleetDevice | None = None,
    *,
    engine: EngineAdapter,
    vram_fraction: float = 1.0,
    cpu_target: bool = False,
) -> int:
    """Memory budget for slot sizing: the usable memory on *device* (the fleet's
    smallest when placement has not chosen one yet), capped by ``unified_budget``
    (free system RAM) when there is no discrete GPU so the count steps down to fit
    free memory instead of overcommitting. A role pinned to the CPU (*cpu_target*)
    has no card: its budget is the free system memory, whatever cards the host has.

    *vram_fraction* takes less than the whole for a role that shares its card by
    design. Chat takes all of it and subtracts what the search roles were sized
    at, which is the same room stated as a measurement rather than a share."""
    if cpu_target:
        return int(_free_system_budget(engine) * vram_fraction)
    budget = int(plan_sizing_budget(engine, device) * vram_fraction)
    if unified_budget is not None:
        budget = min(budget, unified_budget)
    return budget


def _fit_slots(
    ceiling: int,
    role: WorkerRole,
    model_path: Path,
    ctx: int,
    *,
    mmproj_path: Path | None,
    unified: bool,
    budget: int,
    engine: EngineAdapter,
    rerank_mode: RerankMode | None = None,
    cpu_target: bool = False,
) -> int:
    """Largest slot count in ``1..ceiling`` whose instance footprint fits *budget*;
    1 when none larger fit. A *cpu_target* role puts no layer on a card."""
    from lilbee.providers.base import ProviderError

    layers = 0 if cpu_target else _role_gpu_layers(role)
    on_cpu = unified and _weights_on_cpu(engine, layers)
    for slots in range(ceiling, 1, -1):
        try:
            est = engine.estimate_memory(
                MemoryRequest(
                    model_path=model_path,
                    ctx=ctx,
                    slots=slots,
                    gpu_layers=layers,
                    on_cpu=on_cpu,
                    flash_attn=_role_flash(role, rerank_mode, engine=engine, on_cpu=on_cpu),
                    kv_cache_type=_role_kv_cache_type(role, engine=engine),
                    mmproj_path=mmproj_path,
                    ubatch_size=_role_ubatch(role, gpu_layers=layers, one_pool=unified),
                    expert_offload=_role_expert_offload(model_path, engine=engine),
                    disk_tensors=_disk_tensors(model_path, engine=engine),
                    mtp_layers=_role_mtp_layers(role, model_path, engine=engine, slots=slots),
                    role=role,
                )
            )
        except (ProviderError, OSError):
            # An unsizable model runs a single slot; the load decides the rest.
            return 1
        if est.resident_footprint(unified=unified) <= budget:
            return slots
    return 1


def fit_chat_ctx(
    model_path: Path,
    meta: dict[str, str] | None,
    *,
    available_bytes: int,
    ctx_ceiling: int,
    engine: EngineAdapter,
) -> int:
    """The chat window gguf-parser says *available_bytes* backs at the configured offload.

    Sizes one slot, as :func:`_slots_for` then grows the slot count against
    what the window leaves. A window below a grounded prompt is raised to one
    when the engine's own fit will move layers and experts off the card to
    hold it (:func:`_engine_fits_chat_offload`). Raises when the estimator
    cannot answer, which sends :func:`engine_params.resolve_chat_ctx` to its
    header-math fallback.
    """
    layers = _role_gpu_layers(WorkerRole.CHAT)
    unified = plan_sizing_is_unified(engine)
    on_cpu = unified and _weights_on_cpu(engine, layers)
    ctx = fleet_ctx.fit_single_ctx(
        model_path,
        engine=engine,
        meta=meta,
        slots=1,
        available_bytes=available_bytes,
        gpu_layers=layers,
        flash_attn=_role_flash(WorkerRole.CHAT, engine=engine, on_cpu=on_cpu),
        kv_cache_type=_role_kv_cache_type(WorkerRole.CHAT, engine=engine),
        unified=unified,
        on_cpu=on_cpu,
        ctx_ceiling=ctx_ceiling,
        expert_offload=_role_expert_offload(model_path, engine=engine),
        disk_tensors=_disk_tensors(model_path, engine=engine),
        mtp_layers=_role_mtp_layers(WorkerRole.CHAT, model_path, engine=engine, slots=1),
    )
    needed = engine_params.min_usable_chat_ctx()
    if (
        ctx >= needed
        or ctx_ceiling < needed
        or not _engine_fits_chat_offload(model_path, _engine_binary(engine), engine)
    ):
        return ctx
    quantum = model_cache._DYNAMIC_CTX_QUANTUM
    return min(ctx_ceiling, -(-needed // quantum) * quantum)


def _engine_fits_chat_offload(model_path: Path, binary: Path | None, engine: EngineAdapter) -> bool:
    """Whether llama-server's own fit places the chat layers at load.

    It does for an auto layer count with no expert overrides, on a card with
    memory of its own, when *binary* lists the fit flags in its ``--help``; a
    numeric ``n_gpu_layers`` or tensor override stops it.
    """
    return (
        _role_gpu_layers(WorkerRole.CHAT) == engine_params.N_GPU_LAYERS_AUTO
        and not _role_expert_offload(model_path, engine=engine)
        and not plan_sizing_is_unified(engine)
        and binary is not None
        and engine.supports_fit_target(binary)
    )


def _engine_binary(engine: EngineAdapter) -> Path | None:
    """The llama-server lilbee launches, or None on a host without one."""
    try:
        return engine.binary()
    except ProviderError:
        return None


def _chat_estimate(
    model_path: Path,
    ctx: int,
    slots: int,
    engine: EngineAdapter,
    *,
    mmproj_path: Path | None = None,
    ubatch_size: int | None = None,
) -> MemoryEstimate | None:
    """The estimate of chat at a launch window and its configured offload; None when unsized."""
    on_disk = _disk_tensors(model_path, engine=engine)
    try:
        estimate = engine.estimate_memory(
            MemoryRequest(
                model_path=model_path,
                ctx=ctx,
                slots=slots,
                mmproj_path=mmproj_path,
                ubatch_size=ubatch_size,
                gpu_layers=_role_gpu_layers(WorkerRole.CHAT),
                disk_tensors=on_disk,
                flash_attn=_role_flash(WorkerRole.CHAT, engine=engine),
                kv_cache_type=_role_kv_cache_type(WorkerRole.CHAT, engine=engine),
                expert_offload=_role_expert_offload(model_path, engine=engine),
                mtp_layers=_role_mtp_layers(
                    WorkerRole.CHAT, model_path, engine=engine, slots=slots
                ),
                role=WorkerRole.CHAT,
            )
        )
    except (ProviderError, OSError):
        return None
    return estimate if estimate.size_known else None


def _chat_host_estimate(model_path: Path, ctx: int, slots: int, engine: EngineAdapter) -> int:
    """Host bytes gguf-parser expects chat to hold at its configured offload; 0 when unsized."""
    estimate = _chat_estimate(model_path, ctx, slots, engine)
    if estimate is None or not estimate.host_bytes:
        return 0
    # The engine reports the bytes it reads from disk as host memory.
    return estimate.host_bytes + _disk_tensors(model_path, engine=engine).nbytes


@dataclass(frozen=True)
class _CardFit:
    """What a usable share below the default does to a chat launch on one card."""

    keeps_every_layer: bool = False
    share_bound: bool = False
    """The default share would keep every layer on the card, and this one does not."""
    free_read_bytes: int = 0
    """The free memory of the card that this judgement read; 0 with no check."""


def _running_chat_card_free(model: str) -> dict[str, int]:
    """The free memory that the launch of each running chat of *model* read, by card."""
    # circular: swap_manager -> planning via log_role_launches
    from lilbee.providers.fleet.swap_manager import live_records

    dirs = (machine_engine_dir(), private_engine_dir(active_config().data_root))
    found: dict[str, int] = {}
    for state in live_records(dirs):
        for launch in decoded_launches(state) or ():
            chat = launch.role is WorkerRole.CHAT and launch.model == model
            if chat and launch.card_free_bytes:
                for card in launch.est_vram_by_device:
                    found.setdefault(card, launch.card_free_bytes)
    return found


def _with_recorded_free(
    cards: tuple[FleetDevice, ...], recorded_free: Mapping[str, int]
) -> tuple[FleetDevice, ...]:
    """*cards* with the free memory that *recorded_free* holds for them, by card label.

    A running chat is already missing from a later reading of its card, so the reading
    of its own launch stands in: the launch and the view size and judge the same card.
    """
    return tuple(
        replace(card, free_bytes=recorded_free.get(device_label(card), card.free_bytes))
        for card in cards
    )


def _chat_card_fit(
    request: LaunchRequest,
    chosen: tuple[FleetDevice, ...],
    reserved: Mapping[int, int],
    reserved_after: Mapping[int, int],
    *,
    ctx: int,
    engine: EngineAdapter,
) -> _CardFit:
    """Whether the launch window of *request* keeps every layer on its one card.

    Empty at the default share and above, on several cards, and with no fit target.
    """
    if not usable_share_bounds_fit() or len(request.fit_target_mib) != 1:
        return _CardFit()
    estimate = _chat_estimate(
        request.model_path,
        ctx,
        request.slots,
        engine,
        mmproj_path=request.mmproj,
        ubatch_size=request.ubatch_size,
    )
    if estimate is None:
        return _CardFit()
    ((device,), (target,)) = chosen, request.fit_target_mib
    later = reserved_after.get(device.index, 0)
    # The engine's free memory already excludes the roles that load before chat.
    free = device.free_bytes - max(0, reserved.get(device.index, 0) - later)
    keeps = estimate.device_bytes <= free - target * MIB
    at_default = free - fit_target_mib(0, later) * MIB
    share_bound = not keeps and estimate.device_bytes <= at_default
    return _CardFit(keeps, share_bound, device.free_bytes)


def _as_launched(placement: Placement, drafts: Sequence[_LaunchDraft]) -> Placement:
    """*placement* with its tight roles judged at the window each one launches with."""
    fits = {d.launch.role for d in drafts if d.card_fit.keeps_every_layer}
    tight = {role: short for role, short in placement.tight_roles.items() if role not in fits}
    bound = placement.share_bound | {d.launch.role for d in drafts if d.card_fit.share_bound}
    return replace(placement, tight_roles=tight, share_bound=bound & tight.keys())


def _disk_tensors(model_path: Path, *, engine: EngineAdapter) -> DiskTensors:
    """The weights of *model_path* the engine leaves on disk on this host."""
    binary = _engine_binary(engine)
    if binary is None:
        return NO_DISK_TENSORS
    probe = _current_plan_probe(engine)
    devices = list(probe.devices) if probe is not None else _live_sizing_devices(engine)
    return engine.disk_tensors(model_path, binary, devices)


def _declared_reserve(engine: EngineAdapter, request: MemoryRequest, *, unified: bool) -> int:
    """The bytes a fixed-reserve engine declares for one instance, else 0.

    A self-check launch is not placed, so a sized engine owes it no charge. A
    fixed-reserve engine declares its figure whatever the placement.
    """
    if engine.memory_kind is not MemoryKind.FIXED_RESERVE:
        return 0
    try:
        estimate = engine.estimate_memory(request)
    except (ProviderError, OSError):
        return 0
    return estimate.footprint(unified=unified)


def _role_ctx(
    role: WorkerRole,
    model_path: Path,
    meta: dict[str, str] | None,
    device: FleetDevice | None = None,
    *,
    engine: EngineAdapter,
) -> int:
    """Per-slot context for a role, derived as the in-process loader does.

    Embed/rerank use the embedding model's training context; vision uses the
    vision loader's training-context picker; chat honors ``cfg.num_ctx`` then
    falls back to the single-GPU dynamic chat-ctx picker, sized against *device*
    once placement has chosen one. A tensor-split chat is sized against its
    per-card budget instead (see :func:`fit_split_ctx`).
    """
    if role is not WorkerRole.CHAT:
        return _aux_role_ctx(role, model_path, meta)
    if active_config().num_ctx is not None:
        return _served_pinned_ctx(model_path, meta)
    return engine_params.resolve_chat_ctx(
        model_path, meta, engine=engine, available_bytes=plan_sizing_budget(engine, device)
    )


def _placed_role_ctx(
    plan: InstancePlan,
    model_path: Path,
    meta: dict[str, str] | None,
    device: FleetDevice | None,
    *,
    engine: EngineAdapter,
) -> int:
    """Per-slot context of a placed role, within the cap the engine sets for its target.

    A chat on the cpu target reads system memory.
    """
    pinned_ctx = active_config().num_ctx
    if plan.target is RoleTarget.CPU and plan.role is WorkerRole.CHAT and pinned_ctx is None:
        ctx = engine_params.resolve_chat_ctx(
            model_path, meta, engine=engine, available_bytes=_cpu_sizing_budget()
        )
    else:
        ctx = _role_ctx(plan.role, model_path, meta, device, engine=engine)
    cap = engine.ctx_cap(plan.target)
    return ctx if cap is None else min(ctx, cap)


def _cpu_sizing_budget() -> int:
    """System memory for a role on the cpu target; 0 when it cannot be read."""
    try:
        return total_system_memory()
    except RuntimeError:
        return 0


def _aux_role_ctx(role: WorkerRole, model_path: Path, meta: dict[str, str] | None) -> int:
    """Per-slot context for an embed, rerank or vision role, which no engine sizes."""
    if role is WorkerRole.EMBED:
        return engine_params.resolve_embed_ctx(meta, model_path)
    if role is WorkerRole.RERANK:
        if _rerank_mode_for(meta) is RerankMode.LLM:
            return engine_params.resolve_llm_rerank_ctx(meta, model_path)
        return engine_params.resolve_embed_ctx(meta, model_path)
    return engine_params.resolve_vision_ctx(model_path)


def _pinned_chat_ctx(model_path: Path, meta: dict[str, str] | None) -> int:
    """``cfg.num_ctx``, clamped to what the model was trained for.

    Every unpinned resolver already clamps, and both docstrings here claimed the
    pin did too. It did not, so a pin past the trained window was passed straight
    to the engine, which clamps it silently and serves a different number than
    every budget was sized for.

    Only against a window that is actually known. A GGUF whose header cannot be
    read falls back to a default that is a guess, and contradicting an explicit
    pin with a guess would break the hosts where the header is the thing that is
    broken.
    """
    pinned = active_config().num_ctx
    assert pinned is not None  # noqa: S101 - callers check; this documents the contract
    ceiling = _known_chat_ceiling(model_path, meta)
    if ceiling is None or pinned <= ceiling:
        return pinned
    return ceiling


class _LaunchWarning(StrEnum):
    """The launch warnings that print once per plan."""

    PINNED_WINDOW = "pinned_window"
    NETWORK_FS = "network_fs"
    PCIE_SPLIT = "pcie_split"
    NO_PROMPT_CACHE = "no_prompt_cache"
    NO_NGRAM_SPECULATION = "no_ngram_speculation"
    MTP_OVER_NGRAM = "mtp_over_ngram"
    SPECULATION_SLOT_LIMIT = "speculation_slot_limit"


_WarningKey: TypeAlias = tuple[object, ...]
_warned_in_plan: contextvars.ContextVar[set[_WarningKey] | None] = contextvars.ContextVar(
    "lilbee_warned_in_plan", default=None
)


@contextmanager
def _one_warning_per_plan() -> Iterator[None]:
    """Open a plan's warning scope; a nested one keeps the outer scope's record."""
    if _warned_in_plan.get() is not None:
        yield
        return
    token = _warned_in_plan.set(set())
    try:
        yield
    finally:
        _warned_in_plan.reset(token)


def _first_warning(*key: object) -> bool:
    """Whether the plan has not yet warned for this key; outside a plan every call is first."""
    warned = _warned_in_plan.get()
    if warned is None:
        return True
    if key in warned:
        return False
    warned.add(key)
    return True


def _served_pinned_ctx(model_path: Path, meta: dict[str, str] | None) -> int:
    """:func:`_pinned_chat_ctx`, warning once per plan when the pin is past the trained window."""
    served = _pinned_chat_ctx(model_path, meta)
    pinned = active_config().num_ctx
    if served != pinned and _first_warning(
        _LaunchWarning.PINNED_WINDOW, model_path.name, pinned, served
    ):
        log.warning(
            "num_ctx is set to %d but %s was trained for %d, so %d is what will be served. "
            "Lower num_ctx to stop planning against a window this model does not have.",
            pinned,
            model_path.name,
            served,
            served,
        )
    return served


def _known_chat_ceiling(model_path: Path, meta: dict[str, str] | None) -> int | None:
    """The largest chat window this model is known to support, or ``None``.

    ``None`` when the GGUF header gave no usable context length and the user set
    no ``cfg.num_ctx_max``: there is then no measured ceiling, only a default.
    """
    trained = _trained_chat_window(model_path, meta)
    ceiling = active_config().num_ctx_max
    known = [value for value in (trained, ceiling) if value is not None and value > 0]
    return min(known) if known else None


def _trained_chat_window(model_path: Path, meta: dict[str, str] | None) -> int | None:
    """The context length the GGUF header says the model was trained for, or ``None``."""
    sentinel = -1
    trained = train_ctx_from_meta(meta, fallback=sentinel, model_path=model_path)
    return trained if trained > 0 else None


def _rerank_mode_for(meta: dict[str, str] | None) -> RerankMode:
    """Resolve the RERANK serving mode from cfg + the reranker GGUF arch."""
    arch = meta.get("architecture") if meta else None
    return resolve_rerank_mode(active_config().reranker_type, arch)


def _role_rerank_mode(role: WorkerRole, meta: dict[str, str] | None) -> RerankMode | None:
    """The RERANK serving mode for *role*, or ``None`` for every other role."""
    return _rerank_mode_for(meta) if role is WorkerRole.RERANK else None


def _pooled_batch_size(role: WorkerRole, rerank_mode: RerankMode | None, ctx: int) -> int | None:
    """The ``--batch-size``/``--ubatch-size`` the launch raises for pooled
    embed/cross-encoder rerank (the full context), or ``None`` for other roles."""
    if role in _EMBED_ROLES and rerank_mode is not RerankMode.LLM:
        return ctx
    return None


def _role_ubatch(role: WorkerRole, *, gpu_layers: int, one_pool: bool) -> int | None:
    """The ``--ubatch-size`` the launch raises for chat on a discrete card, else ``None``."""
    if role is not WorkerRole.CHAT:
        return None
    return chat_ubatch_size(gpu_layers=gpu_layers, one_pool=one_pool)


def _role_gpu_layers(role: WorkerRole) -> int:
    """GPU-layer offload: chat honors ``cfg.n_gpu_layers``, others offload all layers."""

    return engine_params.resolve_n_gpu_layers(embedding=role in _ALL_LAYER_ROLES)


def _flash_enabled() -> bool:
    """Flash attention is on unless ``cfg.flash_attention`` is explicitly ``False``."""
    return active_config().flash_attention is not False


def probed_devices(engine: EngineAdapter) -> tuple[FleetDevice, ...]:
    """Devices the engine enumerated, empty when they could not be read.

    Prefers the plan snapshot so a whole planning pass answers consistently, and
    falls back to the short-TTL read cache rather than a fresh probe.
    """
    probe = _current_plan_probe(engine)
    if probe is not None:
        return probe.devices
    try:
        return tuple(_read_device_cache.get(engine.binary(), engine).devices)
    except (ProviderError, OSError):
        return ()


def known_devices() -> tuple[FleetDevice, ...]:
    """Devices an earlier read or the fleet plan listed; never probes and never waits."""
    last = _read_device_cache.last_devices()
    return _plan_probe_store.any_devices() if last is None else last


def engine_backend(engine: EngineAdapter) -> EngineBackend:
    """The backend the engine selected, UNKNOWN when it could not be asked.

    Prefers the plan snapshot so a whole planning pass answers consistently, and
    reads it exactly as :func:`probed_devices` does, through the restating reader:
    a snapshot taken against another engine binary re-probes here too, so the
    answer does not depend on which reader a caller happens to reach first.

    The placement route reports the backend of the reading its device list came
    from instead (:func:`resolve_placement_plan`), so one payload never pairs a
    live device list with a snapshot's backend.
    """
    probe = _current_plan_probe(engine)
    if probe is not None:
        return probe.backend
    try:
        return _read_device_cache.get(engine.binary(), engine).backend
    except (ProviderError, OSError):
        return EngineBackend.UNKNOWN


def _weights_on_cpu(engine: EngineAdapter, gpu_layers: int) -> bool:
    """Whether shared-pool weights are charged as a CPU load.

    True with no layer on a card, with no card, and on OpenVINO, whose shared-memory GPU
    has no measured figure of its own.
    """
    return gpu_layers == 0 or engine_backend(engine) in _CPU_CHARGED_BACKENDS


def _fleet_backend(engine: EngineAdapter) -> str | None:
    """The engine backend this host plans onto, or ``None`` when unknown."""
    return next((device.backend for device in probed_devices(engine)), None)


def _flash_attention_is_trusted(engine: EngineAdapter) -> bool:
    """Whether to ask for flash attention outright rather than let the engine decide.

    Unknown backends answer yes, which keeps every host that works today on the
    argv it has now; only the backends known to lag get the engine's own auto.
    """
    backend = _fleet_backend(engine)
    return backend is None or backend in _TRUSTED_FLASH_BACKENDS


def flash_attn_flag(engine: EngineAdapter) -> str:
    """``--flash-attn`` argv value for chat and vision."""
    if not _flash_enabled():
        return _FLASH_OFF
    return _FLASH_ON if _flash_attention_is_trusted(engine) else _FLASH_AUTO


def _role_launches_with_flash(
    role: WorkerRole, rerank_mode: RerankMode | None = None, *, engine: EngineAdapter
) -> bool:
    """Whether the launch asks the engine for flash attention on *role*.

    The one place that answers this. The registry marks RERANK as a non-flash
    role because a cross-encoder pools in one batch, but an LLM reranker is
    generative and launches exactly like chat, so the mode decides there.
    """
    if role is WorkerRole.RERANK:
        return rerank_mode is RerankMode.LLM
    return role in _FLASH_ROLES


def _role_flash(
    role: WorkerRole,
    rerank_mode: RerankMode | None = None,
    *,
    engine: EngineAdapter,
    on_cpu: bool = False,
) -> bool:
    """Whether the estimate may assume flash attention for *role*.

    A definite ``on``, or ``auto`` for a role whose weights load on the CPU, where
    the engine resolves ``auto`` to ``on``. Elsewhere ``auto`` stays unassumed.
    """
    if not _role_launches_with_flash(role, rerank_mode, engine=engine):
        return False
    flag = flash_attn_flag(engine)
    return flag == _FLASH_ON or (on_cpu and flag == _FLASH_AUTO)


def _role_kv_cache_type(role: WorkerRole, *, engine: EngineAdapter) -> KvCacheType:
    """The one KV cache type *role* launches with, for both K and V.

    Chat carries ``cfg.kv_cache_type`` only under flash attention ``on``; every
    other role, and chat under ``auto`` or ``off``, is f16. llama-server refuses
    K != V on MLA models, forces flash attention on for a quantized V under
    ``auto``, and refuses a quantized V under ``off``.
    """
    if role is WorkerRole.CHAT and flash_attn_flag(engine) == _FLASH_ON:
        return active_config().kv_cache_type
    return KvCacheType.F16


def mtp_layer_count(meta: dict[str, str] | None) -> int:
    """The multi-token-prediction layers a chat file carries; 0 for none or an unreadable count."""
    raw = (meta or {}).get("nextn_predict_layers", "")
    return int(raw) if raw.isdecimal() else 0


def _slot_limited(engine: EngineAdapter, slots: int) -> bool:
    """Whether *engine* drafts nothing at *slots* parallel slots."""
    return engine.max_spec_slots is not None and slots > engine.max_spec_slots


def _chosen_speculation(
    role: WorkerRole, model_path: Path, engine: EngineAdapter
) -> SpecType | None:
    """The speculation type that config and the file ask for: MTP over n-gram, else none."""
    if role is not WorkerRole.CHAT or not engine.spec_values:
        return None
    wanted: list[SpecType] = []
    if active_config().mtp_speculation and mtp_layer_count(engine.model_meta(model_path)) > 0:
        wanted.append(SpecType.DRAFT_MTP)
    if active_config().ngram_speculation:
        wanted.append(SpecType.NGRAM_SIMPLE)
    return next((kind for kind in wanted if kind in engine.spec_values), None)


def _speculation_at(
    role: WorkerRole, model_path: Path, engine: EngineAdapter, *, slots: int
) -> SpecType | None:
    """The type a launch of *slots* slots sends: the chosen one, none above the engine's limit."""
    if _slot_limited(engine, slots):
        return None
    return _chosen_speculation(role, model_path, engine)


def _chat_speculation(
    role: WorkerRole, model_path: Path, engine: EngineAdapter, *, slots: int
) -> SpecType | None:
    """:func:`_speculation_at`, logging once per plan a setting the choice leaves unused."""
    chosen = _speculation_at(role, model_path, engine, slots=slots)
    if role is not WorkerRole.CHAT:
        return chosen
    if chosen is None and _chosen_speculation(role, model_path, engine) is not None:
        if _first_warning(_LaunchWarning.SPECULATION_SLOT_LIMIT, engine.name, slots):
            log.warning(
                "%s drafts with %s server slot at most, and this launch has %d, "
                "so it starts without speculation.",
                engine.name,
                engine.max_spec_slots,
                slots,
            )
        return None
    if not active_config().ngram_speculation:
        return chosen
    if chosen is SpecType.DRAFT_MTP and _first_warning(_LaunchWarning.MTP_OVER_NGRAM, model_path):
        log.warning(
            "ngram_speculation is on, and chat model %s carries MTP layers, "
            "so MTP drafting is used instead.",
            model_path.name,
        )
    if chosen is None and _first_warning(_LaunchWarning.NO_NGRAM_SPECULATION, engine.name):
        log.warning(
            "ngram_speculation is on, and engine %s has no n-gram speculation, so it is not used.",
            engine.name,
        )
    return chosen


def _role_mtp_layers(
    role: WorkerRole, model_path: Path, *, engine: EngineAdapter, slots: int
) -> int:
    """The MTP layers a launch of *role* at *slots* slots drafts with."""
    if _speculation_at(role, model_path, engine, slots=slots) is SpecType.DRAFT_MTP:
        return mtp_layer_count(engine.model_meta(model_path))
    return 0


def launch_settings(
    role: WorkerRole,
    rerank_mode: RerankMode | None,
    meta: dict[str, str] | None,
    model_path: Path,
    *,
    engine: EngineAdapter,
) -> str:
    """The settings a launch of *role* bakes in, as the text two processes compare.

    Only what this role's launch asks for, resolved from config and the model's
    metadata, never from a device probe, and never from the slot count. The text
    records the request: chat names the speculation type that config and the file ask
    for, and carries
    ``kv_cache_type`` whenever flash attention is not switched off, because whether
    the argv applies it depends on the probed backend. A cache type change under
    flash ``auto`` can restart a worker whose argv stays the same.
    Chat and vision ctx sizing is not here
    (see contract.chat_ctx_covers). The bind matches (role, model) pairs, so the
    text holds the file the reference resolves to: one reference can name two files.
    """
    placement_json = active_config().placement
    spec = PlacementSpec.from_json(placement_json) if placement_json else None
    with_flash = _role_launches_with_flash(role, rerank_mode, engine=engine)
    flash = _flash_enabled() if with_flash else None
    values: dict[str, object] = {
        "gpu_devices": active_config().gpu_devices,
        "placement": spec.roles.get(role) if spec else None,
        "n_gpu_layers": _role_gpu_layers(role),
        "cpu_moe": expert_offload_all(meta),
        "n_cpu_moe": expert_offload_layers(meta),
        "flash_attention": flash,
        "kv_cache_type": (
            active_config().kv_cache_type if role is WorkerRole.CHAT and flash else None
        ),
        "rerank_mode": rerank_mode,
        "embed_window": _aux_role_ctx(role, model_path, meta) if role in _EMBED_ROLES else None,
        "model_file": model_path.resolve(),
    }
    speculation = _chosen_speculation(role, model_path, engine)
    if speculation is not None:
        values["speculation"] = speculation
    if role is WorkerRole.RERANK:
        # A record from before the pair layout was recorded serves no pair, so it must not bind.
        values["rerank_pair"] = _rerank_pair(role, rerank_mode, meta)
    return ";".join(f"{key}={value}" for key, value in values.items())


def _rerank_pair(
    role: WorkerRole, rerank_mode: RerankMode | None, meta: dict[str, str] | None
) -> RerankPair | None:
    """The pair layout a cross-encoder RERANK launch reads, from its GGUF; None for the rest."""
    if role is not WorkerRole.RERANK or rerank_mode is RerankMode.LLM:
        return None
    return rerank_pair_from_meta(meta)


def _replica_count(role: WorkerRole, device_count: int) -> int:
    """Requested data-parallel instances for *role* via the shared resolver."""
    return resolve_replica_count(role, device_count)


def chat_cache_type_flag(engine: EngineAdapter) -> str | None:
    """``--cache-type-k`` and ``--cache-type-v`` for chat; ``None`` leaves the f16 default."""
    kind = _role_kv_cache_type(WorkerRole.CHAT, engine=engine)
    return None if kind is KvCacheType.F16 else kind.value


# Roles whose server loads the model's vision projector when it has one.
_PROJECTOR_ROLES = frozenset({WorkerRole.VISION, WorkerRole.CHAT})


def vision_mmproj(model_ref: str) -> Path | None:
    """Resolve a vision model's mmproj sidecar, or ``None`` if absent or a model folder."""
    from lilbee.providers.base import ProviderError
    from lilbee.providers.gguf_meta import find_mmproj_for_model, needs_sidecar_projector

    try:
        path = engine_params.resolve_model_path(model_ref)
        return find_mmproj_for_model(path) if needs_sidecar_projector(path) else None
    except (ProviderError, OSError, ValueError, KeyError):
        return None


def chat_mmproj(model_ref: str) -> Path | None:
    """The projector a chat model owns, or ``None``.

    A projector belongs to a chat model when the pull put it in the same
    repository folder of the model cache. A directory of loose files is not
    searched: a text model beside the projector of another model would launch
    with a projector the engine cannot load. The vision role keeps its own
    lookup, because the user chose that model for its projector.
    """
    from lilbee.providers.base import ProviderError
    from lilbee.providers.gguf_meta import find_repo_mmproj

    try:
        return find_repo_mmproj(engine_params.resolve_model_path(model_ref))
    except (ProviderError, OSError, ValueError, KeyError):
        return None


def _role_mmproj(role: WorkerRole, model_ref: str) -> Path | None:
    """The projector *role* launches *model_ref* with; only chat and vision take one."""
    if role is WorkerRole.VISION:
        return vision_mmproj(model_ref)
    if role is WorkerRole.CHAT:
        return chat_mmproj(model_ref)
    return None


def _vision_ref_needs_projector(model_ref: str) -> bool:
    """True unless *model_ref* resolves to a model folder; an unresolved ref stays refused."""
    from lilbee.providers.base import ProviderError
    from lilbee.providers.gguf_meta import needs_sidecar_projector

    try:
        return needs_sidecar_projector(engine_params.resolve_model_path(model_ref))
    except (ProviderError, OSError, ValueError, KeyError):
        return True


def _text_only_vision_reason(role: WorkerRole, model_ref: str) -> str | None:
    """Why a text-only model folder cannot serve the vision role, else ``None``."""
    if role is not WorkerRole.VISION:
        return None
    try:
        path = engine_params.resolve_model_path(model_ref)
    except (ProviderError, OSError, ValueError, KeyError):
        return None
    if needs_sidecar_projector(path) or declares_vision_config(path):
        return None
    return (
        f"The vision model {model_ref} is a text-only model: its config.json has no "
        "vision_config section. Choose a vision model for the vision role."
    )


def _estimate_role(
    role: WorkerRole,
    model_ref: str,
    *,
    engine: EngineAdapter,
    slots: int | None = None,
    unified_budget: int | None = None,
    chat_reservation: int = 0,
    device_count: int = 0,
    gpu_layers: int | None = None,
) -> ModelPlacementInput:
    """Estimate one role-model's footprint via gguf-parser (+ mmproj for vision).

    ``slots`` defaults to the role's resolved batching slots (chat and vision are
    memory-aware); ``chat_reservation`` shrinks chat to leave room for the search
    roles; ``device_count`` resolves an auto (0) replica knob to one per GPU.
    One pool (no discrete GPU, or no layer on one) charges the unified footprint plus
    the weights it backs; a card charges its VRAM figure.
    """
    path = engine_params.resolve_model_path(model_ref)
    mmproj = _role_mmproj(role, model_ref)
    meta = role_meta(engine, role, path)
    # Size the single-instance footprint against the placement reserve (a usable
    # KV floor for chat), so a model that fits weights-only on one card but not
    # weights + a usable context falls through to a tensor-split instead of being
    # single-carded into a tiny n_ctx. Non-chat roles keep their launch ctx.
    ctx = _placement_estimate_ctx(role, path, meta, engine=engine)
    rerank_mode = _role_rerank_mode(role, meta)
    if slots is None:
        slots = _slots_for(
            role,
            path,
            ctx,
            engine=engine,
            mmproj_path=mmproj,
            unified_budget=unified_budget,
            chat_reservation=chat_reservation,
            rerank_mode=rerank_mode,
            cpu_target=gpu_layers == 0,
        )
    layers = _role_gpu_layers(role) if gpu_layers is None else gpu_layers
    one_pool = unified_budget is not None or gpu_layers == 0
    on_cpu = one_pool and _weights_on_cpu(engine, layers)
    est = engine.estimate_memory(
        MemoryRequest(
            model_path=path,
            ctx=ctx,
            slots=slots,
            gpu_layers=layers,
            flash_attn=_role_flash(role, rerank_mode, engine=engine, on_cpu=on_cpu),
            kv_cache_type=_role_kv_cache_type(role, engine=engine),
            mmproj_path=mmproj,
            batch_size=_pooled_batch_size(role, rerank_mode, ctx),
            ubatch_size=_role_ubatch(role, gpu_layers=layers, one_pool=one_pool),
            expert_offload=_role_expert_offload(path, engine=engine),
            disk_tensors=_disk_tensors(path, engine=engine),
            mtp_layers=_role_mtp_layers(role, path, engine=engine, slots=slots),
            on_cpu=on_cpu,
            role=role,
        )
    )
    fp = est.resident_footprint(unified=one_pool)
    sized_card_chat = role is WorkerRole.CHAT and not one_pool and est.kind is MemoryKind.SIZED
    engine_fits = sized_card_chat and _engine_fits_chat_offload(
        path, _engine_binary(engine), engine
    )
    if sized_card_chat and not engine_fits:
        fp = _chat_serve_budget_footprint(fp)
    return ModelPlacementInput(
        role=role,
        est_vram_bytes=fp,
        replicas=_replica_count(role, device_count),
        est_ram_bytes=est.host_bytes,
        kind=est.kind,
        size_known=est.size_known,
        equal_split_only=_equal_split_only(engine),
        engine_fits=engine_fits,
    )


def _equal_split_only(engine: EngineAdapter) -> bool:
    """Whether *engine* launches a tensor split only as an equal share on each card."""
    return isinstance(engine, SplitChecked) and engine.equal_split_only


def _chat_serve_budget_footprint(footprint: int) -> int:
    """Charge a chat instance against the serve budget, not the placement headroom.

    The planner fits instances within ``cfg.usable_vram_fraction`` of a card, but a
    single-card chat then sizes its KV cache against the smaller
    ``cfg.gpu_memory_fraction`` budget (``resolve_chat_ctx``). A model that fills a
    card at 0.9 leaves no room for KV at 0.75 and collapses to a few hundred tokens,
    so scale its placement footprint by the budget ratio: it then needs a
    tensor-split (pooling VRAM across cards) whenever single-carding it would starve
    its context. Small models are unaffected -- they fit the serve budget with KV
    room to spare. A chat the engine's own fit places is charged the bytes it
    places and skips this scale.
    """
    # Never below 1.0. The ratio only compensates while the serve budget is the
    # smaller of the two; a gpu_memory_fraction raised past the usable fraction
    # inverts it, and the same line that exists to charge chat more starts
    # charging it less than the model takes.
    return int(footprint * max(1.0, usable_vram_fraction() / active_config().gpu_memory_fraction))


def pinned_or_target_chat_ctx() -> int:
    """The chat window a plan is built for: the ``num_ctx`` pin, else ``chat_n_ctx_target``."""
    current = active_config()
    return current.num_ctx if current.num_ctx is not None else current.chat_n_ctx_target


def configured_chat_ctx() -> int:
    """The chat window the settings ask for: the ``num_ctx`` pin, else the target above a floor."""
    current = active_config()
    if current.num_ctx is not None:
        return current.num_ctx
    return max(current.chat_n_ctx_target, _MIN_USABLE_CHAT_CTX)


def _placement_estimate_ctx(
    role: WorkerRole, model_path: Path, meta: dict[str, str] | None, *, engine: EngineAdapter
) -> int:
    """Per-slot context the placement estimate sizes a role against.

    A fixed-reserve chat engine is charged the context its launch serves. A sized
    chat engine reserves KV for a usable floor (``_MIN_USABLE_CHAT_CTX``, or the
    user's ``cfg.num_ctx`` pin), capped by the model's trained ceiling -- not the
    single-GPU dynamic ctx (which shrinks to fit one card and then confirms a
    single-card placement) nor the full trained ceiling (which over-reserves). A
    model that cannot hold weights + this floor on one card is tensor-split.
    """
    if role is not WorkerRole.CHAT:
        return apply_ctx_downshift(role, _aux_role_ctx(role, model_path, meta))
    if active_config().num_ctx is None and engine.memory_kind is not MemoryKind.FIXED_RESERVE:
        ctx = min(engine_params.chat_ctx_ceiling(meta, model_path), configured_chat_ctx())
    else:
        ctx = planned_chat_ctx(model_path, meta, engine=engine)
    return apply_ctx_downshift(role, with_chat_ctx_cap(ctx, engine))


def chat_ctx_cap(engine: EngineAdapter) -> int | None:
    """The cap the engine puts on the chat window, on the target the placement gives the chat."""
    placement_json = active_config().placement
    spec = PlacementSpec.from_json(placement_json) if placement_json else None
    entry = None if spec is None else spec.roles.get(WorkerRole.CHAT)
    if entry is None or entry.target is RoleTarget.AUTO:
        return engine.ctx_cap(RoleTarget.GPU)
    return engine.ctx_cap(entry.device_target)


def with_chat_ctx_cap(ctx: int, engine: EngineAdapter) -> int:
    """*ctx* within the engine's own cap on the chat window."""
    cap = chat_ctx_cap(engine)
    return ctx if cap is None else min(ctx, cap)


def planned_chat_ctx(
    model_path: Path, meta: dict[str, str] | None, *, engine: EngineAdapter
) -> int:
    """The per-slot chat context of a launch: the pin, else the target within the ceiling."""
    if active_config().num_ctx is not None:
        ctx = _pinned_chat_ctx(model_path, meta)
    else:
        ctx = engine_params.chat_ctx_bound(meta, model_path)
    return with_chat_ctx_cap(ctx, engine)


def _placement_estimate_slots(
    role: WorkerRole,
    meta: dict[str, str] | None,
    *,
    model_path: Path | None,
    ctx: int,
    mmproj_path: Path | None,
    engine: EngineAdapter,
    device: FleetDevice | None = None,
) -> int:
    """The slot count the placement estimate reserves KV for.

    A tensor-split chat reserves one full-context sequence here: a conservative
    floor for the card-count decision. The launch then fills the placed cards'
    real headroom with as many full-context slots as fit (``_resolve_split_chat_slots``),
    never exceeding what those cards hold, so a larger launch count can't OOM.
    Vision and an LLM reranker reserve the count the launch starts, from the same fit;
    a model that cannot be read runs one slot. *device* is the card a single-card
    placement lands on, the one its launch sizes against.
    """
    if role is WorkerRole.CHAT:
        return _SPLIT_CHAT_SLOTS
    if role is WorkerRole.VISION:
        if model_path is None:
            return 1
        return _resolve_vision_slots(
            model_path, ctx, engine=engine, mmproj_path=mmproj_path, device=device
        )
    if role is WorkerRole.RERANK and _rerank_mode_for(meta) is RerankMode.LLM:
        if model_path is None:
            return 1
        return _resolve_llm_rerank_slots(model_path, ctx, engine=engine, device=device)
    return _AUX_SLOTS


def _peak_estimator(
    model_refs: dict[WorkerRole, str],
    engines: Mapping[WorkerRole, EngineAdapter],
    devices: Sequence[FleetDevice] = (),
) -> PeakEstimator:
    """Per-device VRAM-vector estimator for the planner, bound to the configured models.

    Estimates each role at its launch ceiling (ctx x slots) with the candidate
    tensor-split ratio, so the planner reserves enough cards for the busiest one.
    A role placed on one card of *devices* is sized against that card, as its launch is.
    """
    by_index = {d.index: d for d in devices}

    def estimate_peak(
        role: WorkerRole, ratio: tuple[int, ...], cards: tuple[int, ...]
    ) -> tuple[int, ...]:
        engine = engines[role]
        path = engine_params.resolve_model_path(model_refs[role])
        if isinstance(engine, SplitChecked):
            engine.check_split(path, ratio)
        meta = role_meta(engine, role, path)
        mmproj = _role_mmproj(role, model_refs[role])
        ctx = _placement_estimate_ctx(role, path, meta, engine=engine)
        slots = _placement_estimate_slots(
            role,
            meta,
            model_path=path,
            ctx=ctx,
            mmproj_path=mmproj,
            engine=engine,
            device=by_index.get(cards[0]) if len(cards) == 1 else None,
        )
        rerank_mode = _role_rerank_mode(role, meta)
        est = engine.estimate_memory(
            MemoryRequest(
                model_path=path,
                ctx=ctx,
                slots=slots,
                gpu_layers=_role_gpu_layers(role),
                flash_attn=_role_flash(role, rerank_mode, engine=engine),
                kv_cache_type=_role_kv_cache_type(role, engine=engine),
                mmproj_path=mmproj,
                tensor_split=ratio,
                batch_size=_pooled_batch_size(role, rerank_mode, ctx),
                ubatch_size=_role_ubatch(role, gpu_layers=_role_gpu_layers(role), one_pool=False),
                expert_offload=_role_expert_offload(path, engine=engine),
                disk_tensors=_disk_tensors(path, engine=engine),
                mtp_layers=_role_mtp_layers(role, path, engine=engine, slots=slots),
                role=role,
            )
        )
        if len(ratio) == 1 and not est.per_device and est.device_bytes > 0:
            return (est.device_bytes,)
        return est.per_device

    return estimate_peak


def _chat_split_ctx_objective(
    model_refs: dict[WorkerRole, str], engines: Mapping[WorkerRole, EngineAdapter]
) -> tuple[SplitCtxFitter | None, int]:
    """The chat split's context fitter and target, or ``(None, 0)`` with no chat model.

    The fitter sizes a candidate shard's served context exactly as the launch does
    (:func:`fit_split_ctx`), so the planner widens chat onto idle cards only when a
    tighter shard would starve KV below the target. See docs/internals/engine.md.
    """
    if WorkerRole.CHAT not in model_refs:
        return None, 0
    engine = engines[WorkerRole.CHAT]
    path = engine_params.resolve_model_path(model_refs[WorkerRole.CHAT])
    meta = role_meta(engine, WorkerRole.CHAT, path)
    target = _placement_estimate_ctx(WorkerRole.CHAT, path, meta, engine=engine)

    def fit(ratio: tuple[int, ...], per_device_budget_bytes: Sequence[int]) -> int:
        return fleet_ctx.fit_split_ctx(
            path,
            engine=engine,
            meta=meta,
            slots=_SPLIT_CHAT_SLOTS,
            ratio=ratio,
            per_device_budget_bytes=per_device_budget_bytes,
            gpu_layers=_role_gpu_layers(WorkerRole.CHAT),
            flash_attn=_role_flash(WorkerRole.CHAT, engine=engine),
            kv_cache_type=_role_kv_cache_type(WorkerRole.CHAT, engine=engine),
            ctx_ceiling=target,
            expert_offload=_role_expert_offload(path, engine=engine),
            disk_tensors=_disk_tensors(path, engine=engine),
            mtp_layers=_role_mtp_layers(
                WorkerRole.CHAT, path, engine=engine, slots=_SPLIT_CHAT_SLOTS
            ),
        )

    return fit, target


def _search_reservation(inputs: dict[WorkerRole, ModelPlacementInput]) -> int:
    """Total footprint of the placed search roles (all replicas), held back ahead
    of chat."""
    return sum(
        inputs[role].est_vram_bytes * inputs[role].replicas
        for role in _EMBED_ROLES
        if role in inputs
    )


def _role_weights_bytes(role: WorkerRole, ref: str) -> int:
    """The model's weight bytes on disk (plus the mmproj for vision): a
    ground-truth lower bound on residency. 0 when the file cannot be resolved."""
    from lilbee.providers.base import ProviderError

    try:
        size = _weights_bytes(engine_params.resolve_model_path(ref))
        if role in _PROJECTOR_ROLES:
            mmproj = _role_mmproj(role, ref)
            if mmproj is not None:
                size += int(mmproj.stat().st_size)
    except (ProviderError, OSError):
        return 0
    return size


def _resident_weights_bytes(role: WorkerRole, ref: str, *, engine: EngineAdapter) -> int:
    """:func:`_role_weights_bytes` less the weights the engine leaves on disk."""
    weights = _role_weights_bytes(role, ref)
    return max(0, weights - _ref_disk_bytes(ref, engine=engine)) if weights else 0


def _ref_disk_bytes(ref: str, *, engine: EngineAdapter) -> int:
    """Bytes of *ref* the engine leaves on disk; 0 when the file cannot be resolved."""
    try:
        path = engine_params.resolve_model_path(ref)
    except (ProviderError, OSError):
        return 0
    return _disk_tensors(path, engine=engine).nbytes


def _expert_count(meta: dict[str, str] | None) -> int:
    """The routed-expert count the GGUF declares, or 0 when it declares none."""
    count = (meta or {}).get("expert_count")
    try:
        return int(count) if count is not None else 0
    except ValueError:
        return 0


def _is_moe(meta: dict[str, str] | None) -> bool:
    """Whether the GGUF declares routed experts, so its experts can be offloaded."""
    return _expert_count(meta) > 0


def expert_offload_all(meta: dict[str, str] | None) -> bool:
    """Whether to keep every layer's experts in system memory; MoE models only."""
    return bool(active_config().cpu_moe) and _is_moe(meta)


def expert_offload_layers(meta: dict[str, str] | None) -> int | None:
    """How many layers' experts to keep in system memory, or None for no split.

    A non-positive ``n_cpu_moe`` offloads nothing (no block has an index below it),
    so it reads as unset.
    """
    layers = active_config().n_cpu_moe
    if layers is None or layers < 1 or not _is_moe(meta):
        return None
    return layers


def _role_expert_offload(model_path: Path, *, engine: EngineAdapter) -> tuple[str, ...]:
    """Expert patterns the launch will offload, for sizing the same way it runs.

    Reads the GGUF (cached) rather than taking metadata as an argument so every
    estimate site charges the same tensors the launch moves off the GPU.
    """
    from lilbee.providers.fleet.adapters import expert_offload_patterns
    from lilbee.providers.gguf_meta import read_expert_tensor_names

    meta = engine.model_meta(model_path)
    cpu_moe = expert_offload_all(meta)
    n_cpu_moe = expert_offload_layers(meta)
    if not cpu_moe and n_cpu_moe is None:
        return ()
    tensors = read_expert_tensor_names(model_path, _expert_count(meta))
    return expert_offload_patterns(tensors, cpu_moe=cpu_moe, n_cpu_moe=n_cpu_moe)


def _expert_offload_configured() -> bool:
    """Whether the user asked for expert offload that would actually take effect.

    A non-positive ``n_cpu_moe`` offloads nothing, so it does not count.
    """
    current = active_config()
    return bool(current.cpu_moe) or (current.n_cpu_moe is not None and current.n_cpu_moe >= 1)


def _weights_exceed_everything(size: int, *, total_vram: int, total_ram: int) -> bool:
    """True when a model's weights fit neither the GPUs nor system memory.

    File size is ground truth, not an estimate, so this bound cannot repeat the
    false-refusal class: no estimator error makes a 40 GiB file fit a 1 GiB box.
    Past both pools there is nowhere for a layer to go and no launch can win, so
    saying so beats a load that thrashes and then dies.
    """
    ceiling = total_vram + total_ram
    return ceiling > 0 and size > ceiling


def _weights_exceed_hardware(size: int, total_vram: int, *, is_moe: bool) -> bool:
    """True when this model cannot be served on this machine at all.

    Exceeding VRAM alone is not that. The engine chooses how many layers fit and
    keeps the rest in system memory, so a model larger than every card is a
    partial offload and lilbee's job is to launch it and say what will happen.
    Refusing there meant the fit never ran and the role was skipped, which left
    the user hand-tuning n_gpu_layers to get back what the engine does by itself.

    What still refuses is a model past VRAM and system memory together, where no
    arrangement of layers exists. A user-set n_gpu_layers or expert offload keeps
    standing the bound down entirely, since the user has said where the weights
    should go.
    """
    if active_config().n_gpu_layers is not None:
        return False
    if is_moe and _expert_offload_configured():
        return False
    return _weights_exceed_everything(
        size, total_vram=total_vram, total_ram=model_cache.total_system_memory()
    )


def largest_file_bytes() -> int | None:
    """The size above which a file is refused unread; None when no size is.

    The bound of a launch for the whole file. Only the header tells which weights an engine
    leaves on disk, so a launch can still serve a file that this bound refuses.
    """
    if active_config().n_gpu_layers is not None or _expert_offload_configured():
        return None
    total = model_cache.get_card_memory(1.0).fleet + model_cache.total_system_memory()
    return total if total > 0 else None


def size_alone_refuses(size: int) -> bool:
    """True when a file of *size* bytes is refused without reading it."""
    limit = largest_file_bytes()
    return limit is not None and size > limit


def _vision_lacks_mmproj(role: WorkerRole, ref: str) -> bool:
    """True for a configured vision model whose mmproj is missing."""
    return (
        role is WorkerRole.VISION
        and _vision_ref_needs_projector(ref)
        and vision_mmproj(ref) is None
    )


def _vision_without_mmproj(role: WorkerRole, ref: str) -> bool:
    """True (with a warning) for a configured vision model whose mmproj is missing.

    The skip would silently disable OCR; the warning names the cause and the fix.
    """
    if not _vision_lacks_mmproj(role, ref):
        return False
    log.warning(
        "Vision model %s has no mmproj (CLIP projector); OCR is disabled. "
        "Re-run 'lilbee model pull %s' to fetch the projector.",
        ref,
        ref,
    )
    return True


def _estimate_or_fallback(
    role: WorkerRole,
    ref: str,
    *,
    engine: EngineAdapter,
    unified_budget: int | None,
    chat_reservation: int,
    device_count: int,
    total_vram: int,
    skipped_not_installed: dict[WorkerRole, str],
    host_committed: int = 0,
) -> ModelPlacementInput | None:
    """Size *role* for placement, degrading rather than refusing.

    A missing model is skipped and recorded; a sizing failure on an installed
    model falls back to the analytic floor; weights alone exceeding the physical
    VRAM refuse with a plain message (ground truth, not an estimate).
    """
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    try:
        estimate = _estimate_role(
            role,
            ref,
            engine=engine,
            unified_budget=unified_budget,
            chat_reservation=chat_reservation,
            device_count=device_count,
        )
    except (ProviderError, OSError) as exc:
        if isinstance(exc, ProviderError) and exc.kind is ProviderErrorKind.NOT_FOUND:
            log.warning("Skipping %s server: model '%s' is not installed.", role.value, ref)
            skipped_not_installed[role] = ref
            return None
        return _sizing_failure_fallback(
            role,
            ref,
            exc,
            device_count=device_count,
            total_vram=total_vram,
            engine=engine,
            host_committed=host_committed,
        )
    return _admit_estimate(
        _floor_implausible_estimate(estimate, role, ref, engine=engine),
        role,
        ref,
        total_vram=total_vram,
        ram_bytes=estimate.est_ram_bytes,
        host_committed=host_committed,
        engine=engine,
    )


def _estimate_cpu_role(
    role: WorkerRole,
    ref: str,
    *,
    engine: EngineAdapter,
    skipped_not_installed: dict[WorkerRole, str],
) -> ModelPlacementInput | None:
    """Size a role that runs on the CPU: nothing on a card, its one pool in system memory.

    The charge is the one-pool charge of :func:`_estimate_role`. A model that is not
    installed is skipped and recorded. A sizing failure on an installed model charges
    the weight bytes, the least the host must hold.
    """
    from lilbee.providers.base import ProviderErrorKind

    try:
        sized = _estimate_role(role, ref, engine=engine, gpu_layers=0)
    except (ProviderError, OSError) as exc:
        if isinstance(exc, ProviderError) and exc.kind is ProviderErrorKind.NOT_FOUND:
            log.warning("Skipping %s server: model '%s' is not installed.", role.value, ref)
            skipped_not_installed[role] = ref
            return None
        return ModelPlacementInput(
            role=role,
            est_vram_bytes=0,
            est_ram_bytes=_resident_weights_bytes(role, ref, engine=engine),
        )
    return replace(sized, est_vram_bytes=0, est_ram_bytes=sized.est_vram_bytes)


def _admit_estimate(
    estimate: ModelPlacementInput,
    role: WorkerRole,
    ref: str,
    *,
    total_vram: int,
    ram_bytes: int,
    host_committed: int = 0,
    engine: EngineAdapter,
) -> ModelPlacementInput | None:
    """*estimate*, or ``None`` when this model cannot load on this machine.

    Two hardware bounds, one per kind of memory: the weights must fit the GPUs
    unless something offloads, and whatever offloading puts in system memory must
    fit the system.
    """
    weights = _resident_weights_bytes(role, ref, engine=engine)
    if _weights_exceed_hardware(weights, total_vram, is_moe=_ref_is_moe(ref, engine=engine)):
        _warn_weights_exceed(role, ref, weights, total_vram)
        return None
    if _host_memory_refuses(
        role,
        ref,
        ram_bytes,
        host_committed,
        lambda: _plan_free_system_memory(engine),
        on_disk=_ref_disk_bytes(ref, engine=engine),
    ):
        return None
    return estimate


def _analytic_footprint_floor(
    weights: int,
    *,
    role: WorkerRole,
    meta: dict[str, str] | None,
    ctx: int,
    slots: int,
    engine: EngineAdapter,
) -> int:
    """The least this instance can occupy: weights, its KV cache, and overhead.

    Used when the estimator cannot answer. Charging weight bytes alone was a
    knowing under-charge: the engine allocates a KV cache sized by context and
    slot count, plus compute buffers, and omitting all of it lets placement fit a
    model that cannot fit. The comment said the load would decide, and it did, by
    running out of memory.

    A floor rather than an estimate. It is derived from the header the same way
    the in-process sizing path derives it, and it is deliberately the smallest
    defensible number, because refusing a model that would have fit is its own
    failure. Without a readable header the per-token fallback still applies:
    zero is the one answer that is certainly wrong.
    """

    kv_bytes = (
        model_cache.kv_bytes_per_token(
            meta,
            KV_CACHE_TYPE_BYTES[_role_kv_cache_type(role, engine=engine)],
            KV_CACHE_TYPE_BYTES[_role_kv_cache_type(role, engine=engine)],
        )
        * ctx
        * max(slots, 1)
    )
    overhead = int(weights * model_cache._BUFFER_OVERHEAD_FRACTION)
    return weights + kv_bytes + overhead


def _estimate_is_implausible(*, estimated: int, floor: int) -> bool:
    """Whether *estimated* describes a load that cannot exist.

    Below the bytes the card must hold there is no arrangement of memory that
    serves the model. A floor of zero means nothing could be computed to compare
    against, and a guess is not grounds to discard the only measurement there is.
    """
    return floor > 0 and 0 < estimated < floor


def _floor_implausible_estimate(
    estimate: ModelPlacementInput, role: WorkerRole, ref: str, *, engine: EngineAdapter
) -> ModelPlacementInput:
    """*estimate*, or the model's weight bytes when it reports less than those.

    The bound is the weights alone, not the analytic footprint. That figure
    sizes a KV cache as though every layer ran dense attention over the whole
    window, which linear-attention, sliding-window and MLA models do not, so it
    sits far above what they hold. Weights are architecture-independent, which
    makes an estimate under them the one answer the planner can call impossible
    without modelling attention.

    Offload lifts the bound: the layers in system memory are weight bytes the
    card never holds.
    """
    if estimate.kind is MemoryKind.FIXED_RESERVE or _cpu_offload_in_play():
        return estimate
    weights = _resident_weights_bytes(role, ref, engine=engine)
    if not _estimate_is_implausible(estimated=estimate.est_vram_bytes, floor=weights):
        return estimate
    log.warning(
        "The estimator sized the %s model %s at %s, below the %s of "
        "weights the card has to hold. Charging the weights instead.",
        role.value,
        ref,
        memory_size_text(estimate.est_vram_bytes),
        memory_size_text(weights),
    )
    return replace(estimate, est_vram_bytes=weights)


def _sizing_failure_fallback(
    role: WorkerRole,
    ref: str,
    exc: Exception,
    *,
    device_count: int,
    total_vram: int,
    engine: EngineAdapter,
    host_committed: int = 0,
) -> ModelPlacementInput | None:
    """Analytic-floor placement input for an installed model the estimator cannot
    size; ``None`` skips the role (the file is unresolvable, its weights alone
    exceed the hardware, or offloading it would exceed system memory).

    The host bound applies here too. Charging the whole floor to VRAM and
    skipping it let an unsizable model past a check every sized model faces."""
    weights = _resident_weights_bytes(role, ref, engine=engine)
    if weights == 0:
        log.warning("Skipping %s server: could not size model '%s' (%s).", role.value, ref, exc)
        return None
    if _weights_exceed_hardware(weights, total_vram, is_moe=_ref_is_moe(ref, engine=engine)):
        _warn_weights_exceed(role, ref, weights, total_vram)
        return None
    floor = _fallback_floor_for(role, ref, weights, engine=engine)
    log.warning(
        "Could not size the %s model %s (%s). Charging %s, its weights plus the "
        "cache and buffers it will allocate, which is a floor rather than an estimate: "
        "the load may still need more.",
        role.value,
        ref,
        exc,
        memory_size_text(floor),
    )
    if _host_memory_refuses(
        role,
        ref,
        floor,
        host_committed,
        lambda: _plan_free_system_memory(engine),
        on_disk=_ref_disk_bytes(ref, engine=engine),
    ):
        return None
    return ModelPlacementInput(
        role=role,
        est_vram_bytes=floor,
        replicas=_replica_count(role, device_count),
        equal_split_only=_equal_split_only(engine),
    )


def _fallback_floor_for(role: WorkerRole, ref: str, weights: int, *, engine: EngineAdapter) -> int:
    """:func:`_analytic_footprint_floor` for *role*, reading what metadata it can."""
    from lilbee.providers.base import ProviderError

    try:
        path = engine_params.resolve_model_path(ref)
        meta = role_meta(engine, role, path)
    except (ProviderError, OSError, ValueError):
        meta = None
        path = None
    ctx = (
        _placement_estimate_ctx(role, path, meta, engine=engine)
        if path is not None
        else _MIN_USABLE_CHAT_CTX
    )
    return _analytic_footprint_floor(
        weights,
        role=role,
        meta=meta,
        ctx=ctx,
        slots=_placement_estimate_slots(
            role,
            meta,
            model_path=path,
            ctx=ctx,
            mmproj_path=_role_mmproj(role, ref),
            engine=engine,
        ),
        engine=engine,
    )


def planned_embed_token_cap(ref: str, *, engine: EngineAdapter) -> int | None:
    """The token cap an embed launch of *ref* gets, or None when *ref* cannot be read.

    Computed from the model's metadata the way the launch is, so the chunker can
    bound itself to the cap before the engine is up.
    """
    from lilbee.providers.base import ProviderError

    try:
        path = engine_params.resolve_model_path(ref)
        meta = engine.model_meta(path)
    except (ProviderError, OSError, ValueError):
        return None
    return engine_params.embed_token_cap(
        apply_ctx_downshift(WorkerRole.EMBED, _aux_role_ctx(WorkerRole.EMBED, path, meta))
    )


def embed_model_window(ref: str, *, engine: EngineAdapter) -> int | None:
    """Tokens *ref* reads per input by its own metadata, or None when it names none."""
    from lilbee.providers.base import ProviderError

    try:
        path = engine_params.resolve_model_path(ref)
        meta = engine.model_meta(path)
    except (ProviderError, OSError, ValueError):
        return None
    return train_ctx_from_meta(meta, fallback=0, model_path=path) or None


def _ref_is_moe(ref: str, *, engine: EngineAdapter) -> bool:
    """Whether *ref*'s GGUF declares routed experts; False when it cannot be read."""
    from lilbee.providers.base import ProviderError

    try:
        return _is_moe(engine.model_meta(engine_params.resolve_model_path(ref)))
    except (ProviderError, OSError):
        return False


def _cpu_offload_in_play() -> bool:
    """Whether this configuration puts any of a model's weights in system memory.

    Expert offload moves the experts, a partial ``n_gpu_layers`` moves whole
    layers, and zero moves the model. Without one of these the engine keeps
    everything on the card and the estimator's host figure describes memory
    nobody will allocate.
    """
    return _expert_offload_configured() or active_config().n_gpu_layers is not None


def _host_bytes_must_be_resident(role: WorkerRole, ref: str, on_disk: int = 0) -> bool:
    """Whether *role*'s host bytes have to fit RAM rather than page in and out.

    The estimator's host figure counts mmap pages, and llama.cpp maps CPU-side
    weights over that mapping instead of allocating them, so with mmap they are
    evictable page cache: a model far larger than RAM streams from disk and
    serves, which is a practiced setup for a large mixture-of-experts. Only
    the no-mmap load turns them into a buffered read that must be resident, and the
    single path that asks for it is a chat model on a network filesystem.

    Anything this cannot determine counts as mappable, because a false refusal
    here has no override and costs the user a model that would have run.
    """
    if role is not WorkerRole.CHAT:
        return False
    try:
        path = engine_params.resolve_model_path(ref)
    except (ProviderError, OSError, ValueError):
        return False
    if not is_network_path(path):
        return False
    weights = max(0, _role_weights_bytes(role, ref) - on_disk)
    return _chat_no_mmap(weights, on_network_fs=True)


def _host_committed(admitted: Mapping[WorkerRole, ModelPlacementInput]) -> int:
    """System-memory bytes the roles already admitted to this plan will hold."""
    return sum(inp.est_ram_bytes for inp in admitted.values())


def _host_memory_refuses(
    role: WorkerRole,
    ref: str,
    ram_bytes: int,
    committed: int,
    free: Callable[[], int],
    *,
    on_disk: int = 0,
) -> bool:
    """Whether *role*'s system-memory half is too big for this machine to load.

    *free* reads the free system memory, and runs only when the role is admitted: a
    shortfall there warns. A role nothing offloads, and a refused role, never read it.

    Charged only when something actually offloads, and only when the bytes must
    be resident: refusing a mapped model that would have streamed from disk is a
    false refusal with no override, which is worse than a slow load.

    Measured against the whole plan, not this role alone. Every role was
    previously compared to the entire machine on its own, so two roles that each
    fit and together do not were both admitted.
    """
    if not _cpu_offload_in_play() or ram_bytes <= 0:
        return False
    wanted = committed + ram_bytes
    total = total_system_memory()
    if total and wanted > total and _host_bytes_must_be_resident(role, ref, on_disk):
        log.warning(
            "The %s model %s cannot load: this plan puts %s in system memory, which "
            "cannot be paged out here, and the machine has %s in total. Use a smaller "
            "model, or offload less.",
            role.value,
            ref,
            memory_size_text(wanted),
            memory_size_text(total),
        )
        return True
    _warn_low_free_memory(role, ref, wanted, free(), action="Offloading")
    return False


def _warn_low_free_memory(
    role: WorkerRole, ref: str, wanted: int, free: int, *, action: str
) -> None:
    """Warn when *wanted* bytes exceed the *free* system memory; a zero *free* is unread."""
    if free and wanted > free:
        subject = f"{action} the {role.value} model {ref}"
        log.warning("%s", low_free_memory_text(subject, wanted, free))


def _warn_weights_exceed(role: WorkerRole, ref: str, weights: int, total_vram: int) -> None:
    log.warning(
        "The %s model %s cannot load: its weights are %s and this machine has "
        "%s of GPU memory and %s of system memory, so there is nowhere "
        "for its layers to go. Use a smaller model or a smaller quantization.",
        role.value,
        ref,
        memory_size_text(weights),
        memory_size_text(total_vram),
        memory_size_text(model_cache.total_system_memory()),
    )


def _warn_weights_spill(role: WorkerRole, ref: str, weights: int, total_vram: int) -> None:
    """Say that a model larger than the GPUs will run partly in system memory."""
    log.warning(
        "The %s model %s is %s and this machine has %s of GPU memory, so "
        "the engine will keep the layers that fit on the GPU and the rest in system "
        "memory. It will run, and it will be slower than a model that fits.",
        role.value,
        ref,
        memory_size_text(weights),
        memory_size_text(total_vram),
    )


def placeable_total_vram(engine: EngineAdapter) -> int:
    """Physical VRAM across all cards, for the weights-exceed placeability bound.

    Physical total is box-state-independent (a running incumbent doesn't skew
    it), so it is safe to read without a clean box. Reuses the plan probe when
    one is captured; otherwise probes best-effort and returns ``0`` on failure,
    which disables only the weights-exceed filter (its own ``total > 0`` guard).
    """
    probe = _current_plan_probe(engine)
    if probe is not None:
        return sum(d.total_bytes for d in probe.devices)
    from lilbee.providers.base import ProviderError

    try:
        return sum(d.total_bytes for d in resolve_devices(engine.binary(), engine))
    except (ProviderError, OSError):
        return 0


_UNPLACEABLE_REASONS = {
    "remote": "The {role} model {ref} runs on a remote service, so no {role} server starts.",
    "projector": "The vision model {ref} has no projector file, so no vision server starts.",
    "weights": (
        "The {role} model {ref} has no weight files that lilbee can read, "
        "so no {role} server starts. Install the model again or choose another."
    ),
    "memory": (
        "The {role} model {ref} needs more memory than this computer has, "
        "so no {role} server starts. Choose a smaller model."
    ),
}


def _unplaceable_cause(
    role: WorkerRole,
    ref: str,
    total_vram: int,
    *,
    engine: EngineAdapter,
    lacks_projector: Callable[[WorkerRole, str], bool],
) -> str | None:
    """The key of ``_UNPLACEABLE_REASONS`` that stops a fresh plan serving *role*, or None.

    *lacks_projector* is the projector check: the placeable gate passes the one that warns,
    and the reason passes the quiet one, so one role logs the projector warning once.
    """
    if parse_model_ref(ref).is_remote:
        return "remote"
    if lacks_projector(role, ref):
        return "projector"
    # 0 when not installed / unresolvable
    weights = _resident_weights_bytes(role, ref, engine=engine)
    if weights == 0:
        return "weights"
    if _weights_exceed_hardware(weights, total_vram, is_moe=_ref_is_moe(ref, engine=engine)):
        return "memory"
    return None


def role_model_placeable(
    role: WorkerRole, ref: str, total_vram: int, *, engine: EngineAdapter
) -> bool:
    """Whether a fresh plan would actually serve *role* on *ref*.

    Mirrors the planner's own drop conditions (SDK-routed role, vision without a
    projector, model not installed, weights exceeding physical VRAM) using the
    same primitives, so the acquisition ladder binds and replaces against what
    an engine can serve rather than the raw config. Without this a
    configured-but-unplaceable role keeps bind from ever matching a running
    engine and restarts the shared engine on every process start.
    """
    cause = _unplaceable_cause(
        role, ref, total_vram, engine=engine, lacks_projector=_vision_without_mmproj
    )
    return cause is None


def role_unplaceable_reason(
    role: WorkerRole, ref: str, total_vram: int, *, engine: EngineAdapter
) -> str:
    """The sentence that tells a user why *role* gets no server on *ref*, with the next step."""
    cause = (
        _unplaceable_cause(
            role, ref, total_vram, engine=engine, lacks_projector=_vision_lacks_mmproj
        )
        or "memory"
    )
    return _UNPLACEABLE_REASONS[cause].format(role=role.value, ref=ref)


def _without_shared_file(
    estimate: ModelPlacementInput, ref: str, charged_files: set[Path], *, engine: EngineAdapter
) -> ModelPlacementInput:
    """*estimate* less its file when an earlier role on the same shared pool maps that file."""
    try:
        path = engine_params.resolve_model_path(ref)
    except (ProviderError, OSError):
        return estimate
    if path not in charged_files:
        charged_files.add(path)
        return estimate
    file_bytes = _disk_tensors(path, engine=engine).resident(_weights_bytes(path))
    floor = 0 if estimate.size_known else UNKNOWN_SIZE_RESERVE_BYTES
    if estimate.est_vram_bytes:
        return replace(estimate, est_vram_bytes=max(floor, estimate.est_vram_bytes - file_bytes))
    return replace(estimate, est_ram_bytes=max(floor, estimate.est_ram_bytes - file_bytes))


def _server_model_inputs(
    roles: tuple[WorkerRole, ...] | None = None,
    *,
    engines: Mapping[WorkerRole, EngineAdapter],
    unified_budget: int | None = None,
    device_count: int = 0,
    total_vram: int = 0,
    cpu_roles: frozenset[WorkerRole] = frozenset(),
    role_cards: Mapping[WorkerRole, tuple[FleetDevice, ...]] = MappingProxyType({}),
) -> tuple[list[ModelPlacementInput], dict[WorkerRole, str], int, dict[WorkerRole, str]]:
    """Build placement inputs for the configured server roles.

    Each role is sized by its own engine in *engines*; a role with no engine there
    is not planned. A role in *cpu_roles* is sized with no layers on a card and
    charged wholly to system memory. A role in *role_cards* may take only those cards,
    which alone bound it and set its GPU count; with none it runs on its engine's own
    GPU and counts one.

    The search and vision roles are estimated first; chat is then sized against the
    budget minus the search footprint (the ``reservation``) so a large chat cannot
    starve embed/rerank on a shared-memory host. ``device_count`` resolves an auto
    replica knob to one per GPU. When *roles* is given, only those are considered.
    Skips an unconfigured optional role, a vision model with no resolvable mmproj
    projector, a role whose model is not installed on disk (returned as
    ``skipped_not_installed`` so a surface can say so), and a model whose weight
    bytes alone exceed ``total_vram`` (physically unloadable under all-GPU layers).
    A model the estimator cannot size is enrolled at its file size instead of
    skipped, so the load, not the estimator, decides.
    """
    inputs: dict[WorkerRole, ModelPlacementInput] = {}
    model_refs: dict[WorkerRole, str] = {}
    skipped_not_installed: dict[WorkerRole, str] = {}
    charged_files: set[Path] = set()

    def consider(role: WorkerRole, *, chat_reservation: int = 0) -> None:
        if (roles is not None and role not in roles) or role not in engines:
            return
        # An unconfigured or SDK-routed role has no server and no not-installed complaint.
        ref = _local_model_ref(role)
        if ref is None:
            return
        if _vision_without_mmproj(role, ref):
            return  # no projector -> vision can't run on a server
        cards = role_cards.get(role)
        estimate = (
            _estimate_cpu_role(
                role, ref, engine=engines[role], skipped_not_installed=skipped_not_installed
            )
            if role in cpu_roles
            else _estimate_or_fallback(
                role,
                ref,
                engine=engines[role],
                unified_budget=unified_budget,
                chat_reservation=chat_reservation,
                device_count=device_count if cards is None else max(1, len(cards)),
                total_vram=total_vram if cards is None else sum(d.total_bytes for d in cards),
                skipped_not_installed=skipped_not_installed,
                host_committed=_host_committed(inputs),
            )
        )
        if estimate is None:
            return
        if cards is not None:
            estimate = replace(estimate, cards=frozenset(d.index for d in cards))
        if unified_budget is not None or role in cpu_roles:
            estimate = _without_shared_file(estimate, ref, charged_files, engine=engines[role])
        inputs[role] = estimate
        model_refs[role] = ref

    # Estimate every non-chat role first so the search footprint is known, then size
    # chat against the remainder. The reservation only applies on a shared-memory
    # host; discrete GPUs pin each role to its own VRAM and pack independently.
    for role in ROLE_REGISTRY:
        if role is not WorkerRole.CHAT:
            consider(role)
    reservation = _search_reservation(inputs) if unified_budget is not None else 0
    consider(WorkerRole.CHAT, chat_reservation=reservation)

    ordered = [inputs[role] for role in ROLE_REGISTRY if role in inputs]
    return ordered, model_refs, reservation, skipped_not_installed


# The placement inputs, the model of each role, the chat reservation and the roles not installed.
_Sizing = tuple[list[ModelPlacementInput], dict[WorkerRole, str], int, dict[WorkerRole, str]]


def _model_inputs_for_devices(
    roles: tuple[WorkerRole, ...] | None,
    devices: Sequence[FleetDevice],
    *,
    engines: Mapping[WorkerRole, EngineAdapter],
    unified_budget: int | None,
    spec: PlacementSpec | None,
) -> _Sizing:
    """Placement inputs sized against *devices*, for both the launch and the placement view."""
    # Beside dedicated cards, an engine that cannot use every card takes only some, or none.
    role_cards = {
        role: _cards_beside_others(role, engine, devices, spec)
        for role, engine in engines.items()
        if unified_budget is None and _runs_off_cards(engine, devices)
    }
    return _server_model_inputs(
        roles,
        engines=engines,
        unified_budget=unified_budget,
        device_count=len(devices),
        total_vram=sum(d.total_bytes for d in devices),
        cpu_roles=_cpu_roles(spec),
        role_cards=role_cards,
    )


def _sized_without_pins(
    roles: tuple[WorkerRole, ...] | None,
    devices: Sequence[FleetDevice],
    sized: _Sizing,
    *,
    engines: Mapping[WorkerRole, EngineAdapter],
    unified_budget: int | None,
) -> Callable[[], _Sizing]:
    """The sizing with no placement, made on the first call only.

    A fleet whose engines all take the cards of the plan keeps *sized*.
    """
    if all(engine.gpu_vendors is None for engine in engines.values()):
        return lambda: sized
    return functools.cache(
        lambda: _model_inputs_for_devices(
            roles, devices, engines=engines, unified_budget=unified_budget, spec=None
        )
    )


def _cards_beside_others(
    role: WorkerRole,
    engine: EngineAdapter,
    devices: Sequence[FleetDevice],
    spec: PlacementSpec | None,
) -> tuple[FleetDevice, ...]:
    """The cards *role* may take on an *engine* that cannot use every one of *devices*.

    The cards a pin names, else the card it takes with no pin.
    """
    entry = spec.roles.get(role) if spec else None
    if entry is not None and entry.device_target is RoleTarget.GPU:
        usable = _usable_cards(engine, devices)
        pinned = tuple(card for card in usable if card.index in entry.devices)
        if pinned:
            return pinned
    return _card_taken_unpinned(engine, devices)


def _card_taken_unpinned(
    engine: EngineAdapter, devices: Sequence[FleetDevice]
) -> tuple[FleetDevice, ...]:
    """The card a role with no pin takes on an *engine* that cannot use every one of *devices*.

    The engine's only GPU, when it is a dedicated card of *devices*. Otherwise the engine
    picks its own GPU and the answer is empty.
    """
    usable = _usable_cards(engine, devices)
    if len(usable) != 1 or usable[0].unified or RoleTarget.GPU not in _engine_targets(engine):
        return ()
    vendors = engine.gpu_vendors or frozenset()
    return () if len(vulkan_adapters_of(vendors)) > 1 else tuple(usable)


def _evicted_by(
    role: WorkerRole, swap_classes: tuple[frozenset[WorkerRole], ...]
) -> frozenset[WorkerRole]:
    """The co-tenants loading *role* evicts: every role outside its class; none if it has none."""
    if not any(role in members for members in swap_classes):
        return frozenset()
    return class_roles(tuple(members for members in swap_classes if role not in members))


def _non_chat_reservation(
    instances: Sequence[InstancePlan],
    inputs: Sequence[ModelPlacementInput],
    swap_classes: tuple[frozenset[WorkerRole], ...] = (),
) -> dict[int, int]:
    """Per-device VRAM the non-chat role servers occupy, keyed by device index.

    A tensor-split chat shard must size its KV against the budget left after the
    embed/rerank/vision servers on the same card (:func:`card_budget`), not the
    card's raw free VRAM, or it over-commits and OOMs at launch. Chat is excluded
    because it sizes its own weights. The roles of the other swap classes are
    excluded too: they are evicted while chat is resident, so their VRAM is chat's
    to use. Chat's class-mates stay loaded beside chat and are charged. That only
    holds when chat is itself a co-tenant; a co-tenant group that does not include
    chat runs behind its own swap process and can be resident beside chat, so it is
    charged normally.
    Non-chat roles are single-device, so each charges its full footprint (once per
    replica) to its card.
    """
    chat_siblings = _evicted_by(WorkerRole.CHAT, swap_classes)
    charge_by_role = {inp.role: inp.est_vram_bytes for inp in inputs}
    reserved: dict[int, int] = {}
    for inst in instances:
        if inst.role is WorkerRole.CHAT or inst.role in chat_siblings:
            continue
        charge = charge_by_role[inst.role]
        for device in inst.devices:
            reserved[device] = reserved.get(device, 0) + charge
    return reserved


def _budget_basis(device: FleetDevice) -> int:
    """The memory chat may plan on for *device*: the smaller of its total and free bytes."""
    return min(device.total_bytes, device.free_bytes)


def _reservation_past_the_card(
    reserved_after_chat: dict[int, int],
    instances: Sequence[InstancePlan],
    charged: Mapping[WorkerRole, int],
    reserved_by_device: Mapping[int, int],
    capacity: Mapping[int, int],
) -> dict[int, int]:
    """The part of *reserved_after_chat* that sits on a card the whole plan does not fit.

    The engine's free memory at chat launch already excludes a role that loaded
    first, so on a card that holds chat, every other role and the engine margin,
    the margin alone leaves the later role its room in either load order. A card
    short of that room keeps the later role's charge. A chat split over several
    cards keeps the charge on all of them when any one is short, because the
    engine moves the overflow of the short card onto its siblings.
    """
    chat = next((inst for inst in instances if inst.role is WorkerRole.CHAT), None)
    if chat is None:
        return reserved_after_chat
    split_matches = len(chat.tensor_split) == len(chat.devices) and any(chat.tensor_split)
    weights = chat.tensor_split if split_matches else (1,) * len(chat.devices)
    chat_by_device = {
        device: charged[WorkerRole.CHAT] * weight // sum(weights)
        for device, weight in zip(chat.devices, weights, strict=True)
    }
    margin = fit_target_mib() * MIB

    def short(device: int) -> bool:
        needed = chat_by_device.get(device, 0) + reserved_by_device.get(device, 0) + margin
        return needed > capacity.get(device, 0)

    chat_card_short = any(short(device) for device in chat_by_device)
    return {
        device: held
        for device, held in reserved_after_chat.items()
        if short(device) or (chat_card_short and device in chat_by_device)
    }


def _charge_by_device(
    chosen: tuple[FleetDevice, ...], ratio: tuple[int, ...], total: int
) -> dict[str, int]:
    """What each of *chosen* was charged, keyed by the name the engine prints.

    A single-card instance carries the whole charge. A split carries it in the
    proportions it launches with, which is what the planner decided and therefore
    what the engine's own report should be compared against.
    """
    if total <= 0 or not chosen:
        return {}
    if len(chosen) == 1:
        return {device_label(chosen[0]): total}
    weights = ratio if len(ratio) == len(chosen) else (1,) * len(chosen)
    denominator = sum(weights) or len(chosen)
    return {
        device_label(device): total * weight // denominator
        for device, weight in zip(chosen, weights, strict=True)
    }


def _launch_env(
    engine: EngineAdapter, binary: Path, chosen: tuple[FleetDevice, ...], target: RoleTarget
) -> dict[str, str]:
    """The env a launch carries; the telemetry opt-outs come last so no adapter drops them."""
    return {
        **visible_env(chosen),
        **engine.runtime_env(binary),
        **engine.target_env(target, len(chosen)),
        **ENGINE_TELEMETRY_OPT_OUT,
    }


def _chat_fit_target_mib(
    binary: Path,
    chosen: tuple[FleetDevice, ...],
    reserved: Mapping[int, int],
    *,
    engine: EngineAdapter,
) -> tuple[int, ...]:
    """Memory, in MiB, the engine's fit leaves free on each of chat's cards.

    The part of the card past its usable share (at least the engine's margin) plus what
    *reserved* holds on the card for roles that load after chat. Empty for an engine without
    ``--fit-target`` and on shared memory, where a layer moved off the device frees nothing.
    """
    if any(device.unified for device in chosen) or not engine.supports_fit_target(binary):
        return ()
    return tuple(
        fit_target_mib(
            device.free_bytes - card_budget(_budget_basis(device), 0),
            reserved.get(device.index, 0),
        )
        for device in chosen
    )


def _moe_cache_mib(
    request: LaunchRequest,
    device: FleetDevice | None,
    est_vram_bytes: int | None,
    held_bytes: int,
) -> int | None:
    """MiB of spare card memory for the experts that chat keeps in system memory.

    Set only with a real estimate, an expert offload, a layer on the card and a discrete card.
    The spare is the usable card memory less the estimate, the held memory and the fit margin.
    """
    if not est_vram_bytes or not request.expert_offload or request.n_gpu_layers == 0:
        return None
    if device is None or device.unified or request.target is not RoleTarget.GPU:
        return None
    spare = (
        int(device.free_bytes * usable_vram_fraction())
        - est_vram_bytes
        - held_bytes
        - fit_target_mib() * MIB
    )
    return spare // MIB if spare >= MIB else None


def _engine_shares_kv(binary: Path, *, engine: EngineAdapter) -> bool:
    """Whether *binary* can give its slots one KV pool with a per-slot cap."""
    return engine.supports_shared_kv(binary)


@dataclass(frozen=True)
class _LaunchDraft:
    """One instance's launch before the plan sizes its host caches, and what the sizing reads.

    The draft's argv already carries the bounds of a plan with no room: ``--cache-ram 0``,
    and ``--ctx-checkpoints 0`` on a role that keeps prompts.
    """

    launch: InstanceLaunch
    spec: RoleServerSpec
    request: LaunchRequest
    engine: EngineAdapter
    held_bytes: int
    """System memory the instance holds before its caches: its whole footprint in one pool."""
    checkpoint_bytes: int
    """One context checkpoint of one sequence; 0 for a model that makes none."""
    keeps_prompts: bool
    """Whether the engine was told to bound a prompt cache and checkpoints for this instance."""
    card_fit: _CardFit


@dataclass(frozen=True)
class _HostCache:
    """The bounds the plan gives one instance's prompt cache and context checkpoints."""

    cache_ram_mib: int
    ctx_checkpoints: int


def _keeps_prompts(role: WorkerRole, rerank_mode: RerankMode | None) -> bool:
    """Whether *role* serves completions, whose prompts and checkpoints the engine keeps.

    Chat, vision and an LLM reranker do. Embed and a cross-encoder reranker see each
    input once, so they get no prompt cache at all.
    """
    if role is WorkerRole.RERANK:
        return rerank_mode is RerankMode.LLM
    return role in (WorkerRole.CHAT, WorkerRole.VISION)


def _held_host_memory(
    engine: EngineAdapter, request: MemoryRequest, *, one_pool: bool, weights_bytes: int
) -> tuple[int, int]:
    """System memory one instance holds, and one checkpoint's bytes, from its estimate.

    In one pool that is the whole footprint with the mapped weights; beside a card it is
    the host half. A model the estimator cannot size holds at least its weights.
    """
    try:
        estimate = engine.estimate_memory(request)
    except (ProviderError, OSError):
        return weights_bytes, 0
    held = estimate.resident_footprint(unified=True) if one_pool else estimate.host_bytes
    return held, estimate.checkpoint_bytes


def _host_cache_bounds(drafts: Sequence[_LaunchDraft], budget: int) -> list[_HostCache]:
    """The bounds of each draft's caches, sized from the room the plan leaves free.

    The room is *budget* less what every instance holds. Each instance that keeps
    prompts gets up to ``_CHECKPOINT_CAP`` checkpoints per slot, fewer when the room left
    cannot hold them; then half the room left is shared out as their prompt caches, at
    most the engine's own default each.
    """
    room = budget - sum(draft.held_bytes for draft in drafts)
    counts: list[int] = []
    for draft in drafts:
        count = 0
        if draft.keeps_prompts:
            per_checkpoint = draft.launch.slots * draft.checkpoint_bytes
            count = (
                _CHECKPOINT_CAP
                if per_checkpoint == 0
                else min(_CHECKPOINT_CAP, max(0, room // per_checkpoint))
            )
            room -= count * per_checkpoint
        counts.append(count)
    keepers = max(1, sum(1 for draft in drafts if draft.keeps_prompts))
    cache_mib = min(_CACHE_RAM_CEILING_MIB, max(0, room) // _CACHE_ROOM_DIVISOR // keepers // MIB)
    return [
        _HostCache(cache_mib if d.keeps_prompts else 0, n)
        for d, n in zip(drafts, counts, strict=True)
    ]


def _warn_without_prompt_cache(launch: InstanceLaunch, cache: _HostCache, checkpoint: int) -> None:
    """Warn once for a launch that lost its prompt cache or its context checkpoints.

    A checkpoint bound of 0 is a loss only on a model that makes checkpoints.
    """
    no_cache = cache.cache_ram_mib == 0
    no_checkpoints = cache.ctx_checkpoints == 0 and checkpoint > 0
    if not (no_cache or no_checkpoints) or not _first_warning(
        _LaunchWarning.NO_PROMPT_CACHE, launch.role, launch.replica
    ):
        return
    lost = (
        "without its prompt cache: this plan leaves no free system memory for it. A "
        "conversation that returns after another one reprocesses its whole prompt."
        if no_cache
        else "without context checkpoints: this plan leaves too little free system memory for them."
    )
    log.warning(
        "The %s model %s starts %s%s Close other programs, use a smaller model, or lower "
        "the context.",
        launch.role.value,
        launch.model,
        lost,
        " Each turn reprocesses the whole conversation." if no_checkpoints else "",
    )


def _finished_launch(draft: _LaunchDraft, cache: _HostCache) -> InstanceLaunch:
    """*draft*'s launch with its sized cache bounds and their charge.

    The charge counts only the bounds the argv carries: a build whose ``--help`` lists
    neither flag drops it, and an engine that is not llama-server takes neither.
    """
    if not draft.keeps_prompts:
        return draft.launch
    request = replace(
        draft.request, cache_ram_mib=cache.cache_ram_mib, ctx_checkpoints=cache.ctx_checkpoints
    )
    argv = draft.engine.launch_argv(draft.spec, request)
    charge = (cache.cache_ram_mib * MIB if FLAG_CACHE_RAM in argv else 0) + (
        draft.launch.slots * cache.ctx_checkpoints * draft.checkpoint_bytes
        if FLAG_CTX_CHECKPOINTS in argv
        else 0
    )
    launch = replace(draft.launch, argv=argv, est_host_cache_bytes=charge)
    _warn_without_prompt_cache(launch, cache, draft.checkpoint_bytes)
    return replace(launch, swap_extras=draft.engine.swap_extras(launch))


def _launch_for(
    plan: InstancePlan,
    model_ref: str,
    by_index: dict[int, FleetDevice],
    *,
    unified_budget: int | None = None,
    chat_reservation: int = 0,
    reserved_by_device: dict[int, int] | None = None,
    reserved_after_chat: dict[int, int] | None = None,
    est_vram_bytes: int | None = None,
    model_path: Path | None = None,
    engine: EngineAdapter,
) -> InstanceLaunch:
    """The launch for one instance that has the machine to itself, caches sized.

    Raises :class:`CardNotListedError` when the engine cannot be shown to list a planned card.
    """
    draft = _draft_launch(
        plan,
        model_ref,
        by_index,
        unified_budget=unified_budget,
        chat_reservation=chat_reservation,
        reserved_by_device=reserved_by_device,
        reserved_after_chat=reserved_after_chat,
        est_vram_bytes=est_vram_bytes,
        model_path=model_path,
        engine=engine,
    )
    return _finished_launch(draft, _host_cache_bounds([draft], model_cache.host_memory_budget())[0])


def _without_failed_canaries(
    placement: Placement,
    model_refs: Mapping[WorkerRole, str],
    engines: Mapping[WorkerRole, EngineAdapter],
) -> tuple[Placement, dict[WorkerRole, str]]:
    """*placement* without the roles whose gated engine fails its canary, and each refusal text.

    The canary starts engine servers, so only a launch calls this; a placement view does not.
    """
    refused: dict[WorkerRole, str] = {}
    for inst in placement.instances:
        if inst.role in refused or not gates(engines[inst.role].name, inst.role):
            continue
        try:
            canary.require_pass(
                engines[inst.role],
                inst.role,
                engine_params.resolve_model_path(model_refs[inst.role]),
                inst.target,
            )
        except ProviderError as exc:
            log.warning("The %s role is refused: %s", inst.role, exc)
            refused[inst.role] = split_text(str(exc), client_words(exc))
    kept = tuple(inst for inst in placement.instances if inst.role not in refused)
    return replace(placement, instances=kept), refused


def _warn_network_mmap(model_ref: str, resident: int, on_network_fs: bool) -> None:
    """Warn once for a chat model that must stay mapped over a network filesystem."""
    if (
        on_network_fs
        and not _chat_no_mmap(resident, on_network_fs=True)
        and _first_warning(_LaunchWarning.NETWORK_FS, model_ref)
    ):
        log.warning(
            "Chat model %s is served from a network filesystem and is too large to load "
            "into host RAM; mmap over the network can stall the load in uninterruptible "
            "I/O. Stage it on local disk for a reliable load.",
            model_ref,
        )


def _draft_launch(
    plan: InstancePlan,
    model_ref: str,
    by_index: dict[int, FleetDevice],
    *,
    unified_budget: int | None = None,
    chat_reservation: int = 0,
    reserved_by_device: dict[int, int] | None = None,
    reserved_after_chat: dict[int, int] | None = None,
    est_vram_bytes: int | None = None,
    model_path: Path | None = None,
    engine: EngineAdapter,
    recorded_free: Mapping[str, int] = MappingProxyType({}),
) -> _LaunchDraft:
    """Build the launch draft (argv + device-pinning env) for one planned instance.

    Raises :class:`CardNotListedError` when the engine cannot be shown to list a planned card.
    """
    planned = tuple(by_index[i] for i in plan.devices)
    chosen = _with_recorded_free(_in_engine_reading(planned, engine, plan.role), recorded_free)
    binary = engine.binary()
    # The self-check holds a downloaded file rather than a configured reference,
    # so it hands the path over instead of asking for one to be resolved.
    model_path = model_path or engine_params.resolve_model_path(model_ref)
    weights_bytes = _weights_bytes(model_path)
    on_disk = _disk_tensors(model_path, engine=engine)
    meta = role_meta(engine, plan.role, model_path)
    pinned = _pinned_devices(chosen, plan, engine)
    reserved = _reserved_by_engine_index(reserved_by_device or {}, planned, chosen)
    reserved_after = _reserved_by_engine_index(reserved_after_chat or {}, planned, chosen)
    # ctx and slots are sized against the card this role landed on, not the fleet's
    # smallest, which is all the pre-placement estimate had to go on. A role spread
    # over several cards has no one budget; the split chat, the only such role today,
    # sizes against per-device headroom below.
    placed_device = chosen[0] if len(chosen) == 1 else None
    is_chat = plan.role is WorkerRole.CHAT
    mmproj = _role_mmproj(plan.role, model_ref)
    chat_on_network_fs = is_chat and is_network_path(model_path)
    _warn_network_mmap(model_ref, on_disk.resident(weights_bytes), chat_on_network_fs)
    # A tensor-split chat serves one full-context sequence sized against the busiest
    # card's headroom. A cfg.num_ctx pin overrides the fit (handled by _role_ctx).
    multi_card_chat = is_chat and len(chosen) > 1
    split_chat = multi_card_chat and active_config().num_ctx is None
    if (
        multi_card_chat
        and host_lacks_nvlink()
        and _first_warning(_LaunchWarning.PCIE_SPLIT, model_ref, plan.devices)
    ):
        log.warning(
            "Chat model %s is tensor-split across GPUs %s on a host without NVLink; "
            "generation is PCIe all-reduce bound and can be very slow. A model that fits "
            "on fewer cards will generate faster.",
            model_ref,
            list(plan.devices),
        )
    split_slots = _SPLIT_CHAT_SLOTS
    if split_chat:
        budgets = [card_budget(_budget_basis(d), reserved[d.index]) for d in chosen]

        def _split_fit(slots: int) -> int:
            return fleet_ctx.fit_split_ctx(
                model_path,
                engine=engine,
                meta=meta,
                slots=slots,
                ratio=plan.tensor_split,
                per_device_budget_bytes=budgets,
                gpu_layers=_role_gpu_layers(WorkerRole.CHAT),
                flash_attn=_role_flash(WorkerRole.CHAT, engine=engine),
                kv_cache_type=_role_kv_cache_type(WorkerRole.CHAT, engine=engine),
                ctx_ceiling=_placement_estimate_ctx(
                    WorkerRole.CHAT, model_path, meta, engine=engine
                ),
                expert_offload=_role_expert_offload(model_path, engine=engine),
                disk_tensors=on_disk,
                mtp_layers=_role_mtp_layers(
                    WorkerRole.CHAT, model_path, engine=engine, slots=slots
                ),
            )

        split_slots, ctx = _resolve_split_chat_slots(_split_fit)
    else:
        # Downshifted here and not only in the estimate: the role resolvers are
        # pure functions of model and config, so without this the retry after a
        # load OOM re-emits a byte-identical argv and dies the same way. The
        # split branch above already inherits it through its ctx_ceiling.
        ctx = apply_ctx_downshift(
            plan.role, _placed_role_ctx(plan, model_path, meta, placed_device, engine=engine)
        )
    rerank_mode = _role_rerank_mode(plan.role, meta)
    keeps_prompts = _keeps_prompts(plan.role, rerank_mode)
    # A multi-card chat runs as many full-context slots as its cards' KV headroom
    # holds (split_slots, one when a num_ctx pin skips the fit); other roles size
    # --parallel against the budget the same way the estimator did.
    slots = (
        split_slots
        if multi_card_chat
        else _slots_for(
            plan.role,
            model_path,
            ctx,
            engine=engine,
            mmproj_path=mmproj,
            unified_budget=unified_budget,
            chat_reservation=chat_reservation,
            rerank_mode=rerank_mode,
            device=placed_device,
            cpu_target=plan.target is RoleTarget.CPU,
        )
    )
    spec = engine.role_spec(plan.role, rerank_mode, meta)
    # Where the engine's fit can move chat layers off the card, the readback
    # compares the host memory it reports with this to say so.
    fit_moves_chat = (
        is_chat
        and placed_device is not None
        and _engine_fits_chat_offload(model_path, binary, engine)
    )
    # Cross-encoder embed/rerank pools the whole input in one batch; an LLM reranker
    # is generative and uses the default batching plus flash attention.
    cross_encoder_pooled = plan.role in _EMBED_ROLES and rerank_mode is not RerankMode.LLM
    one_pool = (
        unified_budget is not None
        or plan.target is RoleTarget.CPU
        or plan.runs_on is RunsOn.OWN_GPU
    )
    layers = 0 if plan.target is RoleTarget.CPU else _role_gpu_layers(plan.role)
    ubatch = _role_ubatch(
        plan.role, gpu_layers=layers, one_pool=one_pool or any(d.unified for d in chosen)
    )
    request = LaunchRequest(
        binary=binary,
        model_path=model_path,
        devices=plan.devices,
        n_gpu_layers=_role_gpu_layers(plan.role),
        slots=slots,
        ctx_per_slot=ctx,
        tensor_split=plan.tensor_split,
        mmproj=mmproj,
        flash_attn=flash_attn_flag(engine)
        if _role_launches_with_flash(plan.role, rerank_mode, engine=engine)
        else None,
        cache_type=chat_cache_type_flag(engine) if is_chat else None,
        batch_size=_pooled_batch_size(plan.role, rerank_mode, ctx),
        ubatch_size=ubatch,
        no_mmap=is_chat
        and _chat_no_mmap(on_disk.resident(weights_bytes), on_network_fs=chat_on_network_fs),
        expert_offload=_role_expert_offload(model_path, engine=engine),
        disk_tensors=on_disk,
        cache_reuse=CACHE_REUSE_TOKENS if is_chat else None,
        device_names=_device_names(pinned) or _no_device_pin(engine),
        target=plan.target,
        replica=plan.replica,
        memory_endpoint=engine.check_readback(binary),
        fit_target_mib=(
            _chat_fit_target_mib(binary, chosen, reserved_after, engine=engine) if is_chat else ()
        ),
        kv_unified_per_slot=ctx if is_chat and _engine_shares_kv(binary, engine=engine) else None,
        # The bounds of a plan with no room; _finished_launch writes the sized ones.
        cache_ram_mib=0,
        ctx_checkpoints=0 if keeps_prompts else None,
        speculation=_chat_speculation(plan.role, model_path, engine, slots=slots),
    )
    placed_estimate = est_vram_bytes
    if est_vram_bytes is None:
        est_vram_bytes = _declared_reserve(
            engine,
            MemoryRequest(
                model_path=model_path,
                ctx=ctx,
                slots=slots,
                gpu_layers=_role_gpu_layers(plan.role),
                flash_attn=_role_flash(plan.role, rerank_mode, engine=engine),
                kv_cache_type=_role_kv_cache_type(plan.role, engine=engine),
                mmproj_path=mmproj,
                ubatch_size=ubatch,
                expert_offload=_role_expert_offload(model_path, engine=engine),
                disk_tensors=on_disk,
                mtp_layers=_role_mtp_layers(plan.role, model_path, engine=engine, slots=slots),
                on_cpu=plan.target is RoleTarget.CPU,
                role=plan.role,
            ),
            unified=unified_budget is not None,
        )
    moe_cache_mib = _moe_cache_mib(
        request,
        placed_device if is_chat else None,
        placed_estimate,
        reserved.get(placed_device.index, 0) + reserved_after.get(placed_device.index, 0)
        if placed_device is not None
        else 0,
    )
    if moe_cache_mib is not None:
        request = replace(request, moe_cache_mib=moe_cache_mib)
        est_vram_bytes += moe_cache_mib * MIB
    ctx_steps = (
        _ctx_steps(model_path, meta, ctx=ctx, engine_cap=engine.ctx_cap(plan.target))
        if is_chat
        else ()
    )
    card_fit = (
        _chat_card_fit(request, chosen, reserved, reserved_after, ctx=ctx, engine=engine)
        if fit_moves_chat
        else _CardFit()
    )
    launch = InstanceLaunch(
        role=plan.role,
        argv=engine.launch_argv(spec, request),
        env_overrides=_launch_env(engine, binary, pinned, plan.target),
        model=model_ref,
        # token_cap drives cross-encoder/embed input truncation; the LLM rerank path
        # doesn't truncate (it relies on the per-slot ctx headroom), so leave it None.
        token_cap=engine_params.embed_token_cap(ctx) if cross_encoder_pooled else None,
        # Weights size scales the cold-load ready timeout (larger model = longer).
        weights_bytes=weights_bytes,
        # Slots is the chat concurrency the gate admits; ctx is what a client fits to.
        slots=slots,
        ctx=ctx,
        trained_ctx=(_trained_chat_window(model_path, meta) or 0) if is_chat else 0,
        built_ctx_target=pinned_or_target_chat_ctx() if is_chat else 0,
        ctx_steps=ctx_steps,
        built_slots_target=(
            max(1, active_config().vision_ocr_concurrency) if plan.role is WorkerRole.VISION else 0
        ),
        replica=plan.replica,
        rerank_mode=rerank_mode,
        rerank_pair=_rerank_pair(plan.role, rerank_mode, meta),
        # What placement charged this instance, for the post-launch check against
        # the engine's own report of what it really allocated.
        est_vram_bytes=est_vram_bytes,
        est_vram_by_device=_charge_by_device(chosen, plan.tensor_split, est_vram_bytes),
        est_unreported_bytes=_unreported_bytes(plan.role, mmproj),
        est_host_bytes=_chat_host_estimate(model_path, ctx, slots, engine) if fit_moves_chat else 0,
        share_bound=card_fit.share_bound,
        card_free_bytes=card_fit.free_read_bytes,
        settings=launch_settings(plan.role, rerank_mode, meta, model_path, engine=engine),
        server_binary=str(binary),
        engine=str(engine.name),
        read_bytes_per_s=measured_read_rate(model_path),
    )
    launch = replace(launch, swap_extras=engine.swap_extras(launch))
    on_cpu = one_pool and _weights_on_cpu(engine, layers)
    held_bytes, checkpoint_bytes = _held_host_memory(
        engine,
        MemoryRequest(
            model_path=model_path,
            ctx=ctx,
            slots=slots,
            gpu_layers=layers,
            flash_attn=_role_flash(plan.role, rerank_mode, engine=engine, on_cpu=on_cpu),
            kv_cache_type=_role_kv_cache_type(plan.role, engine=engine),
            mmproj_path=mmproj,
            # The parser counts cards only from a ratio, so a tight split sizes on as many.
            tensor_split=plan.tensor_split or ((1,) * len(chosen) if len(chosen) > 1 else ()),
            batch_size=_pooled_batch_size(plan.role, rerank_mode, ctx),
            ubatch_size=ubatch,
            expert_offload=_role_expert_offload(model_path, engine=engine),
            disk_tensors=on_disk,
            mtp_layers=_role_mtp_layers(plan.role, model_path, engine=engine, slots=slots),
            on_cpu=on_cpu,
            role=plan.role,
        ),
        one_pool=one_pool,
        weights_bytes=on_disk.resident(weights_bytes),
    )
    return _LaunchDraft(
        launch=launch,
        spec=spec,
        request=request,
        engine=engine,
        held_bytes=held_bytes,
        checkpoint_bytes=checkpoint_bytes,
        card_fit=card_fit,
        keeps_prompts=keeps_prompts
        and (FLAG_CACHE_RAM in launch.argv or FLAG_CTX_CHECKPOINTS in launch.argv),
    )


def build_single_role_launch(
    role: WorkerRole, model_path: Path, *, engine: EngineAdapter, model_ref: str | None = None
) -> InstanceLaunch:
    """The launch the fleet would build for *role* serving *model_path*, alone.

    *model_ref* names an installed model; a file with none is named by its path.

    One construction path. The self-check used to assemble its own beside this
    one and the two disagreed on slot count, on the context that follows from it,
    on device pinning and on the tensor split, so a green check proved nothing
    about the launch serving actually performs, and a red one could be a
    configuration serving would never have chosen.

    Placement is the planner's, on the devices the plan snapshot holds, so the
    check runs on the card the role would really land on. A role that the saved
    placement puts on the CPU is checked on the CPU. A role with no entry, or an
    auto entry, gets the target that serving plans for it. A role with no entry in a
    placement that serving drops it for is refused with serving's error.
    """
    placement_json = active_config().placement
    spec = PlacementSpec.from_json(placement_json) if placement_json else None
    if spec is not None:
        refuse_role_without_entry(spec, role)
    entry = spec.roles.get(role) if spec is not None else None
    binary = engine.binary()
    with _one_engine_per_pass(engine=engine):
        target = (
            _runnable_target(engine)
            if entry is None or entry.target is RoleTarget.AUTO
            else entry.device_target
        )
        devices = _plan_devices(binary, engine)
        if spec is not None:
            refused = _unusable_targets(spec, {role: model_path.as_posix()}, {role: engine})
            if refused:
                raise TargetRefusedError(refused)
        by_index = {d.index: d for d in devices}
        # The whole machine, since nothing else is resident during a self-check.
        placed = (min(by_index),) if by_index and target is RoleTarget.GPU else ()
        plan = InstancePlan(role=role, devices=placed, target=target)
        return _launch_for(
            plan,
            model_ref or str(model_path),
            by_index,
            unified_budget=_unified_memory_budget(devices, engine),
            model_path=model_path,
            engine=engine,
        )


def resolve_devices(binary: Path, engine: EngineAdapter) -> list[FleetDevice]:
    """Enumerate devices in the binary's index space (or Vulkan VRAM), through the read cache."""
    return _read_device_cache.get(binary, engine).devices


# The visibility variable each vendor's runtime reads, named in the warning so
# the reader checks the one that applies to the card they actually have.
_VENDOR_VISIBILITY_HINT = {
    "NVIDIA": CUDA_VISIBLE_VAR,
    "AMD": f"{ROCR_VISIBLE_VAR} / {HIP_VISIBLE_VAR}",
    "Intel": ONEAPI_SELECTOR_VAR,
}


def _warn_gpu_present_but_unenumerated(binary: Path, engine: EngineAdapter) -> None:
    """Say so when the host has a GPU the engine did not list.

    Previously asked only whether an NVIDIA card was present, so an AMD or Intel
    host whose engine enumerated nothing produced the identical symptom, a fleet
    quietly planned for CPU, and said nothing. The vendor lookup is the same one
    the Vulkan ICD rules use, and it works on Windows as well as Linux.
    """
    from lilbee.providers.fleet.gpu_hardware import (
        installed_gpu_vendor_ids,
        undriven_gpu_vendor_ids,
    )
    from lilbee.providers.fleet.gpu_select import PCIVendorID

    present = installed_gpu_vendor_ids()
    names = sorted(v.label for v in PCIVendorID if v in present)
    if not names:
        undriven = undriven_gpu_vendor_ids()
        idle = sorted(v.label for v in PCIVendorID if v in undriven)
        if idle:
            log.warning(
                "The %s GPU on this host has no kernel driver loaded, so the engine "
                "cannot use it. Placement falls back to shared-memory mode. Load the "
                "GPU's kernel driver and start lilbee again.",
                " and ".join(idle),
            )
        return
    hints = sorted(
        {_VENDOR_VISIBILITY_HINT[name] for name in names if name in _VENDOR_VISIBILITY_HINT}
    )
    log.warning(
        "This host has a %s GPU but the engine's device probe (%s --list-devices) "
        "reported none; placement is falling back to shared-memory mode with unpinned "
        "GPUs. Check the GPU driver, %s, and that this %s build supports "
        "that GPU.",
        " and ".join(names),
        binary,
        " / ".join(hints) if hints else "the vendor's visibility variable",
        engine_label(engine),
    )


@dataclass(frozen=True)
class DeviceReading:
    """What one ``--list-devices`` run answered, as the whole fleet reads it.

    The device list and the backend are independent answers. When the engine never
    spoke the protocol but the host's Vulkan loader supplies devices, the reading
    carries those devices with an ``unknown`` backend, so a client can see a
    non-empty GPU list beside ``engine_backend: "unknown"``.
    """

    devices: list[FleetDevice]
    # The backend the engine selected, UNKNOWN when it never answered. Not
    # derivable from ``devices``: an empty list is a CPU host and a failed probe
    # alike, and only the engine can say which.
    backend: EngineBackend
    # The engine listed GPUs and lilbee rejected all of them, so the plan is
    # CPU-shaped while the engine would still choose one of those devices.
    refused_all: bool = False
    # The engine has a device listing and did not answer it. An engine with no listing
    # never sets this: its empty answer is not a failed probe.
    unanswered: bool = False


def _loader_devices(vendors: frozenset[PCIVendorID] | None) -> list[FleetDevice]:
    """The Vulkan loader's cards: all of them, or only those of *vendors*."""
    from lilbee.providers.fleet.gpu_select import integrated_vulkan_indices

    integrated = integrated_vulkan_indices()
    return [
        FleetDevice(
            VULKAN_BACKEND,
            d.index,
            # An all-vendor read has no name: only a UUID or a bus address says which card.
            d.device_name if vendors else "",
            d.vram_bytes,
            d.vram_bytes if d.free_bytes is None else d.free_bytes,
            unified=d.index in integrated,
            from_loader=True,
            uuid=d.nvidia_uuid,
            pci=d.pci_address,
        )
        for d in vulkan_adapters_of(vendors)
    ]


def _read_devices(binary: Path, engine: EngineAdapter) -> DeviceReading:
    """Enumerate devices, the selected backend, and whether every GPU was refused.

    One function because all three answers come from one ``--list-devices`` run,
    and that run costs a subprocess against a driver that may be wedged. Asking
    twice would pay it twice.

    The binary's ``--list-devices`` is authoritative, including when it lists
    nothing: it prints every non-CPU device it can use, so an empty list means
    the engine has no usable GPU rather than that we failed to look. The Vulkan
    VRAM probe is consulted only when the binary produced no output at all, and
    it reports the same index space. A
    probe that times out raises instead (a wedged GPU driver); falling through
    to the in-process Vulkan probe there could hang this thread unkillably.
    """
    from lilbee.providers.fleet.cuda_runtime import assert_cuda_devices_usable
    from lilbee.providers.fleet.gpu_hardware import installed_gpu_vendor_ids
    from lilbee.providers.fleet.rocm_runtime import assert_rocm_devices_usable

    probe = engine.discover_devices(binary)
    # An engine that answered but listed no device while a GPU is physically
    # present may be hitting a transient init error (the card momentarily held by
    # another process, e.g. an embedder served alongside -- the "ggml_cuda_init:
    # initialization error" symptom). Re-probe before treating the empty list as
    # fatal; a persistently empty list still hits the fail-loud asserts below.
    # The engine identity a plan snapshot carries does not cover this: the binary
    # is the same one across a transient init error, so only asking again tells it
    # apart from a host whose engine has no usable GPU.
    for _ in range(_DEVICE_PROBE_EMPTY_RETRIES):
        if probe.devices or not probe.spoke_protocol or not installed_gpu_vendor_ids():
            break
        time.sleep(_DEVICE_PROBE_EMPTY_RETRY_DELAY_S)
        probe = engine.discover_devices(binary)
    devices = probe.devices
    # A GPU build that links a runtime it cannot serve the host's GPU with must
    # fail loud, not silently fall back to CPU (the Vulkan VRAM probe below
    # would mask it). Only when the engine actually answered, though: a binary
    # that does not support --list-devices enumerated nothing because it was
    # never asked, and accusing its driver of failing would be wrong and fatal.
    if probe.spoke_protocol:
        assert_cuda_devices_usable(binary, devices, probe.output)
        assert_rocm_devices_usable(binary, devices, probe.output)
    if not devices and probe.spoke_protocol:
        _warn_gpu_present_but_unenumerated(binary, engine)
    if not devices and not probe.spoke_protocol:
        # Only when the binary never answered the question. An engine that ran
        # and listed nothing is reporting a fact, not a gap: believing the host
        # loader instead invents devices the engine cannot see. A CPU-only build
        # on a desktop with mesa is the clearest case, and the cost is not merely
        # a wrong device list. The fleet is planned onto GPUs, the pins are
        # no-ops, the shared-RAM guard is off because devices looked non-empty,
        # and every role then loads its full weights into system RAM while
        # running on the CPU anyway.
        #
        # Keyed on the exit code and the header rather than on there being no
        # output at all: the probe merges stderr into stdout, so a build that
        # predates --list-devices prints usage text and would otherwise be read
        # as an authoritative "no GPUs here".
        devices = _loader_devices(engine.gpu_vendors)
        if devices and probe.has_listing:
            log.warning(
                "The engine's device probe returned nothing, so placement is using "
                "the host's Vulkan loader instead and found %d device(s). If the "
                "engine has no Vulkan backend it will run on CPU regardless; set %s "
                "to override the engine location if that is wrong.",
                len(devices),
                "LILBEE_ENGINE_DIR",
            )
    return DeviceReading(
        devices,
        probe.backend,
        probe.refused_all,
        unanswered=probe.has_listing and not probe.spoke_protocol and not probe.devices,
    )


# One good probe of the llama.cpp CPU pack costs about 0.07 s (median of 10 on an idle
# 32-core host, load under 2), far under the 2 s window. The sizing reads of one sync
# can therefore fall in separate windows and each pay a probe that costs this little.
_DEVICE_PROBE_TTL_S = 2.0
# A failed probe is cached much longer than a good one: each retry against a
# wedged GPU driver costs a full probe timeout, so a per-poll retry would stall
# every placement read for a minute at a time.
_DEVICE_PROBE_FAILURE_TTL_S = 60.0
# How long a plan read holds off re-probing an engine whose restate probe raised.
# The same order as the read cache's failure TTL and for the same reason (the
# retry ladder costs a full probe timeout), but a separate knob: the read cache
# bounds how long a wedged driver goes un-re-probed by view reads, this one how
# long a stale plan snapshot stays stale.
_PLAN_RESTATE_FAILURE_WAIT_S = 60.0
# An engine that lists no device on a GPU host may be hitting a transient GPU-init
# error (the card momentarily held by another process); re-probe before treating
# the empty list as fatal. A GPU driver still initializing at boot, ordinary under
# systemd or right after a container gains a device, answers the same way, and the
# plan snapshot is not retaken until a full teardown, so an empty first answer would
# decide the daemon's whole run. This one ladder (at most 5 probes and 2 s) is the
# only retry; it costs that only on a host that has a card the engine could not see.
_DEVICE_PROBE_EMPTY_RETRIES = 4
_DEVICE_PROBE_EMPTY_RETRY_DELAY_S = 0.5
# Stands in for the engine binary's identity on a host that has none, so "no
# engine yet" and "an engine at last" are different identities.
_NO_ENGINE_BINARY = "no-engine"


class _ReadDeviceCache:
    """Short-TTL device-probe cache for the read/view path and for sizing.

    The ingest sizing (the pool size, the fan-out plan, the admission) and the
    GPU count read through it as well, so one probe answers all of them.

    Not a ``cachetools.TTLCache``: it caches the *failure* too, under its own
    longer TTL, and re-raises it. A memoizing cache stores return values only,
    so a failing probe would re-spawn the subprocess on every placement read.

    Inspecting placement (GET placement/gpus, preview, ``placement show``)
    resolves devices on every call, which spawns a ``llama-server --list-devices``
    subprocess; a brief TTL collapses a burst of reads onto one probe. A probe
    failure is cached too (with its own TTL) and re-raised to every read in the
    window. The launch path is never served from here -- it sizes against the
    clean-box plan snapshot below (captured after stale-server reaping).

    An entry also carries the identity of the binary that answered, so it cannot
    describe an engine that has since been installed or upgraded in place.
    """

    def __init__(self, ttl_s: float, failure_ttl_s: float) -> None:
        self._ttl_s = ttl_s
        self._failure_ttl_s = failure_ttl_s
        self._lock = threading.Lock()
        self._at: float | None = None
        self._engine: str | None = None
        self._reading: DeviceReading | None = None
        self._failure: ProviderError | None = None

    def _is_fresh(self, engine: str) -> bool:
        """Whether the entry in hand answers for *engine* and is still inside its TTL."""
        ttl = self._ttl_s if self._failure is None else self._failure_ttl_s
        return self._at is not None and self._engine == engine and time.monotonic() - self._at < ttl

    def get(self, binary: Path, engine: EngineAdapter) -> DeviceReading:
        identity = engine_binary_identity(binary)
        with self._lock:
            fresh = self._is_fresh(identity)
            if fresh and self._failure is not None:
                # A raise keeps the old traceback behind the new frames, so each read starts clean.
                raise self._failure.with_traceback(None)
            if self._reading is None or not fresh:
                self._engine = identity
                self._at = None
                try:
                    self._reading = _read_devices(binary, engine)
                except (EngineDllMissingError, EngineIllegalInstructionError):
                    # Fixed without a new binary (the runtime is installed), so never remembered.
                    raise
                except ProviderError as exc:
                    self._reading = None
                    self._failure = exc
                    self._at = time.monotonic()
                    raise
                self._failure = None
                self._at = time.monotonic()
            return self._reading

    def last_devices(self) -> tuple[FleetDevice, ...] | None:
        """The devices of the last reading, None before one; takes no lock, so never waits."""
        reading = self._reading
        return None if reading is None else tuple(reading.devices)

    def remember(self, binary: Path, reading: DeviceReading) -> None:
        """Keep *reading*, just taken from *binary*, as the answer inside the TTL."""
        identity = engine_binary_identity(binary)
        with self._lock:
            self._engine = identity
            self._reading = reading
            self._failure = None
            self._at = time.monotonic()

    def recent_empty(self, binary: Path) -> DeviceReading | None:
        """The fresh reading of *binary* when it listed no device, else ``None``.

        Only an empty reading is handed back. It has no free memory to go stale,
        and repeating it costs a whole retry ladder. A reading with devices carries
        free memory and is never reused here.
        """
        identity = engine_binary_identity(binary)
        with self._lock:
            reading = self._reading
            if reading is None or reading.devices:
                return None
            return reading if self._is_fresh(identity) else None

    def clear(self) -> None:
        with self._lock:
            self._at = None
            self._engine = None
            self._reading = None
            self._failure = None


_read_device_cache = _ReadDeviceCache(_DEVICE_PROBE_TTL_S, _DEVICE_PROBE_FAILURE_TTL_S)


def clear_read_device_cache() -> None:
    """Drop the read-path device probe cache (e.g. after the fleet is reconfigured).

    Also drops what the host's Vulkan loader told us about device types and bus addresses, which is
    otherwise held for the process lifetime and would survive a driver reload or
    an eGPU being plugged in.
    """
    from lilbee.providers.fleet.gpu_select import (
        integrated_vulkan_indices,
        vulkan_addresses_by_name,
        vulkan_device_types_by_name,
    )

    _read_device_cache.clear()
    vulkan_addresses_by_name.cache_clear()
    vulkan_device_types_by_name.cache_clear()
    integrated_vulkan_indices.cache_clear()


@dataclass(frozen=True)
class _PlanProbe:
    """Clean-box memory snapshot every plan is sized against.

    Captured once, right after stale-server reaping and before the first build,
    when nothing lilbee owns is loaded. Reloads re-plan against this same
    snapshot instead of re-probing: a live probe under a loaded fleet reports
    our own residency as unavailable, which would shrink chat context and slot
    counts, widen splits, and (on a unified-memory host) evict roles outright.
    Launches stay a pure function of config + hardware + this snapshot, so the
    reload diff restarts only real changes. Cleared on full fleet teardown so
    the next boot probes the clean box afresh.
    """

    devices: tuple[FleetDevice, ...]
    # What one role may size its ctx and slots against, already scaled by
    # cfg.gpu_memory_fraction. System memory only on a host with no GPU.
    sizing_budget: int
    free_system: int
    # The engine binary that answered the probe. A snapshot is only an answer
    # about the binary it was taken against.
    engine: str
    # The engine listed GPUs and lilbee rejected all of them, so the plan is
    # CPU-shaped while the engine would still choose one of those devices.
    engine_devices_all_refused: bool = False
    # The backend the engine selected when this snapshot was taken.
    backend: EngineBackend = EngineBackend.UNKNOWN


# Re-reads a plan snapshot against the hardware, or answers ``None`` when the
# probe could not run.
_Restate: TypeAlias = "Callable[[_PlanProbe], _PlanProbe | None]"
PlanReading: TypeAlias = "Mapping[str, _PlanProbe]"
"""The devices and the free memory that one start read, by engine name."""


class _PlanProbeStore:
    """Holds each engine's captured plan snapshot; a single instance below (no bare global).

    Every write names the engine it answers for, so one engine's read cannot
    replace another's.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._probes: dict[str, _PlanProbe] = {}
        # When the restate of each engine identity last raised.
        self._failed: dict[str, float] = {}
        # Held across the probe a restate runs, so a burst of reads after an
        # engine swap pays one probe. Private, and never taken outside this
        # class, so no caller can hold it across a probe of its own. Separate
        # from _lock, which must never be held across a subprocess.
        self._restate_lock = threading.Lock()

    def capture(self, probes: Mapping[str, _PlanProbe]) -> None:
        """Replace every snapshot with *probes*, read together on a clean box."""
        with self._lock:
            self._probes = dict(probes)
            self._failed = {}

    def set(self, name: str, probe: _PlanProbe) -> None:
        with self._lock:
            self._probes[name] = probe
            self._failed.pop(probe.engine, None)

    def get(self, name: str) -> _PlanProbe | None:
        with self._lock:
            return self._probes.get(name)

    def seed_for(self, name: str) -> _PlanProbe | None:
        """The engine's own snapshot, else any engine's: the clean figures belong to the host."""
        with self._lock:
            return self._probes.get(name) or next(iter(self._probes.values()), None)

    def any_devices(self) -> tuple[FleetDevice, ...]:
        """The devices of any snapshot, whatever binary it answers for."""
        with self._lock:
            return next((probe.devices for probe in self._probes.values()), ())

    def captured(self) -> bool:
        with self._lock:
            return bool(self._probes)

    def note_failed_probe(self, engine: str) -> None:
        """Record that the restate against *engine* could not probe."""
        with self._lock:
            self._failed[engine] = time.monotonic()

    def probe_failed_recently(self, engine: str) -> bool:
        """Whether a restate against *engine* raised inside the failure wait."""
        with self._lock:
            failed_at = self._failed.get(engine)
        return failed_at is not None and time.monotonic() - failed_at < _PLAN_RESTATE_FAILURE_WAIT_S

    def restate(self, restate: _Restate, name: str, engine: str) -> None:
        """Re-read the snapshot of *name* with *restate*, whatever binary it answers for now."""
        with self._restate_lock:
            probe = self.seed_for(name)
            if probe is not None:
                self._store_restated(name, probe, restate, engine)

    def restate_if_stale(self, restate: _Restate, name: str, engine: str) -> _PlanProbe | None:
        """The snapshot of *name*, re-read with *restate* first when it answers for another binary.

        The staleness and the failure wait are re-checked under the lock, so a
        burst of stale reads pays one probe and the rest take its answer.
        """
        with self._restate_lock:
            own = self.get(name)
            if own is not None and own.engine == engine:
                return own
            seed = self.seed_for(name)
            if seed is None or self.probe_failed_recently(engine):
                return seed
            return self._store_restated(name, seed, restate, engine)

    def _store_restated(
        self, name: str, probe: _PlanProbe, restate: _Restate, engine: str
    ) -> _PlanProbe:
        """Store *probe* restated, or keep it and hold off re-probing *engine* for a while.

        A probe that raised is not an answer about *engine*, so the snapshot keeps
        the identity that did answer for it and the failure is recorded instead.
        """
        fresh = restate(probe)
        if fresh is None:
            self.note_failed_probe(engine)
            return probe
        self.set(name, fresh)
        return fresh

    def clear(self) -> None:
        with self._lock:
            self._probes = {}
            self._failed = {}


_plan_probe_store = _PlanProbeStore()


# Where the ladder stops. Sized for chat, below which the answers are too short
# to be useful, so a role that still will not load here has a real problem the
# planner cannot size its way out of and the failure should surface. Roles whose
# window already sits under it (a small embedding context) are left alone rather
# than raised to meet it, so for them the ladder is a no-op and the failure
# surfaces after the one retry.
MIN_DOWNSHIFT_CTX = 4096


class _CtxDownshiftStore:
    """How many halvings each role's auto context has taken after a load OOM.

    An estimate that was too optimistic is only recoverable if the retry asks
    for something different. Halving the auto context does that, and keeping the
    count here rather than in the launch means the whole plan is re-predicted
    against the smaller number, including the placement it implies.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._steps: dict[WorkerRole, int] = {}
        # The last unshifted context each role was sized from, recorded as it is
        # applied. Deciding whether another halving would change anything needs
        # the number being halved, and this is the only place that sees it.
        self._base: dict[WorkerRole, int] = {}

    def steps(self, role: WorkerRole) -> int:
        with self._lock:
            return self._steps.get(role, 0)

    def note_base(self, role: WorkerRole, ctx: int) -> None:
        with self._lock:
            self._base[role] = ctx

    def base(self, role: WorkerRole) -> int | None:
        with self._lock:
            return self._base.get(role)

    def step(self, role: WorkerRole) -> int:
        with self._lock:
            taken = self._steps.get(role, 0) + 1
            self._steps[role] = taken
            return taken

    def clear(self, role: WorkerRole | None = None) -> None:
        with self._lock:
            if role is None:
                self._steps.clear()
                self._base.clear()
                return
            self._steps.pop(role, None)
            self._base.pop(role, None)


_ctx_downshift_store = _CtxDownshiftStore()


def apply_ctx_downshift(role: WorkerRole, ctx: int) -> int:
    """*ctx* halved once per downshift step recorded for *role*, floored.

    Never more than *ctx*. The floor is a stopping point, not a target: applied
    to a context already below it (a small embedding window, a model trained for
    2048 tokens) a bare floor would hand back a larger number, and the retry
    after a load OOM would ask for more memory than the launch that just ran out
    of it. Such a role simply has nothing to give back, and its failure surfaces
    after the one retry instead.

    A user's ``cfg.num_ctx`` pin is returned untouched: serving a window smaller
    than the one that was asked for, without being asked, is worse than failing
    to load and saying so.
    """
    if not _downshift_exempt(role):
        _ctx_downshift_store.note_base(role, ctx)
    return downshifted_ctx(role, ctx)


def downshifted_ctx(role: WorkerRole, ctx: int) -> int:
    """What :func:`apply_ctx_downshift` returns for *ctx*, with no record of *ctx* as the base.

    A caller that prices a launch it does not make (the pull verdict) reads the
    recorded steps here and leaves the base of the model that is loaded alone.
    """
    if _downshift_exempt(role):
        return ctx
    return _shifted(ctx, _ctx_downshift_store.steps(role))


def _downshift_exempt(role: WorkerRole) -> bool:
    """True for a chat under a ``cfg.num_ctx`` pin, which no downshift touches."""
    return role is WorkerRole.CHAT and active_config().num_ctx is not None


def _shifted(ctx: int, steps: int) -> int:
    """*ctx* halved *steps* times, never below the floor and never above *ctx*."""
    return min(ctx, max(MIN_DOWNSHIFT_CTX, ctx >> steps)) if steps else ctx


def record_ctx_downshift(role: WorkerRole) -> bool:
    """Take one downshift step for *role*; False when there is none left to take.

    False means the retry would ask for the same thing again, so the caller must
    surface the load failure instead of respawning an identical launch.
    """
    if _downshift_exempt(role):
        return False
    base = _ctx_downshift_store.base(role)
    if base is None:
        # Nothing has been sized for this role yet, so there is no number to
        # decide against. Allow one step rather than trusting that a plan always
        # runs first: an unbounded grant here would let a caller that never
        # sizes anything loop forever.
        if _ctx_downshift_store.steps(role):
            return False
        _ctx_downshift_store.step(role)
        return True
    steps = _ctx_downshift_store.steps(role)
    if _shifted(base, steps + 1) == _shifted(base, steps):
        return False
    _ctx_downshift_store.step(role)
    return True


def clear_ctx_downshift(role: WorkerRole | None = None) -> None:
    """Forget *role*'s recorded downshift, or every role's, back to full size.

    Called when a role's engine reports ready, which is proof the reduced plan
    loaded: keeping the reduction after that would carry a shrunken window into
    a machine that has since freed memory, or into a smaller model the user
    switched to, and would then refuse on its first failure with a budget it
    had already spent.
    """
    _ctx_downshift_store.clear(role)


def _probe_engine_devices(engine: EngineAdapter) -> DeviceReading:
    """Resolve the binary and enumerate devices.

    This is the wedge point: a missing binary raises NOT_FOUND, and a CUDA build
    that cannot init a GPU (a broken-runtime host) raises loud from resolve_devices
    rather than silently degrading. Device enumeration reads no residency, so it is
    safe to run while an incumbent engine is still up.

    A reading that listed no device, taken moments ago from this same binary, is
    reused: it already paid the whole retry ladder. A reading with devices is taken
    again, since its free memory is what a clean box changes.
    """
    binary = engine.binary()
    return _read_device_cache.recent_empty(binary) or _read_devices(binary, engine)


def assert_engine_probeable(engine: EngineAdapter) -> None:
    """Raise if the engine cannot be probed; capture no snapshot.

    A build precondition that must run BEFORE stopping a replaceable incumbent:
    it surfaces a wedged GPU probe or an unusable CUDA runtime without taking the
    residency-dependent memory snapshot (that belongs on the clean box, after the
    stop, in capture_plan_probe). The reading is kept in the read cache. When it
    listed no device, the follow-up capture reuses it instead of walking the retry
    ladder again; a reading with devices is taken again by the capture. Stopping an
    incumbent engine drops the reading, because the stop frees the card it held.
    """
    binary = engine.binary()
    _read_device_cache.remember(binary, _read_devices(binary, engine))


def _engine_identity(engine: EngineAdapter) -> str:
    """Identity of the engine binary a plan snapshot has to agree with.

    A host with no engine binary has an identity of its own, so a snapshot taken
    before the engine arrived never reads as one taken after.
    """
    try:
        return engine_binary_identity(engine.binary())
    except (ProviderError, OSError):
        return _NO_ENGINE_BINARY


@dataclass(frozen=True)
class _PlanPass:
    """One planning pass: its snapshot engine, and the binary each engine answered with."""

    snapshot_engine: EngineAdapter
    identities: dict[str, str]
    reading: PlanReading
    targets: dict[str, frozenset[RoleTarget]] = field(default_factory=dict)


# A pass reads the snapshot half a dozen times; resolving the identity per read let
# an engine that landed between two of them size the plan against one snapshot and
# place it against another.
_plan_pass: contextvars.ContextVar[_PlanPass | None] = contextvars.ContextVar(
    "lilbee_plan_pass", default=None
)


@contextmanager
def _one_engine_per_pass(
    *, engine: EngineAdapter, reading: PlanReading | None = None
) -> Iterator[None]:
    """Fix the snapshot engine of this planning pass, and one binary per engine in it.

    The pass plans on *reading* while it answers for that binary, else on the stored snapshot.

    Re-entrant: a nested pass keeps the outer one's choice, so a pass that calls
    another still plans against one engine. A snapshot that is stale when the
    pass opens is restated once, at the first read.
    """
    if _plan_pass.get() is not None:
        yield
        return
    token = _plan_pass.set(
        _PlanPass(engine, {engine.name: _engine_identity(engine)}, reading or {})
    )
    try:
        yield
    finally:
        _plan_pass.reset(token)


def _engine_targets(engine: EngineAdapter) -> frozenset[RoleTarget]:
    """The targets the engine's installed build runs on, asked once in a planning pass.

    The OpenVINO answer comes from a ``--list-devices`` run that can last a minute.
    """
    current = _plan_pass.get()
    if current is None:
        return engine.device_targets(engine.binary())
    if engine.name not in current.targets:
        current.targets[engine.name] = engine.device_targets(engine.binary())
    return current.targets[engine.name]


def _runnable_target(engine: EngineAdapter) -> RoleTarget:
    """The GPU for a role with no named target, or the CPU when the build lists no GPU.

    A build that lists the CPU and no GPU, such as OVMS without an Intel display, cannot
    run on the GPU. A build that lists neither (NPU only) keeps the GPU.
    """
    listed = _engine_targets(engine)
    cpu_only = RoleTarget.CPU in listed and RoleTarget.GPU not in listed
    return RoleTarget.CPU if cpu_only else RoleTarget.GPU


def _pass_engine_identity(engine: EngineAdapter) -> str:
    """The binary this read answers about: the one fixed in the pass, or the live one outside it."""
    current = _plan_pass.get()
    if current is None:
        return _engine_identity(engine)
    return current.identities.setdefault(engine.name, _engine_identity(engine))


def _probe_engine_devices_and_identity(engine: EngineAdapter) -> tuple[str, DeviceReading]:
    """The engine's reading, tagged with the identity read before the probe ran.

    The identity is read first so a binary replaced while the probe runs tags the
    answer with the binary that gave it, and the next read restates. The other
    order tags the outgoing binary's answer with the incoming binary.
    """
    return _engine_identity(engine), _probe_engine_devices(engine)


def capture_plan_probe(engines: Mapping[WorkerRole, EngineAdapter]) -> PlanReading:
    """Snapshot each engine's devices, and the memory once, for planning; only on a clean box.

    The caller holds the returned reading, which a close of another instance cannot clear.
    """
    distinct = distinct_engines(engines)
    free_system = model_cache.free_system_memory()
    probes: dict[str, _PlanProbe] = {}
    for engine in distinct:
        try:
            identity, reading = _probe_engine_devices_and_identity(engine)
        except (ProviderError, OSError, RuntimeError) as exc:
            if len(distinct) == 1:
                raise
            raise _engine_read_error(engine, exc) from exc
        probes[engine.name] = _PlanProbe(
            devices=tuple(reading.devices),
            sizing_budget=_device_sizing_budget(reading.devices),
            free_system=free_system,
            engine=identity,
            engine_devices_all_refused=reading.refused_all,
            backend=reading.backend,
        )
    _plan_probe_store.capture(probes)
    return probes


# How far two totals for one card may sit apart; the engine's listing runs a few
# hundred MiB under the driver's.
_SAME_CARD_WINDOW = 1024**3


def _structural(devices: Iterable[FleetDevice]) -> tuple[FleetDevice, ...]:
    """*devices* with the volatile free reading zeroed, so equality is structural.

    This probe runs while the fleet is resident, so its free figures are deflated
    by the very models a reload is about to stop; comparing or keying on them
    would read every reload as a hardware change.
    """
    return tuple(replace(d, free_bytes=0) for d in devices)


def refresh_plan_devices(engines: Mapping[WorkerRole, EngineAdapter]) -> None:
    """Re-read which devices exist for each engine, keeping the clean-box memory figures.

    The snapshot is captured once and only a full teardown clears it, so an eGPU
    unplugged, a driver reset, or a VM hot-remove left the fleet pinning a device
    that is no longer there and every rebuild replanning onto it.

    Only the structural half is restated. The memory figures are what make a
    reload plan the way the boot did, and re-taking them while the fleet is
    resident would charge it against itself, which is the whole reason the
    snapshot exists. So a card that survives the refresh keeps the snapshot's
    free figure; only a genuinely new card contributes a fresh one.

    A probe that cannot run keeps the previous device list: the last known one is
    a better answer than none, and the loud paths for an unreachable engine live
    in the build, not here. A reload asks to look again, so it probes even inside
    the failure wait that holds the read path off.
    """
    for engine in distinct_engines(engines):
        _plan_probe_store.restate(
            functools.partial(_restated, engine=engine), engine.name, _engine_identity(engine)
        )


def _restated(probe: _PlanProbe, *, engine: EngineAdapter) -> _PlanProbe | None:
    """*probe* re-read against the hardware, or ``None`` when the probe could not run."""
    clear_read_device_cache()
    try:
        identity, reading = _probe_engine_devices_and_identity(engine)
    except (ProviderError, OSError) as exc:
        log.debug("Device rediscovery could not run, keeping the previous list: %s", exc)
        return None
    devices = reading.devices
    if _structural(devices) == _structural(probe.devices):
        # The refusal answer is carried too: an engine that lists only devices
        # lilbee refuses probes as an empty list, which is structurally the same
        # as no GPU at all. Keeping the old binary's refusal here would leave the
        # CPU pin off and let ggml fall back onto the adapter just refused.
        return replace(
            probe,
            engine=identity,
            engine_devices_all_refused=reading.refused_all,
            backend=reading.backend,
        )
    log.info(
        "The set of GPUs changed since this fleet was planned (%d device(s) now, %d before); "
        "replanning against the ones that are here.",
        len(devices),
        len(probe.devices),
    )
    merged = tuple(
        replace(d, free_bytes=_carried_free(old, d))
        for d, old in zip(devices, _matched(probe.devices, devices), strict=True)
    )
    return _PlanProbe(
        devices=merged,
        sizing_budget=_device_sizing_budget(merged),
        free_system=probe.free_system,
        engine=identity,
        engine_devices_all_refused=reading.refused_all,
        backend=reading.backend,
    )


def _same_card(old: FleetDevice, new: FleetDevice) -> bool:
    """Whether two readings, on any backend, are one physical card."""
    # The UUID, else the bus address, decides when both sides have it; else name and total.
    if old.uuid and new.uuid:
        return old.uuid == new.uuid
    if old.pci and new.pci:
        return old.pci == new.pci
    return _reads_alike(old, new.name, new.total_bytes)


def _reads_alike(card: FleetDevice, name: str, total_bytes: int) -> bool:
    """Whether a card of *name* and *total_bytes* reads like *card*."""
    return card.name == name and abs(card.total_bytes - total_bytes) <= _SAME_CARD_WINDOW


def _told_apart(
    card: FleetDevice,
    hit: FleetDevice,
    planned: Sequence[FleetDevice],
    listed: Sequence[FleetDevice],
) -> bool:
    """Whether *hit* of the *listed* cards cannot stand for a card outside *planned*.

    A role that takes every card reading like *card* can have their free figures exchanged.
    """
    if (card.uuid and hit.uuid) or (card.pci and hit.pci):
        return True
    if (card.from_loader, card.backend, card.index) == (hit.from_loader, hit.backend, hit.index):
        return True
    held = sum(_reads_alike(card, other.name, other.total_bytes) for other in planned)
    if sum(_reads_alike(card, other.name, other.total_bytes) for other in listed) > held:
        return False
    host = vulkan_adapters_of(None)
    return sum(_reads_alike(card, other.device_name, other.vram_bytes) for other in host) <= held


def _matched(old: tuple[FleetDevice, ...], new: Sequence[FleetDevice]) -> list[FleetDevice | None]:
    """The snapshot card each card of *new* is, taking each snapshot card at most once."""
    unclaimed = list(old)
    in_slot = [_claim(unclaimed, card, same_slot=True) for card in new]
    return [
        hit if hit is not None else _claim(unclaimed, card, same_slot=False)
        for hit, card in zip(in_slot, new, strict=True)
    ]


def _claim(
    unclaimed: list[FleetDevice], card: FleetDevice, *, same_slot: bool
) -> FleetDevice | None:
    """Remove and return the first unclaimed snapshot card that *card* is, or ``None``."""
    hit = next(
        (
            old
            for old in unclaimed
            if _same_card(old, card)
            and (not same_slot or (old.backend, old.index) == (card.backend, card.index))
        ),
        None,
    )
    if hit is not None:
        unclaimed.remove(hit)
    return hit


def _carried_free(old: FleetDevice | None, new: FleetDevice) -> int:
    """The free figure *new* plans with: the snapshot card's, capped by its total."""
    return min(new.free_bytes if old is None else old.free_bytes, new.total_bytes)


def _held_probe(engine: EngineAdapter, reading: PlanReading) -> _PlanProbe | None:
    """What *reading* holds for *engine*, or None when its binary changed since."""
    probe = reading.get(engine.name)
    current = probe is not None and probe.engine == _pass_engine_identity(engine)
    return probe if current else None


def _current_plan_probe(engine: EngineAdapter) -> _PlanProbe | None:
    """The engine's own plan snapshot, restated first when its binary changed.

    The snapshot carries the identity of the binary that answered, so an engine
    installed or upgraded under a running serve re-probes on the next plan read.
    An engine with no snapshot yet reads the host once and keeps its clean figures.
    """
    current = _plan_pass.get()
    held = None if current is None else _held_probe(engine, current.reading)
    if held is not None:
        return held
    if not _plan_probe_store.captured():
        return None
    identity = _pass_engine_identity(engine)
    probe = _plan_probe_store.get(engine.name)
    if probe is not None and probe.engine == identity:
        return probe
    return _restate_plan_probe(identity, engine)


def _restate_plan_probe(identity: str, engine: EngineAdapter) -> _PlanProbe | None:
    """Restate the snapshot for the binary *identity*, once per burst of stale reads.

    An engine whose probe keeps raising is re-probed at most once per failure
    wait on this read path, so a broken binary costs the retry ladder
    occasionally rather than on every read. A reload restates through
    refresh_plan_devices instead, which probes every time.

    The wait is keyed on the binary's identity, which is a digest of its bytes,
    so a binary repaired in place is retried without a reload as soon as its
    content changes, whatever its stat fields do.
    """
    return _plan_probe_store.restate_if_stale(
        functools.partial(_restated, engine=engine), engine.name, identity
    )


def clear_plan_probe() -> None:
    """Drop the plan snapshot (full fleet teardown); the next build re-captures."""
    _plan_probe_store.clear()


def _no_device_pin(engine: EngineAdapter) -> tuple[str, ...]:
    """``("none",)`` when lilbee refused every GPU the engine offered.

    A cpu target needs no entry here: the adapter pairs it with the no-device name.

    Dropping a device from lilbee's view does not stop the engine using it. With
    no pin at all, ggml applies its own selection, and its fallback takes the
    first non-CPU adapter, which is exactly the paravirtual device just refused;
    with every layer offloaded by default the model then runs on it while
    placement budgeted against system RAM. Naming no device keeps the engine on
    the CPU the plan was shaped for.
    """
    probe = _current_plan_probe(engine)
    if probe is None or not probe.engine_devices_all_refused:
        return ()
    log.warning(
        "The engine listed GPU devices that lilbee will not plan onto, so it is being "
        "run on the CPU. Serving from one of them would be slower than the CPU or fail "
        "outright, and placement has been sized for system RAM."
    )
    return (NO_DEVICE,)


class CardNotListedError(ProviderError):
    """A role was planned on a card that its engine cannot be shown to list."""

    written_for_client = True


def _in_engine_reading(
    devices: tuple[FleetDevice, ...], engine: EngineAdapter, role: WorkerRole
) -> tuple[FleetDevice, ...]:
    """*devices* as *engine* itself read them, each paired by the card it is.

    An engine that lists no card reads none of its own, so the cards stay as given. Raises
    :class:`CardNotListedError`, worded as the refusal of *role*, when it lists some cards
    but not one of these, or nothing tells one of these from a card outside *devices* that
    reads like it: its pin could name another card. Every launch passes through here.
    """
    probe = _current_plan_probe(engine)
    if probe is None or not probe.devices:
        return devices
    hits = _matched(probe.devices, devices)
    unseen = [card.index for card, hit in zip(devices, hits, strict=True) if hit is None]
    if unseen:
        listed = [d.index for d in probe.devices]
        raise CardNotListedError(unseen_card_reason(role, engine.name, unseen, listed))
    paired = tuple(hit for hit in hits if hit is not None)
    alike = [
        card.index
        for card, hit in zip(devices, paired, strict=True)
        if not _told_apart(card, hit, devices, probe.devices)
    ]
    if alike:
        raise CardNotListedError(look_alike_card_reason(role, engine.name, alike))
    return paired


def _reserved_by_engine_index(
    reserved: Mapping[int, int],
    planned: tuple[FleetDevice, ...],
    chosen: tuple[FleetDevice, ...],
) -> dict[int, int]:
    """*reserved*, keyed by the fleet's index, re-keyed by the engine's index of each card."""
    return {
        own.index: reserved.get(card.index, 0) for card, own in zip(planned, chosen, strict=True)
    }


def _pinned_devices(
    chosen: tuple[FleetDevice, ...], plan: InstancePlan, engine: EngineAdapter
) -> tuple[FleetDevice, ...]:
    """The cards to pin *plan*'s launch to: none when *engine* itself lists no card.

    The planner may have put the role on a card that only another engine lists. An
    engine with no GPU backend ignores a CUDA or ROCm pin and runs on the CPU, so
    the pin only hides that; the role is left unpinned. Only the launch says so, in
    :func:`_log_roles_left_unpinned`, since the placement view builds launches too.
    """
    probe = _current_plan_probe(engine)
    if not chosen or probe is None or probe.devices or plan.target is RoleTarget.CPU:
        return chosen
    return ()


def _log_roles_left_unpinned(
    placement: Placement,
    by_index: dict[int, FleetDevice],
    engines: Mapping[WorkerRole, EngineAdapter],
) -> None:
    """Warn once for each role whose engine lists no card and so runs on the CPU.

    An engine whose cards were all refused is left out: its refusal notice says so.
    """
    told: set[WorkerRole] = set()
    for inst in placement.instances:
        engine = engines[inst.role]
        probe = _current_plan_probe(engine)
        if inst.role in told or probe is None or probe.engine_devices_all_refused:
            continue
        chosen = tuple(by_index[i] for i in inst.devices)
        if chosen and not _pinned_devices(chosen, inst, engine):
            told.add(inst.role)
            log.warning(
                "The %s engine lists no GPU, so the %s role runs on the CPU. "
                "Install a GPU build of the engine to run the role on a card.",
                engine.name,
                inst.role.value,
            )


def _plan_devices(binary: Path, engine: EngineAdapter) -> list[FleetDevice]:
    """Devices the plan paths size against: the snapshot, else a live probe."""
    probe = _current_plan_probe(engine)
    return list(probe.devices) if probe is not None else resolve_devices(binary, engine)


def plan_sizing_budget(engine: EngineAdapter, device: FleetDevice | None = None) -> int:
    """Usable memory for ctx/slot sizing: *device*'s own, else the snapshot, else live."""
    if device is not None:
        return int(device.total_bytes * active_config().gpu_memory_fraction)
    probe = _current_plan_probe(engine)
    if probe is not None:
        return probe.sizing_budget
    return _device_sizing_budget(_live_sizing_devices(engine))


def plan_sizing_is_unified(engine: EngineAdapter) -> bool:
    """Whether ctx sizing charges the shared-memory footprint rather than VRAM.

    True when no device has memory of its own -- an integrated GPU, an Apple
    Silicon Mac, or no GPU at all -- because there a model's would-be VRAM and
    its host bytes are the same memory, and charging only the VRAM half
    under-reports the load by everything it maps. The same test decides the pool
    placement charges against (:func:`_unified_memory_budget`).
    """
    probe = _current_plan_probe(engine)
    devices = list(probe.devices) if probe is not None else _live_sizing_devices(engine)
    return all(dev.unified for dev in devices)


def _device_sizing_budget(devices: Sequence[FleetDevice]) -> int:
    """Memory one role may size its ctx and slots against, in bytes.

    Read from the engine's own device report, which ran under the environment the
    servers will run under and states each device's memory whatever the backend.
    A host-memory read answers with system RAM on every host without an NVIDIA
    card, which gave a 24 GiB AMD card a budget the size of the machine, and on
    Apple Silicon it ignores that Metal will not allocate past
    ``recommendedMaxWorkingSetSize``, which is the figure the probe carries.

    The smallest device, since this is asked before placement has picked one;
    :func:`_launch_for` re-sizes against the card the role actually landed on.
    System memory when the engine reports no device at all, where the fleet runs on
    the CPU, and for a shared-memory OpenVINO GPU, which is charged as a CPU load.
    """
    sized = [d for d in devices if not (d.unified and d.backend == OPENVINO_BACKEND)]
    if sized:
        return int(min(d.total_bytes for d in sized) * active_config().gpu_memory_fraction)
    return int(model_cache.total_system_memory() * active_config().gpu_memory_fraction)


def _live_sizing_devices(engine: EngineAdapter) -> list[FleetDevice]:
    """Devices to size against with no plan snapshot; empty when none can be read."""
    try:
        return _read_device_cache.get(engine.binary(), engine).devices
    except (ProviderError, OSError):
        return []


def _plan_free_system_memory(engine: EngineAdapter) -> int:
    """Free system RAM the plan sizes against: the snapshot, else live."""
    probe = _current_plan_probe(engine)
    return probe.free_system if probe is not None else model_cache.free_system_memory()


def _unreported_bytes(role: WorkerRole, mmproj: Path | None) -> int:
    """Estimated bytes the engine allocates without printing a buffer line.

    A vision projector's weights: llama.cpp allocates them in clip's own loader,
    which prints a size but not the "buffer size = N MiB" shape the readback
    reads, so the report is short by exactly this and the self-check would warn
    on a load that was sized correctly.
    """
    if role not in _PROJECTOR_ROLES or mmproj is None:
        return 0
    try:
        return mmproj.stat().st_size
    except OSError:
        return 0


def _chat_no_mmap(weights_bytes: int, *, on_network_fs: bool = False) -> bool:
    """Whether the chat server should malloc its weights instead of mmapping them.

    Local disk mmaps: lazy page-fault paging gives a faster first token on a cold
    cache -- the common desktop first launch -- matching mmap-by-default engines.
    The no-mmap buffered full read only wins on an already-hot cache and it
    pessimizes cold start, so it is not worth defaulting on for local disk. A
    network filesystem still prefers the buffered read whenever the host copy
    fits, because mmap page faults served over the wire can wedge the loader in
    uninterruptible I/O (see ``_NO_MMAP_NETWORK_RAM_FRACTION``).
    """
    if not on_network_fs:
        return False
    return weights_bytes <= model_cache.total_system_memory() * _NO_MMAP_NETWORK_RAM_FRACTION


def _device_names(devices: tuple[FleetDevice, ...]) -> tuple[str, ...]:
    """``--device`` names for *devices*, empty when the backend pins through env.

    Vulkan and SYCL, because neither one's environment variable speaks the space
    the probe enumerated. Vulkan's indexes the raw loader enumeration while the
    names come from the engine's filtered list, so the two disagree wherever ggml
    drops or merges a device. SYCL's is not an index list at all but a selector
    over a backend runtime, so a device the engine calls ``SYCL1`` need not be
    Level Zero ordinal 1: OpenCL devices interleave, discarded devices shift the
    numbering, and multi-tile cards appear as sub-devices.

    ``--device`` sidesteps both by naming devices exactly as ``--list-devices``
    printed them, which is where these indices were read from. CUDA and ROCm
    keep composing their variables, which do share the probe's space.
    """
    if not devices or devices[0].backend not in _NAME_PINNED_BACKENDS:
        return ()
    if any(d.from_loader for d in devices):
        # These indices are raw loader ordinals, and --device speaks the engine's
        # own post-filter naming, so Vulkan1 here can name Vulkan0 there or
        # nothing at all. Sizing against them is still worth doing; pinning by
        # them is not. Left unpinned, ggml applies its own device selection,
        # which is the filtering lilbee is trying to agree with in the first
        # place. The env pin is not the answer either: it takes raw ordinals but
        # switches off the type filter, the support check and the dedup with them.
        return ()
    return tuple(f"{d.backend}{d.index}" for d in devices)


def _unified_memory_budget(devices: list[FleetDevice], engine: EngineAdapter) -> int | None:
    """Shared-RAM placement budget (free RAM minus the OS floor), or ``None``.

    ``None`` once any device has memory of its own, since dedicated VRAM is the
    constraint there rather than system RAM. A host whose only devices are
    integrated, and a host with no devices at all, both stay inside the system
    budget: their GPU memory is the system's memory.
    """
    # Only a device with memory of its own lifts the system-RAM constraint. An
    # integrated GPU or an Apple Silicon Mac reports a slice of the same RAM the
    # OS is using, so treating its total as headroom over-commits the machine by
    # roughly the whole system footprint.
    if any(not device.unified for device in devices):
        return None
    return _capped_by_device_memory(_free_system_budget(engine), devices)


def _free_system_budget(engine: EngineAdapter) -> int:
    """Free system memory less the OS floor: what a load into system memory may use."""
    return max(0, _plan_free_system_memory(engine) - model_cache.system_memory_floor())


class RoomShortfall(NamedTuple):
    """What launches need of one memory pool, and the smaller amount that is free there."""

    needed: int
    free: int


def room_shortfall(
    launches: Iterable[InstanceLaunch],
    unloaded: Iterable[InstanceLaunch],
    reading: PlanReading,
) -> RoomShortfall | None:
    """The first memory pool that cannot hold *launches* once *unloaded* load too, or None.

    A pool is one dedicated card or the system memory, with the free memory of *reading*.
    A pool that *reading* does not hold is not checked; one that reads 0 bytes free is
    full. *unloaded* are launches of a running engine that hold no memory yet.
    """
    probes = list(reading.values())
    devices = [device for probe in probes for device in probe.devices]
    room = {device_label(device): device.free_bytes for device in devices if not device.unified}
    if probes:
        room[_SYSTEM_POOL] = min(probe.free_system for probe in probes)
    shared = {device_label(device) for device in devices if device.unified}
    held = _need_by_pool(unloaded, shared)
    for pool, needed in _need_by_pool(launches, shared).items():
        free = room.get(pool)
        if free is not None and needed > free - held[pool]:
            return RoomShortfall(needed, max(0, free - held[pool]))
    return None


def _need_by_pool(launches: Iterable[InstanceLaunch], shared: Collection[str]) -> Counter[str]:
    """The most bytes *launches* hold in each pool at one time.

    The launches of two residency classes evict each other, so only the largest class counts.
    """
    classes: dict[str, Counter[str]] = {}
    for launch in launches:
        classes.setdefault(launch.swap_class, Counter()).update(_charge_by_pool(launch, shared))
    resident = classes.pop("", Counter())
    return resident + functools.reduce(operator.or_, classes.values(), Counter())


def _charge_by_pool(launch: InstanceLaunch, shared: Collection[str]) -> dict[str, int]:
    """*launch*'s charge on each dedicated card and its host bytes, else all on the system memory.

    *shared* names the devices whose memory is the system's. The estimate of the host caches
    is an upper limit, so it is not counted.
    """
    cards = {name: size for name, size in launch.est_vram_by_device.items() if name not in shared}
    if not cards:
        return {_SYSTEM_POOL: launch.est_vram_bytes}
    return {**cards, _SYSTEM_POOL: launch.est_host_bytes}


def _unified_admission_budget(devices: list[FleetDevice], engine: EngineAdapter) -> int | None:
    """Shared-RAM pool a role set is *admitted* against, or ``None`` if dedicated.

    Total installed RAM minus the OS floor, not what happens to be free. Sizing
    asks a different question and keeps using free RAM: how much context can be
    backed right now. Admission asks whether the machine can host this fleet at
    all, and the plan defines the whole intended residency, so charging it
    against a live figure refuses a 600 MB model on a box that is merely busy at
    the moment, which is what happened. The GPU path already charges total
    capacity for exactly this reason.

    The memory reserve of each loopback preset comes off as well: lilbee cannot read
    the memory of a server it did not start. Sizing leaves it alone, since a resident
    server is already missing from free RAM.
    """
    if _unified_memory_budget(devices, engine) is None:
        return None
    return _capped_by_device_memory(model_cache.host_memory_budget(), devices)


def _capped_by_device_memory(budget: int, devices: Sequence[FleetDevice]) -> int:
    """*budget*, never above what the devices can address between them.

    A shared-memory device still has a ceiling of its own: an integrated GPU
    addresses a fixed aperture of system RAM, and Metal will not allocate past
    ``recommendedMaxWorkingSetSize``. Both report that ceiling as their total, so
    a host budget derived from installed RAM promises memory the devices cannot
    reach. Unchanged where the engine reports no device, since the fleet is then
    running on the CPU and the host figure is the true one.
    """
    if not devices:
        return budget
    return min(budget, sum(d.total_bytes for d in devices))


def _device_capacity(devices: list[FleetDevice], charge_against_free: bool) -> dict[int, int]:
    """Per-device memory placement may charge against, keyed by device index.

    Every listed device is here: a row in the device list is a device a pin can name.

    A card's total is what it holds, not what is going spare. A compositor, a
    browser, or a training job sitting on VRAM is invisible in the total, and the
    usable fraction placement applies covers fragmentation and driver overhead
    rather than other tenants, so a plan fits on paper and OOMs at load.

    Free bytes answer that, but only where they mean "everyone else's residency":
    that is the clean-box snapshot, taken after stale servers are reaped and
    before anything is built. Read live on a warm box they also exclude the
    fleet's own models, and since a plan always describes the complete intended
    residency, charging them there would count the fleet against itself and
    report a running plan as unplaceable. Those callers keep the total.

    Placement applies its usable fraction to whatever this returns, so a card
    with a tenant keeps a proportional margin rather than being packed to its
    last free byte, where fragmentation is worst.
    """
    if not charge_against_free:
        return {d.index: d.total_bytes for d in devices}
    return {d.index: min(d.total_bytes, d.free_bytes) for d in devices}


def _held_outside(devices: Iterable[FleetDevice], capacity: Mapping[int, int]) -> dict[int, int]:
    """What other processes hold of each card: its total less the *capacity* to charge."""
    return {
        d.index: d.total_bytes - capacity[d.index]
        for d in devices
        if d.index in capacity and d.total_bytes > capacity[d.index]
    }


def _named_cards(spec: PlacementSpec | None) -> set[int]:
    """The card indexes *spec* pins a role to."""
    return {index for entry in (spec.roles.values() if spec else ()) for index in entry.devices}


def _auto_capacity(
    devices: list[FleetDevice], charge_against_free: bool, named: Collection[int] = ()
) -> dict[int, int]:
    """The capacity the auto planner may pack, plus the cards a pin names.

    A pin names any listed device, so :func:`_device_capacity` holds them all. The
    auto planner keeps to the devices :func:`packable_devices` allows.
    """
    packable = {d.index for d in packable_devices(devices)} | set(named)
    return {
        index: total
        for index, total in _device_capacity(devices, charge_against_free).items()
        if index in packable
    }


def packable_devices(devices: list[FleetDevice]) -> list[FleetDevice]:
    """The devices bin-packing may charge against.

    An integrated GPU's memory is the host's. Packing it beside a dedicated card
    promises the same RAM twice, once to its own budget and once to everything
    else on the machine, and its heap is often the larger number, so the packer
    prefers it: a 32 GiB shared heap outbids a 24 GiB card that actually has the
    memory. Where a dedicated device exists it is the one to serve from, and the
    integrated one is left to the shared-memory budget.

    A host with nothing but integrated devices keeps them. There is nothing else
    to serve from, and that path is governed by the system budget rather than by
    per-device packing.
    """
    dedicated = [d for d in devices if not d.unified]
    return dedicated or devices


def _resolve_placement(
    placement: PlacementSpec | None,
    inputs: list[ModelPlacementInput],
    model_refs: dict[WorkerRole, str],
    devices: list[FleetDevice],
    *,
    engines: Mapping[WorkerRole, EngineAdapter],
    unified_budget: int | None,
    host_cards: HostCards,
    charge_against_free: bool = False,
) -> Placement:
    """Resolve a Placement from the manual spec when set, else the auto planner."""
    estimate_peak = _peak_estimator(model_refs, engines, devices)
    capacity = _device_capacity(devices, charge_against_free)
    auto_cards = _auto_capacity(devices, charge_against_free)
    unpinnable = _roles_without_a_pin(inputs, devices, engines, unified_budget, host_cards)
    if placement is not None:
        refused = _unusable_targets(placement, model_refs, engines)
        if refused:
            raise TargetRefusedError(refused)
        off_card = _roles_pinned_off_their_card(placement, inputs, devices, engines)
        unreached = (*unpinnable, *off_card)
        pinned = {
            role: f"{role.value}: {_PIN_REFUSED}"
            for role in unreached
            if _targets_gpu(placement, role)
        }
        if pinned:
            if not placement.names_a_target:
                raise PlacementError(" ".join(pinned.values()))
            raise TargetRefusedError(pinned)
        auto_roles = frozenset(
            role
            for role, entry in placement.roles.items()
            if entry.device_target is RoleTarget.AUTO
        )

        def plan_auto(cards: dict[int, int], on_cards: frozenset[WorkerRole]) -> Placement:
            """The auto roles on *cards*, with the unified budget less the card roles."""
            charged = sum(m.est_vram_bytes * m.replicas for m in inputs if m.role in on_cards)
            budget = None if unified_budget is None else max(0, unified_budget - charged)
            placed = _auto_placement(
                [model for model in inputs if model.role in auto_roles],
                {index: room for index, room in cards.items() if index in auto_cards},
                devices,
                model_refs,
                engines=engines,
                estimate_peak=estimate_peak,
                unified_budget=budget,
                unpinnable=unpinnable,
                refuse_oversize=bool(on_cards) or _is_mixed(engines),
            )
            if on_cards:
                past_named = _auto_roles_past_named(placed, inputs, unpinnable, on_cards)
                if past_named:
                    raise TargetRefusedError(past_named)
            return placed

        placed = _with_run_locations(
            placement_from_spec(
                placement,
                tuple(model_refs),
                capacity,
                estimate_peak=estimate_peak,
                plan_auto=plan_auto,
                model_refs=model_refs,
                lost_card=_lost_card_wording(devices, host_cards),
                equal_split_roles=frozenset(m.role for m in inputs if m.equal_split_only),
                outside=_held_outside(devices, capacity),
            ),
            inputs,
            devices,
            engines,
        )
        cpu_present = _cpu_roles(placement).intersection(model_refs)
        if cpu_present:
            past_memory = _cpu_roles_past_memory(
                placement,
                inputs,
                _launching_instances(placed, inputs, model_refs, devices, engines=engines),
                unified=unified_budget is not None,
                swap_classes=placed.swap_classes,
            )
            if past_memory:
                raise TargetRefusedError(past_memory)
        return placed
    placed = _auto_placement(
        inputs,
        auto_cards,
        devices,
        model_refs,
        engines=engines,
        estimate_peak=estimate_peak,
        unified_budget=unified_budget,
        unpinnable=unpinnable,
        refuse_oversize=_is_mixed(engines),
    )
    return _with_run_locations(placed, inputs, devices, engines)


def _hidden_choice(devices: Sequence[FleetDevice]) -> IcdChoice | None:
    """The driver choice that hides hardware from a Vulkan engine, or ``None``."""
    from lilbee.providers.fleet.gpu_select import vulkan_icd_choice

    if not any(d.backend == VULKAN_BACKEND for d in devices):
        return None
    choice = vulkan_icd_choice()
    return choice if choice and choice.hidden else None


def _hidden_device_hint(devices: Sequence[FleetDevice]) -> str:
    """The sentence that explains a pin to hardware the launch hides, or empty."""
    choice = _hidden_choice(devices)
    return choice.hidden_sentence() if choice else ""


def _lost_card_wording(devices: Sequence[FleetDevice], host_cards: HostCards) -> LostCardWording:
    """The one wording of a role pinned to a card this machine lacks, for set and view."""

    def wording(role: WorkerRole, lost: Sequence[int]) -> str:
        return lost_card_reason(
            role,
            lost,
            [d.index for d in devices],
            on_host=host_cards.total,
            floor=host_cards.floor,
            hint=_hidden_device_hint(devices),
        )

    return wording


def _auto_roles_past_named(
    placed: Placement,
    inputs: Sequence[ModelPlacementInput],
    unpinnable: tuple[WorkerRole, ...],
    named: frozenset[WorkerRole],
) -> dict[WorkerRole, str]:
    """The reason for each auto role left out beside the *named* roles and the auto roles placed."""
    sizes = {model.role: model.est_vram_bytes for model in inputs}
    own_gpu = {model.role for model in inputs if model.own_gpu}
    holders = {*named, *(inst.role for inst in placed.instances)} - own_gpu
    beside = ", ".join(sorted(role.value for role in holders))
    return {
        role: f"{role.value}: needs {memory_size_text(sizes[role])}, which does not fit in the "
        f"memory left beside {beside}. Use a smaller model, or set its target to cpu."
        for role in placed.unplaceable_roles
        if role not in unpinnable
    }


def _auto_placement(
    inputs: list[ModelPlacementInput],
    cards: dict[int, int],
    devices: list[FleetDevice],
    model_refs: dict[WorkerRole, str],
    *,
    engines: Mapping[WorkerRole, EngineAdapter],
    estimate_peak: PeakEstimator,
    unified_budget: int | None,
    unpinnable: tuple[WorkerRole, ...],
    refuse_oversize: bool,
) -> Placement:
    """Plan *inputs* on *cards* (index to total bytes) with the auto planner.

    A role on its engine's own GPU holds no card.
    """
    own_gpu = [model for model in inputs if model.own_gpu]
    # The chat split's card count is decided against the room each card has left for chat,
    # the figure the launch sizes its context against, so placement and launch agree.
    # A split needs >=2 GPUs, so skip the chat model's gguf read entirely below that.
    chat_ctx_fit, chat_ctx_target = (
        _chat_split_ctx_objective(model_refs, engines)
        if len(cards) >= _MIN_SPLIT_GPUS
        else (None, 0)
    )
    placed = plan_placement(
        [model for model in inputs if model.role not in unpinnable and not model.own_gpu],
        list(cards.items()),
        estimate_peak=estimate_peak,
        unified_budget=unified_budget,
        chat_ctx_fit=chat_ctx_fit,
        chat_ctx_target=chat_ctx_target,
        budget_basis={d.index: _budget_basis(d) for d in devices if d.index in cards},
        refuse_oversize=refuse_oversize,
    )
    held_back = tuple(model.role for model in inputs if model.role in unpinnable)
    instances = tuple(
        InstancePlan(role=model.role, devices=(), replica=replica)
        for model in own_gpu
        for replica in range(model.replicas)
    )
    return replace(
        placed,
        instances=(*placed.instances, *instances),
        unplaceable_roles=(*placed.unplaceable_roles, *held_back),
    )


def _cpu_roles(spec: PlacementSpec | None) -> frozenset[WorkerRole]:
    """The roles *spec* puts on the CPU."""
    if spec is None:
        return frozenset()
    return frozenset(
        role for role, entry in spec.roles.items() if entry.device_target is RoleTarget.CPU
    )


def _with_run_locations(
    placed: Placement,
    inputs: Sequence[ModelPlacementInput],
    devices: Sequence[FleetDevice],
    engines: Mapping[WorkerRole, EngineAdapter],
) -> Placement:
    """*placed* with where each instance runs, and the roles no GPU or CPU can run.

    An engine that cannot use every one of *devices* and lists neither a GPU nor the CPU
    gets no server.
    """
    own_gpu = {model.role for model in inputs if model.own_gpu}
    instances: list[InstancePlan] = []
    refusals: dict[WorkerRole, str] = {}
    for inst in placed.instances:
        engine = engines[inst.role]
        if inst.target is not RoleTarget.GPU:
            runs_on = RunsOn.CPU if inst.target is RoleTarget.CPU else RunsOn.NPU
            instances.append(replace(inst, runs_on=runs_on))
        elif inst.devices:
            instances.append(replace(inst, runs_on=RunsOn.CARDS))
        elif _runnable_target(engine) is RoleTarget.CPU:
            instances.append(replace(inst, target=RoleTarget.CPU, runs_on=RunsOn.CPU))
        elif _runs_off_cards(engine, devices) and RoleTarget.GPU not in _engine_targets(engine):
            refusals[inst.role] = no_gpu_reason(inst.role, engine.name)
        else:
            runs_on = RunsOn.OWN_GPU if inst.role in own_gpu else RunsOn.SHARED_POOL
            instances.append(replace(inst, runs_on=runs_on))
    return replace(placed, instances=tuple(instances), role_refusals=refusals)


def _launching_instances(
    placed: Placement,
    inputs: list[ModelPlacementInput],
    model_refs: Mapping[WorkerRole, str],
    devices: list[FleetDevice],
    *,
    engines: Mapping[WorkerRole, EngineAdapter],
) -> list[InstancePlan]:
    """The instances of *placed* that get a server.

    A chat below the prompt floor gets none, nor does a chat on a card its engine lists as
    another card: the launch refuses it with the reason.
    """
    by_index = {d.index: d for d in devices}
    reserved = _non_chat_reservation(placed.instances, inputs, placed.swap_classes)

    def launches(inst: InstancePlan) -> bool:
        if inst.role is not WorkerRole.CHAT:
            return True
        try:
            launch = _draft_launch(
                inst,
                model_refs[inst.role],
                by_index,
                reserved_by_device=reserved,
                est_vram_bytes=0,
                engine=engines[inst.role],
            ).launch
        except CardNotListedError:
            return False
        return _unusable_chat_ctx_reason(launch, []) is None

    return [inst for inst in placed.instances if launches(inst)]


def _cpu_roles_past_memory(
    placement: PlacementSpec,
    inputs: Sequence[ModelPlacementInput],
    launching: Sequence[InstancePlan],
    *,
    unified: bool,
    swap_classes: tuple[frozenset[WorkerRole], ...] = (),
) -> dict[WorkerRole, str]:
    """The reason for each CPU role that system memory cannot hold.

    The bound is total system memory less what the card roles in *launching* commit:
    their host bytes, or on a card that shares system memory their whole footprint,
    which already holds the host bytes. A swap group commits its largest class, the
    members of one class added up, since one class is resident at a time. The CPU roles
    are taken in order and the first past the total is refused, with no fallback to a
    card. A CPU role that is not in *launching* adds no charge for the next one.
    """
    cpu = _cpu_roles(placement)
    sized = cpu.intersection(i.role for i in inputs)
    if not sized:
        return {}
    try:
        total = total_system_memory()
    except RuntimeError:
        return {
            role: f"{role.value}: the system memory of this machine cannot be read, so the CPU "
            "cannot be sized. Choose a GPU."
            for role in sorted(sized, key=lambda r: r.value)
        }
    by_role = {i.role: i for i in inputs}
    starts = {inst.role for inst in launching}
    # The engine's own GPU shares system memory, and a role moved to the CPU loads there.
    in_system_memory = {
        inst.role for inst in launching if inst.runs_on in (RunsOn.OWN_GPU, RunsOn.CPU)
    }

    def commit(role: WorkerRole) -> int:
        model = by_role[role]
        return model.est_vram_bytes if unified or role in in_system_memory else model.est_ram_bytes

    card_roles = [inst.role for inst in launching if inst.role not in cpu]
    swapped = [sum(commit(role) for role in card_roles if role in c) for c in swap_classes]
    held = sum(commit(role) for role in card_roles if role not in class_roles(swap_classes))
    held += max(swapped, default=0)
    refused: dict[WorkerRole, str] = {}
    for inp in inputs:
        if inp.role not in sized:
            continue
        need = inp.est_ram_bytes * placement.roles[inp.role].replicas
        if held + need > total:
            refused[inp.role] = (
                f"{inp.role.value}: the CPU needs {memory_size_text(need)} of system memory, "
                f"{memory_size_text(max(total - held, 0))} of {memory_size_text(total)} is left. "
                "Choose a smaller model or a GPU."
            )
        elif inp.role in starts:
            held += need
    return refused


def _targets_gpu(placement: PlacementSpec, role: WorkerRole) -> bool:
    """Whether *role* has an entry that needs a card; a role with no entry is refused later."""
    entry = placement.roles.get(role)
    return entry is not None and entry.device_target is RoleTarget.GPU


def _unusable_targets(
    placement: PlacementSpec,
    roles: Mapping[WorkerRole, str],
    engines: Mapping[WorkerRole, EngineAdapter],
) -> dict[WorkerRole, str]:
    """The reason for each role that names a target its engine's installed build cannot run on.

    A spec with no target key names none, so an old spec is never asked.
    """
    refused: dict[WorkerRole, str] = {}
    for role in roles:
        entry = placement.roles.get(role)
        if entry is None or entry.target is None or entry.target is RoleTarget.AUTO:
            continue
        engine = engines[role]
        targets = _engine_targets(engine)
        if entry.target not in targets:
            reason = _TARGET_REFUSED[entry.target] if targets else _NO_TARGET_REFUSED
            refused[role] = f"{role.value}: {reason}"
    return refused


def _roles_on_missing_cards(
    spec: PlacementSpec | None,
    roles: Mapping[WorkerRole, str],
    devices: list[FleetDevice],
    host_cards: HostCards,
) -> dict[WorkerRole, str]:
    """The reason for each role pinned to a card this machine lacks, in a spec that names a target.

    Such a spec never falls back to automatic placement, which could put a CPU role
    on a card, so the role on the missing card gets no server and the others launch.
    A spec with no target key keeps the fallback and names none.
    """
    if spec is None or not spec.names_a_target:
        return {}
    present = {d.index for d in devices}
    wording = _lost_card_wording(devices, host_cards)
    refused: dict[WorkerRole, str] = {}
    for role in roles:
        entry = spec.roles.get(role)
        if entry is None or entry.device_target is not RoleTarget.GPU:
            continue
        missing = [idx for idx in entry.devices if idx not in present]
        if missing:
            refused[role] = wording(role, missing)
    return refused


def _without_roles(
    inputs: list[ModelPlacementInput],
    model_refs: dict[WorkerRole, str],
    refused: Mapping[WorkerRole, str],
) -> tuple[list[ModelPlacementInput], dict[WorkerRole, str]]:
    """*inputs* and *model_refs* without the roles in *refused*."""
    return (
        [model for model in inputs if model.role not in refused],
        {role: ref for role, ref in model_refs.items() if role not in refused},
    )


class HostCards:
    """The cards on this host, counted by vendor against the engine's visible *devices*.

    One plan makes one value. Each count is read on first use and kept, so the gate
    and both refusal texts agree, and a plan that asks for neither reads nothing.
    """

    def __init__(self, devices: list[FleetDevice]) -> None:
        self._devices = devices

    @functools.cached_property
    def nvidia_driver(self) -> int:
        """The NVIDIA driver's own card count, zero when it lists none."""
        return nvidia_card_rows()

    @functools.cached_property
    def _counts(self) -> tuple[Counter[PCIVendorID | None], dict[PCIVendorID, int]]:
        """The visible cards and the tabled cards, each by vendor."""
        visible = Counter(self.vendor_of(device) for device in self._devices)
        in_tree = gpu_hardware.installed_gpu_counts()
        table = {vendor: in_tree[vendor] for vendor in PCIVendorID}
        table[PCIVendorID.NVIDIA] = max(in_tree[PCIVendorID.NVIDIA], self.nvidia_driver)
        return visible, table

    @functools.cached_property
    def total(self) -> int:
        """The cards of every vendor, each at the larger of its visible and tabled count.

        The table for NVIDIA is the driver when it answers, else the PCI tree. The table
        for every other vendor is the PCI tree. Without a table the count is the visible one.
        A visible card whose name gives no vendor fills a card the tables list and no
        visible card of a known vendor accounts for.
        """
        visible, table = self._counts
        counted = sum(max(visible[vendor], table[vendor]) for vendor in PCIVendorID)
        unseen = counted - sum(visible[vendor] for vendor in PCIVendorID)
        return counted + max(visible[None] - unseen, 0)

    @functools.cached_property
    def floor(self) -> bool:
        """Whether the total is a lower bound: a visible card's vendor has no table."""
        visible, table = self._counts
        return any(visible[vendor] and not table[vendor] for vendor in PCIVendorID)

    @functools.cached_property
    def said(self) -> str:
        """The total as a refusal states it, "at least N" when it is a lower bound."""
        return f"at least {self.total}" if self.floor else str(self.total)

    @staticmethod
    def vendor_of(device: FleetDevice) -> PCIVendorID | None:
        """The PCI vendor the device's util backend serves, None when its name gives none."""
        backend = resolve_backend(util_backend_name(device.backend, device.name))
        return backend.pci_vendor if backend else None


def _roles_without_a_pin(
    inputs: list[ModelPlacementInput],
    devices: list[FleetDevice],
    engines: Mapping[WorkerRole, EngineAdapter],
    unified_budget: int | None,
    host_cards: HostCards,
) -> tuple[WorkerRole, ...]:
    """Roles of a mixed plan on several discrete cards whose engine a pin cannot reach.

    The driver's count joins the visible count, so a mask that hides a card does not
    hide that the engines of the plan can land on different cards.
    """
    if unified_budget is not None or not devices or not _is_mixed(engines):
        return ()
    if max(len(devices), host_cards.nvidia_driver) < _MIN_SPLIT_GPUS:
        return ()
    return tuple(
        model.role
        for model in inputs
        if model.est_vram_bytes > 0
        and model.cards is None
        and not _pin_reaches(engines[model.role], devices)
    )


def _usable_cards(engine: EngineAdapter, devices: Sequence[FleetDevice]) -> list[FleetDevice]:
    """The cards of *devices* that *engine* can use."""
    vendors = engine.gpu_vendors
    if vendors is None:
        return list(devices)
    # A loader card can have no name, so its loader index says whose it is.
    theirs = (
        frozenset()
        if all(d.name for d in devices)
        else frozenset(adapter.index for adapter in vulkan_adapters_of(vendors))
    )
    return [
        d for d in devices if (HostCards.vendor_of(d) in vendors if d.name else d.index in theirs)
    ]


def _runs_off_cards(engine: EngineAdapter, devices: Sequence[FleetDevice]) -> bool:
    """Whether *engine* picks its own GPU and cannot use every one of *devices*."""
    return len(_usable_cards(engine, devices)) != len(devices)


def _roles_pinned_off_their_card(
    spec: PlacementSpec,
    inputs: Sequence[ModelPlacementInput],
    devices: Sequence[FleetDevice],
    engines: Mapping[WorkerRole, EngineAdapter],
) -> list[WorkerRole]:
    """Each role off the cards that *spec* pins to a card its engine may not start on."""
    off: list[WorkerRole] = []
    for model in inputs:
        entry = spec.roles.get(model.role)
        if model.cards is None or entry is None:
            continue
        engine = engines[model.role]
        usable = {card.index for card in _usable_cards(engine, devices)}
        started = {card.index for card in _start_cards(engine, devices)}
        if usable.intersection(entry.devices) - started:
            off.append(model.role)
    return off


def _start_cards(engine: EngineAdapter, devices: Sequence[FleetDevice]) -> list[FleetDevice]:
    """The cards of *devices* that *engine* is known to start on.

    Its only GPU. With more than one, the integrated one, which the engine numbers first.
    """
    usable = _usable_cards(engine, devices)
    if len(usable) > 1 or len(vulkan_adapters_of(engine.gpu_vendors or frozenset())) > 1:
        return [card for card in usable if card.unified]
    return usable


def _pin_reaches(engine: EngineAdapter, devices: list[FleetDevice]) -> bool:
    """Whether a pin to one of *devices* names the same card for a process of *engine*.

    An index means a card only in the backend it was read from, so the engine must
    report the backend of the plan's *devices*, and then take the pin by environment
    or by device name. The engine's own reading is asked for, since a planning pass
    answers every snapshot read about one engine.
    """
    try:
        reported = _read_device_cache.get(engine.binary(), engine).devices
    except (ProviderError, OSError, RuntimeError):
        return False
    if not reported or reported[0].backend != devices[0].backend:
        return False
    one = (devices[0],)
    return bool(visible_env(one)) or (engine.takes_device_names and bool(_device_names(one)))


def _placement_or_auto(
    placement: PlacementSpec | None,
    inputs: list[ModelPlacementInput],
    model_refs: dict[WorkerRole, str],
    devices: list[FleetDevice],
    *,
    engines: Mapping[WorkerRole, EngineAdapter],
    unified_budget: int | None,
    host_cards: HostCards,
    unpinned: Callable[[], tuple[list[ModelPlacementInput], dict[WorkerRole, str]]],
    charge_against_free: bool = False,
) -> tuple[Placement, bool, str]:
    """Resolve a saved spec, falling back to auto when it no longer fits the hardware.

    Returns the placement, whether the spec was the one applied, and the sentence that
    says why the spec was replaced (empty when it was not). Hardware moves
    under a saved placement: a card is removed, a driver stops enumerating a GPU, a
    container starts without one. Refusing to plan there takes chat, embed and
    ingest down over a pin set on hardware the host no longer has, so the fleet
    degrades to automatic placement and logs why. An interactive apply still fails
    loud (:func:`lilbee.app.placement.set_placement`), where the pin is what the
    caller just asked for and a silent substitution would be the surprise. A spec
    that names a device target also fails loud on a pin error: the target is a
    refusal to run anywhere else, and automatic placement would put that role on a
    card. A role with no entry, a role whose target the engine cannot run, a card role
    whose engine takes no pin, an auto role with no room beside the named roles, or a
    named role its card cannot hold in a spec that has a role off the cards, raises
    for :func:`_placement_that_runs` to refuse alone. A spec with no target key keeps
    the fallback for a card role whose engine takes no pin.
    """
    if placement is None:
        return (
            _resolve_placement(
                None,
                inputs,
                model_refs,
                devices,
                engines=engines,
                unified_budget=unified_budget,
                host_cards=host_cards,
                charge_against_free=charge_against_free,
            ),
            False,
            "",
        )
    try:
        return (
            _resolve_placement(
                placement,
                inputs,
                model_refs,
                devices,
                engines=engines,
                unified_budget=unified_budget,
                host_cards=host_cards,
                charge_against_free=charge_against_free,
            ),
            True,
            "",
        )
    except TargetRefusedError:
        raise
    except PlacementError as exc:
        refusal = recorded(exc)
        reason = full_text(refusal).rstrip(".")
    auto = _resolve_placement(
        None,
        *unpinned(),
        devices,
        engines=engines,
        unified_budget=unified_budget,
        host_cards=host_cards,
        charge_against_free=charge_against_free,
    )
    log.warning(
        "The saved GPU placement does not fit this hardware (%s); using automatic "
        "placement instead. %s",
        reason,
        " ".join(
            part
            for part in (
                dropped_pins_sentence(placement, auto, tuple(model_refs)),
                "Set a new placement to replace it.",
            )
            if part
        ),
    )
    return auto, False, refusal


def _placement_that_runs(
    spec: PlacementSpec | None,
    inputs: list[ModelPlacementInput],
    model_refs: dict[WorkerRole, str],
    devices: list[FleetDevice],
    *,
    engines: Mapping[WorkerRole, EngineAdapter],
    unified_budget: int | None,
    host_cards: HostCards,
    unpinned: Callable[[], _Sizing],
    charge_against_free: bool = False,
) -> tuple[Placement, bool, dict[WorkerRole, str], str]:
    """The placement the fleet runs for *spec*, whether it applied, and the roles it drops.

    The last item is the sentence that says why the automatic plan replaced *spec*.

    A role on a card this machine lacks or cannot hold it, on a target its engine
    cannot run, or on auto with no room beside the named roles gets no server and a
    reason; the others launch. Each refusal drops its roles and plans again, so the
    loop ends. The launch and the placement view both read this, so the view reports
    what runs. An interactive set does not read this: it raises the same reason.
    """
    refused = _roles_on_missing_cards(spec, model_refs, devices, host_cards)
    for refusal in refused.values():
        log.warning(full_text(refusal))

    def unpinned_left() -> tuple[list[ModelPlacementInput], dict[WorkerRole, str]]:
        bare_inputs, bare_refs, _reservation, _skipped = unpinned()
        return _without_roles(bare_inputs, bare_refs, refused)

    while True:
        try:
            placed, applied, replaced = _placement_or_auto(
                spec,
                *_without_roles(inputs, model_refs, refused),
                devices,
                engines=engines,
                unified_budget=unified_budget,
                host_cards=host_cards,
                unpinned=unpinned_left,
                charge_against_free=charge_against_free,
            )
        except TargetRefusedError as exc:
            refused = {**refused, **exc.reasons}
            for refusal in exc.reasons.values():
                log.warning(full_text(refusal))
        else:
            return placed, applied, refused, replaced


@dataclass(frozen=True)
class NoEngineRole:
    """A configured role whose model no installed engine loads, and why."""

    model: str
    notice: str


@dataclass(frozen=True)
class ResolvedPlacement:
    """Devices + resolved instance plans + model refs for the placement view."""

    devices: tuple[FleetDevice, ...]
    instances: tuple[InstancePlan, ...]
    unplaceable_roles: tuple[WorkerRole, ...]
    model_refs: dict[WorkerRole, str]
    # Roles placed anyway despite not fitting, with the shortfall in bytes. The
    # planner has always known this and only logged it, so a surface showed a
    # tight role as comfortably placed.
    tight_roles: dict[WorkerRole, int] = field(default_factory=dict)
    # The tight roles that the usable share, not the card, leaves tight.
    share_bound_roles: frozenset[WorkerRole] = frozenset()
    swap_classes: tuple[frozenset[WorkerRole], ...] = ()
    # False when a spec was given but did not fit the hardware, so these instances
    # are the auto planner's and a surface must not present them as the manual plan.
    spec_applied: bool = True
    # Roles the spec drops from the plan, each with its reason: the rest still run.
    refused_roles: dict[WorkerRole, str] = field(default_factory=dict)
    # Roles the plan places and the launch refuses, each with its reason; ``instances``
    # leaves them out, as the launch starts no server for them.
    unlaunched_roles: dict[WorkerRole, str] = field(default_factory=dict)
    # The sentence the launch logs for each role in ``unplaceable_roles``, made once
    # by the planner so a surface shows the same text.
    unplaceable_reasons: dict[WorkerRole, str] = field(default_factory=dict)
    # Roles configured but skipped because their model isn't installed (role -> ref).
    # Distinct from unplaceable_roles (installed but won't fit); lets a surface show
    # "not downloaded" instead of an empty table on a fresh install.
    skipped_not_installed: dict[WorkerRole, str] = field(default_factory=dict)
    # The backend the engine selected, which no surface may infer from ``devices``:
    # an empty list is a CPU host and a failed probe alike.
    engine_backend: EngineBackend = EngineBackend.UNKNOWN
    # The engine whose device probe did not answer; empty when it answered or has no listing.
    unanswered_engine: EngineName | None = None
    # Configured roles with no engine, left out of the plan (role -> model and notice).
    skipped_no_engine: dict[WorkerRole, NoEngineRole] = field(default_factory=dict)
    # The hardware the launch hides from the engine, so no row names it. ``None``
    # when nothing present is hidden.
    hidden: IcdChoice | None = None
    # Roles placed on the unknown-size reserve because no figure for the model was found.
    size_unknown_roles: tuple[WorkerRole, ...] = ()
    # What the planner charged one instance of each role, in bytes: its card memory, or its
    # system memory for a CPU role. The figure the launch and fit checks read.
    charged_bytes: dict[WorkerRole, int] = field(default_factory=dict)
    # Where each pinned role runs once the auto plan replaced a spec that did not fit.
    pins_dropped: str = ""
    # Why the auto plan replaced the spec: the sentence the interactive set raises.
    spec_replaced_reason: str = ""

    @property
    def co_tenants(self) -> frozenset[WorkerRole]:
        """Every role that runs in the shared swap process."""
        return class_roles(self.swap_classes)


@_one_warning_per_plan()
def resolve_placement_plan(
    placement: PlacementSpec | None,
    *,
    engines: Mapping[WorkerRole, EngineAdapter],
    no_engine_notices: Mapping[WorkerRole, str] | None = None,
    fall_back_to_auto: bool = False,
) -> ResolvedPlacement:
    """Resolve the placement for the view, asking each engine for its targets once."""
    with _one_engine_per_pass(engine=snapshot_engine(engines)):
        return _resolved_placement_plan(
            placement,
            engines=engines,
            no_engine_notices=no_engine_notices,
            fall_back_to_auto=fall_back_to_auto,
        )


def _resolved_placement_plan(
    placement: PlacementSpec | None,
    *,
    engines: Mapping[WorkerRole, EngineAdapter],
    no_engine_notices: Mapping[WorkerRole, str] | None = None,
    fall_back_to_auto: bool = False,
) -> ResolvedPlacement:
    """Probe devices and resolve the auto-or-manual placement, without launching.

    ``fall_back_to_auto`` reads *placement* as a saved setting rather than a
    request: one that no longer fits the hardware resolves to the auto plan with
    ``spec_applied`` False instead of raising.

    The reported backend comes from the same reading as the device list, not from
    :func:`engine_backend`. This path deliberately reports live hardware rather
    than the plan snapshot, so borrowing the snapshot's backend would pair a live
    device list with a backend read at fleet build.
    """
    engine = snapshot_engine(engines)
    binary = engine.binary()
    reading = _read_device_cache.get(binary, engine)
    devices = reading.devices
    unified_budget = _unified_memory_budget(devices, engine)
    cpu_roles = _cpu_roles(placement)
    inputs, model_refs, reservation, skipped_not_installed = _model_inputs_for_devices(
        None, devices, engines=engines, unified_budget=unified_budget, spec=placement
    )
    admission_budget = _unified_admission_budget(devices, engine)
    refused_roles: dict[WorkerRole, str] = {}
    spec_replaced_reason = ""
    host_cards = HostCards(devices)
    unpinned = _sized_without_pins(
        None,
        devices,
        (inputs, model_refs, reservation, skipped_not_installed),
        engines=engines,
        unified_budget=unified_budget,
    )
    if fall_back_to_auto:
        resolved, spec_applied, refused_roles, spec_replaced_reason = _placement_that_runs(
            placement,
            inputs,
            model_refs,
            devices,
            engines=engines,
            unified_budget=admission_budget,
            host_cards=host_cards,
            unpinned=unpinned,
        )
        if placement is not None and not spec_applied:
            resized = unpinned()
            if resized[0] is not inputs:
                inputs, model_refs, reservation, skipped_not_installed = resized
    else:
        resolved = _resolve_placement(
            placement,
            inputs,
            model_refs,
            devices,
            engines=engines,
            unified_budget=admission_budget,
            host_cards=host_cards,
        )
        spec_applied = placement is not None
    pins_dropped = (
        dropped_pins_sentence(placement, resolved, tuple(model_refs))
        if placement is not None and not spec_applied
        else ""
    )
    capacity = _auto_capacity(devices, False, _named_cards(placement))
    _, unlaunched, as_launched = _launches_and_refusals(
        resolved,
        inputs,
        model_refs,
        {d.index: d for d in devices},
        engines=engines,
        unified_budget=unified_budget,
        chat_reservation=reservation,
        capacity=capacity,
        clean_box=False,
    )
    unlaunched = {**resolved.role_refusals, **unlaunched}
    return ResolvedPlacement(
        pins_dropped=pins_dropped,
        spec_replaced_reason=spec_replaced_reason,
        devices=tuple(devices),
        instances=tuple(inst for inst in resolved.instances if inst.role not in unlaunched),
        unlaunched_roles=unlaunched,
        unplaceable_reasons=_unplaceable_reasons(
            resolved,
            model_refs,
            engines,
            inputs,
            devices,
            host_cards,
            unified_budget=admission_budget,
            capacity=capacity,
        ),
        unplaceable_roles=resolved.unplaceable_roles,
        model_refs=model_refs,
        swap_classes=resolved.swap_classes,
        skipped_not_installed=skipped_not_installed,
        spec_applied=spec_applied,
        refused_roles=refused_roles,
        tight_roles={
            role: shortfall
            for role, shortfall in as_launched.tight_roles.items()
            if role not in unlaunched
        },
        share_bound_roles=as_launched.share_bound,
        engine_backend=reading.backend,
        unanswered_engine=EngineName(engine.name) if reading.unanswered else None,
        hidden=_hidden_choice(devices),
        size_unknown_roles=tuple(inp.role for inp in inputs if not inp.size_known),
        charged_bytes={
            inp.role: inp.est_ram_bytes if inp.role in cpu_roles else inp.est_vram_bytes
            for inp in inputs
        },
        skipped_no_engine={
            role: NoEngineRole(ref, (no_engine_notices or {}).get(role, ""))
            for role, ref in _roles_without_engine(None, engines).items()
        },
    )


@dataclass(frozen=True)
class FleetPlan:
    """The servers to start, and the residency classes of the roles that share one swap process."""

    launches: tuple[InstanceLaunch, ...]
    swap_classes: tuple[frozenset[WorkerRole], ...] = ()
    # Configured roles left unplaced because their model isn't installed (role ->
    # ref), so the warm path can fail a not-installed chat with a named reason
    # instead of spinning the warm line forever.
    skipped_not_installed: dict[WorkerRole, str] = field(default_factory=dict)
    # Roles left unlaunched, each with its user-facing reason: a window below the
    # minimum grounded prompt, a device target the engine's build cannot run, or a
    # model the memory budget leaves no room for.
    refused_roles: dict[WorkerRole, str] = field(default_factory=dict)
    # Configured roles whose engine mapping has no engine (role -> ref); the plan
    # warns for each. Left out of the repr so a one-engine plan reads as it always did.
    skipped_no_engine: dict[WorkerRole, str] = field(default_factory=dict, repr=False)
    # The computer memory one server of each role commits, and the roles a start warns
    # about: the ones that load into system memory or a GPU that shares it.
    shared_bytes: dict[WorkerRole, int] = field(default_factory=dict, repr=False)
    warnable: frozenset[WorkerRole] = field(default=frozenset(), repr=False)

    @property
    def co_tenants(self) -> frozenset[WorkerRole]:
        """Every role that runs in the shared swap process."""
        return class_roles(self.swap_classes)


def _is_mixed(engines: Mapping[WorkerRole, EngineAdapter]) -> bool:
    """Whether the planned roles of *engines* run on more than one engine."""
    return len({engine.name for engine in _planned_engines(engines).values()}) > 1


def _log_refused_roles(
    placement: Placement,
    model_refs: dict[WorkerRole, str],
    engines: Mapping[WorkerRole, EngineAdapter],
    inputs: list[ModelPlacementInput],
    devices: list[FleetDevice],
    host_cards: HostCards,
    *,
    unified_budget: int | None,
    capacity: dict[int, int],
) -> dict[WorkerRole, str]:
    """Warn for each role that gets no server, and return each reason by role."""
    reasons = _unplaceable_reasons(
        placement,
        model_refs,
        engines,
        inputs,
        devices,
        host_cards,
        unified_budget=unified_budget,
        capacity=capacity,
    )
    for reason in reasons.values():
        log.warning("%s", full_text(reason))
    return reasons


def _unplaceable_reasons(
    placement: Placement,
    model_refs: dict[WorkerRole, str],
    engines: Mapping[WorkerRole, EngineAdapter],
    inputs: list[ModelPlacementInput],
    devices: list[FleetDevice],
    host_cards: HostCards,
    *,
    unified_budget: int | None,
    capacity: dict[int, int],
) -> dict[WorkerRole, str]:
    """The sentence for each role that gets no server, with its cause and the next step.

    On one pool the budget is the cause. On discrete cards the causes are checked
    in order: a pin that cannot reach the engine, a role larger than the largest
    card with no split that holds it, and a role with no room beside the others.
    """
    reasons: dict[WorkerRole, str] = {}
    if not placement.unplaceable_roles:
        return reasons
    mixed = _is_mixed(engines)
    unpinnable = _roles_without_a_pin(inputs, devices, engines, unified_budget, host_cards)
    charges = {model.role: model.est_vram_bytes for model in inputs}
    only = {model.role: model.cards for model in inputs if model.cards}
    on_cards = [role for role in placement.unplaceable_roles if role in charges]
    fits_alone = (
        _roles_that_fit_alone(on_cards, model_refs, engines, inputs, capacity)
        if unified_budget is None
        else set()
    )
    unsized = (
        {model.role for model in inputs if not model.size_known}
        if unified_budget is not None
        else set()
    )
    for role in placement.unplaceable_roles:
        mine = only.get(role)
        largest_usable = (
            max((size for idx, size in capacity.items() if not mine or idx in mine), default=0)
            * usable_vram_fraction()
        )
        room = max(
            (left for idx, left in placement.room_left.items() if not mine or idx in mine),
            default=0.0,
        )
        engine = engines[role].name
        model = f"{model_refs[role]} ({engine})" if mixed else model_refs[role]
        if unified_budget is not None and role in unsized:
            subject = f"the {role.value} model"
            if role is WorkerRole.CHAT:
                subject += " with its context"
            reasons[role] = (
                f"{role.value} model {model} does not fit available memory and will not be "
                f"served. {unknown_size_text(subject, charges[role])} Free up memory."
            )
        elif unified_budget is not None:
            reasons[role] = (
                f"{role.value} model {model} does not fit available memory and will not be "
                "served; free up memory or use a smaller model."
            )
        elif role in unpinnable:
            reasons[role] = (
                f"{role.value} model {model} will not be served: this computer has "
                f"{host_cards.said} GPUs and {engine} cannot be told which one to use. "
                "Use another engine for this role."
            )
        elif role not in fits_alone and (equal := _equal_split_refusal(role, inputs, placement)):
            reasons[role] = f"{role.value} model {model} {equal}"
        elif role not in fits_alone:
            reasons[role] = (
                f"{role.value} model {model} needs {memory_size_text(charges[role])}, more "
                f"than any one GPU can hold ({memory_size_text(largest_usable)} usable), and "
                "no split across the GPUs holds it, so it will not be served. "
                "Use a smaller model."
            )
        else:
            holders = {
                inst.role.value
                for inst in placement.instances
                if inst.runs_on is not RunsOn.OWN_GPU
                and (not mine or mine.intersection(inst.devices))
            }
            others = ", ".join(sorted(holders))
            reasons[role] = (
                f"{role.value} model {model} needs {memory_size_text(charges[role])}, but the "
                f"GPU with the most room has {memory_size_text(room)} left beside the other "
                f"models ({others}), short by {memory_size_text(max(charges[role] - room, 0))}, "
                f"so it will not be served. Use a smaller model for {role.value} or for one "
                "of those."
            )
    return reasons


def _equal_split_refusal(
    role: WorkerRole, inputs: list[ModelPlacementInput], placement: Placement
) -> str | None:
    """Why the nearest equal split of *role* did not fit; None when the planner tried none.

    The figures are the nearest miss that the planner recorded, so they match its refusal.
    """
    model = next(m for m in inputs if m.role is role)
    miss = placement.split_misses.get(role)
    if not model.equal_split_only or miss is None:
        return None
    beside = " beside the other models" if placement.instances else ""
    return (
        f"needs {memory_size_text(model.est_vram_bytes)}, and the engine splits it only "
        f"evenly: over {miss.count} GPUs, device {miss.device} would need "
        f"{memory_size_text(miss.need_bytes)} but has {memory_size_text(miss.room_bytes)} "
        f"left{beside}. "
        "It will not be served. Use a smaller model, or another engine for this role."
    )


def _roles_that_fit_alone(
    roles: Sequence[WorkerRole],
    model_refs: dict[WorkerRole, str],
    engines: Mapping[WorkerRole, EngineAdapter],
    inputs: list[ModelPlacementInput],
    capacity: dict[int, int],
) -> set[WorkerRole]:
    """The roles of *roles* that empty cards would serve, alone or split."""
    estimate_peak = _peak_estimator(model_refs, engines)
    by_role = {model.role: model for model in inputs}
    return {
        role
        for role in roles
        if not plan_placement(
            [by_role[role]],
            list(capacity.items()),
            estimate_peak=estimate_peak,
            refuse_oversize=True,
        ).unplaceable_roles
    }


def _log_placement_findings(
    placement: Placement,
    model_refs: dict[WorkerRole, str],
) -> None:
    """Warn about a role that loads over its estimate and about roles that share a card.

    With one engine a GPU role is never refused: one whose estimate exceeds the free
    VRAM still loads on demand, with a warning carrying the shortfall. A CPU role that
    fits the machine but not its free memory warns here, once, from the settled plan.
    """
    for role, shortfall in placement.tight_roles.items():
        log.warning(
            "%s",
            tight_memory_text(
                f"the {role.value} model {model_refs[role]}",
                shortfall,
                share_bound=role in placement.share_bound,
            ),
        )
    if placement.swap_classes:
        log.info("%s", swap_summary(placement.swap_classes))


def _warn_spilled_roles(
    placement: Placement,
    launched: Collection[WorkerRole],
    model_refs: Mapping[WorkerRole, str],
    engines: Mapping[WorkerRole, EngineAdapter],
    devices: Sequence[FleetDevice],
) -> None:
    """Warn for each role on a card whose resident weights exceed the cards it spills over."""
    if all(device.unified for device in devices):
        return
    on_card: dict[WorkerRole, set[int]] = {}
    for inst in placement.instances:
        if inst.role in launched and inst.runs_on not in (RunsOn.CPU, RunsOn.OWN_GPU):
            on_card.setdefault(inst.role, set()).update(inst.devices)
    for role, held in on_card.items():
        # An engine that cannot use every card spills from the cards its role holds.
        only = _runs_off_cards(engines[role], devices)
        total_vram = sum(d.total_bytes for d in devices if not only or d.index in held)
        weights = _resident_weights_bytes(role, model_refs[role], engine=engines[role])
        if total_vram and weights > total_vram:
            _warn_weights_spill(role, model_refs[role], weights, total_vram)


def _other_processes_clause(launch: InstanceLaunch, devices: list[FleetDevice]) -> str:
    """A sentence naming the memory other processes hold on the cards, or ``""``.

    Empty when there is no device, or when others hold no more than the model's
    own weights (then the weights are the cause, not the neighbours).
    """
    total = sum(d.total_bytes for d in devices)
    held = total - sum(d.free_bytes for d in devices)
    if not devices or held <= launch.weights_bytes:
        return ""
    owner = "the cards'" if len(devices) > 1 else "the card's"
    return f" Other processes hold {memory_size_text(held)} of {owner} {memory_size_text(total)}."


def _unusable_chat_ctx_reason(launch: InstanceLaunch, devices: list[FleetDevice]) -> str | None:
    """Reason to refuse a chat launch whose window cannot hold a grounded prompt.

    ``None`` for non-chat roles, for a window that holds the minimum grounded
    prompt, and for user knobs that ask for a smaller one (a ``num_ctx`` pin,
    a sub-minimum ``num_ctx_max`` / ``chat_n_ctx_target``). *devices* are the
    cards the launch runs on; they let the reason name memory that other
    processes hold.
    """
    if launch.role is not WorkerRole.CHAT or active_config().num_ctx is not None:
        return None
    needed = engine_params.min_usable_chat_ctx()
    # User knobs capping the window below the minimum are honored (the num_ctx
    # pin bypasses above).
    current = active_config()
    asked = min(current.chat_n_ctx_target, current.num_ctx_max or current.chat_n_ctx_target)
    if asked < needed:
        return None
    if launch.ctx >= needed:
        return None
    if 0 < launch.trained_ctx < needed:
        return (
            f"The chat model {launch.model} was trained for a {launch.trained_ctx}-token "
            f"window, and a grounded answer needs about {needed} tokens (system prompt, "
            "a retrieved source, the question, and room for the answer), so it will not "
            "be served. Use a model with a larger trained window."
        )
    if devices and launch.weights_bytes > sum(d.free_bytes for d in devices):
        opening = (
            f"The chat model {launch.model} does not fit: its weights are larger than the "
            f"free memory, which backs only a {launch.ctx}-token context"
        )
    else:
        opening = (
            f"The chat model {launch.model} loads, but the memory left after its weights "
            f"backs only a {launch.ctx}-token context"
        )
    return (
        f"{opening}, and a grounded answer needs about "
        f"{needed} tokens (system prompt, a retrieved source, the question, and room "
        "for the answer), so it will not be served."
        f"{_other_processes_clause(launch, devices)}"
        " Use a smaller model or a smaller quant, or set num_ctx to force a larger window."
    )


def _embed_slots_reason(launch: InstanceLaunch) -> str | None:
    """Reason to refuse an embed launch with more than one slot, else ``None``."""
    # Measured on CPU only; GPU engines (CUDA, Vulkan, Metal, ROCm) are not measured.
    if launch.role is not WorkerRole.EMBED or launch.slots == _AUX_SLOTS:
        return None
    return (
        f"The embed model {launch.model} would run on {launch.slots} slots, and batched "
        "requests then return different vectors for the same text. The embed server "
        f"runs {_AUX_SLOTS} slot, so it will not be served."
    )


@_one_warning_per_plan()
def plan_launches(
    roles: tuple[WorkerRole, ...] | None,
    by_index: dict[int, FleetDevice],
    devices: list[FleetDevice],
    *,
    engines: Mapping[WorkerRole, EngineAdapter],
) -> FleetPlan:
    """Plan placement for *roles* (``None`` = all configured) and build their launches."""
    host_engine = snapshot_engine(engines)
    with _one_engine_per_pass(engine=host_engine):
        plan = _planned_launches(roles, by_index, devices, engines, host_engine)
    plan = replace(plan, skipped_no_engine=_roles_without_engine(roles, engines))
    _log_roles_without_engine(plan)
    return plan


def _log_roles_without_engine(plan: FleetPlan) -> None:
    """Warn for each configured role that *plan* leaves without an engine."""
    for role, ref in plan.skipped_no_engine.items():
        log.warning(
            "The %s model %s has no engine assigned and will not be served; "
            "choose an engine for the %s role.",
            role.value,
            ref,
            role.value,
        )


def _room_holders(
    plan: InstancePlan,
    device: int,
    placement: Placement,
    charged: Mapping[WorkerRole, int],
    model_refs: Mapping[WorkerRole, str],
) -> tuple[RoomHolder, ...]:
    """The other roles charged to *device*, less those of another class (never resident with it)."""
    evicted = _evicted_by(plan.role, placement.swap_classes)
    return tuple(
        RoomHolder(inst.role, model_refs[inst.role], charged[inst.role])
        for inst in placement.instances
        if device in inst.devices
        and inst.replica == 0
        and inst.role is not plan.role
        and inst.role not in evicted
    )


def _planned_launches(
    roles: tuple[WorkerRole, ...] | None,
    by_index: dict[int, FleetDevice],
    devices: list[FleetDevice],
    engines: Mapping[WorkerRole, EngineAdapter],
    snapshot_engine: EngineAdapter,
) -> FleetPlan:
    """The placement and launches for *roles*, sized and placed against one snapshot."""
    unified_budget = _unified_memory_budget(devices, snapshot_engine)
    # Only the clean-box snapshot's free bytes mean "what other tenants hold";
    # a live probe is also missing the fleet's own residency.
    clean_box = _current_plan_probe(snapshot_engine) is not None
    placement_json = active_config().placement
    spec = PlacementSpec.from_json(placement_json) if placement_json else None
    inputs, model_refs, reservation, skipped_not_installed = _model_inputs_for_devices(
        roles, devices, engines=engines, unified_budget=unified_budget, spec=spec
    )
    admission_budget = _unified_admission_budget(devices, snapshot_engine)
    capacity = _auto_capacity(devices, clean_box, _named_cards(spec))
    host_cards = HostCards(devices)
    unpinned = _sized_without_pins(
        roles,
        devices,
        (inputs, model_refs, reservation, skipped_not_installed),
        engines=engines,
        unified_budget=unified_budget,
    )
    placement, spec_applied, refused_roles, _replaced = _placement_that_runs(
        spec,
        inputs,
        model_refs,
        devices,
        engines=engines,
        unified_budget=admission_budget,
        host_cards=host_cards,
        unpinned=unpinned,
        charge_against_free=clean_box,
    )
    if spec is not None and not spec_applied:
        inputs, model_refs, reservation, skipped_not_installed = unpinned()
    unplaceable = _log_refused_roles(
        placement,
        model_refs,
        engines,
        inputs,
        devices,
        host_cards,
        unified_budget=admission_budget,
        capacity=capacity,
    )
    _log_roles_left_unpinned(placement, by_index, engines)
    for inp in inputs:
        if not inp.size_known:
            log.warning(
                "%s", unknown_size_text(f"the {inp.role.value} model {model_refs[inp.role]}")
            )
    placement, canary_refused = _without_failed_canaries(placement, model_refs, engines)
    launches, unlaunched, as_launched = _launches_and_refusals(
        placement,
        inputs,
        model_refs,
        by_index,
        engines=engines,
        unified_budget=unified_budget,
        chat_reservation=reservation,
        capacity=capacity,
        clean_box=clean_box,
    )
    _log_placement_findings(as_launched, model_refs)
    unlaunched = {**placement.role_refusals, **canary_refused, **unlaunched}
    for reason in unlaunched.values():
        log.warning(full_text(reason))
    launched = {launch.role for launch in launches}
    _warn_spilled_roles(placement, launched, model_refs, engines, devices)
    cpu = _cpu_roles(spec)
    unified = unified_budget is not None
    return FleetPlan(
        launches=tuple(launches),
        swap_classes=placement.swap_classes,
        skipped_not_installed=skipped_not_installed,
        refused_roles={**unplaceable, **refused_roles, **unlaunched},
        shared_bytes=_committed_bytes(inputs, placement, cpu, unified=unified),
        warnable=frozenset(i.role for i in inputs) if unified else cpu,
    )


def _committed_bytes(
    inputs: Sequence[ModelPlacementInput],
    placement: Placement,
    cpu: frozenset[WorkerRole],
    *,
    unified: bool,
) -> dict[WorkerRole, int]:
    """What one server of each role commits of the computer memory; none if no role warns."""
    if not unified and not cpu:
        return {}
    in_system = {i.role for i in placement.instances if i.runs_on in (RunsOn.OWN_GPU, RunsOn.CPU)}
    return {
        m.role: m.est_vram_bytes
        if m.role not in cpu and (unified or m.role in in_system)
        else m.est_ram_bytes
        for m in inputs
    }


def warn_low_free_memory(
    plan: FleetPlan, starting: Sequence[InstanceLaunch], new: Collection[WorkerRole]
) -> dict[WorkerRole, LowFreeMemory]:
    """Warn for each role in *new* that brings *starting* past the memory free now.

    *starting* lists every server that this start loads, so what already runs is in
    neither side of the comparison. A swap group holds its largest class.
    """
    count = Counter(launch.role for launch in starting if plan.shared_bytes.get(launch.role))
    if not plan.warnable.intersection(count, new):
        return {}
    free = model_cache.free_system_memory()
    models = {launch.role: launch.model for launch in starting}
    slot = max(
        (sum(plan.shared_bytes[r] for r in members if count[r]) for members in plan.swap_classes),
        default=0,
    )
    held = 0
    group_end: int | None = None
    short: dict[WorkerRole, LowFreeMemory] = {}
    # A role that does not warn still takes its memory, so it is counted first.
    for role in sorted(count, key=plan.warnable.__contains__):
        if role in plan.co_tenants:
            if group_end is None:
                group_end = held + slot
            held = group_end
        else:
            held += plan.shared_bytes[role] * count[role]
        if free and held > free and role in new and role in plan.warnable:
            short[role] = LowFreeMemory(wanted=held, free=free, model=models[role])
            _warn_low_free_memory(role, models[role], held, free, action="Running")
    return short


def _launches_and_refusals(
    placement: Placement,
    inputs: list[ModelPlacementInput],
    model_refs: dict[WorkerRole, str],
    by_index: dict[int, FleetDevice],
    *,
    engines: Mapping[WorkerRole, EngineAdapter],
    unified_budget: int | None,
    chat_reservation: int,
    capacity: dict[int, int],
    clean_box: bool,
) -> tuple[list[InstanceLaunch], dict[WorkerRole, str], Placement]:
    """The launches *placement* starts, each refused role's reason, and the plan as launched.

    The launch and the placement view both read this, so a chat below the prompt
    floor or past its card is refused in the view for the reason the launch gives.
    """
    reserved_by_device = _non_chat_reservation(placement.instances, inputs, placement.swap_classes)
    charged = {inp.role: inp.est_vram_bytes for inp in inputs}
    reserved_after_chat = _reservation_past_the_card(
        _non_chat_reservation(
            [inst for inst in placement.instances if inst.role not in _LOADED_BEFORE_CHAT],
            inputs,
            placement.swap_classes,
        ),
        placement.instances,
        charged,
        reserved_by_device,
        capacity,
    )
    tight_fixed_chat = {
        inp.role
        for inp in inputs
        if inp.role is WorkerRole.CHAT
        and inp.kind is MemoryKind.FIXED_RESERVE
        and inp.role in placement.tight_roles
    }
    chat_ref = model_refs.get(WorkerRole.CHAT)
    recorded_free = (
        _running_chat_card_free(chat_ref) if chat_ref and usable_share_bounds_fit() else {}
    )
    drafts: list[_LaunchDraft] = []
    refused: dict[WorkerRole, str] = {}
    for plan in placement.instances:
        if text_only := _text_only_vision_reason(plan.role, model_refs[plan.role]):
            refused[plan.role] = text_only
            continue
        try:
            draft = _draft_launch(
                plan,
                model_refs[plan.role],
                by_index,
                unified_budget=unified_budget,
                chat_reservation=chat_reservation,
                reserved_by_device=reserved_by_device,
                reserved_after_chat=reserved_after_chat,
                est_vram_bytes=charged.get(plan.role, 0),
                engine=engines[plan.role],
                recorded_free=recorded_free,
            )
        except (RankPoolingMissingError, CardNotListedError) as exc:
            log.warning("The %s role is refused: %s", plan.role, exc)
            refused[plan.role] = split_text(str(exc), client_words(exc))
            continue
        launch = draft.launch
        launch.swap_class = class_label(plan.role, placement.swap_classes)
        reason = _unusable_chat_ctx_reason(
            launch, [by_index[i] for i in plan.devices if i in by_index] if clean_box else []
        ) or _embed_slots_reason(launch)
        if plan.role in tight_fixed_chat:
            needed, device = charged[plan.role], plan.devices[0]
            room = needed - placement.tight_roles[plan.role]
            subject = f"The chat model {launch.model}"
            holders = _room_holders(plan, device, placement, charged, model_refs)
            reason = (
                card_refusal(
                    subject,
                    device,
                    needed,
                    room,
                    capacity[device],
                    fix=True,
                    holders=holders,
                    outside=_held_outside(by_index.values(), capacity).get(device, 0),
                    cards=len(by_index),
                )
                or reason
            )
        if reason is not None:
            refused[launch.role] = reason
            continue
        drafts.append(draft)
    # Sized once every resident instance is known: the room is what all of them leave.
    bounds = _host_cache_bounds(drafts, model_cache.host_memory_budget())
    launches = [_finished_launch(d, b) for d, b in zip(drafts, bounds, strict=True)]
    return launches, refused, _as_launched(placement, drafts)


class _VisionRequestGrant:
    """Whether a request that turned OCR on has asked for the vision role this process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._granted = False

    @property
    def granted(self) -> bool:
        with self._lock:
            return self._granted

    def set(self, granted: bool) -> None:
        with self._lock:
            self._granted = granted


_vision_request_grant = _VisionRequestGrant()


def grant_vision_on_request() -> None:
    """Plan the vision role even with ``ocr`` off, for a request that turned OCR on."""
    _vision_request_grant.set(True)


def revoke_vision_on_request() -> None:
    """Plan the vision role from the OCR setting alone again."""
    _vision_request_grant.set(False)


def vision_role_wanted(ref: str) -> bool:
    """Whether a plan serves vision on *ref*: the OCR setting uses it, or a request asked."""
    chosen = OcrBackendUsed.chosen(active_config().ocr, ref)
    return chosen is OcrBackendUsed.VISION or _vision_request_grant.granted


def _launched_roles(engines: Mapping[WorkerRole, EngineAdapter]) -> tuple[WorkerRole, ...]:
    """The roles a launch plan covers, vision only with OCR.

    A role is covered when its engine serves it or when it has no engine, so the
    plan reports that role as left without one.
    """
    return tuple(
        role
        for role in ROLE_REGISTRY
        if (role not in engines or serves(engines[role], role))
        and (role is not WorkerRole.VISION or vision_role_wanted(str(active_config().vision_model)))
    )


def _local_model_ref(role: WorkerRole) -> str | None:
    """The model *role* is set to, or ``None`` when it has none or is served by a remote SDK."""
    ref = str(getattr(active_config(), ROLE_REGISTRY[role].config_field))
    return None if not ref or parse_model_ref(ref).is_remote else ref


def _planned_engines(
    engines: Mapping[WorkerRole, EngineAdapter],
) -> Mapping[WorkerRole, EngineAdapter]:
    """The roles of *engines* that run a local model; all of them when none does.

    An engine that serves only roles with no model, or with a remote one, is left out:
    the plan never asks it for a device.
    """
    running = set(_launched_roles(engines))
    planned = {
        role: engine
        for role, engine in engines.items()
        if role in running and _local_model_ref(role) is not None
    }
    return planned or engines


def distinct_engines(engines: Mapping[WorkerRole, EngineAdapter]) -> list[EngineAdapter]:
    """Each engine of a planned role once; raises when no role has an engine."""
    distinct = list({engine.name: engine for engine in _planned_engines(engines).values()}.values())
    if not distinct:
        from lilbee.catalog.runnable import session_host

        raise for_client(
            ProviderError(
                "No engine is assigned to any role, so there is nothing to plan. "
                + install_any_advice(session_host())
            )
        )
    return distinct


def _engine_read_error(engine: EngineAdapter, exc: Exception) -> ProviderError:
    """The error for an engine whose device read failed beside other engines."""
    return for_client(
        ProviderError(
            f"Cannot read the GPUs of the {engine.name} engine. "
            "Check that the engine is installed and works, or pick another engine. "
            "The error was: " + str(exc)
        ),
        f"Cannot read the GPUs of the {engine.name} engine. Check that the engine is installed "
        "and works, or pick another engine.",
    )


def snapshot_engine(
    engines: Mapping[WorkerRole, EngineAdapter], reading: PlanReading | None = None
) -> EngineAdapter:
    """The engine whose device snapshot the plan reads: the one that sees least free memory.

    The devices belong to the host, so engines that disagree are planned against
    the tightest reading rather than overcommitting on the generous one. An
    engine that reports no device (CPU only) does not take part; when none
    reports a device the plan is a CPU plan. Inside a planning pass the answer is
    the pass's own choice, so one plan chooses once. *reading* is the snapshot of
    the caller; ``None`` compares the stored ones.
    """
    current = _plan_pass.get()
    if current is not None:
        return current.snapshot_engine
    distinct = distinct_engines(engines)
    if len(distinct) == 1:
        return distinct[0]
    free_by_engine: list[tuple[int, EngineAdapter]] = []
    for engine in distinct:
        try:
            held = _held_probe(engine, reading or {})
            devices = held.devices if held else _plan_devices(engine.binary(), engine)
        except (ProviderError, OSError, RuntimeError) as exc:
            raise _engine_read_error(engine, exc) from exc
        if devices:
            free_by_engine.append((sum(d.free_bytes for d in devices), engine))
    if not free_by_engine:
        return distinct[0]
    # A vendor-limited list leaves out cards of the host, so it is planned on only alone.
    whole_host = [pair for pair in free_by_engine if pair[1].gpu_vendors is None]
    return min(whole_host or free_by_engine, key=lambda pair: pair[0])[1]


def plan_all_launches(
    *,
    engines: Mapping[WorkerRole, EngineAdapter],
    roles: Collection[WorkerRole] | None = None,
    reading: PlanReading | None = None,
) -> FleetPlan:
    """Probe devices and plan launches for the configured roles, each on its own engine.

    *reading* is the snapshot that the caller took for this plan; ``None`` plans on the
    stored one.
    *roles* narrows the plan to the roles a caller asked for; ``None`` plans every
    configured role. A role outside *roles* is not sized, booked, refused or skipped.
    Writes no environment: the probe child carries the Vulkan loader safety and any
    ``cfg.gpu_devices`` pin in its own env, and the plan reads the pin from there.
    """
    if roles is not None and not roles:
        raise for_client(ProviderError("No role was asked for, so there is nothing to plan."))
    host_engine = snapshot_engine(engines, reading)
    with _one_engine_per_pass(engine=host_engine, reading=reading):
        devices = _plan_devices(host_engine.binary(), host_engine)
        by_index = {d.index: d for d in devices}
        launched = tuple(
            role for role in _launched_roles(engines) if roles is None or role in roles
        )
        return plan_launches(launched, by_index, devices, engines=engines)


def _roles_without_engine(
    roles: tuple[WorkerRole, ...] | None, engines: Mapping[WorkerRole, EngineAdapter]
) -> dict[WorkerRole, str]:
    """Configured local roles in *roles* that *engines* leaves without an engine (role -> ref)."""
    missing: dict[WorkerRole, str] = {}
    for role in ROLE_REGISTRY if roles is None else roles:
        if role in engines:
            continue
        ref = _local_model_ref(role)
        if ref is None:
            continue
        if role is WorkerRole.VISION and not vision_role_wanted(ref):
            continue
        missing[role] = ref
    return missing
