"""Context sizing for a chat model, from gguf-parser estimates.

:func:`fit_single_ctx` sizes one device against the budget the planner scaled;
:func:`fit_split_ctx` sizes a tensor split against the budget of each card
rather than the summed pool. Both bisect the same quantized grid.
``engine_params.resolve_chat_ctx`` is the entry point for the single-device fit
and holds the header-math fallback. See docs/internals/engine.md (VRAM estimation).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from lilbee.core.config.enums import KvCacheType
from lilbee.providers.engine_params import chat_ctx_ceiling
from lilbee.providers.fleet.engines import EngineAdapter
from lilbee.providers.fleet.memory_types import (
    NO_DISK_TENSORS,
    DiskTensors,
    MemoryRequest,
    chat_ubatch_size,
)
from lilbee.providers.fleet.placement import _vram_proportional_split
from lilbee.providers.model_cache import _DYNAMIC_CTX_FLOOR, _DYNAMIC_CTX_QUANTUM
from lilbee.providers.roles import WorkerRole


def _largest_fitting_ctx(upper: int, fits: Callable[[int], bool]) -> int:
    """The largest quantized per-slot n_ctx at or below *upper* that *fits*.

    The grid is ``_DYNAMIC_CTX_FLOOR`` plus whole ``_DYNAMIC_CTX_QUANTUM`` steps,
    so every probe is a context the engine launches with cleanly. Returns the
    floor when even the floor overflows, which leaves the caller to refuse a
    window too small to serve.
    """
    if not fits(_DYNAMIC_CTX_FLOOR):
        return _DYNAMIC_CTX_FLOOR
    steps = max(0, (upper - _DYNAMIC_CTX_FLOOR) // _DYNAMIC_CTX_QUANTUM)
    lo, hi, best = 0, steps, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if fits(_DYNAMIC_CTX_FLOOR + mid * _DYNAMIC_CTX_QUANTUM):
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return _DYNAMIC_CTX_FLOOR + best * _DYNAMIC_CTX_QUANTUM


def _shared_by_ratio(total: int, ratio: tuple[int, ...], cards: int) -> tuple[int, ...]:
    """*total* bytes over *cards* by *ratio*; a ratio that names no such split is a planner bug."""
    if len(ratio) != cards or sum(ratio) <= 0:
        raise ValueError(f"tensor split {ratio} does not describe {cards} cards")
    return tuple(total * weight // sum(ratio) for weight in ratio)


def fit_single_ctx(
    model_path: Path,
    *,
    engine: EngineAdapter,
    meta: dict[str, str] | None,
    slots: int,
    available_bytes: int,
    gpu_layers: int,
    flash_attn: bool,
    kv_cache_type: KvCacheType,
    unified: bool,
    on_cpu: bool,
    ctx_ceiling: int,
    expert_offload: tuple[str, ...],
    disk_tensors: DiskTensors = NO_DISK_TENSORS,
    mtp_layers: int,
) -> int:
    """Largest quantized n_ctx whose gguf-parser estimate fits *available_bytes*.

    The estimator prices the cache each layer of this architecture actually
    holds, so a linear-attention, sliding-window or MLA model is granted the
    window it can serve rather than one budgeted for dense attention everywhere.

    *available_bytes* is the budget the caller already scaled
    (``planning.plan_sizing_budget``), so no further fraction applies here.
    *unified* charges the shared-memory figure, which is the whole resident
    footprint on a host whose GPU memory is the system's memory.
    *expert_offload* names the tensors the launch moves to system memory, so a
    mixture-of-experts model is not charged VRAM for experts it will not hold.
    *mtp_layers* is the count of MTP layers the launch drafts with, charged as a draft context.
    """
    if available_bytes <= 0:
        return _DYNAMIC_CTX_FLOOR
    upper = min(chat_ctx_ceiling(meta, model_path), ctx_ceiling)

    def _fits(per_slot: int) -> bool:
        est = engine.estimate_memory(
            MemoryRequest(
                model_path=model_path,
                ctx=per_slot,
                slots=slots,
                gpu_layers=gpu_layers,
                flash_attn=flash_attn,
                kv_cache_type=kv_cache_type,
                ubatch_size=chat_ubatch_size(gpu_layers=gpu_layers, one_pool=unified),
                expert_offload=expert_offload,
                disk_tensors=disk_tensors,
                mtp_layers=mtp_layers,
                on_cpu=on_cpu,
                role=WorkerRole.CHAT,
            )
        )
        return est.resident_footprint(unified=unified) <= available_bytes

    return _largest_fitting_ctx(upper, _fits)


def fit_split_ctx(
    model_path: Path,
    *,
    engine: EngineAdapter,
    meta: dict[str, str] | None,
    slots: int,
    ratio: tuple[int, ...],
    per_device_budget_bytes: Sequence[int],
    gpu_layers: int,
    flash_attn: bool,
    kv_cache_type: KvCacheType,
    ctx_ceiling: int,
    expert_offload: tuple[str, ...],
    disk_tensors: DiskTensors = NO_DISK_TENSORS,
    mtp_layers: int,
) -> int:
    """Largest quantized per-slot n_ctx that fits every card, capped at *ctx_ceiling*.

    Binary-searches the gguf-parser estimate at the launch tensor-split *ratio*:
    each probe passes a per-slot value, which the estimator charges across the
    slot count as the server does, and accepts it when every device's own share
    stays under that device's budget. A budget is the bytes chat may use on the
    card, already scaled by the planner, so no fraction applies here.
    *ctx_ceiling* is the working context the
    caller planned for (``planning._placement_estimate_ctx``: a ``cfg.num_ctx`` pin,
    else ``cfg.chat_n_ctx_target``); the search never exceeds it, nor the model's
    trained context. Note the ceiling bounds the PER-SLOT window, not the total:
    placement reserves KV for one full window, while a split whose cards hold
    several may serve up to ``_CHAT_SLOTS`` of them. What keeps that honest is
    the per-device check below against each card's budget, not the placement
    reserve. Falls to the floor when even the floor overflows; plan_launches
    refuses a chat launch left at a window below the minimum grounded prompt.

    An empty *ratio* is the tight placement, which launches without one so the
    engine runs its own fit pass. It is also the estimator's only device-count
    signal, so size against a budget-proportional one here: without it
    gguf-parser reports the whole model as a single card and nothing fits.
    An estimate with no figure for each card is shared out by the ratio, and a ratio
    that does not describe the cards raises ``ValueError``.
    """
    budgets = list(per_device_budget_bytes)
    if min(budgets) <= 0:
        return _DYNAMIC_CTX_FLOOR
    if not ratio and len(budgets) > 1:
        by_position = {i: float(budget) for i, budget in enumerate(budgets)}
        ratio = _vram_proportional_split(list(by_position), by_position)
    # Bound the per-slot search by the planned working context, not just the model's
    # trained max: filling VRAM to that max OOM'd large tensor-split models under
    # load (a 235B took the full 262144-token ctx and crashed). The caller passes the
    # target placement sized its reserve against, so no single sequence exceeds the
    # plan; the total across slots can, and is held instead by the per-device
    # budget test, which holds each card to its usable share of the memory it has at launch.
    upper = min(chat_ctx_ceiling(meta, model_path), ctx_ceiling)

    def _peak_fits(per_slot: int) -> bool:
        est = engine.estimate_memory(
            MemoryRequest(
                model_path=model_path,
                ctx=per_slot,
                slots=slots,
                gpu_layers=gpu_layers,
                flash_attn=flash_attn,
                kv_cache_type=kv_cache_type,
                tensor_split=ratio,
                ubatch_size=chat_ubatch_size(gpu_layers=gpu_layers, one_pool=False),
                expert_offload=expert_offload,
                disk_tensors=disk_tensors,
                mtp_layers=mtp_layers,
                role=WorkerRole.CHAT,
            )
        )
        shares = est.per_device
        if len(shares) != len(budgets):
            shares = _shared_by_ratio(est.device_bytes, ratio, len(budgets))
        return all(share <= room for share, room in zip(shares, budgets, strict=True))

    return _largest_fitting_ctx(upper, _peak_fits)
