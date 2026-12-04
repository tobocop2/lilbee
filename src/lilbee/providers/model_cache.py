"""Loader-mode constants and dynamic-context / GPU-memory helpers for llama-server."""

from __future__ import annotations

import logging
import platform
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from lilbee.core.config import active_config
from lilbee.providers.fleet.gpu_backends.nvidia import CardTotal, card_totals
from lilbee.providers.fleet.gpu_env import CUDA_VISIBLE_VAR, cuda_visible_cards, gpu_environ
from lilbee.providers.server_registry import loopback_reserve_bytes

log = logging.getLogger(__name__)


class LoaderMode(StrEnum):
    """Which task to configure llama.cpp for at load time."""

    CHAT = "chat"
    EMBED = "embed"
    RERANK = "rerank"


# Fallback KV cache estimate when GGUF metadata can't be read.
# 2048 bytes/token undershoots real KV size for modern models (Gemma3-4B is
# ~640 KB/token f16) but is fine as a coarse pre-load eviction signal.
_KV_BYTES_PER_CTX_TOKEN = 2048

# Metal/CUDA buffer overhead as fraction of model weight memory
_BUFFER_OVERHEAD_FRACTION = 0.10

# A fixed reserve leaves a 7-8 GB host no budget, so the OS floor is capped at 1/4 of RAM.
_SYSTEM_MEMORY_FLOOR_DIVISOR = 4

# Floor for the dynamic n_ctx computation (smaller is unusable for chat)
_DYNAMIC_CTX_FLOOR = 512

# Round dynamic n_ctx down to a multiple of this (clean batch sizes)
_DYNAMIC_CTX_QUANTUM = 256

# KV cache element size for f16 (bytes). Quantized KV reduces this.
_KV_ELEM_BYTES_F16 = 2


def kv_bytes_per_token(
    meta: dict[str, str] | None,
    k_elem_bytes: float = _KV_ELEM_BYTES_F16,
    v_elem_bytes: float | None = None,
) -> int:
    """Estimate per-token KV cache size in bytes from GGUF metadata.

    Formula: n_layers * n_kv_heads * (k_dim * k_elem_bytes + v_dim * v_elem_bytes).
    K and V are always one type in a launch, so callers pass the same cost for
    both. ``v_elem_bytes`` defaults to the K cost. Falls back to
    ``_KV_BYTES_PER_CTX_TOKEN`` when metadata is missing, unreadable, or holds a
    zero or negative field.
    """
    if v_elem_bytes is None:
        v_elem_bytes = k_elem_bytes
    if not meta:
        return _KV_BYTES_PER_CTX_TOKEN
    try:
        n_layers = int(meta["block_count"])
        head_count_kv = int(meta.get("head_count_kv") or meta["head_count"])
        if "key_length" in meta and "value_length" in meta:
            k_dim = int(meta["key_length"])
            v_dim = int(meta["value_length"])
        else:
            embed = int(meta["embedding_length"])
            head_count = int(meta.get("head_count") or head_count_kv)
            k_dim = v_dim = embed // head_count
    except (KeyError, ValueError, ZeroDivisionError):
        return _KV_BYTES_PER_CTX_TOKEN
    if min(n_layers, head_count_kv, k_dim, v_dim) <= 0:
        return _KV_BYTES_PER_CTX_TOKEN
    return int(n_layers * head_count_kv * (k_dim * k_elem_bytes + v_dim * v_elem_bytes))


def compute_dynamic_ctx(
    *,
    model_bytes: int,
    available_bytes: int,
    training_ctx: int,
    kv_bytes_per_tok: int,
    ceiling: int,
    target: int | None = None,
    floor: int = _DYNAMIC_CTX_FLOOR,
    quantum: int = _DYNAMIC_CTX_QUANTUM,
) -> int:
    """Pick the n_ctx that best fits target, ceiling, and ``available_bytes``.

    Selection rule, in order:

    1. ``upper = min(training_ctx, ceiling)`` is the hard upper bound; the
       model cannot exceed its training window and the caller may cap below it.
    2. If ``target`` is provided, prefer it (clamped to ``[floor, upper]``)
       so a 40K-context model still loads at 8K when chat doesn't need more,
       rather than maximising n_ctx just because the memory allows it.
    3. ``raw_ctx = budget // kv_bytes_per_tok`` is the largest n_ctx the
       available memory can physically back. The result is clamped to
       ``raw_ctx`` so we never over-allocate on memory-constrained boxes.
    4. Result is quantized down to ``quantum`` and floored at ``floor``.
    """
    upper = min(training_ctx, ceiling)
    if kv_bytes_per_tok <= 0:
        if target is not None:
            return max(floor, min(target, upper))
        return upper
    overhead = int(model_bytes * _BUFFER_OVERHEAD_FRACTION)
    budget = available_bytes - model_bytes - overhead
    if budget <= 0:
        return floor
    raw_ctx = budget // kv_bytes_per_tok
    # Aim for target when set, but never above what the memory or training_ctx permit.
    desired = min(target, raw_ctx, upper) if target is not None else min(raw_ctx, upper)
    bounded = max(floor, desired)
    quantized = (bounded // quantum) * quantum
    return max(floor, quantized)


def get_available_memory(fraction: float) -> int:
    """Return usable GPU/unified memory in bytes, scaled by *fraction*.
    - macOS (Apple Silicon): unified memory via psutil
    - Linux with NVIDIA GPU: nvidia-smi -> psutil fallback
    - Other: psutil system memory

    With multiple NVIDIA GPUs this sizes against the smallest single card.

    A coarse figure for callers with no device list to hand. The fleet has one
    and sizes against it instead
    (:func:`lilbee.providers.fleet.planning.plan_sizing_budget`), because this
    answers with system RAM on every host without an NVIDIA card. That system
    figure is the process's, cgroup cap included, not the machine's.
    """
    system = platform.system()

    if system == "Darwin":
        return int(total_system_memory() * fraction)

    if system in ("Linux", "Windows"):
        nvidia_mem = _try_nvidia_memory(min)
        if nvidia_mem is not None:
            return int(nvidia_mem * fraction)

    return int(total_system_memory() * fraction)


@dataclass(frozen=True)
class CardMemory:
    """Usable memory in bytes of the whole fleet and of its largest single card."""

    fleet: int
    largest_card: int


def get_card_memory(fraction: float) -> CardMemory:
    """Usable memory of the whole fleet and of its largest card, scaled by *fraction*.

    The two are equal on every host without several NVIDIA cards: system memory is one pool.
    """
    if platform.system() in ("Linux", "Windows"):
        totals = _visible_totals()
        if totals is not None:
            return CardMemory(int(sum(totals) * fraction), int(max(totals) * fraction))
    system_bytes = int(total_system_memory() * fraction)
    return CardMemory(system_bytes, system_bytes)


def free_system_memory() -> int:
    """Live allocatable system RAM in bytes (free + reclaimable), right now.

    The load-time counterpart to :func:`get_available_memory`, which scales total
    capacity for sizing rather than reporting what is free this instant.

    Bounded by the room the cgroups on this process's path still have, for the
    reason in :func:`lilbee.core.system.cgroup_memory_limit`.
    """
    import psutil

    from lilbee.core.system import cgroup_memory_room

    host_free = int(psutil.virtual_memory().available)
    room = cgroup_memory_room()
    return host_free if room is None else min(host_free, room)


def total_system_memory() -> int:
    """Total system RAM in bytes this process may use, cgroup cap included.

    Raises rather than answering zero when the host cannot be read: every caller
    here is sizing a real placement, and a budget computed from zero refuses
    every model without saying why.
    """
    from lilbee.core.system import capped_total_memory

    return capped_total_memory()


def system_memory_floor() -> int:
    """RAM held back for the OS: the reserve setting, capped at a quarter of installed RAM."""
    reserve = int(active_config().system_memory_reserve_gb * 1024**3)
    return min(reserve, total_system_memory() // _SYSTEM_MEMORY_FLOOR_DIVISOR)


def host_memory_budget(*, loopback_reserve: int | None = None) -> int:
    """Installed RAM less the OS floor and the loopback reserves, never live free RAM.

    *loopback_reserve* replaces the reserve read from the preset store.
    """
    if loopback_reserve is None:
        loopback_reserve = loopback_reserve_bytes()
    return max(0, total_system_memory() - system_memory_floor() - loopback_reserve)


def has_nvidia_gpu() -> bool:
    """Whether an NVIDIA GPU is physically present on this host (nvidia-smi lists a card).

    Deliberately unmasked. ``CUDA_VISIBLE_DEVICES`` says what a CUDA process may
    use, not what the machine has, and the callers of this ask the second
    question: one of them exists to delete an empty mask that an orchestrator
    left behind, which it could never do if the empty mask hid the card first.
    """
    return _nvidia_device_totals() is not None


def _visible_totals() -> list[int] | None:
    """Per-card NVIDIA memory totals the CUDA runtime can actually reach, or ``None``.

    Restricted to the devices ``CUDA_VISIBLE_DEVICES`` exposes. nvidia-smi does not
    apply that mask: the CUDA runtime reads it, and the tool reports every card the
    driver knows about. Unmasked, a container
    given one card of an eight-card host summed all eight and approved models
    eight times too large for the card it had, and a fleet whose smallest card
    was masked out sized every budget against a card the engine cannot see.
    """
    totals = _nvidia_device_totals()
    if not totals:
        return None
    visible = _apply_cuda_visible_mask(totals)
    if not visible or any(card.total_bytes is None for card in visible):
        return None
    return [card.total_bytes for card in visible if card.total_bytes is not None]


def _try_nvidia_memory(reducer: Callable[[list[int]], int] = min) -> int | None:
    """NVIDIA GPU memory the CUDA runtime can reach, combined by *reducer*, or ``None``.

    ``min`` (the default) sizes against the smallest card, the safe budget for a single
    server that has not been told which card it will run on.
    """
    totals = _visible_totals()
    return None if totals is None else reducer(totals)


def _nvidia_device_totals() -> list[CardTotal] | None:
    """The cards in driver enumeration order, or ``None`` when no card's total reads.

    ``None`` means no NVIDIA GPU was detectable at all, which is the expected
    outcome on every non-NVIDIA host.
    """
    cards = card_totals()
    return cards if any(card.total_bytes is not None for card in cards) else None


def _apply_cuda_visible_mask(devices: list[CardTotal]) -> list[CardTotal]:
    """The subset of *devices* ``CUDA_VISIBLE_DEVICES`` exposes, in its order.

    The mask is read by ``cuda_visible_cards``. An unset variable exposes every
    card whose total reads. A named card whose total does not read stays in the
    result, so the caller sees that the budget is unknown.
    """
    if gpu_environ().get(CUDA_VISIBLE_VAR) is None:
        return [card for card in devices if card.total_bytes is not None]
    return cuda_visible_cards(devices)
