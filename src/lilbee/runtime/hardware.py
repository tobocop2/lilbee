"""Hardware-fit signaling and per-row size-variant grouping for the catalog."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from cachetools import TTLCache, cached
from pydantic import BaseModel

from lilbee.catalog.models import CatalogModel, ModelFamily
from lilbee.core.config import cfg

if TYPE_CHECKING:
    from lilbee.providers.model_cache import CardMemory

_MEMORY_PROBE_TTL_S = 60.0

# The probe is an nvidia-smi subprocess; the catalog stamps a fit
# chip on every page, so repeated requests share one probe per fraction.
_available_memory_cache: TTLCache[Any, CardMemory] = TTLCache(maxsize=8, ttl=_MEMORY_PROBE_TTL_S)
_available_memory_lock = threading.Lock()


class FitLevel(StrEnum):
    FITS = "fits"
    TIGHT = "tight"
    WONT_RUN = "wont_run"


# Fit levels in rank order, best first. Derived from the enum so a new level
# cannot miss the map.
FIT_RANK: dict[FitLevel, int] = {level: rank for rank, level in enumerate(FitLevel)}


@dataclass(frozen=True)
class FitChip:
    """What the planner says about one model on this computer."""

    level: FitLevel
    reason: str = ""
    """Why the model does not run; empty for one that runs."""


def level_of(chip: FitChip | None) -> FitLevel | None:
    """The level that the wire carries; None for a row that was not judged."""
    return None if chip is None else chip.level


def make_fit_filter(
    worst: FitLevel | None, fit_of: Callable[[CatalogModel], FitChip | None]
) -> Callable[[CatalogModel], bool] | None:
    """Row predicate for a *worst* acceptable fit, or None when no fit was asked for.

    A row that was not judged is kept.
    """
    if worst is None:
        return None
    worst_rank = FIT_RANK[worst]

    def keep(model: CatalogModel) -> bool:
        chip = fit_of(model)
        return chip is None or FIT_RANK[chip.level] <= worst_rank

    return keep


@dataclass(frozen=True)
class FitBudget:
    """The memory of this computer that a fit answer was given for."""

    fleet_bytes: int
    card_bytes: int
    offload_headroom_bytes: int = 0


def fit_budget() -> FitBudget | None:
    """Memory available to a model after ``cfg.gpu_memory_fraction``, or None on probe failure."""
    try:
        memory = _probe_available_memory(cfg.gpu_memory_fraction)
    except Exception:
        return None
    return FitBudget(
        fleet_bytes=memory.fleet,
        card_bytes=memory.largest_card,
        offload_headroom_bytes=_expert_offload_headroom(),
    )


@cached(_available_memory_cache, lock=_available_memory_lock)
def _probe_available_memory(fraction: float) -> CardMemory:
    """Fleet and largest-card memory after *fraction*, one probe per fraction per TTL."""
    from lilbee.providers.model_cache import get_card_memory

    return get_card_memory(fraction)


def _expert_offload_headroom() -> int:
    """Host RAM a fit may add for offloaded experts: zero without offload or an NVIDIA GPU.

    A config.toml that cannot be read leaves the loopback reserves out of the budget.
    """
    from lilbee.providers.model_cache import has_nvidia_gpu, host_memory_budget
    from lilbee.providers.server_registry import ConfigReadError

    if not (cfg.cpu_moe or (cfg.n_cpu_moe is not None and cfg.n_cpu_moe >= 1)):
        return 0
    try:
        if not has_nvidia_gpu():
            return 0
        try:
            return host_memory_budget()
        except ConfigReadError:
            return host_memory_budget(loopback_reserve=0)
    except Exception:
        return 0


class SizeVariantInfo(BaseModel):
    """One size/quant of a model family, serialised for HTTP responses."""

    size_label: str
    params: str
    size_gb: float
    ref: str


def family_size_variants(family: ModelFamily) -> list[SizeVariantInfo]:
    """Build the per-row size-variant strip for a featured ModelFamily, smallest first."""
    variants = sorted(family.variants, key=lambda v: v.size_mb)
    return [
        SizeVariantInfo(
            size_label=_size_variant_label(v.param_count, v.quant),
            params=v.param_count,
            size_gb=v.size_mb / 1024,
            ref=v.hf_repo,
        )
        for v in variants
    ]


def _size_variant_label(param_count: str, quant: str) -> str:
    """Render the compact label for one size variant (``8B Q4_K_M``)."""
    pieces = [p for p in (param_count, quant) if p]
    return " ".join(pieces) if pieces else "--"
