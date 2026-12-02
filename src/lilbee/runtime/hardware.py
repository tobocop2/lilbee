"""Hardware-fit signaling and per-row size-variant grouping for the catalog."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

from cachetools import TTLCache, cached
from pydantic import BaseModel

from lilbee.catalog.header_probe import ExpertLayout
from lilbee.catalog.models import CatalogModel, ModelFamily
from lilbee.core.config import cfg

if TYPE_CHECKING:
    from lilbee.providers.model_cache import CardMemory

_BYTES_PER_GB = 1024**3
_FITS_HEADROOM_BYTES = 1 * _BYTES_PER_GB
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
    level: FitLevel
    headroom_gb: float


def compute_fit(model_size_bytes: int, available_bytes: int) -> FitChip:
    """Classify how a model footprint fits the available memory budget.

    Headroom_gb is positive when the model fits and negative when it
    won't. The 1 GB band between FITS and TIGHT leaves room for the
    inference runtime, KV cache, and OS overhead beyond the raw weight
    file.
    """
    headroom_bytes = available_bytes - model_size_bytes
    headroom_gb = headroom_bytes / _BYTES_PER_GB
    if headroom_bytes >= _FITS_HEADROOM_BYTES:
        level = FitLevel.FITS
    elif headroom_bytes >= 0:
        level = FitLevel.TIGHT
    else:
        level = FitLevel.WONT_RUN
    return FitChip(level=level, headroom_gb=headroom_gb)


def size_bytes_of(size_gb: float) -> int:
    """The whole bytes in a footprint of *size_gb*."""
    return int(size_gb * _BYTES_PER_GB)


def chip_for_size(
    size_gb: float, budget: FitBudget | None, layout_of: Callable[[], ExpertLayout]
) -> FitChip | None:
    """Fit chip for a *size_gb* footprint, or None when it cannot be measured.

    The chip shows the room left, so it reads the layout at every size.
    """
    if budget is None or size_gb <= 0:
        return None
    return compute_fit(size_bytes_of(size_gb), budget.pool_for(False, layout_of))


def fit_for_size(
    size_gb: float, budget: FitBudget | None, layout_of: Callable[[], ExpertLayout]
) -> FitLevel | None:
    """Fit level for a *size_gb* footprint, or None when it cannot be measured.

    The layout is read only where it can change the level.
    """
    if budget is None or size_gb <= 0:
        return None
    size_bytes = size_bytes_of(size_gb)
    return compute_fit(size_bytes, budget.bytes_for(size_bytes, layout_of)).level


def make_fit_filter(
    worst: FitLevel | None,
    budget: FitBudget | None,
    layout_of: Callable[[CatalogModel], ExpertLayout],
) -> Callable[[CatalogModel], bool] | None:
    """Row predicate for a *worst* acceptable fit, or None when no fit was asked for.

    A row whose fit cannot be measured is kept.
    """
    if worst is None:
        return None
    worst_rank = FIT_RANK[worst]

    def keep(model: CatalogModel) -> bool:
        level = fit_for_size(model.size_gb, budget, lambda: layout_of(model))
        return level is None or FIT_RANK[level] <= worst_rank

    return keep


class _LayoutFile(Protocol):
    """A catalog row that names one GGUF file and its size."""

    @property
    def hf_repo(self) -> str: ...

    @property
    def gguf_filename(self) -> str: ...

    @property
    def size_gb(self) -> float: ...


def make_fit_warmup(
    budget: FitBudget | None,
    prefetch: Callable[[Iterable[tuple[str, str]]], None],
) -> Callable[[Iterable[_LayoutFile]], None] | None:
    """Reader of the layouts that *budget* needs for a batch of rows, or None without a budget.

    Only a row inside the layout window is read, so the batch reads at once what the
    fit check would otherwise read one row at a time.
    """
    if budget is None:
        return None

    def warm(rows: Iterable[_LayoutFile]) -> None:
        prefetch(
            (row.hf_repo, row.gguf_filename)
            for row in rows
            if row.size_gb > 0 and budget.needs_layout(size_bytes_of(row.size_gb))
        )

    return warm


@dataclass(frozen=True)
class FitBudget:
    """The memory a model may use: every card, the largest card, and the RAM expert offload adds.

    Neither card figure holds the offload headroom. ``pool`` is the only place that adds it.
    """

    fleet_bytes: int
    card_bytes: int
    offload_headroom_bytes: int = 0

    def pool(self, one_card: bool, layout: ExpertLayout) -> int:
        """The bytes a model may use.

        An engine that runs a model on one card never offloads experts, so it gets the card
        alone. Any other engine gets every card, plus the offload headroom only when the GGUF
        header names experts. A model whose layout is unknown reads as dense.
        """
        if one_card:
            return self.card_bytes
        if layout is ExpertLayout.SPARSE:
            return self.fleet_bytes + self.offload_headroom_bytes
        return self.fleet_bytes

    def pool_for(self, one_card: bool, layout_of: Callable[[], ExpertLayout]) -> int:
        """The bytes a model may use, asking *layout_of* only when the headroom can count."""
        if one_card or not self.offload_headroom_bytes:
            return self.pool(one_card, ExpertLayout.UNKNOWN)
        return self.pool(False, layout_of())

    def needs_layout(self, size_bytes: int) -> bool:
        """True when the expert layout can change the fit level of a model of *size_bytes*.

        A model that fits the cards with room to spare, or does not fit even with the
        offload headroom, reads the same level for every layout.
        """
        return (
            self.offload_headroom_bytes > 0
            and self.fleet_bytes - size_bytes < _FITS_HEADROOM_BYTES
            and size_bytes <= self.fleet_bytes + self.offload_headroom_bytes
        )

    def bytes_for(self, size_bytes: int, layout_of: Callable[[], ExpertLayout]) -> int:
        """The bytes that give a model of *size_bytes* its fit level.

        The layout is read only where it can change that level.
        """
        if self.needs_layout(size_bytes):
            return self.pool_for(False, layout_of)
        return self.fleet_bytes + self.offload_headroom_bytes


def fit_budget() -> FitBudget | None:
    """Memory available to a model after ``cfg.gpu_memory_fraction``, or None on probe failure.

    A model that an engine splits across cards is sized against every card together; a
    model that an engine runs on one card is sized against the largest card. The engine
    of the model picks the figure, and the fleet planner decides the exact placement at
    load time.

    Single entry point so the TUI, the HTTP catalog handler and MCP classify fit against the
    same numbers; otherwise the same model would chip differently in each surface.
    """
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
    """System memory the fit budget may borrow when expert offload is configured.

    A sparse model's experts live in system RAM under offload, so a host whose
    budget is discrete VRAM can run a model larger than that VRAM and must not
    be told otherwise. Zero unless the budget really is device memory: every
    other path (Apple unified memory, a non-NVIDIA or CPU-only host) already
    reports system RAM, and adding it twice would invent capacity. Zero too for a
    non-positive ``n_cpu_moe``, which offloads nothing. A row counts this room only when
    its GGUF header names experts; the planner sizes the real placement at load time.

    Scaled from installed RAM, not from what is free this instant, to match the
    capacity basis of the VRAM budget it is added to. Mixing the two made a
    catalog entry fit or not fit depending on whatever else the machine happened
    to be doing when the page was drawn, and shrank the budget exactly when
    another model was already resident.
    """
    from lilbee.providers.model_cache import has_nvidia_gpu, total_system_memory

    if not (cfg.cpu_moe or (cfg.n_cpu_moe is not None and cfg.n_cpu_moe >= 1)):
        return 0
    try:
        if not has_nvidia_gpu():
            return 0
        return int(total_system_memory() * cfg.gpu_memory_fraction)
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
