"""Kept fit answers for tests of the surfaces that read them."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from types import SimpleNamespace

from lilbee.catalog.models import CatalogModel
from lilbee.catalog.runnable import TASK_ROLE
from lilbee.modelhub.fit_judge import KeptFits
from lilbee.runtime.hardware import FitChip, FitLevel


def nothing_kept(largest_file: int | None = None) -> KeptFits:
    """No model was judged; a file over *largest_file* bytes is still too large."""
    return KeptFits({role: "" for role in TASK_ROLE.values()}, {}, largest_file)


@dataclass(frozen=True)
class SizedFits(KeptFits):
    """Every model with a size was judged against a pool of *pool_gb*."""

    pool_gb: float = 0.0

    def of_model(self, model: CatalogModel) -> FitChip | None:
        if model.size_gb <= 0:
            return None
        if model.size_gb > self.pool_gb:
            return FitChip(FitLevel.WONT_RUN, "It needs more memory.")
        return FitChip(FitLevel.TIGHT if self.pool_gb - model.size_gb < 1 else FitLevel.FITS)

    def of_row(self, model: CatalogModel, installed: Iterable[str]) -> FitChip | None:
        return self.of_model(model)


def fits_in(pool_gb: float) -> SizedFits:
    """The answers of a planner with *pool_gb* of memory."""
    return SizedFits({}, {}, pool_gb=pool_gb)


def judge_with(kept: KeptFits) -> SimpleNamespace:
    """A fit judge that only gives *kept*."""
    return SimpleNamespace(kept=lambda: kept)
