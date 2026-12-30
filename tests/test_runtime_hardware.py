"""Tests for ``lilbee.runtime.hardware``."""

from __future__ import annotations

import pytest

from conftest import make_test_catalog_model
from lilbee.catalog.models import ModelFamily, ModelVariant
from lilbee.providers.model_cache import CardMemory
from lilbee.runtime.hardware import (
    FIT_RANK,
    FitBudget,
    FitChip,
    FitLevel,
    SizeVariantInfo,
    family_size_variants,
    fit_budget,
    make_fit_filter,
)

_GB = 1024**3


def test_fit_rank_covers_every_level_best_first() -> None:
    assert set(FIT_RANK) == set(FitLevel)
    assert [FIT_RANK[level] for level in FitLevel] == [0, 1, 2]


def test_no_threshold_makes_no_filter() -> None:
    assert make_fit_filter(None, lambda model: FitChip(FitLevel.FITS)) is None


@pytest.mark.parametrize(
    ("worst", "kept"),
    [
        (FitLevel.FITS, ["fits", "not judged"]),
        (FitLevel.TIGHT, ["fits", "tight", "not judged"]),
        (FitLevel.WONT_RUN, ["fits", "tight", "wont_run", "not judged"]),
    ],
)
def test_the_filter_keeps_the_rows_no_worse_than_the_threshold_and_the_unjudged(
    worst: FitLevel, kept: list[str]
) -> None:
    chips = {str(level): FitChip(level) for level in FitLevel}
    keep = make_fit_filter(worst, lambda model: chips.get(model.hf_repo))
    assert keep is not None
    names = [*chips, "not judged"]
    assert [n for n in names if keep(make_test_catalog_model(hf_repo=n))] == kept


def _fake_card_memory(monkeypatch, *, fleet_gb: int, card_gb: int) -> None:
    """Make the probe report a fleet of *fleet_gb* whose largest card holds *card_gb*."""
    import lilbee.providers.model_cache as mc
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.5)
    monkeypatch.setattr(
        mc,
        "get_card_memory",
        lambda fraction: CardMemory(
            fleet=int(fleet_gb * _GB * fraction), largest_card=int(card_gb * _GB * fraction)
        ),
    )


def test_fit_budget_keeps_the_fleet_and_the_largest_card(monkeypatch) -> None:
    _fake_card_memory(monkeypatch, fleet_gb=64, card_gb=16)
    assert fit_budget() == FitBudget(fleet_bytes=32 * _GB, card_bytes=8 * _GB)


def test_fit_budget_is_none_when_the_probe_raises(monkeypatch) -> None:
    import lilbee.providers.model_cache as mc

    def boom(_fraction: float) -> None:
        raise RuntimeError("psutil missing")

    monkeypatch.setattr(mc, "get_card_memory", boom)
    assert fit_budget() is None


def _variant(repo: str, params: str, quant: str, size_mb: int) -> ModelVariant:
    return ModelVariant(
        hf_repo=repo,
        filename="*.gguf",
        param_count=params,
        quant=quant,
        size_mb=size_mb,
    )


def test_family_size_variants_orders_by_size_and_builds_label() -> None:
    family = ModelFamily(
        slug="qwen3",
        name="Qwen3",
        task="chat",
        description="",
        variants=(
            _variant("Qwen/Qwen3-8B-GGUF", "8B", "Q4_K_M", 5 * 1024),
            _variant("Qwen/Qwen3-0.6B-GGUF", "0.6B", "Q4_K_M", 512),
        ),
    )
    out = family_size_variants(family)
    assert [v.params for v in out] == ["0.6B", "8B"]
    assert out[0] == SizeVariantInfo(
        size_label="0.6B Q4_K_M", params="0.6B", size_gb=0.5, ref="Qwen/Qwen3-0.6B-GGUF"
    )
    assert out[1].size_label == "8B Q4_K_M"


def test_family_size_variants_handles_missing_param_or_quant() -> None:
    family = ModelFamily(
        slug="anon",
        name="Anon",
        task="chat",
        description="",
        variants=(_variant("anon/repo", "", "", 100),),
    )
    [only] = family_size_variants(family)
    assert only.size_label == "--"
    assert only.params == ""


def test_expert_offload_headroom_is_capacity_not_free_right_now(monkeypatch) -> None:
    """The fit budget it joins is capacity-based; mixing bases makes it drift.

    Sizing from what is free this instant made a catalog entry fit or not fit
    depending on whatever else the machine was doing, and shrank the budget
    exactly when another model was already resident.
    """
    from lilbee.core.config import cfg
    from lilbee.providers import model_cache
    from lilbee.runtime import hardware

    monkeypatch.setattr(cfg, "cpu_moe", True, raising=False)
    monkeypatch.setattr(cfg, "n_cpu_moe", None, raising=False)
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.5, raising=False)
    monkeypatch.setattr(model_cache, "has_nvidia_gpu", lambda: True)
    monkeypatch.setattr(model_cache, "total_system_memory", lambda: 64 * 10**9)
    # A machine busy right now must not shrink a capacity-based budget.
    monkeypatch.setattr(model_cache, "free_system_memory", lambda: 1 * 10**9)

    assert hardware._expert_offload_headroom() == 64 * 10**9 - 4 * 1024**3


def _count_probes(monkeypatch) -> dict[str, int]:
    """Replace the memory probe with a counter returning 64 GB scaled by the fraction."""
    import lilbee.providers.model_cache as mc

    calls = {"n": 0}

    def fake(fraction: float) -> CardMemory:
        calls["n"] += 1
        return CardMemory(fleet=int(64 * _GB * fraction), largest_card=int(64 * _GB * fraction))

    monkeypatch.setattr(mc, "get_card_memory", fake)
    return calls


def test_fit_budget_caches_within_ttl(monkeypatch) -> None:
    """Repeated calls within the TTL share one probe and carry the headroom every time."""
    from lilbee.core.config import cfg
    from lilbee.runtime import hardware

    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.5)
    monkeypatch.setattr(hardware, "_expert_offload_headroom", lambda: 3 * _GB)
    calls = _count_probes(monkeypatch)

    first = fit_budget()
    second = fit_budget()

    assert first == second == FitBudget(32 * _GB, 32 * _GB, offload_headroom_bytes=3 * _GB)
    assert calls["n"] == 1


def test_fit_budget_invalidates_on_fraction_change(monkeypatch) -> None:
    """A config change invalidates the cache and re-probes."""
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.5)
    calls = _count_probes(monkeypatch)

    fit_budget()
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.8)
    fit_budget()

    assert calls["n"] == 2


def test_fit_budget_does_not_cache_a_failed_probe(monkeypatch) -> None:
    """A probe failure reports None and the next call probes again."""
    import lilbee.providers.model_cache as mc

    calls = {"n": 0}

    def failing(fraction: float) -> CardMemory:
        calls["n"] += 1
        raise RuntimeError("nvidia-smi timed out")

    monkeypatch.setattr(mc, "get_card_memory", failing)

    assert fit_budget() is None
    assert fit_budget() is None
    assert calls["n"] == 2


def test_fit_budget_keeps_the_offload_headroom_out_of_both_figures(monkeypatch) -> None:
    """The headroom is its own field: the fleet and the card figure stay plain memory."""
    from lilbee.runtime import hardware

    _fake_card_memory(monkeypatch, fleet_gb=64, card_gb=16)
    monkeypatch.setattr(hardware, "_expert_offload_headroom", lambda: 3 * _GB)
    assert fit_budget() == FitBudget(32 * _GB, 8 * _GB, offload_headroom_bytes=3 * _GB)
