"""Tests for ``lilbee.runtime.hardware``."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from conftest import make_test_catalog_model
from lilbee.catalog.header_probe import ExpertLayout
from lilbee.catalog.models import CatalogModel, ModelFamily, ModelVariant
from lilbee.runtime.hardware import (
    FIT_RANK,
    FitBudget,
    FitChip,
    FitLevel,
    SizeVariantInfo,
    available_memory_for_fit,
    chip_for_size,
    compute_fit,
    family_size_variants,
    fit_for_size,
    make_fit_filter,
)

_GB = 1024**3


def _unreached(*_: object) -> ExpertLayout:
    raise AssertionError("the layout was read for a row that needs no layout")


def test_fits_when_headroom_at_least_one_gb() -> None:
    chip = compute_fit(model_size_bytes=4 * _GB, available_bytes=8 * _GB)
    assert chip.level is FitLevel.FITS
    assert chip.headroom_gb == 4.0


def test_tight_when_headroom_under_one_gb() -> None:
    chip = compute_fit(model_size_bytes=int(7.5 * _GB), available_bytes=8 * _GB)
    assert chip.level is FitLevel.TIGHT
    assert 0 <= chip.headroom_gb < 1


def test_tight_at_exact_zero_headroom() -> None:
    chip = compute_fit(model_size_bytes=8 * _GB, available_bytes=8 * _GB)
    assert chip.level is FitLevel.TIGHT
    assert chip.headroom_gb == 0.0


def test_wont_run_when_oversized() -> None:
    chip = compute_fit(model_size_bytes=10 * _GB, available_bytes=8 * _GB)
    assert chip.level is FitLevel.WONT_RUN
    assert chip.headroom_gb == -2.0


def test_fits_at_exact_one_gb_boundary() -> None:
    chip = compute_fit(model_size_bytes=7 * _GB, available_bytes=8 * _GB)
    assert chip.level is FitLevel.FITS
    assert chip.headroom_gb == 1.0


def test_chip_is_immutable() -> None:
    import dataclasses

    chip = compute_fit(model_size_bytes=4 * _GB, available_bytes=8 * _GB)
    try:
        chip.level = FitLevel.WONT_RUN  # type: ignore[misc]
    except dataclasses.FrozenInstanceError:
        return
    raise AssertionError("FitChip should be frozen")


def test_fit_for_size_classifies_a_footprint_against_the_budget() -> None:
    assert fit_for_size(4.0, FitBudget(8 * _GB), _unreached) is FitLevel.FITS
    assert fit_for_size(7.5, FitBudget(8 * _GB), _unreached) is FitLevel.TIGHT
    assert fit_for_size(10.0, FitBudget(8 * _GB), _unreached) is FitLevel.WONT_RUN


def test_fit_for_size_is_unknown_without_a_budget() -> None:
    assert fit_for_size(4.0, None, _unreached) is None


def test_fit_for_size_is_unknown_without_a_size() -> None:
    assert fit_for_size(0.0, FitBudget(8 * _GB), _unreached) is None


def test_chip_for_size_returns_the_full_chip_for_a_footprint() -> None:
    budget = FitBudget(8 * _GB)
    assert chip_for_size(4.0, budget, _unreached) == FitChip(level=FitLevel.FITS, headroom_gb=4.0)
    assert chip_for_size(10.0, budget, _unreached) == FitChip(
        level=FitLevel.WONT_RUN, headroom_gb=-2.0
    )


def test_chip_for_size_is_unknown_without_a_budget_or_size() -> None:
    assert chip_for_size(4.0, None, _unreached) is None
    assert chip_for_size(0.0, FitBudget(8 * _GB), _unreached) is None
    assert chip_for_size(-1.0, FitBudget(8 * _GB), _unreached) is None


def test_fit_rank_covers_every_level_best_first() -> None:
    assert set(FIT_RANK) == set(FitLevel)
    assert [FIT_RANK[level] for level in FitLevel] == [0, 1, 2]


def test_make_fit_filter_returns_no_predicate_without_a_threshold() -> None:
    assert make_fit_filter(None, FitBudget(8 * _GB), _unreached) is None


def test_fit_filter_keeps_rows_no_worse_than_the_threshold() -> None:
    keep = make_fit_filter(FitLevel.TIGHT, FitBudget(8 * _GB), _unreached)
    assert keep is not None
    assert keep(make_test_catalog_model(size_gb=4.0)) is True
    assert keep(make_test_catalog_model(size_gb=7.5)) is True
    assert keep(make_test_catalog_model(size_gb=10.0)) is False


def test_fit_filter_at_fits_drops_a_tight_row() -> None:
    keep = make_fit_filter(FitLevel.FITS, FitBudget(8 * _GB), _unreached)
    assert keep is not None
    assert keep(make_test_catalog_model(size_gb=7.5)) is False


def test_fit_filter_keeps_a_row_whose_size_is_unknown() -> None:
    """An unmeasurable row is kept: the host cannot prove it will not run."""
    keep = make_fit_filter(FitLevel.FITS, FitBudget(8 * _GB), _unreached)
    assert keep is not None
    assert keep(make_test_catalog_model(size_gb=0.0)) is True


def test_fit_filter_keeps_every_row_when_the_memory_probe_failed() -> None:
    keep = make_fit_filter(FitLevel.FITS, None, _unreached)
    assert keep is not None
    assert keep(make_test_catalog_model(size_gb=500.0)) is True


_OFFLOAD_BUDGET = FitBudget(device_bytes=8 * _GB, offload_headroom_bytes=16 * _GB)


def _layout(
    layout: ExpertLayout, reads: list[ExpertLayout] | None = None
) -> Callable[[], ExpertLayout]:
    def read() -> ExpertLayout:
        if reads is not None:
            reads.append(layout)
        return layout

    return read


@pytest.mark.parametrize(
    ("size_gb", "dense_level", "sparse_level"),
    [
        (7.5, FitLevel.TIGHT, FitLevel.FITS),
        (9.0, FitLevel.WONT_RUN, FitLevel.FITS),
        (20.0, FitLevel.WONT_RUN, FitLevel.FITS),
        (23.5, FitLevel.WONT_RUN, FitLevel.TIGHT),
        (25.0, FitLevel.WONT_RUN, FitLevel.WONT_RUN),
        (24.0, FitLevel.WONT_RUN, FitLevel.TIGHT),
    ],
)
def test_budget_credits_headroom_only_to_sparse_model(
    size_gb: float, dense_level: FitLevel, sparse_level: FitLevel
) -> None:
    dense = fit_for_size(size_gb, _OFFLOAD_BUDGET, _layout(ExpertLayout.DENSE))
    sparse = fit_for_size(size_gb, _OFFLOAD_BUDGET, _layout(ExpertLayout.SPARSE))
    assert (dense, sparse) == (dense_level, sparse_level)


def test_dense_row_chip_reports_the_shortfall_without_the_credit() -> None:
    dense = chip_for_size(20.0, _OFFLOAD_BUDGET, _layout(ExpertLayout.DENSE))
    sparse = chip_for_size(20.0, _OFFLOAD_BUDGET, _layout(ExpertLayout.SPARSE))
    assert dense == FitChip(level=FitLevel.WONT_RUN, headroom_gb=-12.0)
    assert sparse == FitChip(level=FitLevel.FITS, headroom_gb=4.0)


def test_unknown_layout_gets_no_credit() -> None:
    level = fit_for_size(20.0, _OFFLOAD_BUDGET, _layout(ExpertLayout.UNKNOWN))
    assert level is FitLevel.WONT_RUN


@pytest.mark.parametrize("size_gb", [2.0, 7.0])
def test_budget_does_not_probe_when_model_fits_the_card(size_gb: float) -> None:
    reads: list[ExpertLayout] = []
    level = fit_for_size(size_gb, _OFFLOAD_BUDGET, _layout(ExpertLayout.SPARSE, reads))
    assert (level, reads) == (FitLevel.FITS, [])


def test_budget_probes_at_the_first_size_that_is_not_a_clear_fit() -> None:
    reads: list[ExpertLayout] = []
    fit_for_size(7.01, _OFFLOAD_BUDGET, _layout(ExpertLayout.DENSE, reads))
    assert reads == [ExpertLayout.DENSE]


@pytest.mark.parametrize(
    ("size_gb", "headroom_gb"), [(2.0, 22.0), (7.0, 17.0), (25.0, -1.0), (40.0, -16.0)]
)
@pytest.mark.parametrize("layout", [ExpertLayout.DENSE, ExpertLayout.SPARSE, ExpertLayout.UNKNOWN])
def test_headroom_figure_outside_the_layout_window_equals_the_credited_base(
    size_gb: float, headroom_gb: float, layout: ExpertLayout
) -> None:
    reads: list[ExpertLayout] = []
    chip = chip_for_size(size_gb, _OFFLOAD_BUDGET, _layout(layout, reads))
    assert chip is not None
    assert (chip.headroom_gb, reads) == (headroom_gb, [])


@pytest.mark.parametrize("headroom", [0, -1])
def test_budget_does_not_probe_without_offload(headroom: int) -> None:
    reads: list[ExpertLayout] = []
    budget = FitBudget(device_bytes=8 * _GB, offload_headroom_bytes=headroom)
    level = fit_for_size(7.5, budget, _layout(ExpertLayout.SPARSE, reads))
    assert (level, reads) == (FitLevel.TIGHT, [])


def test_fit_warmup_reads_only_rows_inside_the_window() -> None:
    from lilbee.runtime.hardware import make_fit_warmup

    asked: list[tuple[str, str]] = []
    warm = make_fit_warmup(_OFFLOAD_BUDGET, lambda files: asked.extend(files))
    assert warm is not None
    rows = [
        make_test_catalog_model(hf_repo="a/in", gguf_filename="in.gguf", size_gb=20.0),
        make_test_catalog_model(hf_repo="a/small", gguf_filename="small.gguf", size_gb=2.0),
        make_test_catalog_model(hf_repo="a/huge", gguf_filename="huge.gguf", size_gb=90.0),
        make_test_catalog_model(hf_repo="a/none", gguf_filename="none.gguf", size_gb=0.0),
    ]
    warm(rows)
    assert asked == [("a/in", "in.gguf")]


def test_fit_warmup_needs_a_budget() -> None:
    from lilbee.runtime.hardware import make_fit_warmup

    assert make_fit_warmup(None, lambda files: None) is None


def test_budget_cpu_only_host_gives_no_credit(monkeypatch) -> None:
    """A host without an NVIDIA card has system memory as its budget and no headroom."""
    import lilbee.providers.model_cache as mc
    from lilbee.core.config import cfg
    from lilbee.runtime import hardware

    hardware._available_memory_cache.clear()
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.5)
    monkeypatch.setattr(cfg, "cpu_moe", True)
    monkeypatch.setattr(mc, "has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(mc, "total_system_memory", lambda: 64 * _GB)
    monkeypatch.setattr(mc, "get_available_memory", lambda fraction, *, total=False: 32 * _GB)
    budget = available_memory_for_fit()
    assert budget == FitBudget(device_bytes=32 * _GB, offload_headroom_bytes=0)
    assert fit_for_size(40.0, budget, _unreached) is FitLevel.WONT_RUN


def test_fit_filter_reads_the_layout_of_each_row() -> None:
    sparse = make_test_catalog_model(hf_repo="acme/moe", size_gb=20.0)
    dense = make_test_catalog_model(hf_repo="acme/dense", size_gb=20.0)

    def layout_of(model: CatalogModel) -> ExpertLayout:
        return ExpertLayout.SPARSE if model.hf_repo == "acme/moe" else ExpertLayout.DENSE

    keep = make_fit_filter(FitLevel.FITS, _OFFLOAD_BUDGET, layout_of)
    assert keep is not None
    assert (keep(sparse), keep(dense)) == (True, False)


def test_available_memory_for_fit_sums_whole_fleet(monkeypatch) -> None:
    """The fit chip must ask for the whole-fleet total (total=True) so a model
    that tensor-splits across cards isn't wrongly marked 'won't run'."""
    import lilbee.providers.model_cache as mc
    from lilbee.core.config import cfg

    cfg.gpu_memory_fraction = 0.5
    captured: dict[str, object] = {}

    def fake(fraction: float, *, total: bool = False) -> int:
        captured["total"] = total
        # one 16 GB card vs four 16 GB cards summed
        return int((64 if total else 16) * _GB * fraction)

    monkeypatch.setattr(mc, "get_available_memory", fake)
    assert available_memory_for_fit() == FitBudget(device_bytes=32 * _GB)
    assert captured["total"] is True


def test_available_memory_for_fit_returns_none_when_probe_raises(monkeypatch) -> None:
    import lilbee.providers.model_cache as mc

    def boom(_fraction: float, *, total: bool = False) -> int:
        raise RuntimeError("psutil missing")

    monkeypatch.setattr(mc, "get_available_memory", boom)
    assert available_memory_for_fit() is None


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

    assert hardware._expert_offload_headroom() == 32 * 10**9


def _count_probes(monkeypatch) -> dict[str, int]:
    """Replace the memory probe with a counter returning 64 GB scaled by the fraction."""
    import lilbee.providers.model_cache as mc

    calls = {"n": 0}

    def fake(fraction: float, *, total: bool = False) -> int:
        calls["n"] += 1
        return int(64 * _GB * fraction)

    monkeypatch.setattr(mc, "get_available_memory", fake)
    return calls


def test_available_memory_for_fit_caches_within_ttl(monkeypatch) -> None:
    """Repeated calls within the TTL share one probe and add the headroom every time."""
    from lilbee.core.config import cfg
    from lilbee.runtime import hardware

    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.5)
    monkeypatch.setattr(hardware, "_expert_offload_headroom", lambda: 3 * _GB)
    calls = _count_probes(monkeypatch)

    first = available_memory_for_fit()
    second = available_memory_for_fit()

    assert first == second == FitBudget(device_bytes=32 * _GB, offload_headroom_bytes=3 * _GB)
    assert calls["n"] == 1


def test_available_memory_for_fit_invalidates_on_fraction_change(monkeypatch) -> None:
    """A config change invalidates the cache and re-probes."""
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.5)
    calls = _count_probes(monkeypatch)

    available_memory_for_fit()
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.8)
    available_memory_for_fit()

    assert calls["n"] == 2


def test_available_memory_for_fit_does_not_cache_a_failed_probe(monkeypatch) -> None:
    """A probe failure reports None and the next call probes again."""
    import lilbee.providers.model_cache as mc

    calls = {"n": 0}

    def failing(fraction: float, *, total: bool = False) -> int:
        calls["n"] += 1
        raise RuntimeError("nvidia-smi timed out")

    monkeypatch.setattr(mc, "get_available_memory", failing)

    assert available_memory_for_fit() is None
    assert available_memory_for_fit() is None
    assert calls["n"] == 2
