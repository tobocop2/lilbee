"""Tests for ``lilbee.runtime.hardware``."""

from __future__ import annotations

from collections.abc import Callable

from conftest import make_test_catalog_model
from lilbee.catalog.header_probe import ExpertLayout
from lilbee.catalog.models import ModelFamily, ModelVariant
from lilbee.catalog.types import ModelTask
from lilbee.providers.model_cache import CardMemory
from lilbee.runtime.hardware import (
    FIT_RANK,
    FitBudget,
    FitChip,
    FitLevel,
    SizeVariantInfo,
    chip_for_size,
    compute_fit,
    family_size_variants,
    fit_budget,
    fit_for_size,
    make_fit_filter,
    make_fit_warmup,
    size_bytes_of,
)

_GB = 1024**3


def _unknown() -> ExpertLayout:
    return ExpertLayout.UNKNOWN


def _unknown_of(_model: object) -> ExpertLayout:
    return ExpertLayout.UNKNOWN


def _flat(total: int) -> FitBudget:
    """A budget whose fleet and largest card are the same *total* bytes, with no offload."""
    return FitBudget(fleet_bytes=total, card_bytes=total)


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
    assert fit_for_size(4.0, _flat(8 * _GB), _unknown) is FitLevel.FITS
    assert fit_for_size(7.5, _flat(8 * _GB), _unknown) is FitLevel.TIGHT
    assert fit_for_size(10.0, _flat(8 * _GB), _unknown) is FitLevel.WONT_RUN


def test_fit_for_size_is_unknown_without_a_budget() -> None:
    assert fit_for_size(4.0, None, _unknown) is None


def test_fit_for_size_is_unknown_without_a_size() -> None:
    assert fit_for_size(0.0, _flat(8 * _GB), _unknown) is None


def test_chip_for_size_returns_the_full_chip_for_a_footprint() -> None:
    eight = _flat(8 * _GB)
    assert chip_for_size(4.0, eight, _unknown) == FitChip(level=FitLevel.FITS, headroom_gb=4.0)
    assert chip_for_size(10.0, eight, _unknown) == FitChip(
        level=FitLevel.WONT_RUN, headroom_gb=-2.0
    )


def test_chip_for_size_is_unknown_without_a_budget_or_size() -> None:
    assert chip_for_size(4.0, None, _unknown) is None
    assert chip_for_size(0.0, _flat(8 * _GB), _unknown) is None
    assert chip_for_size(-1.0, _flat(8 * _GB), _unknown) is None


def test_fit_rank_covers_every_level_best_first() -> None:
    assert set(FIT_RANK) == set(FitLevel)
    assert [FIT_RANK[level] for level in FitLevel] == [0, 1, 2]


def test_make_fit_filter_returns_no_predicate_without_a_threshold() -> None:
    assert make_fit_filter(None, _flat(8 * _GB), _unknown_of) is None


def test_fit_filter_keeps_rows_no_worse_than_the_threshold() -> None:
    keep = make_fit_filter(FitLevel.TIGHT, _flat(8 * _GB), _unknown_of)
    assert keep is not None
    assert keep(make_test_catalog_model(size_gb=4.0)) is True
    assert keep(make_test_catalog_model(size_gb=7.5)) is True
    assert keep(make_test_catalog_model(size_gb=10.0)) is False


def test_fit_filter_at_fits_drops_a_tight_row() -> None:
    keep = make_fit_filter(FitLevel.FITS, _flat(8 * _GB), _unknown_of)
    assert keep is not None
    assert keep(make_test_catalog_model(size_gb=7.5)) is False


def test_fit_filter_keeps_a_row_whose_size_is_unknown() -> None:
    """An unmeasurable row is kept: the host cannot prove it will not run."""
    keep = make_fit_filter(FitLevel.FITS, _flat(8 * _GB), _unknown_of)
    assert keep is not None
    assert keep(make_test_catalog_model(size_gb=0.0)) is True


def test_fit_filter_keeps_every_row_when_the_memory_probe_failed() -> None:
    keep = make_fit_filter(FitLevel.FITS, None, _unknown_of)
    assert keep is not None
    assert keep(make_test_catalog_model(size_gb=500.0)) is True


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


# A host with one 8 GiB card at 0.75 (6 GiB usable) and 24 GiB of RAM headroom for offload.
_CARD = 6 * _GB
_ROOM = 24 * _GB
_OFFLOAD = FitBudget(fleet_bytes=_CARD, card_bytes=_CARD, offload_headroom_bytes=_ROOM)


def test_pool_gives_a_one_card_engine_the_card_and_never_the_headroom() -> None:
    for layout in ExpertLayout:
        assert _OFFLOAD.pool(True, layout) == _CARD


def test_pool_adds_the_headroom_for_a_sparse_header() -> None:
    assert _OFFLOAD.pool(False, ExpertLayout.SPARSE) == _CARD + _ROOM


def test_pool_withholds_the_headroom_from_a_dense_or_unknown_header() -> None:
    assert _OFFLOAD.pool(False, ExpertLayout.DENSE) == _CARD
    assert _OFFLOAD.pool(False, ExpertLayout.UNKNOWN) == _CARD


def test_pool_without_offload_is_the_plain_figure_for_every_layout() -> None:
    plain = FitBudget(fleet_bytes=_CARD, card_bytes=_CARD)
    for layout in ExpertLayout:
        assert plain.pool(False, layout) == _CARD


def _layout(layout: ExpertLayout) -> tuple[Callable[[], ExpertLayout], list[int]]:
    """A layout reader that answers *layout*; the list counts its calls."""
    calls: list[int] = []

    def read() -> ExpertLayout:
        calls.append(1)
        return layout

    return read, calls


def test_pool_for_asks_for_the_layout_only_where_the_headroom_can_count() -> None:
    read, calls = _layout(ExpertLayout.SPARSE)
    assert _OFFLOAD.pool_for(True, read) == _CARD
    assert FitBudget(fleet_bytes=_CARD, card_bytes=_CARD).pool_for(False, read) == _CARD
    assert calls == []
    assert _OFFLOAD.pool_for(False, read) == _CARD + _ROOM
    assert calls == [1]


def test_a_dense_header_gets_no_headroom_whatever_the_model_does() -> None:
    read, _ = _layout(ExpertLayout.DENSE)
    assert _OFFLOAD.pool_for(False, read) == _CARD


def test_the_layout_window_is_where_the_headroom_changes_the_fit_level() -> None:
    assert _OFFLOAD.needs_layout(int(0.5 * _GB)) is False  # fits the card with room to spare
    assert _OFFLOAD.needs_layout(int(8.5 * _GB)) is True  # wont_run on the card alone
    assert _OFFLOAD.needs_layout(int(60 * _GB)) is False  # wont_run even with the room
    plain = FitBudget(fleet_bytes=_CARD, card_bytes=_CARD)
    assert plain.needs_layout(int(8.5 * _GB)) is False


def test_bytes_for_reads_the_layout_inside_the_window_only() -> None:
    read, calls = _layout(ExpertLayout.DENSE)
    assert _OFFLOAD.bytes_for(int(8.5 * _GB), read) == _CARD
    assert calls == [1]
    assert _OFFLOAD.bytes_for(int(0.5 * _GB), read) == _CARD + _ROOM
    assert calls == [1]


def test_fit_for_size_reads_no_layout_where_it_cannot_change_the_level() -> None:
    read, calls = _layout(ExpertLayout.DENSE)
    assert fit_for_size(0.5, _OFFLOAD, read) is FitLevel.FITS
    assert fit_for_size(60.0, _OFFLOAD, read) is FitLevel.WONT_RUN
    assert calls == []
    assert fit_for_size(8.5, _OFFLOAD, read) is FitLevel.WONT_RUN
    assert calls == [1]


def test_the_chip_reads_the_layout_at_every_size() -> None:
    read, calls = _layout(ExpertLayout.SPARSE)
    chip = chip_for_size(0.5, _OFFLOAD, read)
    assert chip == FitChip(level=FitLevel.FITS, headroom_gb=29.5)
    assert calls == [1]


def test_the_fit_filter_drops_a_dense_model_the_headroom_would_have_kept() -> None:
    layouts = {"dense": ExpertLayout.DENSE, "sparse": ExpertLayout.SPARSE}
    keep = make_fit_filter(FitLevel.FITS, _OFFLOAD, lambda model: layouts[model.hf_repo])
    assert keep is not None
    for task in (ModelTask.CHAT, ModelTask.EMBEDDING):
        assert keep(make_test_catalog_model(size_gb=8.5, task=task, hf_repo="dense")) is False
        assert keep(make_test_catalog_model(size_gb=8.5, task=task, hf_repo="sparse")) is True


def test_size_bytes_of_is_whole_bytes() -> None:
    assert size_bytes_of(8.5) == int(8.5 * _GB)


def test_the_warmup_is_none_without_a_budget() -> None:
    assert make_fit_warmup(None, lambda files: None) is None


def test_the_warmup_reads_only_rows_inside_the_layout_window() -> None:
    seen: list[tuple[str, str]] = []
    warm = make_fit_warmup(_OFFLOAD, lambda files: seen.extend(files))
    assert warm is not None
    inside = make_test_catalog_model(size_gb=8.5, hf_repo="in", gguf_filename="a.gguf")
    small = make_test_catalog_model(size_gb=0.5, hf_repo="small", gguf_filename="b.gguf")
    huge = make_test_catalog_model(size_gb=60.0, hf_repo="huge", gguf_filename="c.gguf")
    unsized = make_test_catalog_model(size_gb=0.0, hf_repo="zero", gguf_filename="d.gguf")
    warm([inside, small, huge, unsized])
    assert seen == [("in", "a.gguf")]
