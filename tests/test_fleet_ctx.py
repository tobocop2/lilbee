"""Tests for fleet per-device context sizing (fit_split_ctx)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from lilbee.core.config.enums import KvCacheType
from lilbee.providers.fleet import ctx as ctx_mod
from lilbee.providers.fleet import model_memory as model_memory_mod
from lilbee.providers.fleet.ctx import fit_split_ctx
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.vram import GgufVramEstimate
from lilbee.providers.model_cache import _DYNAMIC_CTX_FLOOR, _DYNAMIC_CTX_QUANTUM

_GB = 1024**3


def _peak_estimator(peak_for: Callable[[int], int], *, cards: int = 1):
    """Fake estimate_instance_footprint whose per-device peak is a function of total ctx.

    Takes the per-slot context and multiplies, as the real estimator does. Each of
    the *cards* devices holds the peak.
    """

    def fake(_model_path: Path, **kw: object) -> GgufVramEstimate:
        peak = peak_for(int(kw["ctx"]) * int(kw["slots"]))  # type: ignore[arg-type]
        return GgufVramEstimate(
            vram_bytes=peak * cards,
            ram_bytes=0,
            unified_bytes=0,
            per_device_vram=(peak,) * cards,
        )

    return fake


def _whole_estimate(_model_path: Path, **kw: object) -> GgufVramEstimate:
    """Fake estimate_instance_footprint with one summed figure and no per-card breakdown."""
    return GgufVramEstimate(
        vram_bytes=int(kw["ctx"]),  # type: ignore[arg-type]
        ram_bytes=0,
        unified_bytes=0,
    )


def _fit(model_path: Path, **overrides: object) -> int:
    kwargs: dict[str, object] = {
        "meta": {"arch": "x"},
        "slots": 4,
        "ratio": (1, 1, 1),
        "per_device_budget_bytes": [80 * _GB, 80 * _GB, 80 * _GB],
        "gpu_layers": -1,
        "flash_attn": True,
        "kv_cache_type": KvCacheType.F16,
        # Large by default so the fit-logic tests are gated by the monkeypatched
        # chat_ctx_ceiling; the ceiling-cap test lowers it.
        "ctx_ceiling": 1_000_000,
        "expert_offload": (),
        "mtp_layers": 0,
        "engine": LLAMA,
    }
    kwargs.update(overrides)
    return fit_split_ctx(model_path, **kwargs)  # type: ignore[arg-type]


class TestFitSplitCtx:
    def test_returns_floor_when_bottleneck_nonpositive(self, monkeypatch) -> None:
        # No budget on a card -> the floor, without estimating.
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", _peak_estimator(lambda _c: 1)
        )
        assert _fit(Path("/m.gguf"), per_device_budget_bytes=[0, 0]) == _DYNAMIC_CTX_FLOOR

    def test_returns_floor_when_even_floor_overflows(self, monkeypatch) -> None:
        # The smallest context already exceeds the budget -> launch at the floor anyway.
        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 131072)
        monkeypatch.setattr(
            model_memory_mod,
            "estimate_instance_footprint",
            _peak_estimator(lambda _c: 999 * _GB),
        )
        assert _fit(Path("/m.gguf")) == _DYNAMIC_CTX_FLOOR

    def test_returns_quantized_ceiling_when_everything_fits(self, monkeypatch) -> None:
        # Every probe fits -> the largest grid point at or below the ceiling.
        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 32768)
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", _peak_estimator(lambda _c: 1)
        )
        result = _fit(Path("/m.gguf"))
        assert (result - _DYNAMIC_CTX_FLOOR) % _DYNAMIC_CTX_QUANTUM == 0
        assert 32768 - _DYNAMIC_CTX_QUANTUM < result <= 32768

    def test_searches_largest_per_slot_within_bottleneck(self, monkeypatch) -> None:
        # peak == total ctx, so the per-slot value is gated at bottleneck / slots.
        budget = 32400  # slots=4 -> per_slot <= 8100
        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 131072)
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", _peak_estimator(lambda c: c, cards=2)
        )
        result = _fit(Path("/m.gguf"), slots=4, per_device_budget_bytes=[budget, budget])
        assert (result - _DYNAMIC_CTX_FLOOR) % _DYNAMIC_CTX_QUANTUM == 0
        assert result * 4 <= budget
        assert (result + _DYNAMIC_CTX_QUANTUM) * 4 > budget

    def test_each_device_share_is_checked_against_its_own_budget(self, monkeypatch) -> None:
        # Unequal cards with a matching unequal split: the big card's share must be
        # allowed to exceed the SMALL card's budget, as long as each share fits
        # its own card. Comparing the max share to the min budget would
        # under-size this fit.
        big_budget, small_budget = 40000, 10000

        def fake(_model_path: Path, **kw: object) -> GgufVramEstimate:
            total = int(kw["ctx"])  # type: ignore[arg-type]
            shares = (total * 4 // 5, total // 5)  # 4:1 split across the two cards
            return GgufVramEstimate(
                vram_bytes=total, ram_bytes=0, unified_bytes=0, per_device_vram=shares
            )

        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 131072)
        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", fake)
        result = _fit(
            Path("/m.gguf"),
            slots=1,
            ratio=(4, 1),
            per_device_budget_bytes=[big_budget, small_budget],
        )
        # Old peak-vs-min sizing would cap total ctx at the small budget (10000);
        # per-device sizing allows the big card's 0.8 share to use its own 40000
        # budget (total up to 50000).
        assert result == 49920
        # Invariant: the estimate at the returned ctx fits every device's budget.
        accepted = fake(Path("/m.gguf"), ctx=result)
        budgets = [big_budget, small_budget]
        assert all(
            share <= room for share, room in zip(accepted.per_device_vram, budgets, strict=True)
        )

    def test_caps_at_ctx_ceiling_below_the_model_max(self, monkeypatch) -> None:
        # Even when the model + cards could hold the full trained context, the split
        # never exceeds the caller's planned working context (bb-ev9): a 235B whose
        # trained ceiling is 262144, planned for a 24576 ctx_ceiling, is capped there
        # so it can't over-commit VRAM and OOM under load.
        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 262144)
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", _peak_estimator(lambda _c: 1)
        )
        result = _fit(Path("/m.gguf"), ctx_ceiling=24576)
        assert 24576 - _DYNAMIC_CTX_QUANTUM < result <= 24576

    def test_an_estimate_with_no_per_card_figures_is_shared_out_by_the_ratio(
        self, monkeypatch
    ) -> None:
        # The whole footprint is not set against the smallest card: the 4:1 split puts
        # 0.8 of it on the 40000 card and 0.2 on the 10000 card, so both hold 49920.
        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 131072)
        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _whole_estimate)
        result = _fit(
            Path("/m.gguf"), slots=1, ratio=(4, 1), per_device_budget_bytes=[40000, 10000]
        )
        assert result == 49920

    @pytest.mark.parametrize("ratio", [(1, 1, 1), (0, 0)], ids=["wrong-length", "sum-zero"])
    def test_a_ratio_that_does_not_describe_the_cards_is_refused(
        self, monkeypatch, ratio: tuple[int, ...]
    ) -> None:
        # A planner bug, not an input to guess at: the error names the ratio and the cards.
        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 131072)
        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _whole_estimate)
        with pytest.raises(ValueError, match=r"tensor split .* does not describe 2 cards"):
            _fit(Path("/m.gguf"), slots=1, ratio=ratio, per_device_budget_bytes=[10000, 10000])

    def test_a_ratio_with_everything_on_one_card_shares_all_of_it_there(self, monkeypatch) -> None:
        # Sum 1 is a valid split: card 0 holds the whole estimate, card 1 none of it.
        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 131072)
        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _whole_estimate)
        result = _fit(
            Path("/m.gguf"), slots=1, ratio=(1, 0), per_device_budget_bytes=[50000, 10000]
        )
        assert result == 49920

    def test_a_share_equal_to_the_budget_fits(self, monkeypatch) -> None:
        # At 8192 each of two cards holds exactly 4096 bytes, its whole budget.
        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 8192)
        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", _whole_estimate)
        result = _fit(Path("/m.gguf"), slots=1, ratio=(1, 1), per_device_budget_bytes=[4096, 4096])
        assert result == 8192

    def test_a_budget_of_one_byte_is_still_searched(self, monkeypatch) -> None:
        # Only a budget of zero or less is the floor; a footprint of nothing fits one byte.
        def nothing(_model_path: Path, **_kw: object) -> GgufVramEstimate:
            return GgufVramEstimate(vram_bytes=0, ram_bytes=0, unified_bytes=0)

        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 8192)
        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", nothing)
        result = _fit(Path("/m.gguf"), slots=1, ratio=(1, 1), per_device_budget_bytes=[1, 1])
        assert result == 8192

    @pytest.mark.parametrize(
        ("total", "ratio", "shares"),
        [(12, (1, 3), (3, 9)), (10, (1, 3), (2, 7)), (9, (1, 0), (9, 0))],
        ids=["exact", "rounds-down", "one-card"],
    )
    def test_the_ratio_share_divides_the_total_by_the_ratio(
        self, total: int, ratio: tuple[int, ...], shares: tuple[int, ...]
    ) -> None:
        assert ctx_mod._shared_by_ratio(total, ratio, len(ratio)) == shares

    def test_a_tight_group_is_sized_per_device_not_as_one_card(self, monkeypatch) -> None:
        # A tight placement launches with no ratio so the engine runs its own fit
        # pass, and the estimator reads the ratio as its device count. Passing the
        # emptiness on made it size the whole model as a single card, which no
        # card's headroom holds, so every context down to the floor was rejected
        # and a 70B on two 24 GiB cards was refused a window it measurably serves.
        seen: list[tuple[int, ...]] = []

        def fake(_model_path: Path, **kw: object) -> GgufVramEstimate:
            ratio: tuple[int, ...] = kw["tensor_split"]  # type: ignore[assignment]
            seen.append(ratio)
            # Weights split across the cards, plus KV proportional to the context.
            per_device = tuple(20 * _GB + int(kw["ctx"]) * int(kw["slots"]) for _ in ratio)
            return GgufVramEstimate(
                vram_bytes=sum(per_device),
                ram_bytes=0,
                unified_bytes=0,
                per_device_vram=per_device,
            )

        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 32768)
        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", fake)
        result = _fit(
            Path("/m.gguf"), slots=1, ratio=(), per_device_budget_bytes=[24 * _GB, 24 * _GB]
        )
        assert seen and all(len(r) == 2 for r in seen)
        assert result > _DYNAMIC_CTX_FLOOR

    def test_a_single_card_keeps_its_empty_ratio(self, monkeypatch) -> None:
        # One card is not a split; deriving a ratio there would make the estimator
        # report a breakdown the launch never asks for.
        seen: list[tuple[int, ...]] = []

        def fake(_model_path: Path, **kw: object) -> GgufVramEstimate:
            seen.append(kw["tensor_split"])  # type: ignore[arg-type]
            return GgufVramEstimate(
                vram_bytes=1, ram_bytes=0, unified_bytes=0, per_device_vram=(1,)
            )

        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 8192)
        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", fake)
        _fit(Path("/m.gguf"), slots=1, ratio=(), per_device_budget_bytes=[24 * _GB])
        assert seen and all(r == () for r in seen)


def _single_estimator(vram_for, unified_for=None, seen=None):
    seen = [] if seen is None else seen
    """Fake estimate_instance_footprint for the single-device fit.

    *vram_for* maps total ctx (per-slot x slots) to discrete-GPU bytes;
    *unified_for* does the same for the unified figure, defaulting to zero so a
    test that charges VRAM cannot pass by reading the wrong field. Every probe's
    kwargs land in *seen*.
    """

    def fake(_model_path: Path, **kw: object) -> GgufVramEstimate:
        seen.append(kw)
        total = int(kw["ctx"]) * int(kw["slots"])  # type: ignore[arg-type]
        return GgufVramEstimate(
            vram_bytes=vram_for(total),
            ram_bytes=0,
            unified_bytes=unified_for(total) if unified_for else 0,
        )

    return fake


def _fit_single(model_path: Path, **overrides: object) -> int:
    kwargs: dict[str, object] = {
        "meta": {"arch": "x"},
        "slots": 1,
        "available_bytes": 40 * _GB,
        "gpu_layers": -1,
        "flash_attn": True,
        "kv_cache_type": KvCacheType.F16,
        "unified": False,
        "on_cpu": False,
        "ctx_ceiling": 1_000_000,
        "expert_offload": (),
        "mtp_layers": 0,
        "engine": LLAMA,
    }
    kwargs.update(overrides)
    return ctx_mod.fit_single_ctx(model_path, **kwargs)  # type: ignore[arg-type]


class TestFitSingleCtx:
    def test_returns_floor_when_there_is_no_budget(self, monkeypatch) -> None:
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", _single_estimator(lambda _c: 1)
        )
        assert _fit_single(Path("/m.gguf"), available_bytes=0) == _DYNAMIC_CTX_FLOOR

    def test_returns_floor_when_even_the_floor_overflows(self, monkeypatch) -> None:
        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 131072)
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", _single_estimator(lambda _c: 999 * _GB)
        )
        assert _fit_single(Path("/m.gguf")) == _DYNAMIC_CTX_FLOOR

    def test_returns_the_quantized_ceiling_when_everything_fits(self, monkeypatch) -> None:
        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 32768)
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", _single_estimator(lambda _c: 1)
        )
        result = _fit_single(Path("/m.gguf"))
        assert (result - _DYNAMIC_CTX_FLOOR) % _DYNAMIC_CTX_QUANTUM == 0
        assert 32768 - _DYNAMIC_CTX_QUANTUM < result <= 32768

    def test_bisects_to_the_largest_window_the_budget_backs(self, monkeypatch) -> None:
        # 1 GiB of weights plus 1 MiB per token: 20 GiB backs just under 19456 tokens.
        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 131072)
        monkeypatch.setattr(
            model_memory_mod,
            "estimate_instance_footprint",
            _single_estimator(lambda c: _GB + c * 1024**2),
        )
        result = _fit_single(Path("/m.gguf"), available_bytes=20 * _GB)
        assert result == 19456

    def test_a_unified_host_is_charged_its_unified_footprint(self, monkeypatch) -> None:
        # VRAM reads as free all the way up; only the unified figure bounds the fit,
        # so a fit that read the wrong field would return the ceiling.
        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 131072)
        monkeypatch.setattr(
            model_memory_mod,
            "estimate_instance_footprint",
            _single_estimator(lambda _c: 0, unified_for=lambda c: _GB + c * 1024**2),
        )
        result = _fit_single(Path("/m.gguf"), available_bytes=20 * _GB, unified=True)
        assert result == 19456


class TestTheFitBacksTheMappedWeights:
    def test_a_unified_host_backs_the_weights_the_unified_figure_leaves_out(
        self, monkeypatch, tmp_path
    ) -> None:
        # 1 MiB per token against 20 GiB: 20480 tokens. Two GiB of weights come off.
        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 131072)

        import json

        from lilbee.providers.fleet import vram as vram_mod

        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF")
        vram_mod._cached_footprint.cache_clear()
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", vram_mod.estimate_instance_footprint
        )
        monkeypatch.setattr(vram_mod, "resolve_gguf_parser", lambda: Path("/fake/gguf-parser"))

        def priced(argv: list[str], _path: str) -> str:
            total = int(argv[argv.index("--ctx-size") + 1]) * 1024**2
            return json.dumps(
                {
                    "metadata": {"fileSize": 2 * _GB},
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

        monkeypatch.setattr(vram_mod, "_run_parser", priced)
        unified = _fit_single(model, available_bytes=20 * _GB, unified=True)
        card = _fit_single(model, available_bytes=20 * _GB, unified=False)
        assert unified == 18432
        assert card == 20480


class TestTheFitChargesWhatTheLaunchRuns:
    """A probe that prices tensors the launch will not hold is not the launch."""

    def test_the_single_fit_passes_the_expert_offload_through(self, monkeypatch) -> None:
        # cpu_moe moves the experts to system memory. Charging them to VRAM
        # shrinks the window for exactly the giant MoE models that need it.
        seen: list[dict] = []
        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 4096)
        monkeypatch.setattr(
            model_memory_mod,
            "estimate_instance_footprint",
            _single_estimator(lambda _c: 1, seen=seen),
        )
        _fit_single(Path("/m.gguf"), expert_offload=("blk.*ffn.*exps.*=CPU",))
        assert seen, "the fit never called the estimator"
        assert all(kw["expert_offload"] == ("blk.*ffn.*exps.*=CPU",) for kw in seen)

    def test_the_split_fit_passes_the_expert_offload_through(self, monkeypatch) -> None:
        seen: list[dict] = []

        def fake(_model_path: Path, **kw: object) -> GgufVramEstimate:
            seen.append(kw)
            return GgufVramEstimate(
                vram_bytes=1, ram_bytes=0, unified_bytes=0, per_device_vram=(1,)
            )

        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 4096)
        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", fake)
        _fit(Path("/m.gguf"), expert_offload=("blk.*ffn.*exps.*=CPU",))
        assert seen, "the fit never called the estimator"
        assert all(kw["expert_offload"] == ("blk.*ffn.*exps.*=CPU",) for kw in seen)


class TestSplitFitMicroBatch:
    @staticmethod
    def _sent(monkeypatch, gpu_layers: int) -> set[int | None]:
        sent: set[int | None] = set()

        def fake(_model_path: Path, **kw: object) -> GgufVramEstimate:
            sent.add(kw.get("ubatch_size"))  # type: ignore[arg-type]
            return GgufVramEstimate(
                vram_bytes=1, ram_bytes=0, unified_bytes=0, per_device_vram=(1, 1, 1)
            )

        monkeypatch.setattr(ctx_mod, "chat_ctx_ceiling", lambda _m, _p: 8192)
        monkeypatch.setattr(model_memory_mod, "estimate_instance_footprint", fake)
        _fit(Path("/m.gguf"), gpu_layers=gpu_layers)
        return sent

    def test_the_fit_sends_the_micro_batch_for_layers_on_the_cards(self, monkeypatch) -> None:
        assert self._sent(monkeypatch, -1) == {1024}

    def test_the_fit_keeps_the_engine_micro_batch_with_no_layer_on_the_cards(
        self, monkeypatch
    ) -> None:
        assert self._sent(monkeypatch, 0) == {None}
