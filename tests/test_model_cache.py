"""Tests for the loader-mode helpers (kv-size, dynamic ctx, available memory)."""

from __future__ import annotations

import os
import platform
from types import SimpleNamespace
from unittest import mock

import pytest

from lilbee.core import system as system_mod
from lilbee.core.config import cfg
from lilbee.providers.fleet.gpu_backends.nvidia import CardTotal
from lilbee.providers.model_cache import (
    _DYNAMIC_CTX_FLOOR,
    _KV_BYTES_PER_CTX_TOKEN,
    CardMemory,
    _try_nvidia_memory,
    compute_dynamic_ctx,
    free_system_memory,
    get_available_memory,
    get_card_memory,
    has_nvidia_gpu,
    kv_bytes_per_token,
    total_system_memory,
)
from tests._nvidia_smi import prints


class TestKvBytesPerToken:
    def test_returns_default_when_meta_is_empty(self) -> None:
        assert kv_bytes_per_token({}) == _KV_BYTES_PER_CTX_TOKEN

    def test_returns_default_when_meta_is_none(self) -> None:
        assert kv_bytes_per_token(None) == _KV_BYTES_PER_CTX_TOKEN

    def test_uses_key_value_lengths_when_present(self) -> None:
        meta = {
            "block_count": "32",
            "head_count": "32",
            "head_count_kv": "8",
            "key_length": "128",
            "value_length": "128",
        }
        # 32 layers * 8 heads * (128 + 128) = 65536 bytes per token at f16=2
        assert kv_bytes_per_token(meta) == 32 * 8 * 256 * 2

    def test_falls_back_to_embedding_length_split(self) -> None:
        """Without key_length/value_length, derives head_dim from embedding_length."""
        meta = {
            "block_count": "32",
            "head_count": "32",
            "head_count_kv": "8",
            "embedding_length": "4096",
        }
        # head_dim = 4096 / 32 = 128 -> kv_dim = 256 -> 32*8*256*2
        assert kv_bytes_per_token(meta) == 32 * 8 * 256 * 2

    def test_head_count_stands_for_a_missing_kv_head_count(self) -> None:
        """A file with no head_count_kv has one KV head per attention head."""
        meta = {
            "block_count": "4",
            "head_count": "8",
            "key_length": "64",
            "value_length": "32",
        }
        assert kv_bytes_per_token(meta) == 4 * 8 * (64 + 32) * 2

    def test_a_zero_kv_head_count_is_not_replaced_by_head_count(self) -> None:
        meta = {
            "block_count": "4",
            "head_count": "8",
            "head_count_kv": "0",
            "key_length": "64",
            "value_length": "64",
        }
        assert kv_bytes_per_token(meta) == _KV_BYTES_PER_CTX_TOKEN

    def test_a_file_with_no_head_count_at_all_takes_the_default(self) -> None:
        meta = {"block_count": "4", "key_length": "64", "value_length": "64"}
        assert kv_bytes_per_token(meta) == _KV_BYTES_PER_CTX_TOKEN

    def test_head_count_kv_stands_for_a_missing_head_count_in_the_width_split(self) -> None:
        """With no head_count, the width divides by the KV head count."""
        meta = {"block_count": "4", "head_count_kv": "2", "embedding_length": "256"}
        assert kv_bytes_per_token(meta) == 4 * 2 * (128 + 128) * 2

    @pytest.mark.parametrize("present", ["key_length", "value_length"])
    def test_one_length_key_alone_does_not_set_the_head_width(self, present: str) -> None:
        """The width comes from embedding_length unless both lengths are present."""
        meta = {
            "block_count": "4",
            "head_count": "8",
            "head_count_kv": "2",
            "embedding_length": "1024",
            present: "16",
        }
        # 1024 / 8 = 128 per head, not the 16 that one length key states.
        assert kv_bytes_per_token(meta) == 4 * 2 * (128 + 128) * 2

    @pytest.mark.parametrize("present", ["key_length", "value_length"])
    def test_one_length_key_with_no_width_takes_the_default(self, present: str) -> None:
        meta = {"block_count": "4", "head_count": "8", present: "16"}
        assert kv_bytes_per_token(meta) == _KV_BYTES_PER_CTX_TOKEN

    def test_both_lengths_win_over_the_width_split(self) -> None:
        meta = {
            "block_count": "4",
            "head_count": "8",
            "head_count_kv": "2",
            "embedding_length": "1024",
            "key_length": "16",
            "value_length": "32",
        }
        assert kv_bytes_per_token(meta) == 4 * 2 * (16 + 32) * 2

    def test_returns_default_on_missing_keys(self) -> None:
        assert kv_bytes_per_token({"block_count": "abc"}) == _KV_BYTES_PER_CTX_TOKEN

    @pytest.mark.parametrize(
        "meta",
        [
            {"block_count": "0", "head_count": "8", "embedding_length": "4096"},
            {"block_count": "-4", "head_count": "8", "embedding_length": "4096"},
            {
                "block_count": "32",
                "head_count": "32",
                "head_count_kv": "0",
                "embedding_length": "4096",
            },
            {
                "block_count": "32",
                "head_count": "32",
                "head_count_kv": "-8",
                "embedding_length": "4096",
            },
            {"block_count": "32", "head_count": "8", "embedding_length": "0"},
            {"block_count": "32", "head_count": "8", "embedding_length": "-4096"},
            {"block_count": "32", "head_count": "8", "key_length": "0", "value_length": "128"},
            {"block_count": "32", "head_count": "8", "key_length": "128", "value_length": "0"},
            {"block_count": "32", "head_count": "8", "key_length": "-128", "value_length": "128"},
            {"block_count": "32", "head_count": "4096", "embedding_length": "8"},
        ],
    )
    def test_returns_default_on_non_positive_field(self, meta: dict[str, str]) -> None:
        assert kv_bytes_per_token(meta) == _KV_BYTES_PER_CTX_TOKEN

    @pytest.mark.parametrize(
        ("meta", "expected"),
        [
            (
                {
                    "block_count": "32",
                    "head_count": "32",
                    "head_count_kv": "1",
                    "key_length": "128",
                    "value_length": "128",
                },
                32 * 1 * 256 * 2,
            ),
            (
                {
                    "block_count": "1",
                    "head_count": "1",
                    "head_count_kv": "1",
                    "key_length": "1",
                    "value_length": "1",
                },
                4,
            ),
        ],
    )
    def test_smallest_positive_field_is_computed_not_defaulted(
        self, meta: dict[str, str], expected: int
    ) -> None:
        """A field of exactly 1 (multi-query attention) is valid metadata."""
        assert kv_bytes_per_token(meta) == expected

    def test_quantized_kv_charges_the_real_block_bytes(self) -> None:
        """q4_0 stores 32 elements in an 18-byte block (0.5625 bytes/element).

        Charging it a whole byte per element nearly halved the context window
        the dynamic picker granted on a quantized-KV config."""
        meta = {
            "block_count": "32",
            "head_count": "32",
            "head_count_kv": "8",
            "key_length": "128",
            "value_length": "128",
        }
        # 32 layers * 8 heads * (128 + 128) elements * 18/32 bytes
        assert kv_bytes_per_token(meta, 18 / 32, 18 / 32) == 36864

    def test_k_and_v_costs_are_charged_separately(self) -> None:
        """A quantized V cache needs flash attention, so a launch can quantize
        K while V stays f16; the estimate must charge each at its own cost."""
        meta = {
            "block_count": "32",
            "head_count": "32",
            "head_count_kv": "8",
            "key_length": "128",
            "value_length": "128",
        }
        # 32 layers * 8 heads * (128 * 18/32 + 128 * 2)
        assert kv_bytes_per_token(meta, 18 / 32, 2.0) == 83968


class TestComputeDynamicCtx:
    def test_returns_clamped_when_kv_per_token_is_zero(self) -> None:
        ctx = compute_dynamic_ctx(
            model_bytes=1_000_000,
            available_bytes=10_000_000,
            training_ctx=8192,
            kv_bytes_per_tok=0,
            ceiling=4096,
        )
        assert ctx == 4096

    def test_zero_block_count_metadata_still_clamps_to_memory(self) -> None:
        """A zero in the GGUF header gives the fallback cost, so the RAM clamp applies."""
        meta = {"block_count": "0", "head_count": "8", "embedding_length": "4096"}
        ctx = compute_dynamic_ctx(
            model_bytes=1_000_000,
            available_bytes=10_000_000,
            training_ctx=131072,
            kv_bytes_per_tok=kv_bytes_per_token(meta),
            ceiling=131072,
        )
        # budget 10_000_000 - 1_000_000 - 100_000 = 8_900_000; // 2048 = 4345; quantum 256 -> 4096
        assert ctx == 4096

    def test_returns_target_when_kv_per_token_is_zero_and_target_set(self) -> None:
        """The zero-kv fast-path honors the target instead of maxing to ceiling."""
        ctx = compute_dynamic_ctx(
            model_bytes=1_000_000,
            available_bytes=10_000_000,
            training_ctx=40_960,
            kv_bytes_per_tok=0,
            ceiling=40_960,
            target=8192,
        )
        assert ctx == 8192

    def test_returns_floor_when_budget_zero_or_negative(self) -> None:
        ctx = compute_dynamic_ctx(
            model_bytes=10_000_000,
            available_bytes=1_000_000,  # less than model
            training_ctx=8192,
            kv_bytes_per_tok=2048,
            ceiling=4096,
        )
        assert ctx == _DYNAMIC_CTX_FLOOR

    def test_quantizes_to_multiple(self) -> None:
        ctx = compute_dynamic_ctx(
            model_bytes=1_000_000,
            available_bytes=20_000_000,
            training_ctx=100_000,
            kv_bytes_per_tok=2048,
            ceiling=8192,
            quantum=256,
        )
        assert ctx % 256 == 0
        assert ctx <= 8192

    def test_target_caps_below_ceiling_when_ram_allows_more(self) -> None:
        """With plenty of RAM, n_ctx aims for target instead of maxing to ceiling."""
        ctx = compute_dynamic_ctx(
            model_bytes=1_000_000,
            available_bytes=10_000_000_000,
            training_ctx=40_960,
            kv_bytes_per_tok=2048,
            ceiling=40_960,
            target=8192,
        )
        assert ctx == 8192

    def test_target_clamped_down_by_host_ram(self) -> None:
        """When RAM cannot back target, the picker scales target down to fit."""
        ctx = compute_dynamic_ctx(
            model_bytes=1_000_000,
            available_bytes=10_000_000,  # ~9 MB budget after weights
            training_ctx=40_960,
            kv_bytes_per_tok=2048,
            ceiling=40_960,
            target=8192,
            quantum=256,
        )
        # raw_ctx = ~4395; target=8192 too big; picker uses raw_ctx, quantized.
        assert ctx < 8192
        assert ctx % 256 == 0

    def test_target_never_exceeds_training_ctx(self) -> None:
        """A 32K-training model with target=64K stays at 32K."""
        ctx = compute_dynamic_ctx(
            model_bytes=1_000_000,
            available_bytes=10_000_000_000,
            training_ctx=32_768,
            kv_bytes_per_tok=2048,
            ceiling=131_072,
            target=65_536,
        )
        assert ctx == 32_768

    def test_scaled_target_still_clamped_by_available_ram(self) -> None:
        # Simulate a 32GiB host scaling to 16384, but only 2GiB of headroom
        # at chat-worker spawn. Picker must drop below the scaled target.
        model_bytes = 3 * 1024**3
        available_bytes = model_bytes + 2 * 1024**3  # 2 GiB free for KV
        kv_bytes_per_tok = 256 * 1024  # exaggerated to force a tight clamp
        training_ctx = 128_000
        ceiling = training_ctx  # no artificial upper bound; training_ctx is the only ceiling

        picked = compute_dynamic_ctx(
            model_bytes=model_bytes,
            available_bytes=available_bytes,
            training_ctx=training_ctx,
            kv_bytes_per_tok=kv_bytes_per_tok,
            ceiling=ceiling,
            target=16384,
        )

        assert picked < 16384, (
            "scaled target must be clamped by available_bytes when KV cost exceeds budget"
        )


class TestGetAvailableMemory:
    def test_macos_uses_psutil_total(self, monkeypatch) -> None:
        fake_psutil = mock.MagicMock()
        fake_psutil.virtual_memory.return_value.total = 1_000_000_000
        monkeypatch.setitem(__import__("sys").modules, "psutil", fake_psutil)
        monkeypatch.setattr(platform, "system", lambda: "Darwin")
        assert get_available_memory(0.5) == 500_000_000

    def test_other_systems_use_psutil_total_without_asking_nvidia(self, monkeypatch) -> None:
        fake_psutil = mock.MagicMock()
        fake_psutil.virtual_memory.return_value.total = 600_000_000
        monkeypatch.setitem(__import__("sys").modules, "psutil", fake_psutil)
        monkeypatch.setattr(platform, "system", lambda: "FreeBSD")
        asked: list[object] = []
        monkeypatch.setattr(
            "lilbee.providers.model_cache._try_nvidia_memory",
            lambda reducer=min: asked.append(reducer) or 9_000_000_000,
        )
        assert get_available_memory(0.5) == 300_000_000
        assert asked == []

    def test_linux_falls_back_to_psutil_when_no_nvidia(self, monkeypatch) -> None:
        fake_psutil = mock.MagicMock()
        fake_psutil.virtual_memory.return_value.total = 800_000_000
        monkeypatch.setitem(__import__("sys").modules, "psutil", fake_psutil)
        monkeypatch.setattr(platform, "system", lambda: "Linux")
        monkeypatch.setattr(
            "lilbee.providers.model_cache._try_nvidia_memory", lambda reducer=min: None
        )
        assert get_available_memory(0.25) == 200_000_000

    def test_linux_with_nvidia_uses_gpu_total(self, monkeypatch) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Linux")
        monkeypatch.setattr(
            "lilbee.providers.model_cache._try_nvidia_memory",
            lambda reducer=min: 4_000_000_000,
        )
        assert get_available_memory(0.5) == 2_000_000_000

    def test_sizes_against_the_smallest_card_of_a_fleet(self, monkeypatch) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Linux")
        _smi_lists(monkeypatch, 8192, 24576)
        assert get_available_memory(1.0) == 8 * 1024**3

    def test_windows_sizes_against_the_smallest_card(self, monkeypatch) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Windows")
        _smi_lists(monkeypatch, 8192, 24576)
        assert get_available_memory(1.0) == 8 * 1024**3


class TestGetCardMemory:
    def test_an_unequal_fleet_reports_the_sum_and_the_largest_card(self, monkeypatch) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Linux")
        _smi_lists(monkeypatch, 8192, 24576)
        assert get_card_memory(0.5) == CardMemory(fleet=16 * 1024**3, largest_card=12 * 1024**3)

    def test_windows_reports_the_sum_and_the_largest_card(self, monkeypatch) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Windows")
        _smi_lists(monkeypatch, 8192, 24576)
        assert get_card_memory(0.5) == CardMemory(fleet=16 * 1024**3, largest_card=12 * 1024**3)

    def test_one_card_is_both_the_fleet_and_the_largest_card(self, monkeypatch) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Linux")
        _smi_lists(monkeypatch, 8192)
        assert get_card_memory(1.0) == CardMemory(fleet=8 * 1024**3, largest_card=8 * 1024**3)

    def test_the_cuda_mask_limits_both_figures(self, monkeypatch) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Linux")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        _smi_lists(monkeypatch, 8192, 24576)
        assert get_card_memory(1.0) == CardMemory(fleet=24 * 1024**3, largest_card=24 * 1024**3)

    def test_a_host_without_nvidia_cards_reports_system_memory_twice(self, monkeypatch) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Linux")
        _smi_lists(monkeypatch, output="")
        monkeypatch.setattr(
            "lilbee.providers.model_cache.total_system_memory", lambda: 32 * 1024**3
        )
        assert get_card_memory(0.5) == CardMemory(fleet=16 * 1024**3, largest_card=16 * 1024**3)

    def test_apple_unified_memory_reports_system_memory_twice(self, monkeypatch) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Darwin")
        monkeypatch.setattr(
            "lilbee.providers.model_cache.total_system_memory", lambda: 32 * 1024**3
        )
        assert get_card_memory(0.5) == CardMemory(fleet=16 * 1024**3, largest_card=16 * 1024**3)


class TestFreeSystemMemory:
    def test_returns_live_psutil_available(self, monkeypatch, tmp_path) -> None:
        # Unlike get_available_memory (total capacity), this is what's free right
        # now -- the number that decides whether a model load would swap-thrash.
        # No cgroup, so the host figure stands; CI itself runs in a capped one.
        monkeypatch.setattr(system_mod, "_CGROUP_ROOT", tmp_path / "absent")
        fake_psutil = mock.MagicMock()
        fake_psutil.virtual_memory.return_value.available = 7_000_000_000
        monkeypatch.setitem(__import__("sys").modules, "psutil", fake_psutil)
        assert free_system_memory() == 7_000_000_000


class TestTotalSystemMemory:
    def test_returns_psutil_total(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setattr(system_mod, "_CGROUP_ROOT", tmp_path / "absent")
        fake_psutil = mock.MagicMock()
        fake_psutil.virtual_memory.return_value.total = 8_000_000_000
        monkeypatch.setitem(__import__("sys").modules, "psutil", fake_psutil)
        assert total_system_memory() == 8_000_000_000


def _smi_lists(monkeypatch, *totals_mib: int, output: str | None = None) -> None:
    """Make nvidia-smi list one card per figure, each with *total* MiB of memory."""
    rows = "".join(
        f"{i}, GPU-{i}, 0000:{i:02x}:00.0, {mib}, {mib}, card{i}\n"
        for i, mib in enumerate(totals_mib)
    )
    text = rows if output is None else output
    monkeypatch.setattr(
        "lilbee.providers.fleet.gpu_backends.nvidia.run_tool", prints(lambda *_a, **_k: text)
    )


class TestTryNvidiaMemory:
    def test_returns_the_total_nvidia_smi_lists(self, monkeypatch) -> None:
        _smi_lists(monkeypatch, 16384)
        assert _try_nvidia_memory() == 16 * 1024**3

    def test_returns_none_when_nvidia_smi_cannot_run(self, monkeypatch) -> None:
        _smi_lists(monkeypatch, output="")
        assert _try_nvidia_memory() is None

    def test_returns_none_when_the_only_cards_memory_does_not_read(self, monkeypatch) -> None:
        _smi_lists(monkeypatch, output="0, GPU-0, 0000:00:00.0, [N/A], [N/A], card0\n")
        assert _try_nvidia_memory() is None
        assert has_nvidia_gpu() is False

    def test_keeps_the_good_card_of_a_fleet_with_one_unread_card(self, monkeypatch) -> None:
        _smi_lists(
            monkeypatch,
            output=(
                "0, GPU-0, 0000:00:00.0, 8192, 8192, card0\n"
                "1, GPU-1, 0000:01:00.0, [N/A], [N/A], card1\n"
            ),
        )
        assert _try_nvidia_memory() == 8 * 1024**3
        assert has_nvidia_gpu() is True

    def test_keeps_a_card_whose_free_memory_does_not_read(self, monkeypatch) -> None:
        """Only the total sizes the budget, so an unread free figure drops no card."""
        _smi_lists(
            monkeypatch,
            output=(
                "0, GPU-0, 0000:00:00.0, 24576, 20000, card0\n"
                "1, GPU-1, 0000:01:00.0, 12288, [N/A], card1\n"
            ),
        )
        assert _try_nvidia_memory() == 12 * 1024**3
        assert _try_nvidia_memory(sum) == 36 * 1024**3


class TestHeterogeneousGpuSizing:
    def test_takes_the_minimum_total_across_cards(self, monkeypatch) -> None:
        # Heterogeneous GPUs: sizing against the smallest card is conservative.
        _smi_lists(monkeypatch, 24576, 8192)
        assert _try_nvidia_memory() == 8 * 1024**3

    def test_sum_reducer_totals_every_card(self, monkeypatch) -> None:
        # The fit chip sums all cards: a model can tensor-split across the fleet.
        _smi_lists(monkeypatch, 24576, 8192)
        assert _try_nvidia_memory(sum) == 32 * 1024**3


class TestHasNvidiaGpu:
    def test_true_when_a_device_is_detected(self, monkeypatch) -> None:
        monkeypatch.setattr(
            "lilbee.providers.model_cache._nvidia_device_totals",
            lambda: [CardTotal(0, "GPU-aaa", 8 * 1024**3)],
        )
        assert has_nvidia_gpu() is True

    def test_false_when_no_gpu(self, monkeypatch) -> None:
        monkeypatch.setattr("lilbee.providers.model_cache._nvidia_device_totals", lambda: None)
        assert has_nvidia_gpu() is False

    def test_an_empty_mask_does_not_hide_the_card(self, monkeypatch) -> None:
        """This answers "does the host have one", not "may this process use it".

        An orchestrator exporting an empty CUDA_VISIBLE_DEVICES is the case the
        env cleanup exists for, and it asks this first: if the empty mask hid
        the card here, the cleanup could never run.
        """
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        monkeypatch.setattr(
            "lilbee.providers.model_cache._nvidia_device_totals",
            lambda: [CardTotal(0, "GPU-aaa", 8 * 1024**3)],
        )
        assert has_nvidia_gpu() is True


class TestCudaVisibleDevicesMask:
    """nvidia-smi reports every card the driver knows about.

    CUDA_VISIBLE_DEVICES is read by the CUDA runtime, not by the tool, so
    budgets taken straight off it describe a machine the engine does not have.
    """

    _FLEET = (
        CardTotal(0, "GPU-aaa", 24 * 1024**3),
        CardTotal(1, "GPU-bbb", 8 * 1024**3),
        CardTotal(2, "GPU-ccc", 16 * 1024**3),
    )

    def _totals(self, monkeypatch) -> None:
        monkeypatch.setattr(
            "lilbee.providers.model_cache._nvidia_device_totals", lambda: list(self._FLEET)
        )

    def test_unmasked_sums_the_whole_fleet(self, monkeypatch) -> None:
        self._totals(monkeypatch)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        assert _try_nvidia_memory(sum) == 48 * 1024**3

    def test_a_masked_container_sums_only_what_it_was_given(self, monkeypatch) -> None:
        """One card of an eight-card host summed all eight and approved models
        eight times too large for the card the container actually had."""
        self._totals(monkeypatch)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        assert _try_nvidia_memory(sum) == 24 * 1024**3

    def test_masking_out_the_smallest_card_raises_the_min_budget(self, monkeypatch) -> None:
        """The default reducer sized every budget against a card the engine cannot see."""
        self._totals(monkeypatch)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,2")
        assert _try_nvidia_memory() == 16 * 1024**3

    def test_uuid_entries_select_the_same_way(self, monkeypatch) -> None:
        self._totals(monkeypatch)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-ccc")
        assert _try_nvidia_memory() == 16 * 1024**3

    def test_enumeration_stops_at_the_first_entry_naming_no_device(self, monkeypatch) -> None:
        """CUDA stops there, so 0,9,1 means one card and not two."""
        self._totals(monkeypatch)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,9,1")
        assert _try_nvidia_memory(sum) == 24 * 1024**3

    def test_an_empty_mask_leaves_no_budget_at_all(self, monkeypatch) -> None:
        self._totals(monkeypatch)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        assert _try_nvidia_memory() is None

    def test_a_gpu_devices_pin_narrows_the_budget(self, monkeypatch) -> None:
        """The pin lives in the engine environment copy, not in os.environ."""
        self._totals(monkeypatch)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        monkeypatch.setattr(cfg, "gpu_devices", "1")
        assert _try_nvidia_memory(sum) == 8 * 1024**3
        assert "CUDA_VISIBLE_DEVICES" not in os.environ


class TestMaskNamesCardsByIndex:
    """CUDA_VISIBLE_DEVICES names the index nvidia-smi prints, not a place in the list.

    Card 0 of this stand-in does not read, so the readable cards sit at list
    positions 0 and 1 while their indexes are 1 and 2.
    """

    _OUTPUT = (
        "0, GPU-0, 0000:00:00.0, [N/A], [N/A], card0\n"
        "1, GPU-1, 0000:01:00.0, 16384, 16384, card1\n"
        "2, GPU-2, 0000:02:00.0, 8192, 8192, card2\n"
    )

    def test_a_mask_picks_the_cards_it_names(self, monkeypatch) -> None:
        _smi_lists(monkeypatch, output=self._OUTPUT)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,2")
        assert _try_nvidia_memory(sum) == 24 * 1024**3
        assert _try_nvidia_memory() == 8 * 1024**3

    def test_a_mask_naming_the_last_card_does_not_run_off_the_list(self, monkeypatch) -> None:
        _smi_lists(monkeypatch, output=self._OUTPUT)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
        assert _try_nvidia_memory(sum) == 8 * 1024**3

    def test_a_uuid_entry_picks_its_card(self, monkeypatch) -> None:
        _smi_lists(monkeypatch, output=self._OUTPUT)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-2")
        assert _try_nvidia_memory() == 8 * 1024**3

    def test_a_mask_naming_the_unread_card_leaves_the_budget_unknown(self, monkeypatch) -> None:
        """A card that exists but does not read is in the mask: unknown, not the other cards."""
        _smi_lists(monkeypatch, output=self._OUTPUT)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
        assert _try_nvidia_memory(sum) is None

    def test_a_mask_names_the_printed_index_not_the_list_position(self, monkeypatch) -> None:
        """Cards that print indexes 1 and 2 sit at list positions 0 and 1."""
        _smi_lists(
            monkeypatch,
            output=(
                "1, GPU-1, 0000:01:00.0, 16384, 16384, c1\n2, GPU-2, 0000:02:00.0, 8192, 8192, c2\n"
            ),
        )
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
        assert _try_nvidia_memory() == 8 * 1024**3

    def test_a_mask_naming_a_card_after_an_unparsed_row_picks_that_card(self, monkeypatch) -> None:
        _smi_lists(
            monkeypatch,
            output=(
                "0, GPU-0, 0000:00:00.0, 16384, 16384, c0\n"
                "garbage\n"
                "2, GPU-2, 0000:02:00.0, 8192, 8192, c2\n"
            ),
        )
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
        assert _try_nvidia_memory() == 8 * 1024**3

    @pytest.mark.parametrize("mask", ["1", "0,1", "1,0"])
    def test_a_mask_naming_a_card_whose_row_does_not_parse_leaves_the_budget_unknown(
        self, monkeypatch, mask: str
    ) -> None:
        """The card that reads never stands in for the one that does not."""
        _smi_lists(monkeypatch, output="0, GPU-0, 0000:00:00.0, 16384, 16384, c0\ngarbage\n")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        assert _try_nvidia_memory() is None

    @pytest.mark.parametrize("mask", ["1,1", "2,1,2", "GPU-1,GPU-1", "1,GPU-1"])
    def test_a_mask_that_repeats_a_card_leaves_the_budget_unknown(
        self, monkeypatch, mask: str
    ) -> None:
        """NVIDIA documents no rule for a repeated entry, so the budget stays unknown."""
        _smi_lists(monkeypatch, output=self._OUTPUT)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        assert _try_nvidia_memory(sum) is None

    @pytest.mark.parametrize(
        ("mask", "expected_gib"),
        [("2,1", 24), ("2,9,1", 8), ("1x", None), ("3", None), (" 2 , 1 ", 24)],
    )
    def test_mask_order_junk_and_missing_indexes(
        self, monkeypatch, mask: str, expected_gib: int | None
    ) -> None:
        _smi_lists(monkeypatch, output=self._OUTPUT)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        expected = None if expected_gib is None else expected_gib * 1024**3
        assert _try_nvidia_memory(sum) == expected

    def test_no_mask_ignores_an_unparsed_row(self, monkeypatch) -> None:
        _smi_lists(monkeypatch, output="0, GPU-0, 0000:00:00.0, 16384, 16384, c0\ngarbage\n")
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        assert _try_nvidia_memory(sum) == 16 * 1024**3

    def test_no_mask_still_sizes_from_the_cards_that_read(self, monkeypatch) -> None:
        _smi_lists(monkeypatch, output=self._OUTPUT)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        assert _try_nvidia_memory(sum) == 24 * 1024**3


class TestSystemMemoryUnderACgroupCap:
    """Both readers answer for this process, not for the machine it runs on."""

    @staticmethod
    def _capped(monkeypatch, tmp_path, *, limit: int, used: int | None = None) -> None:
        (tmp_path / "memory.max").write_text(f"{limit}\n")
        if used is not None:
            (tmp_path / "memory.current").write_text(f"{used}\n")
        monkeypatch.setattr(system_mod, "_CGROUP_ROOT", tmp_path)
        monkeypatch.setattr(
            "psutil.virtual_memory",
            lambda: SimpleNamespace(total=64 * 1024**3, available=60 * 1024**3),
        )

    def test_total_is_capped_by_the_cgroup_limit(self, monkeypatch, tmp_path) -> None:
        self._capped(monkeypatch, tmp_path, limit=8 * 1024**3)
        assert total_system_memory() == 8 * 1024**3

    def test_free_is_the_cap_minus_what_the_cgroup_holds(self, monkeypatch, tmp_path) -> None:
        self._capped(monkeypatch, tmp_path, limit=8 * 1024**3, used=3 * 1024**3)
        assert free_system_memory() == 5 * 1024**3

    def test_a_cap_with_no_usage_file_bounds_free_at_the_cap(self, monkeypatch, tmp_path) -> None:
        self._capped(monkeypatch, tmp_path, limit=8 * 1024**3)
        assert free_system_memory() == 8 * 1024**3

    def test_an_uncapped_cgroup_leaves_the_host_figures_alone(self, monkeypatch, tmp_path) -> None:
        (tmp_path / "memory.max").write_text("max\n")
        monkeypatch.setattr(system_mod, "_CGROUP_ROOT", tmp_path)
        monkeypatch.setattr(
            "psutil.virtual_memory",
            lambda: SimpleNamespace(total=64 * 1024**3, available=60 * 1024**3),
        )
        assert total_system_memory() == 64 * 1024**3
        assert free_system_memory() == 60 * 1024**3

    def test_an_unreadable_host_raises_rather_than_answering_zero(self, monkeypatch) -> None:
        # A zero budget refuses every model with no reason given; the fleet's
        # sizing paths want the failure surfaced instead.
        monkeypatch.setattr("psutil.virtual_memory", mock.Mock(side_effect=RuntimeError("boom")))
        with pytest.raises(RuntimeError):
            total_system_memory()

    def test_the_coarse_budget_is_capped_too(self, monkeypatch, tmp_path) -> None:
        # The catalog fit chip reads this on a host with no device list, and a
        # capped container must not be told a model fits the machine's RAM.
        monkeypatch.setattr(system_mod, "_CGROUP_ROOT", tmp_path)
        (tmp_path / "memory.max").write_text(f"{8 * 1024**3}\n")
        monkeypatch.setattr(
            "psutil.virtual_memory",
            lambda: SimpleNamespace(total=64 * 1024**3, available=60 * 1024**3),
        )
        monkeypatch.setattr(platform, "system", lambda: "Darwin")
        assert get_available_memory(0.5) == 4 * 1024**3
