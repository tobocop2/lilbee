"""Unit tests for catalog.compat: classify(), the architecture set, UnsupportedArchError."""

from __future__ import annotations

import pytest
from cachetools import TTLCache

from conftest import make_hf_client, make_test_catalog_model
from lilbee._generated.engine_archs import LLAMA_CPP_ARCHS
from lilbee.catalog import compat
from lilbee.catalog.compat import (
    LAYOUT_PROBE_WORKERS,
    LayoutProbes,
    UnsupportedArchError,
    classify,
)
from lilbee.catalog.header_probe import ExpertLayout, GgufHeader
from lilbee.catalog.runnable import session_host
from lilbee.catalog.types import DeclaredArch, ModelCompat
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.model_cache import CardMemory

SUPPORTED_ARCHS = LLAMA_CPP_ARCHS


def _verdict(arch: str) -> ModelCompat:
    return classify(DeclaredArch(gguf=arch), None, [LLAMA], session_host())


def test_supported_archs_includes_llama() -> None:
    assert "llama" in SUPPORTED_ARCHS


def test_supported_archs_is_frozenset() -> None:
    assert isinstance(SUPPORTED_ARCHS, frozenset)


def test_supported_archs_nonempty() -> None:
    assert len(SUPPORTED_ARCHS) > 50


def test_classify_known_supported() -> None:
    assert _verdict("llama") is ModelCompat.SUPPORTED


def test_classify_unknown_string_is_unsupported() -> None:
    assert _verdict("this-arch-will-never-exist") is ModelCompat.UNSUPPORTED


def test_classify_empty_is_unknown() -> None:
    assert _verdict("") is ModelCompat.UNKNOWN


def test_unsupported_arch_error_carries_fields() -> None:
    err = UnsupportedArchError("acme/foo-GGUF", "kimi_k2", frozenset())
    assert err.ref == "acme/foo-GGUF"
    assert err.architecture == "kimi_k2"
    assert "kimi_k2" in str(err)
    assert "acme/foo-GGUF" in str(err)


def test_unsupported_arch_error_is_exception() -> None:
    with pytest.raises(UnsupportedArchError):
        raise UnsupportedArchError("a", "b", frozenset())


_MOE = GgufHeader(architecture="qwen3moe", file_type="model", expert_count=128)
_DENSE = GgufHeader(architecture="qwen3", file_type="model")


def _count_header_reads(monkeypatch, header: GgufHeader) -> list[str]:
    urls: list[str] = []

    def probe(url: str) -> GgufHeader:
        urls.append(url)
        return header

    monkeypatch.setattr(compat, "probe_header", probe)
    return urls


class TestLayoutProbes:
    """The expert layout of a GGUF file, read once per repo and file name."""

    def test_sparse_header_reads_sparse(self, monkeypatch) -> None:
        _count_header_reads(monkeypatch, _MOE)
        probes = LayoutProbes(make_hf_client())
        assert probes.layout("acme/moe", "moe-Q4_K_M.gguf") is ExpertLayout.SPARSE

    def test_dense_header_reads_dense(self, monkeypatch) -> None:
        _count_header_reads(monkeypatch, _DENSE)
        probes = LayoutProbes(make_hf_client())
        assert probes.layout("acme/dense", "dense-Q4_K_M.gguf") is ExpertLayout.DENSE

    def test_layout_cached_per_ref(self, monkeypatch) -> None:
        urls = _count_header_reads(monkeypatch, _MOE)
        client = make_hf_client()
        first = LayoutProbes(client).layout("acme/moe", "moe-Q4_K_M.gguf")
        second = LayoutProbes(client).layout("acme/moe", "moe-Q4_K_M.gguf")
        assert (first, second, len(urls)) == (ExpertLayout.SPARSE, ExpertLayout.SPARSE, 1)

    def test_layout_is_keyed_by_repo_and_file_name(self, monkeypatch) -> None:
        urls = _count_header_reads(monkeypatch, _MOE)
        probes = LayoutProbes(make_hf_client())
        probes.layout("acme/moe", "moe-Q4_K_M.gguf")
        probes.layout("acme/moe", "moe-Q8_0.gguf")
        probes.layout("other/moe", "moe-Q4_K_M.gguf")
        assert len(urls) == 3

    @pytest.mark.parametrize("filename", ["model.safetensors", "*.gguf", "", "model-*.gguf"])
    def test_a_file_without_a_concrete_gguf_name_is_unknown_without_a_read(
        self, monkeypatch, filename: str
    ) -> None:
        urls = _count_header_reads(monkeypatch, _MOE)
        assert LayoutProbes(make_hf_client()).layout("acme/m", filename) is ExpertLayout.UNKNOWN
        assert urls == []

    def test_a_glob_name_does_not_spend_a_probe(self, monkeypatch) -> None:
        urls = _count_header_reads(monkeypatch, _MOE)
        probes = LayoutProbes(make_hf_client(), cap=1)
        probes.layout("acme/moe", "*.gguf")
        assert probes.layout("acme/moe", "moe-Q4_K_M.gguf") is ExpertLayout.SPARSE
        assert len(urls) == 1

    def test_an_unreadable_header_is_unknown_and_kept_like_a_readable_one(
        self, monkeypatch
    ) -> None:
        urls = _count_header_reads(monkeypatch, GgufHeader())
        client = make_hf_client()
        first = LayoutProbes(client).layout("acme/m", "m.gguf")
        second = LayoutProbes(client).layout("acme/m", "m.gguf")
        assert (first, second, len(urls)) == (ExpertLayout.UNKNOWN, ExpertLayout.UNKNOWN, 1)

    def test_an_answer_is_read_again_after_ten_minutes(self, monkeypatch) -> None:
        urls = _count_header_reads(monkeypatch, _MOE)
        now = [0.0]
        client = make_hf_client()
        client._layout_cache = TTLCache(maxsize=8, ttl=600, timer=lambda: now[0])
        LayoutProbes(client).layout("acme/m", "m.gguf")
        now[0] = 599.0
        LayoutProbes(client).layout("acme/m", "m.gguf")
        assert len(urls) == 1
        now[0] = 601.0
        LayoutProbes(client).layout("acme/m", "m.gguf")
        assert len(urls) == 2

    def test_a_cap_of_zero_reads_the_cache_only(self, monkeypatch) -> None:
        urls = _count_header_reads(monkeypatch, _MOE)
        client = make_hf_client()
        cache_only = LayoutProbes(client, cap=0)
        before = cache_only.layout("acme/m", "m.gguf")
        LayoutProbes(client).layout("acme/m", "m.gguf")
        after = cache_only.layout("acme/m", "m.gguf")
        assert (before, after, len(urls)) == (ExpertLayout.UNKNOWN, ExpertLayout.SPARSE, 1)

    def test_filter_stops_probing_after_the_cap(self, monkeypatch) -> None:
        urls = _count_header_reads(monkeypatch, _MOE)
        probes = LayoutProbes(make_hf_client(), cap=2)
        layouts = [probes.layout("acme/m", f"m-{i}.gguf") for i in range(4)]
        assert layouts == [ExpertLayout.SPARSE] * 2 + [ExpertLayout.UNKNOWN] * 2
        assert len(urls) == 2

    def test_no_probe_starts_after_the_deadline(self, monkeypatch) -> None:
        urls = _count_header_reads(monkeypatch, _MOE)
        probes = LayoutProbes(make_hf_client(), deadline_s=-1.0)
        assert probes.layout("acme/m", "m.gguf") is ExpertLayout.UNKNOWN
        assert urls == []

    def test_prefetch_reads_each_file_once_and_fills_the_cache(self, monkeypatch) -> None:
        urls = _count_header_reads(monkeypatch, _MOE)
        client = make_hf_client()
        files = [("acme/m", f"m-{i}.gguf") for i in range(5)]
        LayoutProbes(client).prefetch(files + files)
        cache_only = LayoutProbes(client, cap=0)
        assert len(urls) == 5
        assert {cache_only.layout(*f) for f in files} == {ExpertLayout.SPARSE}

    def test_prefetch_reads_in_parallel_up_to_the_worker_count(self, monkeypatch) -> None:
        import threading

        barrier = threading.Barrier(LAYOUT_PROBE_WORKERS, timeout=5)

        def probe(_url: str) -> GgufHeader:
            barrier.wait()
            return _MOE

        monkeypatch.setattr(compat, "probe_header", probe)
        files = [("acme/m", f"m-{i}.gguf") for i in range(LAYOUT_PROBE_WORKERS)]
        LayoutProbes(make_hf_client(), cap=len(files)).prefetch(files)

    def test_of_model_reads_the_entry_file_of_the_row(self, monkeypatch) -> None:
        urls = _count_header_reads(monkeypatch, _MOE)
        model = make_test_catalog_model(hf_repo="acme/moe", gguf_filename="moe-Q4_K_M.gguf")
        assert LayoutProbes(make_hf_client()).of_model(model) is ExpertLayout.SPARSE
        assert urls == [compat.hf_hub_url("acme/moe", "moe-Q4_K_M.gguf")]


class TestExpertOffloadFitBudget:
    """Offload puts a sparse model's experts in system RAM, so the fit budget follows.

    The budget may only borrow RAM where it was device memory to begin with;
    every other platform path already reports system RAM.
    """

    @staticmethod
    def _ram(monkeypatch, *, gib: int) -> None:
        # Installed RAM, which is what the headroom scales from: it is added to a
        # capacity-based VRAM budget, so mixing in a live figure made a catalog
        # entry fit or not depending on what else the machine was doing. Patching
        # the free reading instead left these tests reading the host's own RAM,
        # so they passed or failed by the size of the machine running them.
        monkeypatch.setattr(
            "lilbee.providers.model_cache.total_system_memory", lambda: gib * 1024**3
        )

    @staticmethod
    def _nvidia(monkeypatch, *, present: bool) -> None:
        monkeypatch.setattr("lilbee.providers.model_cache.has_nvidia_gpu", lambda: present)

    def test_no_headroom_when_offload_is_off(self, monkeypatch) -> None:
        from lilbee.core.config import cfg
        from lilbee.runtime import hardware

        monkeypatch.setattr(cfg, "cpu_moe", False)
        monkeypatch.setattr(cfg, "n_cpu_moe", None)
        self._nvidia(monkeypatch, present=True)
        assert hardware._expert_offload_headroom() == 0

    def test_headroom_is_ram_less_the_os_reserve_on_a_discrete_gpu_host(self, monkeypatch) -> None:
        from lilbee.core.config import cfg
        from lilbee.runtime import hardware

        monkeypatch.setattr(cfg, "cpu_moe", True)
        monkeypatch.setattr(cfg, "system_memory_reserve_gb", 4.0)
        self._nvidia(monkeypatch, present=True)
        self._ram(monkeypatch, gib=64)
        assert hardware._expert_offload_headroom() == 60 * 1024**3

    @pytest.mark.parametrize("fraction", [0.1, 0.5, 0.75, 1.0])
    def test_headroom_ignores_the_gpu_memory_fraction(self, monkeypatch, fraction) -> None:
        from lilbee.core.config import cfg
        from lilbee.runtime import hardware

        monkeypatch.setattr(cfg, "cpu_moe", True)
        monkeypatch.setattr(cfg, "system_memory_reserve_gb", 4.0)
        monkeypatch.setattr(cfg, "gpu_memory_fraction", fraction)
        self._nvidia(monkeypatch, present=True)
        self._ram(monkeypatch, gib=64)
        assert hardware._expert_offload_headroom() == 60 * 1024**3

    def test_headroom_follows_the_system_memory_reserve(self, monkeypatch) -> None:
        from lilbee.core.config import cfg
        from lilbee.runtime import hardware

        monkeypatch.setattr(cfg, "cpu_moe", True)
        monkeypatch.setattr(cfg, "system_memory_reserve_gb", 10.0)
        self._nvidia(monkeypatch, present=True)
        self._ram(monkeypatch, gib=64)
        assert hardware._expert_offload_headroom() == 54 * 1024**3

    def test_headroom_reserve_is_capped_at_a_quarter_of_a_small_host(self, monkeypatch) -> None:
        from lilbee.core.config import cfg
        from lilbee.runtime import hardware

        monkeypatch.setattr(cfg, "cpu_moe", True)
        monkeypatch.setattr(cfg, "system_memory_reserve_gb", 8.0)
        self._nvidia(monkeypatch, present=True)
        self._ram(monkeypatch, gib=8)
        assert hardware._expert_offload_headroom() == 6 * 1024**3

    def test_an_unreadable_config_toml_leaves_the_loopback_reserves_out_of_the_headroom(
        self, monkeypatch
    ) -> None:
        from lilbee.core.config import cfg
        from lilbee.providers.server_registry import ConfigReadError
        from lilbee.runtime import hardware

        def _unreadable() -> list:
            raise ConfigReadError("cannot read config.toml")

        monkeypatch.setattr(cfg, "cpu_moe", True)
        monkeypatch.setattr(cfg, "system_memory_reserve_gb", 4.0)
        monkeypatch.setattr("lilbee.providers.server_registry._readable_entries", _unreadable)
        self._nvidia(monkeypatch, present=True)
        self._ram(monkeypatch, gib=64)
        assert hardware._expert_offload_headroom() == 60 * 1024**3

    def test_headroom_equals_the_planner_host_budget(self, monkeypatch) -> None:
        from lilbee.core.config import cfg
        from lilbee.providers import model_cache
        from lilbee.runtime import hardware

        monkeypatch.setattr(cfg, "cpu_moe", True)
        monkeypatch.setattr(cfg, "system_memory_reserve_gb", 6.0)
        monkeypatch.setattr(
            "lilbee.providers.model_cache.loopback_reserve_bytes", lambda: 2 * 1024**3
        )
        self._nvidia(monkeypatch, present=True)
        self._ram(monkeypatch, gib=64)
        assert hardware._expert_offload_headroom() == 56 * 1024**3
        assert hardware._expert_offload_headroom() == model_cache.host_memory_budget()

    def test_layer_count_alone_enables_the_headroom(self, monkeypatch) -> None:
        from lilbee.core.config import cfg
        from lilbee.runtime import hardware

        monkeypatch.setattr(cfg, "cpu_moe", False)
        monkeypatch.setattr(cfg, "n_cpu_moe", 8)
        monkeypatch.setattr(cfg, "system_memory_reserve_gb", 4.0)
        self._nvidia(monkeypatch, present=True)
        self._ram(monkeypatch, gib=32)
        assert hardware._expert_offload_headroom() == 28 * 1024**3

    def test_no_double_count_without_a_discrete_gpu(self, monkeypatch) -> None:
        # Apple unified memory, a non-NVIDIA host, and a CPU-only host all report
        # system RAM as the budget already; borrowing it again invents capacity.
        from lilbee.core.config import cfg
        from lilbee.runtime import hardware

        monkeypatch.setattr(cfg, "cpu_moe", True)
        self._nvidia(monkeypatch, present=False)
        self._ram(monkeypatch, gib=64)
        assert hardware._expert_offload_headroom() == 0

    def test_a_model_past_vram_can_still_run_with_offload(self, monkeypatch) -> None:
        # The case that matters: a 49GB sparse coder on a 24GB card.
        from lilbee.core.config import cfg
        from lilbee.runtime import hardware
        from lilbee.runtime.hardware import FitLevel, fit_for_size

        monkeypatch.setattr(cfg, "cpu_moe", True)
        monkeypatch.setattr(cfg, "gpu_memory_fraction", 1.0)
        self._nvidia(monkeypatch, present=True)
        self._ram(monkeypatch, gib=64)
        card = 24 * 1024**3
        monkeypatch.setattr(
            "lilbee.providers.model_cache.get_card_memory",
            lambda fraction: CardMemory(fleet=card, largest_card=card),
        )
        budget = hardware.fit_budget()
        assert budget is not None
        sparse = fit_for_size(49.0, budget, lambda: ExpertLayout.SPARSE)
        # The same model with a dense header gets no headroom and does not fit.
        dense = fit_for_size(49.0, budget, lambda: ExpertLayout.DENSE)
        assert (sparse, dense) == (FitLevel.FITS, FitLevel.WONT_RUN)

    def test_headroom_survives_a_probe_failure(self, monkeypatch) -> None:
        from lilbee.core.config import cfg
        from lilbee.runtime import hardware

        def _boom() -> bool:
            raise RuntimeError("probe exploded")

        monkeypatch.setattr(cfg, "cpu_moe", True)
        monkeypatch.setattr("lilbee.providers.model_cache.has_nvidia_gpu", _boom)
        assert hardware._expert_offload_headroom() == 0
