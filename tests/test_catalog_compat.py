"""Unit tests for catalog.compat: classify(), the architecture set, UnsupportedArchError."""

from __future__ import annotations

import pytest

from lilbee._generated.engine_archs import LLAMA_CPP_ARCHS
from lilbee.catalog.compat import UnsupportedArchError, classify
from lilbee.catalog.runnable import session_host
from lilbee.catalog.types import DeclaredArch, ModelCompat
from lilbee.providers.fleet.engines import LLAMA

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

    def test_headroom_survives_a_probe_failure(self, monkeypatch) -> None:
        from lilbee.core.config import cfg
        from lilbee.runtime import hardware

        def _boom() -> bool:
            raise RuntimeError("probe exploded")

        monkeypatch.setattr(cfg, "cpu_moe", True)
        monkeypatch.setattr("lilbee.providers.model_cache.has_nvidia_gpu", _boom)
        assert hardware._expert_offload_headroom() == 0
