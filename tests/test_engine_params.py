"""Direct tests for the engine-neutral parameter helpers.

FleetProvider monkeypatches these in its own tests, so the real bodies need
direct coverage here.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lilbee.app.settings import apply_settings_update, reset_settings, restore_settings
from lilbee.core.config import Config, cfg
from lilbee.core.config import resolve as resolve_mod
from lilbee.core.config.enums import SettingCaller
from lilbee.core.config.model import forget_set_fields
from lilbee.core.settings import overlay_persisted_settings
from lilbee.providers import engine_params as ep
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.engines import LLAMA


@pytest.fixture(autouse=True)
def isolated_cfg():
    snapshot = cfg.model_copy()
    yield
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


class TestResolveModelPath:
    def test_absolute_existing_path_when_registry_misses(self, tmp_path) -> None:
        from lilbee.app.services import set_services
        from tests.conftest import make_mock_services

        model = tmp_path / "m.gguf"
        model.write_bytes(b"x")
        registry = MagicMock()
        registry.resolve.side_effect = KeyError("not in registry")
        set_services(make_mock_services(registry=registry))
        try:
            assert ep.resolve_model_path(str(model)) == model
        finally:
            set_services(None)

    def test_absolute_missing_path_raises(self, tmp_path) -> None:
        from lilbee.app.services import set_services
        from tests.conftest import make_mock_services

        # A child of tmp_path is absolute on every OS (a leading-slash literal is
        # not absolute on Windows) and missing because we never create it.
        missing = tmp_path / "missing" / "model.gguf"
        registry = MagicMock()
        registry.resolve.side_effect = KeyError("not in registry")
        set_services(make_mock_services(registry=registry))
        try:
            with pytest.raises(ProviderError, match="Model file not found") as exc_info:
                ep.resolve_model_path(str(missing))
            from lilbee.providers.base import ProviderErrorKind

            assert exc_info.value.kind is ProviderErrorKind.NOT_FOUND
        finally:
            set_services(None)

    def test_registry_miss_raises_not_found_naming_model(self) -> None:
        """A registry miss for a relative ref is a NOT_FOUND ProviderError whose
        message names the model and the pull command (F3 root cause)."""
        from lilbee.app.services import set_services
        from lilbee.providers.base import ProviderErrorKind
        from tests.conftest import make_mock_services

        registry = MagicMock()
        registry.resolve.side_effect = KeyError("not in registry")
        set_services(make_mock_services(registry=registry))
        try:
            with pytest.raises(ProviderError) as exc_info:
                ep.resolve_model_path("nomic-ai/embed/embed.gguf")
            assert exc_info.value.kind is ProviderErrorKind.NOT_FOUND
            message = str(exc_info.value)
            assert "nomic-ai/embed/embed.gguf" in message
            assert "lilbee model pull nomic-ai/embed/embed.gguf" in message
        finally:
            set_services(None)


class TestResolveChatCtx:
    """The single-GPU grant: a gguf-parser fit, with header math behind it."""

    @pytest.fixture(autouse=True)
    def estimator_unavailable(self, monkeypatch):
        """Default the fit to unanswerable, so each test picks its path on purpose."""
        from lilbee.providers.fleet import planning

        def _unavailable(*_a: object, **_k: object) -> int:
            raise ProviderError("gguf-parser is not installed")

        monkeypatch.setattr(planning, "fit_chat_ctx", _unavailable)

    def test_the_gguf_parser_fit_decides_the_window(self, tmp_path, monkeypatch) -> None:
        # The field case: header math prices every layer as dense attention and
        # under-grants a hybrid model. The fit answers from the real cache.
        from lilbee.providers.fleet import planning

        model = tmp_path / "m.gguf"
        model.write_bytes(b"x" * 100)
        seen: dict = {}

        def _fit(_path, _meta, *, available_bytes: int, ctx_ceiling: int, engine) -> int:
            seen.update(available_bytes=available_bytes, ctx_ceiling=ctx_ceiling)
            return 249856

        monkeypatch.setattr(planning, "fit_chat_ctx", _fit)
        monkeypatch.setattr(ep, "train_ctx_from_meta", lambda *a, **k: 262144)
        monkeypatch.setattr(ep, "compute_dynamic_ctx", lambda **_k: 131072)
        monkeypatch.setattr(cfg, "num_ctx_max", None)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 262144)
        assert (
            ep.resolve_chat_ctx(model, {"arch": "x"}, available_bytes=40 * 1024**3, engine=LLAMA)
            == 249856
        )
        assert seen == {"available_bytes": 40 * 1024**3, "ctx_ceiling": 262144}

    def test_the_fit_is_capped_by_num_ctx_max_and_the_target(self, tmp_path, monkeypatch) -> None:
        from lilbee.providers.fleet import planning

        model = tmp_path / "m.gguf"
        model.write_bytes(b"x" * 100)
        seen: dict = {}

        def _fit(_path, _meta, *, available_bytes: int, ctx_ceiling: int, engine) -> int:
            seen["ctx_ceiling"] = ctx_ceiling
            return ctx_ceiling

        monkeypatch.setattr(planning, "fit_chat_ctx", _fit)
        monkeypatch.setattr(ep, "train_ctx_from_meta", lambda *a, **k: 262144)
        monkeypatch.setattr(cfg, "num_ctx_max", 65536)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 131072)
        assert ep.resolve_chat_ctx(model, None, available_bytes=40 * 1024**3, engine=LLAMA) == 65536
        assert seen["ctx_ceiling"] == 65536

    def test_uses_dynamic_sizing(self, tmp_path, monkeypatch) -> None:
        model = tmp_path / "m.gguf"
        model.write_bytes(b"x" * 100)
        monkeypatch.setattr(ep, "train_ctx_from_meta", lambda *a, **k: 8192)
        monkeypatch.setattr(ep, "get_available_memory", lambda _frac: 10**10)
        monkeypatch.setattr(ep, "kv_bytes_per_token", lambda _meta, *_b: 1000)
        monkeypatch.setattr(ep, "compute_dynamic_ctx", lambda **_k: 6000)
        monkeypatch.setattr(cfg, "num_ctx_max", None)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 8192)
        assert ep.resolve_chat_ctx(model, {"arch": "x"}, engine=LLAMA) == 6000

    def test_honors_num_ctx_max_ceiling(self, tmp_path, monkeypatch) -> None:
        model = tmp_path / "m.gguf"
        model.write_bytes(b"x" * 100)
        seen: dict = {}
        monkeypatch.setattr(ep, "train_ctx_from_meta", lambda *a, **k: 99999)
        monkeypatch.setattr(ep, "get_available_memory", lambda _frac: 10**10)
        monkeypatch.setattr(ep, "kv_bytes_per_token", lambda _meta, *_b: 1000)

        def _capture(**kwargs):
            seen.update(kwargs)
            return 4096

        monkeypatch.setattr(ep, "compute_dynamic_ctx", _capture)
        monkeypatch.setattr(cfg, "num_ctx_max", 4096)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 8192)
        ep.resolve_chat_ctx(model, None, engine=LLAMA)
        assert seen["ceiling"] == 4096  # explicit num_ctx_max caps below training_ctx

    def test_quantized_kv_widens_the_grant(self, monkeypatch, tmp_path) -> None:
        """The field case: a quantized-KV config must grant the wider window its
        smaller cache affords, not one budgeted at a rounded-up byte cost.

        Meta shaped like a dense GQA model (48 layers, 8 KV heads, 128-dim
        K and V). With q4_0 K+V the per-token cache is 55296 bytes; the old
        1-byte-per-element charge said 98304 and granted 9984 tokens where
        17920 fit."""
        from lilbee.core.config.enums import KvCacheType

        model = tmp_path / "m.gguf"
        model.write_bytes(b"x" * 10**6)
        meta = {
            "block_count": "48",
            "head_count": "32",
            "head_count_kv": "8",
            "key_length": "128",
            "value_length": "128",
        }
        monkeypatch.setattr(ep, "train_ctx_from_meta", lambda *a, **k: 262144)
        monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q4_0)
        monkeypatch.setattr(cfg, "flash_attention", True)
        monkeypatch.setattr(cfg, "num_ctx_max", None)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 200000)
        assert ep.resolve_chat_ctx(model, meta, available_bytes=10**9, engine=LLAMA) == 17920

    def test_falls_back_to_static_cap_on_stat_error(self, monkeypatch) -> None:
        monkeypatch.setattr(ep, "train_ctx_from_meta", lambda *a, **k: 8192)
        monkeypatch.setattr(cfg, "num_ctx_max", None)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 4096)
        # A nonexistent path makes .stat() raise OSError -> static min(training, target).
        assert ep.resolve_chat_ctx(Path("/nonexistent/x.gguf"), None, engine=LLAMA) == 4096


class TestChatKvElemBytes:
    def test_quantized_kv_costs_its_block_bytes(self, monkeypatch) -> None:
        from lilbee.core.config.enums import KvCacheType

        monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q4_0)
        monkeypatch.setattr(cfg, "flash_attention", True)
        assert ep.chat_kv_elem_bytes(engine=LLAMA) == 18 / 32

    def test_q8_0_costs_more_than_a_byte(self, monkeypatch) -> None:
        # 34-byte block per 32 elements: rounding down to 1 over-grants.
        from lilbee.core.config.enums import KvCacheType

        monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q8_0)
        monkeypatch.setattr(cfg, "flash_attention", True)
        assert ep.chat_kv_elem_bytes(engine=LLAMA) == 34 / 32

    def test_kv_cache_charged_f16_when_flash_attention_is_off(self, monkeypatch) -> None:
        """The launch sends f16 for K and V without flash attention; budgeting
        the quantized cost would grant a window the card cannot hold."""
        from lilbee.core.config.enums import KvCacheType

        monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q4_0)
        monkeypatch.setattr(cfg, "flash_attention", False)
        assert ep.chat_kv_elem_bytes(engine=LLAMA) == 2.0


class TestChatCtxCeiling:
    def test_returns_training_ctx_without_num_ctx_max(self, monkeypatch) -> None:
        monkeypatch.setattr(ep, "train_ctx_from_meta", lambda *a, **k: 8192)
        monkeypatch.setattr(cfg, "num_ctx_max", None)
        assert ep.chat_ctx_ceiling({"arch": "x"}, Path("/m.gguf")) == 8192

    def test_caps_at_num_ctx_max_when_lower(self, monkeypatch) -> None:
        monkeypatch.setattr(ep, "train_ctx_from_meta", lambda *a, **k: 8192)
        monkeypatch.setattr(cfg, "num_ctx_max", 4096)
        assert ep.chat_ctx_ceiling({"arch": "x"}, Path("/m.gguf")) == 4096


class TestMinUsableChatCtx:
    def test_sums_the_grounded_prompt_and_the_generation_reserve(self, monkeypatch) -> None:
        # 300 chars of system prompt budget at 3 chars/token = 100 tokens, plus one
        # 512-token chunk, the 128-token question allowance, the 1024-token
        # generation reserve, and the 128-token engine margin.
        monkeypatch.setattr(cfg, "rag_system_prompt", "p" * 300)
        monkeypatch.setattr(cfg, "chunk_size", 512)
        assert ep.min_usable_chat_ctx() == 100 + 512 + 128 + 1024 + 128

    def test_grows_with_the_configured_system_prompt(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "chunk_size", 512)
        monkeypatch.setattr(cfg, "rag_system_prompt", "p" * 300)
        small = ep.min_usable_chat_ctx()
        monkeypatch.setattr(cfg, "rag_system_prompt", "p" * 3000)
        assert ep.min_usable_chat_ctx() == small + 900


class TestResolveNGpuLayers:
    def test_embedding_offloads_all(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "n_gpu_layers", 20)
        assert ep.resolve_n_gpu_layers(embedding=True) == -1

    def test_chat_uses_configured_value(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "n_gpu_layers", 20)
        assert ep.resolve_n_gpu_layers(embedding=False) == 20

    def test_none_offloads_all(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        assert ep.resolve_n_gpu_layers(embedding=False) == -1


class TestResolveVisionCtx:
    def test_reads_training_ctx(self, tmp_path, monkeypatch) -> None:
        model = tmp_path / "v.gguf"
        model.write_bytes(b"x")
        monkeypatch.setattr(ep, "read_gguf_metadata", lambda _p: {"arch": "y"})
        monkeypatch.setattr(ep, "train_ctx_from_meta", lambda _meta, **_k: 4321)
        assert ep.resolve_vision_ctx(model) == 4321

    def test_caps_long_context_vlm_to_page_ceiling(self, tmp_path, monkeypatch) -> None:
        # A 256K-context VLM is capped so it stays placeable beside a chat giant; one
        # OCR page never needs more than the per-page ceiling.
        model = tmp_path / "v.gguf"
        model.write_bytes(b"x")
        monkeypatch.setattr(ep, "read_gguf_metadata", lambda _p: {"arch": "y"})
        monkeypatch.setattr(ep, "train_ctx_from_meta", lambda _meta, **_k: 262144)
        assert ep.resolve_vision_ctx(model) == ep._VISION_PAGE_CTX_CAP

    def test_falls_back_when_metadata_unreadable(self, tmp_path, monkeypatch) -> None:
        model = tmp_path / "v.gguf"
        model.write_bytes(b"x")

        def _boom(_p: Path) -> dict:
            raise OSError("unreadable")

        monkeypatch.setattr(ep, "read_gguf_metadata", _boom)
        monkeypatch.setattr(ep, "train_ctx_from_meta", lambda _meta, *, fallback, **_k: fallback)
        assert ep.resolve_vision_ctx(model) == 4096  # _VISION_FALLBACK_N_CTX


def test_vulkan_loader_safety_disables_layers_and_icds(monkeypatch) -> None:
    from lilbee.providers.fleet import gpu_env
    from lilbee.providers.fleet.gpu_select import VulkanIcdEnvVar

    monkeypatch.setattr(gpu_env.sys, "platform", "linux")
    monkeypatch.setattr(
        "lilbee.providers.fleet.gpu_select.disable_conflicting_vulkan_icds",
        lambda: "/etc/vulkan/icd.d/other.json",
    )
    monkeypatch.delenv(gpu_env._VK_LOADER_LAYERS_DISABLE_ENV_VAR, raising=False)
    monkeypatch.delenv(VulkanIcdEnvVar.LOADER_DRIVERS_DISABLE, raising=False)

    env: dict[str, str] = {}
    gpu_env._apply_vulkan_loader_safety(env)

    assert env[gpu_env._VK_LOADER_LAYERS_DISABLE_ENV_VAR] == gpu_env._VK_LOADER_LAYERS_DISABLE_VALUE
    assert env[VulkanIcdEnvVar.LOADER_DRIVERS_DISABLE] == "/etc/vulkan/icd.d/other.json"
    assert gpu_env._VK_LOADER_LAYERS_DISABLE_ENV_VAR not in os.environ


class TestEmbedTokenCap:
    def test_cap_sits_one_margin_below_the_window(self) -> None:
        assert ep.embed_token_cap(512) == 512 - ep._EMBED_CTX_MARGIN

    def test_cap_never_drops_below_one(self) -> None:
        assert ep.embed_token_cap(1) == 1


class TestResolveEmbedCtx:
    @pytest.mark.parametrize("semantic", [False, True])
    def test_the_window_is_a_chunk_of_tokens_plus_the_headroom(self, monkeypatch, semantic) -> None:
        """No chunker emits more than chunk_size tokens, so no character count sizes the window."""
        monkeypatch.setattr(cfg, "chunk_size", 512)
        monkeypatch.setattr(cfg, "semantic_chunking", semantic)
        meta = {"context_length": "8192"}
        ctx = ep.resolve_embed_ctx(meta, Path("/m/e.gguf"))
        assert ctx == 512 + ep.INPUT_HEADROOM_TOKENS + ep._EMBED_CTX_MARGIN
        assert ep.embed_token_cap(ctx) == 512 + ep.INPUT_HEADROOM_TOKENS

    def test_a_trained_context_below_the_window_caps_it(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "chunk_size", 512)
        assert ep.resolve_embed_ctx({"context_length": "512"}, Path("/m/e.gguf")) == 512


class TestEmbedWindowWarning:
    def test_a_cap_below_the_chunk_size_is_named(self, monkeypatch) -> None:
        from lilbee.core.health_warnings import WarningCode

        monkeypatch.setattr(cfg, "chunk_size", 512)
        warning = ep.embed_window_warning(504, 512)
        assert warning is not None
        assert warning.code is WarningCode.EMBED_WINDOW_BELOW_CHUNK
        assert warning.message == (
            "The embedding model accepts 504 tokens per input; chunk_size 512 does not fit."
        )
        assert warning.remedy == "Set chunk_size to 376 or lower."

    def test_the_prefix_and_newline_count_against_the_window(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "chunk_size", 512)
        monkeypatch.setattr(cfg, "embedding_model", "nomic-ai/nomic-embed-text-v1.5-GGUF")
        # "search_document: " is 17 characters; with the newline the reserve is 18.
        assert ep.embed_input_reserve(cfg) == 18
        assert ep.embed_window_warning(529, 512) is not None
        assert ep.embed_window_warning(530, 512) is None

    def test_the_remedy_never_names_a_size_below_one(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "chunk_size", 512)
        warning = ep.embed_window_warning(100, 512)
        assert warning is not None
        assert warning.remedy == "Set chunk_size to 1 or lower."

    @pytest.mark.parametrize("cap", [513, 640])
    def test_a_cap_that_holds_the_chunk_and_newline_gives_no_warning(
        self, monkeypatch, cap
    ) -> None:
        monkeypatch.setattr(cfg, "chunk_size", 512)
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/e.gguf")  # no document prefix
        assert ep.embed_window_warning(cap, 512) is None


class TestChunkSizeFittedToTheEmbedder:
    """An unset chunk_size shrinks to fit a small embedder; a set one never changes."""

    @pytest.fixture(autouse=True)
    def _unset(self, monkeypatch, tmp_path):
        monkeypatch.setattr(cfg, "data_root", tmp_path)
        monkeypatch.setattr(cfg, "chunk_size", 512)
        forget_set_fields({"chunk_size"})
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/e.gguf")
        monkeypatch.delenv("LILBEE_CHUNK_SIZE", raising=False)

    def test_a_small_window_gets_the_size_that_leaves_the_headroom(self) -> None:
        assert ep.chunk_size_for(512, cfg) == 512 - ep.INPUT_HEADROOM_TOKENS

    @pytest.mark.parametrize("window", [None, 8192, 521])
    def test_a_window_that_holds_the_default_or_is_unknown_keeps_it(self, window) -> None:
        assert ep.chunk_size_for(window, cfg) == 512

    def test_a_window_one_token_short_of_the_default_is_fitted(self) -> None:
        assert ep.chunk_size_for(520, cfg) == 520 - ep.INPUT_HEADROOM_TOKENS

    def test_a_tiny_window_stops_at_the_smallest_chunk_size(self) -> None:
        assert ep.chunk_size_for(100, cfg) == 64

    def test_a_config_nobody_set_the_size_on_is_fitted(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
        assert ep.chunk_size_for(512, Config()) == 384

    def test_a_size_in_config_toml_stays_even_when_it_equals_the_default(
        self, monkeypatch, tmp_path
    ) -> None:
        (tmp_path / "config.toml").write_text("chunk_size = 512\n", encoding="utf-8")
        monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
        assert ep.chunk_size_for(512, Config()) == 512

    def test_a_size_in_the_environment_stays(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
        monkeypatch.setenv("LILBEE_CHUNK_SIZE", "512")
        assert ep.chunk_size_for(512, Config()) == 512

    def test_a_size_a_library_caller_passes_stays(self, tmp_path) -> None:
        assert ep.chunk_size_for(512, Config(data_root=tmp_path, chunk_size=512)) == 512

    def test_a_size_a_library_caller_assigns_stays(self, tmp_path) -> None:
        config = Config(data_root=tmp_path)
        config.chunk_size = 512
        assert ep.chunk_size_for(512, config) == 512

    def test_a_default_size_set_from_a_settings_surface_stays(self) -> None:
        apply_settings_update({"chunk_size": 512}, caller=SettingCaller.HOST)
        assert ep.chunk_size_for(512, cfg) == 512

    def test_no_size_lookup_reads_config_toml(self, monkeypatch) -> None:
        reads: list[object] = []
        monkeypatch.setattr(resolve_mod, "read_config_table", reads.append)
        ep.chunk_size_for(512, cfg)
        assert reads == []

    @pytest.mark.parametrize("size", [256, 512])
    def test_a_reset_size_is_fitted_again(self, size) -> None:
        apply_settings_update({"chunk_size": size}, caller=SettingCaller.HOST)
        assert ep.chunk_size_for(512, cfg) == size
        reset_settings(["chunk_size"], caller=SettingCaller.HOST)
        assert ep.chunk_size_for(512, cfg) == 384

    def test_an_undone_size_is_fitted_again(self) -> None:
        receipt = apply_settings_update({"chunk_size": 256}, caller=SettingCaller.HOST).receipt
        restore_settings(receipt)
        assert ep.chunk_size_for(512, cfg) == 384

    def test_a_size_a_root_stops_setting_is_fitted_again(self, tmp_path) -> None:
        (tmp_path / "config.toml").write_text("chunk_size = 256\n", encoding="utf-8")
        overlay_persisted_settings(tmp_path)
        assert ep.chunk_size_for(512, cfg) == 256
        (tmp_path / "config.toml").write_text("", encoding="utf-8")
        overlay_persisted_settings(tmp_path)
        assert ep.chunk_size_for(512, cfg) == 384

    def test_a_size_changed_on_the_live_config_stays(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "chunk_size", 600)
        assert ep.chunk_size_for(512, cfg) == 600
