"""Tests for the LLM provider abstraction layer (mocked: no live servers needed)."""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest import mock

import httpx
import pytest

from lilbee.core.config import cfg
from lilbee.runtime.daemon_call import DaemonCall
from tests import _fake_sdk as fakes
from tests._exit_probe import assert_probe_exits
from tests._gguf_fixture import needs_gguf_parser as _needs_gguf_parser
from tests._recorded_waits import recording_limits
from tests._sys_modules import inject_modules
from tests.conftest import without_lilbee_env

if TYPE_CHECKING:
    from collections.abc import Callable

    from lilbee.providers.routing_provider import RoutingProvider
    from lilbee.providers.sdk_llm_provider import SdkLLMProvider

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_provider() -> None:
    """Reset provider singleton between tests."""
    from lilbee.app.services import reset_services

    reset_services()
    yield
    reset_services()


# Literal names, not read from the code under test: a wrong name must fail the tests.
SDK_DIST = "liter-llm"
SDK_MODULE = "liter_llm"
# The backend module the factory defers until a provider is built.
SDK_BACKEND_MODULE = "lilbee.providers.backends.liter_llm.backend"

TEST_MODEL_REPO = "org/test-model-GGUF"
TEST_MODEL_FILE = "test-model.gguf"
TEST_MODEL_REF = f"{TEST_MODEL_REPO}/{TEST_MODEL_FILE}"


def write_test_gguf(path: Path, *, arch: str | None, fields: dict[str, object]) -> Path:
    """Write a real (tensor-less) GGUF file for header-read tests.

    ``read_gguf_metadata`` parses headers with the ``gguf`` library, so these
    tests exercise the actual parser instead of mocking a native binding. Each
    field value is written as a string or a uint32 by its Python type; the
    architecture (when given) becomes ``general.architecture``.
    """
    from gguf import GGUFWriter

    writer = GGUFWriter(str(path), arch=arch or "")
    for key, value in fields.items():
        if isinstance(value, str):
            writer.add_string(key, value)
        else:
            writer.add_uint32(key, int(value))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()
    return path


@pytest.fixture()
def models_dir(tmp_path: Path) -> Path:
    """Create a temporary models directory with a registered test model."""
    from lilbee.modelhub.registry import ModelManifest, ModelRegistry

    models = tmp_path / "models"
    models.mkdir()
    registry = ModelRegistry(models)

    source = tmp_path / TEST_MODEL_FILE
    source.write_bytes(b"fake-gguf")
    manifest = ModelManifest(
        hf_repo=TEST_MODEL_REPO,
        gguf_filename=TEST_MODEL_FILE,
        size_bytes=9,
        task="chat",
        downloaded_at="2026-01-01T00:00:00+00:00",
    )
    registry.install(TEST_MODEL_REPO, TEST_MODEL_FILE, source, manifest)
    return models


# ---------------------------------------------------------------------------
# ProviderError
# ---------------------------------------------------------------------------


class TestProviderError:
    def test_message(self) -> None:
        from lilbee.providers.base import ProviderError

        err = ProviderError("something broke")
        assert str(err) == "something broke"

    def test_the_error_takes_no_engine_name(self) -> None:
        from lilbee.providers.base import ProviderError

        with pytest.raises(TypeError):
            ProviderError("fail", provider="test")  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class TestFactory:
    def test_default_provider_is_routing(self) -> None:
        from lilbee.providers.factory import create_provider
        from lilbee.providers.routing_provider import RoutingProvider

        cfg.llm_provider = "auto"
        provider = create_provider(cfg)
        assert isinstance(provider, RoutingProvider)

    def test_retired_provider_string_rejected_at_config_boundary(self) -> None:
        # The retired "llama-cpp" / "multi-gpu" values are no longer accepted:
        # they fail enum validation at assignment like any other unknown value.
        from pydantic import ValidationError

        for retired in ("llama-cpp", "multi-gpu"):
            with pytest.raises(ValidationError):
                cfg.llm_provider = retired

    def test_unknown_provider_rejected_at_config_boundary(self) -> None:
        # llm_provider is a validated LlmProvider StrEnum: an invalid value is
        # rejected at assignment, so create_provider never sees a bad string.
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            cfg.llm_provider = "unknown"

    def test_services_singleton(self) -> None:
        from lilbee.app.services import get_services, reset_services

        reset_services()
        cfg.llm_provider = "auto"
        p1 = get_services().provider
        p2 = get_services().provider
        assert p1 is p2
        reset_services()

    def test_services_reset_clears_singleton(self) -> None:
        from lilbee.app.services import get_services, reset_services

        reset_services()
        cfg.llm_provider = "auto"
        p1 = get_services().provider
        reset_services()
        p2 = get_services().provider
        assert p1 is not p2
        reset_services()


# ---------------------------------------------------------------------------
# Config integration
# ---------------------------------------------------------------------------


class TestConfigProvider:
    def test_default_llm_provider(self, tmp_path) -> None:
        env = without_lilbee_env()
        # Point LILBEE_DATA at a clean tmp dir so the test doesn't pick up a
        # user-local config.toml whose model slots predate strict catalog
        # validation (round 4).
        env["LILBEE_DATA"] = str(tmp_path)
        env["LILBEE_SKIP_MODEL_TASK_VALIDATION"] = "1"
        with mock.patch.dict(__import__("os").environ, env, clear=True):
            from lilbee.core.config import Config

            c = Config()
            assert c.llm_provider == "auto"
            # Blank by default; the resolved fallback is http://localhost:11434.
            assert c.ollama_base_url == ""
            assert c.llm_api_key == ""

    def test_provider_env_override(self) -> None:
        import os

        with mock.patch.dict(
            os.environ,
            {
                "LILBEE_LLM_PROVIDER": "remote",
                "LILBEE_OLLAMA_BASE_URL": "http://myhost:11434",
                "LILBEE_LLM_API_KEY": "sk-key",
            },
        ):
            from lilbee.core.config import Config

            c = Config()
            assert c.llm_provider == "remote"
            assert c.ollama_base_url == "http://myhost:11434"
            assert c.llm_api_key == "sk-key"

    def test_models_dir_uses_canonical_location(self, tmp_path: Path) -> None:
        """models_dir always uses the canonical shared location, not data_root."""
        import os

        from lilbee.core.system import canonical_models_dir

        with mock.patch.dict(os.environ, {"LILBEE_DATA": str(tmp_path / "test-lilbee")}):
            from lilbee.core.config import Config

            c = Config()
            assert c.models_dir == canonical_models_dir()


# ---------------------------------------------------------------------------
# RoutingProvider
# ---------------------------------------------------------------------------


class TestRoutingProvider:
    @pytest.fixture(autouse=True)
    def _shutdown_provider(self):
        """Ensure any provider built during a test is shut down."""
        self._to_shutdown: list = []
        yield
        for p in self._to_shutdown:
            p.shutdown()

    def _make_provider(self) -> RoutingProvider:
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()
        # Track the real llama-cpp provider for shutdown (tests replace it with mocks)
        if rp._local is not None:
            self._to_shutdown.append(rp._local)
        self._to_shutdown.append(rp)
        return rp

    def test_routes_chat_to_sdk_for_api_model(self) -> None:
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.chat.return_value = "hello"
        rp._sdk_provider = mock_sdk

        result = rp.chat([{"role": "user", "content": "hi"}], model="openai/gpt-4o")
        assert result == "hello"
        mock_sdk.chat.assert_called_once()
        # Default stream=False path resolves to the str overload in
        # RoutingProvider.chat; the call must reach the backend with stream=False.
        kwargs = mock_sdk.chat.call_args.kwargs
        assert kwargs["stream"] is False

    def test_supports_tools_delegates_to_sdk_backend_for_remote_ref(self) -> None:
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.supports_tools.return_value = True
        rp._sdk_provider = mock_sdk

        assert rp.supports_tools("openai/gpt-4o") is True
        mock_sdk.supports_tools.assert_called_once_with("openai/gpt-4o")

    def test_supports_tools_delegates_to_local_backend_for_native_ref(self) -> None:
        rp = self._make_provider()
        mock_local = mock.MagicMock()
        mock_local.supports_tools.return_value = False
        rp._local = mock_local

        ref = "org/repo/chat.gguf"
        assert rp.supports_tools(ref) is False
        mock_local.supports_tools.assert_called_once_with(ref)

    def test_warm_progress_is_none_without_a_local_engine(self) -> None:
        rp = self._make_provider()
        rp._local = None
        assert rp.warm_progress() is None

    def test_vision_slot_capacity_delegates_to_local_engine(self) -> None:
        rp = self._make_provider()
        mock_local = mock.MagicMock()
        mock_local.vision_slot_capacity.return_value = 5
        rp._local = mock_local
        assert rp.vision_slot_capacity() == 5
        mock_local.vision_slot_capacity.assert_called_once_with()

    def test_vision_slot_capacity_none_without_a_local_engine(self) -> None:
        # Sizing the fan-out must not build the fleet; before it exists, None.
        rp = self._make_provider()
        rp._local = None
        assert rp.vision_slot_capacity() is None

    def test_warm_progress_delegates_to_local_engine(self) -> None:
        from lilbee.providers.warm_progress import WarmPhase, WarmProgress

        rp = self._make_provider()
        mock_local = mock.MagicMock()
        snapshot = WarmProgress(phase=WarmPhase.READING_WEIGHTS, bytes_done=1, bytes_total=2)
        mock_local.warm_progress.return_value = snapshot
        rp._local = mock_local
        assert rp.warm_progress() is snapshot
        mock_local.warm_progress.assert_called_once_with()

    def test_routes_chat_to_sdk_for_ollama_model(self) -> None:
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.chat.return_value = "hello"
        rp._sdk_provider = mock_sdk

        result = rp.chat([{"role": "user", "content": "hi"}], model="ollama/qwen3:8b")
        assert result == "hello"
        mock_sdk.chat.assert_called_once()

    def test_routes_chat_with_stream_true_resolves_iterator_overload(self) -> None:
        """stream=True hits the Literal[True] overload and forwards stream=True."""
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()

        def _stream_chunks() -> object:
            yield "hello"
            yield " world"

        mock_sdk.chat.return_value = _stream_chunks()
        rp._sdk_provider = mock_sdk

        result = rp.chat([{"role": "user", "content": "hi"}], stream=True, model="openai/gpt-4o")
        assert list(result) == ["hello", " world"]  # type: ignore[arg-type]
        kwargs = mock_sdk.chat.call_args.kwargs
        assert kwargs["stream"] is True

    def test_remote_chat_does_not_touch_n_ctx_resolution(self) -> None:
        """Cloud chat refs bypass ``_resolve_chat_ctx`` entirely.

        n_ctx / KV-cache sizing is meaningless for SDK-backed providers;
        if a future refactor accidentally routes a remote ref through the
        llama-cpp ctx picker we want this test to fail.
        """
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.chat.return_value = "ok"
        rp._sdk_provider = mock_sdk

        with mock.patch("lilbee.providers.engine_params.resolve_chat_ctx") as resolve_ctx:
            rp.chat([{"role": "user", "content": "hi"}], model="openai/gpt-4o")
        resolve_ctx.assert_not_called()

    def test_routes_vision_ocr_to_local_engine_for_native_ref(self) -> None:
        """Native GGUF vision refs reach the local engine's vision servers."""
        rp = self._make_provider()
        mock_llama = mock.MagicMock()
        mock_llama.vision_ocr.return_value = "page text"
        mock_sdk = mock.MagicMock()
        rp._local = mock_llama
        rp._sdk_provider = mock_sdk

        result = rp.vision_ocr(
            b"\x89PNG", "noctrex/LightOnOCR-2-1B-GGUF/LightOnOCR-2-1B-Q4_K_M.gguf", "ocr"
        )
        assert result == "page text"
        mock_llama.vision_ocr.assert_called_once_with(
            b"\x89PNG",
            "noctrex/LightOnOCR-2-1B-GGUF/LightOnOCR-2-1B-Q4_K_M.gguf",
            "ocr",
            timeout=None,
            cancel=None,
        )
        mock_sdk.vision_ocr.assert_not_called()

    def test_routes_vision_ocr_to_sdk_for_ollama_ref(self) -> None:
        rp = self._make_provider()
        mock_llama = mock.MagicMock()
        mock_sdk = mock.MagicMock()
        mock_sdk.vision_ocr.return_value = "remote text"
        rp._local = mock_llama
        rp._sdk_provider = mock_sdk

        cancel = threading.Event()
        result = rp.vision_ocr(b"\x89PNG", "ollama/llava:7b", "ocr", timeout=30.0, cancel=cancel)
        assert result == "remote text"
        mock_sdk.vision_ocr.assert_called_once_with(
            b"\x89PNG", "ollama/llava:7b", "ocr", timeout=30.0, cancel=cancel
        )
        mock_llama.vision_ocr.assert_not_called()

    def test_routes_chat_to_local_engine_for_local_ref(self) -> None:
        """Local HF refs dispatch to the local engine regardless of registry contents.

        The routing is strict: a ``<org>/<repo>/<file>.gguf`` shape means
        native. If the registry doesn't have the model, the local engine
        raises its own 'not installed' error; routing never falls through
        to the SDK provider.
        """
        rp = self._make_provider()

        mock_llama = mock.MagicMock()
        mock_llama.chat.return_value = "local"
        rp._local = mock_llama

        cfg.chat_model = "org/Local-GGUF/local-model.gguf"
        result = rp.chat([{"role": "user", "content": "hi"}])
        assert result == "local"
        mock_llama.chat.assert_called_once()

    def test_routes_chat_to_local_engine_for_gguf_under_provider_named_org(self) -> None:
        """openai is a real HF org; an installed openai/<repo>/<file>.gguf stays local."""
        rp = self._make_provider()
        mock_llama = mock.MagicMock()
        mock_llama.chat.return_value = "local"
        mock_sdk = mock.MagicMock()
        rp._local = mock_llama
        rp._sdk_provider = mock_sdk

        cfg.chat_model = "openai/gpt-oss-20b-GGUF/gpt-oss-20b-Q4_K_M.gguf"
        result = rp.chat([{"role": "user", "content": "hi"}])
        assert result == "local"
        mock_llama.chat.assert_called_once()
        mock_sdk.chat.assert_not_called()

    def test_routes_embed_to_sdk_for_ollama_model(self) -> None:
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.embed.return_value = [[0.1, 0.2]]
        rp._sdk_provider = mock_sdk

        cfg.embedding_model = "ollama/nomic-embed-text:latest"
        result = rp.embed(["test"])
        assert result == [[0.1, 0.2]]
        mock_sdk.embed.assert_called_once()

    def test_remote_embed_reaches_the_sdk_through_the_real_adapter(self) -> None:
        rp = self._make_provider()
        cfg.embedding_model = "ollama/nomic-embed-text:latest"
        fake = fakes.FakeSdk()
        fake.embed_result = fakes.embedding_response([(0, [0.5, 0.25])])
        with fakes.installed(fake):
            result = rp.embed(["test"])
        assert [list(map(float, vec)) for vec in result] == [[0.5, 0.25]]
        assert fake.last("embed") == {"model": "ollama/nomic-embed-text:latest", "input": ["test"]}
        assert fake.clients[-1]["max_retries"] == 0

    def test_routes_embed_to_local_engine_for_local_ref(self) -> None:
        rp = self._make_provider()

        mock_llama = mock.MagicMock()
        mock_llama.embed.return_value = [[0.3, 0.4]]
        rp._local = mock_llama

        cfg.embedding_model = (
            "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf"
        )
        result = rp.embed(["test"])
        assert result == [[0.3, 0.4]]

    def test_routes_count_tokens_to_local_engine_for_local_ref(self) -> None:
        rp = self._make_provider()
        mock_llama = mock.MagicMock()
        mock_llama.count_tokens.return_value = 11
        rp._local = mock_llama

        cfg.embedding_model = (
            "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf"
        )
        assert rp.count_tokens("some text") == 11
        mock_llama.count_tokens.assert_called_once_with("some text")

    def test_routes_count_tokens_to_sdk_for_remote_ref(self) -> None:
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.count_tokens.side_effect = NotImplementedError
        rp._sdk_provider = mock_sdk

        cfg.embedding_model = "ollama/nomic-embed-text:latest"
        with pytest.raises(NotImplementedError):
            rp.count_tokens("some text")

    def test_routes_count_chat_prompt_tokens_to_local_engine_for_local_ref(self) -> None:
        rp = self._make_provider()
        mock_llama = mock.MagicMock()
        mock_llama.count_chat_prompt_tokens.return_value = 31
        rp._local = mock_llama
        messages = [{"role": "user", "content": "some text"}]

        cfg.chat_model = "vendor/Model-GGUF/model-Q4_K_M.gguf"
        assert rp.count_chat_prompt_tokens(messages) == 31
        mock_llama.count_chat_prompt_tokens.assert_called_once_with(
            messages, options=None, model=None, tools=None, tool_choice=None
        )

    def test_routes_count_chat_prompt_tokens_to_sdk_for_remote_ref(self) -> None:
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.count_chat_prompt_tokens.side_effect = NotImplementedError
        rp._sdk_provider = mock_sdk

        cfg.chat_model = "ollama/qwen3:8b"
        with pytest.raises(NotImplementedError):
            rp.count_chat_prompt_tokens([{"role": "user", "content": "some text"}])

    def test_routes_count_chat_text_tokens_to_local_engine_for_local_ref(self) -> None:
        rp = self._make_provider()
        mock_llama = mock.MagicMock()
        mock_llama.count_chat_text_tokens.return_value = 17
        mock_sdk = mock.MagicMock()
        rp._local = mock_llama
        rp._sdk_provider = mock_sdk

        cfg.chat_model = "vendor/Model-GGUF/model-Q4_K_M.gguf"
        assert rp.count_chat_text_tokens("some text") == 17
        mock_llama.count_chat_text_tokens.assert_called_once_with("some text", None)
        mock_sdk.count_chat_text_tokens.assert_not_called()

    def test_count_chat_text_tokens_for_remote_ref_is_none(self) -> None:
        """A cloud model has no tokenize route, so the caller keeps the character rule."""
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        rp = self._make_provider()
        rp._sdk_provider = SdkLLMProvider(mock.MagicMock())

        cfg.chat_model = "ollama/qwen3:8b"
        assert rp.count_chat_text_tokens("some text") is None

    def test_routes_estimate_chat_tokens_to_sdk_for_remote_ref(self) -> None:
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.estimate_chat_tokens.return_value = 2
        rp._sdk_provider = mock_sdk
        mock_llama = mock.MagicMock()
        rp._local = mock_llama

        cfg.chat_model = "vendor/Model-GGUF/model-Q4_K_M.gguf"
        assert rp.estimate_chat_tokens("some text", model="openai/gpt-4o") == 2
        mock_sdk.estimate_chat_tokens.assert_called_once_with("some text", model="openai/gpt-4o")
        mock_llama.estimate_chat_tokens.assert_not_called()

    def test_routes_estimate_chat_tokens_to_local_engine_for_local_ref(self) -> None:
        rp = self._make_provider()
        mock_llama = mock.MagicMock()
        mock_llama.estimate_chat_tokens.return_value = 9
        rp._local = mock_llama

        cfg.chat_model = "vendor/Model-GGUF/model-Q4_K_M.gguf"
        assert rp.estimate_chat_tokens("some text") == 9
        mock_llama.estimate_chat_tokens.assert_called_once_with("some text", model=None)

    def test_the_default_estimate_counts_utf8_bytes(self) -> None:
        """No token encodes fewer than one byte, so the default never reads low."""
        from lilbee.providers.base import LLMProvider

        class _Bare(LLMProvider): ...

        assert _Bare().estimate_chat_tokens("héllo", model="any/model") == len("héllo".encode())

    def test_a_remote_provider_starts_nothing_short_of_memory(self) -> None:
        """It lists no role and never calls a low memory listener."""
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        provider = SdkLLMProvider(mock.MagicMock())
        heard = mock.MagicMock()

        provider.add_low_memory_listener(heard)

        assert provider.low_memory() == {}
        heard.assert_not_called()

    def test_local_ref_never_falls_through_to_sdk(self) -> None:
        """Local HF refs stay on the local engine even when the providers extra is installed.

        The native GGUF shape is the single source of truth: anything that
        parses as a local HF ref dispatches to the local engine. Users who
        want Ollama say so with 'ollama/<name>'.
        """
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_llama = mock.MagicMock()
        mock_llama.embed.return_value = [[0.9, 1.0]]
        rp._sdk_provider = mock_sdk
        rp._local = mock_llama

        cfg.embedding_model = "org/Local-GGUF/embed.gguf"
        result = rp.embed(["test"])
        assert result == [[0.9, 1.0]]
        mock_llama.embed.assert_called_once()
        mock_sdk.embed.assert_not_called()

    @mock.patch("lilbee.providers.fleet.provider.installed_model_refs", return_value=["local.gguf"])
    def test_list_models_native_only_when_sdk_unavailable(self, _refs: mock.MagicMock) -> None:
        rp = self._make_provider()

        mock_sdk = mock.MagicMock()
        mock_sdk.available.return_value = False
        rp._sdk_provider = mock_sdk

        result = rp.list_models()
        assert result == ["local.gguf"]
        mock_sdk.list_models.assert_not_called()

    @mock.patch("lilbee.providers.fleet.provider.installed_model_refs", return_value=["local.gguf"])
    def test_list_models_union_when_both_available(self, _refs: mock.MagicMock) -> None:
        """Native and remote listings are merged when the SDK backend is installed."""
        rp = self._make_provider()

        mock_sdk = mock.MagicMock()
        mock_sdk.available.return_value = True
        mock_sdk.list_models.return_value = ["ollama/qwen3:8b"]
        rp._sdk_provider = mock_sdk

        result = rp.list_models()
        assert result == ["local.gguf", "ollama/qwen3:8b"]

    @mock.patch("lilbee.providers.fleet.provider.installed_model_refs", return_value=["local.gguf"])
    def test_list_models_of_one_server_holds_no_native_model(self, _refs: mock.MagicMock) -> None:
        from lilbee.providers.local_servers import OLLAMA

        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.available.return_value = True
        mock_sdk.list_models.return_value = ["qwen3:8b"]
        rp._sdk_provider = mock_sdk

        assert rp.list_models(server=OLLAMA) == ["qwen3:8b"]
        mock_sdk.list_models.assert_called_once_with(server=OLLAMA)

    @mock.patch("lilbee.providers.fleet.provider.installed_model_refs", return_value=["local.gguf"])
    def test_list_models_remote_error_returns_native_only(self, _refs: mock.MagicMock) -> None:
        """A failing SDK backend doesn't mask the native registry listing."""
        rp = self._make_provider()

        mock_sdk = mock.MagicMock()
        mock_sdk.available.return_value = True
        mock_sdk.list_models.side_effect = RuntimeError("remote down")
        rp._sdk_provider = mock_sdk

        result = rp.list_models()
        assert result == ["local.gguf"]

    def test_get_local_caches_instance(self) -> None:
        """``_get_local`` memoizes the local engine (FleetProvider) on first call."""
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()
        self._to_shutdown.append(rp)
        first = rp._get_local()
        self._to_shutdown.append(first)
        second = rp._get_local()
        assert first is second

    def test_get_sdk_provider_caches_instance(self) -> None:
        """``_get_sdk_provider`` memoizes the SdkLLMProvider on first call."""
        rp = self._make_provider()
        first = rp._get_sdk_provider()
        second = rp._get_sdk_provider()
        assert first is second

    def test_get_local_single_init_under_concurrency(self, monkeypatch) -> None:
        """Concurrent first-callers build the FleetProvider exactly once.

        Without the double-checked _init_lock, simultaneous callers each spawn a
        FleetProvider (duplicate role servers) and all but one leak.
        """
        import threading
        import time

        from lilbee.providers.routing_provider import RoutingProvider

        construct_count = {"n": 0}
        count_lock = threading.Lock()

        class FakeFleet:
            def __init__(
                self,
                *,
                hold_warm: bool = False,
                config_refresh: object = None,
                held_writes: object = None,
                followed_keys: object = None,
                adopt_chat_model: object = None,
            ) -> None:
                with count_lock:
                    construct_count["n"] += 1
                # Widen the check-then-set window: without it the cheap __init__
                # runs to completion before the GIL yields, so a racing caller
                # never observes None and the test passes even on unlocked code.
                time.sleep(0.05)

            def shutdown(self) -> None: ...

        monkeypatch.setattr("lilbee.providers.fleet.provider.FleetProvider", FakeFleet)

        rp = RoutingProvider()
        self._to_shutdown.append(rp)
        barrier = threading.Barrier(8)
        results: list = []
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                barrier.wait()
                results.append(rp._get_local())
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        assert construct_count["n"] == 1
        assert len({id(r) for r in results}) == 1

    def test_get_local_hands_the_refresh_the_held_writes_and_the_followed_keys_to_the_fleet(
        self, monkeypatch
    ) -> None:
        from lilbee.providers.routing_provider import RoutingProvider

        built: dict[str, object] = {}

        class FakeFleet:
            def __init__(
                self,
                *,
                hold_warm: bool = False,
                config_refresh=None,
                held_writes=None,
                followed_keys=None,
                adopt_chat_model=None,
            ) -> None:
                built.update(
                    config_refresh=config_refresh,
                    held_writes=held_writes,
                    followed_keys=followed_keys,
                )

            def shutdown(self) -> None: ...

        def refresh() -> None: ...

        def held_writes() -> dict[str, object]:
            return {}

        def followed_keys() -> frozenset[str]:
            return frozenset()

        monkeypatch.setattr("lilbee.providers.fleet.provider.FleetProvider", FakeFleet)
        rp = RoutingProvider(
            config_refresh=refresh, held_writes=held_writes, followed_keys=followed_keys
        )
        self._to_shutdown.append(rp)
        rp._get_local()
        assert built == {
            "config_refresh": refresh,
            "held_writes": held_writes,
            "followed_keys": followed_keys,
        }

    def test_get_sdk_provider_single_init_under_concurrency(self, monkeypatch) -> None:
        """Concurrent first-callers construct exactly one SdkLLMProvider.

        Asserting on the returned identity alone is false-green: without the
        lock, racing callers each construct an instance and the last write wins,
        so every late reader still sees the same final attribute. Count actual
        constructions instead.
        """
        import threading
        import time

        from lilbee.providers.routing_provider import RoutingProvider

        construct_count = {"n": 0}
        count_lock = threading.Lock()

        class FakeSdk:
            def __init__(self, *args, **kwargs) -> None:
                with count_lock:
                    construct_count["n"] += 1
                # Widen the check-then-set window so a racing caller observes the
                # uninitialized slot; otherwise the test is false-green on
                # unlocked code (see test_get_local_single_init_under_concurrency).
                time.sleep(0.05)

            def shutdown(self) -> None: ...

        monkeypatch.setattr("lilbee.providers.sdk_llm_provider.SdkLLMProvider", FakeSdk)

        rp = RoutingProvider()
        self._to_shutdown.append(rp)
        barrier = threading.Barrier(8)
        results: list = []
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                barrier.wait()
                results.append(rp._get_sdk_provider())
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        assert construct_count["n"] == 1
        assert len({id(r) for r in results}) == 1

    def test_list_chat_models_empty_when_sdk_unavailable(self) -> None:
        # list_chat_models must skip the SDK backend entirely when the SDK
        # is not installed; native llama-cpp never has a frontier catalog.
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.available.return_value = False
        rp._sdk_provider = mock_sdk

        assert rp.list_chat_models("openai") == []
        mock_sdk.list_chat_models.assert_not_called()

    def test_list_chat_models_delegates_through_sdk_provider(self) -> None:
        # Pins the suppression chain: list_chat_models must reach the SDK
        # provider (not the adapter directly), so SdkLLMProvider._ensure_initialized
        # can apply cfg.json_mode before any SDK import inside the backend.
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.available.return_value = True
        mock_sdk.list_chat_models.return_value = ["openai/gpt-4o", "openai/gpt-4o-mini"]
        rp._sdk_provider = mock_sdk

        result = rp.list_chat_models("openai")

        assert result == ["openai/gpt-4o", "openai/gpt-4o-mini"]
        mock_sdk.list_chat_models.assert_called_once_with("openai")

    def test_show_model_delegates_by_prefix(self) -> None:
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.show_model.return_value = {"parameters": "temp 0.7"}
        rp._sdk_provider = mock_sdk

        result = rp.show_model("ollama/qwen3:8b")
        assert result == {"parameters": "temp 0.7"}
        mock_sdk.show_model.assert_called_once_with("ollama/qwen3:8b")

    def test_show_model_local_ref_uses_local_engine(self) -> None:
        rp = self._make_provider()

        mock_llama = mock.MagicMock()
        mock_llama.show_model.return_value = None
        rp._local = mock_llama

        ref = "org/Local-GGUF/local.gguf"
        result = rp.show_model(ref)
        assert result is None
        mock_llama.show_model.assert_called_once_with(ref)

    def test_pull_model_raises_when_sdk_unavailable(self) -> None:
        from lilbee.providers.base import ProviderError

        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.available.return_value = False
        rp._sdk_provider = mock_sdk

        with pytest.raises(ProviderError, match="no pull-capable backend"):
            rp.pull_model("bad-model")
        mock_sdk.pull_model.assert_not_called()

    def test_pull_model_delegates_to_sdk_when_available(self) -> None:
        """With the SDK backend available, pull_model forwards to the SDK provider."""
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.available.return_value = True
        rp._sdk_provider = mock_sdk
        captured: dict[str, object] = {}

        def _on_progress(evt: dict[str, object]) -> None:
            captured["saw"] = evt

        rp.pull_model("ollama/llama3:8b", on_progress=_on_progress)

        mock_sdk.pull_model.assert_called_once_with("ollama/llama3:8b", on_progress=_on_progress)

    def test_chat_with_explicit_api_model_override(self) -> None:
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.chat.return_value = "saw it"
        rp._sdk_provider = mock_sdk

        cfg.chat_model = "org/Local-GGUF/local.gguf"
        result = rp.chat(
            [{"role": "user", "content": "describe"}],
            model="openai/gpt-4o",
        )
        assert result == "saw it"
        mock_sdk.chat.assert_called_once()

    def test_get_capabilities_delegates_by_prefix(self) -> None:
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        mock_sdk.get_capabilities.return_value = ["completion", "vision"]
        rp._sdk_provider = mock_sdk

        caps = rp.get_capabilities("ollama/llava:7b")
        assert caps == ["completion", "vision"]
        mock_sdk.get_capabilities.assert_called_once_with("ollama/llava:7b")

    def test_a_routed_sdk_model_does_not_report_vision(self) -> None:
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider
        from tests.providers.test_sdk_llm_provider import FakeBackend

        rp = self._make_provider()
        backend = FakeBackend(show_model_result={"capabilities": ["completion", "vision"]})
        rp._sdk_provider = SdkLLMProvider(backend)

        assert rp.get_capabilities("ollama/llava:7b") == ["completion"]

    def test_warm_up_pool_forwards_to_native(self) -> None:
        """``warm_up_pool`` lazily constructs the native provider and warms it."""
        rp = self._make_provider()
        mock_native = mock.MagicMock()
        with mock.patch.object(rp, "_get_local", return_value=mock_native):
            rp.warm_up_pool()
        mock_native.warm_up_pool.assert_called_once_with()


# ---------------------------------------------------------------------------
# provider_sdk_available guard
# ---------------------------------------------------------------------------


def _installed_dists(**versions: str) -> Callable[[str], str]:
    """Build a distribution-version lookup that knows only *versions* (keys use ``_``)."""
    from importlib.metadata import PackageNotFoundError

    known = {name.replace("_", "-"): value for name, value in versions.items()}

    def lookup(dist: str) -> str:
        if dist not in known:
            raise PackageNotFoundError(dist)
        return known[dist]

    return lookup


class TestUvExcludesFile:
    """lilbee.sh keeps serving the exclude file that install lines for older releases name."""

    def test_the_published_file_excludes_the_litellm_fork(self) -> None:
        root = Path(__file__).resolve().parents[1]
        content = (root / "site" / "uv-excludes.txt").read_text(encoding="utf-8").strip()
        assert content == "unclecode-litellm"
        # site/ is ignored by default; the Pages build publishes only tracked files.
        gitignore = (root / ".gitignore").read_text(encoding="utf-8").splitlines()
        assert "!site/uv-excludes.txt" in gitignore


class TestLibraryBoundary:
    """The client library's name stays inside its backend package."""

    def test_only_the_factory_import_names_the_library_outside_its_package(self) -> None:
        src = Path(__file__).parents[1] / "src" / "lilbee"
        backends = src / "providers" / "backends"
        # Matches the distribution, module and package spellings: any separator, any case.
        spelling = re.compile(
            ".?".join(re.escape(part) for part in re.split(r"[-_.]", SDK_MODULE)), re.IGNORECASE
        )
        hits = [
            (path.relative_to(src).as_posix(), line)
            for path in sorted(src.rglob("*.py"))
            if not path.is_relative_to(backends)
            for line in path.read_text(encoding="utf-8").splitlines()
            if spelling.search(line)
        ]
        assert len(hits) == 1, hits
        where, line = hits[0]
        assert where == "providers/factory.py"
        # Indented: the import runs inside a function, not when the factory loads.
        assert line.lstrip().startswith("from ") and line != line.lstrip(), line


class TestProviderSdkAvailable:
    """The un-patched ``provider_sdk_available`` probe, driven by installed-package metadata."""

    def test_the_library_names_load_neither_the_library_nor_the_backend(self) -> None:
        """Reading the library's names loads no client library, backend module or HTTP client."""
        import subprocess

        probe = (
            "import sys, lilbee.providers.factory as f; f.sdk_library();"
            f" loaded = {{m for m in ({SDK_MODULE!r}, 'httpx', {SDK_BACKEND_MODULE!r})"
            " if m in sys.modules};"
            " print(sorted(loaded))"
        )
        done = subprocess.run(
            [sys.executable, "-I", "-c", probe],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        assert done.stdout.strip() == "[]"

    def test_the_check_loads_neither_the_library_nor_the_backend(self) -> None:
        """The install check stays light: no client library, no backend module, no HTTP client."""
        import subprocess

        probe = (
            "import sys, lilbee.providers.availability as a; a.provider_sdk_available();"
            f" loaded = {{m for m in ({SDK_MODULE!r}, 'httpx', {SDK_BACKEND_MODULE!r})"
            " if m in sys.modules};"
            " assert 'lilbee.providers.availability' in sys.modules;"
            " print(sorted(loaded))"
        )
        done = subprocess.run(
            [sys.executable, "-I", "-c", probe],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        assert done.stdout.strip() == "[]"

    @pytest.mark.real_provider_sdk_probe
    @pytest.mark.parametrize(
        ("versions", "expected"),
        [({SDK_DIST.replace("-", "_"): "2.4.0"}, True), ({}, False)],
        ids=["installed", "absent"],
    )
    def test_reads_the_sdk_distribution(self, versions: dict[str, str], expected: bool) -> None:
        from lilbee.providers.availability import provider_sdk_available

        with mock.patch(
            "lilbee.providers.availability._dist_version",
            _installed_dists(**versions),
        ):
            assert provider_sdk_available() is expected

    @pytest.mark.real_provider_sdk_probe
    def test_does_not_import_the_module(self) -> None:
        """The probe reads metadata only; an import would block the Settings compose."""
        from lilbee.providers.availability import provider_sdk_available

        had_module = SDK_MODULE in sys.modules
        assert provider_sdk_available() is True
        assert (SDK_MODULE in sys.modules) is had_module

    @pytest.mark.real_provider_sdk_probe
    def test_absent_extra_reports_the_extra_missing(self) -> None:
        from lilbee.modelhub.model_manager.validation import (
            REASON_PROVIDERS_MISSING,
            ValidationResult,
            _classify_local_server_ref,
        )
        from lilbee.providers.local_servers import OLLAMA

        with mock.patch("lilbee.providers.availability._dist_version", _installed_dists()):
            result = _classify_local_server_ref(OLLAMA)
        assert result == (ValidationResult.UNKNOWN, REASON_PROVIDERS_MISSING)


class TestRequireSdk:
    def test_raises_provider_error_with_install_hint(self) -> None:
        from lilbee.providers.backends.liter_llm.client import _require_sdk
        from lilbee.providers.base import ProviderError

        with (
            inject_modules({SDK_MODULE: None}),
            pytest.raises(ProviderError) as caught,
        ):
            _require_sdk()
        message = str(caught.value)
        assert "pip install 'lilbee[providers]'" in message
        assert "run your install command again with providers added to the extras" in message

    def test_factory_builds_a_sdk_provider_when_sdk_available(self) -> None:
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.factory import create_provider
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        cfg.llm_provider = "remote"
        with mock.patch("lilbee.providers.availability.provider_sdk_available", return_value=True):
            provider = create_provider(cfg)
        assert isinstance(provider, SdkLLMProvider)
        assert isinstance(provider._backend, LiterLlmBackend)

    def test_factory_raises_when_sdk_unavailable(self) -> None:
        from lilbee.providers.availability import PROVIDER_SDK_MISSING_MESSAGE
        from lilbee.providers.base import ProviderError
        from lilbee.providers.factory import create_provider

        cfg.llm_provider = "remote"
        with (
            mock.patch("lilbee.providers.availability.provider_sdk_available", return_value=False),
            pytest.raises(ProviderError) as caught,
        ):
            create_provider(cfg)
        assert str(caught.value) == PROVIDER_SDK_MISSING_MESSAGE


class TestShowModelCapabilities:
    """Tests for SdkLLMProvider.show_model capabilities parsing via the SDK backend."""

    def _make_provider(self) -> SdkLLMProvider:
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        return SdkLLMProvider(LiterLlmBackend())

    def test_show_model_returns_capabilities(self) -> None:
        provider = self._make_provider()
        mock_resp = mock.MagicMock()
        mock_resp.json.return_value = {
            "capabilities": ["completion", "vision"],
            "parameters": "temperature 0.7",
        }
        mock_resp.raise_for_status = mock.Mock()

        with mock.patch("httpx.post", return_value=mock_resp):
            result = provider.show_model("ollama/llava:7b")

        assert result is not None
        assert result["capabilities"] == ["completion", "vision"]
        assert result["parameters"] == "temperature 0.7"

    def test_show_model_no_capabilities_field(self) -> None:
        provider = self._make_provider()
        mock_resp = mock.MagicMock()
        mock_resp.json.return_value = {"parameters": "temperature 0.7"}
        mock_resp.raise_for_status = mock.Mock()

        with mock.patch("httpx.post", return_value=mock_resp):
            result = provider.show_model("ollama/qwen3:8b")

        assert result is not None
        assert "capabilities" not in result
        assert result["parameters"] == "temperature 0.7"

    def test_show_model_only_capabilities_no_params(self) -> None:
        provider = self._make_provider()
        mock_resp = mock.MagicMock()
        mock_resp.json.return_value = {"capabilities": ["completion"]}
        mock_resp.raise_for_status = mock.Mock()

        with mock.patch("httpx.post", return_value=mock_resp):
            result = provider.show_model("ollama/some-model")

        assert result is not None
        assert result["capabilities"] == ["completion"]

    def test_show_model_empty_returns_none(self) -> None:
        provider = self._make_provider()
        mock_resp = mock.MagicMock()
        mock_resp.json.return_value = {}
        mock_resp.raise_for_status = mock.Mock()

        with mock.patch("httpx.post", return_value=mock_resp):
            result = provider.show_model("ollama/empty-model")

        assert result is None

    def test_show_model_http_error(self) -> None:
        provider = self._make_provider()
        with mock.patch("httpx.post", side_effect=httpx.HTTPError("fail")):
            result = provider.show_model("ollama/bad-model")

        assert result is None

    def test_get_capabilities_returns_the_list_without_vision(self) -> None:
        provider = self._make_provider()
        mock_resp = mock.MagicMock()
        mock_resp.json.return_value = {"capabilities": ["completion", "vision", "tools"]}
        mock_resp.raise_for_status = mock.Mock()

        with mock.patch("httpx.post", return_value=mock_resp):
            caps = provider.get_capabilities("ollama/llava:7b")

        assert caps == ["completion", "tools"]

    def test_get_capabilities_returns_empty_on_error(self) -> None:
        provider = self._make_provider()
        with mock.patch("httpx.post", side_effect=httpx.HTTPError("fail")):
            caps = provider.get_capabilities("ollama/bad-model")

        assert caps == []

    def test_get_capabilities_no_capabilities_field(self) -> None:
        provider = self._make_provider()
        mock_resp = mock.MagicMock()
        mock_resp.json.return_value = {"parameters": "temp 0.7"}
        mock_resp.raise_for_status = mock.Mock()

        with mock.patch("httpx.post", return_value=mock_resp):
            caps = provider.get_capabilities("ollama/qwen3:8b")

        assert caps == []


class TestLMStudioCapabilityGuards:
    """LM Studio has no Ollama-style /api/pull or /api/show endpoints."""

    _LM_STUDIO_BASE = "http://localhost:1234/v1"

    def _backend(self):  # type: ignore[no-untyped-def]
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend

        return LiterLlmBackend()

    def test_pull_model_raises_user_facing_error(self) -> None:
        from lilbee.providers.base import ProviderError

        backend = self._backend()
        with pytest.raises(ProviderError) as exc:
            backend.pull_model("qwen2.5-7b-instruct", base_url=self._LM_STUDIO_BASE)
        # User-facing message names LM Studio and the fix; no internal vocabulary.
        assert "LM Studio" in str(exc.value)
        assert "dispatch" not in str(exc.value).lower()

    def test_pull_model_makes_no_http_call(self) -> None:
        from lilbee.providers.base import ProviderError

        backend = self._backend()
        with mock.patch("httpx.Client") as client, pytest.raises(ProviderError):
            backend.pull_model("qwen2.5-7b-instruct", base_url=self._LM_STUDIO_BASE)
        client.assert_not_called()

    def test_show_model_returns_none_without_http_call(self) -> None:
        backend = self._backend()
        with mock.patch("httpx.post") as post:
            result = backend.show_model(
                "lm_studio/qwen2.5-7b-instruct", base_url=self._LM_STUDIO_BASE
            )
        assert result is None
        post.assert_not_called()


class TestShowModelNotFound:
    def test_returns_none_for_missing_model(self) -> None:
        from lilbee.providers.fleet.provider import FleetProvider

        provider = FleetProvider()
        assert provider.show_model("nonexistent-model-xyz") is None


class TestChatCapacityComesFromTheAdoptedLaunch:
    """The admission ceiling is the engine's own --parallel.

    The gate admits up to whatever capacity its caller reports, and the caller is
    ``max_concurrent_chats``. That number has to be the slot count the chat server
    was actually launched with, or concurrent requests either serialize against an
    engine with room or oversubscribe one without it. The launch record carries it,
    which is the same value ``build_server_argv`` puts after ``--parallel``.
    """

    def _adopt_chat(self, slots: int):
        from unittest.mock import MagicMock

        from lilbee.providers.fleet.groups import SwapGroup
        from lilbee.providers.fleet.launch import InstanceLaunch
        from lilbee.providers.fleet.provider import FleetProvider
        from lilbee.providers.roles import WorkerRole

        provider = FleetProvider()
        swap = MagicMock()
        swap.endpoint.return_value = "http://127.0.0.1:9"
        launch = InstanceLaunch(
            role=WorkerRole.CHAT,
            argv=["llama-server", "--parallel", str(slots)],
            env_overrides={},
            model="org/chat.gguf",
            slots=slots,
            ctx=65536,
        )
        with provider._lock:
            provider._adopt_group(SwapGroup.CHAT, swap, [launch])
        return provider, launch

    def test_the_ceiling_is_the_launched_slot_count(self) -> None:
        provider, launch = self._adopt_chat(3)
        assert provider.max_concurrent_chats() == 3
        assert provider.served_chat_slots() == 3
        # The same number the engine was started with, not a separate guess.
        assert launch.argv[launch.argv.index("--parallel") + 1] == "3"

    def test_a_single_slot_engine_is_not_oversubscribed(self) -> None:
        provider, _ = self._adopt_chat(1)
        assert provider.max_concurrent_chats() == 1

    def test_the_ceiling_falls_back_to_one_before_a_chat_group_exists(self) -> None:
        from lilbee.providers.fleet.provider import FleetProvider

        # Nothing adopted: serialize rather than assume an engine with room.
        assert FleetProvider().max_concurrent_chats() == 1
        assert FleetProvider().served_chat_slots() is None


class TestReadMmprojProjectorType:
    @pytest.mark.real_engine_resolution
    @_needs_gguf_parser
    def test_reads_projector_type(self, tmp_path: Path) -> None:
        import struct

        from lilbee.providers.gguf_meta import read_mmproj_projector_type

        # Build a minimal GGUF file with clip.projector_type = "ldp"
        buf = bytearray()
        buf += b"GGUF"
        buf += struct.pack("<I", 3)  # version
        buf += struct.pack("<Q", 0)  # tensor_count
        buf += struct.pack("<Q", 1)  # kv_count = 1
        key = b"clip.projector_type"
        buf += struct.pack("<Q", len(key))
        buf += key
        buf += struct.pack("<I", 8)  # value_type = string
        value = b"ldp"
        buf += struct.pack("<Q", len(value))
        buf += value

        gguf_file = tmp_path / "test_mmproj.gguf"
        gguf_file.write_bytes(bytes(buf))
        assert read_mmproj_projector_type(gguf_file) == "ldp"

    def test_exception_returns_none(self) -> None:
        from lilbee.providers.gguf_meta import read_mmproj_projector_type

        assert read_mmproj_projector_type(Path("/nonexistent/file.gguf")) is None

    @pytest.mark.real_engine_resolution
    @_needs_gguf_parser
    def test_non_string_projector_type_returns_none(self, tmp_path: Path) -> None:
        """If clip.projector_type is present but not a string (someone wrote it
        as an int or bool), the reader returns None instead of decoding bytes."""
        import struct

        from lilbee.providers.gguf_meta import read_mmproj_projector_type

        # Build a GGUF where clip.projector_type is value_type=4 (uint32), not string.
        buf = bytearray()
        buf += b"GGUF"
        buf += struct.pack("<I", 3)  # version
        buf += struct.pack("<Q", 0)  # tensor_count
        buf += struct.pack("<Q", 1)  # kv_count = 1
        key = b"clip.projector_type"
        buf += struct.pack("<Q", len(key)) + key
        buf += struct.pack("<I", 4)  # value_type = uint32
        buf += struct.pack("<I", 42)  # bogus integer payload

        gguf_file = tmp_path / "wrong_type_mmproj.gguf"
        gguf_file.write_bytes(bytes(buf))
        assert read_mmproj_projector_type(gguf_file) is None

    @pytest.mark.real_engine_resolution
    @_needs_gguf_parser
    def test_reads_projector_type_past_bool_kv(self, tmp_path: Path) -> None:
        """Parser must skip bool KV pairs (1 byte each) to reach projector_type.
        LightOn OCR2's mmproj has ``clip.has_vision_encoder`` (bool) preceding
        ``clip.projector_type``. A bool skip-size regression would over-advance
        the stream and parse_header of the next key would raise.
        """
        import struct

        from lilbee.providers.gguf_meta import read_mmproj_projector_type

        buf = bytearray()
        buf += b"GGUF"
        buf += struct.pack("<I", 3)
        buf += struct.pack("<Q", 0)
        buf += struct.pack("<Q", 2)  # 2 KV pairs
        bool_key = b"clip.has_vision_encoder"
        buf += struct.pack("<Q", len(bool_key)) + bool_key
        buf += struct.pack("<I", 7)  # bool
        buf += b"\x01"  # single byte
        proj_key = b"clip.projector_type"
        buf += struct.pack("<Q", len(proj_key)) + proj_key
        buf += struct.pack("<I", 8)  # string
        proj_val = b"lightonocr"  # the real regression case
        buf += struct.pack("<Q", len(proj_val)) + proj_val

        f = tmp_path / "mmproj.gguf"
        f.write_bytes(bytes(buf))
        assert read_mmproj_projector_type(f) == "lightonocr"


class TestVulkanGpuSelect:
    """Opening libvulkan through ctypes and reading what it reports."""

    def test_loader_returns_none_on_darwin(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """macOS uses Metal; the Vulkan probe explicitly skips."""
        from lilbee.providers.fleet import gpu_select

        monkeypatch.setattr(gpu_select.sys, "platform", "darwin")
        assert gpu_select._load_vulkan_loader() is None

    def test_loader_returns_none_when_library_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.providers.fleet import gpu_select

        monkeypatch.setattr(gpu_select.sys, "platform", "linux")

        def _raises(_name: str) -> object:
            raise OSError("cannot find vulkan loader")

        monkeypatch.setattr(gpu_select.ctypes, "CDLL", _raises)
        monkeypatch.setattr(gpu_select.ctypes.util, "find_library", lambda _name: None)
        assert gpu_select._load_vulkan_loader() is None

    def test_loader_falls_back_to_find_library(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.providers.fleet import gpu_select

        monkeypatch.setattr(gpu_select.sys, "platform", "linux")
        attempts: list[str] = []

        def _cdll(name: str) -> object:
            attempts.append(name)
            if name == "/resolved/libvulkan.so":
                return "loaded"
            raise OSError("not on direct path")

        monkeypatch.setattr(gpu_select.ctypes, "CDLL", _cdll)
        monkeypatch.setattr(
            gpu_select.ctypes.util, "find_library", lambda _name: "/resolved/libvulkan.so"
        )
        assert gpu_select._load_vulkan_loader() == "loaded"
        assert "libvulkan.so.1" in attempts

    def test_loader_probes_dll_on_win32(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """On Windows the probe tries ``vulkan-1.dll`` before giving up."""
        from lilbee.providers.fleet import gpu_select

        monkeypatch.setattr(gpu_select.sys, "platform", "win32")
        attempts: list[str] = []

        def _cdll(name: str) -> object:
            attempts.append(name)
            raise OSError("not loadable")

        monkeypatch.setattr(gpu_select.ctypes, "CDLL", _cdll)
        monkeypatch.setattr(gpu_select.ctypes.util, "find_library", lambda _name: None)
        assert gpu_select._load_vulkan_loader() is None
        assert "vulkan-1.dll" in attempts

    def test_enumerate_returns_none_when_loader_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.providers.fleet import gpu_select

        monkeypatch.setattr(gpu_select, "_load_vulkan_loader", lambda: None)
        assert gpu_select.enumerate_in_process() is None

    def test_enumerate_catches_oserror_from_ctypes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.providers.fleet import gpu_select

        monkeypatch.setattr(gpu_select, "_load_vulkan_loader", lambda: object())

        def _raises(_lib: object) -> object:
            raise OSError("symbol not found")

        monkeypatch.setattr(gpu_select, "_list_devices_with_instance", _raises)
        assert gpu_select.enumerate_in_process() is None

    def test_resolve_vk_symbols_stamps_argtypes(self) -> None:
        """``_resolve_vk_symbols`` reads five named attributes off the loader."""
        from lilbee.providers.fleet.gpu_select import _resolve_vk_symbols

        fake_lib = mock.MagicMock()
        create, destroy, enum_phys, get_props, get_mem = _resolve_vk_symbols(fake_lib)
        assert create is fake_lib.vkCreateInstance
        assert destroy is fake_lib.vkDestroyInstance
        assert enum_phys is fake_lib.vkEnumeratePhysicalDevices
        assert get_props is fake_lib.vkGetPhysicalDeviceProperties
        assert get_mem is fake_lib.vkGetPhysicalDeviceMemoryProperties

    def test_list_devices_with_instance_returns_parsed_devices(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Happy path: simulated VK calls populate the device list."""
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import (
            VkDeviceType,
            _list_devices_with_instance,
        )

        fake_props = [
            (VkDeviceType.INTEGRATED_GPU, b"iGPU"),
            (VkDeviceType.DISCRETE_GPU, b"NVIDIA RTX"),
        ]
        device_count = len(fake_props)

        def _create_instance(_info_ref: object, _alloc: object, instance_ref: object) -> int:
            instance_ref._obj.value = 0xDEADBEEF
            return 0

        def _enum_physical(_instance: object, count_ref: object, handles_arr: object) -> int:
            if handles_arr is None:
                count_ref._obj.value = device_count
            else:
                for i in range(device_count):
                    handles_arr[i] = 0xCAFE + i
            return 0

        def _get_properties(handle: object, props_ref: object) -> None:
            # The probe passes a c_void_p; unwrap it to recover the fake index.
            i = handle.value - 0xCAFE
            dtype, name = fake_props[i]
            props_ref._obj.deviceType = dtype
            props_ref._obj.deviceName = name

        def _get_memory(handle: object, mem_ref: object) -> None:
            # device 1 reports a 12 GB device-local heap + a host heap to ignore.
            # The probe passes a c_void_p; unwrap it to recover the fake index.
            i = handle.value - 0xCAFE
            mem_ref._obj.memoryHeapCount = 2
            mem_ref._obj.memoryHeaps[0].size = (i + 1) * 12_000_000_000
            mem_ref._obj.memoryHeaps[0].flags = 1  # VK_MEMORY_HEAP_DEVICE_LOCAL_BIT
            mem_ref._obj.memoryHeaps[1].size = 64_000_000_000
            mem_ref._obj.memoryHeaps[1].flags = 0  # host-visible, not VRAM

        monkeypatch.setattr(
            gpu_select,
            "_resolve_vk_symbols",
            lambda _lib: (
                _create_instance,
                lambda *_: None,
                _enum_physical,
                _get_properties,
                _get_memory,
            ),
        )
        devices = _list_devices_with_instance(object())
        assert len(devices) == device_count
        assert devices[0].device_type == VkDeviceType.INTEGRATED_GPU
        assert devices[1].device_type == VkDeviceType.DISCRETE_GPU
        assert devices[1].device_name == "NVIDIA RTX"
        assert devices[1].vram_bytes == 24_000_000_000

    def test_list_devices_returns_empty_when_create_instance_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import _list_devices_with_instance

        monkeypatch.setattr(
            gpu_select,
            "_resolve_vk_symbols",
            lambda _lib: (
                lambda *_a: 1,  # VK_ERROR
                lambda *_a: None,
                lambda *_a: 0,
                lambda *_a: None,
                lambda *_a: None,
            ),
        )
        assert _list_devices_with_instance(object()) == []

    def test_list_devices_returns_empty_when_first_enum_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import _list_devices_with_instance

        def _create_instance(_info: object, _alloc: object, instance_ref: object) -> int:
            instance_ref._obj.value = 0x1
            return 0

        monkeypatch.setattr(
            gpu_select,
            "_resolve_vk_symbols",
            lambda _lib: (
                _create_instance,
                lambda *_a: None,
                lambda *_a: 1,  # enum fails
                lambda *_a: None,
                lambda *_a: None,
            ),
        )
        assert _list_devices_with_instance(object()) == []

    def test_list_devices_returns_empty_when_count_is_zero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import _list_devices_with_instance

        def _create_instance(_info: object, _alloc: object, instance_ref: object) -> int:
            instance_ref._obj.value = 0x1
            return 0

        def _enum_physical(_instance: object, count_ref: object, _handles: object) -> int:
            count_ref._obj.value = 0
            return 0

        monkeypatch.setattr(
            gpu_select,
            "_resolve_vk_symbols",
            lambda _lib: (
                _create_instance,
                lambda *_a: None,
                _enum_physical,
                lambda *_a: None,
                lambda *_a: None,
            ),
        )
        assert _list_devices_with_instance(object()) == []

    def test_list_devices_returns_empty_when_second_enum_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import _list_devices_with_instance

        def _create_instance(_info: object, _alloc: object, instance_ref: object) -> int:
            instance_ref._obj.value = 0x1
            return 0

        def _enum_physical(_instance: object, count_ref: object, handles: object) -> int:
            if handles is None:
                count_ref._obj.value = 1
                return 0
            return 1  # second call fails

        monkeypatch.setattr(
            gpu_select,
            "_resolve_vk_symbols",
            lambda _lib: (
                _create_instance,
                lambda *_a: None,
                _enum_physical,
                lambda *_a: None,
                lambda *_a: None,
            ),
        )
        assert _list_devices_with_instance(object()) == []

    def test_loader_find_library_returns_none_after_oserror(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """find_library succeeds but CDLL on that path still raises -> overall None."""
        from lilbee.providers.fleet import gpu_select

        monkeypatch.setattr(gpu_select.sys, "platform", "linux")

        def _cdll(_name: str) -> object:
            raise OSError("loader unhappy")

        monkeypatch.setattr(gpu_select.ctypes, "CDLL", _cdll)
        monkeypatch.setattr(gpu_select.ctypes.util, "find_library", lambda _n: "/lib/libvulkan.so")
        assert gpu_select._load_vulkan_loader() is None

    def test_the_adapter_list_is_empty_when_the_probe_is_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.providers.fleet import gpu_select

        monkeypatch.setattr(gpu_select, "_enumerate_vulkan_devices", lambda: None)
        assert gpu_select.vulkan_adapters_of(None) == []

    def test_device_local_vram_sums_device_local_heaps_only(self) -> None:
        from lilbee.providers.fleet.gpu_select import (
            _device_local_vram,
            _VkPhysicalDeviceMemoryProperties,
        )

        mem = _VkPhysicalDeviceMemoryProperties()
        mem.memoryHeapCount = 2
        mem.memoryHeaps[0].size = 8_000_000_000
        mem.memoryHeaps[0].flags = 1  # VK_MEMORY_HEAP_DEVICE_LOCAL_BIT
        mem.memoryHeaps[1].size = 16_000_000_000
        mem.memoryHeaps[1].flags = 0  # host-visible
        assert _device_local_vram(mem) == 8_000_000_000


class TestClassifyManifestVendor:
    """``_classify_manifest_vendor`` maps an ICD manifest filename to a vendor."""

    def test_nvidia_manifest_is_classified(self) -> None:
        from lilbee.providers.fleet.gpu_select import (
            PCIVendorID,
            _classify_manifest_vendor,
        )

        assert _classify_manifest_vendor("nv-vk64.json") is PCIVendorID.NVIDIA

    def test_amdvlk_manifest_is_classified(self) -> None:
        from lilbee.providers.fleet.gpu_select import (
            PCIVendorID,
            _classify_manifest_vendor,
        )

        assert _classify_manifest_vendor("amdvlk64.json") is PCIVendorID.AMD

    def test_radeon_manifest_is_classified_as_amd(self) -> None:
        from lilbee.providers.fleet.gpu_select import (
            PCIVendorID,
            _classify_manifest_vendor,
        )

        assert _classify_manifest_vendor("radeon_icd.x64.json") is PCIVendorID.AMD

    def test_intel_manifest_is_classified(self) -> None:
        from lilbee.providers.fleet.gpu_select import (
            PCIVendorID,
            _classify_manifest_vendor,
        )

        assert _classify_manifest_vendor("intel_icd.x64.json") is PCIVendorID.INTEL
        assert _classify_manifest_vendor("igvk_icd.json") is PCIVendorID.INTEL

    def test_classifier_is_case_insensitive(self) -> None:
        """Windows file paths are case-insensitive; the loader's match is too."""
        from lilbee.providers.fleet.gpu_select import (
            PCIVendorID,
            _classify_manifest_vendor,
        )

        assert _classify_manifest_vendor("NV-VK64.JSON") is PCIVendorID.NVIDIA
        assert _classify_manifest_vendor("AMDVLK64.JSON") is PCIVendorID.AMD

    def test_unknown_manifest_returns_none(self) -> None:
        """A manifest filename we don't recognise has no glob we can disable, so skip it."""
        from lilbee.providers.fleet.gpu_select import _classify_manifest_vendor

        assert _classify_manifest_vendor("mesa_dzn.json") is None
        assert _classify_manifest_vendor("microsoft_dozen.json") is None


class TestSelectBestVendor:
    """``_select_best_vendor`` walks the hardcoded preference order."""

    def test_nvidia_wins_over_amd(self) -> None:
        from lilbee.providers.fleet.gpu_select import (
            PCIVendorID,
            _select_best_vendor,
        )

        assert _select_best_vendor({PCIVendorID.NVIDIA, PCIVendorID.AMD}) is PCIVendorID.NVIDIA

    def test_amd_wins_over_intel(self) -> None:
        """AMD discrete + Intel iGPU laptops: keep the discrete card."""
        from lilbee.providers.fleet.gpu_select import (
            PCIVendorID,
            _select_best_vendor,
        )

        assert _select_best_vendor({PCIVendorID.AMD, PCIVendorID.INTEL}) is PCIVendorID.AMD

    def test_returns_none_on_empty_set(self) -> None:
        from lilbee.providers.fleet.gpu_select import _select_best_vendor

        assert _select_best_vendor(set()) is None


class TestVulkanVendorsPresent:
    """``_vulkan_vendors_present`` walks manifest paths, never the Vulkan loader."""

    def test_collects_vendors_from_windows_paths(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Windows-style backslash paths classify by filename correctly."""
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import PCIVendorID

        manifests = [
            r"C:\Windows\System32\nv-vk64.json",
            r"C:\Windows\System32\DriverStore\FileRepository\amdvlk64.inf_amd64_abc\amdvlk64.json",
        ]
        monkeypatch.setattr(
            gpu_select,
            "iter_vulkan_manifest_paths",
            lambda: iter(manifests),
        )
        assert gpu_select._vulkan_vendors_present() == {
            PCIVendorID.NVIDIA,
            PCIVendorID.AMD,
        }

    def test_collects_vendors_from_linux_paths(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """POSIX-style forward-slash paths classify by filename correctly.

        Mesa RADV ships ``radeon_icd.x86_64.json`` (matches ``radeon*``),
        NVIDIA proprietary ships ``nvidia_icd.json`` (matches ``nv*``).
        """
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import PCIVendorID

        manifests = [
            "/usr/share/vulkan/icd.d/radeon_icd.x86_64.json",
            "/usr/share/vulkan/icd.d/nvidia_icd.json",
            "/usr/share/vulkan/icd.d/intel_icd.x86_64.json",
        ]
        monkeypatch.setattr(
            gpu_select,
            "iter_vulkan_manifest_paths",
            lambda: iter(manifests),
        )
        assert gpu_select._vulkan_vendors_present() == {
            PCIVendorID.NVIDIA,
            PCIVendorID.AMD,
            PCIVendorID.INTEL,
        }

    def test_linux_amdvlk_manifest_classifies_as_amd(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Linux AMDVLK ships as ``amd_icd64.json`` (no leading ``amdvlk`` prefix)."""
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import PCIVendorID

        monkeypatch.setattr(
            gpu_select,
            "iter_vulkan_manifest_paths",
            lambda: iter(["/usr/share/vulkan/icd.d/amd_icd64.json"]),
        )
        assert gpu_select._vulkan_vendors_present() == {PCIVendorID.AMD}

    def test_drops_unknown_manifest_filenames(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """We can only disable manifests we have a glob for; unknown ones are dropped."""
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import PCIVendorID

        manifests = [
            r"C:\Windows\System32\nv-vk64.json",
            r"C:\Windows\System32\mesa_dzn.json",  # Microsoft compat pack, not a vendor we pin
            "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",  # llvmpipe software renderer
        ]
        monkeypatch.setattr(
            gpu_select,
            "iter_vulkan_manifest_paths",
            lambda: iter(manifests),
        )
        assert gpu_select._vulkan_vendors_present() == {PCIVendorID.NVIDIA}

    def test_returns_empty_set_when_no_manifests(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.providers.fleet import gpu_select

        monkeypatch.setattr(
            gpu_select,
            "iter_vulkan_manifest_paths",
            lambda: iter([]),
        )
        assert gpu_select._vulkan_vendors_present() == set()


class TestIterVulkanManifestPaths:
    """``iter_vulkan_manifest_paths`` dispatches to the platform-specific walker."""

    def test_darwin_yields_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """macOS uses Metal directly; the Vulkan loader is not on the path."""
        from lilbee.providers.fleet import vulkan_icd_discovery

        monkeypatch.setattr(vulkan_icd_discovery.sys, "platform", "darwin")
        assert list(vulkan_icd_discovery.iter_vulkan_manifest_paths()) == []

    def test_windows_dispatches_to_registry_walker(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.providers.fleet import vulkan_icd_discovery

        monkeypatch.setattr(vulkan_icd_discovery.sys, "platform", "win32")
        monkeypatch.setattr(
            vulkan_icd_discovery,
            "_iter_windows_vulkan_manifest_paths",
            lambda: iter([r"C:\Windows\System32\nv-vk64.json"]),
        )
        monkeypatch.setattr(
            vulkan_icd_discovery,
            "_iter_linux_vulkan_manifest_paths",
            lambda: iter(["/should-not-be-called"]),
        )
        assert list(vulkan_icd_discovery.iter_vulkan_manifest_paths()) == [
            r"C:\Windows\System32\nv-vk64.json"
        ]

    def test_linux_dispatches_to_xdg_walker(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.providers.fleet import vulkan_icd_discovery

        monkeypatch.setattr(vulkan_icd_discovery.sys, "platform", "linux")
        monkeypatch.setattr(
            vulkan_icd_discovery,
            "_iter_windows_vulkan_manifest_paths",
            lambda: iter(["should-not-be-called"]),
        )
        monkeypatch.setattr(
            vulkan_icd_discovery,
            "_iter_linux_vulkan_manifest_paths",
            lambda: iter(["/usr/share/vulkan/icd.d/radeon_icd.x86_64.json"]),
        )
        assert list(vulkan_icd_discovery.iter_vulkan_manifest_paths()) == [
            "/usr/share/vulkan/icd.d/radeon_icd.x86_64.json"
        ]


class TestIterWindowsVulkanManifestPaths:
    """``_iter_windows_vulkan_manifest_paths`` combines every Khronos-documented registry path."""

    def test_combines_khronos_and_pnp_sources(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The iterator must surface manifests from BOTH the legacy key and the PnP class walk.

        A regression here would silently miss either AMD adapters (live in
        the PnP path) or Microsoft software ICDs (live under
        ``Khronos\\Vulkan\\Drivers``).
        """
        from lilbee.providers.fleet import vulkan_icd_discovery

        winreg_stub = mock.MagicMock(name="winreg")
        monkeypatch.setitem(sys.modules, "winreg", winreg_stub)
        monkeypatch.setattr(
            vulkan_icd_discovery,
            "_iter_khronos_software_manifests",
            lambda _wr: iter([r"C:\soft\nv-vk64.json"]),
        )

        pnp_calls: list[str] = []

        def _fake_pnp(_wr: object, guid: str) -> object:
            pnp_calls.append(guid)
            return iter([rf"C:\pnp\{guid[:8]}\amdvlk64.json"])

        monkeypatch.setattr(vulkan_icd_discovery, "_iter_pnp_class_manifests", _fake_pnp)

        result = list(vulkan_icd_discovery._iter_windows_vulkan_manifest_paths())
        assert r"C:\soft\nv-vk64.json" in result
        assert any("amdvlk64.json" in path for path in result)
        # Both PnP class GUIDs (display adapter + software component) must be walked.
        assert vulkan_icd_discovery.PNP_DISPLAY_ADAPTER_CLASS_GUID in pnp_calls
        assert vulkan_icd_discovery._PNP_SOFTWARE_COMPONENT_CLASS_GUID in pnp_calls


class TestIterLinuxVulkanManifestPaths:
    """``_iter_linux_vulkan_manifest_paths`` walks the XDG ICD directory hierarchy.

    Tests monkeypatch ``_linux_vulkan_icd_directories`` directly so they run
    on any OS; the XDG env-var parsing in ``_xdg_dirs`` is covered separately
    by :class:`TestXdgDirs` with strings that don't collide with Windows
    drive-letter colons.
    """

    def test_yields_json_files_from_real_directory(self, tmp_path: Path) -> None:
        """Globs ``*.json`` in each yielded directory, skips non-json names."""
        from lilbee.providers.fleet import vulkan_icd_discovery

        icd_dir = tmp_path / "icd.d"
        icd_dir.mkdir()
        (icd_dir / "nvidia_icd.json").write_text("{}")
        (icd_dir / "radeon_icd.x86_64.json").write_text("{}")
        (icd_dir / "not_an_icd.txt").write_text("ignored")

        with mock.patch.object(
            vulkan_icd_discovery, "_linux_vulkan_icd_directories", lambda: iter([icd_dir])
        ):
            result = sorted(vulkan_icd_discovery._iter_linux_vulkan_manifest_paths())

        filenames = [os.path.basename(p) for p in result]
        assert "nvidia_icd.json" in filenames
        assert "radeon_icd.x86_64.json" in filenames
        assert "not_an_icd.txt" not in filenames

    def test_duplicate_directories_are_deduped(self, tmp_path: Path) -> None:
        """A directory yielded twice must not produce duplicate manifest paths."""
        from lilbee.providers.fleet import vulkan_icd_discovery

        icd_dir = tmp_path / "icd.d"
        icd_dir.mkdir()
        (icd_dir / "intel_icd.x86_64.json").write_text("{}")

        with mock.patch.object(
            vulkan_icd_discovery,
            "_linux_vulkan_icd_directories",
            lambda: iter([icd_dir, icd_dir]),
        ):
            result = list(vulkan_icd_discovery._iter_linux_vulkan_manifest_paths())
        intel_hits = [p for p in result if p.endswith("intel_icd.x86_64.json")]
        assert len(intel_hits) == 1

    def test_missing_directories_are_silently_skipped(self, tmp_path: Path) -> None:
        """A nonexistent directory doesn't raise; the walk continues."""
        from lilbee.providers.fleet import vulkan_icd_discovery

        with mock.patch.object(
            vulkan_icd_discovery,
            "_linux_vulkan_icd_directories",
            lambda: iter([tmp_path / "does_not_exist"]),
        ):
            assert list(vulkan_icd_discovery._iter_linux_vulkan_manifest_paths()) == []

    def test_directory_with_dot_json_suffix_is_filtered_out(self, tmp_path: Path) -> None:
        """``foo.json`` directories match the glob but ``is_file`` rejects them."""
        from lilbee.providers.fleet import vulkan_icd_discovery

        icd_dir = tmp_path / "icd.d"
        icd_dir.mkdir()
        (icd_dir / "nvidia_icd.json").write_text("{}")
        (icd_dir / "stray_dir.json").mkdir()

        with mock.patch.object(
            vulkan_icd_discovery, "_linux_vulkan_icd_directories", lambda: iter([icd_dir])
        ):
            result = list(vulkan_icd_discovery._iter_linux_vulkan_manifest_paths())
        assert any(p.endswith("nvidia_icd.json") for p in result)
        assert not any(p.endswith("stray_dir.json") for p in result)

    def test_unreadable_directory_does_not_abort_walk(self, tmp_path: Path) -> None:
        """``Path.glob`` raising OSError logs and continues to the next directory."""
        from lilbee.providers.fleet import vulkan_icd_discovery

        readable = tmp_path / "ok"
        readable.mkdir()
        (readable / "nvidia_icd.json").write_text("{}")
        unreadable = tmp_path / "bad"
        unreadable.mkdir()

        real_glob = Path.glob

        def _fake_glob(self: Path, pattern: str, **kwargs: Any) -> object:
            if self == unreadable:
                raise OSError("simulated EACCES")
            return real_glob(self, pattern, **kwargs)

        with (
            mock.patch.object(Path, "glob", _fake_glob),
            mock.patch.object(
                vulkan_icd_discovery,
                "_linux_vulkan_icd_directories",
                lambda: iter([unreadable, readable]),
            ),
        ):
            result = list(vulkan_icd_discovery._iter_linux_vulkan_manifest_paths())
        assert any(p.endswith("nvidia_icd.json") for p in result)

    def test_unexpandable_path_does_not_abort_walk(self, tmp_path: Path) -> None:
        """``Path.expanduser`` raising ``RuntimeError`` (HOME unset) skips and continues."""
        from lilbee.providers.fleet import vulkan_icd_discovery

        good_dir = tmp_path / "ok"
        good_dir.mkdir()
        (good_dir / "nvidia_icd.json").write_text("{}")
        bad_path = Path("~/flatpak/vulkan/icd.d")

        real_expanduser = Path.expanduser

        def _fake_expanduser(self: Path) -> Path:
            if self == bad_path:
                raise RuntimeError("HOME not set")
            return real_expanduser(self)

        with (
            mock.patch.object(Path, "expanduser", _fake_expanduser),
            mock.patch.object(
                vulkan_icd_discovery,
                "_linux_vulkan_icd_directories",
                lambda: iter([bad_path, good_dir]),
            ),
        ):
            result = list(vulkan_icd_discovery._iter_linux_vulkan_manifest_paths())
        assert any(p.endswith("nvidia_icd.json") for p in result)


class TestLinuxVulkanIcdDirectories:
    """``_linux_vulkan_icd_directories`` aggregates XDG + fixed-etc + Flatpak paths.

    Comparisons go through ``PurePosixPath`` so the test runs portably on
    Windows CI without taking a dependency on ``os.sep``.
    """

    def test_yields_expected_canonical_paths(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """All XDG_* vars unset -> spec defaults plus fixed /etc and Flatpak trees."""
        from pathlib import PurePosixPath

        from lilbee.providers.fleet import vulkan_icd_discovery

        for var in ("XDG_CONFIG_HOME", "XDG_CONFIG_DIRS", "XDG_DATA_HOME", "XDG_DATA_DIRS"):
            monkeypatch.delenv(var, raising=False)
        out = [
            PurePosixPath(str(p).replace("\\", "/"))
            for p in vulkan_icd_discovery._linux_vulkan_icd_directories()
        ]
        flat = [str(p) for p in out]
        # XDG_CONFIG_HOME / XDG_DATA_HOME defaults expand ``~``.
        assert any(p.endswith(".config/vulkan/icd.d") for p in flat)
        assert any(p.endswith(".local/share/vulkan/icd.d") for p in flat)
        # XDG_CONFIG_DIRS default.
        assert any(p.endswith("etc/xdg/vulkan/icd.d") for p in flat)
        # SYSCONFDIR / EXTRASYSCONFDIR build-time constants.
        assert "/usr/local/etc/vulkan/icd.d" in flat
        assert "/etc/vulkan/icd.d" in flat
        # XDG_DATA_DIRS default: /usr/local/share + /usr/share.
        assert "/usr/local/share/vulkan/icd.d" in flat
        assert "/usr/share/vulkan/icd.d" in flat
        # Flatpak export trees (user + system).
        assert any("flatpak/exports/share/vulkan/icd.d" in p for p in flat)


class TestXdgDirs:
    """``_xdg_dirs`` parses colon-separated XDG path lists.

    Inputs use absolute POSIX values rather than ``tmp_path`` directories so
    the parser test is portable to Windows (where a ``tmp_path`` would
    contain a drive-letter colon and confuse the split).
    """

    def test_uses_default_when_env_var_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.providers.fleet import vulkan_icd_discovery

        monkeypatch.delenv("X_UNSET_TEST", raising=False)
        out = list(vulkan_icd_discovery._xdg_dirs("X_UNSET_TEST", "/default", "sub"))
        assert out == [Path("/default") / "sub"]

    def test_tilde_default_is_kept(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The ``~`` default is expanded later, so the absolute check must not drop it."""
        from lilbee.providers.fleet import vulkan_icd_discovery

        monkeypatch.delenv("X_UNSET_TEST", raising=False)
        out = list(vulkan_icd_discovery._xdg_dirs("X_UNSET_TEST", "~/.config", "sub"))
        assert out == [Path("~/.config") / "sub"]

    def test_splits_colon_delimited_list(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.providers.fleet import vulkan_icd_discovery

        monkeypatch.setenv("X_LIST_TEST", "/share:/opt")
        out = list(vulkan_icd_discovery._xdg_dirs("X_LIST_TEST", "/default", "sub"))
        assert out == [Path("/share") / "sub", Path("/opt") / "sub"]

    def test_empty_components_are_dropped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``"a::b"`` and trailing colons must not yield ``Path("")``.

        Vulkan-Loader v1.4.369, loader/loader.c lines 2765-2773 (copy_data_file_info)
        skips empty components:
        ``while (cur_path[start] == PATH_SEPARATOR ...)`` then ``if (s) {``.
        """
        from lilbee.providers.fleet import vulkan_icd_discovery

        monkeypatch.setenv("X_EXTRA_COLON_TEST", "::/share:")
        out = list(vulkan_icd_discovery._xdg_dirs("X_EXTRA_COLON_TEST", "/default", "sub"))
        assert out == [Path("/share") / "sub"]

    def test_only_empty_components_search_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.providers.fleet import vulkan_icd_discovery

        monkeypatch.setenv("X_EMPTY_ONLY_TEST", "::")
        assert list(vulkan_icd_discovery._xdg_dirs("X_EMPTY_ONLY_TEST", "/default", "sub")) == []

    @pytest.mark.parametrize(
        ("value", "kept"),
        [
            ("/abs1:rel:/abs2", ["/abs1", "/abs2"]),
            ("/abs:  rel  ", ["/abs"]),
            ("./rel:/abs", ["/abs"]),
            ("~/x:/abs", ["/abs"]),
        ],
    )
    def test_relative_components_are_dropped(
        self, monkeypatch: pytest.MonkeyPatch, value: str, kept: list[str]
    ) -> None:
        """The XDG basedir spec ignores a relative path; a literal ``~/x`` is relative."""
        from lilbee.providers.fleet import vulkan_icd_discovery

        monkeypatch.setenv("X_REL_TEST", value)
        out = list(vulkan_icd_discovery._xdg_dirs("X_REL_TEST", "/default", "sub"))
        assert out == [Path(part) / "sub" for part in kept]

    def test_absolute_components_keep_order_around_a_relative_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.providers.fleet import vulkan_icd_discovery

        monkeypatch.setenv("X_ORDER_TEST", "/b:rel:/a")
        out = list(vulkan_icd_discovery._xdg_dirs("X_ORDER_TEST", "/default", "sub"))
        assert out == [Path("/b") / "sub", Path("/a") / "sub"]

    @pytest.mark.parametrize("value", ["rel:other", "rel", "~/x"])
    def test_all_relative_value_uses_the_default_list(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        from lilbee.providers.fleet import vulkan_icd_discovery

        monkeypatch.setenv("X_ALL_REL_TEST", value)
        out = list(vulkan_icd_discovery._xdg_dirs("X_ALL_REL_TEST", "/d1:/d2", "sub"))
        assert out == [Path("/d1") / "sub", Path("/d2") / "sub"]

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="the XDG list grammar is POSIX: a drive colon in a Windows path splits the value",
    )
    def test_relative_xdg_dir_is_not_scanned_by_discovery(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A manifest under a relative XDG_DATA_DIRS entry is not discovered."""
        from lilbee.providers.fleet import vulkan_icd_discovery

        manifest_dir = tmp_path / "rel" / "vulkan" / "icd.d"
        manifest_dir.mkdir(parents=True)
        manifest = manifest_dir / "probe_icd.json"
        manifest.write_text("{}", encoding="utf-8")
        monkeypatch.setattr(vulkan_icd_discovery.sys, "platform", "linux")
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        for var in ("XDG_CONFIG_HOME", "XDG_CONFIG_DIRS", "XDG_DATA_HOME"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.chdir(tmp_path)

        monkeypatch.setenv("XDG_DATA_DIRS", str(tmp_path / "rel"))
        assert str(manifest) in list(vulkan_icd_discovery.iter_vulkan_manifest_paths())

        monkeypatch.setenv("XDG_DATA_DIRS", "rel")
        assert str(manifest) not in list(vulkan_icd_discovery.iter_vulkan_manifest_paths())


class TestIterKhronosSoftwareManifests:
    """``_iter_khronos_software_manifests`` honours the Khronos REG_DWORD = 0 enabled flag."""

    def test_yields_only_enabled_entries(self) -> None:
        from lilbee.providers.fleet import vulkan_icd_discovery

        winreg = mock.MagicMock(name="winreg")
        winreg.HKEY_LOCAL_MACHINE = 0  # any sentinel; OpenKey is mocked
        winreg.OpenKey.return_value = mock.MagicMock(name="hkey")

        values_by_key: dict[str, list[tuple[str, int, int]]] = {
            r"SOFTWARE\Khronos\Vulkan\Drivers": [
                (r"C:\nv-vk64.json", 0, 4),  # enabled
                (r"C:\disabled.json", 1, 4),  # explicitly disabled
            ],
            r"SOFTWARE\WOW6432Node\Khronos\Vulkan\Drivers": [
                (r"C:\amdvlk32.json", 0, 4),
            ],
        }

        opened_keys: list[str] = []

        def _open(_root: int, sub_path: str) -> mock.MagicMock:
            opened_keys.append(sub_path)
            return mock.MagicMock(name=f"hkey:{sub_path}")

        winreg.OpenKey.side_effect = _open

        def _enum_value(key: mock.MagicMock, i: int) -> tuple[str, int, int]:
            sub_path = opened_keys[-1]
            entries = values_by_key.get(sub_path, [])
            if i >= len(entries):
                raise OSError("end of values")
            return entries[i]

        winreg.EnumValue.side_effect = _enum_value

        result = list(vulkan_icd_discovery._iter_khronos_software_manifests(winreg))
        assert r"C:\nv-vk64.json" in result
        assert r"C:\amdvlk32.json" in result
        assert r"C:\disabled.json" not in result

    def test_missing_key_is_skipped(self) -> None:
        from lilbee.providers.fleet import vulkan_icd_discovery

        winreg = mock.MagicMock(name="winreg")
        winreg.HKEY_LOCAL_MACHINE = 0
        winreg.OpenKey.side_effect = OSError("key not present")

        assert list(vulkan_icd_discovery._iter_khronos_software_manifests(winreg)) == []


class TestKhronosDriverKeyHive:
    """The loader reads the Khronos driver keys from HKLM only."""

    def test_hkcu_khronos_driver_key_is_not_read(self) -> None:
        """The loader skips the HKCU hive for driver manifests (loader_windows.c)."""
        from lilbee.providers.fleet import vulkan_icd_discovery

        winreg = mock.MagicMock(name="winreg")
        winreg.HKEY_LOCAL_MACHINE = 1
        winreg.HKEY_CURRENT_USER = 2
        roots: list[int] = []

        def _open(root: int, _sub_path: str) -> mock.MagicMock:
            roots.append(root)
            raise OSError("key not present")

        winreg.OpenKey.side_effect = _open
        assert list(vulkan_icd_discovery._iter_khronos_software_manifests(winreg)) == []
        assert roots == [1, 1]


class TestIterPnpClassManifests:
    """``_iter_pnp_class_manifests`` reads VulkanDriverName{,Wow} off PnP adapter keys."""

    def test_yields_strings_and_multi_sz_lists(self) -> None:
        from lilbee.providers.fleet import vulkan_icd_discovery

        winreg = mock.MagicMock(name="winreg")
        winreg.HKEY_LOCAL_MACHINE = 0
        class_root = mock.MagicMock(name="class_root")
        subkey0 = mock.MagicMock(name="0000")
        subkey1 = mock.MagicMock(name="0001")

        winreg.OpenKey.side_effect = [class_root, subkey0, subkey1]
        winreg.EnumKey.side_effect = ["0000", "0001", OSError("end")]

        def _query(key: mock.MagicMock, name: str) -> tuple[object, int]:
            if key is subkey0 and name == "VulkanDriverName":
                return (r"C:\nv-vk64.json", 1)
            if key is subkey1 and name == "VulkanDriverName":
                # REG_MULTI_SZ surfaces as list[str]
                return (
                    [r"C:\amdvlk64.json", "", r"C:\amdvlk32.json"],
                    7,
                )
            raise OSError("missing value")

        winreg.QueryValueEx.side_effect = _query

        result = list(
            vulkan_icd_discovery._iter_pnp_class_manifests(
                winreg, vulkan_icd_discovery.PNP_DISPLAY_ADAPTER_CLASS_GUID
            )
        )
        assert r"C:\nv-vk64.json" in result
        assert r"C:\amdvlk64.json" in result
        assert r"C:\amdvlk32.json" in result
        # Empty strings in REG_MULTI_SZ are filtered out.
        assert "" not in result

    def test_missing_root_returns_nothing(self) -> None:
        from lilbee.providers.fleet import vulkan_icd_discovery

        winreg = mock.MagicMock(name="winreg")
        winreg.HKEY_LOCAL_MACHINE = 0
        winreg.OpenKey.side_effect = OSError("class GUID has no key")

        assert (
            list(
                vulkan_icd_discovery._iter_pnp_class_manifests(
                    winreg, vulkan_icd_discovery.PNP_DISPLAY_ADAPTER_CLASS_GUID
                )
            )
            == []
        )

    def test_unopenable_subkey_is_skipped(self) -> None:
        """A subkey that EnumKey returned but OpenKey fails on must not abort the walk."""
        from lilbee.providers.fleet import vulkan_icd_discovery

        winreg = mock.MagicMock(name="winreg")
        winreg.HKEY_LOCAL_MACHINE = 0
        class_root = mock.MagicMock(name="class_root")
        subkey1 = mock.MagicMock(name="0001")

        # First OpenKey opens the class root, second opens 0000 (fails),
        # third opens 0001 (succeeds).
        winreg.OpenKey.side_effect = [class_root, OSError("locked"), subkey1]
        winreg.EnumKey.side_effect = ["0000", "0001", OSError("end")]

        def _query(_k: object, name: str) -> tuple[str, int]:
            if name == "VulkanDriverName":
                return (r"C:\nv-vk64.json", 1)
            raise OSError("no Wow value")

        winreg.QueryValueEx.side_effect = _query

        result = list(
            vulkan_icd_discovery._iter_pnp_class_manifests(
                winreg, vulkan_icd_discovery.PNP_DISPLAY_ADAPTER_CLASS_GUID
            )
        )
        assert result == [r"C:\nv-vk64.json"]


class TestDisableConflictingVulkanIcds:
    """``disable_conflicting_vulkan_icds`` picks the preferred vendor on dual-vendor Windows.

    Detection is registry-only: no Vulkan call runs while the disable env var
    is still unset, so the buggy vendor's ICD never gets pre-loaded into
    the process before we ask the loader to skip it.

    Tests that don't name the host's GPUs leave ``installed_gpu_vendor_ids`` empty
    (the "device tree says nothing" case) so the choice falls to the manifests.
    """

    @pytest.fixture(autouse=True)
    def _no_hardware_signal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.providers.fleet import gpu_select

        monkeypatch.setattr(gpu_select, "installed_gpu_vendor_ids", frozenset)

    def test_keeps_the_only_vendor_whose_gpu_is_installed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mesa ships radeon_icd on an Intel-only laptop; Intel must survive.

        The Flatpak freedesktop runtime carries every Mesa driver, so the manifests
        alone read as AMD + Intel. Disabling Intel there leaves the host with no
        working ICD at all and the engine reports zero GPUs.
        """
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import PCIVendorID

        monkeypatch.setattr(gpu_select.sys, "platform", "linux")
        monkeypatch.setattr(gpu_select.os, "environ", {})
        monkeypatch.setattr(
            gpu_select,
            "_vulkan_vendors_present",
            lambda: {PCIVendorID.AMD, PCIVendorID.INTEL},
        )
        monkeypatch.setattr(
            gpu_select, "installed_gpu_vendor_ids", lambda: frozenset({PCIVendorID.INTEL})
        )

        result = gpu_select.disable_conflicting_vulkan_icds()
        assert result is not None
        assert "radeon*" in result
        assert "intel*" not in result
        assert "igvk*" not in result

    def test_preference_order_applies_among_installed_gpus(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With NVIDIA and Intel both really present, NVIDIA still wins."""
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import PCIVendorID

        monkeypatch.setattr(gpu_select.sys, "platform", "linux")
        monkeypatch.setattr(gpu_select.os, "environ", {})
        monkeypatch.setattr(
            gpu_select,
            "_vulkan_vendors_present",
            lambda: {PCIVendorID.NVIDIA, PCIVendorID.INTEL},
        )
        monkeypatch.setattr(
            gpu_select,
            "installed_gpu_vendor_ids",
            lambda: frozenset({PCIVendorID.NVIDIA, PCIVendorID.INTEL}),
        )

        result = gpu_select.disable_conflicting_vulkan_icds()
        assert result is not None
        assert "intel*" in result
        assert "nv*" not in result

    def test_pins_nvidia_when_amd_also_installed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """NVIDIA + AMD installed on Windows -> disable AMD ICD globs, keep NVIDIA."""
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import PCIVendorID

        monkeypatch.setattr(gpu_select.sys, "platform", "win32")
        monkeypatch.setattr(gpu_select.os, "environ", {})
        monkeypatch.setattr(
            gpu_select,
            "_vulkan_vendors_present",
            lambda: {PCIVendorID.NVIDIA, PCIVendorID.AMD},
        )
        # The manifests prove a driver, not a card; the conflict needs both.
        monkeypatch.setattr(
            gpu_select,
            "installed_gpu_vendor_ids",
            lambda: frozenset(int(v) for v in {PCIVendorID.NVIDIA, PCIVendorID.AMD}),
        )
        result = gpu_select.disable_conflicting_vulkan_icds()
        assert result is not None
        assert "amdvlk*" in result
        assert "radeon*" in result
        # NVIDIA's own ICD must NOT be disabled -- it's the one we're keeping.
        assert "nv*" not in result

    def test_pins_amd_when_intel_also_installed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """AMD-discrete + Intel-iGPU laptops keep AMD; the documented crash is AMD vs NVIDIA."""
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import PCIVendorID

        monkeypatch.setattr(gpu_select.sys, "platform", "win32")
        monkeypatch.setattr(gpu_select.os, "environ", {})
        monkeypatch.setattr(
            gpu_select,
            "_vulkan_vendors_present",
            lambda: {PCIVendorID.AMD, PCIVendorID.INTEL},
        )
        # The manifests prove a driver, not a card; the conflict needs both.
        monkeypatch.setattr(
            gpu_select,
            "installed_gpu_vendor_ids",
            lambda: frozenset(int(v) for v in {PCIVendorID.AMD, PCIVendorID.INTEL}),
        )
        result = gpu_select.disable_conflicting_vulkan_icds()
        assert result is not None
        assert "intel*" in result
        assert "igvk*" in result
        # AMD's own ICD must NOT be disabled -- it's the discrete card.
        assert "amdvlk*" not in result

    def test_pins_nvidia_when_all_three_vendors_installed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Triple-vendor host: NVIDIA wins per ``_PREFERRED_VENDOR_ORDER``."""
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import PCIVendorID

        monkeypatch.setattr(gpu_select.sys, "platform", "win32")
        monkeypatch.setattr(gpu_select.os, "environ", {})
        monkeypatch.setattr(
            gpu_select,
            "_vulkan_vendors_present",
            lambda: {PCIVendorID.NVIDIA, PCIVendorID.AMD, PCIVendorID.INTEL},
        )
        # The manifests prove a driver, not a card; the conflict needs both.
        monkeypatch.setattr(
            gpu_select,
            "installed_gpu_vendor_ids",
            lambda: frozenset(
                int(v) for v in {PCIVendorID.NVIDIA, PCIVendorID.AMD, PCIVendorID.INTEL}
            ),
        )
        result = gpu_select.disable_conflicting_vulkan_icds()
        assert result is not None
        assert "amdvlk*" in result
        assert "intel*" in result
        assert "nv*" not in result

    def test_returns_none_on_darwin(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """macOS uses Metal directly; the Vulkan loader is not on the path."""
        from lilbee.providers.fleet import gpu_select

        monkeypatch.setattr(gpu_select.sys, "platform", "darwin")
        assert gpu_select.disable_conflicting_vulkan_icds() is None

    def test_active_on_linux(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Linux gets the same dual-vendor pin (Steam overlay + AMDVLK/RADV are documented)."""
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import PCIVendorID

        monkeypatch.setattr(gpu_select.sys, "platform", "linux")
        monkeypatch.setattr(gpu_select.os, "environ", {})
        monkeypatch.setattr(
            gpu_select,
            "_vulkan_vendors_present",
            lambda: {PCIVendorID.NVIDIA, PCIVendorID.AMD},
        )
        # The manifests prove a driver, not a card; the conflict needs both.
        monkeypatch.setattr(
            gpu_select,
            "installed_gpu_vendor_ids",
            lambda: frozenset(int(v) for v in {PCIVendorID.NVIDIA, PCIVendorID.AMD}),
        )
        result = gpu_select.disable_conflicting_vulkan_icds()
        assert result is not None
        # Same preference order applies: keep NVIDIA, disable AMD globs.
        assert "amdvlk*" in result
        assert "amd_icd*" in result  # Linux AMDVLK manifest filename
        assert "radeon*" in result  # Mesa RADV
        assert "nv*" not in result

    def test_returns_none_when_only_one_vendor_installed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Single-vendor systems aren't at risk; no pin needed."""
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import PCIVendorID

        monkeypatch.setattr(gpu_select.sys, "platform", "win32")
        monkeypatch.setattr(gpu_select.os, "environ", {})
        monkeypatch.setattr(
            gpu_select,
            "_vulkan_vendors_present",
            lambda: {PCIVendorID.NVIDIA},
        )
        assert gpu_select.disable_conflicting_vulkan_icds() is None

    def test_returns_none_when_no_vendors_installed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No matching manifests in the registry -> no pin (e.g. no Vulkan installed)."""
        from lilbee.providers.fleet import gpu_select

        monkeypatch.setattr(gpu_select.sys, "platform", "win32")
        monkeypatch.setattr(gpu_select.os, "environ", {})
        monkeypatch.setattr(gpu_select, "_vulkan_vendors_present", set)
        assert gpu_select.disable_conflicting_vulkan_icds() is None

    def test_user_override_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """If the user set any Vulkan ICD-selection env var, we don't override it."""
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import PCIVendorID

        monkeypatch.setattr(gpu_select.sys, "platform", "win32")
        monkeypatch.setattr(
            gpu_select,
            "_vulkan_vendors_present",
            lambda: {PCIVendorID.NVIDIA, PCIVendorID.AMD},
        )
        # The manifests prove a driver, not a card; the conflict needs both.
        monkeypatch.setattr(
            gpu_select,
            "installed_gpu_vendor_ids",
            lambda: frozenset(int(v) for v in {PCIVendorID.NVIDIA, PCIVendorID.AMD}),
        )
        # Source the override-var list from the enum so the test moves in
        # lockstep with the production set (e.g., when a new loader env var
        # joins the spec).
        for env_var in gpu_select.VulkanIcdEnvVar:
            monkeypatch.setattr(gpu_select.os, "environ", {env_var.value: "user-set"})
            assert gpu_select.disable_conflicting_vulkan_icds() is None

    def test_cfg_gpu_devices_pin_defers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When the user has set ``cfg.gpu_devices``, we leave vendor selection alone.

        The lilbee-level GPU pin is a deliberate user choice. Forcing a
        vendor disable on top would be surprising: the dual-vendor mitigation
        is for the case where lilbee picks the GPU; if the user has picked,
        defer to them. Without this defer an AMD-discrete + NVIDIA host
        where the user pinned device 0 (their AMD card) would silently
        get its AMD ICD disabled by the NVIDIA-first preference.
        """
        from lilbee.core.config import cfg
        from lilbee.providers.fleet import gpu_select
        from lilbee.providers.fleet.gpu_select import PCIVendorID

        monkeypatch.setattr(gpu_select.sys, "platform", "win32")
        monkeypatch.setattr(gpu_select.os, "environ", {})
        monkeypatch.setattr(
            gpu_select,
            "_vulkan_vendors_present",
            lambda: {PCIVendorID.NVIDIA, PCIVendorID.AMD},
        )
        # The manifests prove a driver, not a card; the conflict needs both.
        monkeypatch.setattr(
            gpu_select,
            "installed_gpu_vendor_ids",
            lambda: frozenset(int(v) for v in {PCIVendorID.NVIDIA, PCIVendorID.AMD}),
        )
        monkeypatch.setattr(cfg, "gpu_devices", "1")
        assert gpu_select.disable_conflicting_vulkan_icds() is None


# ---------------------------------------------------------------------------
# LLMOptions / filter_options
# ---------------------------------------------------------------------------


class TestLLMOptions:
    def test_to_dict_omits_none(self) -> None:
        from lilbee.providers.base import LLMOptions

        opts = LLMOptions(temperature=0.7, top_p=None)
        result = opts.to_dict()
        assert result == {"temperature": 0.7}
        assert "top_p" not in result

    def test_to_dict_all_set(self) -> None:
        from lilbee.providers.base import LLMOptions

        opts = LLMOptions(temperature=0.5, seed=42)
        result = opts.to_dict()
        assert result["temperature"] == 0.5
        assert result["seed"] == 42

    def test_response_format_survives_the_allowlist(self) -> None:
        """The allowlist drops unknown keys silently, so a structured-output
        request that is not a declared field never reaches the provider and the
        caller is left parsing prose while believing it asked for JSON."""
        from lilbee.providers.base import filter_options, normalize_generation_options

        opts = {"num_predict": 64, "response_format": {"type": "json_object"}}
        assert filter_options(opts)["response_format"] == {"type": "json_object"}
        assert normalize_generation_options(opts)["response_format"] == {"type": "json_object"}

    def test_credentials_are_still_rejected(self) -> None:
        """Widening the allowlist must not widen it to sensitive parameters."""
        from lilbee.providers.base import filter_options

        assert filter_options({"api_key": "secret", "api_base": "http://x", "seed": 1}) == {
            "seed": 1
        }


class TestFilterOptions:
    def test_a_request_min_p_is_kept(self) -> None:
        from lilbee.providers.base import filter_options

        assert filter_options({"min_p": 0.5}) == {"min_p": 0.5}

    def test_a_request_min_p_of_zero_is_kept(self) -> None:
        """Zero switches the min_p filter off; it is a value, not a missing one."""
        from lilbee.providers.base import filter_options

        assert filter_options({"min_p": 0.0}) == {"min_p": 0.0}

    def test_a_chosen_seed_keeps_its_type_and_a_user_seed_stays_plain(self) -> None:
        from lilbee.providers.base import ChosenSeed, filter_options

        assert isinstance(filter_options({"seed": ChosenSeed(42)})["seed"], ChosenSeed)
        assert not isinstance(filter_options({"seed": 42})["seed"], ChosenSeed)

    def test_filters_valid_options(self) -> None:
        from lilbee.providers.base import filter_options

        result = filter_options({"temperature": 0.8, "seed": 42})
        assert result == {"temperature": 0.8, "seed": 42}

    def test_strips_none_values(self) -> None:
        from lilbee.providers.base import filter_options

        result = filter_options({"temperature": 0.5})
        assert "top_p" not in result


class TestAuxOptions:
    def test_caps_tokens_and_turns_thinking_off(self) -> None:
        from lilbee.providers.base import aux_options

        assert aux_options(64) == {"num_predict": 64, "think": False}

    def test_extra_options_are_carried_through(self) -> None:
        from lilbee.providers.base import aux_options

        opts = aux_options(64, temperature=0, response_format={"type": "json_object"})
        assert opts["temperature"] == 0
        assert opts["response_format"] == {"type": "json_object"}
        assert opts["think"] is False

    def test_result_survives_the_provider_allowlist(self) -> None:
        """Options the allowlist drops never reach the provider, so the flag
        must be a declared LLMOptions field, not a silently discarded key."""
        from lilbee.providers.base import aux_options, filter_options

        assert filter_options(aux_options(64))["think"] is False


class TestTrainCtxFromMeta:
    """``train_ctx_from_meta`` is the single guard against ``context_length=0``.

    Every ctx resolver in ``engine_params`` (chat, embed/rerank, vision)
    routes through it; these tests cover the helper in isolation so an
    edge case can be added here without a full GGUF fixture.
    """

    @staticmethod
    def _path() -> Path:
        return Path("/tmp/test-model.gguf")

    def test_returns_metadata_value_when_positive(self) -> None:
        from lilbee.providers.gguf_meta import train_ctx_from_meta

        meta = {"context_length": "8192"}
        assert train_ctx_from_meta(meta, fallback=2048, model_path=self._path()) == 8192

    def test_returns_fallback_when_meta_is_none(self) -> None:
        from lilbee.providers.gguf_meta import train_ctx_from_meta

        assert train_ctx_from_meta(None, fallback=2048, model_path=self._path()) == 2048

    def test_returns_fallback_when_context_length_missing(self) -> None:
        from lilbee.providers.gguf_meta import train_ctx_from_meta

        assert train_ctx_from_meta({}, fallback=4096, model_path=self._path()) == 4096

    def test_clamps_zero_to_fallback(self) -> None:
        from lilbee.providers.gguf_meta import train_ctx_from_meta

        meta = {"context_length": "0"}
        assert train_ctx_from_meta(meta, fallback=2048, model_path=self._path()) == 2048

    def test_clamps_negative_to_fallback(self) -> None:
        from lilbee.providers.gguf_meta import train_ctx_from_meta

        meta = {"context_length": "-1"}
        assert train_ctx_from_meta(meta, fallback=2048, model_path=self._path()) == 2048

    def test_clamps_unparseable_to_fallback(self, caplog) -> None:
        from lilbee.providers.gguf_meta import train_ctx_from_meta

        meta = {"context_length": "garbage"}
        with caplog.at_level(logging.WARNING, logger="lilbee.providers.gguf_meta"):
            assert train_ctx_from_meta(meta, fallback=2048, model_path=self._path()) == 2048
        assert any("unparseable" in rec.message for rec in caplog.records)

    def test_each_loader_uses_its_own_fallback(self) -> None:
        """Embed / chat / vision picks reflect their respective task budgets."""
        from lilbee.providers.gguf_meta import train_ctx_from_meta

        zero = {"context_length": "0"}
        path = self._path()
        assert train_ctx_from_meta(zero, fallback=2048, model_path=path) == 2048  # embed
        assert train_ctx_from_meta(zero, fallback=8192, model_path=path) == 8192  # chat
        assert train_ctx_from_meta(zero, fallback=4096, model_path=path) == 4096  # vision


def _stub_gguf_parser(monkeypatch: pytest.MonkeyPatch, kv: dict[str, tuple[object, int]]) -> None:
    """Make gguf-parser answer with *kv*, a mapping of key to (value, GGUF value type).

    The engine's parser owns reading the bytes and is exercised against real
    files in the lane that installs it. What is checked here is the mapping from
    the parsed table onto lilbee's field names, so the table is supplied
    directly rather than round-tripped through a file.
    """
    import json as _json

    payload = {
        "header": {
            "metadataKV": [
                {"key": key, "valueType": vtype, "value": value}
                for key, (value, vtype) in kv.items()
            ]
        }
    }
    monkeypatch.setattr(
        "lilbee.providers.fleet.binary.resolve_gguf_parser",
        lambda: Path("/fake/gguf-parser"),
    )
    monkeypatch.setattr(
        "lilbee.providers.fleet.proc.run_bounded", lambda *a, **k: (_json.dumps(payload), 0)
    )


_GGUF_STRING = 8
_GGUF_UINT32 = 4
_GGUF_BOOL = 7


class TestReadGgufMetadata:
    def test_reads_all_fields(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """read_gguf_metadata returns the parsed header fields."""
        from lilbee.providers.gguf_meta import read_gguf_metadata

        _stub_gguf_parser(
            monkeypatch,
            {
                "general.architecture": ("llama", _GGUF_STRING),
                "llama.context_length": (4096, _GGUF_UINT32),
                "llama.embedding_length": (4096, _GGUF_UINT32),
                "tokenizer.chat_template": ("template", _GGUF_STRING),
                "general.file_type": (7, _GGUF_UINT32),
                "general.name": ("Test Model", _GGUF_STRING),
            },
        )
        (tmp_path / "model.gguf").write_bytes(b"GGUF")

        assert read_gguf_metadata(tmp_path / "model.gguf") == {
            "architecture": "llama",
            "context_length": "4096",
            "embedding_length": "4096",
            "chat_template": "template",
            "file_type": "7",
            "name": "Test Model",
        }

    def test_exposes_the_tokenizer_facts_of_the_rerank_pair_layout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The pair layout reads the tokenizer model, the special ids and the add flags."""
        from lilbee.providers.gguf_meta import read_gguf_metadata

        _stub_gguf_parser(
            monkeypatch,
            {
                "general.architecture": ("bert", _GGUF_STRING),
                "tokenizer.ggml.model": ("t5", _GGUF_STRING),
                "tokenizer.ggml.bos_token_id": (0, _GGUF_UINT32),
                "tokenizer.ggml.eos_token_id": (2, _GGUF_UINT32),
                "tokenizer.ggml.seperator_token_id": (2, _GGUF_UINT32),
                "tokenizer.ggml.add_bos_token": (True, _GGUF_BOOL),
                "tokenizer.ggml.add_eos_token": (True, _GGUF_BOOL),
                "tokenizer.ggml.add_sep_token": (False, _GGUF_BOOL),
            },
        )
        (tmp_path / "model.gguf").write_bytes(b"GGUF")

        assert read_gguf_metadata(tmp_path / "model.gguf") == {
            "architecture": "bert",
            "tokenizer_model": "t5",
            "bos_token_id": "0",
            "eos_token_id": "2",
            "sep_token_id": "2",
            "add_bos_token": "True",
            "add_eos_token": "True",
            "add_sep_token": "False",
        }

    def test_exposes_declared_pooling_type(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An embedder's <arch>.pooling_type is surfaced for the embed-pooling choice."""
        from lilbee.providers.gguf_meta import read_gguf_metadata

        _stub_gguf_parser(
            monkeypatch,
            {
                "general.architecture": ("qwen3", _GGUF_STRING),
                "qwen3.pooling_type": (3, _GGUF_UINT32),
            },
        )
        (tmp_path / "model.gguf").write_bytes(b"GGUF")

        assert read_gguf_metadata(tmp_path / "model.gguf") == {
            "architecture": "qwen3",
            "pooling_type": "3",
        }

    def test_returns_none_for_empty_metadata(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """read_gguf_metadata returns None when the header carries no fields."""
        from lilbee.providers.gguf_meta import read_gguf_metadata

        _stub_gguf_parser(monkeypatch, {})
        (tmp_path / "model.gguf").write_bytes(b"GGUF")
        assert read_gguf_metadata(tmp_path / "model.gguf") is None

    def test_returns_none_when_no_parser_is_installed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With no engine installed there is no reader, and no engine to load with either."""
        from lilbee.providers.gguf_meta import read_gguf_metadata

        def _no_parser() -> Path:
            raise RuntimeError("no engine installed")

        monkeypatch.setattr("lilbee.providers.fleet.binary.resolve_gguf_parser", _no_parser)
        (tmp_path / "model.gguf").write_bytes(b"GGUF")
        assert read_gguf_metadata(tmp_path / "model.gguf") is None

    def test_returns_none_when_the_parser_cannot_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A parser that will not spawn is the same case as not having one."""
        from lilbee.providers.gguf_meta import read_gguf_metadata

        def _boom(*_a: object, **_k: object) -> tuple[str, int]:
            raise OSError("cannot spawn")

        monkeypatch.setattr(
            "lilbee.providers.fleet.binary.resolve_gguf_parser",
            lambda: Path("/fake/gguf-parser"),
        )
        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", _boom)
        (tmp_path / "model.gguf").write_bytes(b"GGUF")
        assert read_gguf_metadata(tmp_path / "model.gguf") is None

    def test_returns_none_when_the_parser_rejects_the_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A non-zero exit is the engine's own reader refusing the file.

        Reported as no readable metadata rather than retried elsewhere: nothing
        else here would honour an answer the engine would not.
        """
        from lilbee.providers.gguf_meta import read_gguf_metadata

        monkeypatch.setattr(
            "lilbee.providers.fleet.binary.resolve_gguf_parser",
            lambda: Path("/fake/gguf-parser"),
        )
        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", lambda *a, **k: ("", 1))
        (tmp_path / "model.gguf").write_bytes(b"GGUF")
        assert read_gguf_metadata(tmp_path / "model.gguf") is None

    def test_returns_none_when_the_parser_output_is_unreadable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Output that is not the expected JSON shape yields no metadata."""
        from lilbee.providers.gguf_meta import read_gguf_metadata

        monkeypatch.setattr(
            "lilbee.providers.fleet.binary.resolve_gguf_parser",
            lambda: Path("/fake/gguf-parser"),
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.proc.run_bounded", lambda *a, **k: ("not json", 0)
        )
        (tmp_path / "model.gguf").write_bytes(b"GGUF")
        assert read_gguf_metadata(tmp_path / "model.gguf") is None

    def test_reads_a_path_that_cannot_be_stat_ed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A path with no stat is read uncached rather than raising.

        The cache key is (path, mtime, size); a file that vanished between the
        listing and the read has none, and the read must still answer.
        """
        from lilbee.providers.gguf_meta import read_gguf_metadata

        _stub_gguf_parser(monkeypatch, {"general.architecture": ("llama", _GGUF_STRING)})
        model = tmp_path / "gone.gguf"
        model.write_bytes(b"GGUF")
        real_stat = Path.stat

        def _stat(self: Path, *args: Any, **kwargs: Any) -> Any:
            if self == model:
                raise OSError("no stat")
            return real_stat(self, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", _stat)
        assert read_gguf_metadata(model) == {"architecture": "llama"}

    def test_caches_by_path_and_mtime(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A second read of the same file reuses the cache and never re-parses.

        Planning reads each model's metadata several times per build; the cache
        turns those repeats (each a parser subprocess) into one.
        """
        from lilbee.providers import gguf_meta

        _stub_gguf_parser(
            monkeypatch,
            {
                "general.architecture": ("llama", _GGUF_STRING),
                "llama.context_length": (4096, _GGUF_UINT32),
            },
        )
        path = tmp_path / "model.gguf"
        path.write_bytes(b"GGUF")
        gguf_meta._METADATA_CACHE.clear()
        with mock.patch.object(gguf_meta, "_kv_via_parser", wraps=gguf_meta._kv_via_parser) as spy:
            first = gguf_meta.read_gguf_metadata(path)
            second = gguf_meta.read_gguf_metadata(path)
        assert first == second == {"architecture": "llama", "context_length": "4096"}
        assert spy.call_count == 1  # parsed once; second call served from cache
        assert second is not first  # returns a copy so callers can't mutate the entry


class TestFindMmprojForModel:
    def test_directory_fallback(self, tmp_path: Path) -> None:
        """find_mmproj_for_model falls back to directory scan."""
        from lilbee.providers.gguf_meta import find_mmproj_for_model

        model_path = tmp_path / "model.gguf"
        model_path.touch()
        mmproj = tmp_path / "model-mmproj-fp16.gguf"
        mmproj.touch()

        assert find_mmproj_for_model(model_path) == mmproj

    @pytest.mark.parametrize("shard", [None, "a0"])
    def test_finds_projector_beside_blobs_flat_or_sharded(
        self, tmp_path: Path, shard: str | None
    ) -> None:
        """huggingface_hub 2.x shards blobs under blobs/<2 chars>/; snapshots/ stays reachable."""
        from lilbee.providers.gguf_meta import find_mmproj_for_model

        blobs = tmp_path / "blobs"
        blob_dir = blobs / shard if shard else blobs
        blob_dir.mkdir(parents=True)
        model_path = blob_dir / ("a" * 64)
        model_path.touch()
        snapshot = tmp_path / "snapshots" / "rev"
        snapshot.mkdir(parents=True)
        mmproj = snapshot / "mmproj-f16.gguf"
        mmproj.touch()

        assert find_mmproj_for_model(model_path) == mmproj

    def test_raises_when_not_found(self, tmp_path: Path) -> None:
        """find_mmproj_for_model raises ProviderError when no mmproj found."""
        from lilbee.providers.base import ProviderError
        from lilbee.providers.gguf_meta import find_mmproj_for_model

        model_path = tmp_path / "model.gguf"
        model_path.touch()

        with pytest.raises(ProviderError, match="No mmproj"):
            find_mmproj_for_model(model_path)

    def test_hf_cache_blob_walks_to_snapshots(self, tmp_path: Path) -> None:
        """HF cache resolves main GGUFs to blob paths; the mmproj lives next to the
        snapshot symlink, not in blobs/. find_mmproj_for_model must walk up to the
        sibling snapshots/ tree when the model path lives under blobs/.
        """
        from lilbee.providers.gguf_meta import find_mmproj_for_model

        model_root = tmp_path / "models--org--Repo-GGUF"
        blobs = model_root / "blobs"
        snap = model_root / "snapshots" / "abc123"
        blobs.mkdir(parents=True)
        snap.mkdir(parents=True)
        blob_path = blobs / "deadbeef"
        blob_path.touch()
        (snap / "mmproj-f16.gguf").touch()

        assert find_mmproj_for_model(blob_path) == snap / "mmproj-f16.gguf"

    def test_hf_cache_blob_without_snapshots_falls_through(self, tmp_path: Path) -> None:
        """blobs/ dir with no sibling snapshots/ tree returns None from the HF
        helper, allowing the flat-dir fallback to take over."""
        from lilbee.providers.gguf_meta import find_mmproj_for_model

        model_root = tmp_path / "models--org--Repo-GGUF"
        blobs = model_root / "blobs"
        blobs.mkdir(parents=True)
        blob_path = blobs / "deadbeef"
        blob_path.touch()
        # No snapshots/ sibling and no mmproj in blobs/.

        from lilbee.providers.base import ProviderError

        with pytest.raises(ProviderError, match="No mmproj"):
            find_mmproj_for_model(blob_path)

    def test_hf_cache_snapshots_without_mmproj_falls_through(self, tmp_path: Path) -> None:
        """snapshots/ tree exists but no mmproj GGUF lives in any snapshot --
        the HF helper returns None and the flat-dir fallback takes over."""
        from lilbee.providers.gguf_meta import find_mmproj_for_model

        model_root = tmp_path / "models--org--Repo-GGUF"
        blobs = model_root / "blobs"
        snap = model_root / "snapshots" / "abc123"
        blobs.mkdir(parents=True)
        snap.mkdir(parents=True)
        blob_path = blobs / "deadbeef"
        blob_path.touch()
        # snapshot dir is present but contains no *mmproj*.gguf files.

        from lilbee.providers.base import ProviderError

        with pytest.raises(ProviderError, match="No mmproj"):
            find_mmproj_for_model(blob_path)


class TestReadMmprojProjectorTypePartial:
    @pytest.mark.real_engine_resolution
    @_needs_gguf_parser
    def test_returns_projector_type(self, tmp_path: Path) -> None:
        """read_mmproj_projector_type reads clip.projector_type from GGUF."""
        import struct

        from lilbee.providers.gguf_meta import read_mmproj_projector_type

        # Build a minimal GGUF with one KV pair: clip.projector_type = "ldp"
        f = tmp_path / "test.gguf"
        with open(f, "wb") as fp:
            fp.write(b"GGUF")  # magic
            fp.write(struct.pack("<I", 3))  # version
            fp.write(struct.pack("<Q", 0))  # tensor count
            fp.write(struct.pack("<Q", 1))  # kv count
            key = b"clip.projector_type"
            fp.write(struct.pack("<Q", len(key)))
            fp.write(key)
            fp.write(struct.pack("<I", 8))  # type 8 = string
            value = b"ldp"
            fp.write(struct.pack("<Q", len(value)))
            fp.write(value)

        result = read_mmproj_projector_type(f)
        assert result == "ldp"

    @pytest.mark.real_engine_resolution
    @_needs_gguf_parser
    def test_skips_non_matching_keys(self, tmp_path: Path) -> None:
        """read_mmproj_projector_type skips unrelated keys."""
        import struct

        from lilbee.providers.gguf_meta import read_mmproj_projector_type

        f = tmp_path / "test.gguf"
        with open(f, "wb") as fp:
            fp.write(b"GGUF")
            fp.write(struct.pack("<I", 3))
            fp.write(struct.pack("<Q", 0))
            fp.write(struct.pack("<Q", 2))  # 2 kv pairs
            # First KV: other.key = "value" (string)
            key1 = b"other.key"
            fp.write(struct.pack("<Q", len(key1)))
            fp.write(key1)
            fp.write(struct.pack("<I", 8))  # string type
            val1 = b"value"
            fp.write(struct.pack("<Q", len(val1)))
            fp.write(val1)
            # Second KV: clip.projector_type = "resampler"
            key2 = b"clip.projector_type"
            fp.write(struct.pack("<Q", len(key2)))
            fp.write(key2)
            fp.write(struct.pack("<I", 8))
            val2 = b"resampler"
            fp.write(struct.pack("<Q", len(val2)))
            fp.write(val2)

        result = read_mmproj_projector_type(f)
        assert result == "resampler"


class TestOpenAIModelsUrl:
    def test_appends_v1_models_when_absent(self) -> None:
        from lilbee.providers.local_servers import openai_models_url

        assert openai_models_url("http://localhost:11434") == "http://localhost:11434/v1/models"

    def test_does_not_double_v1_when_present(self) -> None:
        from lilbee.providers.local_servers import openai_models_url

        assert openai_models_url("http://localhost:1234/v1") == "http://localhost:1234/v1/models"

    def test_tolerates_trailing_slash(self) -> None:
        from lilbee.providers.local_servers import openai_models_url

        assert openai_models_url("http://localhost:1234/v1/") == "http://localhost:1234/v1/models"


class TestDetectLocalServer:
    def test_ollama_default_port(self) -> None:
        from lilbee.providers.local_servers import OLLAMA, detect_local_server

        assert detect_local_server("http://localhost:11434") is OLLAMA

    def test_ollama_127_default_port(self) -> None:
        from lilbee.providers.local_servers import OLLAMA, detect_local_server

        assert detect_local_server("http://127.0.0.1:11434") is OLLAMA

    def test_ollama_in_url(self) -> None:
        from lilbee.providers.local_servers import OLLAMA, detect_local_server

        assert detect_local_server("https://ollama.example.com") is OLLAMA

    def test_lm_studio_default_port(self) -> None:
        from lilbee.providers.local_servers import LM_STUDIO, detect_local_server

        assert detect_local_server("http://localhost:1234") is LM_STUDIO

    def test_lm_studio_127_with_v1(self) -> None:
        from lilbee.providers.local_servers import LM_STUDIO, detect_local_server

        assert detect_local_server("http://127.0.0.1:1234/v1") is LM_STUDIO

    def test_lm_studio_port_not_confused_with_ollama(self) -> None:
        """LM Studio's pattern must not match Ollama's longer port substring."""
        from lilbee.providers.local_servers import OLLAMA, detect_local_server

        assert detect_local_server("http://localhost:11434") is OLLAMA

    def test_openai_url(self) -> None:
        from lilbee.providers.local_servers import detect_local_server

        assert detect_local_server("https://api.openai.com") is None

    def test_custom_url(self) -> None:
        from lilbee.providers.local_servers import detect_local_server

        assert detect_local_server("http://myserver:8080") is None


class TestRouteModel:
    """Wire-format routing lives in the ``_route_model`` function of the backend's config module.

    These tests exercise the helper directly so we do not depend on the
    internal composition of ``SdkLLMProvider`` + backend.
    """

    def test_ollama_url_adds_prefix(self) -> None:
        from lilbee.providers.backends.liter_llm.config import _route_model
        from lilbee.providers.model_ref import parse_model_ref

        # Bare ollama refs are written with the prefix already; the helper
        # double-prefixes only the rare case where the user typed a bare
        # name on an Ollama base URL.
        ref = parse_model_ref("ollama/qwen3:8b")
        assert _route_model(ref, "http://localhost:11434") == "ollama/qwen3:8b"

    def test_non_ollama_url_no_prefix(self) -> None:
        from lilbee.providers.backends.liter_llm.config import _route_model
        from lilbee.providers.model_ref import parse_model_ref

        # API-prefixed refs route as-is on non-Ollama base URLs.
        ref = parse_model_ref("openai/gpt-4o")
        assert _route_model(ref, "https://api.openai.com") == "openai/gpt-4o"

    def test_already_prefixed_passes_through(self) -> None:
        from lilbee.providers.backends.liter_llm.config import _route_model
        from lilbee.providers.model_ref import parse_model_ref

        ref = parse_model_ref("openai/gpt-4o")
        assert _route_model(ref, "http://localhost:11434") == "openai/gpt-4o"

    def test_provider_prefixed_on_non_ollama(self) -> None:
        from lilbee.providers.backends.liter_llm.config import _route_model
        from lilbee.providers.model_ref import parse_model_ref

        ref = parse_model_ref("anthropic/claude-sonnet-4-6")
        assert _route_model(ref, "https://api.anthropic.com") == "anthropic/claude-sonnet-4-6"

    def test_local_ref_on_non_ollama_url_returns_bare_name(self) -> None:
        """Local HF refs route bare (no prefix) when the api_base isn't Ollama."""
        from lilbee.providers.backends.liter_llm.config import _route_model
        from lilbee.providers.model_ref import parse_model_ref

        ref = parse_model_ref("Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf")
        assert _route_model(ref, "https://example.com/v1") == ref.name

    def test_lm_studio_ref_routes_to_lm_studio_prefix(self) -> None:
        """LM Studio refs carry the ``lm_studio/`` provider prefix."""
        from lilbee.providers.backends.liter_llm.config import _route_model
        from lilbee.providers.model_ref import parse_model_ref

        ref = parse_model_ref("lm_studio/qwen2.5-7b-instruct")
        assert _route_model(ref, "http://localhost:1234/v1") == "lm_studio/qwen2.5-7b-instruct"

    def test_local_ref_on_lm_studio_url_adds_prefix(self) -> None:
        """A bare local ref forced through an LM Studio base URL gets prefixed."""
        from lilbee.providers.backends.liter_llm.config import _route_model
        from lilbee.providers.model_ref import parse_model_ref

        ref = parse_model_ref("Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf")
        assert _route_model(ref, "http://localhost:1234/v1") == f"lm_studio/{ref.name}"

    def test_lm_studio_ref_routes_regardless_of_api_base(self) -> None:
        """An ``lm_studio/`` ref keeps its prefix even with no api_base set."""
        from lilbee.providers.backends.liter_llm.config import _route_model
        from lilbee.providers.model_ref import parse_model_ref

        ref = parse_model_ref("lm_studio/some-model")
        assert _route_model(ref, None) == "lm_studio/some-model"


class TestHostedRequestKey:
    def test_every_provider_sends_its_own_config_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Each PROVIDER_KEYS entry's cfg field is the key its hosted request carries."""
        from lilbee.providers.model_ref import parse_model_ref
        from lilbee.providers.sdk_backend import PROVIDER_KEYS
        from lilbee.providers.sdk_llm_provider import _api_key_for

        marker = "sk-pk-{}"
        cfg.llm_api_key = "sk-generic"
        for _prov, cfg_field, env_var, _label in PROVIDER_KEYS:
            monkeypatch.delenv(env_var, raising=False)
            setattr(cfg, cfg_field, marker.format(cfg_field))

        for prov, cfg_field, _env_var, _label in PROVIDER_KEYS:
            assert _api_key_for(parse_model_ref(f"{prov}/m")) == marker.format(cfg_field)

    def test_lm_studio_ref_sends_llm_api_key(self) -> None:
        from lilbee.providers.model_ref import parse_model_ref
        from lilbee.providers.sdk_llm_provider import _api_key_for

        cfg.llm_api_key = "sk-generic"
        cfg.openai_api_key = "sk-openai"
        assert _api_key_for(parse_model_ref("lm_studio/llama3")) == "sk-generic"

    def test_ollama_ref_never_sends_llm_api_key(self) -> None:
        from lilbee.providers.model_ref import parse_model_ref
        from lilbee.providers.sdk_llm_provider import _api_key_for

        cfg.llm_api_key = "sk-generic"
        assert _api_key_for(parse_model_ref("ollama/llama3")) is None

    def test_ollama_requests_carry_no_key(self) -> None:
        """Chat, stream, embed and rerank requests for an ollama ref reach the client keyless."""
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        cfg.llm_api_key = "sk-generic"
        cfg.ollama_base_url = "http://localhost:11434"
        cfg.embedding_model = "ollama/nomic-embed-text:latest"
        cfg.reranker_model = "ollama/rerank-model"
        provider = SdkLLMProvider(LiterLlmBackend())
        fake = fakes.FakeSdk()
        fake.chat_result = fakes.text_response("hello")
        fake.stream_chunks = [fakes.chunk("hello")]
        fake.embed_result = fakes.embedding_response([(0, [0.1, 0.2])])
        fake.rerank_result = fakes.rerank_response([(0, 0.5)])
        messages = [{"role": "user", "content": "hi"}]
        with fakes.installed(fake):
            provider.chat(messages, model="ollama/qwen3:0.6b")
            list(provider.chat(messages, stream=True, model="ollama/qwen3:0.6b"))
            provider.embed(["hello"])
            provider.rerank("q", ["a"])
        assert [c["api_key"] for c in fake.clients] == [""] * len(fake.clients)

    def test_hosted_ref_never_sends_llm_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.providers.model_ref import parse_model_ref
        from lilbee.providers.sdk_llm_provider import _api_key_for

        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        cfg.llm_api_key = "sk-generic"
        cfg.gemini_api_key = ""
        assert _api_key_for(parse_model_ref("gemini/gemini-2.0-flash")) is None

    def test_no_key_sends_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.providers.model_ref import parse_model_ref
        from lilbee.providers.sdk_llm_provider import _api_key_for

        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        cfg.llm_api_key = ""
        cfg.openai_api_key = ""
        assert _api_key_for(parse_model_ref("openai/gpt-4o")) is None
        assert _api_key_for(parse_model_ref("ollama/llama3")) is None


class TestListModelsRouting:
    """``list_models`` merges across configured local servers; each server's
    URL selects its listing endpoint in the backend. Pinning a single
    configured server keeps the per-endpoint routing assertions sharp."""

    def test_ollama_url_uses_api_tags(self) -> None:
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.local_servers import OLLAMA
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        provider = SdkLLMProvider(LiterLlmBackend())
        mock_resp = mock.MagicMock()
        mock_resp.json.return_value = {"models": [{"name": "llama3:8b"}]}
        mock_resp.raise_for_status = mock.MagicMock()

        with (
            mock.patch(
                "lilbee.providers.sdk_llm_provider.configured_local_servers",
                return_value=[(OLLAMA, "http://localhost:11434")],
            ),
            mock.patch("httpx.get", return_value=mock_resp) as mock_get,
        ):
            result = provider.list_models()

        mock_get.assert_called_once()
        assert "api/tags" in mock_get.call_args[0][0]
        assert result == ["llama3:8b"]

    def test_non_ollama_url_uses_v1_models(self) -> None:
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.local_servers import LM_STUDIO
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        cfg.llm_api_key = "sk-test"
        provider = SdkLLMProvider(LiterLlmBackend())
        mock_resp = mock.MagicMock()
        mock_resp.json.return_value = {"data": [{"id": "gpt-4o"}, {"id": "gpt-4o-mini"}]}
        mock_resp.raise_for_status = mock.MagicMock()

        with (
            mock.patch(
                "lilbee.providers.sdk_llm_provider.configured_local_servers",
                return_value=[(LM_STUDIO, "https://api.openai.com")],
            ),
            mock.patch("httpx.get", return_value=mock_resp) as mock_get,
        ):
            result = provider.list_models()

        mock_get.assert_called_once()
        assert "v1/models" in mock_get.call_args[0][0]
        assert result == ["gpt-4o", "gpt-4o-mini"]

    def test_non_ollama_returns_empty_on_error(self) -> None:
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.local_servers import LM_STUDIO
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        provider = SdkLLMProvider(LiterLlmBackend())

        with (
            mock.patch(
                "lilbee.providers.sdk_llm_provider.configured_local_servers",
                return_value=[(LM_STUDIO, "https://api.openai.com")],
            ),
            mock.patch("httpx.get", side_effect=httpx.ConnectError("refused")),
        ):
            result = provider.list_models()

        assert result == []

    def test_v1_models_sends_auth_header(self) -> None:
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.local_servers import LM_STUDIO
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        cfg.llm_api_key = "sk-secret"
        provider = SdkLLMProvider(LiterLlmBackend())
        mock_resp = mock.MagicMock()
        mock_resp.json.return_value = {"data": []}
        mock_resp.raise_for_status = mock.MagicMock()

        with (
            mock.patch(
                "lilbee.providers.sdk_llm_provider.configured_local_servers",
                return_value=[(LM_STUDIO, "https://api.openai.com")],
            ),
            mock.patch("httpx.get", return_value=mock_resp) as mock_get,
        ):
            provider.list_models()

        headers = mock_get.call_args[1].get("headers", {})
        assert headers.get("Authorization") == "Bearer sk-secret"


def test_sdk_provider_count_tokens_not_implemented() -> None:
    """Cloud SDK backends have no local tokenizer, so count_tokens raises and chunk
    sizing degrades to the character estimate."""
    from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
    from lilbee.providers.sdk_llm_provider import SdkLLMProvider

    provider = SdkLLMProvider(LiterLlmBackend())
    with pytest.raises(NotImplementedError):
        provider.count_tokens("hello")


def test_sdk_provider_count_chat_prompt_tokens_not_implemented() -> None:
    """Cloud SDK backends render no prompt locally, so the count route estimates instead."""
    from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
    from lilbee.providers.sdk_llm_provider import SdkLLMProvider

    provider = SdkLLMProvider(LiterLlmBackend())
    with pytest.raises(NotImplementedError):
        provider.count_chat_prompt_tokens([{"role": "user", "content": "hello"}])


_HUNG_OCR_PROBE = """
import threading
from lilbee.providers.base import ProviderError
from lilbee.providers.sdk_llm_provider import SdkLLMProvider

provider = SdkLLMProvider(backend=None)
provider.chat = lambda *args, **kwargs: threading.Event().wait()
try:
    provider.vision_ocr(b"png", "ollama/llava:7b", "p", timeout=0.2)
except ProviderError:
    print("ocr timed out", flush=True)
"""


class TestSdkLLMProviderVisionOcr:
    """``SdkLLMProvider.vision_ocr`` translates to a multipart chat call."""

    def _make_provider(self) -> SdkLLMProvider:
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        return SdkLLMProvider(LiterLlmBackend())

    def test_builds_multipart_message_and_routes_to_chat(self) -> None:
        from lilbee.providers.base import ChatResult, FinishReason

        provider = self._make_provider()
        chat_result = ChatResult(text="page text", tool_calls=(), finish_reason=FinishReason.STOP)
        with mock.patch.object(provider, "chat", return_value=chat_result) as mock_chat:
            result = provider.vision_ocr(b"\x89PNG", "ollama/llava:7b", "ocr please")

        assert result == "page text"
        mock_chat.assert_called_once()
        messages = mock_chat.call_args[0][0]
        assert len(messages) == 1
        content = messages[0]["content"]
        assert content[0]["type"] == "image_url"
        assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
        assert content[1]["type"] == "text"
        assert content[1]["text"] == "ocr please"
        assert mock_chat.call_args[1]["model"] == "ollama/llava:7b"
        assert mock_chat.call_args[1]["stream"] is False

    def test_a_set_cancel_sends_no_request(self) -> None:
        from lilbee.runtime.cancellation import TaskCancelledError

        provider = self._make_provider()
        cancel = threading.Event()
        cancel.set()
        with (
            mock.patch.object(provider, "chat") as mock_chat,
            pytest.raises(TaskCancelledError),
        ):
            provider.vision_ocr(b"\x89PNG", "ollama/llava:7b", "ocr please", cancel=cancel)
        mock_chat.assert_not_called()

    def test_empty_prompt_uses_default_ocr_prompt(self) -> None:
        from lilbee.providers.base import ChatResult, FinishReason
        from lilbee.vision import OCR_PROMPT

        provider = self._make_provider()
        chat_result = ChatResult(text="ok", tool_calls=(), finish_reason=FinishReason.STOP)
        with mock.patch.object(provider, "chat", return_value=chat_result) as mock_chat:
            provider.vision_ocr(b"\x89PNG", "ollama/llava:7b")

        text_part = mock_chat.call_args[0][0][0]["content"][1]
        assert text_part["text"] == OCR_PROMPT

    def test_positive_timeout_returns_chat_result(self) -> None:
        """A non-expiring positive timeout returns the chat response unchanged."""
        from lilbee.providers.base import ChatResult, FinishReason

        provider = self._make_provider()
        chat_result = ChatResult(text="ok", tool_calls=(), finish_reason=FinishReason.STOP)
        with mock.patch.object(provider, "chat", return_value=chat_result) as mock_chat:
            result = provider.vision_ocr(b"\x89PNG", "ollama/llava:7b", "p", timeout=5.0)

        assert result == "ok"
        mock_chat.assert_called_once()

    def test_timeout_expiry_raises_provider_error_like_the_fleet(self) -> None:
        import time

        from lilbee.providers.base import ProviderError

        provider = self._make_provider()

        def slow_chat(*args, **kwargs):
            time.sleep(5)
            return "too late"

        with (
            mock.patch.object(provider, "chat", side_effect=slow_chat),
            pytest.raises(ProviderError, match=r"^Vision OCR timed out after 0\.01s\.$"),
        ):
            provider.vision_ocr(b"\x89PNG", "ollama/llava:7b", "p", timeout=0.01)

    def test_error_inside_the_deadline_reaches_the_caller(self) -> None:
        from lilbee.providers.base import ProviderError

        provider = self._make_provider()
        error = ProviderError("backend refused the image")
        with (
            mock.patch.object(provider, "chat", side_effect=error),
            pytest.raises(ProviderError) as exc_info,
        ):
            provider.vision_ocr(b"\x89PNG", "ollama/llava:7b", "p", timeout=5.0)
        assert exc_info.value is error
        assert str(exc_info.value) == "backend refused the image"

    def test_timeout_frees_caller_without_waiting_for_hung_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # On timeout the caller must be freed at the deadline, not blocked until
        # the hung call returns.
        import threading

        from lilbee.providers.base import ProviderError

        provider = self._make_provider()
        release = threading.Event()
        returned = threading.Event()

        def hung_chat(*_args, **_kwargs):
            release.wait(timeout=10)
            returned.set()
            return "too late"

        limits: list[float] = []
        monkeypatch.setattr(DaemonCall, "wait", recording_limits(DaemonCall.wait, limits))
        with (
            mock.patch.object(provider, "chat", side_effect=hung_chat),
            pytest.raises(ProviderError, match=r"timed out after 0\.1s"),
        ):
            provider.vision_ocr(b"\x89PNG", "ollama/llava:7b", "p", timeout=0.1)
        freed_first = not returned.is_set()
        release.set()  # let the orphaned worker finish
        assert limits == [0.1]
        assert freed_first  # freed at the deadline, not blocked on the hung call

    def test_process_exits_while_a_timed_out_ocr_call_never_answers(self, tmp_path) -> None:
        # Interpreter exit must not join the thread of an OCR call that timed out.
        assert_probe_exits(_HUNG_OCR_PROBE, tmp_path, "ocr timed out")

    def test_zero_timeout_returns_chat_result(self) -> None:
        """``timeout=0`` skips the daemon thread and returns chat's result."""
        from lilbee.providers.base import ChatResult, FinishReason

        provider = self._make_provider()
        chat_result = ChatResult(text="ok", tool_calls=(), finish_reason=FinishReason.STOP)
        with mock.patch.object(provider, "chat", return_value=chat_result) as mock_chat:
            result = provider.vision_ocr(b"\x89PNG", "ollama/llava:7b", "p", timeout=0)

        assert result == "ok"
        mock_chat.assert_called_once()

    def test_non_string_response_raises_provider_error(self) -> None:
        from lilbee.providers.base import ProviderError

        provider = self._make_provider()
        with (
            mock.patch.object(provider, "chat", return_value=iter(["streamed"])),
            pytest.raises(ProviderError, match="non-text response"),
        ):
            provider.vision_ocr(b"\x89PNG", "ollama/llava:7b", "p")

    def test_a_page_cut_at_the_token_limit_fails(self) -> None:
        from lilbee.providers.base import (
            VISION_PAGE_CUT_ERROR,
            ChatResult,
            FinishReason,
            ProviderError,
        )

        provider = self._make_provider()
        cut = ChatResult(text="half a page", tool_calls=(), finish_reason=FinishReason.LENGTH)
        with (
            mock.patch.object(provider, "chat", return_value=cut),
            pytest.raises(ProviderError, match=re.escape(VISION_PAGE_CUT_ERROR)),
        ):
            provider.vision_ocr(b"\x89PNG", "ollama/llava:7b", "p")

    @pytest.mark.parametrize("wire", ["max_tokens", "MAX_TOKENS", "model_length"])
    def test_a_page_cut_with_another_engines_limit_string_fails(self, wire: str) -> None:
        from lilbee.providers.base import (
            VISION_PAGE_CUT_ERROR,
            ChatResult,
            FinishReason,
            ProviderError,
        )

        provider = self._make_provider()
        cut = ChatResult(text="half a page", tool_calls=(), finish_reason=FinishReason.coerce(wire))
        with (
            mock.patch.object(provider, "chat", return_value=cut),
            pytest.raises(ProviderError, match=re.escape(VISION_PAGE_CUT_ERROR)),
        ):
            provider.vision_ocr(b"\x89PNG", "ollama/llava:7b", "p")

    def test_a_page_with_an_unknown_finish_string_is_not_a_clean_stop(self) -> None:
        from lilbee.providers.base import (
            VISION_PAGE_UNKNOWN_FINISH_ERROR,
            ChatResult,
            FinishReason,
            ProviderError,
        )

        provider = self._make_provider()
        reply = ChatResult(
            text="page text", tool_calls=(), finish_reason=FinishReason.coerce("eos_token")
        )
        with (
            mock.patch.object(provider, "chat", return_value=reply),
            pytest.raises(ProviderError, match=re.escape(VISION_PAGE_UNKNOWN_FINISH_ERROR)),
        ):
            provider.vision_ocr(b"\x89PNG", "ollama/llava:7b", "p")

    @pytest.mark.parametrize("reason", ["tool_calls", "content_filter"])
    def test_a_page_that_ended_for_another_reason_keeps_its_text(self, reason: str) -> None:
        from lilbee.providers.base import ChatResult, FinishReason

        provider = self._make_provider()
        reply = ChatResult(text="page text", tool_calls=(), finish_reason=FinishReason(reason))
        with mock.patch.object(provider, "chat", return_value=reply):
            assert provider.vision_ocr(b"\x89PNG", "ollama/llava:7b", "p") == "page text"


class TestFinishReasonCoerce:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("stop", "STOP"),
            ("length", "LENGTH"),
            ("tool_calls", "TOOL_CALLS"),
            ("content_filter", "CONTENT_FILTER"),
            ("max_tokens", "LENGTH"),
            ("MAX_TOKENS", "LENGTH"),
            ("model_context_window_exceeded", "LENGTH"),
            ("model_length", "LENGTH"),
            ("STOP", "STOP"),
            ("eos_token", "UNKNOWN"),
            ("other", "UNKNOWN"),
            (None, "STOP"),
            (7, "STOP"),
        ],
    )
    def test_maps_each_engine_string(self, raw: object, expected: str) -> None:
        from lilbee.providers.base import FinishReason

        assert FinishReason.coerce(raw) is FinishReason[expected]


class TestChatApiBaseRouting:
    """Verify that chat() passes local servers their base URL and hosted refs none."""

    def _make_fake_sdk(self) -> fakes.FakeSdk:
        fake = fakes.FakeSdk()
        fake.chat_result = fakes.text_response("hello")
        return fake

    def test_ollama_model_passes_the_base_url(self) -> None:
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        cfg.ollama_base_url = "http://localhost:11434"
        provider = SdkLLMProvider(LiterLlmBackend())

        with fakes.installed(self._make_fake_sdk()) as fake:
            provider.chat([{"role": "user", "content": "hi"}], model="ollama/qwen3:0.6b")

        assert fake.clients[-1]["base_url"] == "http://localhost:11434"
        assert fake.last("chat")["model"] == "ollama/qwen3:0.6b"

    def test_frontier_model_omits_the_base_url(self) -> None:
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        provider = SdkLLMProvider(LiterLlmBackend())

        with fakes.installed(self._make_fake_sdk()) as fake:
            provider.chat([{"role": "user", "content": "hi"}], model="openai/gpt-4o")

        assert fake.clients[-1]["base_url"] is None
        assert fake.last("chat")["model"] == "openai/gpt-4o"

    def test_anthropic_model_omits_the_base_url(self) -> None:
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        provider = SdkLLMProvider(LiterLlmBackend())

        with fakes.installed(self._make_fake_sdk()) as fake:
            provider.chat([{"role": "user", "content": "hi"}], model="anthropic/claude-sonnet-4-6")

        assert fake.clients[-1]["base_url"] is None

    def test_chat_sends_the_provider_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        cfg.openai_api_key = "sk-openai"
        provider = SdkLLMProvider(LiterLlmBackend())

        with fakes.installed(self._make_fake_sdk()) as fake:
            provider.chat([{"role": "user", "content": "hi"}], model="openai/gpt-4o")

        assert fake.clients[-1]["api_key"] == "sk-openai"


class TestEmbedApiBaseRouting:
    """Verify that embed() passes local servers their base URL and hosted refs none."""

    def test_ollama_embed_passes_the_base_url(self) -> None:
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        cfg.ollama_base_url = "http://localhost:11434"
        provider = SdkLLMProvider(LiterLlmBackend())
        cfg.embedding_model = "ollama/nomic-embed-text:latest"
        fake = fakes.FakeSdk()
        fake.embed_result = fakes.embedding_response([(0, [0.1, 0.2])])

        with fakes.installed(fake):
            provider.embed(["hello"])

        assert fake.clients[-1]["base_url"] == "http://localhost:11434"

    def test_prefixed_embed_omits_the_base_url(self) -> None:
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        provider = SdkLLMProvider(LiterLlmBackend())
        cfg.embedding_model = "openai/text-embedding-3-small"
        fake = fakes.FakeSdk()
        fake.embed_result = fakes.embedding_response([(0, [0.1, 0.2])])

        with fakes.installed(fake):
            provider.embed(["hello"])

        assert fake.clients[-1]["base_url"] is None


class TestSdkRerank:
    """Coverage for SdkLLMProvider.rerank + LiterLlmBackend.rerank."""

    def _make_sdk_provider(self):
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider

        return SdkLLMProvider(LiterLlmBackend())

    def test_rerank_returns_scores_in_candidate_order(self) -> None:
        cfg.reranker_model = "cohere/rerank-english-v3.0"
        cfg.llm_api_key = "sk-rerank"
        provider = self._make_sdk_provider()
        fake = fakes.FakeSdk()
        fake.rerank_result = fakes.rerank_response([(2, 0.9), (0, 0.3), (1, 0.7)])
        with fakes.installed(fake):
            scores = provider.rerank("q", ["a", "b", "c"])
        assert scores == [0.3, 0.7, 0.9]
        sent = fake.last("rerank")
        assert sent["query"] == "q"
        assert sent["documents"] == ["a", "b", "c"]
        assert "cohere" in sent["model"]

    def test_rerank_sends_the_hosted_provider_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        cfg.reranker_model = "openai/rerank-model"
        cfg.openai_api_key = "sk-openai-rerank"
        cfg.llm_api_key = "sk-generic"
        provider = self._make_sdk_provider()
        fake = fakes.FakeSdk()
        fake.rerank_result = fakes.rerank_response([(0, 0.5)])
        with fakes.installed(fake):
            provider.rerank("q", ["a"])
        assert fake.clients[-1]["api_key"] == "sk-openai-rerank"

    def test_rerank_empty_candidates_short_circuits(self) -> None:
        cfg.reranker_model = "cohere/rerank-english-v3.0"
        provider = self._make_sdk_provider()
        assert provider.rerank("q", []) == []

    def test_supports_rerank_matches_backend_available(self) -> None:
        provider = self._make_sdk_provider()
        with mock.patch(
            "lilbee.providers.availability.provider_sdk_available",
            return_value=True,
        ):
            assert provider.supports_rerank() is True
        with mock.patch(
            "lilbee.providers.availability.provider_sdk_available",
            return_value=False,
        ):
            assert provider.supports_rerank() is False

    def test_rerank_maps_backend_error_to_provider_error(self) -> None:
        from lilbee.providers.base import ProviderError

        cfg.reranker_model = "cohere/rerank-english-v3.0"
        provider = self._make_sdk_provider()
        fake = fakes.FakeSdk()
        fake.rerank_error = RuntimeError("boom")
        with (
            fakes.installed(fake),
            pytest.raises(ProviderError, match="Rerank failed"),
        ):
            provider.rerank("q", ["a"])

    def test_backend_empty_candidates_skip_sdk(self) -> None:
        """Backend-level empty-candidates guard makes no SDK call."""
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.model_ref import parse_model_ref
        from lilbee.providers.sdk_backend import RerankRequest

        backend = LiterLlmBackend()
        request = RerankRequest(
            ref=parse_model_ref("cohere/rerank-english-v3.0"),
            query="q",
            candidates=[],
        )
        with fakes.installed(fakes.FakeSdk()) as fake:
            result = backend.rerank(request)
        assert result.scores == []
        assert fake.calls == []

    def test_backend_forwards_api_key(self) -> None:
        """``api_key`` on the request reaches the SDK client."""
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.model_ref import parse_model_ref
        from lilbee.providers.sdk_backend import RerankRequest

        backend = LiterLlmBackend()
        request = RerankRequest(
            ref=parse_model_ref("cohere/rerank-english-v3.0"),
            query="q",
            candidates=["a"],
            api_base="http://localhost:11434",
            api_key="sk-test",
        )
        fake = fakes.FakeSdk()
        fake.rerank_result = fakes.rerank_response([(0, 0.5)])
        with fakes.installed(fake):
            backend.rerank(request)
        assert fake.clients[-1]["api_key"] == "sk-test"

    def test_provider_wraps_non_provider_error(self) -> None:
        """A non-``ProviderError`` raised inside the backend is re-wrapped."""
        from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
        from lilbee.providers.base import ProviderError
        from lilbee.providers.sdk_llm_provider import SdkLLMProvider as _SdkLLMProvider

        cfg.reranker_model = "cohere/rerank-english-v3.0"
        provider = _SdkLLMProvider(LiterLlmBackend())
        with (
            mock.patch.object(provider._backend, "rerank", side_effect=RuntimeError("wire error")),
            pytest.raises(ProviderError, match="Rerank failed: wire error"),
        ):
            provider.rerank("q", ["a"])


class TestRoutingProviderRerank:
    """Routing-level rerank dispatch between the native fleet and hosted SDK."""

    def _make_provider(self):
        from lilbee.providers.routing_provider import RoutingProvider

        return RoutingProvider()

    def test_rerank_routes_hosted_ref_to_sdk(self) -> None:
        rp = self._make_provider()
        mock_llama = mock.MagicMock()
        mock_sdk = mock.MagicMock()
        mock_sdk.supports_rerank.return_value = True
        mock_sdk.rerank.return_value = [0.9, 0.1]
        rp._local = mock_llama
        rp._sdk_provider = mock_sdk

        cfg.reranker_model = "openrouter/cohere/rerank-english-v3.0"
        scores = rp.rerank("q", ["a", "b"])
        assert scores == [0.9, 0.1]
        mock_sdk.rerank.assert_called_once_with("q", ["a", "b"])
        mock_llama.rerank.assert_not_called()

    def test_rerank_raises_when_hosted_ref_and_sdk_backend_missing(self) -> None:
        from lilbee.providers.base import ProviderError

        rp = self._make_provider()
        mock_llama = mock.MagicMock()
        mock_sdk = mock.MagicMock()
        mock_sdk.supports_rerank.return_value = False
        rp._local = mock_llama
        rp._sdk_provider = mock_sdk

        cfg.reranker_model = "openrouter/cohere/rerank-english-v3.0"
        with pytest.raises(ProviderError, match="hosted rerank backend not available"):
            rp.rerank("q", ["a", "b"])
        mock_sdk.rerank.assert_not_called()

    def test_supports_rerank_disabled_model_always_true(self) -> None:
        rp = self._make_provider()
        cfg.reranker_model = ""
        assert rp.supports_rerank() is True

    def test_supports_rerank_native_delegates_to_llama(self) -> None:
        rp = self._make_provider()
        mock_llama = mock.MagicMock()
        mock_llama.supports_rerank.return_value = True
        rp._local = mock_llama

        cfg.reranker_model = "gpustack/bge-reranker-v2-m3-GGUF"
        assert rp.supports_rerank() is True
        mock_llama.supports_rerank.assert_called_once()

    def _engines(self, monkeypatch) -> None:
        """Stand in for the engine assignment: every role has an engine."""
        from types import SimpleNamespace

        from lilbee.providers import routing_provider
        from lilbee.providers.roles import WorkerRole

        assignment = SimpleNamespace(
            choices={role: SimpleNamespace(notice=None) for role in WorkerRole},
            for_role=lambda role: SimpleNamespace(adapter=None),
        )
        monkeypatch.setattr(routing_provider, "resolve_engines", lambda config, roles: assignment)

    @pytest.mark.parametrize(
        "ref",
        [
            "gpustack/bge-reranker-v2-m3-GGUF",
            "BAAI/bge-reranker-v2-m3#safetensors",
            "pyarn/bge-reranker-v2-gemma-Q4_K_M-GGUF/bge-reranker-v2-gemma-q4_k_m.gguf",
            "ollama/bge-reranker#safetensors",
            "lm_studio/TheBloke/phi-2-GGUF/phi-2.Q4_K_M.gguf",
            "cohere/rerank-english-v3.0",
            "openrouter/cohere/rerank-english-v3.0",
            "wired/bge-reranker",
            "wired/bge-reranker#safetensors",
        ],
    )
    def test_rerank_and_embed_route_a_ref_the_same_way(self, monkeypatch, tmp_path, ref) -> None:
        """One rule decides local or remote: rerank sends a ref where embed sends it."""
        from lilbee.app import presets

        self._engines(monkeypatch)
        monkeypatch.setattr(cfg, "data_root", tmp_path)
        monkeypatch.setattr(cfg, "server_presets", None)
        presets.add_preset("wired", "http://127.0.0.1:1", roles=("embed", "rerank"))
        rp = self._make_provider()
        rp._local = mock.MagicMock()
        rp._sdk_provider = mock.MagicMock()
        rp._sdk_provider.supports_rerank.return_value = True
        cfg.embedding_model = ref
        rp.embed(["t"])
        embed_local = rp._local.embed.called
        assert embed_local is not rp._sdk_provider.embed.called
        cfg.reranker_model = ref
        rp.rerank("q", ["a"])
        assert rp._local.rerank.called is embed_local
        assert rp._sdk_provider.rerank.called is not embed_local

    def test_bare_org_repo_routes_local_like_embed(self, monkeypatch) -> None:
        """A bare ``<org>/<repo>`` that no provider claims runs on the managed engine."""
        from lilbee.providers.serving import routes_native

        assert routes_native("gpustack/bge-reranker-v2-m3-GGUF") is True

    def test_rerank_with_no_engine_for_the_role_refuses_like_embed(self, monkeypatch) -> None:
        """A local rerank ref in a format no installed engine loads gets the engine refusal."""
        from lilbee.providers.fleet.engines import choice
        from lilbee.providers.fleet.engines.base import EngineName
        from lilbee.providers.fleet.engines.choice import NoEngineError

        monkeypatch.delitem(choice.ADAPTERS, EngineName.MLX, raising=False)
        rp = self._make_provider()
        rp._local = mock.MagicMock()
        rp._sdk_provider = mock.MagicMock()
        cfg.reranker_model = "mlx-community/Qwen3-Reranker-0.6B-4bit#mlx"
        with pytest.raises(NoEngineError, match="No installed engine loads the mlx format"):
            rp.rerank("q", ["a"])
        rp._local.rerank.assert_not_called()
        rp._sdk_provider.rerank.assert_not_called()

    def test_supports_rerank_hosted_delegates_to_sdk(self) -> None:
        rp = self._make_provider()
        mock_sdk = mock.MagicMock()
        rp._sdk_provider = mock_sdk
        cfg.reranker_model = "openrouter/cohere/rerank-english-v3.0"

        mock_sdk.supports_rerank.return_value = False
        assert rp.supports_rerank() is False
        mock_sdk.supports_rerank.return_value = True
        assert rp.supports_rerank() is True

    def test_rerank_routes_bare_gguf_to_local_engine(self) -> None:
        from conftest import install_fake_model

        install_fake_model("gpustack/bge-reranker-v2-m3-GGUF", "bge-Q4_K_M.gguf", "rerank")
        rp = self._make_provider()
        mock_llama = mock.MagicMock()
        mock_sdk = mock.MagicMock()
        mock_llama.rerank.return_value = [0.5, 0.5]
        rp._local = mock_llama
        rp._sdk_provider = mock_sdk

        cfg.reranker_model = "gpustack/bge-reranker-v2-m3-GGUF"
        scores = rp.rerank("q", ["a", "b"])
        assert scores == [0.5, 0.5]
        mock_llama.rerank.assert_called_once_with("q", ["a", "b"])
        mock_sdk.rerank.assert_not_called()

    def test_native_gguf_ref_routes_native_even_when_not_featured(self) -> None:
        """Any 3+ slash, .gguf-ending ref is recognised as a native reranker.

        Users install community GGUF rerankers that are not in SAMPLE_PICKS.
        """
        from lilbee.providers.serving import routes_native

        assert routes_native(
            "pyarn/bge-reranker-v2-gemma-Q4_K_M-GGUF/bge-reranker-v2-gemma-q4_k_m.gguf"
        )

    def test_non_gguf_two_part_ref_is_not_native(self) -> None:
        """A built-in provider prefix still goes to the SDK."""
        from lilbee.providers.serving import routes_native

        assert routes_native("openrouter/cohere/rerank-english-v3.0") is False

    def test_lm_studio_gguf_path_reranker_is_not_native(self) -> None:
        """A local-server-prefixed GGUF path keeps the prefix exemption, like chat refs."""
        from lilbee.providers.serving import routes_native

        assert routes_native("lm_studio/TheBloke/phi-2-GGUF/phi-2.Q4_K_M.gguf") is False

    def test_rerank_routes_lm_studio_gguf_path_to_sdk(self) -> None:
        """An ``lm_studio/`` reranker whose id looks like a GGUF path goes to LM Studio."""
        rp = self._make_provider()
        mock_llama = mock.MagicMock()
        mock_sdk = mock.MagicMock()
        mock_sdk.supports_rerank.return_value = True
        mock_sdk.rerank.return_value = [0.7, 0.3]
        rp._local = mock_llama
        rp._sdk_provider = mock_sdk

        cfg.reranker_model = "lm_studio/TheBloke/phi-2-GGUF/phi-2.Q4_K_M.gguf"
        scores = rp.rerank("q", ["a", "b"])
        assert scores == [0.7, 0.3]
        mock_sdk.rerank.assert_called_once_with("q", ["a", "b"])
        mock_llama.rerank.assert_not_called()

    def test_safetensors_ref_is_native(self) -> None:
        from lilbee.providers.serving import routes_native

        assert routes_native("BAAI/bge-reranker-v2-m3#safetensors") is True

    def test_safetensors_ref_with_a_provider_prefix_is_not_native(self) -> None:
        from lilbee.providers.serving import routes_native

        assert routes_native("ollama/bge-reranker#safetensors") is False

    def test_rerank_routes_safetensors_ref_to_the_local_worker(self, monkeypatch) -> None:
        """A rerank ref chosen for TEI reaches the local worker and never the SDK."""
        self._engines(monkeypatch)
        rp = self._make_provider()
        mock_local = mock.MagicMock()
        mock_local.rerank.return_value = [0.8, 0.2]
        mock_sdk = mock.MagicMock()
        rp._local = mock_local
        rp._sdk_provider = mock_sdk

        cfg.reranker_model = "BAAI/bge-reranker-v2-m3#safetensors"
        assert rp.rerank("q", ["a", "b"]) == [0.8, 0.2]
        mock_local.rerank.assert_called_once_with("q", ["a", "b"])
        mock_sdk.rerank.assert_not_called()

    def test_served_by_names_the_tei_engine_for_a_safetensors_rerank_ref(
        self, monkeypatch, caplog
    ) -> None:
        from lilbee.providers import routing_provider
        from lilbee.providers.fleet.engines.tei import TEI

        self._engines(monkeypatch)
        rp = self._make_provider()
        rp._local = mock.MagicMock()
        monkeypatch.setattr(routing_provider, "assigned_adapter", lambda engines, role: TEI)
        cfg.reranker_model = "BAAI/bge-reranker-v2-m3#safetensors"
        with caplog.at_level("INFO", logger=routing_provider.log.name):
            rp.rerank("q", ["a"])
        served = [r.getMessage() for r in caplog.records if "served by" in r.getMessage()]
        assert len(served) == 1
        assert "engine=tei" in served[0]
        assert "engine=BAAI" not in served[0]

    def test_rerank_with_empty_model_raises_provider_error(self) -> None:
        """rerank() raises ProviderError when cfg.reranker_model is empty."""
        from lilbee.providers.base import ProviderError

        rp = self._make_provider()
        cfg.reranker_model = ""
        with pytest.raises(ProviderError, match="No reranker configured"):
            rp.rerank("q", ["a", "b"])


class TestChatWithToolsRouting:
    def test_base_default_raises(self) -> None:
        from lilbee.providers.base import LLMProvider, ProviderError

        class _Bare(LLMProvider): ...

        with pytest.raises(ProviderError, match="does not support tool calling"):
            _Bare().chat_with_tools([], tools=[])

    def test_routing_dispatches_to_picked_backend(self, monkeypatch) -> None:
        from lilbee.providers.base import ChatToolResult
        from lilbee.providers.routing_provider import RoutingProvider

        backend = mock.MagicMock()
        backend.chat_with_tools.return_value = ChatToolResult(content="", tool_calls=[])
        rp = RoutingProvider()
        monkeypatch.setattr(rp, "_pick_backend", lambda _ref: backend)
        cfg.chat_model = "org/repo/model.gguf"
        rp.chat_with_tools(
            [{"role": "user", "content": "x"}],
            tools=[{"type": "function", "function": {"name": "f"}}],
            tool_choice="auto",
        )
        backend.chat_with_tools.assert_called_once()
        assert backend.chat_with_tools.call_args.kwargs["tool_choice"] == "auto"


class TestRoutingLifecycleForwarding:
    def test_reload_forwards_to_local_when_present(self) -> None:
        from lilbee.providers.roles import WorkerRole
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()
        local = mock.MagicMock()
        rp._local = local
        rp.reload_role(WorkerRole.EMBED)
        local.reload_role.assert_called_once_with(WorkerRole.EMBED, wait=False)
        rp.replan_fleet(wait=True)
        local.replan_fleet.assert_called_once_with(wait=True)

    def test_reload_is_a_noop_without_local(self) -> None:
        from lilbee.providers.roles import WorkerRole
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()  # _local is None
        rp.reload_role(WorkerRole.CHAT)  # must not raise
        rp.replan_fleet()  # must not raise

    def test_max_concurrent_chats_defaults_to_one_without_local(self) -> None:
        from lilbee.providers.routing_provider import RoutingProvider

        assert RoutingProvider().max_concurrent_chats() == 1  # _local is None

    def test_max_concurrent_chats_forwards_to_local(self) -> None:
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()
        rp._local = mock.MagicMock()
        rp._local.max_concurrent_chats.return_value = 3
        assert rp.max_concurrent_chats() == 3

    def test_served_chat_ctx_is_none_without_local(self) -> None:
        from lilbee.providers.routing_provider import RoutingProvider

        assert RoutingProvider().served_chat_ctx() is None  # _local is None

    def test_served_chat_ctx_forwards_to_local(self) -> None:
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()
        rp._local = mock.MagicMock()
        rp._local.served_chat_ctx.return_value = 16384
        assert rp.served_chat_ctx() == 16384

    def test_served_chat_ctx_steps_are_empty_without_local(self) -> None:
        from lilbee.providers.routing_provider import RoutingProvider

        assert RoutingProvider().served_chat_ctx_steps() == ()

    def test_served_chat_ctx_steps_forward_to_local(self) -> None:
        from lilbee.providers.fleet.launch import CtxLimit, CtxStep
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()
        rp._local = mock.MagicMock()
        steps = (CtxStep(CtxLimit.CEILING, 32768),)
        rp._local.served_chat_ctx_steps.return_value = steps
        assert rp.served_chat_ctx_steps() == steps

    def test_the_base_provider_reports_no_ctx_step(self) -> None:
        from lilbee.providers.base import LLMProvider

        assert LLMProvider.served_chat_ctx_steps(mock.MagicMock()) == ()

    def test_served_chat_slots_is_none_without_local(self) -> None:
        from lilbee.providers.routing_provider import RoutingProvider

        assert RoutingProvider().served_chat_slots() is None  # _local is None

    def test_served_chat_slots_forwards_to_local(self) -> None:
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()
        rp._local = mock.MagicMock()
        rp._local.served_chat_slots.return_value = 2
        assert rp.served_chat_slots() == 2

    def test_role_ready_forwards_to_local(self) -> None:
        from lilbee.providers.roles import WorkerRole
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()
        local = mock.MagicMock()
        local.role_ready.return_value = False
        rp._local = local
        assert rp.role_ready(WorkerRole.CHAT) is False
        local.role_ready.assert_called_once_with(WorkerRole.CHAT)

    def test_role_ready_false_without_local_for_native_ref(self) -> None:
        from lilbee.core.config import cfg
        from lilbee.providers.roles import WorkerRole
        from lilbee.providers.routing_provider import RoutingProvider

        # No local engine yet means no native ref can serve a token: reporting
        # ready here let health's chat_ready go true before the engine existed,
        # and the first /api/chat then 503'd from the backend.
        cfg.chat_model = "org/repo/chat-Q4_K_M.gguf"
        assert RoutingProvider().role_ready(WorkerRole.CHAT) is False


def test_parser_kv_skips_array_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An array field is not renderable as a single value, so it is left out.

    gguf-parser reports an array as its type and length rather than its
    contents, which is what keeps a 151k-token vocabulary off the read; nothing
    here consumes one.
    """
    import json as _json

    from lilbee.providers import gguf_meta

    payload = {
        "header": {
            "metadataKV": [
                {"key": "general.architecture", "valueType": 8, "value": "qwen3"},
                {"key": "tokenizer.ggml.tokens", "valueType": 9, "value": {"len": 151669}},
                {"key": "qwen3.block_count", "valueType": 4, "value": 36},
            ]
        }
    }
    monkeypatch.setattr(
        gguf_meta, "_kv_via_parser", gguf_meta._kv_via_parser
    )  # keep the real function
    monkeypatch.setattr(
        "lilbee.providers.fleet.binary.resolve_gguf_parser",
        lambda: Path("/fake/gguf-parser"),
    )
    monkeypatch.setattr(
        "lilbee.providers.fleet.proc.run_bounded",
        lambda *a, **k: (_json.dumps(payload), 0),
    )
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    kv = gguf_meta._kv_via_parser(model)
    assert kv is not None
    assert "tokenizer.ggml.tokens" not in kv
    assert kv["general.architecture"].text == "qwen3"
    assert kv["general.architecture"].is_string is True
    # A non-string scalar is still read, but not as a string.
    assert kv["qwen3.block_count"].text == "36"
    assert kv["qwen3.block_count"].is_string is False


class TestRoutingRoleReadyRemote:
    @pytest.mark.parametrize(
        "ref",
        [
            "gemini/gemini-2.0-flash",  # cloud API
            "ollama/llama3.2:1b",  # local server managed by Ollama, not the fleet
            "lm_studio/qwen2.5-7b-instruct",  # local server managed by LM Studio
        ],
    )
    def test_role_ready_true_for_sdk_routed_role_regardless_of_fleet(self, ref: str) -> None:
        """An SDK-routed chat model needs no local server, so the fleet's
        readiness must not gate it into an engine error. Covers cloud APIs
        and the external local servers (Ollama, LM Studio) alike."""
        from lilbee.core.config import cfg
        from lilbee.providers.roles import WorkerRole
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()
        local = mock.MagicMock()
        local.role_ready.return_value = False
        rp._local = local
        cfg.chat_model = ref
        assert rp.role_ready(WorkerRole.CHAT) is True
        local.role_ready.assert_not_called()

    def test_role_ready_still_forwards_for_native_ref(self) -> None:
        from lilbee.core.config import cfg
        from lilbee.providers.roles import WorkerRole
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()
        local = mock.MagicMock()
        local.role_ready.return_value = False
        rp._local = local
        cfg.chat_model = "org/repo/chat-Q4_K_M.gguf"
        assert rp.role_ready(WorkerRole.CHAT) is False
        local.role_ready.assert_called_once_with(WorkerRole.CHAT)


class TestRoutingChatPrefillProgress:
    def test_is_none_without_local(self) -> None:
        from lilbee.providers.routing_provider import RoutingProvider

        assert RoutingProvider().chat_prefill_progress() is None  # _local is None

    def test_forwards_to_local(self) -> None:
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()
        rp._local = mock.MagicMock()
        rp._local.chat_prefill_progress.return_value = (128, 320)
        assert rp.chat_prefill_progress() == (128, 320)


class TestListingEntries:
    """The shared rule that reads the entries of a model listing."""

    def test_keeps_the_entries_whose_key_is_a_string(self) -> None:
        from lilbee.providers.local_servers import listing_entries

        data = {"models": [None, 3, {"name": 1}, {"name": "a", "x": 1}, {"id": "b"}]}
        assert listing_entries(data, "models", "name") == [{"name": "a", "x": 1}]

    @pytest.mark.parametrize("data", [None, [], "x", {"models": 5}, {"models": None}])
    def test_a_reply_of_the_wrong_shape_is_none(self, data: object) -> None:
        from lilbee.providers.local_servers import listing_entries

        assert listing_entries(data, "models", "name") is None

    def test_a_reply_without_the_collection_is_empty(self) -> None:
        from lilbee.providers.local_servers import listing_entries

        assert listing_entries({}, "models", "name") == []


class TestRoutingModelListBuildsNoEngine:
    """The routing model list reads the registry; it never builds the local engine."""

    def test_list_models_builds_no_local_engine(self) -> None:
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()
        sdk = mock.MagicMock()
        sdk.available.return_value = False
        rp._sdk_provider = sdk
        with (
            mock.patch(
                "lilbee.providers.fleet.provider.FleetProvider",
                side_effect=AssertionError("local engine built"),
            ),
            mock.patch(
                "lilbee.providers.fleet.provider.installed_model_refs",
                return_value=["org/embed.gguf"],
            ),
        ):
            result = rp.list_models()
        assert result == ["org/embed.gguf"]
        assert rp._local is None

    @pytest.mark.parametrize(
        ("model", "expected"),
        [("org/embed.gguf", True), ("org/other.gguf", False), ("ollama/missing:v1", False)],
    )
    def test_availability_check_builds_no_local_engine(self, model: str, expected: bool) -> None:
        from lilbee.providers.routing_provider import RoutingProvider
        from lilbee.retrieval.embedder import is_model_available

        rp = RoutingProvider()
        sdk = mock.MagicMock()
        sdk.available.return_value = False
        rp._sdk_provider = sdk
        with (
            mock.patch(
                "lilbee.providers.fleet.provider.FleetProvider",
                side_effect=AssertionError("local engine built"),
            ),
            mock.patch(
                "lilbee.providers.fleet.provider.installed_model_refs",
                return_value=["org/embed.gguf"],
            ),
            mock.patch(
                "lilbee.retrieval.embedder.is_model_installed",
                side_effect=lambda ref: ref == "org/embed.gguf",
            ),
        ):
            assert is_model_available(model, rp) is expected
        assert rp._local is None

    def test_list_models_lists_the_registry_without_the_local_engine(self) -> None:
        from lilbee.app.services import set_services
        from lilbee.providers.routing_provider import RoutingProvider

        first, second = mock.MagicMock(), mock.MagicMock()
        first.ref, second.ref = "z/repo/b.gguf", "a/repo/a.gguf"
        services = mock.MagicMock()
        services.registry.list_installed.return_value = [first, second]
        set_services(services)
        rp = RoutingProvider()
        sdk = mock.MagicMock()
        sdk.available.return_value = False
        rp._sdk_provider = sdk
        with mock.patch(
            "lilbee.providers.fleet.provider.FleetProvider",
            side_effect=AssertionError("local engine built"),
        ):
            assert rp.list_models() == ["a/repo/a.gguf", "z/repo/b.gguf"]
        assert rp._local is None

    def test_list_models_keeps_the_sdk_models_when_the_registry_read_fails(self) -> None:
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()
        sdk = mock.MagicMock()
        sdk.available.return_value = True
        sdk.list_models.return_value = ["ollama/qwen3:8b"]
        rp._sdk_provider = sdk
        with (
            mock.patch(
                "lilbee.providers.fleet.provider.FleetProvider",
                side_effect=AssertionError("local engine built"),
            ),
            mock.patch(
                "lilbee.providers.fleet.provider.installed_model_refs",
                side_effect=OSError("registry unreadable"),
            ),
        ):
            assert rp.list_models() == ["ollama/qwen3:8b"]
        assert rp._local is None

    def test_a_local_chat_model_still_builds_the_engine_on_first_use(self) -> None:
        from lilbee.providers.routing_provider import RoutingProvider

        cfg.chat_model = "org/Local-GGUF/chat.gguf"
        rp = RoutingProvider()
        sdk = mock.MagicMock()
        sdk.available.return_value = False
        rp._sdk_provider = sdk
        engine = mock.MagicMock()
        engine.count_chat_text_tokens.return_value = 7
        with (
            mock.patch("lilbee.providers.fleet.provider.installed_model_refs", return_value=[]),
            mock.patch(
                "lilbee.providers.fleet.provider.FleetProvider", return_value=engine
            ) as built,
        ):
            rp.list_models()
            assert built.call_count == 0
            assert rp.count_chat_text_tokens("hello") == 7
        assert built.call_count == 1
        assert rp._local is engine


class TestRoutingEmbedCountKey:
    def _routing(self, served: object) -> object:
        from lilbee.providers.routing_provider import RoutingProvider

        rp = RoutingProvider()
        rp._local = mock.MagicMock()
        rp._local.embed_count_key.return_value = served
        return rp

    def test_the_key_names_the_configured_embedder_and_its_servers(self) -> None:
        rp = self._routing((3,))
        cfg.embedding_model = "org/first-GGUF/first.gguf"
        first = rp.embed_count_key()
        cfg.embedding_model = "org/second-GGUF/second.gguf"
        assert first == ("org/first-GGUF/first.gguf", (3,))
        assert rp.embed_count_key() == ("org/second-GGUF/second.gguf", (3,))

    def test_no_key_without_a_local_server_that_counts(self) -> None:
        cfg.embedding_model = "org/first-GGUF/first.gguf"
        assert self._routing(None).embed_count_key() is None

    @pytest.mark.parametrize("ref", ["", "openai/text-embedding-3-small"])
    def test_no_key_for_a_remote_or_unset_embedder(self, ref: str) -> None:
        cfg.embedding_model = ref
        assert self._routing((3,)).embed_count_key() is None

    def test_the_base_provider_reuses_no_count(self) -> None:
        from lilbee.providers.base import LLMProvider

        class _Bare(LLMProvider): ...

        assert _Bare().embed_count_key() is None
