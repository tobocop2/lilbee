"""SDK-backed provider integration tests against an Ollama-shaped stub.

Spawns ``_ollama_stub.py`` over real HTTP: no daemon, no model pulls,
deterministic. Drift against a real Ollama daemon is covered by the
scheduled ollama-pypi lane in qa-matrix.yml.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from lilbee.core.config import cfg
from lilbee.providers.backends.liter_llm import backend as _backend_mod
from lilbee.providers.backends.liter_llm import config as _config_mod
from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
from lilbee.providers.base import (
    ChatResult,
    StreamFinish,
    TokenUsage,
    ToolCallDelta,
)
from lilbee.providers.factory import sdk_library
from lilbee.providers.local_servers import OLLAMA
from lilbee.providers.local_servers.spec import LocalServerSpec
from lilbee.providers.sdk_llm_provider import SdkLLMProvider
from tests._reserved_port import reserved_port
from tests.conformance.stop_procs import stop_all

importlib.import_module(sdk_library().module)

_STUB = Path(__file__).parent / "_ollama_stub.py"
# Ollama keeps its own ``name:tag`` shape; lilbee's config layer requires
# the ``ollama/`` prefix so its routing knows where to send the request.
OLLAMA_MODEL = "ollama/qwen3:0.6b"
OLLAMA_EMBED_MODEL = "ollama/nomic-embed-text"


pytestmark = [pytest.mark.slow]


@pytest.fixture(scope="module")
def ollama_stub_base() -> Iterator[str]:
    """Base URL of a freshly spawned Ollama stub server."""
    with reserved_port() as port:
        proc = subprocess.Popen([sys.executable, str(_STUB), "--port", str(port)])
        base = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                try:
                    if httpx.get(f"{base}/api/tags", timeout=1.0).status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.05)
            else:
                raise RuntimeError("ollama stub did not become ready")
            yield base
        finally:
            stop_all([proc], 10.0)


@pytest.fixture(autouse=True)
def _isolate_cfg(ollama_stub_base: str):
    snapshot = {name: getattr(cfg, name) for name in type(cfg).model_fields}
    # ollama/ refs resolve their api_base from this field, so point it at the
    # stub for the duration of each test.
    cfg.ollama_base_url = ollama_stub_base
    yield
    for name, val in snapshot.items():
        setattr(cfg, name, val)


@pytest.fixture(autouse=True)
def _stub_detects_as_ollama(monkeypatch: pytest.MonkeyPatch, ollama_stub_base: str):
    """Map the stub URL to the Ollama spec; its random port matches no URL pattern."""
    real_detect = _config_mod.detect_local_server

    def _detect(base_url: str) -> LocalServerSpec | None:
        if base_url.rstrip("/") == ollama_stub_base:
            return OLLAMA
        return real_detect(base_url)

    monkeypatch.setattr(_config_mod, "detect_local_server", _detect)
    monkeypatch.setattr(_backend_mod, "detect_local_server", _detect)


class TestSdkEmbed:
    def test_embed_returns_vectors(self) -> None:
        """Embedding via the stub returns float vectors."""
        cfg.embedding_model = OLLAMA_EMBED_MODEL
        provider = SdkLLMProvider(LiterLlmBackend())
        result = provider.embed(["hello world"])

        assert len(result) == 1
        assert len(result[0]) > 0
        assert result[0].dtype == np.float32

    def test_embed_batch(self) -> None:
        """Batch embedding returns one vector per input."""
        cfg.embedding_model = OLLAMA_EMBED_MODEL
        provider = SdkLLMProvider(LiterLlmBackend())
        texts = ["hello", "world", "test"]
        result = provider.embed(texts)

        assert len(result) == 3
        assert all(len(v) > 0 for v in result)


class TestSdkChat:
    def test_chat_returns_response(self) -> None:
        """Chat completion via the stub returns non-empty text."""
        cfg.chat_model = OLLAMA_MODEL
        provider = SdkLLMProvider(LiterLlmBackend())
        result = provider.chat(
            [{"role": "user", "content": "Say hello in exactly one word."}],
            options={"temperature": 0},
        )

        assert isinstance(result, ChatResult)
        assert len(result.text) > 0

    def test_chat_stream_yields_tokens(self) -> None:
        """Streaming chat yields text, tool-call deltas, and a closing finish frame."""
        cfg.chat_model = OLLAMA_MODEL
        provider = SdkLLMProvider(LiterLlmBackend())
        result = provider.chat(
            [{"role": "user", "content": "Count from 1 to 3."}],
            stream=True,
            options={"temperature": 0},
        )

        items = list(result)
        assert len(items) > 0
        assert all(isinstance(t, (str, ToolCallDelta, TokenUsage, StreamFinish)) for t in items)
        full_text = "".join(t for t in items if isinstance(t, str))
        assert len(full_text) > 0
        assert any(isinstance(t, StreamFinish) for t in items)

    def test_chat_with_model_override(self) -> None:
        """Model override in chat() works."""
        cfg.chat_model = OLLAMA_MODEL
        provider = SdkLLMProvider(LiterLlmBackend())
        result = provider.chat(
            [{"role": "user", "content": "Say yes."}],
            model=OLLAMA_MODEL,
            options={"temperature": 0},
        )

        assert isinstance(result, ChatResult)
        assert len(result.text) > 0


class TestSdkChatWireBody:
    """What lilbee puts on the Ollama native route, read back from the stub."""

    @staticmethod
    def _last_chat(base: str) -> dict[str, Any]:
        return httpx.get(f"{base}/_last_chat", timeout=5.0).json()

    def test_generation_options_travel_under_options(self, ollama_stub_base: str) -> None:
        cfg.chat_model = OLLAMA_MODEL
        provider = SdkLLMProvider(LiterLlmBackend())
        provider.chat(
            [{"role": "user", "content": "hi"}],
            options={"num_ctx": 4096, "top_k": 40, "repeat_penalty": 1.1},
        )

        options = self._last_chat(ollama_stub_base)["options"]
        assert options["num_ctx"] == 4096
        assert options["top_k"] == 40
        assert options["repeat_penalty"] == 1.1

    def test_thinking_off_sends_think_false(self, ollama_stub_base: str) -> None:
        cfg.chat_model = OLLAMA_MODEL
        provider = SdkLLMProvider(LiterLlmBackend())
        provider.chat([{"role": "user", "content": "hi"}], options={"think": False})

        assert self._last_chat(ollama_stub_base)["think"] is False


class TestSdkModelManagement:
    def test_list_models(self) -> None:
        """list_models returns the stub's models."""
        provider = SdkLLMProvider(LiterLlmBackend())
        models = provider.list_models()

        assert isinstance(models, list)
        assert len(models) > 0
        assert any("qwen3" in m for m in models)

    def test_show_model(self) -> None:
        """show_model returns model info dict."""
        provider = SdkLLMProvider(LiterLlmBackend())
        info = provider.show_model(OLLAMA_MODEL)

        assert info is not None
        assert isinstance(info, dict)


class TestSdkFactory:
    def test_create_sdk_provider_for_remote_config(self) -> None:
        """Factory wraps the SDK backend in SdkLLMProvider when cfg.llm_provider == "remote"."""
        from lilbee.providers.factory import create_provider

        cfg.llm_provider = "remote"
        provider = create_provider(cfg)

        assert isinstance(provider, SdkLLMProvider)

    def test_ollama_alias_rejected(self) -> None:
        """'ollama' is not a valid llm_provider value (use 'remote' for Ollama).

        Now a validated ``LlmProvider`` enum, it is rejected at the config
        boundary on assignment rather than later in ``create_provider``.
        """
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            cfg.llm_provider = "ollama"
