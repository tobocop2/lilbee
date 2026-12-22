"""HfClient.fetch_models populates arch + compat + trending fields and the arch cache."""

from __future__ import annotations

import httpx
import pytest

from conftest import make_hf_client
from lilbee.catalog.hf_client import HfClient
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.runnable import judged, session_host
from lilbee.catalog.types import ModelCompat
from lilbee.core.config import cfg
from lilbee.providers.fleet.engines import LLAMA

pytestmark = pytest.mark.real_hf_client


def _client() -> HfClient:
    return make_hf_client(cfg)


def _verdict(model: CatalogModel) -> ModelCompat:
    return judged(model, [LLAMA], session_host()).compat


def _hf_row(architecture: str | None) -> dict[str, object]:
    gguf_block: dict[str, object] = {"total": 4_000_000_000, "context_length": 4096}
    if architecture is not None:
        gguf_block["architecture"] = architecture
    return {
        "id": "acme/test-GGUF",
        "siblings": [{"rfilename": "model.gguf", "size": 4_000_000_000}],
        "downloads": 100,
        "pipeline_tag": "text-generation",
        "cardData": {"description": "x"},
        "gguf": gguf_block,
    }


def _mock_response(rows: list[dict[str, object]]) -> httpx.Response:
    return httpx.Response(200, json=rows)


def test_supported_arch_classified(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _mock_response([_hf_row("llama")]))
    model = _client().fetch_models().models[0]
    assert model.architecture == "llama"
    assert _verdict(model) is ModelCompat.SUPPORTED


def test_unsupported_arch_classified(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _mock_response([_hf_row("kimi_k2_made_up")]))
    model = _client().fetch_models().models[0]
    assert _verdict(model) is ModelCompat.UNSUPPORTED


def test_missing_arch_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _mock_response([_hf_row(None)]))
    client = _client()
    page = client.fetch_models()
    assert page.models[0].architecture == ""
    assert page.models[0].compat is ModelCompat.UNKNOWN


def test_a_fetched_row_carries_no_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _mock_response([_hf_row("llama")]))
    models = _client().fetch_models().models
    assert [m.compat for m in models] == [ModelCompat.UNKNOWN]


def test_a_fetched_row_carries_the_declared_config(monkeypatch: pytest.MonkeyPatch) -> None:
    config = {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}

    def listing(*args: object, **kwargs: object) -> httpx.Response:
        asked = "config" in str(kwargs["params"])
        return _mock_response([_hf_row("llama") | ({"config": config} if asked else {})])

    monkeypatch.setattr(httpx, "get", listing)
    model = _client().fetch_models().models[0]
    assert (model.model_type, model.classes) == ("llama", ("LlamaForCausalLM",))


def test_fetch_populates_arch_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _mock_response([_hf_row("qwen3")]))
    client = _client()
    client.fetch_models()
    assert client.get_cached_arch("acme/test-GGUF") == "qwen3"


def test_fetch_classifies_compat_from_the_declared_architecture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows carry a real classify() verdict, not a blanket SUPPORTED."""
    rows = [_hf_row("qwen3"), _hf_row("no-such-arch-xyz")]
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _mock_response(rows))
    models = _client().fetch_models().models

    by_arch = {m.architecture: _verdict(m) for m in models}
    assert by_arch["qwen3"] is ModelCompat.SUPPORTED
    assert by_arch["no-such-arch-xyz"] is not ModelCompat.SUPPORTED


def test_fetch_populates_trending_score(monkeypatch: pytest.MonkeyPatch) -> None:
    row = _hf_row("llama")
    row["trendingScore"] = 7
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _mock_response([row]))
    page = _client().fetch_models()
    assert page.models[0].trending_score == 7


def test_fetch_marks_a_stripped_repo_from_its_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    """The content flag comes from upstream tags, not the repo name."""
    clean, stripped = _hf_row("qwen3"), _hf_row("qwen3")
    stripped["id"] = "x/Qwen3-8B-Uncensored-GGUF"
    stripped["tags"] = ["gguf", "uncensored", "text-generation"]
    name_only = _hf_row("qwen3")
    name_only["id"] = "y/Qwen3-8B-Uncensored-GGUF"
    name_only["tags"] = ["gguf", "text-generation"]
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _mock_response([clean, stripped, name_only]))
    models = _client().fetch_models().models

    by_repo = {m.hf_repo: m.safety_stripped for m in models}
    assert by_repo["acme/test-GGUF"] is False
    assert by_repo["x/Qwen3-8B-Uncensored-GGUF"] is True
    assert by_repo["y/Qwen3-8B-Uncensored-GGUF"] is False


def test_fetch_requests_the_tags_expand(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ``tags`` in the expand the flag would always read clean."""
    seen: dict[str, object] = {}

    def fake_get(*args: object, **kwargs: object) -> httpx.Response:
        seen["params"] = kwargs["params"]
        return _mock_response([])

    monkeypatch.setattr(httpx, "get", fake_get)
    _client().fetch_models()

    assert "tags" in str(seen["params"])
