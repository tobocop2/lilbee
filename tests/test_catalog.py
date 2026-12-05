"""Tests for catalog.py: model catalog, HF API fetching, filtering, downloading."""

import logging
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from huggingface_hub.hf_api import RepoSibling

from conftest import (
    PICKS_CHAT,
    PICKS_EMBEDDING,
    PICKS_RERANK,
    PICKS_VISION,
    SAMPLE_PICKS,
    make_hf_client,
    make_test_catalog_model,
    stub_hf_listing,
)
from lilbee import catalog
from lilbee.app.services import get_services
from lilbee.catalog import (
    QUANT_TIERS,
    CatalogModel,
    CatalogResult,
    EnrichedModel,
    ModelFamily,
    ModelVariant,
    build_adhoc_entry,
    clean_display_name,
    download_model,
    enrich_catalog,
    find_pick,
    get_catalog,
    get_families,
    quant_tier,
)
from lilbee.catalog import (
    download as _download,
)
from lilbee.catalog import (
    families as _families,
)
from lilbee.catalog import (
    hf_client as _hf_client,
)
from lilbee.catalog import (
    models as _models,
)
from lilbee.catalog import (
    query as _query,
)
from lilbee.catalog.compat import UnsupportedQuantError
from lilbee.catalog.header_probe import ExpertLayout, GgufHeader
from lilbee.catalog.hf_client import HfClient, hf_token
from lilbee.catalog.models import HfPage
from lilbee.catalog.refs import (
    GGUF_GLOB,
    is_bare_hf_repo,
    quant_label,
    rank_gguf_candidates,
)
from lilbee.catalog.runnable import EngineOffer, EngineState
from lilbee.catalog.types import CatalogSize, CatalogSort, ModelFormat, ModelTask
from lilbee.core.config import cfg
from lilbee.providers.fleet.engines import LLAMA
from lilbee.runtime.hardware import FitBudget, FitLevel, fit_for_size, make_fit_filter

_EMPTY_HF_PAGE = HfPage(models=[])


def _no_layout(*_: object) -> ExpertLayout:
    raise AssertionError("a layout was read for a budget with no offload headroom")


_EIGHT_GIB = FitBudget(fleet_bytes=8 * 1024**3, card_bytes=8 * 1024**3)


@pytest.fixture(autouse=True)
def _clear_hf_cache():
    """Clear the HfClient TTL cache between tests."""
    from lilbee.app.services import get_services

    get_services().hf_client._cache.clear()
    yield
    get_services().hf_client._cache.clear()


def _fake_download(**kwargs: Any) -> str:
    """Fake hf_hub_download that writes to HF cache structure with hash-based filename."""
    import hashlib

    cache_dir = kwargs.get("cache_dir", "")
    repo_id = kwargs.get("repo_id", "")

    content = b"x" * 100
    digest = hashlib.sha256(content).hexdigest()

    if repo_id:
        safe_repo = repo_id.replace("/", "--")
        model_dir = Path(cache_dir) / f"models--{safe_repo}"
        blobs_dir = model_dir / "blobs"
        blobs_dir.mkdir(parents=True, exist_ok=True)
        dest = blobs_dir / digest
    else:
        dest = Path(cache_dir) / digest
        dest.parent.mkdir(parents=True, exist_ok=True)

    dest.write_bytes(content)
    return str(dest)


class TestCatalogModelDataclass:
    def test_frozen(self) -> None:
        m = PICKS_CHAT[0]
        with pytest.raises(AttributeError):
            m.hf_repo = "nope"  # type: ignore[misc]

    def test_fields(self) -> None:
        m = PICKS_CHAT[0]
        assert isinstance(m.hf_repo, str)
        assert isinstance(m.gguf_filename, str)
        assert isinstance(m.size_gb, (int, float))
        assert isinstance(m.min_ram_gb, (int, float))
        assert isinstance(m.description, str)
        assert isinstance(m.featured, bool)
        assert isinstance(m.downloads, int)
        assert isinstance(m.task, str)

    def test_ref_is_hf_repo(self) -> None:
        m = PICKS_CHAT[0]
        assert m.ref == m.hf_repo

    def test_display_name_derived(self) -> None:
        m = PICKS_CHAT[0]
        assert m.display_name == clean_display_name(m.hf_repo)


class TestCatalogResultDataclass:
    def test_frozen(self) -> None:
        r = CatalogResult(total=0, limit=20, offset=0, models=[])
        with pytest.raises(AttributeError):
            r.total = 1  # type: ignore[misc]


class TestHfToken:
    def test_env_var_takes_priority(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LILBEE_HF_TOKEN", "env-token")
        assert hf_token() == "env-token"

    def test_hf_token_env_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("LILBEE_HF_TOKEN", raising=False)
        monkeypatch.setenv("HF_TOKEN", "hf-env-token")
        assert hf_token() == "hf-env-token"

    def test_falls_back_to_cfg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.core.config import cfg

        monkeypatch.delenv("LILBEE_HF_TOKEN", raising=False)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setattr(cfg, "hf_token", "cfg-token")
        assert hf_token() == "cfg-token"

    def test_env_var_overrides_cfg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.core.config import cfg

        monkeypatch.setenv("LILBEE_HF_TOKEN", "env-token")
        monkeypatch.setattr(cfg, "hf_token", "cfg-token")
        assert hf_token() == "env-token"

    def test_falls_back_to_huggingface_hub_get_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.core.config import cfg

        monkeypatch.delenv("LILBEE_HF_TOKEN", raising=False)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setattr(cfg, "hf_token", "")
        fake_hf_hub = MagicMock()
        fake_hf_hub.get_token.return_value = "cached-token"
        monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", fake_hf_hub)
        assert hf_token() == "cached-token"

    def test_returns_none_when_all_fail(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.core.config import cfg

        monkeypatch.delenv("LILBEE_HF_TOKEN", raising=False)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setattr(cfg, "hf_token", "")
        fake_hf_hub = MagicMock()
        fake_hf_hub.get_token.side_effect = Exception("no token")
        monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", fake_hf_hub)
        assert hf_token() is None

    @patch("lilbee.catalog.hf_client.hf_token", return_value=None)
    def test_headers_empty_when_no_token(self, _mock_token: MagicMock) -> None:
        """hf_headers returns empty dict when no token available."""
        assert _hf_client.hf_headers() == {}

    @patch("lilbee.catalog.hf_client.hf_token", return_value="test-token-123")
    def test_headers_include_bearer_when_token_set(self, _mock_token: MagicMock) -> None:
        """hf_headers returns Authorization header when token is available."""
        assert _hf_client.hf_headers() == {"Authorization": "Bearer test-token-123"}

    def test_valid_token_is_sent_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("LILBEE_HF_TOKEN", raising=False)
        monkeypatch.setenv("HF_TOKEN", "hf_FakeToken-0123_abc")
        assert _hf_client.hf_headers() == {"Authorization": "Bearer hf_FakeToken-0123_abc"}


class TestFeaturedModels:
    def test_chat_not_empty(self) -> None:
        assert len(PICKS_CHAT) > 0

    def test_embedding_not_empty(self) -> None:
        assert len(PICKS_EMBEDDING) > 0

    def test_vision_not_empty(self) -> None:
        assert len(PICKS_VISION) > 0

    def test_all_combined(self) -> None:
        expected = len(PICKS_CHAT) + len(PICKS_EMBEDDING) + len(PICKS_VISION) + len(PICKS_RERANK)
        assert len(SAMPLE_PICKS) == expected

    def test_featured_rerank_present(self) -> None:
        assert len(PICKS_RERANK) > 0
        for m in PICKS_RERANK:
            assert m.task == "rerank"

    def test_all_featured_flag_true(self) -> None:
        for m in SAMPLE_PICKS:
            assert m.featured is True

    def test_chat_task(self) -> None:
        for m in PICKS_CHAT:
            assert m.task == "chat"

    def test_embedding_task(self) -> None:
        for m in PICKS_EMBEDDING:
            assert m.task == "embedding"

    def test_vision_task(self) -> None:
        for m in PICKS_VISION:
            assert m.task == "vision"

    def test_no_duplicate_repos(self) -> None:
        repos = [m.hf_repo for m in SAMPLE_PICKS]
        assert len(repos) == len(set(repos))

    def test_size_gb_positive(self) -> None:
        for m in SAMPLE_PICKS:
            assert m.size_gb > 0

    def test_min_ram_gb_positive(self) -> None:
        for m in SAMPLE_PICKS:
            assert m.min_ram_gb > 0


class TestIsRerankRef:
    """is_rerank_ref matches the canonical GGUF rerank catalog entries."""

    def test_empty_returns_false(self) -> None:
        from lilbee.catalog import is_rerank_ref

        assert is_rerank_ref("") is False

    def test_bare_hf_repo_matches(self) -> None:
        from lilbee.catalog import is_rerank_ref

        assert PICKS_RERANK, "rerank catalog must not be empty"
        assert is_rerank_ref(PICKS_RERANK[0].hf_repo) is True

    def test_hf_full_ref_matches(self) -> None:
        """A full hf_repo/filename ref resolves through the featured catalog."""
        from lilbee.catalog import is_rerank_ref

        entry = PICKS_RERANK[0]
        # Featured filenames may be globs; fabricate a concrete filename
        # whose stem matches the glob to exercise by_full_ref.
        full_ref = f"{entry.hf_repo}/concrete-Q4_K_M.gguf"
        # Bare hf_repo always resolves; full ref does too via stripped
        # provider prefix or by_full_ref. is_rerank_ref accepts the bare
        # hf_repo path which is the canonical browse identity.
        assert is_rerank_ref(entry.hf_repo) is True
        # Provider-prefixed ref still resolves once the prefix is stripped.
        assert is_rerank_ref(f"openai/{entry.hf_repo}") is True
        # The full filename form must not crash even if it's not in by_full_ref.
        is_rerank_ref(full_ref)

    def test_substring_non_match(self) -> None:
        """A ref that merely shares a word with a reranker is not one."""
        from lilbee.catalog import is_rerank_ref

        assert is_rerank_ref("base") is False
        assert is_rerank_ref("bge-m3-embedding") is False

    def test_unknown_ref_returns_false(self) -> None:
        from lilbee.catalog import is_rerank_ref

        assert is_rerank_ref("bogus/not-real") is False


class TestResolveSiblingGguf:
    def test_picks_preferred_quant(self) -> None:
        names = ["model-Q8_0.gguf", "model-Q4_K_M.gguf", "README.md"]
        assert _hf_client._resolve_sibling_gguf(names) == "model-Q4_K_M.gguf"

    def test_no_gguf_returns_glob(self) -> None:
        assert _hf_client._resolve_sibling_gguf(["model.bin", "config.json"]) == GGUF_GLOB

    def test_empty_list_returns_glob(self) -> None:
        assert _hf_client._resolve_sibling_gguf([]) == GGUF_GLOB


class TestEstimateSizeGb:
    def test_scales_with_the_quant_not_a_flat_byte_per_param(self) -> None:
        """Q4_K_M and Q8_0 of one model must not report the same size."""
        from lilbee.catalog.models import estimate_size_gb

        params = 8_190_000_000  # Qwen3-8B
        assert estimate_size_gb(params, "m-Q4_K_M.gguf") == 4.3
        assert estimate_size_gb(params, "m-Q8_0.gguf") == 8.1

    def test_unknown_quant_falls_back_to_the_preferred_one(self) -> None:
        """An unlabelled file sizes as the quant a pull would land on."""
        from lilbee.catalog.models import estimate_size_gb

        params = 8_190_000_000
        assert estimate_size_gb(params, "model.gguf") == estimate_size_gb(params, "m-Q4_K_M.gguf")

    def test_returns_zero_without_a_parameter_count(self) -> None:
        from lilbee.catalog.models import estimate_size_gb

        assert estimate_size_gb(0, "m-Q4_K_M.gguf") == 0.0


def _llama_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offer llama.cpp alone, so the Hub scan reads one stream."""
    from lilbee.catalog import query as _query

    monkeypatch.setattr(
        _query, "default_offers", lambda: [EngineOffer(LLAMA, EngineState.INSTALLED)]
    )


class TestFetchHfModels:
    pytestmark = pytest.mark.real_hf_client

    def _mock_hf_response(self) -> list[dict]:
        return [
            {
                "id": "user/model-7b-gguf",
                "downloads": 5000,
                "cardData": {"description": "A test model"},
                "pipeline_tag": "text-generation",
                "siblings": [
                    {"rfilename": "model-7b-Q4_K_M.gguf"},
                    {"rfilename": "model-7b-Q8_0.gguf"},
                ],
                "gguf": {"total": 7_000_000_000, "architecture": "llama"},
            },
            {
                "id": "user/model-13b-gguf",
                "downloads": 1000,
                "pipeline_tag": "text-generation",
                "siblings": [
                    {"rfilename": "model-13b-Q4_K_M.gguf"},
                ],
                "gguf": {},
            },
        ]

    def test_parses_response(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mock_resp = httpx.Response(200, json=self._mock_hf_response())

        def mock_get(*args: object, **kwargs: object) -> httpx.Response:
            return mock_resp

        monkeypatch.setattr(httpx, "get", mock_get)
        page = get_services().hf_client.fetch_models()
        models = page.models
        assert len(models) == 2
        assert models[0].hf_repo == "user/model-7b-gguf"
        assert models[0].display_name == "Model 7B"
        assert models[0].downloads == 5000
        assert models[0].featured is False
        assert models[0].task == "chat"

    def test_resolves_concrete_gguf_filename_from_siblings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Search rows carry the quant the pull path would pick, not a glob."""
        mock_resp = httpx.Response(200, json=self._mock_hf_response())
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: mock_resp)
        models = get_services().hf_client.fetch_models().models
        assert models[0].gguf_filename == "model-7b-Q4_K_M.gguf"
        assert models[1].gguf_filename == "model-13b-Q4_K_M.gguf"

    def test_no_gguf_siblings_keeps_glob_filename(self, monkeypatch: pytest.MonkeyPatch) -> None:
        data = [{"id": "user/model", "downloads": 1, "siblings": [{"rfilename": "README.md"}]}]
        mock_resp = httpx.Response(200, json=data)
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: mock_resp)
        models = get_services().hf_client.fetch_models().models
        assert models[0].gguf_filename == GGUF_GLOB

    def test_sizes_from_gguf_total_as_a_parameter_count(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``gguf.total`` is parameters, so size scales by the quant's bytes/weight."""
        from lilbee.catalog.models import estimate_size_gb

        mock_resp = httpx.Response(200, json=self._mock_hf_response())
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: mock_resp)
        models = get_services().hf_client.fetch_models().models
        assert models[0].params == 7_000_000_000
        assert models[0].size_gb == estimate_size_gb(7_000_000_000, models[0].gguf_filename)
        # The old formula read the parameter count as bytes.
        assert models[0].size_gb != round(7_000_000_000 / (1024**3), 1)
        assert models[0].min_ram_gb == round(max(2.0, models[0].size_gb * 1.5), 1)

    def test_empty_gguf_meta_falls_back_to_siblings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mock_resp = httpx.Response(200, json=self._mock_hf_response())
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: mock_resp)
        page = get_services().hf_client.fetch_models()
        models = page.models
        # Second model has empty gguf metadata and siblings without size -> 0.0
        assert models[1].size_gb == 0.0

    def test_gguf_expand_param_sent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verify expand=gguf is included in API request params."""
        mock_resp = httpx.Response(200, json=[])
        captured_params: dict = {}

        def capture_get(url: str, params: dict | None = None, **kwargs: Any) -> httpx.Response:
            captured_params.update(params or {})
            return mock_resp

        monkeypatch.setattr(httpx, "get", capture_get)
        get_services().hf_client.fetch_models()
        assert "gguf" in captured_params.get("expand", [])

    def test_library_param_passed_to_api(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verify library parameter is included in API request."""
        mock_resp = httpx.Response(200, json=[])
        captured_params: dict = {}

        def capture_get(url: str, params: dict | None = None, **kwargs: Any) -> httpx.Response:
            captured_params.update(params or {})
            return mock_resp

        monkeypatch.setattr(httpx, "get", capture_get)
        get_services().hf_client.fetch_models(library="sentence-transformers")
        assert captured_params.get("library") == "sentence-transformers"

    def test_skips_entries_without_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        data = [{"id": "", "downloads": 0}, {"downloads": 0}]
        mock_resp = httpx.Response(200, json=data)
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: mock_resp)
        page = get_services().hf_client.fetch_models()
        models = page.models
        assert len(models) == 0

    def test_http_error_returns_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def mock_get(*a: object, **kw: object) -> httpx.Response:
            raise httpx.ConnectError("fail")

        monkeypatch.setattr(httpx, "get", mock_get)
        page = get_services().hf_client.fetch_models()
        models = page.models
        assert models == []

    def test_invalid_json_returns_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def mock_get(*a: object, **kw: object) -> httpx.Response:
            raise ValueError("bad json")

        monkeypatch.setattr(httpx, "get", mock_get)
        page = get_services().hf_client.fetch_models()
        models = page.models
        assert models == []

    def test_a_listing_body_that_is_not_a_list_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A wrong-shape listing reaches the caller, as a wrong-shape model info does."""
        mock_resp = httpx.Response(200, json={"id": "user/model"})
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: mock_resp)
        with pytest.raises(AttributeError, match="'str' object has no attribute 'get'"):
            get_services().hf_client.fetch_models()

    def test_http_status_error_returns_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mock_resp = httpx.Response(500)
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: mock_resp)
        page = get_services().hf_client.fetch_models()
        models = page.models
        assert models == []

    def test_truncates_long_description(self, monkeypatch: pytest.MonkeyPatch) -> None:
        data = [
            {
                "id": "user/test",
                "downloads": 0,
                "cardData": {"description": "A" * 200},
                "siblings": [{"rfilename": "model.gguf"}],
            }
        ]
        mock_resp = httpx.Response(200, json=data)
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: mock_resp)
        page = get_services().hf_client.fetch_models()
        models = page.models
        assert len(models[0].description) == 120

    def test_row_fields_come_from_the_listing_entry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Trending score, tags, architecture and parameter count land on the row."""
        data = [
            {
                "id": "user/abliterated-GGUF",
                "downloads": 12,
                "trendingScore": 7,
                "tags": ["gguf", "abliterated"],
                "siblings": [{"rfilename": "m-Q4_K_M.gguf"}],
                "gguf": {"total": 8_190_000_000, "architecture": "qwen3"},
            }
        ]
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json=data))
        (row,) = get_services().hf_client.fetch_models().models
        assert (row.trending_score, row.safety_stripped) == (7, True)
        assert (row.architecture, row.params) == ("qwen3", 8_190_000_000)
        assert ModelFormat.GGUF in row.formats

    def test_the_listing_decodes_to_the_rows_the_hub_sent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data = self._mock_hf_response()
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json=data))
        read = get_services().hf_client._read_listing(httpx.QueryParams())
        assert read is not None
        assert read[1] == data

    def test_the_listing_read_does_not_use_the_standard_decoder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The standard decoder holds the GIL about 100 ms on a 6 MB page; the read avoids it."""

        def refuse(*args: object, **kwargs: object) -> None:
            raise AssertionError("the standard json decoder ran")

        data = self._mock_hf_response()
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json=data))
        monkeypatch.setattr("json.loads", refuse)
        read = get_services().hf_client._read_listing(httpx.QueryParams())
        assert read is not None
        assert read[1] == data

    def test_a_card_that_is_not_a_mapping_gives_no_description(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data = [{"id": "user/odd", "cardData": "text", "siblings": [{"rfilename": "m.gguf"}]}]
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json=data))
        (row,) = get_services().hf_client.fetch_models().models
        assert row.description == ""

    def test_a_repo_with_no_file_of_the_format_gives_no_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data = [{"id": "user/docs-only", "siblings": [{"rfilename": "README.md"}]}]
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json=data))
        page = get_services().hf_client.fetch_models(fmt=ModelFormat.SAFETENSORS)
        assert page.models == []

    @pytest.mark.parametrize("fmt", [ModelFormat.GGUF, ModelFormat.SAFETENSORS])
    @pytest.mark.parametrize("record", [{"total": 8}, {"parameters": {"BF16": 8}}])
    def test_a_partial_safetensors_record_raises_and_is_not_cached(
        self, monkeypatch: pytest.MonkeyPatch, fmt: ModelFormat, record: dict
    ) -> None:
        siblings = [{"rfilename": "m.gguf"}]
        data = [{"id": "user/partial", "siblings": siblings, "safetensors": record}]
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json=data))
        client = get_services().hf_client
        with pytest.raises(KeyError, match="user/partial lacks"):
            client.fetch_models(fmt=fmt)
        assert client._cache == {}

    def test_a_sparse_entry_gets_the_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No downloads, trending score, pipeline tag, tags or card description: zeros and chat."""
        data = [
            {
                "id": "user/sparse",
                "cardData": {"license": "mit"},
                "siblings": [{"rfilename": "m-Q4_K_M.gguf"}],
            }
        ]
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json=data))
        (row,) = get_services().hf_client.fetch_models().models
        assert (row.downloads, row.trending_score, row.description) == (0, 0, "")
        assert row.task == "chat"
        assert row.formats == frozenset({ModelFormat.GGUF})

    def test_hub_tags_add_formats_beyond_the_listed_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data = [
            {
                "id": "user/both-GGUF",
                "tags": ["gguf", "mlx"],
                "siblings": [{"rfilename": "m-Q4_K_M.gguf"}],
            }
        ]
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json=data))
        (row,) = get_services().hf_client.fetch_models().models
        assert row.formats == frozenset({ModelFormat.GGUF, ModelFormat.MLX})

    def test_a_record_with_neither_safetensors_field_names_both(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data = [{"id": "user/bare", "siblings": [{"rfilename": "m.gguf"}], "safetensors": {"x": 1}}]
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json=data))
        with pytest.raises(KeyError, match="lacks parameters, total"):
            get_services().hf_client.fetch_models()

    def test_an_empty_safetensors_record_gives_no_counts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data = [
            {
                "id": "user/empty-record",
                "siblings": [{"rfilename": "config.json"}, {"rfilename": "model.safetensors"}],
                "safetensors": {},
            }
        ]
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json=data))
        (row,) = get_services().hf_client.fetch_models(fmt=ModelFormat.SAFETENSORS).models
        assert row.size_gb == 0.0

    def test_a_weight_format_row_is_sized_from_the_tensor_counts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data = [
            {
                "id": "user/model-bf16",
                "tags": ["safetensors"],
                "siblings": [{"rfilename": "config.json"}, {"rfilename": "model.safetensors"}],
                "safetensors": {"parameters": {"BF16": 8_000_000_000}, "total": 8_000_000_000},
            }
        ]
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json=data))
        (row,) = get_services().hf_client.fetch_models(fmt=ModelFormat.SAFETENSORS).models
        assert row.size_gb == 14.9

    def test_uses_pipeline_tag_for_task(self, monkeypatch: pytest.MonkeyPatch) -> None:
        data = [
            {
                "id": "user/embed-model",
                "downloads": 100,
                "pipeline_tag": "feature-extraction",
                "siblings": [{"rfilename": "embed.gguf"}],
            },
            {
                "id": "user/vision-model",
                "downloads": 50,
                "pipeline_tag": "image-text-to-text",
                "siblings": [{"rfilename": "vision.gguf"}],
            },
        ]
        mock_resp = httpx.Response(200, json=data)
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: mock_resp)
        page = get_services().hf_client.fetch_models()
        models = page.models
        assert models[0].task == "embedding"
        assert models[1].task == "vision"

    def test_missing_pipeline_tag_defaults_to_chat(self, monkeypatch: pytest.MonkeyPatch) -> None:
        data = [{"id": "user/model", "downloads": 100, "siblings": [{"rfilename": "m.gguf"}]}]
        mock_resp = httpx.Response(200, json=data)
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: mock_resp)
        page = get_services().hf_client.fetch_models()
        models = page.models
        assert models[0].task == "chat"

    def test_has_more_true_when_link_header_present(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """has_more is True when the response contains a Link rel=next header."""
        data = [{"id": "user/model", "downloads": 100, "siblings": []}]
        mock_resp = httpx.Response(
            200,
            json=data,
            headers={
                "Link": '<https://huggingface.co/api/models?limit=50&cursor=next>; rel="next"'
            },
        )
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: mock_resp)
        page = get_services().hf_client.fetch_models()
        assert page.has_more is True
        assert len(page.models) == 1

    def test_has_more_false_when_no_link_header(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """has_more is False when no Link header in response (last page)."""
        data = [{"id": "user/model", "downloads": 100, "siblings": []}]
        mock_resp = httpx.Response(200, json=data)
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: mock_resp)
        page = get_services().hf_client.fetch_models()
        assert page.has_more is False

    def test_has_more_false_on_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Error responses return empty page with has_more=False."""
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(500))
        page = get_services().hf_client.fetch_models()
        assert page.has_more is False
        assert page.models == []

    def test_next_cursor_read_from_the_link_header(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The next page's cursor comes from the Link rel=next URL."""
        data = [{"id": "user/model", "downloads": 100, "siblings": []}]
        mock_resp = httpx.Response(
            200,
            json=data,
            headers={
                "Link": '<https://huggingface.co/api/models?limit=2&cursor=abc123>; rel="next"'
            },
        )
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: mock_resp)
        page = get_services().hf_client.fetch_models()
        assert page.next_cursor == "abc123"
        assert page.has_more is True

    @pytest.mark.parametrize(
        "link",
        [
            pytest.param(
                '<https://huggingface.co:abc/api/models?cursor=x>; rel="next"', id="bad-port"
            ),
            pytest.param(
                '<https://huggingface.co/api/models?cursor=>; rel="next"', id="empty-cursor"
            ),
            pytest.param('<https://huggingface.co/api/models?limit=2>; rel="next"', id="no-cursor"),
        ],
    )
    def test_unusable_next_link_ends_the_listing(
        self, monkeypatch: pytest.MonkeyPatch, link: str
    ) -> None:
        """A next link with no usable cursor is the last page, not an error or a loop."""
        _llama_only(monkeypatch)
        data = [{"id": "user/model", "downloads": 100, "siblings": []}]
        calls: list[object] = []

        def mock_get(*args: object, **kwargs: Any) -> httpx.Response:
            calls.append(kwargs["params"].get("cursor"))
            return httpx.Response(200, json=data, headers={"Link": link})

        monkeypatch.setattr(httpx, "get", mock_get)
        result = get_catalog(
            task=ModelTask.CHAT, featured=False, limit=5, hf_client=get_services().hf_client
        )
        assert [m.hf_repo for m in result.models] == ["user/model"]
        assert result.has_more is False
        assert result.truncated is False
        assert calls == [None]

    def test_cursor_is_sent_and_skip_is_not(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A cursor pages the listing; the deprecated skip parameter is never sent."""
        sent: list[httpx.QueryParams] = []

        def mock_get(*args: object, **kwargs: Any) -> httpx.Response:
            sent.append(kwargs["params"])
            return httpx.Response(200, json=[])

        monkeypatch.setattr(httpx, "get", mock_get)
        get_services().hf_client.fetch_models()
        get_services().hf_client.fetch_models(cursor="abc123")
        assert [p.get("cursor") for p in sent] == [None, "abc123"]
        assert all("skip" not in p for p in sent)

    def test_cache_is_keyed_on_the_cursor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Two cursors are two pages, so each fetches once and repeats hit the cache."""
        calls: list[str | None] = []

        def mock_get(*args: object, **kwargs: Any) -> httpx.Response:
            cursor = kwargs["params"].get("cursor")
            calls.append(cursor)
            return httpx.Response(200, json=[{"id": f"u/{cursor}", "siblings": []}])

        monkeypatch.setattr(httpx, "get", mock_get)
        client = get_services().hf_client
        first = client.fetch_models(cursor="a")
        second = client.fetch_models(cursor="b")
        client.fetch_models(cursor="a")
        assert [m.hf_repo for m in first.models + second.models] == ["u/a", "u/b"]
        assert calls == ["a", "b"]

    def test_transport_error_warns_first_then_throttles(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """First HF transport failure warns; a repeat within the window is throttled to DEBUG."""

        def _raise(*_a: object, **_kw: object) -> httpx.Response:
            raise httpx.ConnectError("offline")

        monkeypatch.setattr(httpx, "get", _raise)
        client = get_services().hf_client
        # Fresh client: a source that never warned always warns first, regardless of
        # the absolute monotonic clock value.
        assert client._last_fetch_failure_warn == {}
        assert client.fetch_models().models == []
        first_warn_at = dict(client._last_fetch_failure_warn)
        assert list(first_warn_at) == ["HuggingFace"]  # the WARNING branch ran and stamped it
        client._cache.clear()  # a cached failure would end the second read before the log
        assert client.fetch_models().models == []
        # Still inside FETCH_FAILURE_WARN_INTERVAL_S: the repeat is throttled to
        # DEBUG and does not re-stamp the clock.
        assert client._last_fetch_failure_warn == first_warn_at

    @pytest.mark.parametrize("failure", ["connect", "status", "badjson"])
    def test_a_failed_read_is_cached_for_the_window(
        self, monkeypatch: pytest.MonkeyPatch, failure: str
    ) -> None:
        """With the Hub unreachable, a second listing in the window makes no request."""
        calls: list[None] = []

        def mock_get(*args: object, **kwargs: Any) -> httpx.Response:
            calls.append(None)
            request = httpx.Request("GET", "https://hub.test/api/models")
            if failure == "connect":
                raise httpx.ConnectError("offline", request=request)
            if failure == "status":
                return httpx.Response(503, request=request)
            return httpx.Response(200, text="{not json", request=request)

        monkeypatch.setattr(httpx, "get", mock_get)
        client = get_services().hf_client
        first = client.fetch_models()
        second = client.fetch_models()
        assert (first.models, first.next_cursor) == ([], None)
        assert (second.models, second.next_cursor) == ([], None)
        assert len(calls) == 1

    def test_a_failed_read_asks_again_after_the_window(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Once the cache entry expires the Hub is asked again."""
        calls: list[None] = []

        def mock_get(*args: object, **kwargs: Any) -> httpx.Response:
            calls.append(None)
            raise httpx.ConnectError("offline")

        monkeypatch.setattr(httpx, "get", mock_get)
        monkeypatch.setattr(HfClient, "CACHE_TTL", 0.0)
        client = get_services().hf_client
        client.fetch_models()
        client.fetch_models()
        assert len(calls) == 2

    def test_a_success_replaces_a_cached_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """After the window a good read replaces the cached empty page."""
        answers: list[Any] = [
            httpx.ConnectError("offline"),
            httpx.Response(200, json=[{"id": "user/back", "downloads": 1, "siblings": []}]),
        ]

        def mock_get(*args: object, **kwargs: Any) -> httpx.Response:
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(httpx, "get", mock_get)
        client = get_services().hf_client
        assert client.fetch_models().models == []
        monkeypatch.setattr(HfClient, "CACHE_TTL", 0.0)  # the window passes
        assert [m.hf_repo for m in client.fetch_models().models] == ["user/back"]
        monkeypatch.setattr(HfClient, "CACHE_TTL", 300.0)
        assert [m.hf_repo for m in client.fetch_models().models] == ["user/back"]
        assert answers == []

    def test_a_row_that_cannot_be_read_still_raises_and_is_not_cached(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A good row beside a row with a bad parameter count raises, and nothing is cached."""
        rows = [
            {"id": "user/good", "siblings": [{"rfilename": "good-Q4_K_M.gguf"}]},
            {
                "id": "user/bad",
                "gguf": {"total": "many"},
                "siblings": [{"rfilename": "bad-Q4_K_M.gguf"}],
            },
        ]
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json=rows))
        client = get_services().hf_client
        with pytest.raises(ValueError, match="total"):
            client.fetch_models()
        assert client._cache == {}

    @patch("lilbee.catalog.hf_client.hf_token", return_value="tok")
    def test_the_request_carries_the_listing_options(
        self, _mock_token: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The default listing asks for GGUF text models by downloads, 50 rows, with the token."""
        seen: list[tuple[Any, dict[str, Any]]] = []

        def mock_get(url: Any, **kwargs: Any) -> httpx.Response:
            seen.append((url, kwargs))
            return httpx.Response(200, json=[])

        monkeypatch.setattr(httpx, "get", mock_get)
        client = get_services().hf_client
        client.fetch_models()
        client.fetch_models(fmt=ModelFormat.MLX, search="qwen")
        (url, kwargs), (_, mlx_kwargs) = seen
        assert url == _hf_client.HF_API_URL
        assert kwargs["timeout"] == _hf_client.DEFAULT_TIMEOUT
        assert kwargs["headers"] == {"Authorization": "Bearer tok"}
        params = kwargs["params"]
        assert (params["pipeline_tag"], params["sort"], params["limit"]) == (
            "text-generation",
            "downloads",
            "50",
        )
        assert (params["filter"], params["search"]) == ("gguf", "GGUF")
        assert (mlx_kwargs["params"]["filter"], mlx_kwargs["params"]["search"]) == ("mlx", "qwen")

    def test_a_400_status_is_a_failure_that_warns_with_the_code(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Status 400 is the lowest failure: the body is not read and the warning names the code."""
        body = [{"id": "user/model", "downloads": 1, "siblings": []}]
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(400, json=body))
        with caplog.at_level(logging.WARNING, logger="lilbee.catalog.hf_client"):
            page = get_services().hf_client.fetch_models()
        assert page.models == []
        assert [r.getMessage() for r in caplog.records] == ["HuggingFace API returned HTTP 400"]

    def test_a_transport_failure_warns_with_the_error(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The first failure warning names the error that the read raised."""

        def mock_get(*args: object, **kwargs: object) -> httpx.Response:
            raise httpx.ConnectError("offline")

        monkeypatch.setattr(httpx, "get", mock_get)
        with caplog.at_level(logging.WARNING, logger="lilbee.catalog.hf_client"):
            get_services().hf_client.fetch_models()
        assert [r.getMessage() for r in caplog.records] == [
            "Failed to fetch models from HuggingFace: offline"
        ]

    def test_the_cache_drops_its_oldest_page_past_the_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Past CACHE_MAX_ENTRIES the oldest page goes, not the first key in sort order."""
        calls: list[str | None] = []

        def mock_get(*args: object, **kwargs: Any) -> httpx.Response:
            calls.append(kwargs["params"].get("cursor"))
            return httpx.Response(200, json=[])

        monkeypatch.setattr(httpx, "get", mock_get)
        monkeypatch.setattr(HfClient, "CACHE_MAX_ENTRIES", 2)
        client = get_services().hf_client
        for cursor in ("z", "m", "c", "m", "c", "z"):
            client.fetch_models(cursor=cursor)
        assert calls == ["z", "m", "c", "z"]

    def test_a_page_is_stale_at_exactly_the_ttl(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A page aged exactly CACHE_TTL is read again."""
        calls: list[None] = []
        now = [100.0]

        def mock_get(*args: object, **kwargs: object) -> httpx.Response:
            calls.append(None)
            return httpx.Response(200, json=[])

        monkeypatch.setattr(httpx, "get", mock_get)
        monkeypatch.setattr("lilbee.catalog.hf_client.time.monotonic", lambda: now[0])
        client = get_services().hf_client
        client.fetch_models()
        now[0] = 100.0 + HfClient.CACHE_TTL - 1
        client.fetch_models()
        assert len(calls) == 1
        now[0] = 100.0 + HfClient.CACHE_TTL
        client.fetch_models()
        assert len(calls) == 2


class TestGetCatalog:
    def test_returns_featured_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(get_services().hf_client, "fetch_models", lambda **kw: _EMPTY_HF_PAGE)
        result = get_catalog(hf_client=get_services().hf_client)
        assert result.total is None
        assert all(m.featured for m in result.models)

    def test_pagination(self) -> None:
        result = get_catalog(limit=2, offset=0, hf_client=get_services().hf_client)
        assert len(result.models) == 2
        assert result.limit == 2
        assert result.offset == 0

    def test_pagination_offset(self) -> None:
        r1 = get_catalog(limit=2, offset=0, hf_client=get_services().hf_client)
        r2 = get_catalog(limit=2, offset=2, hf_client=get_services().hf_client)
        repos1 = {m.hf_repo for m in r1.models}
        repos2 = {m.hf_repo for m in r2.models}
        assert repos1.isdisjoint(repos2)

    def test_picks_count_against_the_page_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The first browse page holds the picks and only as many HF rows as fit after them."""
        _llama_only(monkeypatch)
        upstream = [make_test_catalog_model(name=f"Hf{i}") for i in range(10)]
        calls = stub_hf_listing(monkeypatch, {"text-generation": upstream})
        result = get_catalog(
            task=ModelTask.CHAT, limit=10, offset=0, hf_client=get_services().hf_client
        )
        assert [m.hf_repo for m in result.models] == [m.hf_repo for m in PICKS_CHAT] + [
            "test/Hf0",
            "test/Hf1",
        ]
        assert [c["cursor"] for c in calls] == [None]
        assert result.has_more is True

    def test_second_page_starts_where_the_first_ended(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Page two shows the HF rows after the ones page one showed."""
        upstream = [make_test_catalog_model(name=f"Hf{i}") for i in range(10)]
        stub_hf_listing(monkeypatch, {"text-generation": upstream})
        first = get_catalog(
            task=ModelTask.CHAT, limit=10, offset=0, hf_client=get_services().hf_client
        )
        second = get_catalog(
            task=ModelTask.CHAT, limit=10, offset=10, hf_client=get_services().hf_client
        )
        assert [m.hf_repo for m in first.models if not m.featured] == ["test/Hf0", "test/Hf1"]
        assert [m.hf_repo for m in second.models] == [f"test/Hf{i}" for i in range(2, 10)]
        assert second.total is None
        assert second.has_more is False

    def test_browse_total_is_none_on_every_page(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The browse total is unknown, so both pages report none and agree."""
        upstream = [make_test_catalog_model(name=f"Hf{i}") for i in range(10)]
        stub_hf_listing(monkeypatch, {"text-generation": upstream})
        first = get_catalog(
            task=ModelTask.CHAT, limit=10, offset=0, hf_client=get_services().hf_client
        )
        second = get_catalog(
            task=ModelTask.CHAT, limit=10, offset=10, hf_client=get_services().hf_client
        )
        assert first.total is None
        assert second.total is None

    def test_the_default_page_is_twenty_rows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A browse that names no limit serves twenty rows and reports limit=20."""
        upstream = [make_test_catalog_model(name=f"Hf{i}") for i in range(40)]
        stub_hf_listing(monkeypatch, {"text-generation": upstream})
        result = get_catalog(task=ModelTask.CHAT, hf_client=get_services().hf_client)
        assert result.limit == 20
        assert [m.hf_repo for m in result.models] == [
            *[m.hf_repo for m in PICKS_CHAT],
            *[f"test/Hf{i}" for i in range(12)],
        ]
        assert result.has_more is True

    def test_a_page_from_inside_the_picks_ends_in_the_hf_rows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A window that starts in the picks and ends past them serves both parts in order."""
        upstream = [make_test_catalog_model(name=f"Hf{i}") for i in range(6)]
        stub_hf_listing(monkeypatch, {"text-generation": upstream})
        result = get_catalog(
            task=ModelTask.CHAT, limit=4, offset=6, hf_client=get_services().hf_client
        )
        assert result.offset == 6
        assert [m.hf_repo for m in result.models] == [
            *[m.hf_repo for m in PICKS_CHAT[6:]],
            "test/Hf0",
            "test/Hf1",
        ]
        assert result.has_more is True

    def test_page_inside_the_picks_fetches_no_hf_rows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A window that ends inside the picks needs no HF request and still has more."""
        calls = stub_hf_listing(monkeypatch, {})
        result = get_catalog(
            task=ModelTask.CHAT, limit=3, offset=2, hf_client=get_services().hf_client
        )
        assert [m.hf_repo for m in result.models] == [m.hf_repo for m in PICKS_CHAT[2:5]]
        assert calls == []
        assert result.has_more is True

    def test_page_ending_at_the_last_pick_has_more_only_with_a_hf_match(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """At the end of the picks, has_more asks HuggingFace whether one more match exists."""
        stub_hf_listing(monkeypatch, {"text-generation": [make_test_catalog_model(name="Hf0")]})
        with_hf = get_catalog(
            task=ModelTask.CHAT, limit=len(PICKS_CHAT), offset=0, hf_client=get_services().hf_client
        )
        stub_hf_listing(monkeypatch, {})
        without_hf = get_catalog(
            task=ModelTask.CHAT, limit=len(PICKS_CHAT), offset=0, hf_client=get_services().hf_client
        )
        assert len(with_hf.models) == len(PICKS_CHAT)
        assert with_hf.has_more is True
        assert without_hf.has_more is False

    def test_featured_listing_pages_past_the_first(self) -> None:
        """A featured-only listing pages through the picks with an exact has_more."""
        first = get_catalog(
            task=ModelTask.CHAT,
            featured=True,
            limit=3,
            offset=3,
            hf_client=get_services().hf_client,
        )
        last = get_catalog(
            task=ModelTask.CHAT,
            featured=True,
            limit=4,
            offset=4,
            hf_client=get_services().hf_client,
        )
        assert [m.hf_repo for m in first.models] == [m.hf_repo for m in PICKS_CHAT[3:6]]
        assert first.has_more is True
        assert [m.hf_repo for m in last.models] == [m.hf_repo for m in PICKS_CHAT[4:8]]
        assert last.has_more is False

    def test_featured_listing_makes_no_hf_request(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """HuggingFace rows are never featured, so a featured-only page reads only the picks."""
        calls = stub_hf_listing(monkeypatch, {"text-generation": [make_test_catalog_model()]})
        result = get_catalog(
            task=ModelTask.CHAT, featured=True, limit=50, hf_client=get_services().hf_client
        )
        assert [m.hf_repo for m in result.models] == [m.hf_repo for m in PICKS_CHAT]
        assert calls == []

    def test_zero_width_window_returns_no_rows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A page of no rows reports no total and says whether any match exists."""
        calls = stub_hf_listing(monkeypatch, {})
        result = get_catalog(
            task=ModelTask.CHAT, limit=0, offset=0, hf_client=get_services().hf_client
        )
        assert result.models == []
        assert result.total is None
        assert calls == []
        assert result.has_more is True

    def test_filter_by_task_chat(self) -> None:
        result = get_catalog(task=ModelTask.CHAT, hf_client=get_services().hf_client)
        assert all(m.task == "chat" for m in result.models)

    def test_filter_by_task_embedding(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(get_services().hf_client, "fetch_models", lambda **kw: _EMPTY_HF_PAGE)
        result = get_catalog(task=ModelTask.EMBEDDING, hf_client=get_services().hf_client)
        assert all(m.task == "embedding" for m in result.models)
        assert result.total is None

    def test_filter_by_task_vision(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(get_services().hf_client, "fetch_models", lambda **kw: _EMPTY_HF_PAGE)
        result = get_catalog(task=ModelTask.VISION, hf_client=get_services().hf_client)
        assert all(m.task == "vision" for m in result.models)
        assert result.total is None

    def test_search_by_name(self) -> None:
        result = get_catalog(search="Qwen3", hf_client=get_services().hf_client)
        for m in result.models:
            assert "qwen3" in m.display_name.lower() or "qwen3" in m.hf_repo.lower()

    def test_search_by_description(self) -> None:
        result = get_catalog(search="Sample embedding pick", hf_client=get_services().hf_client)
        assert result.models
        assert all(m.task == "embedding" for m in result.models)

    def test_search_case_insensitive(self) -> None:
        result = get_catalog(search="QWEN3", hf_client=get_services().hf_client)
        assert result.models
        assert result.total is None

    def test_search_no_results(self) -> None:
        result = get_catalog(search="nonexistent_model_xyz", hf_client=get_services().hf_client)
        assert result.models == []
        assert result.total is None

    def test_filter_size_small(self) -> None:
        result = get_catalog(size=CatalogSize.SMALL, hf_client=get_services().hf_client)
        assert result.models
        for m in result.models:
            assert m.params < 4_000_000_000

    def test_filter_size_medium(self) -> None:
        result = get_catalog(size=CatalogSize.MEDIUM, hf_client=get_services().hf_client)
        assert result.models
        for m in result.models:
            assert 4_000_000_000 <= m.params < 20_000_000_000

    def test_filter_size_large(self) -> None:
        result = get_catalog(size=CatalogSize.LARGE, hf_client=get_services().hf_client)
        assert result.models
        for m in result.models:
            assert 20_000_000_000 <= m.params < 70_000_000_000

    def test_filter_size_huge(self) -> None:
        result = get_catalog(size=CatalogSize.HUGE, hf_client=get_services().hf_client)
        assert result.models
        for m in result.models:
            assert m.params >= 70_000_000_000

    def test_filter_size_unknown_bucket_matches_nothing(self) -> None:
        """An unrecognized bucket filters everything out rather than raising."""
        result = get_catalog(size="gigantic", hf_client=get_services().hf_client)  # type: ignore[arg-type]
        assert result.models == []
        assert result.total is None

    def test_largest_first_page_is_all_rows_the_host_cannot_load(self) -> None:
        """The control for the fit filter: this is the page a client has to fix itself."""
        result = get_catalog(
            task=ModelTask.CHAT,
            featured=True,
            sort=CatalogSort.SIZE_DESC,
            limit=3,
            hf_client=get_services().hf_client,
        )
        assert [m.size_gb for m in result.models] == [68.6, 40.0, 19.4]
        assert all(
            fit_for_size(m.size_gb, _EIGHT_GIB, _no_layout) is FitLevel.WONT_RUN
            for m in result.models
        )

    def test_fit_filter_applies_before_the_page_window(self) -> None:
        """A limited request comes back full, not short by the rows the filter dropped."""
        result = get_catalog(
            task=ModelTask.CHAT,
            featured=True,
            sort=CatalogSort.SIZE_DESC,
            limit=3,
            fit_filter=make_fit_filter(FitLevel.FITS, _EIGHT_GIB, _no_layout),
            hf_client=get_services().hf_client,
        )
        assert [m.size_gb for m in result.models] == [4.6, 1.8, 0.6]

    def test_fit_filter_totals_only_the_matching_rows(self) -> None:
        """A page smaller than the match count still reports how many rows match."""
        result = get_catalog(
            task=ModelTask.CHAT,
            featured=True,
            sort=CatalogSort.SIZE_DESC,
            limit=2,
            fit_filter=make_fit_filter(FitLevel.FITS, _EIGHT_GIB, _no_layout),
            hf_client=get_services().hf_client,
        )
        assert [m.size_gb for m in result.models] == [4.6, 1.8]
        assert result.total == 3

    def test_fit_filter_fills_the_page_from_rows_past_the_window(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rows that do not fit are skipped before paging, so later fitting rows fill the page."""
        upstream = [make_test_catalog_model(name=f"Big{i}", size_gb=80.0) for i in range(3)] + [
            make_test_catalog_model(name=f"Small{i}", size_gb=2.0) for i in range(3)
        ]
        stub_hf_listing(monkeypatch, {"text-generation": upstream})
        result = get_catalog(
            task=ModelTask.CHAT,
            featured=False,
            limit=2,
            fit_filter=make_fit_filter(FitLevel.FITS, _EIGHT_GIB, _no_layout),
            hf_client=get_services().hf_client,
        )
        assert [m.hf_repo for m in result.models] == ["test/Small0", "test/Small1"]
        assert result.total is None
        assert result.has_more is True

    def test_fit_filter_browse_page_reports_no_total(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A filtered browse page reports no total, fail-open rows included.

        A row with no measurable size is kept because the host cannot prove it
        won't run, and the client pages on has_more.
        """
        upstream = [
            make_test_catalog_model(name="Small", size_gb=2.0),
            make_test_catalog_model(name="Big", size_gb=80.0),
            make_test_catalog_model(name="Unmeasured", size_gb=0.0),
        ]
        monkeypatch.setattr(
            get_services().hf_client,
            "fetch_models",
            lambda **kw: HfPage(models=upstream),
        )
        result = get_catalog(
            task=ModelTask.CHAT,
            featured=False,
            limit=50,
            fit_filter=make_fit_filter(FitLevel.FITS, _EIGHT_GIB, _no_layout),
            hf_client=get_services().hf_client,
        )
        assert sorted(m.hf_repo for m in result.models) == ["test/Small", "test/Unmeasured"]
        assert result.total is None
        assert result.has_more is False

    def test_fit_filter_warms_each_batch_of_eight_rows_before_checking_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The layouts of a batch are read at once, before the first row of it is checked."""
        upstream = [make_test_catalog_model(name=f"Row{i}", size_gb=2.0) for i in range(20)]
        stub_hf_listing(monkeypatch, {"text-generation": upstream})
        events: list[str] = []

        def warm(batch: Sequence[CatalogModel]) -> None:
            events.append(f"warm{len(batch)}")

        def keep(row: CatalogModel) -> bool:
            events.append("check")
            return True

        result = get_catalog(
            task=ModelTask.CHAT,
            featured=False,
            limit=20,
            fit_filter=keep,
            warm_fit=warm,
            hf_client=get_services().hf_client,
        )
        assert len(result.models) == 20
        assert events[-23:] == (
            ["warm8"] + ["check"] * 8 + ["warm8"] + ["check"] * 8 + ["warm4"] + ["check"] * 4
        )

    def test_warm_fit_does_nothing_without_a_fit_filter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub_hf_listing(monkeypatch, {"text-generation": [make_test_catalog_model(size_gb=2.0)]})
        warmed: list[int] = []
        get_catalog(
            task=ModelTask.CHAT,
            featured=False,
            warm_fit=lambda batch: warmed.append(len(batch)),
            hf_client=get_services().hf_client,
        )
        assert warmed == []

    @staticmethod
    def _recording_stage() -> tuple[list[str], Callable[..., None], Callable[..., bool]]:
        events: list[str] = []

        def warm(batch: Sequence[CatalogModel]) -> None:
            events.append(f"warm{len(batch)}")

        def keep(row: CatalogModel) -> bool:
            events.append("check")
            return True

        return events, warm, keep

    def test_fit_filter_warms_the_picks_before_checking_them(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        picks = [make_test_catalog_model(name=f"Pick{i}", featured=True) for i in range(3)]
        monkeypatch.setattr(_query, "get_picks", lambda **_: picks)
        events, warm, keep = self._recording_stage()
        get_catalog(
            task=ModelTask.CHAT,
            featured=True,
            fit_filter=keep,
            warm_fit=warm,
            hf_client=get_services().hf_client,
        )
        assert events == ["warm3", "check", "check", "check"]

    def test_fit_filter_warms_the_engine_rows_before_checking_them(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        engine = [make_test_catalog_model(name=f"Engine{i}") for i in range(2)]
        monkeypatch.setattr(_query, "get_picks", lambda **_: [])
        monkeypatch.setattr(_query, "_engine_rows", lambda *a, **kw: engine)
        stub_hf_listing(monkeypatch, {})
        events, warm, keep = self._recording_stage()
        get_catalog(
            task=ModelTask.CHAT,
            featured=False,
            fit_filter=keep,
            warm_fit=warm,
            hf_client=get_services().hf_client,
        )
        assert events == ["warm2", "check", "check"]

    def test_hidden_list_only_holds_rows_that_pass_the_fit_filter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A row the fit filter drops is not on the page, so it is not reported as hidden."""
        mlx_pick = replace(
            make_test_catalog_model(name="MlxPick", featured=True, size_gb=20.0),
            formats=frozenset({ModelFormat.MLX}),
        )
        gguf_pick = make_test_catalog_model(name="GgufPick", featured=True, size_gb=2.0)
        monkeypatch.setattr(_query, "get_picks", lambda **_: [mlx_pick, gguf_pick])
        budget = _EIGHT_GIB
        dropped = get_catalog(
            task=ModelTask.CHAT,
            featured=True,
            fit_filter=make_fit_filter(FitLevel.FITS, budget, _no_layout),
            hf_client=get_services().hf_client,
        )
        assert [m.hf_repo for m in dropped.models] == ["test/GgufPick"]
        assert dropped.hidden == ()
        small_mlx = replace(mlx_pick, size_gb=2.0)
        monkeypatch.setattr(_query, "get_picks", lambda **_: [small_mlx, gguf_pick])
        kept = get_catalog(
            task=ModelTask.CHAT,
            featured=True,
            fit_filter=make_fit_filter(FitLevel.FITS, budget, _no_layout),
            hf_client=get_services().hf_client,
        )
        assert [h.hf_repo for h in kept.hidden] == ["test/MlxPick"]

    def test_hidden_list_only_holds_rows_that_pass_the_search_and_size_filters(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A row the search or size filter drops is not on the page, so it is not hidden."""
        mlx_pick = replace(
            make_test_catalog_model(name="MlxPick", featured=True),
            formats=frozenset({ModelFormat.MLX}),
            params=3_000_000_000,
        )
        gguf_pick = make_test_catalog_model(name="GgufPick", featured=True)
        monkeypatch.setattr(_query, "get_picks", lambda **_: [mlx_pick, gguf_pick])

        def hidden(**filters: Any) -> list[str]:
            result = get_catalog(
                task=ModelTask.CHAT,
                featured=True,
                hf_client=get_services().hf_client,
                **filters,
            )
            return [h.hf_repo for h in result.hidden]

        assert hidden() == ["test/MlxPick"]
        assert hidden(size=CatalogSize.SMALL) == ["test/MlxPick"]
        assert hidden(search="gguf") == []
        assert hidden(size=CatalogSize.HUGE) == []

    def test_fit_filter_warms_the_refused_rows_before_checking_them(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rows no engine here can run reach the fit filter in warmed batches of eight."""
        refused = [
            replace(
                make_test_catalog_model(name=f"Mlx{i}", featured=True),
                formats=frozenset({ModelFormat.MLX}),
            )
            for i in range(10)
        ]
        monkeypatch.setattr(_query, "get_picks", lambda **_: refused)
        events, warm, keep = self._recording_stage()
        result = get_catalog(
            task=ModelTask.CHAT,
            featured=True,
            fit_filter=keep,
            warm_fit=warm,
            hf_client=get_services().hf_client,
        )
        assert result.models == []
        assert len(result.hidden) == 10
        assert events == ["warm8"] + ["check"] * 8 + ["warm2"] + ["check"] * 2

    def test_filter_featured_true(self) -> None:
        result = get_catalog(featured=True, hf_client=get_services().hf_client)
        assert all(m.featured for m in result.models)

    def test_filter_featured_false(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(get_services().hf_client, "fetch_models", lambda **kw: _EMPTY_HF_PAGE)
        result = get_catalog(featured=False, hf_client=get_services().hf_client)
        assert result.total is None

    def test_a_pick_the_host_cannot_run_is_not_served(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The runnable filter runs over the picks themselves: an unrunnable pick is only hidden."""
        mlx_pick = replace(
            make_test_catalog_model(name="MlxPick", featured=True),
            formats=frozenset({ModelFormat.MLX}),
        )
        gguf_pick = make_test_catalog_model(name="GgufPick", featured=True)
        monkeypatch.setattr(_query, "get_picks", lambda **_: [mlx_pick, gguf_pick])
        result = get_catalog(task=ModelTask.CHAT, featured=True, hf_client=get_services().hf_client)
        assert [m.hf_repo for m in result.models] == ["test/GgufPick"]
        assert [h.hf_repo for h in result.hidden] == ["test/MlxPick"]
        assert result.total == 1

    def test_featured_false_leaves_the_picks_out_of_the_page(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """featured=False reaches the row filter: the featured picks are not served with it."""
        stub_hf_listing(monkeypatch, {"text-generation": [make_test_catalog_model(name="Hf0")]})
        result = get_catalog(
            task=ModelTask.CHAT, featured=False, hf_client=get_services().hf_client
        )
        assert [m.hf_repo for m in result.models] == ["test/Hf0"]
        assert all(m.featured is False for m in result.models)

    def test_sort_featured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(get_services().hf_client, "fetch_models", lambda **kw: _EMPTY_HF_PAGE)
        result = get_catalog(sort=CatalogSort.FEATURED, hf_client=get_services().hf_client)
        downloads = [m.downloads for m in result.models]
        assert downloads == sorted(downloads, reverse=True)

    def test_sort_downloads(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(get_services().hf_client, "fetch_models", lambda **kw: _EMPTY_HF_PAGE)
        result = get_catalog(sort=CatalogSort.DOWNLOADS, hf_client=get_services().hf_client)
        downloads = [m.downloads for m in result.models]
        assert downloads == sorted(downloads, reverse=True)

    def test_sort_size_asc(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(get_services().hf_client, "fetch_models", lambda **kw: _EMPTY_HF_PAGE)
        result = get_catalog(sort=CatalogSort.SIZE_ASC, hf_client=get_services().hf_client)
        sizes = [m.size_gb for m in result.models]
        assert sizes == sorted(sizes)

    def test_sort_size_desc(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(get_services().hf_client, "fetch_models", lambda **kw: _EMPTY_HF_PAGE)
        result = get_catalog(sort=CatalogSort.SIZE_DESC, hf_client=get_services().hf_client)
        sizes = [m.size_gb for m in result.models]
        assert sizes == sorted(sizes, reverse=True)

    def test_sort_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(get_services().hf_client, "fetch_models", lambda **kw: _EMPTY_HF_PAGE)
        result = get_catalog(sort=CatalogSort.NAME, hf_client=get_services().hf_client)
        names = [m.display_name.lower() for m in result.models]
        assert names == sorted(names)

    def test_installed_filter_with_model_manager(self) -> None:
        class FakeManager:
            def list_installed(self) -> list[str]:
                return ["Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"]

        result = get_catalog(
            installed=True, model_manager=FakeManager(), hf_client=get_services().hf_client
        )
        assert all(m.hf_repo == "Qwen/Qwen3-8B-GGUF" for m in result.models)

    def test_installed_filter_not_installed(self) -> None:
        class FakeManager:
            def list_installed(self) -> list[str]:
                return ["Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"]

        result = get_catalog(
            installed=False, model_manager=FakeManager(), hf_client=get_services().hf_client
        )
        assert all(m.hf_repo != "Qwen/Qwen3-8B-GGUF" for m in result.models)

    @pytest.mark.parametrize("installed", [True, False])
    def test_an_unreadable_registry_is_not_an_empty_installed_set(self, installed: bool) -> None:
        class BadManager:
            def list_installed(self) -> list[str]:
                raise OSError("manifests unreadable")

        with pytest.raises(OSError, match="manifests unreadable"):
            get_catalog(
                installed=installed,
                model_manager=BadManager(),
                hf_client=get_services().hf_client,
            )

    def test_combines_featured_and_hf(self, monkeypatch: pytest.MonkeyPatch) -> None:
        hf_models = [
            CatalogModel(
                hf_repo="user/hf-model",
                gguf_filename="*.gguf",
                size_gb=5.0,
                min_ram_gb=8,
                description="desc",
                featured=False,
                downloads=100,
                task="chat",
            )
        ]
        monkeypatch.setattr(
            get_services().hf_client,
            "fetch_models",
            lambda **kw: HfPage(models=hf_models),
        )
        result = get_catalog(hf_client=get_services().hf_client)
        repos = [m.hf_repo for m in result.models]
        assert "user/hf-model" in repos
        assert any(r.startswith("mid/") for r in repos)

    def test_deduplicates_hf_against_featured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        hf_models = [
            CatalogModel(
                hf_repo="mid/Mid-8B-GGUF",
                gguf_filename="*.gguf",
                size_gb=5.0,
                min_ram_gb=8,
                description="duplicate",
                featured=False,
                downloads=100,
                task="chat",
            )
        ]
        monkeypatch.setattr(
            get_services().hf_client,
            "fetch_models",
            lambda **kw: HfPage(models=hf_models),
        )
        result = get_catalog(hf_client=get_services().hf_client)
        dupes = [m for m in result.models if m.hf_repo == "mid/Mid-8B-GGUF"]
        assert len(dupes) == 1
        assert dupes[0].featured is True

    def test_has_more_false_when_hf_lists_more_rows_but_none_match(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A next HuggingFace page is not a next match: has_more follows the matches."""
        upstream = [make_test_catalog_model(name=f"Hf{i}", size_gb=2.0) for i in range(300)]
        stub_hf_listing(monkeypatch, {"text-generation": upstream})
        result = get_catalog(
            task=ModelTask.CHAT,
            size=CatalogSize.HUGE,
            featured=False,
            hf_client=get_services().hf_client,
        )
        assert result.models == []
        assert result.has_more is False

    def test_has_more_false_when_featured_only(self) -> None:
        """Featured-only requests have has_more=False (no HF fetch)."""
        result = get_catalog(featured=True, hf_client=get_services().hf_client)
        assert result.has_more is False

    def test_has_more_false_when_no_more_pages(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(get_services().hf_client, "fetch_models", lambda **kw: _EMPTY_HF_PAGE)
        result = get_catalog(hf_client=get_services().hf_client)
        assert result.has_more is False


class TestFindPick:
    def test_match_by_hf_repo(self) -> None:
        result = find_pick("mid/Mid-8B-GGUF", hf_client=get_services().hf_client)
        assert result is not None
        assert result.hf_repo == "mid/Mid-8B-GGUF"

    def test_match_by_a_suffixed_native_ref(self) -> None:
        result = find_pick("mid/Mid-8B-GGUF/m-Q4_K_M.gguf#gguf", hf_client=get_services().hf_client)
        assert result is not None
        assert result.hf_repo == "mid/Mid-8B-GGUF"

    def test_match_by_hf_repo_case_insensitive(self) -> None:
        result = find_pick("MID/mid-8b-gguf", hf_client=get_services().hf_client)
        assert result is not None
        assert result.hf_repo == "mid/Mid-8B-GGUF"

    def test_not_found(self) -> None:
        assert find_pick("nobody/Not-A-Pick-GGUF", hf_client=get_services().hf_client) is None

    def test_empty_string(self) -> None:
        assert find_pick("", hf_client=get_services().hf_client) is None

    def test_full_ref_resolves_to_its_repo(self) -> None:
        """A ``<repo>/<file>.gguf`` ref resolves to the repo it names."""
        result = find_pick("mid/Mid-8B-GGUF/mid-8b-Q4_K_M.gguf", hf_client=get_services().hf_client)
        assert result is not None
        assert result.hf_repo == "mid/Mid-8B-GGUF"

    def test_bare_names_return_none(self) -> None:
        """Bare names and display labels are not lookup keys."""
        assert find_pick("qwen3:0.6b", hf_client=get_services().hf_client) is None
        assert find_pick("qwen3", hf_client=get_services().hf_client) is None


class TestHfRepoFromRef:
    def test_flat_ref_yields_repo(self) -> None:
        from lilbee.catalog.refs import hf_repo_from_ref

        assert hf_repo_from_ref("Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf") == "Qwen/Qwen3-8B-GGUF"

    def test_subdir_ref_yields_first_two_segments(self) -> None:
        from lilbee.catalog.refs import hf_repo_from_ref

        ref = "unsloth/MiniMax-M2-GGUF/Q4_K_M/MiniMax-M2-Q4_K_M-00001-of-00003.gguf"
        assert hf_repo_from_ref(ref) == "unsloth/MiniMax-M2-GGUF"

    def test_bare_repo_returned_unchanged(self) -> None:
        from lilbee.catalog.refs import hf_repo_from_ref

        assert hf_repo_from_ref("Qwen/Qwen3-8B-GGUF") == "Qwen/Qwen3-8B-GGUF"

    def test_provider_prefixed_ref_returned_unchanged(self) -> None:
        from lilbee.catalog.refs import hf_repo_from_ref

        assert hf_repo_from_ref("ollama/llama3:8b") == "ollama/llama3:8b"


class TestGgufFilenameFromRef:
    def test_flat_ref_yields_filename(self) -> None:
        from lilbee.catalog.refs import gguf_filename_from_ref

        ref = "Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"
        assert gguf_filename_from_ref(ref) == "Qwen3-8B-Q4_K_M.gguf"

    def test_subdir_ref_keeps_quant_subdir(self) -> None:
        from lilbee.catalog.refs import gguf_filename_from_ref

        ref = "unsloth/MiniMax-M2-GGUF/Q4_K_M/MiniMax-M2-Q4_K_M-00001-of-00003.gguf"
        assert gguf_filename_from_ref(ref) == "Q4_K_M/MiniMax-M2-Q4_K_M-00001-of-00003.gguf"

    def test_bare_repo_yields_empty(self) -> None:
        from lilbee.catalog.refs import gguf_filename_from_ref

        assert gguf_filename_from_ref("Qwen/Qwen3-8B-GGUF") == ""

    def test_provider_prefixed_ref_yields_empty(self) -> None:
        from lilbee.catalog.refs import gguf_filename_from_ref

        assert gguf_filename_from_ref("ollama/llama3:8b") == ""


class TestBuildAdhocEntry:
    def test_valid_repo_derives_defaults(self) -> None:
        entry = build_adhoc_entry("bartowski/gemma-2-2b-it-GGUF")
        assert entry.hf_repo == "bartowski/gemma-2-2b-it-GGUF"
        assert entry.gguf_filename == "*.gguf"
        assert entry.display_name == "Gemma 2 2B"
        assert entry.featured is False
        assert entry.task == ModelTask.CHAT

    def test_respects_task_override(self) -> None:
        entry = build_adhoc_entry("foo/bar-GGUF", task=ModelTask.EMBEDDING)
        assert entry.task == ModelTask.EMBEDDING

    def test_rerank_task_accepted(self) -> None:
        """Ad-hoc reranker entries preserve the RERANK task tag."""
        entry = build_adhoc_entry("foo/bar-reranker", task=ModelTask.RERANK)
        assert entry.task == ModelTask.RERANK
        assert entry.gguf_filename == "*.gguf"

    def test_explicit_gguf_filename_is_pinned(self) -> None:
        """A concrete filename (incl. a subdir) overrides the default glob."""
        entry = build_adhoc_entry(
            "unsloth/MiniMax-M2-GGUF",
            gguf_filename="Q4_K_M/MiniMax-M2-Q4_K_M-00001-of-00003.gguf",
        )
        assert entry.gguf_filename == "Q4_K_M/MiniMax-M2-Q4_K_M-00001-of-00003.gguf"


class TestIsHfRepoId:
    @pytest.mark.parametrize(
        "value",
        ["bartowski/gemma-2-2b-it-GGUF", "Qwen/Qwen3-8B-GGUF", "foo/bar", "Foo-BAR_foo.bar123/x"],
    )
    def test_accepts_valid_repo_ids(self, value: str) -> None:
        assert _query._is_hf_repo_id(value) is True

    @pytest.mark.parametrize(
        "value",
        [
            "qwen3",
            "qwen3:0.6b",
            "https://huggingface.co/Qwen/Qwen3-8B-GGUF",
            "datasets/foo/bar",
            "foo--bar/baz",
            "foo/bar..baz",
            "/bar",
            "foo/",
            "",
        ],
    )
    def test_rejects_non_repo_ids(self, value: str) -> None:
        assert _query._is_hf_repo_id(value) is False


class TestResolvePullTarget:
    def test_bare_repo_resolves_hf_first(self) -> None:
        """Every bare repo pulls through the glob; no curated entry pre-empts it."""
        entry = catalog.resolve_pull_target("mid/Mid-8B-GGUF", hf_client=get_services().hf_client)
        assert entry is not None
        assert entry.featured is False
        assert entry.hf_repo == "mid/Mid-8B-GGUF"
        assert entry.gguf_filename == "*.gguf"

    def test_unknown_hf_repo_builds_adhoc(self) -> None:
        entry = catalog.resolve_pull_target(
            "bartowski/gemma-2-2b-it-GGUF", hf_client=get_services().hf_client
        )
        assert entry is not None
        assert entry.featured is False
        assert entry.hf_repo == "bartowski/gemma-2-2b-it-GGUF"
        assert entry.gguf_filename == "*.gguf"

    def test_unknown_short_name_returns_none(self) -> None:
        assert (
            catalog.resolve_pull_target("not-a-real-model", hf_client=get_services().hf_client)
            is None
        )

    def test_resolve_pull_target_classifies_embedding_repo(self):
        """Non-featured embedding repos must not register as chat models (bb-euk)."""
        from lilbee.catalog.types import ModelTask

        bare = catalog.resolve_pull_target(
            "Qwen/Qwen3-Embedding-8B-GGUF", hf_client=get_services().hf_client
        )
        assert bare is not None and bare.task is ModelTask.EMBEDDING
        exact = catalog.resolve_pull_target(
            "Qwen/Qwen3-Embedding-8B-GGUF/Qwen3-Embedding-8B-Q8_0.gguf",
            hf_client=get_services().hf_client,
        )
        assert exact is not None and exact.task is ModelTask.EMBEDDING

    def test_resolve_pull_target_classifies_reranker_repo(self):
        from lilbee.catalog.types import ModelTask

        entry = catalog.resolve_pull_target(
            "BAAI/bge-reranker-v2-m3-GGUF", hf_client=get_services().hf_client
        )
        assert entry is not None and entry.task is ModelTask.RERANK

    @pytest.mark.parametrize(
        "value",
        ["https://huggingface.co/Qwen/Qwen3-8B-GGUF", "datasets/foo/bar", "foo--bar/baz"],
    )
    def test_malformed_hf_inputs_return_none(self, value: str) -> None:
        assert catalog.resolve_pull_target(value, hf_client=get_services().hf_client) is None

    def test_subdir_gguf_ref_builds_adhoc_with_exact_filename(self) -> None:
        """A full subdir ref (F2) resolves to an ad-hoc entry pinning that file."""
        ref = "unsloth/MiniMax-M2-GGUF/Q4_K_M/MiniMax-M2-Q4_K_M-00001-of-00003.gguf"
        entry = catalog.resolve_pull_target(ref, hf_client=get_services().hf_client)
        assert entry is not None
        assert entry.featured is False
        assert entry.hf_repo == "unsloth/MiniMax-M2-GGUF"
        assert entry.gguf_filename == "Q4_K_M/MiniMax-M2-Q4_K_M-00001-of-00003.gguf"

    def test_flat_gguf_ref_builds_adhoc_with_exact_filename(self) -> None:
        ref = "bartowski/gemma-2-2b-it-GGUF/gemma-2-2b-it-Q5_K_M.gguf"
        entry = catalog.resolve_pull_target(ref, hf_client=get_services().hf_client)
        assert entry is not None
        assert entry.hf_repo == "bartowski/gemma-2-2b-it-GGUF"
        assert entry.gguf_filename == "gemma-2-2b-it-Q5_K_M.gguf"

    def test_traversal_gguf_ref_returns_none(self) -> None:
        """A ``.gguf`` ref whose subdir path tries to escape the repo is rejected."""
        assert (
            catalog.resolve_pull_target(
                "owner/repo/../escape/m.gguf", hf_client=get_services().hf_client
            )
            is None
        )

    def test_explicit_quant_overrides_featured_default(self) -> None:
        """F5: naming a specific .gguf on a featured repo pins that exact quant.

        The featured entry for the repo pins a default quant; an explicit
        filename must win (HF-first) instead of being overridden.
        """
        featured = catalog.resolve_pull_target(
            "Qwen/Qwen3-8B-GGUF", hf_client=get_services().hf_client
        )
        assert featured is not None
        explicit_ref = "Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"
        entry = catalog.resolve_pull_target(explicit_ref, hf_client=get_services().hf_client)
        assert entry is not None
        assert entry.gguf_filename == "Qwen3-8B-Q4_K_M.gguf"
        assert entry.gguf_filename != featured.gguf_filename


class TestSplitShardFilenames:
    def test_single_file_returns_itself(self) -> None:
        assert catalog.refs.split_shard_filenames("model-Q4_K_M.gguf") == ["model-Q4_K_M.gguf"]

    def test_split_returns_every_part_in_order(self) -> None:
        parts = catalog.refs.split_shard_filenames("Q4_K_M/M-Q4_K_M-00001-of-00003.gguf")
        assert parts == [
            "Q4_K_M/M-Q4_K_M-00001-of-00003.gguf",
            "Q4_K_M/M-Q4_K_M-00002-of-00003.gguf",
            "Q4_K_M/M-Q4_K_M-00003-of-00003.gguf",
        ]


@pytest.fixture
def repo_lists_no_projector(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Hub listing names no projector, so a model download stays one file."""
    monkeypatch.setattr(catalog.download, "_resolve_mmproj_filename", lambda repo, pat: None)


@pytest.mark.usefixtures("repo_lists_no_projector")
class TestSplitShardDownload:
    def test_fetches_all_shards_and_finalizes_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A split GGUF pulls every shard, and on_complete fires once after the set."""
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_EMBEDDING[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: "m-00001-of-00002.gguf"
        )
        requested: list[str] = []

        def fake(**kwargs: Any) -> str:
            requested.append(kwargs["filename"])
            return _fake_download(**kwargs)

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake)
        completed: list[Path] = []
        download_model(entry, on_complete=lambda _e, p: completed.append(p), engine=LLAMA)

        assert requested == ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]
        assert len(completed) == 1  # manifest write only after the full set is on disk

    def test_reports_every_shard_it_resolves_before_transferring(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Resolving the shards is all a watcher can see before the first bytes.

        Each probe names the cache blob the shard writes, which is how the
        parent knows whose temporary file it may clear after a stall.
        """
        entry = PICKS_EMBEDDING[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: "m-00001-of-00003.gguf"
        )
        monkeypatch.setattr(
            catalog.download,
            "fetch_remote_file",
            lambda repo, name: catalog.download.RemoteFile(size=100, blob=f"blob-{name}"),
        )
        monkeypatch.setattr("huggingface_hub.hf_hub_download", _fake_download)
        probes: list[str | None] = []

        catalog.download.fetch_model_files(
            entry, tmp_path, None, on_probe=probes.append, engine=LLAMA
        )

        # The plan resolves each shard once, before the first transfer.
        assert probes == [f"blob-m-0000{n}-of-00003.gguf" for n in (1, 2, 3)]


@pytest.mark.usefixtures("repo_lists_no_projector")
class TestDownloadModel:
    def test_returns_existing_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_EMBEDDING[0]
        existing = tmp_path / entry.gguf_filename
        content = b"fake model"
        existing.write_bytes(content)
        # Cached file matches HF-reported size: accepted as complete, no re-download.
        monkeypatch.setattr(
            catalog.download,
            "fetch_remote_file",
            lambda repo, name: catalog.download.RemoteFile(size=len(content), blob="abc123"),
        )
        result = download_model(entry, engine=LLAMA)
        assert result == existing

    def test_stale_file_rejected_when_hub_reports_file_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A nonexistent repo file fails the pull; a stale local copy must not pass as it."""
        from huggingface_hub.errors import RemoteEntryNotFoundError

        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_EMBEDDING[0]
        (tmp_path / entry.gguf_filename).write_bytes(b"stale")

        def _missing(*_a: Any, **_kw: Any) -> tuple[int | None, str | None]:
            raise RemoteEntryNotFoundError("Entry Not Found", response=MagicMock())

        monkeypatch.setattr(catalog.download, "_hf_file_metadata", _missing)

        def _no_transfer(**kwargs: Any) -> str:
            raise AssertionError("transfer must not start for a nonexistent file")

        monkeypatch.setattr("huggingface_hub.hf_hub_download", _no_transfer)
        with pytest.raises(RuntimeError, match="does not exist in"):
            download_model(entry, engine=LLAMA)

    def test_missing_file_fails_before_transfer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The size preflight surfaces the Hub's 404 before any bytes move."""
        from huggingface_hub.errors import RemoteEntryNotFoundError

        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_EMBEDDING[0]

        def _missing(*_a: Any, **_kw: Any) -> tuple[int | None, str | None]:
            raise RemoteEntryNotFoundError("Entry Not Found", response=MagicMock())

        monkeypatch.setattr(catalog.download, "_hf_file_metadata", _missing)

        def _no_transfer(**kwargs: Any) -> str:
            raise AssertionError("transfer must not start for a nonexistent file")

        monkeypatch.setattr("huggingface_hub.hf_hub_download", _no_transfer)
        with pytest.raises(RuntimeError, match="does not exist in"):
            download_model(entry, engine=LLAMA)

    def test_existing_file_calls_progress_callback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When model already exists, on_progress is called with 100%."""
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_EMBEDDING[0]
        existing = tmp_path / entry.gguf_filename
        content = b"fake model"
        existing.write_bytes(content)
        monkeypatch.setattr(
            catalog.download,
            "fetch_remote_file",
            lambda repo, name: catalog.download.RemoteFile(size=len(content), blob="abc123"),
        )

        progress_calls: list[tuple[int, int]] = []

        def on_progress(downloaded: int, total: int) -> None:
            progress_calls.append((downloaded, total))

        download_model(entry, on_progress=on_progress, engine=LLAMA)
        assert len(progress_calls) == 1
        assert progress_calls[0][0] == progress_calls[0][1]

    def test_tqdm_class_callback_invoked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """tqdm_class-based callback is invoked during download."""
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_EMBEDDING[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: e.gguf_filename
        )

        def fake_download(**kwargs: Any) -> str:
            result = _fake_download(**kwargs)
            tqdm_class = kwargs.get("tqdm_class")
            if tqdm_class:
                bar = tqdm_class(total=1000)
                bar.update(100)
                bar.update(100)
                bar.close()
            return result

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)

        progress_calls: list[tuple[int, int | None]] = []

        def on_progress(downloaded: int, total: int | None) -> None:
            progress_calls.append((downloaded, total))

        download_model(entry, on_progress=on_progress, engine=LLAMA)
        assert len(progress_calls) >= 1

    def test_creates_models_dir(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        models_dir = tmp_path / "models"
        monkeypatch.setattr(cfg, "models_dir", models_dir)
        entry = PICKS_EMBEDDING[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: e.gguf_filename
        )

        monkeypatch.setattr("huggingface_hub.hf_hub_download", _fake_download)
        result = download_model(entry, engine=LLAMA)
        assert result.exists()

    def test_calls_progress_callback(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_EMBEDDING[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: e.gguf_filename
        )

        progress_calls: list[tuple[int, int | None]] = []

        def fake_with_progress(**kwargs: Any) -> str:
            tqdm_class = kwargs.get("tqdm_class")
            if tqdm_class:
                bar = tqdm_class(total=1000)
                bar.update(500)
                bar.update(500)
                bar.close()
            return _fake_download(**kwargs)

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_with_progress)

        def on_progress(downloaded: int, total: int | None) -> None:
            progress_calls.append((downloaded, total))

        download_model(entry, on_progress=on_progress, engine=LLAMA)
        # 2 tqdm updates + 1 final 100% call from download_model
        assert len(progress_calls) == 3
        assert progress_calls[-1] == (100, 100)

    def test_gated_repo_raises_permission_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_EMBEDDING[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: e.gguf_filename
        )

        from huggingface_hub.utils import GatedRepoError

        def fake_download(**kwargs: Any) -> str:
            raise GatedRepoError("Gated repo", response=MagicMock())

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
        with pytest.raises(PermissionError, match="requires HuggingFace authentication"):
            download_model(entry, engine=LLAMA)

    def test_task_cancelled_propagates_unwrapped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """TaskCancelledError from the progress callback must bubble up as-is.

        Regression test for bb-nis1: catalog.py used to wrap TaskCancelledError in
        a generic RuntimeError via its 'except Exception' block, causing
        cancelled downloads to land as FAILED instead of CANCELLED in the
        Task Center.
        """
        from lilbee.runtime.cancellation import TaskCancelledError

        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_EMBEDDING[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: e.gguf_filename
        )

        def fake_download(**kwargs: Any) -> str:
            raise TaskCancelledError

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
        with pytest.raises(TaskCancelledError):
            download_model(entry, engine=LLAMA)

    def test_repo_not_found_raises_runtime_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_EMBEDDING[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: e.gguf_filename
        )

        from huggingface_hub.utils import RepositoryNotFoundError

        def fake_download(**kwargs: Any) -> str:
            raise RepositoryNotFoundError("Not found", response=MagicMock())

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
        with pytest.raises(RuntimeError, match="not found on HuggingFace"):
            download_model(entry, engine=LLAMA)

    def test_unexpected_exception_is_wrapped_with_type_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An error class the translator doesn't special-case is wrapped in a
        RuntimeError that names the original exception type, not leaked raw."""
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_EMBEDDING[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: e.gguf_filename
        )

        def fake_download(**kwargs: Any) -> str:
            raise KeyError("missing sibling")

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
        with pytest.raises(RuntimeError, match=r"Failed to download.*KeyError"):
            download_model(entry, engine=LLAMA)


def _bonsai_header(name: str) -> GgufHeader:
    """Headers for the mixed-architecture repo shape: weights, projector, drafter."""
    if "mmproj" in name:
        return GgufHeader(architecture="clip", file_type="mmproj")
    if "dspark" in name:
        return GgufHeader(architecture="dspark", file_type="model")
    if "inkling" in name:
        return GgufHeader(architecture="inkling", file_type="model")
    return GgufHeader(architecture="qwen35", file_type="model")


def _stub_listing(
    monkeypatch: pytest.MonkeyPatch,
    *names: str,
    error: Exception | None = None,
    tags: tuple[str, ...] = (),
) -> None:
    """Answer the Hub listing with *names* and *tags*, or raise *error*, through the Hub client."""
    from huggingface_hub import HfApi

    def model_info(self: HfApi, repo_id: str, **_kw: object) -> SimpleNamespace:
        if error is not None:
            raise error
        return SimpleNamespace(
            siblings=[RepoSibling(rfilename=name) for name in names], tags=list(tags)
        )

    monkeypatch.setattr(HfApi, "model_info", model_info)


def _hub_http_error(status: int, error_code: str | None = None) -> Exception:
    """The error the Hub client raises for *status*, mapped by its own X-Error-Code reading."""
    import httpx2
    from huggingface_hub.utils import hf_raise_for_status

    headers = {"X-Error-Code": error_code} if error_code else {}
    request = httpx2.Request("GET", "https://huggingface.co/api/models/acme/model")
    response = httpx2.Response(status, headers=headers, request=request)
    try:
        hf_raise_for_status(response)
    except Exception as exc:
        return exc
    raise AssertionError(f"status {status} raised nothing")


class TestResolveFilename:
    """The pull path resolves a repo to the file whose header says it is the model."""

    @staticmethod
    def _siblings(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
        _stub_listing(monkeypatch, *names)

    @staticmethod
    def _headers(
        monkeypatch: pytest.MonkeyPatch,
        lookup: Callable[[str], GgufHeader] | None = None,
    ) -> None:
        """Stub the per-file header probe; *lookup* maps a filename to its header."""

        def _header(_repo: str, name: str) -> GgufHeader:
            if lookup is None:
                return GgufHeader(architecture="llama", file_type="model")
            return lookup(name)

        monkeypatch.setattr(catalog.download, "file_header", _header)

    def test_exact_filename(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._headers(monkeypatch)
        entry = PICKS_EMBEDDING[0]
        assert catalog.resolve_filename(entry, engine=LLAMA) == entry.gguf_filename

    def test_wildcard_match(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._headers(monkeypatch)
        self._siblings(monkeypatch, "Qwen3-0.6B-Q4_K_M.gguf", "Qwen3-0.6B-Q8_0.gguf")
        assert catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA) == "Qwen3-0.6B-Q4_K_M.gguf"

    def test_projector_labelled_q8_does_not_win(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A repo whose only preferred-quant file is its projector resolves to the weights."""
        self._headers(monkeypatch, _bonsai_header)
        self._siblings(
            monkeypatch,
            "Bonsai-27B-mmproj-Q8_0.gguf",
            "Bonsai-27B-Q2_0.gguf",
            "Bonsai-27B-F16.gguf",
        )
        assert catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA) == "Bonsai-27B-Q2_0.gguf"

    def test_named_file_rejected_by_header_reresolves(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A catalog row naming the projector re-resolves instead of pulling it."""
        entry = replace(PICKS_CHAT[0], gguf_filename="Bonsai-27B-mmproj-Q8_0.gguf")
        self._headers(monkeypatch, _bonsai_header)
        self._siblings(monkeypatch, "Bonsai-27B-mmproj-Q8_0.gguf", "Bonsai-27B-Q2_0.gguf")
        assert catalog.resolve_filename(entry, engine=LLAMA) == "Bonsai-27B-Q2_0.gguf"

    def test_unsupported_architecture_is_skipped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A speculative-decoding drafter on an unsupported arch never wins."""
        self._headers(monkeypatch, _bonsai_header)
        self._siblings(monkeypatch, "Bonsai-27B-dspark-Q4_1.gguf", "Bonsai-27B-Q2_g64.gguf")
        assert catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA) == "Bonsai-27B-Q2_g64.gguf"

    def test_projector_only_repo_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A repo holding nothing but a projector has no weights to install."""
        self._headers(monkeypatch, _bonsai_header)
        self._siblings(monkeypatch, "Bonsai-27B-mmproj-Q8_0.gguf")
        with pytest.raises(RuntimeError, match="No GGUF model weights found"):
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)

    def test_unsupported_arch_still_resolves_for_the_arch_guard(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Refusing here would report a generic error and break --allow-unsupported."""
        self._headers(monkeypatch, _bonsai_header)
        self._siblings(monkeypatch, "inkling-Q4_K_M.gguf", "mmproj-BF16.gguf")
        assert catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA) == "inkling-Q4_K_M.gguf"

    @staticmethod
    def _refusing(*refused: str) -> tuple[Callable[[str, str], None], list[tuple[str, str]]]:
        """An engine verdict that refuses each file in *refused* and records every ask."""
        asked: list[tuple[str, str]] = []

        def can_load(repo: str, name: str) -> None:
            asked.append((repo, name))
            if name in refused:
                raise UnsupportedQuantError(name, "IQ1_S")

        return can_load, asked

    def test_engine_refusal_moves_the_pull_to_the_next_file(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A packing the engine cannot read loses to one it can."""
        self._headers(monkeypatch)
        self._siblings(monkeypatch, "Qwen3-0.6B-Q4_K_M.gguf", "Qwen3-0.6B-Q8_0.gguf")
        can_load, asked = self._refusing("Qwen3-0.6B-Q4_K_M.gguf")
        chosen = catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA, can_load=can_load)
        assert chosen == "Qwen3-0.6B-Q8_0.gguf"
        repo = PICKS_CHAT[0].hf_repo
        assert asked == [(repo, "Qwen3-0.6B-Q4_K_M.gguf"), (repo, "Qwen3-0.6B-Q8_0.gguf")]

    def test_engine_accepting_the_best_file_stops_the_search(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._headers(monkeypatch)
        self._siblings(monkeypatch, "Qwen3-0.6B-Q4_K_M.gguf", "Qwen3-0.6B-Q8_0.gguf")
        can_load, asked = self._refusing()
        chosen = catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA, can_load=can_load)
        assert chosen == "Qwen3-0.6B-Q4_K_M.gguf"
        assert asked == [(PICKS_CHAT[0].hf_repo, "Qwen3-0.6B-Q4_K_M.gguf")]

    def test_every_file_refused_raises_the_first_refusal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The user reads the refusal of the best-ranked file, not the last one tried."""
        self._headers(monkeypatch)
        self._siblings(monkeypatch, "Qwen3-0.6B-Q4_K_M.gguf", "Qwen3-0.6B-Q8_0.gguf")
        can_load, asked = self._refusing("Qwen3-0.6B-Q4_K_M.gguf", "Qwen3-0.6B-Q8_0.gguf")
        with pytest.raises(UnsupportedQuantError) as raised:
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA, can_load=can_load)
        assert raised.value.ref == "Qwen3-0.6B-Q4_K_M.gguf"
        assert len(asked) == 2

    def test_engine_is_not_asked_about_files_the_header_rules_out(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A projector and an unsupported architecture never reach the expensive verdict."""
        self._headers(monkeypatch, _bonsai_header)
        self._siblings(
            monkeypatch,
            "Bonsai-27B-mmproj-Q8_0.gguf",
            "Bonsai-27B-dspark-Q4_1.gguf",
            "Bonsai-27B-Q2_g64.gguf",
        )
        can_load, asked = self._refusing()
        chosen = catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA, can_load=can_load)
        assert chosen == "Bonsai-27B-Q2_g64.gguf"
        assert asked == [(PICKS_CHAT[0].hf_repo, "Bonsai-27B-Q2_g64.gguf")]

    def test_supported_file_beats_a_better_ranked_unsupported_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unsupported architecture only wins when no later file is supported."""
        self._headers(monkeypatch, _bonsai_header)
        self._siblings(monkeypatch, "inkling-Q4_K_M.gguf", "Bonsai-27B-Q2_0.gguf")
        can_load, asked = self._refusing()
        chosen = catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA, can_load=can_load)
        assert chosen == "Bonsai-27B-Q2_0.gguf"
        assert asked == [(PICKS_CHAT[0].hf_repo, "Bonsai-27B-Q2_0.gguf")]

    def test_unsupported_architecture_outranks_an_engine_refusal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With nothing loadable, the architecture guard still gets the best unsupported file."""
        self._headers(
            monkeypatch,
            lambda name: GgufHeader(
                architecture="inkling" if name.startswith("inkling") else "qwen35",
                file_type="model",
            ),
        )
        self._siblings(monkeypatch, "inkling-Q4_K_M.gguf", "inkling-Q8_0.gguf", "m-Q2_K.gguf")
        can_load, _ = self._refusing("m-Q2_K.gguf")
        chosen = catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA, can_load=can_load)
        assert chosen == "inkling-Q4_K_M.gguf"

    def test_named_file_is_returned_without_a_listing_or_an_engine_verdict(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A catalog row naming a real model file pulls it as named."""
        self._headers(monkeypatch)
        _stub_listing(monkeypatch, error=httpx.ConnectError("x"))
        can_load, asked = self._refusing("exact.gguf")
        entry = replace(PICKS_CHAT[0], gguf_filename="exact.gguf")
        assert catalog.resolve_filename(entry, engine=LLAMA, can_load=can_load) == "exact.gguf"
        assert asked == []

    def test_named_file_header_is_read_from_the_entry_repo(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The header that vets a named file comes from the repo the pull fetches it from."""
        probed: list[tuple[str, str]] = []

        def header(repo: str, name: str) -> GgufHeader:
            probed.append((repo, name))
            return GgufHeader(architecture="llama", file_type="model")

        monkeypatch.setattr(catalog.download, "file_header", header)
        entry = replace(PICKS_CHAT[0], gguf_filename="exact.gguf")
        assert catalog.resolve_filename(entry, engine=LLAMA) == "exact.gguf"
        assert probed == [(entry.hf_repo, "exact.gguf")]

    def test_listed_file_headers_are_read_from_the_entry_repo(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each candidate is vetted by its own header, read from the repo it is listed in."""
        probed: list[tuple[str, str]] = []

        def header(repo: str, name: str) -> GgufHeader:
            probed.append((repo, name))
            return _bonsai_header(name)

        monkeypatch.setattr(catalog.download, "file_header", header)
        self._siblings(monkeypatch, "Bonsai-27B-mmproj-Q8_0.gguf", "Bonsai-27B-Q2_0.gguf")
        chosen = catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)
        assert chosen == "Bonsai-27B-Q2_0.gguf"
        repo = PICKS_CHAT[0].hf_repo
        assert probed
        assert {r for r, _ in probed} == {repo}
        assert {n for _, n in probed} == {"Bonsai-27B-mmproj-Q8_0.gguf", "Bonsai-27B-Q2_0.gguf"}

    def test_named_wildcard_is_never_probed_as_a_file(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pattern is not a file name: the header probe sees only listed files."""
        probed: list[str] = []

        def lookup(name: str) -> GgufHeader:
            probed.append(name)
            return GgufHeader(architecture="llama", file_type="model")

        self._headers(monkeypatch, lookup)
        self._siblings(monkeypatch, "Qwen3-0.6B-Q4_K_M.gguf")
        chosen = catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)
        assert chosen == "Qwen3-0.6B-Q4_K_M.gguf"
        assert probed == ["Qwen3-0.6B-Q4_K_M.gguf"]

    def test_wildcard_no_match_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._headers(monkeypatch)
        self._siblings(monkeypatch, "something-else.bin")
        with pytest.raises(RuntimeError, match="No GGUF model weights found"):
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)

    def test_safetensors_only_repo_names_the_folder_pull(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._headers(monkeypatch)
        self._siblings(monkeypatch, "config.json", "model.safetensors", "tokenizer.json")
        with pytest.raises(RuntimeError) as raised:
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)
        repo = PICKS_CHAT[0].hf_repo
        assert str(raised.value) == (
            f"No GGUF model weights found in {repo}. It holds safetensors weights: "
            f"pull them with 'lilbee model pull {repo}#safetensors' "
            "(or POST /api/models/pull)."
        )

    def test_mlx_repo_names_the_mlx_pull(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An MLX repo lists plain safetensors files; only the Hub tag says it is MLX."""
        self._headers(monkeypatch)
        _stub_listing(
            monkeypatch,
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            tags=("mlx", "safetensors"),
        )
        with pytest.raises(RuntimeError) as raised:
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)
        repo = PICKS_CHAT[0].hf_repo
        assert str(raised.value) == (
            f"No GGUF model weights found in {repo}. It holds mlx weights: "
            f"pull them with 'lilbee model pull {repo}#mlx' (or POST /api/models/pull)."
        )

    def test_lora_adapter_repo_is_not_told_to_pull_a_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._headers(monkeypatch)
        self._siblings(monkeypatch, "adapter_config.json", "adapter_model.safetensors")
        with pytest.raises(RuntimeError) as raised:
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)
        assert str(raised.value) == (
            f"No GGUF model weights found in {PICKS_CHAT[0].hf_repo}. It holds a LoRA adapter, "
            "not a model. Pull the base model it was trained from instead."
        )

    def test_lora_adapter_repo_names_its_base_model_from_the_tags(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._headers(monkeypatch)
        _stub_listing(
            monkeypatch,
            "adapter_config.json",
            "adapter_model.safetensors",
            tags=("peft", "base_model:adapter:acme/base-7B"),
        )
        with pytest.raises(RuntimeError, match=r"Pull acme/base-7B instead\.$"):
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)

    def test_lora_adapter_repo_names_every_base_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._headers(monkeypatch)
        _stub_listing(
            monkeypatch,
            "adapter_config.json",
            "adapter_model.safetensors",
            tags=("base_model:adapter:b/two", "base_model:adapter:a/one", "peft"),
        )
        with pytest.raises(RuntimeError, match=r"Pull b/two or a/one instead\.$"):
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)

    @pytest.mark.parametrize(
        ("names", "expected"),
        [
            # Only a root adapter_model*.safetensors beside adapter_config.json is an adapter.
            (("adapter_config.json", "model.safetensors"), "#safetensors'"),
            (("adapter_model.safetensors",), "#safetensors'"),
            (("adapter_config.json", "adapter_model.safetensors", "sub/model.safetensors"), "LoRA"),
        ],
    )
    def test_adapter_shape_is_told_apart_from_a_model(
        self, monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...], expected: str
    ) -> None:
        self._headers(monkeypatch)
        self._siblings(monkeypatch, *names)
        with pytest.raises(RuntimeError) as raised:
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)
        assert expected in str(raised.value)

    def test_gated_tags_leave_the_plain_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A 401 on the tag read is not an error of its own: the refusal still names no ref."""
        from huggingface_hub import HfApi

        answers: list[object] = [
            SimpleNamespace(siblings=[RepoSibling(rfilename="model.safetensors")], tags=[]),
            _hub_http_error(401, "GatedRepo"),
        ]

        def model_info(self: HfApi, repo_id: str, **_kw: object) -> SimpleNamespace:
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer  # type: ignore[return-value]

        self._headers(monkeypatch)
        monkeypatch.setattr(HfApi, "model_info", model_info)
        with pytest.raises(RuntimeError) as raised:
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)
        assert str(raised.value) == f"No GGUF model weights found in {PICKS_CHAT[0].hf_repo}"

    def test_hub_reads_carry_the_timeout_and_the_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from huggingface_hub import HfApi

        from lilbee.catalog import download

        calls: list[dict[str, object]] = []

        def model_info(self: HfApi, repo_id: str, **kw: object) -> SimpleNamespace:
            calls.append(kw)
            return SimpleNamespace(siblings=[RepoSibling(rfilename="model.safetensors")], tags=[])

        monkeypatch.setattr(download, "hf_token", lambda: "tok")
        self._headers(monkeypatch)
        monkeypatch.setattr(HfApi, "model_info", model_info)
        with pytest.raises(RuntimeError):
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)
        assert len(calls) == 2
        assert all(c == {"timeout": download.DEFAULT_TIMEOUT, "token": "tok"} for c in calls)

    def test_gated_listing_says_how_to_authenticate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._headers(monkeypatch)
        _stub_listing(monkeypatch, error=_hub_http_error(401, "GatedRepo"))
        with pytest.raises(PermissionError) as raised:
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)
        assert str(raised.value) == (
            f"{PICKS_CHAT[0].hf_repo} requires HuggingFace authentication. "
            "Run `lilbee login`, run `/login` in the TUI, or set the HF_TOKEN variable. "
            "A running TUI must restart to read HF_TOKEN. "
            "Then request access on the repo page."
        )

    @pytest.mark.parametrize(
        ("status", "error_code"), [(401, None), (401, "RepoNotFound"), (404, "RepoNotFound")]
    )
    def test_a_missing_or_private_repo_without_a_token_names_the_token(
        self, monkeypatch: pytest.MonkeyPatch, status: int, error_code: str | None
    ) -> None:
        """Only X-Error-Code GatedRepo reads as gated; an unmarked 401 may still be a gated repo."""
        from lilbee.catalog import download

        monkeypatch.setattr(download, "hf_token", lambda: None)
        self._headers(monkeypatch)
        _stub_listing(monkeypatch, error=_hub_http_error(status, error_code))
        with pytest.raises(download.ListingFailedError) as raised:
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)
        assert str(raised.value) == (
            f"Repository {PICKS_CHAT[0].hf_repo!r} is missing, private or gated on HuggingFace. "
            "Set HF_TOKEN to get access if it exists."
        )

    @pytest.mark.parametrize(
        ("status", "error_code"), [(401, None), (401, "RepoNotFound"), (404, "RepoNotFound")]
    )
    def test_a_missing_or_private_repo_with_a_token_says_no_access(
        self, monkeypatch: pytest.MonkeyPatch, status: int, error_code: str | None
    ) -> None:
        from lilbee.catalog import download

        monkeypatch.setattr(download, "hf_token", lambda: "tok")
        self._headers(monkeypatch)
        _stub_listing(monkeypatch, error=_hub_http_error(status, error_code))
        with pytest.raises(download.ListingFailedError) as raised:
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)
        assert str(raised.value) == (
            f"Repository {PICKS_CHAT[0].hf_repo!r} not found on HuggingFace, "
            "or your token has no access."
        )

    def test_a_403_with_the_gated_code_is_gated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._headers(monkeypatch)
        _stub_listing(monkeypatch, error=_hub_http_error(403, "GatedRepo"))
        with pytest.raises(PermissionError, match="requires HuggingFace authentication"):
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)

    @pytest.mark.parametrize("status", [403, 404])
    def test_an_unmarked_403_or_404_is_a_failed_listing(
        self, monkeypatch: pytest.MonkeyPatch, status: int
    ) -> None:
        self._headers(monkeypatch)
        _stub_listing(monkeypatch, error=_hub_http_error(status))
        with pytest.raises(catalog.download.ListingFailedError, match="Cannot query files"):
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)

    def test_unreadable_tags_leave_the_plain_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A tag read that fails cannot tell MLX from safetensors, so the refusal names nothing."""
        from huggingface_hub import HfApi

        answers: list[object] = [
            SimpleNamespace(siblings=[RepoSibling(rfilename="model.safetensors")], tags=[]),
            _hub_http_error(500),
        ]

        def model_info(self: HfApi, repo_id: str, **_kw: object) -> SimpleNamespace:
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer  # type: ignore[return-value]

        self._headers(monkeypatch)
        monkeypatch.setattr(HfApi, "model_info", model_info)
        with pytest.raises(RuntimeError) as raised:
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)
        assert str(raised.value) == f"No GGUF model weights found in {PICKS_CHAT[0].hf_repo}"

    def test_the_listing_is_asked_for_the_entry_repo(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from huggingface_hub import HfApi

        asked: list[str] = []

        def model_info(self: HfApi, repo_id: str, **_kw: object) -> SimpleNamespace:
            asked.append(repo_id)
            return SimpleNamespace(siblings=[RepoSibling(rfilename="model.safetensors")], tags=[])

        self._headers(monkeypatch)
        monkeypatch.setattr(HfApi, "model_info", model_info)
        with pytest.raises(RuntimeError, match="No GGUF model weights found"):
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)
        assert set(asked) == {PICKS_CHAT[0].hf_repo}

    def test_incomplete_safetensors_shards_still_name_the_folder_pull(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._headers(monkeypatch)
        self._siblings(monkeypatch, "model-00001-of-00002.safetensors")
        with pytest.raises(RuntimeError, match="#safetensors'"):
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)

    def test_repo_without_any_weights_names_no_folder_pull(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._headers(monkeypatch)
        self._siblings(monkeypatch, "config.json", "pytorch_model.bin")
        with pytest.raises(RuntimeError) as raised:
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)
        assert str(raised.value) == f"No GGUF model weights found in {PICKS_CHAT[0].hf_repo}"

    def test_wildcard_api_error_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _stub_listing(monkeypatch, error=httpx.ConnectError("x"))
        with pytest.raises(RuntimeError, match="Cannot query files"):
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)

    def test_wildcard_http_error_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _stub_listing(monkeypatch, error=_hub_http_error(500))
        with pytest.raises(RuntimeError, match="Cannot query files"):
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)

    def test_wildcard_401_raises_permission_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """HTTP 401 response raises PermissionError with auth message."""
        _stub_listing(monkeypatch, error=_hub_http_error(401, "GatedRepo"))
        with pytest.raises(PermissionError, match="requires HuggingFace authentication"):
            catalog.resolve_filename(PICKS_CHAT[0], engine=LLAMA)


class TestQuantLabel:
    @pytest.mark.parametrize(
        ("filename", "expected"),
        [
            ("model-Q4_K_M.gguf", "Q4_K_M"),
            ("Q4_K_M/model-Q4_K_M-00001-of-00002.gguf", "Q4_K_M"),
            ("model-IQ4_XS.gguf", "IQ4_XS"),
            ("mmproj-model-f16.gguf", "F16"),
            ("model-bf16.gguf", "BF16"),
            ("Ternary-Bonsai-27B-Q2_g64.gguf", "Q2_G64"),
            ("Falcon3-7B-TQ1_0.gguf", "TQ1_0"),
            ("gpt-oss-20b-MXFP4.gguf", "MXFP4"),
            ("Qwen3-30B-A3B.gguf", ""),
        ],
    )
    def test_reads_the_labelled_segment(self, filename: str, expected: str) -> None:
        assert quant_label(filename) == expected

    def test_every_quantized_ggml_type_is_a_label(self) -> None:
        """A label stating no bit width is still a quant, so ggml names the set."""
        unread = [name for name in _ggml_quant_rates() if quant_label(f"m-{name}.gguf") != name]
        assert not unread, f"ggml quant types no label reads: {unread}"

    def test_a_scalar_ggml_type_is_not_a_quant_label(self) -> None:
        """One weight per block is unquantized, so ``I8`` must not read as a quant."""
        assert quant_label("m-I8.gguf") == ""
        assert quant_label("m-I32.gguf") == ""

    def test_label_must_be_a_whole_segment(self) -> None:
        """``F16`` inside ``BF16`` and ``Q8_0`` inside a longer word are not labels."""
        assert quant_label("model-BF16.gguf") == "BF16"
        assert quant_label("modelQ8_0x.gguf") == ""


class TestRankGgufCandidates:
    def test_prefers_q4_k_m(self) -> None:
        files = ["model-Q8_0.gguf", "model-Q4_K_M.gguf", "model-Q5_K_M.gguf"]
        assert rank_gguf_candidates(files) == [
            "model-Q4_K_M.gguf",
            "model-Q5_K_M.gguf",
            "model-Q8_0.gguf",
        ]

    def test_unrecognized_quant_outranks_unquantized(self) -> None:
        """An exotic pack beats the F16 reference copy, which is many times its size."""
        files = ["Ternary-Bonsai-8B-F16.gguf", "Ternary-Bonsai-8B-Q2_0.gguf"]
        assert rank_gguf_candidates(files) == [
            "Ternary-Bonsai-8B-Q2_0.gguf",
            "Ternary-Bonsai-8B-F16.gguf",
        ]

    def test_collapses_split_shards_to_the_first_part(self) -> None:
        files = [
            "Q4_K_M/M-Q4_K_M-00001-of-00002.gguf",
            "Q4_K_M/M-Q4_K_M-00002-of-00002.gguf",
        ]
        assert rank_gguf_candidates(files) == ["Q4_K_M/M-Q4_K_M-00001-of-00002.gguf"]

    def test_drops_non_gguf_files(self) -> None:
        assert rank_gguf_candidates(["README.md", "config.json"]) == []


class TestIsBareHfRepo:
    @pytest.mark.parametrize("value", ["Qwen/Qwen3-8B-GGUF", "bartowski/SmolLM2-360M-GGUF"])
    def test_accepts_bare_repos(self, value: str) -> None:
        assert is_bare_hf_repo(value) is True

    @pytest.mark.parametrize(
        "value",
        ["Qwen/Qwen3-8B-GGUF/q4.gguf", "Qwen/file.gguf", "qwen3:0.6b", "a/b/c", ""],
    )
    def test_rejects_other_shapes(self, value: str) -> None:
        assert is_bare_hf_repo(value) is False


class TestTaskToPipeline:
    def test_chat(self) -> None:
        assert _query.task_to_pipeline("chat") == (("text-generation",), None)

    def test_embedding(self) -> None:
        expected = (("feature-extraction", "sentence-similarity"), "sentence-transformers")
        assert _query.task_to_pipeline("embedding") == expected

    def test_vision(self) -> None:
        expected = (("image-text-to-text", "image-to-text"), None)
        assert _query.task_to_pipeline("vision") == expected

    def test_rerank(self) -> None:
        expected = (("text-classification", "text-ranking"), None)
        assert _query.task_to_pipeline("rerank") == expected

    def test_unknown(self) -> None:
        assert _query.task_to_pipeline("unknown") == (("text-generation",), None)

    def test_none(self) -> None:
        assert _query.task_to_pipeline(None) == (("text-generation",), None)


class TestHfRowsMergeTags:
    @staticmethod
    def _row(repo: str, downloads: int) -> CatalogModel:
        return CatalogModel(
            hf_repo=repo,
            gguf_filename="*.gguf",
            size_gb=1.0,
            min_ram_gb=2.0,
            description="",
            featured=False,
            downloads=downloads,
            task="embedding",
        )

    def test_embedding_search_finds_a_repo_only_the_second_tag_lists(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """nomic-embed-text-v1.5 carries sentence-similarity, invisible to one tag."""
        nomic = self._row("nomic-ai/nomic-embed-text-v1.5-GGUF", 155590)
        stub_hf_listing(monkeypatch, {"sentence-similarity": [nomic]})
        result = get_catalog(
            task=ModelTask.EMBEDDING, search="nomic-embed-text", hf_client=get_services().hf_client
        )
        assert "nomic-ai/nomic-embed-text-v1.5-GGUF" in [m.hf_repo for m in result.models]

    def test_rows_order_by_downloads_across_tags(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub_hf_listing(
            monkeypatch,
            {
                "feature-extraction": [self._row("a/low-GGUF", 100)],
                "sentence-similarity": [self._row("b/high-GGUF", 9000)],
            },
        )
        rows = list(
            _query._HfScan(
                ModelTask.EMBEDDING, "", [ModelFormat.GGUF], hf_client=get_services().hf_client
            ).rows()
        )
        assert [m.hf_repo for m in rows] == ["b/high-GGUF", "a/low-GGUF"]

    def test_rows_dedupe_a_repo_listed_under_both_tags(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dupe = self._row("a/dupe-GGUF", 500)
        stub_hf_listing(monkeypatch, {"feature-extraction": [dupe], "sentence-similarity": [dupe]})
        rows = list(
            _query._HfScan(
                ModelTask.EMBEDDING, "", [ModelFormat.GGUF], hf_client=get_services().hf_client
            ).rows()
        )
        assert [m.hf_repo for m in rows] == ["a/dupe-GGUF"]

    def test_rows_follow_cursors_across_pages_of_both_tags(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every row of both tags arrives, interleaved by downloads, across page boundaries."""
        size = _query._HF_SCAN_PAGE_SIZE
        tag_a = [self._row(f"a/r{i:04d}-GGUF", 10 * size - 2 * i) for i in range(size + 5)]
        tag_b = [self._row(f"b/s{i:04d}-GGUF", 10 * size - 2 * i - 1) for i in range(size + 5)]
        calls = stub_hf_listing(
            monkeypatch, {"feature-extraction": tag_a, "sentence-similarity": tag_b}
        )
        rows = list(
            _query._HfScan(
                ModelTask.EMBEDDING, "", [ModelFormat.GGUF], hf_client=get_services().hf_client
            ).rows()
        )
        by_downloads = sorted(tag_a + tag_b, key=lambda m: m.downloads, reverse=True)
        assert [m.hf_repo for m in rows] == [m.hf_repo for m in by_downloads]
        assert sorted(str(c["cursor"]) for c in calls) == [str(size), str(size), "None", "None"]

    def test_rows_stop_at_the_scan_bound(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A tag is read for at most the page cap, so an endless listing cannot spin."""
        size = _query._HF_SCAN_PAGE_SIZE
        pages = _query._HF_SCAN_MAX_PAGES
        endless = [make_test_catalog_model(name=f"Hf{i}") for i in range(size * (pages + 1))]
        calls = stub_hf_listing(monkeypatch, {"text-generation": endless})
        scan = _query._HfScan(
            ModelTask.CHAT, "", [ModelFormat.GGUF], hf_client=get_services().hf_client
        )
        rows = list(scan.rows())
        assert len(rows) == size * pages
        assert len(calls) == pages
        assert scan.truncated is True

    @pytest.mark.parametrize(
        ("past_bound", "truncated"),
        [
            pytest.param(-1, False, id="ends-before-the-bound"),
            pytest.param(0, False, id="ends-exactly-at-the-bound"),
            pytest.param(1, True, id="one-row-past-the-bound"),
        ],
    )
    def test_scan_is_truncated_only_with_rows_past_the_bound(
        self, monkeypatch: pytest.MonkeyPatch, past_bound: int, truncated: bool
    ) -> None:
        bound = _query._HF_SCAN_PAGE_SIZE * _query._HF_SCAN_MAX_PAGES
        rows = [make_test_catalog_model(name=f"Hf{i}") for i in range(bound + past_bound)]
        stub_hf_listing(monkeypatch, {"text-generation": rows})
        scan = _query._HfScan(
            ModelTask.CHAT, "", [ModelFormat.GGUF], hf_client=get_services().hf_client
        )
        assert len(list(scan.rows())) == min(len(rows), bound)
        assert scan.truncated is truncated


class TestCatalogFiltersBeforePaging:
    """A filtered listing pages over matching rows, not over windows of the raw listing."""

    @staticmethod
    def _sparse_listing() -> list[CatalogModel]:
        """600 rows where every 50th row is a large model: 12 matches for size=large."""
        rows = []
        for i in range(600):
            params = 30_000_000_000 if i % 50 == 49 else 1_000_000_000
            rows.append(replace(make_test_catalog_model(name=f"Hf{i:03d}"), params=params))
        return rows

    def test_sparse_filter_returns_full_pages(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub_hf_listing(monkeypatch, {"text-generation": self._sparse_listing()})
        page = get_catalog(
            task=ModelTask.CHAT,
            size=CatalogSize.LARGE,
            featured=False,
            limit=5,
            offset=0,
            hf_client=get_services().hf_client,
        )
        assert [m.hf_repo for m in page.models] == [
            f"test/Hf{i:03d}" for i in (49, 99, 149, 199, 249)
        ]
        assert page.has_more is True

    def test_offset_counts_matching_rows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub_hf_listing(monkeypatch, {"text-generation": self._sparse_listing()})
        page = get_catalog(
            task=ModelTask.CHAT,
            size=CatalogSize.LARGE,
            featured=False,
            limit=5,
            offset=5,
            hf_client=get_services().hf_client,
        )
        assert [m.hf_repo for m in page.models] == [
            f"test/Hf{i:03d}" for i in (299, 349, 399, 449, 499)
        ]
        assert page.has_more is True

    def test_has_more_false_on_the_last_matching_page(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub_hf_listing(monkeypatch, {"text-generation": self._sparse_listing()})
        page = get_catalog(
            task=ModelTask.CHAT,
            size=CatalogSize.LARGE,
            featured=False,
            limit=5,
            offset=10,
            hf_client=get_services().hf_client,
        )
        assert [m.hf_repo for m in page.models] == ["test/Hf549", "test/Hf599"]
        assert page.has_more is False

    def test_has_more_false_on_an_exactly_full_last_page(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub_hf_listing(monkeypatch, {"text-generation": self._sparse_listing()})
        page = get_catalog(
            task=ModelTask.CHAT,
            size=CatalogSize.LARGE,
            featured=False,
            limit=6,
            offset=6,
            hf_client=get_services().hf_client,
        )
        assert len(page.models) == 6
        assert page.has_more is False

    def test_has_more_false_on_an_empty_result(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub_hf_listing(monkeypatch, {"text-generation": self._sparse_listing()})
        page = get_catalog(
            task=ModelTask.CHAT,
            size=CatalogSize.HUGE,
            featured=False,
            limit=5,
            hf_client=get_services().hf_client,
        )
        assert page.models == []
        assert page.has_more is False

    def test_paging_a_sparse_filter_takes_one_request_per_page(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A client paging until the listing ends makes one request per page of matches."""
        stub_hf_listing(monkeypatch, {"text-generation": self._sparse_listing()})
        shown: list[str] = []
        requests = 0
        for offset in range(0, 600, 5):
            page = get_catalog(
                task=ModelTask.CHAT,
                size=CatalogSize.LARGE,
                featured=False,
                limit=5,
                offset=offset,
                hf_client=get_services().hf_client,
            )
            requests += 1
            shown.extend(m.hf_repo for m in page.models)
            if not page.has_more:
                break
        assert requests == 3
        assert shown == [f"test/Hf{i:03d}" for i in range(49, 600, 50)]

    def test_listing_cut_short_by_the_scan_bound_says_so(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Matches past the scan bound are unreachable, so the page reports truncated."""
        bound = _query._HF_SCAN_PAGE_SIZE * _query._HF_SCAN_MAX_PAGES
        rows = [
            replace(
                make_test_catalog_model(name=f"Hf{i:05d}"),
                params=30_000_000_000 if i in (bound - 1, bound + 1) else 1_000_000_000,
            )
            for i in range(bound + 10)
        ]
        stub_hf_listing(monkeypatch, {"text-generation": rows})
        page = get_catalog(
            task=ModelTask.CHAT,
            size=CatalogSize.LARGE,
            featured=False,
            limit=5,
            hf_client=get_services().hf_client,
        )
        assert [m.hf_repo for m in page.models] == [f"test/Hf{bound - 1:05d}"]
        assert page.has_more is False
        assert page.truncated is True

    def test_listing_that_ends_is_not_truncated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub_hf_listing(monkeypatch, {"text-generation": self._sparse_listing()})
        page = get_catalog(
            task=ModelTask.CHAT,
            size=CatalogSize.LARGE,
            featured=False,
            limit=5,
            offset=10,
            hf_client=get_services().hf_client,
        )
        assert page.has_more is False
        assert page.truncated is False

    def test_unfiltered_listing_is_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """With no filter the pages are the picks then the HuggingFace rows in order."""
        stub_hf_listing(monkeypatch, {"text-generation": self._sparse_listing()})
        first = get_catalog(
            task=ModelTask.CHAT, limit=10, offset=0, hf_client=get_services().hf_client
        )
        second = get_catalog(
            task=ModelTask.CHAT, limit=10, offset=10, hf_client=get_services().hf_client
        )
        hf_first = 10 - len(PICKS_CHAT)
        assert [m.hf_repo for m in first.models] == [m.hf_repo for m in PICKS_CHAT] + [
            f"test/Hf{i:03d}" for i in range(hf_first)
        ]
        assert [m.hf_repo for m in second.models] == [
            f"test/Hf{i:03d}" for i in range(hf_first, hf_first + 10)
        ]
        assert second.has_more is True


class TestDedupeModels:
    def test_drops_repeats_keeping_first_order(self) -> None:
        first = make_test_catalog_model(hf_repo="a/first-GGUF")
        second = make_test_catalog_model(hf_repo="b/second-GGUF")
        assert _models.dedupe_models([first, second, first]) == [first, second]

    def test_empty_stays_empty(self) -> None:
        assert _models.dedupe_models([]) == []


class TestPipelineToTask:
    def test_text_generation(self) -> None:
        assert _query.pipeline_to_task("text-generation") == "chat"

    def test_feature_extraction(self) -> None:
        assert _query.pipeline_to_task("feature-extraction") == "embedding"

    def test_image_text_to_text(self) -> None:
        assert _query.pipeline_to_task("image-text-to-text") == "vision"

    def test_image_to_text(self) -> None:
        assert _query.pipeline_to_task("image-to-text") == "vision"

    def test_unknown_defaults_to_chat(self) -> None:
        assert _query.pipeline_to_task("unknown-tag") == "chat"

    def test_empty_defaults_to_chat(self) -> None:
        assert _query.pipeline_to_task("") == "chat"

    def test_text_ranking_maps_to_rerank(self) -> None:
        """HF's canonical cross-encoder pipeline tag is ``text-ranking``."""
        assert _query.pipeline_to_task("text-ranking") == "rerank"

    def test_text_classification_maps_to_rerank(self) -> None:
        """``text-classification`` is the HF tag used by GGUF rerankers."""
        assert _query.pipeline_to_task("text-classification") == "rerank"

    def test_sentence_similarity_maps_to_embedding(self) -> None:
        assert _query.pipeline_to_task("sentence-similarity") == "embedding"


class TestVisionPicks:
    def test_one_vision_pick(self) -> None:
        assert len(PICKS_VISION) == 1
        assert PICKS_VISION[0].task == "vision"


class TestSortModels:
    def test_size_asc(self) -> None:
        models = list(SAMPLE_PICKS)
        sorted_m = _query._sort_models(models, "size_asc")
        sizes = [m.size_gb for m in sorted_m]
        assert sizes == sorted(sizes)

    def test_size_desc(self) -> None:
        models = list(SAMPLE_PICKS)
        sorted_m = _query._sort_models(models, "size_desc")
        sizes = [m.size_gb for m in sorted_m]
        assert sizes == sorted(sizes, reverse=True)

    def test_downloads(self) -> None:
        models = list(SAMPLE_PICKS)
        sorted_m = _query._sort_models(models, "downloads")
        downloads = [m.downloads for m in sorted_m]
        assert downloads == sorted(downloads, reverse=True)

    def test_name_sort(self) -> None:
        models = list(SAMPLE_PICKS)
        sorted_m = _query._sort_models(models, "name")
        names = [m.display_name.lower() for m in sorted_m]
        assert names == sorted(names)

    def test_featured_default(self) -> None:
        models = list(SAMPLE_PICKS)
        sorted_m = _query._sort_models(models, "featured")
        assert len(sorted_m) == len(models)


class TestHfCacheEviction:
    pytestmark = pytest.mark.real_hf_client
    """Tests for HfClient.fetch_models cache eviction and size cap."""

    def test_expired_entries_evicted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Expired cache entries are removed on the next fetch."""
        import time as _time

        cache = get_services().hf_client._cache

        # Seed an expired entry (timestamp 0, way older than TTL)
        cache["old:key:sort:50"] = (0.0, _EMPTY_HF_PAGE)
        # Ensure monotonic returns a time that makes the entry expired
        monkeypatch.setattr(_time, "monotonic", lambda: 1000.0)

        from unittest.mock import MagicMock

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = b"[]"
        mock_resp.links = {}
        monkeypatch.setattr("lilbee.catalog.hf_client.httpx.get", lambda *a, **kw: mock_resp)

        get_services().hf_client.fetch_models(pipeline_tag="text-generation")
        assert "old:key:sort:50" not in cache

    def test_cache_size_capped_at_50(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When cache exceeds 50 entries, the oldest is evicted."""
        import time as _time

        cache = get_services().hf_client._cache

        base_time = 1000.0
        # Fill cache with 50 entries (timestamps 1000..1049)
        for i in range(50):
            cache[f"key:{i}"] = (base_time + i, _EMPTY_HF_PAGE)

        # Next fetch will add entry #51, triggering eviction of oldest (key:0)
        monkeypatch.setattr(_time, "monotonic", lambda: base_time + 50)

        from unittest.mock import MagicMock

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = b"[]"
        mock_resp.links = {}
        monkeypatch.setattr("lilbee.catalog.hf_client.httpx.get", lambda *a, **kw: mock_resp)

        get_services().hf_client.fetch_models(pipeline_tag="unique")
        assert len(cache) == 50
        assert "key:0" not in cache


class TestModelVariantDataclass:
    def test_frozen(self) -> None:
        v = ModelVariant("repo", "file.gguf", "8B", "Q4_K_M", 5000)
        with pytest.raises(AttributeError):
            v.hf_repo = "nope"  # type: ignore[misc]

    def test_default_mmproj(self) -> None:
        v = ModelVariant("repo", "file.gguf", "8B", "Q4_K_M", 5000)
        assert v.mmproj_filename == ""


class TestModelFamilyDataclass:
    def test_frozen(self) -> None:
        f = ModelFamily(slug="qwen3", name="Qwen3", task="chat", description="desc", variants=())
        with pytest.raises(AttributeError):
            f.name = "nope"  # type: ignore[misc]

    def test_fields(self) -> None:
        v = ModelVariant("repo", "file.gguf", "8B", "Q4_K_M", 5000)
        f = ModelFamily(slug="qwen3", name="Qwen3", task="chat", description="Fast", variants=(v,))
        assert f.name == "Qwen3"
        assert f.slug == "qwen3"
        assert f.task == "chat"
        assert len(f.variants) == 1


class TestExtractFamilyName:
    def test_qwen3_8b(self) -> None:
        assert _families._extract_family_name("Qwen3 8B") == "Qwen3"

    def test_qwen3_06b(self) -> None:
        assert _families._extract_family_name("Qwen3 0.6B") == "Qwen3"

    def test_qwen3_coder(self) -> None:
        assert _families._extract_family_name("Qwen3-Coder 30B A3B") == "Qwen3 Coder"

    def test_mistral(self) -> None:
        assert _families._extract_family_name("Mistral 7B Instruct") == "Mistral"

    def test_no_space_before_version(self) -> None:
        """Names without 'space + digit' pattern return the full name."""
        assert _families._extract_family_name("Nomic Embed Text v1.5") == "Nomic Embed Text v1.5"

    def test_hyphenated_version(self) -> None:
        """Names with hyphenated versions get hyphens replaced by spaces."""
        assert _families._extract_family_name("LightOnOCR-2") == "LightOnOCR"

    def test_gguf_suffix_stripped(self) -> None:
        """GGUF suffix is stripped via clean_display_name before extraction."""
        assert _families._extract_family_name("Qwen3-8B-GGUF") == "Qwen3"

    def test_instruct_gguf_suffix_stripped(self) -> None:
        """Instruct and GGUF suffixes are stripped before extraction."""
        assert _families._extract_family_name("Mistral-7B-Instruct-GGUF") == "Mistral"

    def test_clean_display_name_applied_to_hf_names(self) -> None:
        """HF model names with repo-style suffixes produce clean family names."""
        # Simulates what _build_families sees for HF models
        assert _families._extract_family_name("Meta-Llama-3-8B-Instruct-GGUF") == "Llama"


class TestExtractQuant:
    def test_wildcard_pattern(self) -> None:
        assert catalog.extract_quant("*Q4_K_M.gguf") == "Q4_K_M"

    def test_full_filename(self) -> None:
        assert catalog.extract_quant("nomic-embed-text-v1.5.Q4_K_M.gguf") == "Q4_K_M"

    def test_q8_0(self) -> None:
        assert catalog.extract_quant("model-Q8_0.gguf") == "Q8_0"

    def test_no_quant(self) -> None:
        assert catalog.extract_quant("model.gguf") == ""


class TestGetFamilies:
    def test_returns_list(self) -> None:
        families = get_families(hf_client=get_services().hf_client)
        assert isinstance(families, list)
        assert all(isinstance(f, ModelFamily) for f in families)

    def test_has_chat_families(self) -> None:
        families = get_families(hf_client=get_services().hf_client)
        chat_families = [f for f in families if f.task == "chat"]
        assert len(chat_families) > 0

    def test_has_embedding_families(self) -> None:
        families = get_families(hf_client=get_services().hf_client)
        embed_families = [f for f in families if f.task == "embedding"]
        assert len(embed_families) > 0

    def test_has_vision_families(self) -> None:
        families = get_families(hf_client=get_services().hf_client)
        vision_families = [f for f in families if f.task == "vision"]
        assert len(vision_families) > 0

    def test_same_named_picks_group_into_one_family(self) -> None:
        """Picks sharing a family name collapse into a single family."""
        families = get_families(hf_client=get_services().hf_client)
        mid = [f for f in families if f.name == "Mid"]
        assert len(mid) == 1
        assert len(mid[0].variants) == 2  # Mid-8B and Mid-13B

    def test_total_variants_matches_featured(self) -> None:
        families = get_families(hf_client=get_services().hf_client)
        total_variants = sum(len(f.variants) for f in families)
        assert total_variants == len(SAMPLE_PICKS)

    def test_variant_has_correct_fields(self) -> None:
        families = get_families(hf_client=get_services().hf_client)
        qwen3 = next(f for f in families if f.name == "Mid")
        v = qwen3.variants[0]
        assert v.param_count == "8B"
        assert v.quant == "Q4_K_M"
        assert v.size_mb > 0
        assert v.hf_repo == "mid/Mid-8B-GGUF"

    def test_order_chat_then_embedding_then_vision(self) -> None:
        families = get_families(hf_client=get_services().hf_client)
        tasks = [f.task for f in families]
        # All chat tasks should come before embedding, embedding before vision
        chat_last = max(i for i, t in enumerate(tasks) if t == "chat")
        embed_first = min(i for i, t in enumerate(tasks) if t == "embedding")
        vision_first = min(i for i, t in enumerate(tasks) if t == "vision")
        assert chat_last < embed_first
        assert embed_first < vision_first


class TestVisionMmprojFiles:
    def test_default_pattern_matches_conventional_projector_names(self) -> None:
        """Vision projectors resolve by glob, with no per-repo table to maintain."""
        import fnmatch

        from lilbee.catalog import DEFAULT_MMPROJ_PATTERN

        for name in ("mmproj-model-f16.gguf", "Qwen2-VL-mmproj-F16.gguf", "mmproj.gguf"):
            assert fnmatch.fnmatch(name, DEFAULT_MMPROJ_PATTERN)
        assert not fnmatch.fnmatch("model-Q4_K_M.gguf", DEFAULT_MMPROJ_PATTERN)

    def test_download_model_calls_mmproj_for_vision(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """download_model downloads mmproj file for vision entries."""
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_VISION[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: "model-Q4_K_M.gguf"
        )

        download_calls: list[dict] = []

        def fake_download(**kwargs: Any) -> str:
            download_calls.append(kwargs)
            return _fake_download(**kwargs)

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
        monkeypatch.setattr(
            catalog.download,
            "_resolve_mmproj_filename",
            lambda repo, pat: "model-mmproj-f16.gguf",
        )

        download_model(entry, engine=LLAMA)

        assert len(download_calls) == 2
        filenames = [c["filename"] for c in download_calls]
        assert "model-Q4_K_M.gguf" in filenames
        assert "model-mmproj-f16.gguf" in filenames

    def test_download_model_skips_mmproj_for_chat(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """download_model does NOT download mmproj when the repo ships none."""
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_EMBEDDING[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: e.gguf_filename
        )
        monkeypatch.setattr(catalog.download, "_resolve_mmproj_filename", lambda repo, pat: None)

        download_calls: list[dict] = []

        def fake_download(**kwargs: Any) -> str:
            download_calls.append(kwargs)
            return _fake_download(**kwargs)

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
        download_model(entry, engine=LLAMA)

        assert len(download_calls) == 1

    def test_download_model_fetches_mmproj_for_chat_classified_repo_shipping_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A dual-use VL repo (chat by name and arch, mmproj sibling present) still
        gets its projector, so a later vision_model assignment can run OCR."""
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_EMBEDDING[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: e.gguf_filename
        )
        monkeypatch.setattr(
            catalog.download,
            "_resolve_mmproj_filename",
            lambda repo, pat: "mmproj-model-f16.gguf",
        )

        download_calls: list[dict] = []

        def fake_download(**kwargs: Any) -> str:
            download_calls.append(kwargs)
            return _fake_download(**kwargs)

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
        download_model(entry, engine=LLAMA)

        filenames = [c["filename"] for c in download_calls]
        assert "mmproj-model-f16.gguf" in filenames

    def test_download_model_vision_repo_listing_no_projector_still_succeeds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A vision-named repo whose listing names no projector still downloads its model."""
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_VISION[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: "model-Q4_K_M.gguf"
        )

        monkeypatch.setattr("huggingface_hub.hf_hub_download", _fake_download)
        monkeypatch.setattr(catalog.download, "_resolve_mmproj_filename", lambda repo, pat: None)

        result = download_model(entry, engine=LLAMA)
        assert result.exists()

    def test_download_model_succeeds_when_projector_listing_unreadable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unreadable listing is not "no projector" and not a failed pull: the model stays."""
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_VISION[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: "model-Q4_K_M.gguf"
        )
        monkeypatch.setattr("huggingface_hub.hf_hub_download", _fake_download)

        def _listing_down(hf_repo: str, *, timeout: float) -> list[str]:
            raise RuntimeError("Cannot query files: 503")

        monkeypatch.setattr(catalog.download, "_repo_sibling_files", _listing_down)

        result = download_model(entry, engine=LLAMA)
        assert result.exists()
        assert not list(tmp_path.rglob("*mmproj*"))

    def test_download_mmproj_uses_cache_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """mmproj downloads go through the HF cache tree, not a flat local_dir.
        Regression guard: previously ``download_mmproj`` used ``local_dir=`` while
        the main download used ``cache_dir=``, producing two incompatible
        storage layouts under ``cfg.models_dir``.
        """
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_VISION[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: "model-Q4_K_M.gguf"
        )

        download_calls: list[dict] = []

        def fake_download(**kwargs: Any) -> str:
            download_calls.append(kwargs)
            return _fake_download(**kwargs)

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
        monkeypatch.setattr(
            catalog.download,
            "_resolve_mmproj_filename",
            lambda repo, pat: "model-mmproj-f16.gguf",
        )

        download_model(entry, engine=LLAMA)

        mmproj_calls = [c for c in download_calls if "mmproj" in c.get("filename", "")]
        assert len(mmproj_calls) == 1
        assert "cache_dir" in mmproj_calls[0]
        assert "local_dir" not in mmproj_calls[0]
        assert mmproj_calls[0]["cache_dir"] == str(tmp_path)


class TestVisionMmprojFallback:
    def test_unmapped_vision_model_uses_default_pattern(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Any vision repo resolves its mmproj via the default glob, with no per-repo table."""
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        custom_entry = CatalogModel(
            hf_repo="user/CustomVision-1B-GGUF",
            gguf_filename="*Q4_K_M.gguf",
            size_gb=1.0,
            min_ram_gb=4,
            description="Custom vision model",
            featured=True,
            downloads=0,
            task="vision",
        )
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: "custom-Q4_K_M.gguf"
        )

        download_calls: list[dict] = []

        def fake_download(**kwargs: Any) -> str:
            download_calls.append(kwargs)
            return _fake_download(**kwargs)

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
        monkeypatch.setattr(
            catalog.download,
            "_resolve_mmproj_filename",
            lambda repo, pat: "custom-mmproj-f16.gguf",
        )

        download_model(custom_entry, engine=LLAMA)

        assert len(download_calls) == 2
        filenames = [c["filename"] for c in download_calls]
        assert "custom-Q4_K_M.gguf" in filenames
        assert "custom-mmproj-f16.gguf" in filenames

    def test_mmproj_cache_hit_fires_progress_callback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When HF returns a cached mmproj (no tqdm invocation) the callback still fires.
        Regression guard for the final 100% report every transfer makes: without
        it, callers see 0% progress for the mmproj leg even though the file is
        fully present on disk.
        """
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_VISION[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: "model-Q4_K_M.gguf"
        )
        monkeypatch.setattr(
            catalog.download,
            "_resolve_mmproj_filename",
            lambda repo, pat: "model-mmproj-f16.gguf",
        )

        # Pre-stage a cached blob so hf_hub_download resolves to it without
        # invoking the tqdm callback (simulating HF's cache-hit path).
        cached_blob = tmp_path / "cached-blob.bin"
        cached_blob.write_bytes(b"mmproj-payload-42")

        def fake_download(**kwargs: Any) -> str:
            if "mmproj" in kwargs.get("filename", ""):
                return str(cached_blob)
            return _fake_download(**kwargs)

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)

        calls: list[tuple[int, int]] = []
        download_model(entry, on_progress=lambda d, t: calls.append((d, t)), engine=LLAMA)

        # The mmproj leg should have fired at least one callback at 100%.
        cached_size = cached_blob.stat().st_size
        assert (cached_size, cached_size) in calls


class TestFindMmprojForModel:
    """The projector resolves beside the model file, never borrowed from another repo."""

    @staticmethod
    def _hf_cache_model(models_dir: Path, hf_repo: str, mmproj: str | None) -> Path:
        """Lay out an HF-cache repo and return the model's ``blobs/`` path."""
        root = models_dir / f"models--{hf_repo.replace('/', '--')}"
        snapshot = root / "snapshots" / "rev0"
        snapshot.mkdir(parents=True, exist_ok=True)
        if mmproj:
            (snapshot / mmproj).write_bytes(b"fake")
        blobs = root / "blobs"
        blobs.mkdir(parents=True, exist_ok=True)
        model = blobs / "model.gguf"
        model.write_bytes(b"GGUF\x00")
        return model

    def test_finds_projector_in_the_models_own_snapshot(self, tmp_path: Path) -> None:
        from lilbee.providers.gguf_meta import find_mmproj_for_model

        model = self._hf_cache_model(tmp_path, "vendor/VL-GGUF", "model-mmproj-f16.gguf")
        assert find_mmproj_for_model(model).name == "model-mmproj-f16.gguf"

    def test_finds_projector_beside_a_sideloaded_model(self, tmp_path: Path) -> None:
        from lilbee.providers.gguf_meta import find_mmproj_for_model

        (tmp_path / "model.gguf").write_bytes(b"GGUF\x00")
        (tmp_path / "mmproj-f16.gguf").write_bytes(b"fake")
        assert find_mmproj_for_model(tmp_path / "model.gguf").name == "mmproj-f16.gguf"

    def test_does_not_borrow_another_repos_projector(self, tmp_path: Path) -> None:
        """Regression: a chat model must not report vision because some other
        installed repo happens to ship an mmproj."""
        from lilbee.providers.base import ProviderError
        from lilbee.providers.gguf_meta import find_mmproj_for_model

        self._hf_cache_model(tmp_path, "someone/other-VL-GGUF", "mmproj-f16.gguf")
        chat_model = self._hf_cache_model(tmp_path, "vendor/Chat-GGUF", None)
        with pytest.raises(ProviderError):
            find_mmproj_for_model(chat_model)

    def test_raises_when_no_projector_anywhere(self, tmp_path: Path) -> None:
        from lilbee.providers.base import ProviderError
        from lilbee.providers.gguf_meta import find_mmproj_for_model

        (tmp_path / "model.gguf").write_bytes(b"GGUF\x00")
        with pytest.raises(ProviderError):
            find_mmproj_for_model(tmp_path / "model.gguf")


class TestResolveMmprojFilename:
    def test_exact_filename_passthrough(self) -> None:
        result = _download._resolve_mmproj_filename("repo", "exact-mmproj.gguf")
        assert result == "exact-mmproj.gguf"

    def test_wildcard_resolves_via_api(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _stub_listing(
            monkeypatch,
            "model-Q4_K_M.gguf",
            "model-mmproj-f16.gguf",
            "model-mmproj-f32.gguf",
        )

        result = _download._resolve_mmproj_filename("repo", "*mmproj*.gguf")
        # Prefers f16 over f32
        assert result == "model-mmproj-f16.gguf"

    def test_raises_on_api_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An unreadable listing is not an empty one: the caller must hear of it."""

        _stub_listing(monkeypatch, error=RuntimeError("network error"))
        with pytest.raises(_download.ProjectorListingError, match="vision projector of repo"):
            _download._resolve_mmproj_filename("repo", "*mmproj*.gguf")

    def test_gated_repo_listing_raises_projector_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _stub_listing(monkeypatch, error=_hub_http_error(401, "GatedRepo"))
        with pytest.raises(_download.ProjectorListingError, match="authentication"):
            _download._resolve_mmproj_filename("repo", "*mmproj*.gguf")

    @pytest.mark.parametrize(
        ("error_code", "reason"),
        [
            (
                "RepoNotFound",
                "Repository 'repo' is missing, private or gated on HuggingFace. "
                "Set HF_TOKEN to get access if it exists",
            ),
            (
                "GatedRepo",
                "repo requires HuggingFace authentication. "
                "Run `lilbee login`, run `/login` in the TUI, or set the HF_TOKEN variable. "
                "A running TUI must restart to read HF_TOKEN. "
                "Then request access on the repo page",
            ),
        ],
    )
    def test_the_projector_refusal_reads_as_whole_sentences(
        self, monkeypatch: pytest.MonkeyPatch, error_code: str, reason: str
    ) -> None:
        monkeypatch.setattr(_download, "hf_token", lambda: None)
        _stub_listing(monkeypatch, error=_hub_http_error(401, error_code))
        with pytest.raises(_download.ProjectorListingError) as raised:
            _download._resolve_mmproj_filename("repo", "*mmproj*.gguf")
        assert str(raised.value) == (
            f"Could not look for the vision projector of repo: {reason}. "
            "Run the pull again to fetch it."
        )

    def test_returns_none_when_no_match(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _stub_listing(monkeypatch, "model-Q4_K_M.gguf")

        result = _download._resolve_mmproj_filename("repo", "*mmproj*.gguf")
        assert result is None

    def test_returns_first_when_no_f16(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When no f16 file exists, returns first match."""
        _stub_listing(
            monkeypatch,
            "model-mmproj-f32.gguf",
            "model-mmproj.bin",
        )

        result = _download._resolve_mmproj_filename("repo", "*mmproj*.gguf")
        assert result == "model-mmproj-f32.gguf"


class TestHfModelsSearchFilter:
    pytestmark = pytest.mark.real_hf_client
    """HF API uses search=GGUF to find GGUF repos."""

    def test_returns_all_results(self, monkeypatch: pytest.MonkeyPatch) -> None:
        data = [
            {"id": "user/model-GGUF", "downloads": 1000, "siblings": []},
            {"id": "user/another-GGUF", "downloads": 500, "siblings": []},
        ]
        mock_resp = httpx.Response(200, json=data)
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: mock_resp)
        page = get_services().hf_client.fetch_models()
        models = page.models
        assert len(models) == 2


class TestHfSearchValue:
    """Helper that joins the user's query onto the GGUF filter for HF ``search=``."""

    def test_empty_query_returns_only_gguf_filter(self) -> None:
        assert _hf_client._hf_search_value("") == "GGUF"

    def test_single_term_space_joined_after_gguf(self) -> None:
        assert _hf_client._hf_search_value("qwen3") == "GGUF qwen3"

    def test_whitespace_split_collapses_into_single_string(self) -> None:
        assert _hf_client._hf_search_value("qwen3 8b  instruct") == "GGUF qwen3 8b instruct"

    def test_owner_repo_splits_on_slash_and_dash(self) -> None:
        """An exact owner/repo reaches the API as matchable tokens."""
        assert _hf_client._hf_search_value("Qwen/Qwen3-8B-GGUF") == "GGUF Qwen Qwen3 8B GGUF"


class TestFetchHfModelsSearchForwarding:
    pytestmark = pytest.mark.real_hf_client
    """User search text reaches HF as one space-joined ``search=`` value."""

    def test_search_value_sent_as_single_query_param(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured_params: list[httpx.QueryParams] = []
        mock_resp = httpx.Response(200, json=[])

        def capture_get(url: str, **kwargs: Any) -> httpx.Response:
            captured_params.append(kwargs["params"])
            return mock_resp

        monkeypatch.setattr(httpx, "get", capture_get)
        get_services().hf_client.fetch_models(search="qwen3 8b")
        assert captured_params[0].get_list("search") == ["GGUF qwen3 8b"]

    def test_owner_repo_is_tokenized_for_the_api(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An exact owner/repo must reach the API as slash/dash-split tokens."""
        captured_params: list[httpx.QueryParams] = []
        mock_resp = httpx.Response(200, json=[])

        def capture_get(url: str, **kwargs: Any) -> httpx.Response:
            captured_params.append(kwargs["params"])
            return mock_resp

        monkeypatch.setattr(httpx, "get", capture_get)
        get_services().hf_client.fetch_models(search="Qwen/Qwen3-8B-GGUF")
        assert captured_params[0].get_list("search") == ["GGUF Qwen Qwen3 8B GGUF"]

    def test_empty_search_still_sends_gguf_term(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured_params: list[httpx.QueryParams] = []
        mock_resp = httpx.Response(200, json=[])

        def capture_get(url: str, **kwargs: Any) -> httpx.Response:
            captured_params.append(kwargs["params"])
            return mock_resp

        monkeypatch.setattr(httpx, "get", capture_get)
        get_services().hf_client.fetch_models()
        assert captured_params[0].get_list("search") == ["GGUF"]

    def test_different_search_terms_do_not_collide_in_cache(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cache key must include the search terms so distinct queries aren't aliased."""
        calls = 0

        def capture_get(*a: object, **kw: object) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json=[])

        monkeypatch.setattr(httpx, "get", capture_get)
        get_services().hf_client.fetch_models(search="qwen")
        get_services().hf_client.fetch_models(search="llama")
        # A third call with the first term should be served from cache.
        get_services().hf_client.fetch_models(search="qwen")
        assert calls == 2

    def test_get_catalog_forwards_search_to_hf_api(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The top-level catalog API must pass search through to the HF fetcher."""
        captured_kwargs: dict[str, Any] = {}

        def fake_fetch(**kwargs: Any) -> _models.HfPage:
            captured_kwargs.update(kwargs)
            return _EMPTY_HF_PAGE

        monkeypatch.setattr(get_services().hf_client, "fetch_models", fake_fetch)
        get_catalog(search="llama3", featured=False, hf_client=get_services().hf_client)
        assert captured_kwargs.get("search") == "llama3"


class TestGatedRepoShowsLoginMessage:
    def test_permission_error_mentions_login(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        entry = PICKS_VISION[0]
        monkeypatch.setattr(
            catalog.download, "resolve_filename", lambda e, engine, **_kw: e.gguf_filename
        )

        from huggingface_hub.utils import GatedRepoError

        def fake_download(**kwargs: Any) -> str:
            raise GatedRepoError("Gated repo", response=MagicMock())

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
        with pytest.raises(PermissionError, match="requires HuggingFace authentication"):
            download_model(entry, engine=LLAMA)


class TestCleanDisplayName:
    def test_strips_org_and_gguf(self) -> None:
        assert clean_display_name("Qwen/Qwen2.5-7B-Instruct-GGUF") == "Qwen2.5 7B"

    def test_strips_meta_prefix(self) -> None:
        assert clean_display_name("meta-llama/Meta-Llama-3-8B") == "Llama 3 8B"

    def test_strips_chat_suffix(self) -> None:
        assert clean_display_name("org/Model-7B-Chat-GGUF") == "Model 7B"

    def test_strips_date_suffix(self) -> None:
        assert clean_display_name("org/Model-7B-2507") == "Model 7B"

    def test_no_org_prefix(self) -> None:
        assert clean_display_name("Model-7B-GGUF") == "Model 7B"

    def test_plain_name(self) -> None:
        assert clean_display_name("org/SimpleModel") == "SimpleModel"

    def test_multiple_suffixes(self) -> None:
        result = clean_display_name("org/Model-7B-Instruct-GGUF")
        assert result == "Model 7B"

    def test_mistral_instruct(self) -> None:
        result = clean_display_name("mistralai/Mistral-7B-Instruct-v0.3-GGUF")
        assert result == "Mistral 7B v0.3"

    def test_strips_qat_marker(self) -> None:
        assert clean_display_name("unsloth/embeddinggemma-300M-qat-GGUF") == "Embeddinggemma 300M"

    def test_strips_embedding_suffix(self) -> None:
        assert clean_display_name("ggml-org/all-MiniLM-L6-v2-Embedding-GGUF") == "All MiniLM L6 v2"

    def test_strips_trailing_quant(self) -> None:
        assert clean_display_name("ggml-org/all-MiniLM-L6-v2-Q8_0") == "All MiniLM L6 v2"

    def test_strips_combined_quant_and_qat(self) -> None:
        assert (
            clean_display_name("unsloth/embeddinggemma-300M-qat-Q8_0-GGUF") == "Embeddinggemma 300M"
        )

    def test_capitalizes_lowercase_words_and_strips_it_suffix(self) -> None:
        assert clean_display_name("unsloth/gemma-4-E2B-it-GGUF") == "Gemma 4 E2B"

    def test_uppercases_lowercase_param_count(self) -> None:
        assert (
            clean_display_name("ggml-org/embeddinggemma-300m-qat-q8_0-GGUF")
            == "Embeddinggemma 300M"
        )

    def test_mixed_case_words_are_preserved(self) -> None:
        result = clean_display_name("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF")
        assert result == "Qwen3 Coder 30B A3B"


class TestDownloadTaskName:
    """download_task_name yields the same string as ``CatalogModel.display_name``."""

    def test_repo_ref_matches_catalog_display_name(self) -> None:
        from lilbee.catalog import CatalogModel, download_task_name

        model = CatalogModel(
            hf_repo="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            gguf_filename="qwen2.5-0.5b-instruct-q4_k_m.gguf",
            size_gb=0.4,
            min_ram_gb=2.0,
            description="",
            featured=True,
            downloads=0,
            task=ModelTask.CHAT,
        )
        assert download_task_name(model.hf_repo) == model.display_name

    def test_native_gguf_ref_strips_filename(self) -> None:
        from lilbee.catalog import download_task_name

        ref = "Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf"
        assert download_task_name(ref) == "Qwen2.5 0.5B"

    def test_empty_and_slashless_strings_return_empty(self) -> None:
        from lilbee.catalog import download_task_name

        assert download_task_name("") == ""
        assert download_task_name("ollama") == ""
        assert download_task_name("openai") == ""

    def test_single_slash_gguf_ref_strips_to_empty(self) -> None:
        """A malformed ``<file>.gguf`` ref with only one slash cleans to empty."""
        from lilbee.catalog import download_task_name

        assert download_task_name("foo/file.gguf") == ""

    def test_subdir_quant_ref_uses_repo_not_subdir(self) -> None:
        """A subdir-quant giant ref labels by its repo, not ``repo/Q4_K_M``. (F2)"""
        from lilbee.catalog import download_task_name

        ref = "unsloth/MiniMax-M2-GGUF/Q4_K_M/MiniMax-M2-Q4_K_M-00001-of-00003.gguf"
        assert download_task_name(ref) == "MiniMax M2"


class TestDisplayLabelForRef:
    def test_native_hf_ref_uses_clean_repo_name(self) -> None:
        from lilbee.catalog import display_label_for_ref

        ref = "Qwen/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
        assert display_label_for_ref(ref) == "Qwen2.5 7B"

    def test_subdir_quant_ref_uses_repo_not_subdir(self) -> None:
        """A subdir-quant giant ref labels by its repo, matching download_task_name. (F2)"""
        from lilbee.catalog import display_label_for_ref

        ref = "unsloth/MiniMax-M2-GGUF/Q4_K_M/MiniMax-M2-Q4_K_M-00001-of-00003.gguf"
        assert display_label_for_ref(ref) == "MiniMax M2"

    def test_ollama_prefix_drops_only_the_prefix(self) -> None:
        from lilbee.catalog import display_label_for_ref

        assert display_label_for_ref("ollama/qwen3:0.6b") == "qwen3:0.6b"

    def test_openai_prefix_drops_only_the_prefix(self) -> None:
        from lilbee.catalog import display_label_for_ref

        assert display_label_for_ref("openai/gpt-4o") == "gpt-4o"

    def test_empty_string(self) -> None:
        from lilbee.catalog import display_label_for_ref

        assert display_label_for_ref("") == ""

    def test_unrecognized_shape_passes_through(self) -> None:
        """Bare names with no '/' are returned unchanged so the picker
        still has something to show even for stale config values."""
        from lilbee.catalog import display_label_for_ref

        assert display_label_for_ref("qwen3:0.6b") == "qwen3:0.6b"


class TestAgentModelId:
    def test_folds_spaces_to_hyphens_for_a_routable_token(self) -> None:
        from lilbee.catalog import agent_model_id

        ref = "Qwen/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
        assert agent_model_id(ref) == "Qwen2.5-7B"

    def test_subdir_quant_giant_ref_yields_clean_id(self) -> None:
        from lilbee.catalog import agent_model_id

        ref = (
            "unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF/UD-Q4_K_XL/"
            "Qwen3-235B-A22B-Instruct-2507-UD-Q4_K_XL-00001-of-00003.gguf"
        )
        assert agent_model_id(ref) == "Qwen3-235B-A22B"

    def test_empty_ref_is_empty(self) -> None:
        from lilbee.catalog import agent_model_id

        assert agent_model_id("") == ""

    @pytest.mark.parametrize("path", ["/models/loose/x-Q4.gguf", "C:\\models\\x-Q4.gguf"])
    def test_absolute_path_stays_the_id(self, path: str) -> None:
        from lilbee.catalog import agent_model_id

        assert agent_model_id(path) == path


class TestQuantTier:
    def test_all_quant_types_mapped(self) -> None:
        for quant_name, expected_tier in QUANT_TIERS.items():
            assert quant_tier(quant_name) == expected_tier

    def test_empty_returns_dash(self) -> None:
        assert quant_tier("") == "--"

    def test_unknown_returns_dash(self) -> None:
        assert quant_tier("WEIRD_QUANT") == "--"

    def test_compact_tiers(self) -> None:
        for q in ("Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L"):
            assert quant_tier(q) == "compact"

    def test_balanced_tiers(self) -> None:
        for q in ("Q4_K_S", "Q4_K_M", "Q4_0"):
            assert quant_tier(q) == "balanced"

    def test_high_quality_tiers(self) -> None:
        for q in ("Q5_K_S", "Q5_K_M", "Q6_K"):
            assert quant_tier(q) == "high quality"

    def test_full_precision(self) -> None:
        assert quant_tier("Q8_0") == "full precision"

    def test_unquantized(self) -> None:
        assert quant_tier("F16") == "unquantized"
        assert quant_tier("F32") == "unquantized"


class TestEnrichCatalog:
    def _make_result(self) -> CatalogResult:
        models = [
            CatalogModel(
                hf_repo="user/Model-7B-Instruct-GGUF",
                gguf_filename="*Q4_K_M.gguf",
                size_gb=4.0,
                min_ram_gb=8.0,
                description="A test model",
                featured=False,
                downloads=1000,
                task="chat",
            ),
            CatalogModel(
                hf_repo="Qwen/Qwen3-8B-GGUF",
                gguf_filename="*Q4_K_M.gguf",
                size_gb=5.0,
                min_ram_gb=8.0,
                description="Strong general purpose",
                featured=True,
                downloads=0,
                task="chat",
            ),
        ]
        return CatalogResult(total=2, limit=20, offset=0, models=models)

    def test_returns_enriched_models(self) -> None:
        result = self._make_result()
        enriched = enrich_catalog(result, set())
        assert len(enriched) == 2
        assert all(isinstance(e, EnrichedModel) for e in enriched)

    def test_display_name_populated(self) -> None:
        result = self._make_result()
        enriched = enrich_catalog(result, set())
        # Display name is derived from clean_display_name(hf_repo), which
        # strips -Instruct/-GGUF and replaces dashes with spaces.
        assert enriched[0].display_name == "Model 7B"
        assert enriched[1].display_name == "Qwen3 8B"

    def test_quality_tier_populated(self) -> None:
        result = self._make_result()
        enriched = enrich_catalog(result, set())
        assert enriched[0].quality_tier == "balanced"

    def test_installed_status(self) -> None:
        result = self._make_result()
        # installed_refs are full hf_repo/filename refs from the registry.
        enriched = enrich_catalog(result, {"Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"})
        assert enriched[0].installed is False
        assert enriched[0].source == "native"
        assert enriched[1].installed is True
        assert enriched[1].source == "native"

    def test_source_is_native_regardless_of_installed_names(self) -> None:
        result = self._make_result()
        enriched = enrich_catalog(
            result,
            {
                "user/Model-7B-Instruct-GGUF/model-Q4_K_M.gguf",
                "Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf",
            },
        )
        assert all(e.source == "native" for e in enriched)
        assert enriched[0].installed is True
        assert enriched[1].installed is True

    def test_preserves_original_fields(self) -> None:
        result = self._make_result()
        enriched = enrich_catalog(result, set())
        original = result.models[0]
        e = enriched[0]
        assert e.hf_repo == original.hf_repo
        assert e.gguf_filename == original.gguf_filename
        assert e.size_gb == original.size_gb
        assert e.description == original.description
        assert e.featured == original.featured
        assert e.downloads == original.downloads
        assert e.task == original.task

    def test_param_count_extracted_from_display_name(self) -> None:
        result = self._make_result()
        enriched = enrich_catalog(result, set())
        # "Model 7B" (cleaned from user/Model-7B-Instruct-GGUF) -> "7B";
        # "Qwen3 8B" -> "8B".
        assert enriched[0].param_count == "7B"
        assert enriched[1].param_count == "8B"

    def test_param_count_empty_when_no_numeric_suffix(self) -> None:
        """Embedding models like Nomic Embed Text v1.5 have no NB suffix."""
        result = CatalogResult(
            total=1,
            limit=20,
            offset=0,
            models=[
                CatalogModel(
                    hf_repo="nomic-ai/nomic-embed-text-v1.5-GGUF",
                    gguf_filename="*Q4_K_M.gguf",
                    size_gb=0.3,
                    min_ram_gb=1.0,
                    description="Embedding model",
                    featured=True,
                    downloads=42,
                    task="embedding",
                )
            ],
        )
        enriched = enrich_catalog(result, set())
        assert enriched[0].param_count == ""


class TestFormatSizeMb:
    def test_zero_returns_dash(self) -> None:
        from lilbee.cli.tui.screens.catalog_utils import _format_size_mb

        assert _format_size_mb(0) == "--"

    def test_mb_value(self) -> None:
        from lilbee.cli.tui.screens.catalog_utils import _format_size_mb

        assert _format_size_mb(512) == "512 MB"

    def test_gb_value(self) -> None:
        from lilbee.cli.tui.screens.catalog_utils import _format_size_mb

        assert _format_size_mb(2048) == "2.0 GB"


class TestDownloadProgressCallback:
    """Tests for tqdm_class-based progress callback infrastructure."""

    def test_tqdm_class_param_exists_in_hf_hub_download(self) -> None:
        """Verify huggingface_hub accepts tqdm_class parameter."""
        import inspect

        from huggingface_hub import hf_hub_download

        sig = inspect.signature(hf_hub_download)
        assert "tqdm_class" in sig.parameters

    def test_download_config_has_tqdm_class_field(self) -> None:
        """Verify DownloadConfig accepts tqdm_class."""
        from lilbee.catalog import DownloadConfig
        from lilbee.catalog.download_progress import _ProgressTracker

        tracker = _ProgressTracker(lambda x, y: None)
        config = DownloadConfig(
            repo_id="test/test",
            filename="test.gguf",
            token="test",
            tqdm_class=tracker.make_tqdm_class(),
        )
        assert config.tqdm_class is not None

    def test_callback_tqdm_class_forwards_updates(self) -> None:
        """Verify _ProgressTracker tqdm class forwards updates to callback."""
        from lilbee.catalog.download_progress import _ProgressTracker

        calls: list[tuple[int, int]] = []

        def user_callback(downloaded: int, total: int) -> None:
            calls.append((downloaded, total))

        tracker = _ProgressTracker(user_callback)
        cls = tracker.make_tqdm_class()
        bar = cls(total=200)
        bar.update(100)
        bar.update(100)
        bar.close()

        assert calls == [(100, 200), (200, 200)]


class TestTransferProgressStream:
    """The network-bytes stream huggingface_hub reports alongside disk bytes.

    On the xet path only ``update_transfer`` moves continuously; ``update`` fires
    a handful of times per file, when buffered blocks flush to disk. On the HTTP
    path both fire for every chunk.
    """

    def _tracker(self) -> tuple[Any, list[tuple[int, int]]]:
        from lilbee.catalog.download_progress import _ProgressTracker

        calls: list[tuple[int, int]] = []
        return _ProgressTracker(lambda d, t: calls.append((d, t))), calls

    def test_transfer_updates_drive_the_callback(self) -> None:
        """Xet: transfer bytes alone must move the bar, with no disk-byte events."""
        tracker, calls = self._tracker()
        bar = tracker.make_tqdm_class()(total=200)
        bar.update_transfer(50)
        bar.update_transfer(50)

        assert calls == [(50, 200), (100, 200)]

    def test_streams_are_not_summed(self) -> None:
        """HTTP reports the same chunk on both streams; summing would double-count."""
        tracker, calls = self._tracker()
        bar = tracker.make_tqdm_class()(total=200)
        bar.update(100)
        bar.update_transfer(100)
        bar.update(100)
        bar.update_transfer(100)

        assert [done for done, _ in calls] == [100, 100, 200, 200]

    def test_disk_stream_wins_when_transfer_undercounts(self) -> None:
        """Xet transfers fewer bytes than the file when blocks dedupe or compress,
        so completion comes from the disk stream."""
        tracker, calls = self._tracker()
        bar = tracker.make_tqdm_class()(total=200)
        bar.update_transfer(180)
        bar.update(200)

        assert calls[-1] == (200, 200)

    def test_resume_offset_counts_toward_progress(self) -> None:
        """A resumed download starts at the bytes already on disk, which
        huggingface_hub reports once as tqdm's ``initial`` and never re-sends."""
        tracker, calls = self._tracker()
        bar = tracker.make_tqdm_class()(total=200, initial=150)
        bar.update_transfer(50)

        assert calls == [(200, 200)]

    def test_shards_aggregate_across_the_transfer_stream(self) -> None:
        """A split GGUF must report one monotonic climb over the whole set.

        Xet transfers slightly fewer bytes than each shard occupies, so the
        per-shard base has to come from the file on disk, not from the transfer
        count, or the total drifts low with every shard.
        """
        from lilbee.catalog.download_progress import _ProgressTracker

        calls: list[tuple[int, int]] = []
        tracker = _ProgressTracker(lambda d, t: calls.append((d, t)), grand_total=200)

        first = tracker.make_tqdm_class()(total=100)
        first.update_transfer(90)  # dedup: fewer bytes on the wire than on disk
        first.update(100)
        tracker.shard_done(100)

        second = tracker.make_tqdm_class()(total=100)
        second.update_transfer(50)
        second.update(100)

        assert [done for done, _ in calls] == [90, 100, 150, 200]
        assert {total for _, total in calls} == {200}

    def test_hub_routes_transfer_into_our_bar(self) -> None:
        """huggingface_hub only shares its transfer stream with a tqdm class that
        declares ``update_transfer``; otherwise it opens a second stderr bar.

        Drives hub's own reporter rather than calling our methods directly, so
        dropping either ``update_transfer`` or ``set_transfer_postfix_str``
        fails here instead of at the next real download.
        """
        from huggingface_hub.utils._xet_progress_reporting import XetDownloadProgressReporter

        tracker, calls = self._tracker()
        cls = tracker.make_tqdm_class()
        reporter = XetDownloadProgressReporter(
            reconstruction_desc="x", total=100, log_level=logging.INFO, tqdm_class=cls
        )
        assert reporter.transfer_bar is reporter.reconstruction_bar
        assert isinstance(reporter.reconstruction_bar, cls)

        # Xet mid-download: bytes are on the wire, none flushed to disk yet.
        reporter.update_progress(
            SimpleNamespace(
                total_bytes_completed=0,
                total_transfer_bytes_completed=40,
                total_bytes_completion_rate=None,
                total_transfer_bytes_completion_rate=None,
                total_bytes=100,
            )
        )
        assert calls[-1] == (40, 100)


class TestXetDefaultAtImport:
    def test_import_sets_the_xet_default_for_the_platform(self) -> None:
        """Importing lilbee leaves xet on; only Windows, where it stalls, gets the plain path."""
        import subprocess
        import sys

        env = {k: v for k, v in os.environ.items() if k != "HF_HUB_DISABLE_XET"}
        out = subprocess.run(
            [
                sys.executable,
                "-c",
                "import os, lilbee; print(os.environ.get('HF_HUB_DISABLE_XET'))",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        assert out.stdout.strip() == ("1" if sys.platform == "win32" else "None")


@pytest.mark.usefixtures("repo_lists_no_projector")
class TestRegisterDownloadedModel:
    def _entry(self) -> object:
        from lilbee.catalog import CatalogModel

        return CatalogModel(
            hf_repo="user/test",
            gguf_filename="test.gguf",
            size_gb=1.0,
            min_ram_gb=2,
            description="test",
            featured=False,
            downloads=0,
            task="chat",
        )

    def test_writes_manifest_on_success(self, tmp_path: Path) -> None:
        """register_downloaded_model writes a manifest readable via the registry."""
        from lilbee.core.config import cfg
        from lilbee.modelhub.registry import ModelRegistry, register_downloaded_model

        file_path = tmp_path / "test.gguf"
        file_path.write_bytes(b"fake model bytes")

        old = cfg.models_dir
        cfg.models_dir = tmp_path
        try:
            register_downloaded_model(self._entry(), file_path)
            installed = ModelRegistry(tmp_path).list_installed()
        finally:
            cfg.models_dir = old

        refs = [m.ref for m in installed]
        assert "user/test/test.gguf" in refs

    def _seed_hf_cache(self, models_dir: Path, content: bytes = b"fake") -> Path:
        """Lay down a faithful HuggingFace cache entry; return the snapshot file path."""
        import hashlib

        from lilbee.modelhub.registry import repo_to_dir

        rev = "0" * 40
        cache = models_dir / f"models--{repo_to_dir('user/test')}"
        (cache / "blobs").mkdir(parents=True)
        blob = cache / "blobs" / hashlib.sha256(content).hexdigest()
        blob.write_bytes(content)
        snap = cache / "snapshots" / rev
        snap.mkdir(parents=True)
        (snap / "test.gguf").symlink_to(blob)
        (cache / "refs").mkdir(parents=True)
        (cache / "refs" / "main").write_text(rev)
        return snap / "test.gguf"

    def test_manifest_write_failure_fails_the_pull_with_a_plain_message(
        self, tmp_path: Path
    ) -> None:
        """A manifest that cannot be written fails the pull: the model list reads manifests."""
        from lilbee.core.config import cfg
        from lilbee.modelhub.registry import ModelRegistry, register_downloaded_model

        file_path = self._seed_hf_cache(tmp_path)
        old_models_dir = cfg.models_dir
        cfg.models_dir = tmp_path
        try:
            with (
                patch(
                    "lilbee.modelhub.registry.ModelRegistry._write_manifest",
                    side_effect=PermissionError("read-only folder"),
                ),
                pytest.raises(RuntimeError, match=r"cannot save its record.*pull again"),
            ):
                register_downloaded_model(self._entry(), file_path)
            assert not ModelRegistry(tmp_path).has_manifest("user/test/test.gguf")
        finally:
            cfg.models_dir = old_models_dir

    def test_download_model_invokes_on_complete(self, tmp_path: Path) -> None:
        """download_model calls on_complete(entry, file_path) after the bytes land."""
        from lilbee.catalog.download import download_model
        from lilbee.core.config import cfg

        entry = self._entry()
        existing = tmp_path / entry.gguf_filename
        existing.write_bytes(b"fake")

        old = cfg.models_dir
        cfg.models_dir = tmp_path
        captured: list[tuple[object, Path]] = []
        try:
            download_model(
                entry,
                on_complete=lambda e, p: captured.append((e, p)),
                engine=LLAMA,
            )
        finally:
            cfg.models_dir = old

        assert captured == [(entry, existing)]


class TestRepoHasMmproj:
    """The mmproj sibling probe: authoritative vision signal; a failed read raises."""

    def _patch_model_info(self, monkeypatch: pytest.MonkeyPatch, siblings: list[str]) -> None:
        from types import SimpleNamespace

        info = SimpleNamespace(siblings=[SimpleNamespace(rfilename=f) for f in siblings])

        class _Api:
            def __init__(self, token: str | None = None) -> None:
                pass

            def model_info(self, _repo: str, timeout: float | None = None) -> object:
                seen_timeouts.append(timeout)
                return info

        seen_timeouts: list[float | None] = []
        self.seen_timeouts = seen_timeouts
        monkeypatch.setattr("huggingface_hub.HfApi", _Api)

    def test_true_when_repo_ships_an_mmproj(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.catalog import hf_client

        self._patch_model_info(monkeypatch, ["model-Q4_K_M.gguf", "mmproj-model-f16.gguf"])
        hf_client.repo_has_mmproj.cache_clear()
        assert hf_client.repo_has_mmproj("org/vl-repo") is True

    def test_the_probe_passes_the_hub_default_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.catalog import hf_client

        self._patch_model_info(monkeypatch, ["mmproj-model-f16.gguf"])
        hf_client.repo_has_mmproj.cache_clear()
        hf_client.repo_has_mmproj("org/timeout-repo")
        assert self.seen_timeouts == [hf_client.DEFAULT_TIMEOUT]

    def test_false_when_no_mmproj_sibling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.catalog import hf_client

        self._patch_model_info(monkeypatch, ["model-Q4_K_M.gguf"])
        hf_client.repo_has_mmproj.cache_clear()
        assert hf_client.repo_has_mmproj("org/chat-repo") is False

    def test_a_network_error_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.catalog import hf_client

        class _Api:
            def __init__(self, token: str | None = None) -> None:
                pass

            def model_info(self, _repo: str, timeout: float | None = None) -> object:
                raise OSError("offline")

        monkeypatch.setattr("huggingface_hub.HfApi", _Api)
        hf_client.repo_has_mmproj.cache_clear()
        with pytest.raises(OSError, match="offline"):
            hf_client.repo_has_mmproj("org/unreachable")

    def _count_calls(self, monkeypatch: pytest.MonkeyPatch, outcomes: list[object]) -> list[str]:
        """Patch the Hub client; each call takes the next outcome (an exception is raised)."""
        calls: list[str] = []

        class _Api:
            def __init__(self, token: str | None = None) -> None:
                pass

            def model_info(self, repo: str, timeout: float | None = None) -> object:
                calls.append(repo)
                outcome = outcomes.pop(0)
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

        monkeypatch.setattr("huggingface_hub.HfApi", _Api)
        return calls

    def test_failed_read_then_good_read_reports_the_projector(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace

        from lilbee.catalog import hf_client

        vision = SimpleNamespace(siblings=[SimpleNamespace(rfilename="mmproj-model-f16.gguf")])
        calls = self._count_calls(monkeypatch, [OSError("offline"), vision])
        hf_client.repo_has_mmproj.cache_clear()
        with pytest.raises(OSError, match="offline"):
            hf_client.repo_has_mmproj("org/vl-repo")
        assert hf_client.repo_has_mmproj("org/vl-repo") is True
        assert calls == ["org/vl-repo", "org/vl-repo"]

    def test_good_read_with_projector_is_cached(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from types import SimpleNamespace

        from lilbee.catalog import hf_client

        vision = SimpleNamespace(siblings=[SimpleNamespace(rfilename="mmproj-model-f16.gguf")])
        calls = self._count_calls(monkeypatch, [vision, OSError("must not be read")])
        hf_client.repo_has_mmproj.cache_clear()
        assert hf_client.repo_has_mmproj("org/vl-repo") is True
        assert hf_client.repo_has_mmproj("org/vl-repo") is True
        assert calls == ["org/vl-repo"]

    def test_good_read_without_projector_is_cached(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from types import SimpleNamespace

        from lilbee.catalog import hf_client

        text_only = SimpleNamespace(siblings=[SimpleNamespace(rfilename="model-Q4_K_M.gguf")])
        calls = self._count_calls(monkeypatch, [text_only, OSError("must not be read")])
        hf_client.repo_has_mmproj.cache_clear()
        assert hf_client.repo_has_mmproj("org/chat-repo") is False
        assert hf_client.repo_has_mmproj("org/chat-repo") is False
        assert calls == ["org/chat-repo"]


def _ggml_type_rates() -> dict[str, tuple[int, float]]:
    """Every ggml type name mapped to its block size and its bytes per weight."""
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

    sizes = {t.name: GGML_QUANT_SIZES[t] for t in GGMLQuantizationType}
    return {name: (blk, ts / blk) for name, (blk, ts) in sizes.items()}


def _ggml_quant_rates() -> dict[str, float]:
    """Bytes per weight of every ggml type that packs more than one weight per block."""
    return {name: rate for name, (blk, rate) in _ggml_type_rates().items() if blk > 1}


# Parameter counts and byte sizes as HuggingFace publishes them, read from
# ``/api/models/<repo>?blobs=true&expand[]=gguf``. Each row is one real file, so
# the assertions below hold the estimate against what a pull actually fetches
# rather than against a table the product also ships.
_PUBLISHED_GGUF_FILES = (
    ("Qwen3-8B-BF16.gguf", 8_190_735_360, 16_388_044_384),
    ("Qwen3-8B-Q8_0.gguf", 8_190_735_360, 8_709_518_112),
    ("Qwen3-8B-Q6_K.gguf", 8_190_735_360, 6_725_899_040),
    ("Qwen3-8B-Q4_K_M.gguf", 8_190_735_360, 5_027_783_488),
    ("Qwen3-8B-Q2_K.gguf", 8_190_735_360, 3_281_733_440),
    ("Qwen3-8B-Q2_K_L.gguf", 8_190_735_360, 3_427_592_000),
    ("Qwen3-8B-UD-Q2_K_XL.gguf", 8_190_735_360, 3_501_975_360),
    ("Qwen3-8B-UD-Q3_K_XL.gguf", 8_190_735_360, 4_307_052_352),
    ("gpt-oss-20b-MXFP4.gguf", 20_914_757_184, 12_109_566_624),
    ("Ternary-Bonsai-2-27B-PTQ1_0.gguf", 26_895_998_464, 5_946_648_928),
)

# How far under a published file the type rate may read. llama.cpp promotes the
# output and embedding tensors above the ftype and keeps the norms in F32, and
# those tensors are ``vocab x d_model`` each, so the gap widens as the type gets
# cheaper: Q8_0 lands within 0.1% and Q2_K_XL 23% under.
_MAX_UNDER_READ = 0.25
# The estimate rounds to one decimal for display, so a figure that lands on the
# published size can round a half-step above it.
_GB_ROUNDING = 0.05


class TestQuantBytesPerParam:
    """The browse-list fallback: the block arithmetic of the ggml type a label names."""

    @pytest.mark.parametrize("quant", ["Q4_K_M", "Q2_K", "Q8_0", "TQ1_0", "MXFP4", "IQ4_XS"])
    def test_a_named_type_reads_the_librarys_block_rate(self, quant: str) -> None:
        """The product's own table must price a type the way ggml's does."""
        from lilbee.catalog.models import _quant_bytes_per_param

        base = "_".join(quant.split("_")[:2])
        assert _quant_bytes_per_param(f"m-{quant}.gguf") == pytest.approx(_ggml_quant_rates()[base])

    @pytest.mark.parametrize(
        "quant", ["Q2_K_L", "Q2_K_XL", "Q3_K_XL", "Q4_K_XL", "Q5_K_L", "Q6_K_L", "Q8_K_XL"]
    )
    def test_a_promoted_head_label_reads_its_base_type(self, quant: str) -> None:
        """Unsloth's dynamic quants suffix the label, and they are among the most pulled.

        An exact-match lookup on the whole label found none of them, so they
        priced off the bit width alone and read under a rate the tensors cannot
        go below.
        """
        from lilbee.catalog.models import _quant_bytes_per_param

        base = "_".join(quant.split("_")[:2])
        assert _quant_bytes_per_param(f"m-{quant}.gguf") == pytest.approx(_ggml_quant_rates()[base])

    @pytest.mark.parametrize(("quant", "expected"), [("F16", 2.0), ("BF16", 2.0), ("F32", 4.0)])
    def test_an_unquantized_type_is_exact(self, quant: str, expected: float) -> None:
        """A float tensor has no block and no scale, so its rate is a definition."""
        from lilbee.catalog.models import _quant_bytes_per_param

        assert _quant_bytes_per_param(f"m-{quant}.gguf") == expected

    @pytest.mark.parametrize(
        ("filename", "real_bytes_per_param"),
        [
            ("Ternary-Bonsai-27B-Q2_0.gguf", 0.28202),
            ("Ternary-Bonsai-27B-Q2_g64.gguf", 0.28202),
            ("Ternary-Bonsai-1.7B-Q2_0_g64.gguf", 0.28497),
            ("Bonsai-27B-Q1_0.gguf", 0.14141),
        ],
    )
    def test_a_publishers_own_naming_prices_off_its_bit_width(
        self, filename: str, real_bytes_per_param: float
    ) -> None:
        """ggml names no type here, but the label still says how many bits it packs."""
        from lilbee.catalog.models import _quant_bytes_per_param

        got = _quant_bytes_per_param(filename)
        error = abs(got - real_bytes_per_param) / real_bytes_per_param
        assert error < 0.06, f"{filename}: {got} vs {real_bytes_per_param} is {error:.1%} out"

    def test_a_two_bit_quant_is_not_estimated_as_four(self) -> None:
        """The old fallback priced a 2-bit file at the 4-bit rate, over twice its size."""
        from lilbee.catalog.models import _default_bytes_per_param, _quant_bytes_per_param

        assert _quant_bytes_per_param("m-Q2_g64.gguf") == pytest.approx(
            _default_bytes_per_param() / 2
        )

    def test_a_filename_naming_no_quant_falls_back_to_q4_k(self) -> None:
        from lilbee.catalog.models import _default_bytes_per_param, _quant_bytes_per_param

        assert _quant_bytes_per_param("model.gguf") == _default_bytes_per_param()
        assert _ggml_quant_rates()["Q4_K"] == pytest.approx(_default_bytes_per_param())

    def test_no_estimate_sits_below_its_ggml_type(self) -> None:
        """Bare type names and the suffixed labels publishers really ship.

        The estimate stays at or above the rate of the type its name carries,
        the direction a published file usually lands, so an estimate under that
        rate is arithmetic that went wrong. Iterating bare names alone passed
        while every suffixed label failed.
        """
        from lilbee.catalog.models import _quant_bytes_per_param

        rates = _ggml_quant_rates()
        labels = {name: name for name in rates}
        labels |= {f"{name}_{tail}": name for name in rates for tail in ("L", "XL")}
        below = {
            label: (_quant_bytes_per_param(f"m-{label}.gguf"), rates[base])
            for label, base in labels.items()
            if _quant_bytes_per_param(f"m-{label}.gguf") < rates[base]
        }
        assert not below, f"estimates under the rate of their ggml type: {below}"


class TestSizeEstimateAgainstPublishedFiles:
    """The browse-list figure against the bytes HuggingFace publishes for the file."""

    @pytest.mark.parametrize(("filename", "params", "published_bytes"), _PUBLISHED_GGUF_FILES)
    def test_the_estimate_stays_within_the_cap_and_rounding_of_each_pinned_file(
        self, filename: str, params: int, published_bytes: int
    ) -> None:
        """Each pinned file's estimate lies within the under-read cap and the rounding allowance."""
        from lilbee.catalog.models import estimate_size_gb

        published_gb = published_bytes / 1024**3
        size_gb = estimate_size_gb(params, filename)
        assert published_gb * (1 - _MAX_UNDER_READ) <= size_gb <= published_gb + _GB_ROUNDING, (
            f"{filename}: {size_gb} GB against a published {published_gb:.2f} GB"
        )

    def test_the_reported_ternary_row_no_longer_asks_for_23_gb(self) -> None:
        """The bead's repro: 5.5 GiB of published ternary weights asked for 23 GB of RAM."""
        from lilbee.catalog.models import estimate_min_ram_gb, estimate_size_gb

        size_gb = estimate_size_gb(26_895_998_464, "Ternary-Bonsai-2-27B-PTQ1_0.gguf")
        assert estimate_min_ram_gb(size_gb) < 12.0

    def test_a_ternary_type_is_not_estimated_as_q4_k(self) -> None:
        """TQ1_0 packs 1.69 bits per weight; the old default reported it at 2.7 times that."""
        from lilbee.catalog.models import _default_bytes_per_param, _quant_bytes_per_param

        assert _quant_bytes_per_param("m-TQ1_0.gguf") < _default_bytes_per_param() / 2


class TestGgmlQuantTableComesFromTheLibrary:
    """The quant table the estimate prices with is ``gguf.constants``' own.

    The set of types is pinned so an upstream addition or removal shows up as a
    failure here instead of silently changing what a filename is sized as.
    """

    # Every ggml type whose block packs more than one weight, as of gguf 0.19.
    _EXPECTED_TYPE_COUNT = 26

    def test_the_accessor_returns_the_library_table(self) -> None:
        """Member set and both sizes per member, not just the derived rate."""
        from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

        from lilbee.catalog.refs import ggml_quant_block_sizes

        expected = {
            t.name: GGML_QUANT_SIZES[t] for t in GGMLQuantizationType if GGML_QUANT_SIZES[t][0] > 1
        }
        assert dict(ggml_quant_block_sizes()) == expected

    def test_the_scalar_types_are_left_out(self) -> None:
        """A block of one weight is a scalar type; ``FLOAT_BYTES_PER_PARAM`` prices those."""
        from lilbee.catalog.refs import ggml_quant_block_sizes

        table = ggml_quant_block_sizes()
        assert len(table) == self._EXPECTED_TYPE_COUNT
        assert all(block > 1 for block, _ in table.values())
        assert not {"F16", "BF16", "F32"} & set(table)


class TestGgufStaysOffTheImportPath:
    """Importing the catalog must not pull ``gguf``, which costs numpy and yaml.

    ``gguf`` is a runtime dependency, but its import is about 87 ms cold. Every
    use of it sits inside a cached function so only a command that really
    prices a quant pays that, not every CLI invocation.
    """

    def test_importing_the_catalog_does_not_import_gguf(self) -> None:
        """Run in a fresh interpreter: this session imported ``gguf`` long ago."""
        probe = "import sys, lilbee.catalog.models; print('gguf' in sys.modules)"
        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            encoding="utf-8",
            check=True,
        )
        assert result.stdout.strip() == "False"

    def test_pricing_a_quant_imports_gguf(self) -> None:
        """The other half: the accessor really does reach the library on first use."""
        probe = (
            "import sys; from lilbee.catalog.refs import ggml_bytes_per_param; "
            "ggml_bytes_per_param('Q4_K'); print('gguf' in sys.modules)"
        )
        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            encoding="utf-8",
            check=True,
        )
        assert result.stdout.strip() == "True"


_BAD_ENV_VALUES = [
    "hf_fake\nsecret",
    "hf_fake\rsecret",
    "hf_fake\tsecret",
    "hf_fake secret",
    "hf_fake\u00e9secret",
]


class TestUnsendableHfToken:
    """A refused token reaches every library call as False, the library's anonymous marker."""

    @pytest.fixture(autouse=True)
    def _no_tokens(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.core.config import cfg

        for name in ("LILBEE_HF_TOKEN", "HF_TOKEN"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(cfg, "hf_token", "")
        monkeypatch.setitem(
            sys.modules, "huggingface_hub", MagicMock(get_token=MagicMock(return_value=None))
        )
        _hf_client._warn_unsendable_token.cache_clear()

    @pytest.mark.parametrize("env_name", ["HF_TOKEN", "LILBEE_HF_TOKEN"])
    @pytest.mark.parametrize("bad", _BAD_ENV_VALUES)
    def test_env_token_resolves_to_false_and_warns_once_by_source(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, env_name, bad
    ) -> None:
        monkeypatch.setenv(env_name, bad)
        with caplog.at_level("WARNING"):
            assert hf_token() is False
            assert _hf_client.hf_headers() == {}
        assert "secret" not in caplog.text
        warned = [r.getMessage() for r in caplog.records if "cannot be sent" in r.getMessage()]
        assert len(warned) == 1
        assert env_name in warned[0]
        assert os.environ[env_name] == bad

    @pytest.mark.parametrize("bad", ["hf_fake\nsecret", "hf_fake\x00secret", "hf_fake secret"])
    def test_cfg_token_resolves_to_false_and_warns_by_source(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, bad: str
    ) -> None:
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "hf_token", bad)
        with caplog.at_level("WARNING"):
            assert hf_token() is False
        assert "secret" not in caplog.text
        assert "hf_token setting" in caplog.text

    def test_hub_file_token_resolves_to_false_and_warns_by_source(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setitem(
            sys.modules,
            "huggingface_hub",
            MagicMock(get_token=MagicMock(return_value="hf_fake\nsecret")),
        )
        with caplog.at_level("WARNING"):
            assert hf_token() is False
        assert "secret" not in caplog.text
        assert "token file" in caplog.text

    def test_no_token_stays_none(self) -> None:
        assert hf_token() is None

    def test_repo_listing_passes_false_to_the_api(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HF_TOKEN", "hf_fake\nsecret")
        seen: dict[str, Any] = {}

        class _Api:
            def __init__(self, token: object = None) -> None:
                seen["token"] = token

            def model_info(self, _repo: str, timeout: float | None = None) -> object:
                return SimpleNamespace(siblings=[])

        monkeypatch.setattr("huggingface_hub.HfApi", _Api)
        _hf_client.repo_has_mmproj.cache_clear()
        _hf_client.repo_has_mmproj("org/some-repo")
        assert seen["token"] is False

    def test_file_metadata_passes_false_to_the_library(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.catalog import download

        monkeypatch.setenv("HF_TOKEN", "hf_fake\nsecret")
        fake = MagicMock(return_value=SimpleNamespace(size=1, etag="e"))
        monkeypatch.setattr("huggingface_hub.get_hf_file_metadata", fake)
        download.fetch_remote_file("org/repo", "m.gguf")
        assert fake.call_args.kwargs["token"] is False

    def test_download_config_token_reaches_hf_hub_download(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.catalog import download
        from lilbee.catalog.download import DownloadConfig

        fake = MagicMock(return_value="/tmp/x.gguf")
        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake)
        entry = MagicMock(hf_repo="org/repo")
        download._hf_download_or_translate(
            entry, DownloadConfig(repo_id="org/repo", filename="m.gguf", token=False, cache_dir="c")
        )
        assert fake.call_args.kwargs["token"] is False

    def test_model_pull_hands_false_to_the_download_child(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from lilbee.catalog import download

        monkeypatch.setenv("HF_TOKEN", "hf_fake\nsecret")
        monkeypatch.setattr(download, "_models_dir", lambda: tmp_path)
        child = MagicMock(return_value=tmp_path / "m.gguf")
        monkeypatch.setattr("lilbee.catalog.download_process.download_in_subprocess", child)
        download.download_model(MagicMock(), LLAMA)
        assert child.call_args.args[2] is False

    def test_mmproj_download_hands_false_to_the_fetch(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from lilbee.catalog import download

        monkeypatch.setenv("HF_TOKEN", "hf_fake\nsecret")
        monkeypatch.setattr(download, "_models_dir", lambda: tmp_path)
        projector = download.PlannedFile("mmproj.gguf", 0, None, None)
        monkeypatch.setattr(download, "_projector_file", lambda *_a: projector)
        fetch = MagicMock(return_value=[tmp_path / "mmproj.gguf"])
        monkeypatch.setattr(download, "_transfer", fetch)
        download.download_mmproj(MagicMock(hf_repo="org/repo"))
        assert fetch.call_args.args[2] is False

    def test_load_check_gets_false(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        from lilbee.modelhub.model_manager import ModelManager

        monkeypatch.setenv("HF_TOKEN", "hf_fake\nsecret")
        check = MagicMock()
        monkeypatch.setattr("lilbee.providers.fleet.engines.llama.assert_engine_can_load", check)

        def _resolve(entry: object, engine: object, can_load: Any = None) -> str:
            can_load("org/repo", "m.gguf")
            return "m.gguf"

        monkeypatch.setattr("lilbee.catalog.download.resolve_filename", _resolve)
        ModelManager(tmp_path, cfg, hf_client=make_hf_client(cfg))._resolved_entry(
            PICKS_VISION[0], LLAMA, verify=True
        )
        assert check.call_args.args[2] is False

    def test_no_authorization_header_reaches_the_wire(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A real HfApi call with a bad HF_TOKEN sends no Authorization header."""
        monkeypatch.undo()
        monkeypatch.delenv("LILBEE_HF_TOKEN", raising=False)
        monkeypatch.setenv("HF_TOKEN", "hf_fake\ttoken")
        import huggingface_hub
        from huggingface_hub.utils._http import default_client_factory, set_client_factory

        sent: list[httpx.Request] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return httpx.Response(200, json={"id": "org/repo", "siblings": []})

        set_client_factory(lambda: httpx.Client(transport=httpx.MockTransport(_handler)))
        try:
            huggingface_hub.HfApi(token=hf_token()).model_info("org/repo")
        finally:
            set_client_factory(default_client_factory)
        assert sent
        assert all("authorization" not in r.headers for r in sent)
