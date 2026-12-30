"""Tests for the MCP server tools."""

import asyncio
import contextlib
import errno
import inspect
import json
import logging
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock
from unittest.mock import AsyncMock, MagicMock

import anyio
import pytest
from mcp.server.mcpserver import Context
from mcp.shared.exceptions import MCPError

import lilbee.app.services as svc_mod
from conftest import clean_env
from lilbee.core.client_text import UNEXPECTED_FAILURE_MESSAGE, for_client
from lilbee.core.config import cfg
from lilbee.core.config.enums import OcrMode, SettingCaller, SettingSource
from lilbee.core.config.resolve import builtin_value, read_layers, resolve
from lilbee.crawler.models import CrawlLogin
from lilbee.crawler.task import get_task
from lilbee.crawler.url_filter import UNPARSED_ADDRESS
from lilbee.data.extract.backends.tokenizer import TokenCountError
from lilbee.data.ingest import SyncResult
from lilbee.data.ingest.discovery import ExclusionReason
from lilbee.data.store import (
    DOCUMENTS_PAGE_DEFAULT,
    DOCUMENTS_PAGE_MAX,
    FailedPage,
    SearchChunk,
    SourceSummary,
    Store,
)
from lilbee.data.types import PartialFile
from lilbee.mcp_server import (
    add,
    catalog_browse,
    crawl,
    crawl_status,
    export_dataset,
    import_dataset,
    init,
    list_documents,
    main,
    remove,
    reset,
    search,
    set_http_mounted,
    settings_get,
    settings_list,
    settings_reset,
    settings_set,
    status,
    sync,
    wiki_build,
    wiki_citations,
    wiki_drafts_diff,
    wiki_drafts_list,
    wiki_generate,
    wiki_index,
    wiki_lint,
    wiki_list,
    wiki_prune,
    wiki_read,
    wiki_status,
    wiki_synthesize,
    wiki_update,
    wiki_wipe,
)
from lilbee.providers.base import BACKEND_FAILURE_MESSAGE, ProviderError, ProviderErrorKind
from lilbee.retrieval.query.searcher import SearchReport
from lilbee.runtime import asyncio_loop
from lilbee.runtime.hardware import FitBudget
from lilbee.runtime.progress import (
    CrawlPageFailedEvent,
    EmbedEvent,
    EventType,
    FileStartEvent,
    LibraryUpgradeEvent,
    UpgradePhase,
    noop_callback,
)
from lilbee.wiki.shared import WIKI_DISABLED_ERROR
from tests._crawlberg_stub import StubCrawlberg, complete
from tests._crawlberg_stub import error as crawlberg_error
from tests._held import held_kinds, hold_failed
from tests._mcp_client import mcp_client
from tests._signals import child_preexec
from tests.conftest import summary_of


@pytest.fixture(autouse=True)
def isolated_env(tmp_path):
    """Redirect config paths for all MCP tests."""
    snapshot = cfg.model_copy()

    cfg.data_root = tmp_path
    cfg.documents_dir = tmp_path / "documents"
    cfg.documents_dir.mkdir(exist_ok=True)
    cfg.data_dir = tmp_path / "data"
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    cfg.linked_roots = {}

    yield tmp_path

    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture(autouse=True)
def mock_svc():
    """Provide a mock Services container for all MCP tests."""
    from tests.conftest import make_mock_services

    searcher = MagicMock()
    searcher.search_report.return_value = SearchReport([])
    services = make_mock_services(searcher=searcher)
    svc_mod.set_services(services)
    yield services
    svc_mod.set_services(None)


@pytest.fixture(autouse=True)
def _no_dns():
    """Bypass SSRF DNS resolution in all MCP tests."""
    with mock.patch(
        "lilbee.crawler.url_filter.socket.getaddrinfo",
        return_value=[(2, 1, 6, "", ("93.184.216.34", 0))],
    ):
        yield


_SYNC_NOOP = SyncResult()
_CHAT_REF = "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf"


def _rows(result):
    """The rows (or error) in a search result's structured content."""
    return result.structured_content["result"]


class TestSearch:
    def test_returns_cleaned_results(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport(
            [
                SearchChunk(
                    source="doc.pdf",
                    content_type="pdf",
                    page_start=0,
                    page_end=0,
                    line_start=0,
                    line_end=0,
                    chunk="content",
                    chunk_index=0,
                    vector=[0.1] * 768,
                    distance=0.3,
                ),
            ]
        )
        results = _rows(search("test query", top_k=3))
        assert len(results) == 1
        assert "vector" not in results[0]
        assert results[0]["distance"] == 0.3
        mock_svc.searcher.search_report.assert_called_once_with(
            "test query", top_k=3, chunk_type=None, cancel=None
        )

    def test_empty_results(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport([])
        assert _rows(search("nothing")) == []

    def test_empty_query_returns_error(self, mock_svc):
        result = _rows(search("", top_k=3))
        assert result == {"error": "query must not be empty"}
        mock_svc.searcher.search_report.assert_not_called()

    def test_whitespace_query_returns_error(self, mock_svc):
        result = _rows(search("   ", top_k=3))
        assert result == {"error": "query must not be empty"}
        mock_svc.searcher.search_report.assert_not_called()

    def test_embedding_failure_returns_error(self, mock_svc):
        mock_svc.searcher.search_report.side_effect = RuntimeError("embed failed")
        result = _rows(search("test", top_k=3))
        assert "error" in result
        assert result["error"] == UNEXPECTED_FAILURE_MESSAGE

    def test_scope_wiki_filters_to_wiki_chunks(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport([])
        search("q", top_k=3, scope="wiki")
        mock_svc.searcher.search_report.assert_called_once_with(
            "q", top_k=3, chunk_type="wiki", cancel=None
        )

    def test_scope_raw_filters_to_raw_chunks(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport([])
        search("q", top_k=3, scope="raw")
        mock_svc.searcher.search_report.assert_called_once_with(
            "q", top_k=3, chunk_type="raw", cancel=None
        )

    def test_scope_both_means_no_filter(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport([])
        search("q", top_k=3, scope="both")
        mock_svc.searcher.search_report.assert_called_once_with(
            "q", top_k=3, chunk_type=None, cancel=None
        )

    def test_invalid_scope_falls_back_to_both(self, mock_svc, caplog):
        """Smaller models echo prose like 'indexed docs' back as scope; we
        warn and run the search against the default scope instead of
        hard-erroring, so the model's intent ('do a search') still resolves.
        """
        import logging

        mock_svc.searcher.search_report.return_value = SearchReport([])
        with caplog.at_level(logging.WARNING, logger="lilbee.mcp_server"):
            result = _rows(search("q", top_k=3, scope="bogus"))
        assert result == []
        mock_svc.searcher.search_report.assert_called_once()
        # chunk_type=None means "both" -> no filter at the data layer.
        call_kwargs = mock_svc.searcher.search_report.call_args.kwargs
        assert call_kwargs["chunk_type"] is None
        assert any("unknown scope" in record.message for record in caplog.records)

    def test_non_positive_top_k_falls_back_to_the_default(self, mock_svc, caplog):
        """Same lenient stance as the scope fallback: a model passing top_k=0
        or a negative still gets a search with the configured default instead
        of a negative limit reaching the store."""
        import logging

        mock_svc.searcher.search_report.return_value = SearchReport([])
        with caplog.at_level(logging.WARNING, logger="lilbee.mcp_server"):
            result = _rows(search("q", top_k=-3))
        assert result == []
        assert mock_svc.searcher.search_report.call_args.kwargs["top_k"] == cfg.top_k
        assert any("not positive" in record.message for record in caplog.records)

    def test_returns_searcher_results_unfiltered(self, mock_svc):
        """The relevance cutoff lives in Searcher.search (with the
        lexical-support exemption); MCP must not re-filter on bare distance,
        which dropped both-arm rows the fusion layer deliberately keeps."""
        mock_svc.searcher.search_report.return_value = SearchReport(
            [
                SearchChunk(
                    source="far-but-lexical.md",
                    content_type="text",
                    page_start=0,
                    page_end=0,
                    line_start=0,
                    line_end=0,
                    chunk="PX4471 spotted",
                    chunk_index=0,
                    vector=[0.1],
                    distance=1.4,
                    bm25_score=12.0,
                ),
            ]
        )
        results = _rows(search("PX4471"))
        assert [r["source"] for r in results] == ["far-but-lexical.md"]

    def test_results_carry_a_label_and_no_number(self, mock_svc):
        page = "_web/example.com/guide.md"
        mock_svc.store.web_titles.return_value = {page: "The Guide"}
        chunk = SearchChunk(
            source=page,
            content_type="text",
            page_start=0,
            page_end=0,
            line_start=0,
            line_end=0,
            chunk="text",
            chunk_index=0,
            vector=[0.1],
        )
        mock_svc.searcher.search_report.return_value = SearchReport([chunk])
        [result] = _rows(search("guide"))
        assert result["label"] == "example.com · The Guide"
        assert "citation_number" not in result

    def test_embedder_mismatch_returns_structured_error(self, mock_svc):
        """An agent gets the same adoptable-embedder fields the HTTP 409
        carries, not just prose it would have to parse."""
        from lilbee.data.store import EmbeddingModelMismatchError

        mock_svc.searcher.search_report.side_effect = EmbeddingModelMismatchError(
            persisted_model="orgA/repoA/modelA.gguf",
            persisted_dim=768,
            current_model="orgB/repoB/modelB.gguf",
            current_dim=768,
        )
        result = _rows(search("q"))
        assert result["code"] == "INDEX_EMBEDDER_MISMATCH"
        assert result["persisted_model"] == "orgA/repoA/modelA.gguf"
        assert result["persisted_dim"] == 768
        assert result["adoptable"] is True
        assert "modelA" in result["error"]

    def test_engine_change_carries_the_shared_code(self, mock_svc):
        from lilbee.data.store import EmbeddingEngineChangedError

        mock_svc.searcher.search_report.side_effect = EmbeddingEngineChangedError(
            model="m", dim=8, distance=0.2, verified=True
        )
        result = _rows(search("q"))
        assert result["code"] == "embedding_mismatch"
        assert "lilbee rebuild" in result["error"]
        assert "adoptable" not in result

    def test_omitted_top_k_falls_back_to_cfg(self, mock_svc):
        """settings_set top_k must govern search calls that omit the arg."""
        cfg.top_k = 15
        mock_svc.searcher.search_report.return_value = SearchReport([])
        search("test")
        mock_svc.searcher.search_report.assert_called_once_with(
            "test", top_k=15, chunk_type=None, cancel=None
        )

    def test_keeps_hybrid_results_without_distance(self, mock_svc):
        """Hybrid/RRF results with distance=None are not filtered."""
        mock_svc.searcher.search_report.return_value = SearchReport(
            [
                SearchChunk(
                    source="hybrid.md",
                    content_type="text",
                    page_start=0,
                    page_end=0,
                    line_start=0,
                    line_end=0,
                    chunk="hybrid result",
                    chunk_index=0,
                    vector=[0.1],
                    distance=None,
                ),
            ]
        )
        results = _rows(search("test"))
        assert len(results) == 1
        assert results[0]["source"] == "hybrid.md"


class TestStatus:
    def test_empty_status(self, mock_svc):
        result = status()
        assert "config" in result
        assert result["sources"] == []
        assert result["total_chunks"] == 0

    def test_status_warns_that_a_drifted_setting_needs_a_rebuild(self, mock_svc):
        with mock.patch(
            "lilbee.app.services.chunk_drift_in_store", return_value=["chunk_size", "embed_titles"]
        ):
            result = status()
        (warning,) = result["warnings"]
        assert warning["code"] == "index_settings_drift"
        assert "chunk_size, embed_titles" in warning["message"]
        assert warning["remedy"] == (
            "Run `lilbee rebuild`. Over MCP, call the sync tool, with force_rebuild true "
            "in place of 'lilbee rebuild'."
        )

    def test_status_carries_an_empty_warning_list_when_nothing_drifted(self, mock_svc):
        with mock.patch("lilbee.app.services.chunk_drift_in_store", return_value=[]):
            assert status()["warnings"] == []

    def test_status_is_silent_for_a_drifted_setting_whose_gate_is_off(self, mock_svc):
        from lilbee.app.settings import inert_reindex_keys

        inert = sorted(inert_reindex_keys())
        assert inert, "the default config has an inert reindex key"
        with mock.patch("lilbee.app.services.chunk_drift_in_store", return_value=[inert[0]]):
            assert status()["warnings"] == []

    def test_status_reports_the_drift_of_a_library_it_opens(self, mock_svc):
        mock_svc.store.is_open = False
        with mock.patch("lilbee.app.services.chunk_drift_in_store", return_value=["chunk_size"]):
            assert [w["code"] for w in status()["warnings"]] == ["index_settings_drift"]

    def test_status_during_an_upgrade_stays_the_upgrade_answer(self, mock_svc):
        mock_svc.store.upgrade_progress.return_value = LibraryUpgradeEvent(
            phase=UpgradePhase.WAITING, elapsed_s=1.0
        )
        with mock.patch("lilbee.app.services.chunk_drift_in_store", return_value=["chunk_size"]):
            assert set(status()) == {"detail", "upgrade"}

    def test_with_sources(self, mock_svc):
        mock_svc.store.source_summary.return_value = summary_of(
            [
                {
                    "filename": "test.pdf",
                    "file_hash": "abc123",
                    "chunk_count": 10,
                    "ingested_at": "2026-01-01T00:00:00",
                }
            ]
        )
        result = status()
        assert len(result["sources"]) == 1
        assert result["sources"][0]["filename"] == "test.pdf"
        assert result["total_chunks"] == 10

    def test_status_includes_the_ocr_mode(self):
        cfg.ocr = OcrMode.ALL
        result = status()
        assert result["config"]["ocr"] == "all"

    def test_status_carries_the_scanned_pages_line(self, mock_svc):
        cfg.ocr = OcrMode.AUTO
        cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
        assert status()["ocr_note"] == f"read by {cfg.vision_model}"
        cfg.ocr = OcrMode.OFF
        assert status()["ocr_note"] == "skipped (ocr = off)"

    def test_status_lists_the_partly_read_files_and_counts_them_all(self, mock_svc):
        page = FailedPage.ocr(2, recovered=False)
        mock_svc.store.source_summary.return_value = SourceSummary(0, 0, {}, [], partly_read=2)
        mock_svc.store.partly_read_sources.return_value = ({"scan.pdf": [page]}, 2)
        result = status()
        assert result["partial_total"] == 2
        assert result["partly_read"] == [
            {"name": "scan.pdf", "pages": [{"page": 2, "error": "OCR failed", "recovered": False}]}
        ]

    def test_status_includes_entities_when_enabled(self, mock_svc):
        cfg.entity_extraction = True
        mock_svc.store.open_table.return_value = None
        try:
            result = status()
        finally:
            cfg.entity_extraction = False
        assert result["entities"] == {"types": [], "rows": 0}

    def test_status_omits_entities_when_off(self, mock_svc):
        cfg.entity_extraction = False
        assert status()["entities"] is None

    def test_status_includes_the_index_section(self, mock_svc):
        """MCP status carries the persisted-index identity the HTTP route carries."""
        mock_svc.store.get_meta.return_value = {
            "embedding_model": "org/embed-GGUF/embed.Q4_K_M.gguf",
            "embedding_dim": 768,
        }
        result = status()
        assert result["index"] == {
            "embedding_model": "org/embed-GGUF/embed.Q4_K_M.gguf",
            "embedding_dim": 768,
            "engine_mismatch": None,
            "chunk_drift": [],
        }

    def test_status_index_is_none_before_any_sync(self, mock_svc):
        mock_svc.store.get_meta.return_value = None
        assert status()["index"] is None

    def test_status_exposes_all_four_model_roles(self):
        """MCP status must expose vision + reranker slots so plugin clients see them."""
        result = status()
        assert "chat_model" in result["config"]
        assert "embedding_model" in result["config"]
        assert "vision_model" in result["config"]
        assert "reranker_model" in result["config"]

    def test_status_exposes_memory_tuning_settings(self):
        """MCP status reports the dynamic-ctx tuning knobs so clients can read them."""
        result = status()
        for key in (
            "num_ctx",
            "num_ctx_max",
            "chat_n_ctx_target",
            "flash_attention",
            "kv_cache_type",
            "n_gpu_layers",
            "cpu_moe",
            "n_cpu_moe",
            "ngram_speculation",
            "mtp_speculation",
            "gpu_devices",
        ):
            assert key in result["config"], f"missing {key} in MCP status"
        assert isinstance(result["config"]["kv_cache_type"], str)


class TestALibraryRefusal:
    """A refused library change comes back as a structured error."""

    async def test_sync_reports_a_library_it_cannot_lock(self):
        from lilbee.runtime.lock import LibraryUnlockableError

        refused = for_client(LibraryUnlockableError("The library cannot be locked"))
        with mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=refused):
            result = await sync(retry_skipped=True)

        assert result == {"error": "The library cannot be locked"}

    async def test_a_rebuild_the_embedder_cannot_serve_returns_the_plain_message(self):
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        refused = for_client(
            ProviderError(
                "The embedding model is not available. Nothing was rebuilt.",
                kind=ProviderErrorKind.NOT_FOUND,
            )
        )
        with mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=refused):
            result = await sync(force_rebuild=True)

        assert result == {"error": str(refused)}

    async def test_a_refused_rebuild_reaches_a_client_as_the_plain_message(self):
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        refused = for_client(
            ProviderError("Nothing was rebuilt.", kind=ProviderErrorKind.NOT_FOUND)
        )
        with mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=refused):
            async with mcp_client() as (session, _init, _drop):
                result = await session.call_tool("sync", {"force_rebuild": True})

        assert json.loads(result.content[0].text) == {"error": "Nothing was rebuilt."}

    async def test_sync_that_cannot_open_its_sync_lock_returns_an_error(self):
        cfg.data_root.mkdir(parents=True, exist_ok=True)
        before = sorted(cfg.data_root.rglob("*"))
        refused = OSError(errno.EMFILE, "Too many open files")
        with mock.patch("lilbee.runtime.lock.AsyncReadWriteLock", side_effect=refused):
            result = await sync()

        assert result == {
            "error": (
                f"Cannot change the library: {Path('<data folder>') / 'sync.lock'} "
                "cannot be locked "
                "([Errno 24] Too many open files). "
                "Close some programs or raise the limit of open files, then try again."
            )
        }
        assert sorted(cfg.data_root.rglob("*")) == before

    async def test_add_on_a_data_root_that_cannot_be_locked_adds_nothing(self, tmp_path):
        src = tmp_path / "outside" / "note.txt"
        src.parent.mkdir()
        src.write_text("hello world", encoding="utf-8")
        cfg.data_root.mkdir(parents=True, exist_ok=True)
        before = sorted(cfg.data_root.rglob("*"))
        refused = OSError(errno.EACCES, "Permission denied")
        with mock.patch("lilbee.runtime.lock.ReadWriteLock", side_effect=refused):
            result = await add([str(src)])

        assert result == {
            "error": (
                "Cannot change the library: <data folder> cannot be locked "
                "([Errno 13] Permission denied). Make <data folder> writable, then try again."
            )
        }
        assert sorted(cfg.data_root.rglob("*")) == before
        assert cfg.linked_roots == {}


class TestSync:
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_sync_empty(self, mock_sync):
        result = await sync()
        assert result["added"] == []
        assert result["unchanged"] == 0

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(added=["test.txt"]),
    )
    async def test_sync_with_file(self, mock_sync):
        (cfg.documents_dir / "test.txt").write_text("Hello world content.")
        result = await sync()
        assert "test.txt" in result["added"]

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_sync_passes_recovery_flags(self, mock_sync):
        await sync(force_rebuild=True, retry_skipped=True)
        _, kwargs = mock_sync.call_args
        assert kwargs["force_rebuild"] is True
        assert kwargs["retry_skipped"] is True

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_sync_recovery_flags_default_false(self, mock_sync):
        await sync()
        _, kwargs = mock_sync.call_args
        assert kwargs["force_rebuild"] is False
        assert kwargs["retry_skipped"] is False

    async def test_sync_ocr_options_reach_the_effective_ocr_config(self):
        """sync(ocr=..., ocr_timeout=...) overrides OCR for this sync only."""
        from lilbee.data.extract.document import _effective_ocr_mode, _effective_ocr_timeout

        cfg.ocr = OcrMode.AUTO
        observed: dict[str, object] = {}

        async def fake_sync(*args, **kwargs):
            observed["ocr"] = _effective_ocr_mode()
            observed["ocr_timeout"] = _effective_ocr_timeout()
            return _SYNC_NOOP

        with mock.patch("lilbee.data.ingest.sync", side_effect=fake_sync):
            await sync(ocr=OcrMode.OFF, ocr_timeout=17.0)

        assert observed == {"ocr": OcrMode.OFF, "ocr_timeout": 17.0}
        assert cfg.ocr is OcrMode.AUTO

    async def test_sync_ocr_off_stops_a_set_vision_model(self):
        from lilbee.data.extract.document import ocr_backend
        from lilbee.runtime.progress import OcrBackendUsed

        cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
        observed: list[OcrBackendUsed] = []

        async def fake_sync(*_args, **_kwargs):
            observed.append(ocr_backend())
            return _SYNC_NOOP

        with mock.patch("lilbee.data.ingest.sync", side_effect=fake_sync):
            await sync(ocr=OcrMode.OFF)

        assert observed == [OcrBackendUsed.NONE]

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_sync_rejects_negative_ocr_timeout(self, mock_sync):
        """A negative ocr_timeout is a clean error; sync never runs."""
        result = await sync(ocr_timeout=-5.0)
        assert "error" in result
        mock_sync.assert_not_called()


class TestRemove:
    async def test_holds_a_failed_file_out_as_a_removal(self):
        from lilbee.data.store import HeldOut
        from tests.conftest import make_mock_services

        svc_mod.set_services(make_mock_services(store=Store(cfg)))
        cfg.documents_dir.mkdir(parents=True, exist_ok=True)
        (cfg.documents_dir / "scan.pdf").write_bytes(b"%PDF-1.4")
        hold_failed({"scan.pdf": "h1"})

        result = await remove(["scan.pdf"])

        assert result["removed"] == ["scan.pdf"]
        assert result["not_found"] == []
        assert held_kinds() == {"scan.pdf": HeldOut.REMOVED}

    async def test_a_library_that_cannot_lock_files_refuses_the_remove(self, mock_svc):
        from lilbee.runtime.lock import LockingUnsupportedError

        refused = "/data is on a filesystem that does not support file locking."
        mock_svc.store.remove_documents.side_effect = for_client(LockingUnsupportedError(refused))

        async with mcp_client() as (session, _init, _drop):
            result = await session.call_tool("remove", {"names": ["a.md"]})

        assert json.loads(result.content[0].text) == {"error": refused}

    async def test_removes_known_file(self, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.remove_documents.return_value = RemoveResult(removed=["a.md"], not_found=[])
        result = await remove(["a.md"])
        assert result["removed"] == ["a.md"]
        assert result["not_found"] == []

    async def test_not_found(self, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.remove_documents.return_value = RemoveResult(
            removed=[], not_found=["missing.md"]
        )
        result = await remove(["missing.md"])
        assert result["not_found"] == ["missing.md"]

    async def test_folder_name_expands_to_members(self, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.iter_source_heads.side_effect = lambda: iter(
            [
                {"filename": "docs/a.md"},
                {"filename": "docs/b.md"},
                {"filename": "other.md"},
            ]
        )
        mock_svc.store.missing_sources.return_value = set()
        captured: dict = {}

        def _remove(names, held=None):
            captured["names"] = list(names)
            return RemoveResult(removed=list(names), not_found=[])

        mock_svc.store.remove_documents.side_effect = _remove
        result = await remove(["docs"])
        assert set(captured["names"]) == {"docs/a.md", "docs/b.md"}
        assert set(result["removed"]) == {"docs/a.md", "docs/b.md"}

    async def test_glob_pattern_expands_to_matches(self, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.iter_source_heads.side_effect = lambda: iter(
            [
                {"filename": "a.log"},
                {"filename": "b.log"},
                {"filename": "c.md"},
            ]
        )
        mock_svc.store.missing_sources.return_value = set()
        captured: dict = {}

        def _remove(names, held=None):
            captured["names"] = list(names)
            return RemoveResult(removed=list(names), not_found=[])

        mock_svc.store.remove_documents.side_effect = _remove
        result = await remove(["*.log"])
        assert set(result["removed"]) == {"a.log", "b.log"}


class TestListDocuments:
    def test_returns_documents(self, mock_svc):
        mock_svc.store.get_sources.return_value = [{"filename": "a.md", "chunk_count": 3}]
        mock_svc.store.count_sources.return_value = 1
        result = list_documents()
        assert result["total"] == 1
        assert result["documents"][0]["filename"] == "a.md"
        assert result["has_more"] is False

    def test_empty(self, mock_svc):
        mock_svc.store.get_sources.return_value = []
        mock_svc.store.count_sources.return_value = 0
        result = list_documents()
        assert result["total"] == 0

    def test_pages_through_the_store_listing_the_http_route_uses(self, mock_svc):
        mock_svc.store.get_sources.return_value = [{"filename": "b.md"}]
        mock_svc.store.count_sources.return_value = 5

        result = list_documents(limit=2, offset=1)

        mock_svc.store.get_sources.assert_called_once_with(limit=2, offset=1)
        mock_svc.store.count_sources.assert_called_once_with()
        assert result["documents"] == [
            {"filename": "b.md", "chunk_count": 0, "ocr_page_failures": []}
        ]
        assert result["total"] == 5
        assert result["has_more"] is True

    def test_defaults_match_the_http_route(self, mock_svc):
        mock_svc.store.get_sources.return_value = []
        mock_svc.store.count_sources.return_value = 0

        list_documents()

        mock_svc.store.get_sources.assert_called_once_with(limit=DOCUMENTS_PAGE_DEFAULT, offset=0)

    @pytest.mark.parametrize("limit", [0, -1, DOCUMENTS_PAGE_MAX + 1])
    def test_a_limit_outside_the_http_bounds_is_refused(self, mock_svc, limit):
        result = list_documents(limit=limit)

        assert result == {"error": "limit must be from 1 to 1000"}
        mock_svc.store.get_sources.assert_not_called()

    async def test_the_registered_tool_offers_limit_and_offset(self):
        from lilbee.mcp_server import build_mcp_server

        tools = await build_mcp_server().list_tools()

        (tool,) = [t for t in tools if t.name == "list_documents"]
        assert set(tool.input_schema["properties"]) == {"limit", "offset"}

    def test_a_negative_offset_is_refused(self, mock_svc):
        result = list_documents(offset=-1)

        assert result == {"error": "offset must be 0 or more"}
        mock_svc.store.get_sources.assert_not_called()

    def test_each_document_lists_its_failed_ocr_pages(self, mock_svc):
        mock_svc.store.get_sources.return_value = [
            {
                "filename": "scan.pdf",
                "chunk_count": 3,
                "ocr_page_failures": [{"page": 2, "error": "timed out", "recovered": False}],
            },
            {"filename": "a.md", "chunk_count": 1, "ocr_page_failures": None},
        ]
        documents = list_documents()["documents"]
        assert [doc["ocr_page_failures"] for doc in documents] == [
            [{"page": 2, "error": "OCR failed", "recovered": False}],
            [],
        ]


class TestReset:
    def test_reset_requires_confirm(self):
        result = reset()
        assert "error" in result
        assert "confirm" in result["error"]

    def test_reset_confirm_false(self):
        result = reset(confirm=False)
        assert "error" in result

    def test_reset_clears_everything(self):
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        (cfg.documents_dir / "doc.txt").write_text("content")
        (cfg.data_dir / "db_file").write_text("data")

        result = reset(confirm=True)
        assert result["command"] == "reset"
        assert result["deleted_docs"] == 1
        assert result["deleted_data"] == 1
        assert list(cfg.documents_dir.iterdir()) == []
        assert list(cfg.data_dir.iterdir()) == []

    def test_reset_with_a_held_config_lock_returns_an_error_and_deletes_nothing(self, monkeypatch):
        from filelock import FileLock

        from lilbee.core import settings

        monkeypatch.setattr(settings, "_CONFIG_LOCK_TIMEOUT_S", 0.01)
        (cfg.documents_dir / "doc.txt").write_text("content", encoding="utf-8")
        held = FileLock(str(cfg.data_root / "config.toml") + ".lock")
        held.acquire()
        try:
            result = reset(confirm=True)
        finally:
            held.release()

        assert result["error"].startswith("Could not write config.toml: another lilbee process")
        assert "Nothing was changed." in result["error"]
        assert (cfg.documents_dir / "doc.txt").read_text(encoding="utf-8") == "content"

    @pytest.mark.skipif(
        hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes a read-only file"
    )
    def test_reset_with_a_read_only_config_returns_the_write_refusal_and_deletes_nothing(self):
        (cfg.documents_dir / "doc.txt").write_text("content", encoding="utf-8")
        path = cfg.data_root / "config.toml"
        path.write_text("top_k = 7\n", encoding="utf-8")
        path.chmod(0o444)
        try:
            result = reset(confirm=True)
        finally:
            path.chmod(0o644)

        assert result == {"error": "config.toml is read-only; make it writable and try again."}
        assert (cfg.documents_dir / "doc.txt").read_text(encoding="utf-8") == "content"

    async def test_reset_refused_while_a_sync_runs(self):
        from lilbee.runtime.lock import sync_running

        (cfg.documents_dir / "doc.txt").write_text("content", encoding="utf-8")

        async with sync_running(cfg.data_root):
            result = reset(confirm=True)

        assert (
            "A sync, an import, an add or a wiki build is running on this library"
            in result["error"]
        )
        assert (cfg.documents_dir / "doc.txt").exists()

    def test_reset_empty_dirs(self):
        result = reset(confirm=True)
        assert result["command"] == "reset"
        assert result["deleted_docs"] == 0
        assert result["deleted_data"] == 0

    def test_reset_drops_cached_store(self):
        """reset must invalidate the cached Store so a follow-up sees the empty data dir."""
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        (cfg.documents_dir / "doc.txt").write_text("content")

        with mock.patch("lilbee.mcp_server.reset_store") as mock_reset_store:
            result = reset(confirm=True)
            assert result["command"] == "reset"
            mock_reset_store.assert_called_once()


def _write_project_config(project: Path, text: str) -> None:
    """Write *text* as the config.toml of the library in *project*."""
    root = project / ".lilbee"
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.toml").write_text(text, encoding="utf-8")


class TestInit:
    def test_init_creates_structure(self, tmp_path):
        target = tmp_path / "project"
        target.mkdir()
        result = init(str(target))
        root = target / ".lilbee"
        assert result["command"] == "init"
        assert result["created"] is True
        assert root.is_dir()
        assert (root / "documents").is_dir()
        assert (root / "data").is_dir()
        assert (root / ".gitignore").read_text(encoding="utf-8") == "data/\nexports/\n"

    def test_init_already_exists(self, tmp_path):
        (tmp_path / ".lilbee").mkdir()
        result = init(str(tmp_path))
        assert result["created"] is False

    def test_init_default_cwd(self, tmp_path):
        with mock.patch("pathlib.Path.cwd", return_value=tmp_path):
            result = init()
        assert result["created"] is True
        assert (tmp_path / ".lilbee" / "documents").is_dir()

    def test_init_no_home_dir_restriction(self, tmp_path):
        """Init works outside home directory (BEE-o2e)."""
        target = tmp_path / "anywhere"
        target.mkdir()
        result = init(str(target))
        assert result["created"] is True
        assert (target / ".lilbee").is_dir()

    def test_init_switches_config(self, tmp_path):
        """After init, cfg points to the new project KB (BEE-xlu)."""
        target = tmp_path / "myproject"
        target.mkdir()
        init(str(target))
        root = target / ".lilbee"
        assert cfg.documents_dir == root / "documents"
        assert cfg.data_dir == root / "data"
        assert cfg.lancedb_dir == root / "data" / "lancedb"
        assert cfg.data_root == root

    def test_init_reads_no_config_file_of_the_project_itself(self, tmp_path):
        """A config.toml next to .lilbee belongs to another program."""
        (tmp_path / "config.toml").write_text("top_k = 9\n", encoding="utf-8")
        cfg.top_k = 7
        init(str(tmp_path))
        assert cfg.top_k == 12

    def test_init_existing_also_switches_config(self, tmp_path):
        """Init on existing .lilbee/ still switches config context."""
        root = tmp_path / ".lilbee"
        root.mkdir()
        init(str(tmp_path))
        assert cfg.documents_dir == root / "documents"
        assert cfg.data_root == root

    async def test_init_switches_search_scope_hint_to_the_new_vault(self, tmp_path, monkeypatch):
        """After a vault switch, a live server advertises the new corpus's scopes.

        The hint is computed per list_tools call from current config, so the
        overlay ``init`` applies is on the wire without a re-tune step.
        """
        from lilbee.mcp_server import build_mcp_server

        monkeypatch.setattr(cfg, "wiki", False)
        server = build_mcp_server()

        target = tmp_path / "proj"
        _write_project_config(target, "wiki = true\n")
        init(str(target))

        assert cfg.wiki is True
        search = next(t for t in await server.list_tools() if t.name == "search")
        assert "No wiki layer here" not in (search.description or "")

    def test_bare_name_tag_rejected_after_init(self, tmp_path):
        """The cfg validator rejects bare ``name:tag`` shapes."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="must be a HuggingFace ref"):
            cfg.chat_model = "qwen3:0.6b"

    def test_init_leaves_the_process_environment_alone(self, tmp_path, monkeypatch):
        """``init`` runs on a request thread, so it must not call ``setenv``.

        Ingest workers take the vault from their shard spec (config_scope plus
        the log path), not from the environment the parent had at spawn.
        """
        target = tmp_path / "myproject"
        target.mkdir()
        monkeypatch.setenv("LILBEE_DATA", "/unchanged")

        init(str(target))

        assert os.environ["LILBEE_DATA"] == "/unchanged"

    @pytest.mark.parametrize(
        "text", [None, "", "chunk_overlap = 11\n"], ids=["no-file", "empty-file", "partial-file"]
    )
    def test_init_keeps_the_models_a_root_does_not_name(self, tmp_path, text):
        """A session that enters a fresh project can still embed and chat; the rest is built-in."""
        cfg.chat_model = "ollama/held-chat:latest"
        cfg.embedding_model = "ollama/held-embed:latest"
        cfg.vision_model = "ollama/held-vision:latest"
        cfg.reranker_model = "org/Held-Rerank-GGUF/held-Q4.gguf"
        cfg.chunk_size = 900
        cfg.top_k = 7
        cfg.ocr = OcrMode.ALL
        target = tmp_path / "myproject"
        target.mkdir()
        if text is not None:
            _write_project_config(target, text)

        init(str(target))

        assert cfg.chat_model == "ollama/held-chat:latest"
        assert cfg.embedding_model == "ollama/held-embed:latest"
        assert cfg.vision_model == "ollama/held-vision:latest"
        assert cfg.reranker_model == "org/Held-Rerank-GGUF/held-Q4.gguf"
        assert (cfg.chunk_size, cfg.top_k, cfg.ocr) == (512, 12, OcrMode.AUTO)

    def test_init_overlays_per_root_config_toml(self, tmp_path):
        """init() must read the config.toml of the project's library, the same fix as
        the CLI's --data-dir entry point. Without this, switching the MCP
        session to a project that has its own model preferences silently
        keeps the previously-active models."""
        cfg.chat_model = "ollama/stale-global:latest"
        cfg.embedding_model = "ollama/stale-embed:latest"
        target = tmp_path / "myproject"
        _write_project_config(
            target,
            'chat_model = "ollama/qwen3:4b"\nembedding_model = "ollama/nomic-embed-text:v1.5"\n',
        )

        init(str(target))

        assert cfg.chat_model == "ollama/qwen3:4b"
        assert cfg.embedding_model == "ollama/nomic-embed-text:v1.5"

    def test_init_keeps_a_reranker_model_the_project_cleared(self, tmp_path):
        """An empty reranker_model in the project's config.toml clears the ambient one."""
        cfg.reranker_model = "org/Ambient-Rerank-GGUF/ambient-Q4_K_M.gguf"
        cfg.top_k = 5
        target = tmp_path / "myproject"
        _write_project_config(target, 'reranker_model = ""\ntop_k = 9\n')

        init(str(target))

        assert cfg.reranker_model == ""
        assert cfg.top_k == 9


class TestHttpDaemonGate:
    """init/reset refuse to run on the shared HTTP daemon (teardown-race guard)."""

    def test_init_refused_on_http_daemon_without_mutating_cfg(self, tmp_path):
        before = cfg.data_root
        set_http_mounted(True)
        try:
            result = init(str(tmp_path / "proj"))
        finally:
            set_http_mounted(False)
        assert "error" in result
        assert "HTTP server" in result["error"]
        assert not (tmp_path / "proj" / ".lilbee").exists()  # no side effects
        assert cfg.data_root == before  # cfg untouched

    def test_reset_refused_on_http_daemon(self):
        set_http_mounted(True)
        try:
            result = reset(confirm=True)
        finally:
            set_http_mounted(False)
        assert "error" in result
        assert "HTTP server" in result["error"]

    def test_init_allowed_on_stdio(self, tmp_path):
        set_http_mounted(False)  # stdio default
        result = init(str(tmp_path / "proj"))
        assert result.get("command") == "init"

    def test_provider_switch_refused_on_http_daemon(self, isolated_env):
        # settings_set('llm_provider') triggers reset_services(); refuse it on the
        # daemon for the same teardown-race reason init/reset are refused.
        cfg.data_root = isolated_env
        before = cfg.llm_provider
        set_http_mounted(True)
        try:
            result = settings_set({"llm_provider": "remote"})
        finally:
            set_http_mounted(False)
        assert "error" in result
        assert "HTTP server" in result["error"]
        assert cfg.llm_provider == before  # no teardown, cfg untouched

    def test_non_provider_settings_allowed_on_http_daemon(self, isolated_env):
        cfg.data_root = isolated_env
        set_http_mounted(True)
        try:
            result = settings_set({"top_k": 7})
        finally:
            set_http_mounted(False)
        assert result["command"] == "settings_set"
        assert cfg.top_k == 7

    def test_provider_reset_refused_on_http_daemon(self, isolated_env):
        # settings_reset(['llm_provider']) also triggers reset_services(); the
        # daemon must refuse it just like settings_set and init/reset.
        cfg.data_root = isolated_env
        before = cfg.llm_provider
        set_http_mounted(True)
        try:
            result = settings_reset(["llm_provider"])
        finally:
            set_http_mounted(False)
        assert "error" in result
        assert "HTTP server" in result["error"]
        assert cfg.llm_provider == before

    def test_non_provider_reset_allowed_on_http_daemon(self, isolated_env):
        from lilbee.core.config import Config

        cfg.data_root = isolated_env
        cfg.top_k = 99
        set_http_mounted(True)
        try:
            result = settings_reset(["top_k"])
        finally:
            set_http_mounted(False)
        assert result["command"] == "settings_reset"
        assert cfg.top_k == Config.model_fields["top_k"].default  # actually reset


class TestAdd:
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_a_missing_path_says_where_paths_resolve(self, _mock_sync, tmp_path):
        """A remote caller sends paths from its own disk; say whose disk we read.

        The bare path this used to return read as a transient hiccup, and an
        agent driving a remote server reported the add as done over an
        untouched index.
        """
        result = await add([str(tmp_path / "not-here.pdf")])

        assert result.get("error"), "an add that indexed nothing must not look like success"
        # Read the message, not repr(dict): on Windows the repr doubles every
        # backslash and a path never matches.
        message = result["error"]
        assert "not-here.pdf" in message
        assert "lilbee server" in message
        assert str(cfg.documents_dir) in message, "name the root so the caller can retry"

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_one_good_path_still_succeeds_beside_a_bad_one(self, _mock_sync, tmp_path):
        """Partial success stays success: only a total miss is an error."""
        good = tmp_path / "real.txt"
        good.write_text("hello")

        result = await add([str(good), str(tmp_path / "missing.txt")])

        assert not result.get("error")
        assert "real.txt" in result["copied"]
        assert result["warning"] == "some files could not be processed"

    @pytest.mark.parametrize(
        "failure",
        [
            for_client(
                ProviderError("The embedder is not available.", kind=ProviderErrorKind.NOT_FOUND)
            ),
            TokenCountError(),
        ],
        ids=["provider-error", "token-count-error"],
    )
    async def test_a_failed_sync_after_the_add_returns_the_failure_as_a_tool_error(
        self, tmp_path, failure
    ):
        good = tmp_path / "real.txt"
        good.write_text("hello", encoding="utf-8")

        with mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=failure):
            result = await add([str(good)])

        assert result == {"error": str(failure)}

    @staticmethod
    async def _stop_add_mid_sync(src, *, agent_cancels: bool) -> None:
        """Call add through a real client; stop it mid-sync by an agent cancel or a drop.

        Returns once the server's sync has been cancelled and unwound.
        """
        started, unwound = anyio.Event(), anyio.Event()

        async def _parked(**kwargs):
            started.set()
            try:
                await anyio.sleep(30)
            finally:
                unwound.set()

        with mock.patch("lilbee.data.ingest.sync", new=_parked):
            async with mcp_client() as (session, _init, drop):

                async def _call_add() -> None:
                    with contextlib.suppress(MCPError):  # the dropped connection
                        await session.call_tool("add", {"paths": [str(src)]})

                async with anyio.create_task_group() as tg:
                    tg.start_soon(_call_add)
                    await started.wait()
                    assert cfg.linked_roots == {"scan.txt": str(src.resolve())}
                    if not agent_cancels:
                        await drop()
                    tg.cancel_scope.cancel()
                with anyio.fail_after(10):
                    await unwound.wait()
                await drop()

    @pytest.mark.parametrize("agent_cancels", [True, False], ids=["agent_cancel", "dropped"])
    async def test_a_stopped_add_keeps_the_source_for_the_next_sync(self, tmp_path, agent_cancels):
        """Neither an agent cancel nor a dropped connection un-registers what the add registered."""
        src = tmp_path / "scan.txt"
        src.write_text("hello world", encoding="utf-8")

        await self._stop_add_mid_sync(src, agent_cancels=agent_cancels)

        assert cfg.linked_roots == {"scan.txt": str(src.resolve())}

    async def test_a_cancelled_in_process_call_keeps_the_source(self, tmp_path):
        """A cancelled direct call keeps what the add registered."""
        src = tmp_path / "scan.txt"
        src.write_text("hello world", encoding="utf-8")

        with (
            mock.patch(
                "lilbee.data.ingest.sync",
                new_callable=AsyncMock,
                side_effect=asyncio.CancelledError,
            ),
            pytest.raises(asyncio.CancelledError),
        ):
            await add([str(src)])

        assert cfg.linked_roots == {"scan.txt": str(src.resolve())}

    async def test_a_failed_sync_keeps_the_source_for_the_next_sync(self, tmp_path):
        """A sync that raises keeps what the add registered."""
        src = tmp_path / "scan.txt"
        src.write_text("hello world", encoding="utf-8")

        with mock.patch(
            "lilbee.data.ingest.sync",
            new_callable=AsyncMock,
            side_effect=RuntimeError("sync exploded"),
        ):
            async with mcp_client() as (session, _init, _drop):
                result = await session.call_tool("add", {"paths": [str(src)]})

        assert result.is_error
        assert cfg.linked_roots == {"scan.txt": str(src.resolve())}

    @pytest.mark.parametrize("tool", ["sync", "add"])
    @pytest.mark.parametrize("window_only", [False, True])
    async def test_an_embed_engine_that_cannot_warm_ends_on_the_plain_refusal(
        self, tmp_path, tool, window_only
    ):
        """The sync and add tools return the one message that names the model, the
        chunk size and the fix, for a warm that fails and for a window below one chunk."""
        from lilbee.data.extract.chunk import EmbedWarmError, EmbedWindowError

        refusal = (
            EmbedWindowError("m: The embedding model accepts 2040 tokens. Set chunk_size to 1912.")
            if window_only
            else EmbedWarmError("nomic-ai/nomic-embed-text-v1.5#safetensors", 8064, 120.0)
        )
        src = tmp_path / "scan.txt"
        src.write_text("hello world", encoding="utf-8")
        arguments = {"paths": [str(src)]} if tool == "add" else {}

        with mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=refusal):
            async with mcp_client() as (session, _init, _drop):
                result = await session.call_tool(tool, arguments)

        assert json.loads(result.content[0].text) == {"error": str(refusal)}

    @pytest.mark.parametrize(
        ("tool", "arguments", "detail"),
        [
            ("add", {"paths": ["x"], "ocr": "some"}, "'auto', 'all' or 'off'"),
        ],
    )
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_a_bad_ocr_argument_is_an_error(self, mock_sync, tool, arguments, detail):
        """Over the wire, an ocr value outside the modes is an error."""
        async with mcp_client() as (session, _init, _drop):
            result = await session.call_tool(tool, arguments)

        assert result.is_error
        assert detail in result.content[0].text
        mock_sync.assert_not_called()

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_ocr_over_the_wire_reaches_the_sync(self, mock_sync, tmp_path):
        from lilbee.data.extract.document import _effective_ocr_mode

        observed: list[OcrMode] = []

        async def fake_sync(*_args, **_kwargs):
            observed.append(_effective_ocr_mode())
            return _SYNC_NOOP

        mock_sync.side_effect = fake_sync
        async with mcp_client() as (session, _init, _drop):
            result = await session.call_tool("sync", {"ocr": "all"})

        assert not result.is_error
        assert observed == [OcrMode.ALL]

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_add_single_file(self, mock_sync, tmp_path):
        src = tmp_path / "test.txt"
        src.write_text("hello world")

        result = await add([str(src)])

        assert result["command"] == "add"
        assert "test.txt" in result["copied"]
        assert result["errors"] == []
        assert result["name_taken"] == []
        # Registered in place, not copied into documents_dir.
        assert cfg.linked_roots == {"test.txt": str(src.resolve())}
        mock_sync.assert_awaited_once()

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_add_nonexistent_path(self, mock_sync, tmp_path):
        """An add that indexed nothing is an error, not a success with a note."""
        result = await add(["/no/such/path.txt"])

        assert result.get("error")
        assert "/no/such/path.txt" in str(result)

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_add_nonexistent_reports_the_server_and_its_root(self, mock_sync):
        """The caller has to know whose filesystem was read to fix the path.

        This used to be a `warning` inside a success envelope (BEE-dlj), which
        a remote caller read as "mostly fine" over an index nothing reached.
        """
        result = await add(["/no/such/path.txt"])
        assert result.get("error")
        message = result["error"]
        assert "lilbee server" in message
        assert str(cfg.documents_dir) in message

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_add_existing_no_force(self, mock_sync, tmp_path):
        # A live root already holds the "exist" label; a same-basename source is
        # skipped without force.
        from lilbee.core import settings

        one = tmp_path / "a" / "exist"
        one.mkdir(parents=True)
        settings.update_values(cfg.data_root, {"linked_roots": {"exist": str(one)}})
        two = tmp_path / "b" / "exist"
        two.mkdir(parents=True)

        result = await add([str(two)])

        assert "exist" in result["name_taken"]
        assert result["copied"] == []
        assert cfg.linked_roots == {"exist": str(one)}  # unchanged

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_add_existing_with_force(self, mock_sync, tmp_path):
        from lilbee.core import settings

        one = tmp_path / "a" / "exist"
        one.mkdir(parents=True)
        settings.update_values(cfg.data_root, {"linked_roots": {"exist": str(one)}})
        two = tmp_path / "b" / "exist"
        two.mkdir(parents=True)

        result = await add([str(two)], force=True)

        assert "exist" in result["copied"]
        assert result["name_taken"] == []
        assert cfg.linked_roots == {"exist": str(two.resolve())}  # re-pointed

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_overlapping_path_beside_a_refused_file_syncs(self, mock_sync, tmp_path):
        """An overlapping path reaches the corpus, so a refused sibling is a warning."""
        from lilbee.core import settings

        root = tmp_path / "root"
        sub = root / "sub"
        sub.mkdir(parents=True)
        settings.update_values(cfg.data_root, {"linked_roots": {"root": str(root)}})
        logo = tmp_path / "logo.svg"
        logo.write_text("<svg/>", encoding="utf-8")

        result = await add([str(sub), str(logo)])

        assert not result.get("error")
        assert result["overlapping"] == ["sub"]
        assert result["copied"] == []
        assert result["errors"] == [f"logo.svg: {ExclusionReason.VECTOR_GRAPHIC}"]
        assert result["warning"] == "some files could not be processed"
        mock_sync.assert_awaited_once()

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_add_directory(self, mock_sync, tmp_path):
        src_dir = tmp_path / "mydir"
        src_dir.mkdir()
        (src_dir / "a.txt").write_text("a")

        result = await add([str(src_dir)])

        assert "mydir" in result["copied"]
        assert cfg.linked_roots == {"mydir": str(src_dir.resolve())}

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_add_with_ocr_applies_to_that_sync_only(self, mock_sync, tmp_path):
        from lilbee.data.extract.document import _effective_ocr_mode

        src = tmp_path / "scan.pdf"
        src.write_bytes(b"%PDF-fake")
        cfg.ocr = OcrMode.AUTO
        observed: list[OcrMode] = []

        async def fake_sync(*_args, **_kwargs):
            observed.append(_effective_ocr_mode())
            return _SYNC_NOOP

        mock_sync.side_effect = fake_sync
        await add([str(src)], ocr=OcrMode.ALL)

        assert observed == [OcrMode.ALL]
        assert cfg.ocr is OcrMode.AUTO

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=RuntimeError("boom"))
    async def test_add_ocr_override_ends_on_error(self, mock_sync, tmp_path):
        from lilbee.data.extract.document import _effective_ocr_mode

        src = tmp_path / "file.txt"
        src.write_text("content")
        cfg.ocr = OcrMode.AUTO

        with pytest.raises(RuntimeError, match="boom"):
            await add([str(src)], ocr=OcrMode.OFF)

        assert _effective_ocr_mode() is OcrMode.AUTO

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_add_rejects_negative_ocr_timeout(self, mock_sync, tmp_path):
        """A negative ocr_timeout is a clean error; nothing is registered or synced."""
        src = tmp_path / "file.txt"
        src.write_text("content", encoding="utf-8")

        result = await add([str(src)], ocr_timeout=-5.0)

        assert "error" in result
        assert cfg.linked_roots == {}
        mock_sync.assert_not_called()

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_add_empty_paths(self, mock_sync):
        result = await add([])

        assert result["copied"] == []
        assert result["name_taken"] == []
        assert result["errors"] == []

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(failed=["bad.md"]),
    )
    async def test_add_sync_failures_has_warning(self, mock_sync, tmp_path):
        """Sync failures produce a warning field (BEE-wmn)."""
        src = tmp_path / "bad.md"
        src.write_text("content")
        result = await add([str(src)])
        assert "warning" in result

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(
            added=["scan.pdf"],
            partial=[PartialFile("scan.pdf", [FailedPage.ocr(2, recovered=False)])],
        ),
    )
    async def test_add_reports_partly_read_files_with_a_warning(self, mock_sync, tmp_path):
        src = tmp_path / "scan.pdf"
        src.write_bytes(b"%PDF-1.4")
        result = await add([str(src)])
        assert result["warning"] == "some files were partly read"
        assert result["sync"]["partial"] == [
            {"name": "scan.pdf", "pages": [{"page": 2, "error": "OCR failed", "recovered": False}]}
        ]

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(
            added=["scan.pdf"],
            partial=[PartialFile("scan.pdf", [FailedPage.ocr(2, recovered=False)])],
            failed=["bad.pdf"],
            reasons={"bad.pdf": "the file is encrypted"},
        ),
    )
    async def test_sync_output_carries_partial_files_and_reasons(self, mock_sync):
        result = await sync()
        assert result["partial"] == [
            {"name": "scan.pdf", "pages": [{"page": 2, "error": "OCR failed", "recovered": False}]}
        ]
        assert result["reasons"] == {"bad.pdf": "the file is encrypted"}


class TestMain:
    @mock.patch("lilbee.mcp_server.build_mcp_server")
    def test_main_serves_stdio(self, mock_build):
        mock_build.return_value.run_stdio_async = AsyncMock()
        main()
        mock_build.return_value.run_stdio_async.assert_awaited_once()

    @mock.patch("lilbee.mcp_server.build_mcp_server")
    @mock.patch("lilbee.mcp_server.get_services", side_effect=RuntimeError("boom"))
    def test_main_stops_on_a_failed_services_build(self, mock_get_services, mock_build, caplog):
        """A failed startup build ends the start with the HTTP server's error; nothing serves."""
        with (
            caplog.at_level(logging.ERROR, logger="lilbee.mcp_server"),
            pytest.raises(RuntimeError, match="boom"),
        ):
            main()
        assert "The services build failed" in caplog.text
        mock_build.assert_not_called()

    @mock.patch("lilbee.mcp_server.build_mcp_server")
    @mock.patch("lilbee.mcp_server.fill_empty_chat_model", side_effect=OSError("registry"))
    def test_main_stops_on_a_failed_chat_model_fill(self, mock_fill, mock_build, caplog):
        """The chat-model fill is part of the build, as in the HTTP server."""
        with (
            caplog.at_level(logging.ERROR, logger="lilbee.mcp_server"),
            pytest.raises(OSError, match="registry"),
        ):
            main()
        assert "The services build failed" in caplog.text
        mock_build.assert_not_called()

    @mock.patch("lilbee.mcp_server.build_mcp_server")
    @mock.patch("lilbee.mcp_server.get_services", side_effect=svc_mod.ServicesStoppingError)
    def test_main_stops_on_a_stop_during_the_build(self, mock_get_services, mock_build, caplog):
        """A stop during the build ends the start without a build error."""
        with (
            caplog.at_level(logging.INFO, logger="lilbee.mcp_server"),
            pytest.raises(svc_mod.ServicesStoppingError),
        ):
            main()
        assert "A stop arrived during the services build" in caplog.text
        assert "The services build failed" not in caplog.text
        mock_build.assert_not_called()

    @mock.patch("lilbee.mcp_server.build_mcp_server")
    def test_main_gives_the_terminate_handler_back_when_the_loop_ends(self, mock_build):
        """The loop takes SIGTERM while it serves, and its close returns the handler it found."""
        previous = signal.getsignal(signal.SIGTERM)
        seen: list[object] = []

        async def serve() -> None:
            seen.append(signal.getsignal(signal.SIGTERM))

        try:
            # The loop takes only the signals the process routed, as mcp_cmd does before main.
            routed = svc_mod._lifecycle._on_hard_exit
            signal.signal(signal.SIGTERM, routed)
            asyncio_loop.watch_main_runs(svc_mod.loop_takes_signals)
            mock_build.return_value.run_stdio_async = serve
            main()
            after = signal.getsignal(signal.SIGTERM)
        finally:
            signal.signal(signal.SIGTERM, previous)
        assert seen != [routed]
        assert after is routed

    @pytest.mark.skipif(sys.platform == "win32", reason="The proactor loop sets its own wakeup fd")
    @mock.patch("lilbee.mcp_server.build_mcp_server")
    def test_the_stdio_loop_holds_the_signal_wakeup_fd_while_it_serves(self, mock_build):
        """The idle loop holds the signal wakeup fd while it serves and gives it back after."""
        before = signal.set_wakeup_fd(-1)
        signal.set_wakeup_fd(before)
        seen: list[int] = []

        async def serve() -> None:
            held = signal.set_wakeup_fd(-1)
            signal.set_wakeup_fd(held)
            seen.append(held)

        saved = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}
        try:
            # The loop takes only the signals the process routed, as mcp_cmd does before main.
            for sig in saved:
                signal.signal(sig, svc_mod._lifecycle._on_hard_exit)
            asyncio_loop.watch_main_runs(svc_mod.loop_takes_signals)
            mock_build.return_value.run_stdio_async = serve
            main()
        finally:
            for sig, handler in saved.items():
                signal.signal(sig, handler)

        assert seen[0] not in (-1, before)
        after = signal.set_wakeup_fd(before)
        assert after == before


_STOP_TIMEOUT_S = 60.0


def _initialize_request() -> bytes:
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }
    return (json.dumps(request) + "\n").encode()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows delivers no SIGTERM to a handler")
class TestMcpProcessSignals:
    """A real ``lilbee mcp`` with stdin held open ends on Ctrl-C and on terminate."""

    @pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["sigint", "sigterm"])
    def test_a_signal_ends_the_server_with_the_signal_status(self, tmp_path, sig):
        env = {
            **clean_env(tmp_path),
            "LILBEE_CONFIG_DIR": str(tmp_path / "config"),
            "LILBEE_ENGINE_DIR": str(tmp_path / "engine"),
            "LILBEE_NO_SPLASH": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        server = subprocess.Popen(
            [sys.executable, "-m", "lilbee", "mcp"],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            preexec_fn=child_preexec(),
        )
        try:
            assert server.stdin is not None
            assert server.stdout is not None
            server.stdin.write(_initialize_request())
            server.stdin.flush()
            assert b'"result"' in server.stdout.readline()
            server.send_signal(sig)
            status = server.wait(timeout=_STOP_TIMEOUT_S)
        finally:
            if server.poll() is None:
                server.kill()
                server.wait()
            for stream in (server.stdin, server.stdout):
                if stream is not None:
                    stream.close()
        assert status == 128 + sig


class TestLoggedServicesBuildSignal:
    """A stop signal ends the build with a system exit; only a requested stop gets the line."""

    @pytest.mark.parametrize(("requested", "logged"), [(True, True), (False, False)])
    def test_a_system_exit_logs_the_stop_line_only_for_a_requested_stop(
        self, monkeypatch, caplog, requested, logged
    ):
        monkeypatch.setattr(svc_mod, "_lifecycle", SimpleNamespace(stop_requested=requested))
        logger = logging.getLogger("test.logged_services_build")
        with (
            caplog.at_level(logging.INFO, logger=logger.name),
            pytest.raises(SystemExit),
            svc_mod.logged_services_build(logger),
        ):
            raise SystemExit(143)
        assert ("A stop arrived during the services build" in caplog.text) is logged


_BUILD_DRIVER = """
import ctypes, functools, importlib, linecache, operator, signal, sys, threading, time
MODE, COMMAND = sys.argv[1], sys.argv[2]
server = importlib.import_module(f"lilbee.{COMMAND}_server")
def build():
    sys.stderr.write("BUILD-STARTED\\n")
    sys.stderr.flush()
    if MODE == "fail":
        raise RuntimeError("no model installed")
    if MODE.startswith("watch-"):
        return
    if MODE.isdigit():
        # The signal lands just before a blocking call of the load. The C raise does not
        # run Python's handler (os.kill does), and no bytecode runs before the sleep.
        send = functools.partial(ctypes.CDLL(None)["raise"], int(MODE))
        list(map(operator.call, [send, functools.partial(time.sleep, 120)]))
    time.sleep(120)
def at_the_reacquire(frame, event, arg):
    # The signal lands in the main thread as the build worker's start takes its lock back.
    line = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
    if event == "line" and "_acquire_restore(saved_state)" in line:
        sys.settrace(None)
        sys.stderr.write("IN-THE-START\\n")
        signal.raise_signal(int(MODE.removeprefix("start-")))
    return at_the_reacquire
def before_the_watch(frame, event, arg):
    # The signal lands before the stop watch's thread start is held.
    if frame.f_code.co_name == "start_thread" and frame.f_locals["thread"].name == "stop-watch":
        sys.settrace(None)
        sys.stderr.write("BEFORE-THE-WATCH\\n")
        signal.raise_signal(int(MODE.removeprefix("watch-")))
def trace(frame, event, arg):
    if frame.f_code is threading.Condition.wait.__code__:
        start = frame.f_back.f_back
        if start is not None and start.f_code is threading.Thread.start.__code__:
            if start.f_locals["self"].name == "lilbee-signalable":
                return at_the_reacquire
server.get_services = build
server.fill_empty_chat_model = lambda: []
sys.argv = ["lilbee", COMMAND]
from lilbee.runtime.launcher import main
if MODE.startswith("start-"):
    sys.settrace(trace)
if MODE.startswith("watch-"):
    sys.settrace(before_the_watch)
main()
"""

# Below the runner's limit for one test, so a server that misses the stop fails only its test.
_BUILD_STOP_TIMEOUT_S = 30.0


@pytest.mark.skipif(sys.platform == "win32", reason="Windows delivers no SIGTERM to a handler")
class TestMcpProcessBuild:
    """A real stdio server whose services build fails or is stopped mid-build."""

    def _start(self, tmp_path, mode, command="mcp"):
        env = {
            **clean_env(tmp_path),
            "LILBEE_CONFIG_DIR": str(tmp_path / "config"),
            "LILBEE_ENGINE_DIR": str(tmp_path / "engine"),
            "LILBEE_NO_SPLASH": "1",
            "LILBEE_LOG_LEVEL": "INFO",
            "PYTHONIOENCODING": "utf-8",
        }
        return subprocess.Popen(
            [sys.executable, "-c", _BUILD_DRIVER, mode, command],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=child_preexec(),
        )

    def test_a_failed_build_exits_one_with_one_plain_line(self, tmp_path):
        server = self._start(tmp_path, "fail")
        out, err = server.communicate(timeout=_STOP_TIMEOUT_S)
        assert server.returncode == 1, err.decode()
        assert out == b""
        text = err.decode()
        assert "lilbee: the MCP server failed: no model installed" in text
        assert "╭" not in text

    @pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["sigint", "sigterm"])
    def test_a_stop_during_the_build_logs_one_stop_line(self, tmp_path, sig):
        server = self._start(tmp_path, "sleep")
        try:
            assert server.stderr is not None
            for line in server.stderr:
                if b"BUILD-STARTED" in line:
                    break
            server.send_signal(sig)
            _, err = server.communicate(timeout=_BUILD_STOP_TIMEOUT_S)
        finally:
            if server.poll() is None:
                server.kill()
                server.wait()
        assert server.returncode == 128 + sig, err.decode()
        assert err.decode().count("A stop arrived during the services build") == 1

    @pytest.mark.parametrize("command", ["mcp", "acp"])
    @pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["sigint", "sigterm"])
    def test_a_stop_just_before_a_blocking_call_of_the_build_ends_the_server(
        self, tmp_path, sig, command
    ):
        server = self._start(tmp_path, str(int(sig)), command)
        try:
            _, err = server.communicate(timeout=_BUILD_STOP_TIMEOUT_S)
        finally:
            if server.poll() is None:
                server.kill()
                server.wait()
        assert server.returncode == 128 + sig, err.decode()
        assert err.decode().count("A stop arrived during the services build") == 1

    @pytest.mark.parametrize("command", ["mcp", "acp"])
    @pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["sigint", "sigterm"])
    def test_a_stop_during_the_start_of_the_build_worker_ends_the_server(
        self, tmp_path, sig, command
    ):
        server = self._start(tmp_path, f"start-{int(sig)}", command)
        try:
            _, err = server.communicate(timeout=_BUILD_STOP_TIMEOUT_S)
        finally:
            if server.poll() is None:
                server.kill()
                server.wait()
        assert "IN-THE-START" in err.decode(), err.decode()
        assert server.returncode == 128 + sig, err.decode()
        assert "Traceback" not in err.decode()
        assert err.decode().count("A stop arrived during the services build") == 1

    @pytest.mark.parametrize("command", ["mcp", "acp"])
    @pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP"])
    def test_a_stop_before_the_stop_watch_starts_ends_the_server(self, tmp_path, name, command):
        sig = getattr(signal, name)
        server = self._start(tmp_path, f"watch-{int(sig)}", command)
        try:
            _, err = server.communicate(timeout=_BUILD_STOP_TIMEOUT_S)
        finally:
            if server.poll() is None:
                server.kill()
                server.wait()
        assert "BEFORE-THE-WATCH" in err.decode(), err.decode()
        assert server.returncode == 128 + sig, err.decode()
        assert "Traceback" not in err.decode()


class TestAddWithUrls:
    async def test_add_url_without_crawler(self, isolated_env):
        """Adding URLs when the crawler extra is not installed returns error."""
        with mock.patch("lilbee.mcp_server.crawler_available", return_value=False):
            result = await add(paths=["https://example.com"])
            assert "error" in result
            assert "pip install" in result["error"].lower()

    async def test_add_url_with_a_crawler_that_cannot_load(self, isolated_env, broken_crawlberg):
        result = await add(paths=["https://example.com"])
        assert broken_crawlberg in result["error"]
        assert "pip install --force-reinstall 'lilbee[crawler]'" in result["error"]

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    @mock.patch("lilbee.crawler.crawl_and_save", new_callable=AsyncMock)
    async def test_add_url(self, mock_crawl, mock_sync, _mock_avail, isolated_env):
        """URLs in paths list are routed to the crawler."""
        from pathlib import Path

        mock_crawl.return_value = [Path(str(isolated_env / "documents" / "_web" / "page.md"))]
        result = await add(paths=["https://example.com"])
        assert result["crawled"] == 1
        mock_crawl.assert_awaited_once()

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    @mock.patch("lilbee.crawler.url_filter.socket.getaddrinfo")
    @mock.patch("lilbee.crawler.crawl_and_save", new_callable=AsyncMock)
    async def test_add_sends_the_stored_login_only_to_its_host(
        self, mock_crawl, _mock_dns, mock_sync, _mock_avail, isolated_env, monkeypatch
    ):
        """add() resolves the login as CLI add does."""
        monkeypatch.setattr(cfg, "crawl_login_host", "example.com")
        monkeypatch.setattr(cfg, "crawl_cookie", "s=stored")
        mock_crawl.return_value = []
        await add(paths=["https://example.com/a"])
        assert mock_crawl.call_args.kwargs["login"] == CrawlLogin(cookie="s=stored")
        await add(paths=["https://other.example/a"])
        assert mock_crawl.call_args.kwargs["login"] == CrawlLogin()

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    @mock.patch("lilbee.crawler.url_filter.socket.getaddrinfo")
    @mock.patch("lilbee.crawler.crawl_and_save", new_callable=AsyncMock)
    async def test_add_says_when_it_withholds_the_stored_login(
        self, mock_crawl, _mock_dns, mock_sync, _mock_avail, isolated_env, monkeypatch
    ):
        """The note is the one `lilbee add` prints, and only a withheld login brings it."""
        from lilbee.cli.commands.crawl_login import STORED_LOGIN_NOT_SENT

        monkeypatch.setattr(cfg, "crawl_login_host", "example.com")
        monkeypatch.setattr(cfg, "crawl_cookie", "s=Ck-9Vn")
        mock_crawl.return_value = []
        sent = await add(paths=["https://example.com/a"])
        assert "login_note" not in sent
        withheld = await add(paths=["https://other.example/a"])
        assert withheld["login_note"] == STORED_LOGIN_NOT_SENT
        assert "Ck-9Vn" not in str(withheld)

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    @mock.patch("lilbee.crawler.crawl_and_save", new_callable=AsyncMock)
    async def test_add_url_fetches_single_page(
        self, mock_crawl, mock_sync, _mock_avail, isolated_env
    ):
        """add() fetches a URL as one page (depth=0), like CLI add without --crawl."""
        mock_crawl.return_value = []
        await add(paths=["https://example.com"])
        assert mock_crawl.call_args.kwargs["depth"] == 0

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    @mock.patch("lilbee.crawler.crawl_and_save", new_callable=AsyncMock)
    async def test_a_page_the_crawl_refuses_answers_with_the_crawls_reason(
        self, mock_crawl, mock_sync, _mock_avail, isolated_env
    ):
        """A page the crawl saves nothing for gives the reason the crawl reported for it."""
        from lilbee.crawler.messages import ROBOTS_REFUSED_MESSAGE

        async def refused(url: str, **kwargs: Any) -> list[Path]:
            kwargs["on_progress"](
                EventType.CRAWL_PAGE_FAILED,
                CrawlPageFailedEvent(url=url, reason=ROBOTS_REFUSED_MESSAGE),
            )
            return []

        mock_crawl.side_effect = refused
        result = await add(paths=["https://example.com/private"])
        assert result["error"] == (
            f"add indexed nothing. https://example.com/private: {ROBOTS_REFUSED_MESSAGE}"
        )
        assert "crawl_respect_robots_txt" in result["error"]
        mock_sync.assert_not_awaited()

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    @mock.patch("lilbee.crawler.crawl_and_save", new_callable=AsyncMock)
    async def test_a_crawl_refused_before_it_starts_answers_with_the_reason(
        self, mock_crawl, mock_sync, _mock_avail, isolated_env
    ):
        """A refusal before the crawl starts is an error answer that names the page and why."""
        from lilbee.crawler.bootstrap import CrawlEngineRefusedError

        reason = "invalid regex in crawl_exclude_patterns: [0] '(a': unclosed group"
        mock_crawl.side_effect = for_client(CrawlEngineRefusedError(reason))
        result = await add(paths=["https://user:secret@example.com/page"])
        assert result["error"] == f"add indexed nothing. https://example.com/page: {reason}"
        assert "secret" not in str(result)
        mock_sync.assert_not_awaited()

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    @mock.patch("lilbee.crawler.crawl_and_save", new_callable=AsyncMock)
    async def test_add_mixed_urls_and_paths(self, mock_crawl, mock_sync, _mock_avail, isolated_env):
        """Mixed URLs and paths: URLs crawled, nonexistent paths reported."""
        mock_crawl.return_value = []
        result = await add(paths=["https://example.com", "/nonexistent"])
        # Nothing crawled and the path missing: the whole add indexed nothing.
        assert result.get("error")
        assert "/nonexistent" in str(result)

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    @mock.patch("lilbee.crawler.crawl_and_save", new_callable=AsyncMock)
    async def test_add_url_with_ocr(self, mock_crawl, mock_sync, isolated_env):
        """ocr applies to the sync after a URL add and leaves the setting alone."""
        mock_crawl.return_value = []
        cfg.ocr = OcrMode.AUTO
        with mock.patch("lilbee.mcp_server.crawler_available", return_value=True):
            await add(paths=["https://example.com"], ocr=OcrMode.OFF)
        assert cfg.ocr is OcrMode.AUTO

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_add_url_ssrf_rejected(self, mock_sync, _mock_avail, isolated_env):
        """Private IP URLs are rejected with an error, not crawled."""
        with mock.patch(
            "lilbee.crawler.url_filter.socket.getaddrinfo",
            return_value=[(2, 1, 6, "", ("127.0.0.1", 0))],
        ):
            result = await add(paths=["http://evil.test/steal"])
        assert result.get("error")
        assert "evil.test" in str(result)

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_a_refused_credentialed_seed_is_named_without_its_password(
        self, mock_sync, _mock_avail, isolated_env
    ):
        result = await add(paths=["http://alice:hunter2@example.com:80a/"])
        assert f"{UNPARSED_ADDRESS}: URL has an invalid port" in result["error"]
        assert "hunter2" not in str(result)
        assert "alice" not in str(result)

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    async def test_a_credentialed_seed_whose_page_fails_names_no_password(
        self, mock_sync, _mock_avail, isolated_env
    ):
        shown = "https://dead.example/page"
        reason = f"not_found: HTTP 404 for {shown}"
        stub = StubCrawlberg([crawlberg_error(shown, reason), complete(0)])
        with (
            mock.patch(
                "lilbee.crawler.url_filter.socket.getaddrinfo",
                return_value=[(2, 1, 6, "", ("93.184.216.34", 0))],
            ),
            mock.patch("lilbee.crawler.runner._require_crawler_extra"),
            stub.installed(),
        ):
            result = await add(paths=["https://alice:hunter2@dead.example/page"])
        assert stub.seeds == ["https://alice:hunter2@dead.example/page"]
        assert result["error"] == (
            f"add indexed nothing. {shown}: The page could not be fetched: HTTP 404."
        )
        assert "hunter2" not in str(result)


class TestCrawl:
    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.crawler.url_filter.socket.getaddrinfo")
    @mock.patch("lilbee.mcp_server.start_crawl", return_value="abc123")
    async def test_returns_task_id(self, mock_start, _mock_dns, _mock_avail, isolated_env):
        """Non-blocking crawl returns a task_id immediately."""
        result = await crawl(url="https://example.com")
        assert result["status"] == "started"
        assert result["task_id"] == "abc123"
        assert result["url"] == "https://example.com"
        mock_start.assert_called_once_with(
            "https://example.com",
            depth=0,
            max_pages=None,
            render_mode=None,
            include_subdomains=False,
            login=CrawlLogin(),
        )

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.crawler.url_filter.socket.getaddrinfo")
    @mock.patch("lilbee.mcp_server.start_crawl", return_value="abc123")
    async def test_the_login_reaches_the_crawl_and_not_the_answer(
        self, mock_start, _mock_dns, _mock_avail, isolated_env
    ):
        result = await crawl(url="https://example.com", authorization="Bearer t-1", cookie="s=2")
        assert mock_start.call_args.kwargs["login"] == CrawlLogin(
            authorization="Bearer t-1", cookie="s=2"
        )
        assert result["status"] == "started"
        assert "t-1" not in str(result)

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.crawler.url_filter.socket.getaddrinfo")
    @mock.patch("lilbee.mcp_server.start_crawl", return_value="abc123")
    async def test_the_stored_login_goes_only_to_its_host(
        self, mock_start, _mock_dns, _mock_avail, isolated_env, monkeypatch
    ):
        monkeypatch.setattr(cfg, "crawl_login_host", "example.com")
        monkeypatch.setattr(cfg, "crawl_cookie", "s=stored")
        await crawl(url="https://example.com/a")
        assert mock_start.call_args.kwargs["login"] == CrawlLogin(cookie="s=stored")
        await crawl(url="https://other.example/a")
        assert mock_start.call_args.kwargs["login"] == CrawlLogin()

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.mcp_server.start_crawl", return_value="abc123")
    async def test_a_login_with_a_header_and_a_username_is_refused(
        self, mock_start, _mock_avail, isolated_env
    ):
        result = await crawl(url="https://example.com", authorization="Bearer t-1", username="a")
        assert "not both" in result["error"]
        assert "t-1" not in str(result)
        mock_start.assert_not_called()

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.crawler.url_filter.socket.getaddrinfo")
    @mock.patch("lilbee.mcp_server.start_crawl", return_value="abc123")
    async def test_a_credentialed_seed_is_crawled_with_and_shown_without_its_password(
        self, mock_start, _mock_dns, _mock_avail, isolated_env
    ):
        result = await crawl(url="https://alice:hunter2@example.com/")
        assert result["url"] == "https://example.com/"
        assert mock_start.call_args.args == ("https://alice:hunter2@example.com/",)

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.crawler.url_filter.socket.getaddrinfo")
    @mock.patch("lilbee.mcp_server.start_crawl", return_value="abc123")
    async def test_default_depth_is_single_page(
        self, mock_start, _mock_dns, _mock_avail, isolated_env
    ):
        """Omitted depth crawls one page, not the whole site (bb-dotjq)."""
        await crawl(url="https://en.wikipedia.org/wiki/Sauna")
        assert mock_start.call_args.kwargs["depth"] == 0

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.crawler.url_filter.socket.getaddrinfo")
    @mock.patch("lilbee.mcp_server.start_crawl", return_value="abc123")
    async def test_explicit_null_depth_crawls_whole_site(
        self, mock_start, _mock_dns, _mock_avail, isolated_env
    ):
        """depth=None stays the explicit whole-site opt-in."""
        await crawl(url="https://example.com", depth=None)
        assert mock_start.call_args.kwargs["depth"] is None

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.crawler.url_filter.socket.getaddrinfo")
    @mock.patch("lilbee.mcp_server.start_crawl", return_value="def456")
    async def test_passes_depth_and_max_pages(
        self, mock_start, _mock_dns, _mock_avail, isolated_env
    ):
        """Depth and max_pages are forwarded to start_crawl."""
        result = await crawl(url="https://example.com", depth=2, max_pages=10)
        assert result["task_id"] == "def456"
        mock_start.assert_called_once_with(
            "https://example.com",
            depth=2,
            max_pages=10,
            render_mode=None,
            include_subdomains=False,
            login=CrawlLogin(),
        )

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.mcp_server.start_crawl")
    async def test_rejects_negative_depth(self, mock_start, _mock_avail, isolated_env):
        """A negative depth is a clean error, not an unbounded crawl (REST parity)."""
        result = await crawl(url="https://example.com", depth=-1)
        assert "error" in result
        mock_start.assert_not_called()

    @pytest.mark.parametrize(
        ("kwargs", "name"),
        [
            ({"depth": -1}, "depth"),
            ({"depth": -5}, "depth"),
            ({"max_pages": -1}, "max_pages"),
            ({"max_pages": -5}, "max_pages"),
            ({"depth": 101}, "depth"),
            ({"depth": 2**64}, "depth"),
            ({"max_pages": 10_000_001}, "max_pages"),
            ({"max_pages": 2**64}, "max_pages"),
        ],
    )
    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.mcp_server.start_crawl")
    async def test_rejects_a_depth_or_page_count_the_engine_cannot_hold(
        self, mock_start, _mock_avail, isolated_env, kwargs, name
    ):
        result = await crawl(url="https://example.com", **kwargs)
        assert name in result["error"]
        mock_start.assert_not_called()

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.mcp_server.require_valid_crawl_url")
    @mock.patch("lilbee.mcp_server.start_crawl", return_value="t1")
    async def test_accepts_the_lowest_depth_and_page_count(
        self, mock_start, _mock_valid, _mock_avail, isolated_env
    ):
        result = await crawl(url="https://example.com", depth=0, max_pages=0)
        assert result["status"] == "started"
        mock_start.assert_called_once()

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.mcp_server.require_valid_crawl_url")
    @mock.patch("lilbee.mcp_server.start_crawl", return_value="t1")
    async def test_accepts_the_largest_depth_and_page_count(
        self, mock_start, _mock_valid, _mock_avail, isolated_env
    ):
        result = await crawl(url="https://example.com", depth=100, max_pages=10_000_000)
        assert result["status"] == "started"
        mock_start.assert_called_once()

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.mcp_server.start_crawl")
    async def test_rejects_negative_max_pages(self, mock_start, _mock_avail, isolated_env):
        """A negative max_pages is a clean error (0 = unlimited, REST parity)."""
        result = await crawl(url="https://example.com", max_pages=-5)
        assert "error" in result
        mock_start.assert_not_called()

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.crawler.url_filter.socket.getaddrinfo")
    @mock.patch("lilbee.mcp_server.start_crawl", return_value="sub123")
    async def test_forwards_include_subdomains(
        self, mock_start, _mock_dns, _mock_avail, isolated_env
    ):
        """include_subdomains reaches start_crawl (MCP/REST parity with CLI/TUI)."""
        await crawl(url="https://example.com", include_subdomains=True)
        assert mock_start.call_args.kwargs["include_subdomains"] is True

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.crawler.url_filter.socket.getaddrinfo")
    @mock.patch("lilbee.mcp_server.start_crawl", return_value="ghi789")
    async def test_passes_render_mode(self, mock_start, _mock_dns, _mock_avail, isolated_env):
        """An explicit render_mode is forwarded to start_crawl."""
        from lilbee.core.config.enums import CrawlRenderMode

        await crawl(url="https://example.com", render_mode=CrawlRenderMode.BROWSER)
        mock_start.assert_called_once_with(
            "https://example.com",
            depth=0,
            max_pages=None,
            render_mode=CrawlRenderMode.BROWSER,
            include_subdomains=False,
            login=CrawlLogin(),
        )

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    async def test_rejects_invalid_url(self, _mock_avail):
        result = await crawl(url="ftp://bad.com")
        assert "error" in result

    async def test_crawler_not_installed(self):
        """Returns error when the crawler extra is not installed."""
        with mock.patch("lilbee.mcp_server.crawler_available", return_value=False):
            result = await crawl(url="https://example.com")
            assert "error" in result
            assert "pip install" in result["error"].lower()

    async def test_crawler_that_cannot_load(self, broken_crawlberg):
        result = await crawl(url="https://example.com")
        assert broken_crawlberg in result["error"]
        assert "pip install --force-reinstall 'lilbee[crawler]'" in result["error"]

    def test_crawl_is_async_so_it_runs_on_the_loop(self):
        """crawl must be a coroutine function: _offload_sync passes async handlers
        straight through to the loop instead of a worker thread, so start_crawl's
        asyncio.create_task has a running loop."""
        import inspect

        assert inspect.iscoroutinefunction(crawl)

    @mock.patch("lilbee.mcp_server.crawler_available", return_value=True)
    @mock.patch("lilbee.crawler.url_filter.socket.getaddrinfo")
    async def test_schedules_crawl_task_on_running_loop(self, _mock_dns, _mock_avail, isolated_env):
        """Regression (bb-ziks.3): with the real start_crawl the create_task must
        run on the loop. When crawl was offloaded to a worker thread this raised
        'no running event loop' and every MCP crawl call failed."""
        import lilbee.crawler.task as task_mod

        with mock.patch.object(task_mod, "run_crawl", new_callable=AsyncMock):
            result = await crawl(url="https://example.com", depth=0)
        assert result["status"] == "started"
        assert get_task(result["task_id"]) is not None


class TestCrawlStatus:
    @mock.patch("lilbee.mcp_server.get_task")
    def test_returns_task_state(self, mock_get_task, isolated_env):
        """Status returns current task state."""
        from lilbee.crawler.task import CrawlTask, TaskStatus

        mock_get_task.return_value = CrawlTask(
            task_id="abc123",
            url="https://example.com",
            depth=0,
            max_pages=50,
            status=TaskStatus.RUNNING,
            pages_crawled=3,
        )
        result = crawl_status("abc123")
        assert result["url"] == "https://example.com"
        assert result["status"] == "running"
        assert result["pages_crawled"] == 3

    @mock.patch("lilbee.mcp_server.get_task")
    def test_a_credentialed_seed_is_shown_without_its_password(self, mock_get_task, isolated_env):
        from lilbee.crawler.task import CrawlTask

        mock_get_task.return_value = CrawlTask(
            task_id="abc123", url="https://alice:hunter2@example.com/", depth=0, max_pages=None
        )
        assert crawl_status("abc123")["url"] == "https://example.com/"

    @mock.patch("lilbee.mcp_server.get_task")
    def test_reports_page_failures(self, mock_get_task, isolated_env):
        """Status carries the per-page failure count and reasons."""
        from lilbee.crawler.task import CrawlTask, TaskStatus

        mock_get_task.return_value = CrawlTask(
            task_id="abc123",
            url="https://example.com",
            depth=0,
            max_pages=50,
            status=TaskStatus.DONE,
            pages_crawled=2,
            pages_failed=2,
            failure_reasons=["https://example.com/a: 403 Forbidden"],
        )
        result = crawl_status("abc123")
        assert result["pages_failed"] == 2
        assert result["failure_reasons"] == ["https://example.com/a: 403 Forbidden"]

    def test_not_found(self):
        """Unknown task_id returns an error."""
        result = crawl_status("nonexistent")
        assert "error" in result


class TestWikiLint:
    def test_lint_all_pages(self, mock_svc, tmp_path):
        cfg.data_root = tmp_path
        cfg.wiki_dir = "wiki"
        cfg.wiki = True
        wiki_dir = tmp_path / "wiki" / "summaries"
        wiki_dir.mkdir(parents=True)
        (wiki_dir / "doc.md").write_text("Unmarked claim.\n")
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = wiki_lint()
        assert result["command"] == "wiki_lint"
        assert result["total"] >= 1
        # An unmarked claim is a warning, so an agent can gate on errors == 0.
        assert result["errors"] == 0
        assert result["warnings"] == result["total"]

    def test_lint_counts_errors_apart_from_warnings(self, mock_svc, tmp_path, monkeypatch):
        """The severity split is the whole point of the two counts, and every
        other fixture here yields warnings only, so both numbers would agree
        with a hardcoded zero and a plain issue total."""
        from lilbee.wiki.lint import IssueSeverity, IssueType, LintIssue, LintReport

        cfg.data_root = tmp_path
        cfg.wiki_dir = "wiki"
        cfg.wiki = True
        report = LintReport(
            issues=[
                LintIssue(
                    wiki_source="wiki/concepts/brakes.md",
                    severity=IssueSeverity.ERROR,
                    message="cited source is gone",
                    issue_type=IssueType.SOURCE_MISSING,
                ),
                LintIssue(
                    wiki_source="wiki/concepts/brakes.md",
                    severity=IssueSeverity.WARNING,
                    message="unmarked claim",
                    issue_type=IssueType.UNMARKED_CLAIM,
                ),
                LintIssue(
                    wiki_source="wiki/concepts/gearbox.md",
                    severity=IssueSeverity.WARNING,
                    message="unmarked claim",
                    issue_type=IssueType.UNMARKED_CLAIM,
                ),
            ]
        )
        monkeypatch.setattr("lilbee.wiki.lint.lint_all", lambda *a, **kw: report)
        result = wiki_lint()
        # One error and two warnings, not one apiece: equal counts could be
        # crossed and an agent gating on errors would read the warning total.
        assert result["total"] == 3
        assert result["errors"] == 1
        assert result["warnings"] == 2

    def test_lint_single_page(self, mock_svc, tmp_path):
        cfg.data_root = tmp_path
        cfg.wiki_dir = "wiki"
        cfg.wiki = True
        wiki_dir = tmp_path / "wiki" / "summaries"
        wiki_dir.mkdir(parents=True)
        (wiki_dir / "doc.md").write_text(
            "> Cited.[^src1]\n\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: doc.md, lines 1-5\n"
        )
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = wiki_lint(wiki_source="wiki/summaries/doc.md")
        assert result["total"] == 0
        assert result["errors"] == 0
        assert result["warnings"] == 0

    def test_lint_no_wiki_dir(self, mock_svc, tmp_path):
        cfg.data_root = tmp_path
        cfg.wiki_dir = "wiki"
        cfg.wiki = True
        result = wiki_lint()
        assert result["total"] == 0


class TestWikiCitations:
    def test_returns_citations(self, mock_svc):
        cfg.wiki = True
        mock_svc.store.get_citations_for_wiki.return_value = [
            {
                "wiki_source": "wiki/summaries/doc.md",
                "wiki_chunk_index": 0,
                "citation_key": "src1",
                "claim_type": "fact",
                "source_filename": "doc.md",
                "source_hash": "abc",
                "page_start": 0,
                "page_end": 0,
                "line_start": 1,
                "line_end": 10,
                "excerpt": "text",
                "created_at": "2026-01-01",
            }
        ]
        result = wiki_citations("wiki/summaries/doc.md")
        assert result["command"] == "wiki_citations"
        assert result["total"] == 1
        assert result["citations"][0]["citation_key"] == "src1"

    def test_no_citations(self, mock_svc):
        cfg.wiki = True
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = wiki_citations("wiki/summaries/missing.md")
        assert result["total"] == 0

    def test_source_gives_the_reverse_lookup(self, mock_svc):
        cfg.wiki = True
        mock_svc.store.get_citations_for_source.return_value = [
            {"wiki_source": "wiki/entities/ford.md", "citation_key": "src1"}
        ]
        result = wiki_citations(source="doc.md")
        assert result["source"] == "doc.md"
        assert result["citations"][0]["wiki_source"] == "wiki/entities/ford.md"
        mock_svc.store.get_citations_for_wiki.assert_not_called()

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"wiki_source": "wiki/summaries/doc.md", "source": "doc.md"}],
        ids=["neither", "both"],
    )
    def test_ambiguous_direction_returns_error(self, mock_svc, kwargs):
        cfg.wiki = True
        assert "error" in wiki_citations(**kwargs)


class TestWikiStatus:
    def test_no_wiki_dir(self, tmp_path, mock_svc):
        cfg.data_root = tmp_path
        cfg.wiki_dir = "wiki"
        cfg.wiki = True
        result = wiki_status()
        assert result["wiki_enabled"] is True
        assert result["pages"] == 0

    def test_pages_count_all_built_content_not_drafts(self, tmp_path, mock_svc):
        """pages counts every content subdir (here 1 summary + 2 concepts), not just
        summaries+drafts -- a normal build writes concepts/entities/synthesis."""
        cfg.data_root = tmp_path
        cfg.wiki_dir = "wiki"
        cfg.wiki = True
        wiki = tmp_path / "wiki"
        (wiki / "summaries").mkdir(parents=True)
        (wiki / "summaries" / "a.md").write_text("content")
        (wiki / "concepts").mkdir(parents=True)
        (wiki / "concepts" / "c1.md").write_text("content")
        (wiki / "concepts" / "c2.md").write_text("content")
        (wiki / "drafts").mkdir(parents=True)
        (wiki / "drafts" / "b.md").write_text("content")
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = wiki_status()
        assert result["summaries"] == 1
        assert result["drafts"] == 1
        assert result["pages"] == 3


async def _called(handler, *args):
    """The result of a tool handler, awaited when the handler is async."""
    result = handler(*args)
    return await result if inspect.isawaitable(result) else result


class TestWikiBuildTool:
    async def test_wiki_disabled_returns_error(self, mock_svc, tmp_path):
        cfg.wiki = False
        assert await wiki_build() == {"error": WIKI_DISABLED_ERROR}

    async def test_returns_build_summary(self, mock_svc, tmp_path, monkeypatch):
        from lilbee.wiki.stats import BuildStats

        cfg.wiki = True
        stats = BuildStats()
        stats.record_published("wiki/concepts/p.md", 2)
        result_dict = {
            "paths": [str(tmp_path / "p.md")],
            "entities": 7,
            "count": 1,
            "stats": stats.as_dict(),
        }
        monkeypatch.setattr("lilbee.wiki.run_full_build", lambda *a, **kw: result_dict)
        result = await wiki_build()
        assert result["command"] == "wiki_build"
        assert result["count"] == 1
        assert result["entities"] == 7
        assert result["stats"]["pages_published"] == 1
        assert result["stats"]["verified_by_page"] == {"wiki/concepts/p.md": 2}

    @pytest.mark.parametrize(
        ("tool", "target"),
        [
            (wiki_build, "lilbee.wiki.run_full_build"),
            (wiki_synthesize, "lilbee.wiki.run_full_synthesize"),
        ],
    )
    async def test_a_run_that_lost_some_pages_returns_the_count(
        self, mock_svc, tmp_path, monkeypatch, tool, target
    ):
        from lilbee.wiki.stats import BuildStats

        cfg.wiki = True
        stats = BuildStats()
        stats.record_published("wiki/concepts/p.md", 2)
        stats.record_model_call("engine down")
        stats.record_failed_pages(2)
        stats.record_concept_call(failed=True)
        summary = {"paths": [str(tmp_path / "p.md")], "count": 1, "stats": stats.as_dict()}
        monkeypatch.setattr(target, lambda *a, **kw: summary)
        result = await tool()
        assert "error" not in result
        assert result["count"] == 1
        assert result["stats"]["pages_failed"] == 2
        assert result["stats"]["concept_sources_failed"] == 1
        assert result["stats"]["last_model_failure"] == "engine down"

    async def test_dry_run_returns_candidates_without_building(self, mock_svc, monkeypatch):
        cfg.wiki = True

        def build_boom(*a, **kw):
            raise AssertionError("dry_run must not build")

        monkeypatch.setattr("lilbee.wiki.run_full_build", build_boom)
        monkeypatch.setattr(
            "lilbee.wiki.generation.preview_build_entities",
            lambda *a, **kw: [{"slug": "ford", "label": "Ford", "mentions": 2}],
        )
        result = await wiki_build(dry_run=True)
        assert result["dry_run"] is True
        assert result["count"] == 1
        assert result["entities"][0]["slug"] == "ford"
        assert result["note"]


class TestWikiDryRunOffLoop:
    async def test_the_preview_runs_off_the_event_loop_thread(self, mock_svc, monkeypatch):
        cfg.wiki = True
        threads: list[int] = []

        def preview(*a, **kw):
            threads.append(threading.get_ident())
            return []

        monkeypatch.setattr("lilbee.wiki.generation.preview_build_entities", preview)
        await wiki_build(dry_run=True)
        assert threads
        assert threads != [threading.get_ident()]


class TestWikiProviderFailure:
    async def test_a_provider_failure_in_a_build_returns_a_tool_error(self, mock_svc, monkeypatch):
        cfg.wiki = True
        failure = ProviderError("The chat model is not running.", kind=ProviderErrorKind.CONNECTION)

        def _fail(*a, **kw):
            raise failure

        monkeypatch.setattr("lilbee.wiki.run_full_build", _fail)

        assert await wiki_build() == {"error": BACKEND_FAILURE_MESSAGE}


class TestWikiBuildWithNoPages:
    @pytest.mark.parametrize("tool", [wiki_build, wiki_update])
    async def test_a_build_with_no_pages_returns_a_tool_error(self, mock_svc, monkeypatch, tool):
        from lilbee.wiki.stats import WikiBuildError

        cfg.wiki = True
        message = "No wiki pages were written: all 2 model calls failed."

        def _fail(*a, **kw):
            raise for_client(WikiBuildError(message))

        monkeypatch.setattr("lilbee.wiki.run_full_build", _fail)

        assert await tool() == {"error": message}

    async def test_synthesize_with_no_pages_returns_a_tool_error(self, mock_svc, monkeypatch):
        from lilbee.wiki.stats import WikiBuildError

        cfg.wiki = True

        def _fail(*a, **kw):
            raise for_client(WikiBuildError("every model call failed"))

        monkeypatch.setattr("lilbee.wiki.run_full_synthesize", _fail)

        assert await wiki_synthesize() == {"error": "every model call failed"}

    def test_generate_with_no_page_returns_a_tool_error(self, mock_svc, monkeypatch):
        from lilbee.wiki.stats import WikiBuildError

        cfg.wiki = True

        def _fail(*a, **kw):
            raise for_client(WikiBuildError("every model call failed"))

        monkeypatch.setattr("lilbee.wiki.lazy.generate_stub_page", _fail)

        assert wiki_generate("ford") == {"error": "every model call failed"}


class TestWikiUpdateTool:
    async def test_wiki_disabled_returns_error(self, mock_svc, tmp_path):
        cfg.wiki = False
        assert await wiki_update() == {"error": WIKI_DISABLED_ERROR}

    async def test_returns_build_summary(self, mock_svc, tmp_path, monkeypatch):
        cfg.wiki = True
        result_dict = {"paths": [], "entities": 0, "count": 0}
        monkeypatch.setattr("lilbee.wiki.run_full_build", lambda *a, **kw: result_dict)
        result = await wiki_update()
        assert result["command"] == "wiki_update"
        assert result["count"] == 0


class TestWikiSynthesizeTool:
    async def test_wiki_disabled_returns_error(self, mock_svc, tmp_path):
        cfg.wiki = False
        assert await wiki_synthesize() == {"error": WIKI_DISABLED_ERROR}

    async def test_returns_synthesis_paths(self, mock_svc, tmp_path, monkeypatch):
        cfg.wiki = True
        paths = [tmp_path / "wiki" / "synthesis" / "typing.md"]
        monkeypatch.setattr(
            "lilbee.wiki.generation.generate_synthesis_pages", lambda *a, **kw: paths
        )
        result = await wiki_synthesize()
        assert result["command"] == "wiki_synthesize"
        assert result["count"] == 1
        assert result["paths"] == [str(paths[0])]
        assert result["stats"]["pages_generated"] == 0

    async def test_no_clusters_returns_empty(self, mock_svc, tmp_path, monkeypatch):
        cfg.wiki = True
        monkeypatch.setattr("lilbee.wiki.generation.generate_synthesis_pages", lambda *a, **kw: [])
        result = await wiki_synthesize()
        assert result["count"] == 0
        assert result["paths"] == []


class TestWikiProgressOverMcp:
    """The wiki tools send each run event to the caller as an MCP progress notification."""

    @staticmethod
    def _emit(events):
        def run(config, on_progress=noop_callback, cancel=None):
            for event_type, data in events:
                on_progress(event_type, data)
            return {"paths": [], "count": 0}

        return run

    @staticmethod
    def _ctx():
        ctx = MagicMock(spec_set=Context)
        ctx.report_progress = AsyncMock()
        return ctx

    @staticmethod
    async def _notifications(ctx, count):
        """The progress calls once *count* have arrived; fails if they never do."""
        for _ in range(500):
            if ctx.report_progress.await_count >= count:
                break
            await asyncio.sleep(0.01)
        assert ctx.report_progress.await_count == count
        return [c.kwargs for c in ctx.report_progress.await_args_list]

    async def test_a_build_sends_a_rising_count_with_a_total_known_at_generate(
        self, mock_svc, monkeypatch
    ):
        from lilbee.runtime.progress import EventType, WikiPageEvent, WikiPhase, WikiPhaseEvent

        cfg.wiki = True
        events = [
            (EventType.WIKI_PHASE, WikiPhaseEvent(phase=WikiPhase.EXTRACT)),
            (EventType.WIKI_PHASE, WikiPhaseEvent(phase=WikiPhase.GENERATE, total=2)),
            (EventType.WIKI_PAGE, WikiPageEvent(label="a.md", pages=1, current=1, total=2)),
            (EventType.WIKI_PAGE, WikiPageEvent(label="b.md", pages=1, current=2, total=2)),
            (EventType.WIKI_PHASE, WikiPhaseEvent(phase=WikiPhase.INDEX)),
        ]
        monkeypatch.setattr("lilbee.wiki.run_full_build", self._emit(events))
        ctx = self._ctx()

        await wiki_build(ctx=ctx)

        sent = await self._notifications(ctx, 5)
        assert [(k["progress"], k["total"], k["message"]) for k in sent] == [
            (0.0, None, "extract..."),
            (1.0, 4.0, "generate... (0/2)"),
            (2.0, 4.0, "a.md (1/2)"),
            (3.0, 4.0, "b.md (2/2)"),
            (4.0, 4.0, "index..."),
        ]

    async def test_a_turn_added_after_generate_raises_the_total(self, mock_svc, monkeypatch):
        from lilbee.runtime.progress import EventType, WikiPageEvent, WikiPhase, WikiPhaseEvent

        cfg.wiki = True
        events = [
            (EventType.WIKI_PHASE, WikiPhaseEvent(phase=WikiPhase.GENERATE, total=1)),
            (EventType.WIKI_PAGE, WikiPageEvent(label="a.md", pages=0, current=1, total=1)),
            (EventType.WIKI_PAGE, WikiPageEvent(label="a.md", pages=1, current=2, total=2)),
            (EventType.WIKI_PHASE, WikiPhaseEvent(phase=WikiPhase.INDEX)),
        ]
        monkeypatch.setattr("lilbee.wiki.run_full_build", self._emit(events))
        ctx = self._ctx()

        await wiki_build(ctx=ctx)

        sent = await self._notifications(ctx, 4)
        assert [(k["progress"], k["total"]) for k in sent] == [
            (0.0, 2.0),
            (1.0, 2.0),
            (2.0, 3.0),
            (3.0, 3.0),
        ]

    async def test_the_total_holds_every_turn_left_when_turns_are_added(
        self, mock_svc, monkeypatch
    ):
        from lilbee.runtime.progress import EventType, WikiPageEvent, WikiPhase, WikiPhaseEvent

        cfg.wiki = True
        events = [
            (EventType.WIKI_PHASE, WikiPhaseEvent(phase=WikiPhase.GENERATE, total=2)),
            (EventType.WIKI_PAGE, WikiPageEvent(label="a.md", pages=1, current=1, total=4)),
        ]
        monkeypatch.setattr("lilbee.wiki.run_full_build", self._emit(events))
        ctx = self._ctx()

        await wiki_build(ctx=ctx)

        sent = await self._notifications(ctx, 2)
        assert [k["total"] for k in sent] == [3.0, 5.0]

    async def test_a_synthesis_has_no_index_step_in_its_total(self, mock_svc, monkeypatch):
        from lilbee.runtime.progress import EventType, WikiPageEvent, WikiPhase, WikiPhaseEvent

        cfg.wiki = True
        events = [
            (EventType.WIKI_PHASE, WikiPhaseEvent(phase=WikiPhase.GENERATE, total=1)),
            (EventType.WIKI_PAGE, WikiPageEvent(label="c1", pages=1, current=1, total=1)),
        ]
        monkeypatch.setattr("lilbee.wiki.run_full_synthesize", self._emit(events))
        ctx = self._ctx()

        await wiki_synthesize(ctx=ctx)

        sent = await self._notifications(ctx, 2)
        assert [(k["progress"], k["total"]) for k in sent] == [(0.0, 1.0), (1.0, 1.0)]

    async def test_an_update_reports_under_its_own_name(self, mock_svc, monkeypatch):
        cfg.wiki = True
        monkeypatch.setattr("lilbee.wiki.run_full_build", self._emit([]))
        result = await wiki_update(ctx=self._ctx())
        assert result == {"command": "wiki_update", "paths": [], "count": 0}

    async def test_an_update_sends_a_rising_count_with_a_total_known_at_generate(
        self, mock_svc, monkeypatch
    ):
        from lilbee.runtime.progress import EventType, WikiPageEvent, WikiPhase, WikiPhaseEvent

        cfg.wiki = True
        events = [
            (EventType.WIKI_PHASE, WikiPhaseEvent(phase=WikiPhase.EXTRACT)),
            (EventType.WIKI_PHASE, WikiPhaseEvent(phase=WikiPhase.GENERATE, total=2)),
            (EventType.WIKI_PAGE, WikiPageEvent(label="a.md", pages=1, current=1, total=2)),
            (EventType.WIKI_PAGE, WikiPageEvent(label="b.md", pages=1, current=2, total=2)),
            (EventType.WIKI_PHASE, WikiPhaseEvent(phase=WikiPhase.INDEX)),
        ]
        monkeypatch.setattr("lilbee.wiki.run_full_build", self._emit(events))
        ctx = self._ctx()

        await wiki_update(ctx=ctx)

        sent = await self._notifications(ctx, 5)
        assert [(k["progress"], k["total"], k["message"]) for k in sent] == [
            (0.0, None, "extract..."),
            (1.0, 4.0, "generate... (0/2)"),
            (2.0, 4.0, "a.md (1/2)"),
            (3.0, 4.0, "b.md (2/2)"),
            (4.0, 4.0, "index..."),
        ]

    async def test_a_failed_progress_notification_is_logged_and_the_build_returns(
        self, mock_svc, monkeypatch, caplog
    ):
        from lilbee.runtime.progress import EventType, WikiPhase, WikiPhaseEvent

        cfg.wiki = True
        events = [(EventType.WIKI_PHASE, WikiPhaseEvent(phase=WikiPhase.EXTRACT))]
        monkeypatch.setattr("lilbee.wiki.run_full_build", self._emit(events))
        ctx = self._ctx()
        ctx.report_progress = AsyncMock(side_effect=RuntimeError("client went away"))

        with caplog.at_level(logging.WARNING, logger="lilbee.mcp_server"):
            result = await wiki_build(ctx=ctx)
            for _ in range(500):
                if any("MCP report_progress failed" in r.message for r in caplog.records):
                    break
                await asyncio.sleep(0.01)

        assert result == {"command": "wiki_build", "paths": [], "count": 0}
        failures = [r for r in caplog.records if r.message == "MCP report_progress failed"]
        assert len(failures) == 1
        assert failures[0].levelno == logging.WARNING
        assert failures[0].exc_info is not None
        assert str(failures[0].exc_info[1]) == "client went away"

    async def test_events_without_text_send_nothing(self, mock_svc, monkeypatch):
        from lilbee.runtime.progress import CrawlDoneEvent, EventType

        cfg.wiki = True
        events = [(EventType.CRAWL_DONE, CrawlDoneEvent(pages_crawled=1, files_written=1))]
        monkeypatch.setattr("lilbee.wiki.run_full_build", self._emit(events))
        ctx = self._ctx()

        await wiki_build(ctx=ctx)

        ctx.report_progress.assert_not_awaited()

    async def test_a_call_without_a_progress_context_still_returns_the_result(
        self, mock_svc, monkeypatch
    ):
        from lilbee.runtime.progress import EventType, WikiPhase, WikiPhaseEvent

        cfg.wiki = True
        events = [(EventType.WIKI_PHASE, WikiPhaseEvent(phase=WikiPhase.EXTRACT))]
        monkeypatch.setattr("lilbee.wiki.run_full_build", self._emit(events))
        assert (await wiki_build())["count"] == 0

    async def test_a_cancelled_call_sets_the_stop_token_the_run_polls(self, mock_svc, monkeypatch):
        cfg.wiki = True
        started = threading.Event()
        seen: dict[str, threading.Event] = {}

        def run(config, on_progress=noop_callback, cancel=None):
            seen["cancel"] = cancel
            started.set()
            cancel.wait(5)
            return {"paths": [], "count": 0}

        monkeypatch.setattr("lilbee.wiki.run_full_build", run)
        task = asyncio.create_task(wiki_build())
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert seen["cancel"].is_set()


class TestWikiPrune:
    def test_prune_no_pages(self, mock_svc, tmp_path):
        cfg.wiki_dir = "wiki"
        cfg.wiki = True
        result = wiki_prune()
        assert result["command"] == "wiki_prune"
        assert result["archived"] == 0
        assert result["flagged"] == 0
        assert result["reconciled"] == 0
        assert result["records"] == []

    def test_prune_reports_reconciled_rows(self, mock_svc, tmp_path, monkeypatch):
        from lilbee.wiki.prune import PruneAction, PruneRecord, PruneReport

        cfg.wiki_dir = "wiki"
        cfg.wiki = True
        # An archived record alongside the reconciled one, so the counts have
        # to tell the actions apart. With one record of one action, counting
        # RECONCILED is the same number as counting every record.
        report = PruneReport(
            records=[
                PruneRecord(
                    wiki_source="wiki/concepts/gone.md",
                    action=PruneAction.RECONCILED,
                    reason="indexed rows without a page on disk",
                ),
                PruneRecord(
                    wiki_source="wiki/concepts/retired.md",
                    action=PruneAction.ARCHIVED,
                    reason="every source it cited is gone",
                ),
                PruneRecord(
                    wiki_source="wiki/entities/ford.md",
                    action=PruneAction.ARCHIVED,
                    reason="every source it cited is gone",
                ),
            ]
        )
        monkeypatch.setattr("lilbee.wiki.prune.prune_wiki", lambda *a, **kw: report)
        result = wiki_prune()
        # Different counts. At one apiece the two could be crossed and an agent
        # gating on pages retired would read the swept-rows number instead.
        assert result["reconciled"] == 1
        assert result["archived"] == 2


class TestWikiIndexAndGenerate:
    def test_index_reports_its_size(self, mock_svc, monkeypatch):
        from lilbee.wiki import stubs as stubs_mod

        cfg.wiki = True
        # Three, not one: with a single entry the count is the same number as
        # a hardcoded 1, and the tool would report "1 page" for a whole corpus.
        monkeypatch.setattr(stubs_mod, "refresh_stub_index", lambda store: {"a": 1, "b": 2, "c": 3})
        assert wiki_index()["entries"] == 3

    def test_generate_returns_the_path_and_the_read_slug(self, mock_svc, monkeypatch):
        """The slug must be the sectioned form the read surfaces accept, not
        the bare form the caller sent."""
        from lilbee.wiki import lazy as lazy_mod

        cfg.wiki = True
        page = cfg.data_root / cfg.wiki_dir / "entities" / "ford.md"
        monkeypatch.setattr(lazy_mod, "generate_stub_page", lambda s, store: page)
        result = wiki_generate("ford")
        assert result["path"] == page.as_posix()
        assert result["slug"] == "entities/ford"

    def test_generate_reports_an_unknown_slug_as_an_error(self, mock_svc, monkeypatch):
        from lilbee.wiki import lazy as lazy_mod

        cfg.wiki = True

        def boom(slug, store):
            raise lazy_mod.UnknownStubError("no indexed page")

        monkeypatch.setattr(lazy_mod, "generate_stub_page", boom)
        assert "error" in wiki_generate("nope")

    def test_generate_reports_no_valid_citation_without_blaming_the_index(
        self, mock_svc, monkeypatch
    ):
        from lilbee.wiki import lazy as lazy_mod

        cfg.wiki = True

        def uncited(slug, store):
            raise lazy_mod.NoValidCitationError(slug)

        monkeypatch.setattr(lazy_mod, "generate_stub_page", uncited)
        error = wiki_generate("greywick")["error"]
        assert error == str(lazy_mod.NoValidCitationError("greywick"))
        assert "stale" not in error

    def test_generate_reports_a_stale_entry_as_an_error(self, mock_svc, monkeypatch):
        from lilbee.wiki import lazy as lazy_mod

        cfg.wiki = True
        monkeypatch.setattr(lazy_mod, "generate_stub_page", lambda s, store: None)
        assert "stale" in wiki_generate("ford")["error"]

    @pytest.mark.parametrize("tool", ["index", "generate"], ids=["index", "generate"])
    def test_both_refuse_when_the_wiki_is_disabled(self, mock_svc, tool):
        cfg.wiki = False
        result = wiki_index() if tool == "index" else wiki_generate("ford")
        assert result["error"] == WIKI_DISABLED_ERROR


class TestWikiWipe:
    """``wiki_wipe`` needs an explicit confirm and works with the wiki off."""

    @pytest.fixture
    def report(self, monkeypatch):
        from lilbee.wiki import wipe as wipe_mod

        stub = wipe_mod.WipeReport(pages_removed=4, sources_cleared=4, rows_deleted=True)
        monkeypatch.setattr(wipe_mod, "wipe_wiki", lambda store: stub)
        return stub

    def test_refuses_without_confirm(self, mock_svc, monkeypatch):
        """No confirm, no delete: an agent must not wipe on a vague instruction."""
        from lilbee.wiki import wipe as wipe_mod

        called: list[object] = []
        monkeypatch.setattr(wipe_mod, "wipe_wiki", lambda store: called.append(store))
        result = wiki_wipe()
        assert "confirm=true" in result["error"]
        assert called == []

    @pytest.mark.parametrize("wiki_enabled", [True, False], ids=["enabled", "disabled"])
    def test_wipes_with_confirm_whether_or_not_enabled(self, mock_svc, report, wiki_enabled):
        cfg.wiki = wiki_enabled
        result = wiki_wipe(confirm=True)
        assert result["command"] == "wiki_wipe"
        assert result["pages_removed"] == 4

    def test_failed_row_delete_is_an_error(self, mock_svc, monkeypatch):
        from lilbee.wiki import wipe as wipe_mod

        stub = wipe_mod.WipeReport(pages_removed=4, sources_cleared=4, rows_deleted=False)
        monkeypatch.setattr(wipe_mod, "wipe_wiki", lambda store: stub)
        result = wiki_wipe(confirm=True)
        assert "error" in result


class TestWikiList:
    def test_wiki_disabled(self):
        cfg.wiki = False
        result = wiki_list()
        assert "error" in result
        assert result["error"] == WIKI_DISABLED_ERROR

    def test_empty_wiki(self, isolated_env):
        cfg.wiki = True
        cfg.data_root = isolated_env
        cfg.wiki_dir = "wiki"
        result = wiki_list()
        assert result["command"] == "wiki_list"
        assert result["pages"] == []
        assert result["total"] == 0

    def test_with_pages(self, isolated_env):
        cfg.wiki = True
        cfg.data_root = isolated_env
        cfg.wiki_dir = "wiki"
        wiki_root = isolated_env / "wiki"
        summaries = wiki_root / "summaries"
        summaries.mkdir(parents=True)
        (summaries / "doc-a.md").write_text(
            "---\ntitle: Doc A\nsources: [x.md]\n---\n# Doc A\n", encoding="utf-8"
        )
        synthesis = wiki_root / "synthesis"
        synthesis.mkdir(parents=True)
        (synthesis / "typing.md").write_text("# Typing\n", encoding="utf-8")
        result = wiki_list()
        assert result["total"] == 2
        slugs = {p["slug"] for p in result["pages"]}
        assert "summaries/doc-a" in slugs
        assert "synthesis/typing" in slugs


class TestWikiRead:
    def test_wiki_disabled(self):
        cfg.wiki = False
        result = wiki_read("summaries/test")
        assert "error" in result
        assert result["error"] == WIKI_DISABLED_ERROR

    def test_existing_page(self, isolated_env):
        cfg.wiki = True
        cfg.data_root = isolated_env
        cfg.wiki_dir = "wiki"
        wiki_root = isolated_env / "wiki"
        summaries = wiki_root / "summaries"
        summaries.mkdir(parents=True)
        (summaries / "my-doc.md").write_text(
            "---\ntitle: My Doc\nsources: [a.txt]\n---\n# My Doc\nBody.\n", encoding="utf-8"
        )
        result = wiki_read("summaries/my-doc")
        assert result["command"] == "wiki_read"
        assert result["slug"] == "summaries/my-doc"
        assert result["title"] == "My Doc"
        assert "Body." in result["content"]
        assert result["frontmatter"]["title"] == "My Doc"

    def test_missing_page(self, isolated_env):
        cfg.wiki = True
        cfg.data_root = isolated_env
        cfg.wiki_dir = "wiki"
        result = wiki_read("summaries/nope")
        assert "error" in result
        assert "not found" in result["error"]

    def test_path_traversal(self, isolated_env):
        cfg.wiki = True
        cfg.data_root = isolated_env
        cfg.wiki_dir = "wiki"
        result = wiki_read("../../etc/passwd")
        assert "error" in result


class TestMcpSubcommand:
    @mock.patch("lilbee.mcp_server.main")
    def test_mcp_subcommand(self, mock_main):
        from typer.testing import CliRunner

        from lilbee.cli import app

        runner = CliRunner()
        result = runner.invoke(app, ["mcp"])
        assert result.exit_code == 0
        mock_main.assert_called_once()


class TestWikiDraftsMcp:
    """Drafts MCP tools surface the same data as the CLI list/diff."""

    def test_wiki_drafts_list_returns_entries(self, isolated_env):
        cfg.wiki = True
        cfg.data_root = isolated_env
        cfg.wiki_dir = "wiki"
        drafts_dir = isolated_env / "wiki" / "drafts"
        drafts_dir.mkdir(parents=True)
        (drafts_dir / "x.md").write_text(
            "---\nfaithfulness_score: 0.7\n---\n\nbody\n", encoding="utf-8"
        )
        result = wiki_drafts_list()
        assert result["command"] == "wiki_drafts_list"
        assert result["total"] == 1
        assert result["drafts"][0]["slug"] == "x"

    def test_wiki_drafts_diff_returns_unified_diff(self, isolated_env):
        cfg.wiki = True
        cfg.data_root = isolated_env
        cfg.wiki_dir = "wiki"
        wiki_root = isolated_env / "wiki"
        (wiki_root / "summaries").mkdir(parents=True)
        (wiki_root / "summaries" / "x.md").write_text("old\n", encoding="utf-8")
        (wiki_root / "drafts").mkdir(parents=True)
        (wiki_root / "drafts" / "x.md").write_text("new\n", encoding="utf-8")
        result = wiki_drafts_diff("x")
        assert result["command"] == "wiki_drafts_diff"
        assert result["slug"] == "x"
        assert "-old" in result["diff"]
        assert "+new" in result["diff"]

    def test_wiki_drafts_diff_missing_returns_error(self, isolated_env):
        cfg.wiki = True
        cfg.data_root = isolated_env
        cfg.wiki_dir = "wiki"
        result = wiki_drafts_diff("missing")
        assert result["error"] == "draft not found: missing"

    def test_wiki_drafts_diff_traversal_slug_generic_error_no_leak(self, isolated_env):
        cfg.wiki = True
        cfg.data_root = isolated_env
        cfg.wiki_dir = "wiki"
        (isolated_env / "wiki" / "drafts").mkdir(parents=True)
        result = wiki_drafts_diff("../../secret")
        assert result == {"error": "invalid draft slug"}
        assert str(isolated_env) not in str(result)


class TestWikiRuntimeGate:
    """Every wiki tool re-reads cfg.wiki per call. The build-time gate alone left
    a live daemon executing stale tools (including the mutating wiki_prune)
    after the setting was turned off."""

    @pytest.mark.parametrize(
        ("handler", "args"),
        [
            (wiki_lint, ()),
            (wiki_citations, ("wiki/summaries/doc.md",)),
            (wiki_list, ()),
            (wiki_read, ("summaries/doc",)),
            (wiki_build, ()),
            (wiki_update, ()),
            (wiki_synthesize, ()),
            (wiki_prune, ()),
            (wiki_drafts_list, ()),
            (wiki_drafts_diff, ("x",)),
        ],
    )
    async def test_handler_refuses_once_the_wiki_is_turned_off(
        self, mock_svc, isolated_env, handler, args
    ):
        cfg.wiki = False
        cfg.data_root = isolated_env
        assert await _called(handler, *args) == {"error": WIKI_DISABLED_ERROR}

    @pytest.mark.parametrize(
        ("handler", "args"),
        [
            (wiki_build, {}),
            (wiki_update, {}),
            (wiki_synthesize, {}),
            (wiki_generate, {"slug": "some-page"}),
        ],
    )
    async def test_a_write_that_cannot_take_the_sync_lock_returns_an_error(
        self, mock_svc, isolated_env, handler, args
    ):
        cfg.wiki = True
        cfg.data_root = isolated_env
        lock = isolated_env / "sync.lock"
        lock.write_bytes(b"not a lock database")
        before = sorted(isolated_env.rglob("*"))

        async with mcp_client() as (session, _init, _drop):
            result = await session.call_tool(handler.__name__, args)

        named = Path("<data folder>") / lock.name
        assert json.loads(result.content[0].text) == {
            "error": (
                f"Cannot change the library: {named} cannot be locked (file is not a database). "
                f"Stop every lilbee process, delete {named}, and try again."
            )
        }
        assert sorted(isolated_env.rglob("*")) == before

    def test_status_still_answers_while_disabled(self, mock_svc, isolated_env):
        """Matches the HTTP status route: report the disabled state, don't lint."""
        cfg.wiki = False
        cfg.data_root = isolated_env
        cfg.wiki_dir = "wiki"
        (isolated_env / "wiki" / "summaries").mkdir(parents=True)
        (isolated_env / "wiki" / "summaries" / "leftover.md").write_text("content")
        with mock.patch("lilbee.wiki.lint.lint_all") as lint_all:
            result = wiki_status()
        assert result == {
            "wiki_enabled": False,
            "summaries": 0,
            "drafts": 0,
            "pages": 0,
            "lint_errors": 0,
            "lint_warnings": 0,
        }
        lint_all.assert_not_called()

    def test_drafts_list_names_the_real_promotion_policy(self):
        """The docstring claimed accept/reject were CLI-only while HTTP and the
        TUI both promote drafts."""
        doc = wiki_drafts_list.__doc__ or ""
        assert "CLI-only" not in doc
        assert "CLI, TUI" in doc
        assert "HTTP" in doc


class TestSettingsMcp:
    """MCP settings_* tools read and write through the canonical write boundary."""

    def test_settings_list_returns_metadata(self, isolated_env):
        cfg.data_root = isolated_env
        result = settings_list()
        assert result["command"] == "settings_list"
        assert result["total"] > 0
        keys = {entry["key"] for entry in result["settings"]}
        assert {"top_k", "chunk_size", "max_distance"}.issubset(keys)
        top_k = next(e for e in result["settings"] if e["key"] == "top_k")
        assert top_k["type"] == "int"
        assert top_k["group"] == "Retrieval"
        assert top_k["help"]
        assert top_k["reindex_required"] is False

    def test_settings_list_leaves_out_the_settings_that_are_not_public(self, isolated_env):
        cfg.data_root = isolated_env
        keys = {e["key"] for e in settings_list()["settings"]}
        assert {"linked_roots", "placement"}.isdisjoint(keys)
        assert "top_k" in keys

    def test_settings_list_and_get_carry_source(self, isolated_env, monkeypatch):
        cfg.data_root = isolated_env
        (isolated_env / "config.toml").write_text(
            "top_k = 7\n[profile.values]\nchunk_overlap = 50\n", encoding="utf-8"
        )
        monkeypatch.setenv("LILBEE_MAX_TOKENS", "2048")
        listed = {entry["key"]: entry["source"] for entry in settings_list()["settings"]}
        assert listed["top_k"] == "user"
        assert listed["chunk_overlap"] == "profile"
        assert listed["max_tokens"] == "env"
        assert listed["temperature"] == "built_in"
        assert listed["num_ctx"] == "auto"
        assert settings_get("top_k")["setting"]["source"] == "user"
        assert settings_get("temperature")["setting"]["source"] == "built_in"

    def test_settings_list_filters_by_group(self, isolated_env):
        cfg.data_root = isolated_env
        result = settings_list(group="Retrieval")
        groups = {entry["group"] for entry in result["settings"]}
        assert groups == {"Retrieval"}
        assert any(entry["key"] == "top_k" for entry in result["settings"])

    def test_settings_get_returns_value(self, isolated_env):
        cfg.data_root = isolated_env
        cfg.top_k = 7
        result = settings_get("top_k")
        assert result["command"] == "settings_get"
        assert result["setting"]["key"] == "top_k"
        assert result["setting"]["value"] == 7

    def test_settings_carry_the_advanced_flag(self, isolated_env):
        cfg.data_root = isolated_env
        assert settings_get("top_k")["setting"]["advanced"] is False
        assert settings_get("reranker_type")["setting"]["advanced"] is True
        result = settings_list()
        by_key = {entry["key"]: entry["advanced"] for entry in result["settings"]}
        assert by_key["max_reasoning_tokens"] is True
        assert by_key["chunk_size"] is False

    def test_settings_get_unknown_key_returns_error(self, isolated_env):
        cfg.data_root = isolated_env
        result = settings_get("bogus")
        assert "error" in result

    def test_settings_set_persists_writable_ints(self, isolated_env):
        cfg.data_root = isolated_env
        result = settings_set({"top_k": 11, "chunk_size": 256})
        assert result["command"] == "settings_set"
        assert set(result["updated"]) == {"top_k", "chunk_size"}
        assert result["reindex_required"] is True
        assert cfg.top_k == 11
        assert cfg.chunk_size == 256
        persisted = (isolated_env / "config.toml").read_text(encoding="utf-8")
        assert "top_k" in persisted
        assert "chunk_size" in persisted

    @pytest.mark.parametrize("key", ["ollama_base_url", "lm_studio_base_url"])
    def test_settings_set_refuses_a_server_address_without_its_credentials(self, isolated_env, key):
        cfg.data_root = isolated_env
        before = getattr(cfg, key)
        result = settings_set({key: "http://user:s3cret@ollama:abc"})
        assert "s3cret" not in result["error"]
        assert result["error"].startswith(f"'{key}' ")
        assert getattr(cfg, key) == before

    def test_settings_set_stores_every_item_of_a_list(self, isolated_env):
        cfg.data_root = isolated_env
        result = settings_set({"crawl_exclude_patterns": ["/tag/", "/page/"]})
        assert result["updated"] == ["crawl_exclude_patterns"]
        assert cfg.crawl_exclude_patterns == ["/tag/", "/page/"]

    def test_settings_set_stores_the_crawl_user_agent(self, isolated_env):
        cfg.data_root = isolated_env
        result = settings_set({"crawl_user_agent": "Probe/1.0"})
        assert result["updated"] == ["crawl_user_agent"]
        assert cfg.crawl_user_agent == "Probe/1.0"

    def test_settings_set_turns_off_robots_txt(self, isolated_env):
        cfg.data_root = isolated_env
        cfg.crawl_respect_robots_txt = True
        result = settings_set({"crawl_respect_robots_txt": False})
        assert result["updated"] == ["crawl_respect_robots_txt"]
        assert cfg.crawl_respect_robots_txt is False

    def test_settings_set_stores_the_extra_browser_wait(self, isolated_env):
        cfg.data_root = isolated_env
        cfg.crawl_browser_extra_wait_ms = 1000
        result = settings_set({"crawl_browser_extra_wait_ms": 0})
        assert result["updated"] == ["crawl_browser_extra_wait_ms"]
        assert cfg.crawl_browser_extra_wait_ms == 0

    def test_settings_set_refuses_a_negative_extra_browser_wait(self, isolated_env):
        cfg.data_root = isolated_env
        cfg.crawl_browser_extra_wait_ms = 1000
        result = settings_set({"crawl_browser_extra_wait_ms": -1})
        assert "crawl_browser_extra_wait_ms" in result["error"]
        assert cfg.crawl_browser_extra_wait_ms == 1000

    def test_settings_set_refuses_an_extra_browser_wait_the_engine_cannot_hold(self, isolated_env):
        cfg.data_root = isolated_env
        cfg.crawl_browser_extra_wait_ms = 1000
        result = settings_set({"crawl_browser_extra_wait_ms": 2**64})
        assert "crawl_browser_extra_wait_ms" in result["error"]
        assert cfg.crawl_browser_extra_wait_ms == 1000

    def test_settings_set_refuses_a_crawl_delay_the_engine_cannot_hold(self, isolated_env):
        cfg.data_root = isolated_env
        cfg.crawl_mean_delay = 0.5
        result = settings_set({"crawl_mean_delay": 1e300})
        assert "crawl_mean_delay" in result["error"]
        assert cfg.crawl_mean_delay == 0.5

    def test_settings_set_refuses_a_crawl_user_agent_with_a_control_character(self, isolated_env):
        cfg.data_root = isolated_env
        before = cfg.crawl_user_agent
        result = settings_set({"crawl_user_agent": "Probe\n1.0"})
        assert "crawl_user_agent" in result["error"]
        assert cfg.crawl_user_agent == before

    @pytest.mark.parametrize("flag", ["--lang=fr", "--user-data-dir=/tmp/profile"])
    def test_settings_set_refuses_every_browser_launch_flag(self, isolated_env, flag):
        cfg.data_root = isolated_env
        before = list(cfg.crawl_browser_extra_args)
        result = settings_set({"crawl_browser_extra_args": [flag]})
        assert "'crawl_browser_extra_args' cannot be changed from here" in result["error"]
        assert cfg.crawl_browser_extra_args == before

    def test_settings_set_blank_optional_number_clears_it(self, isolated_env):
        """A blank over MCP reaches Config as unset, and the file drops the entry."""
        cfg.data_root = isolated_env
        settings_set({"temperature": 0.7, "seed": 5})
        result = settings_set({"temperature": "", "seed": "   "})
        assert set(result["updated"]) == {"temperature", "seed"}
        assert cfg.temperature == builtin_value("temperature")
        assert cfg.seed is None
        persisted = (isolated_env / "config.toml").read_text(encoding="utf-8")
        assert "temperature" not in persisted
        assert "seed" not in persisted

    @pytest.mark.parametrize(
        ("key", "good", "bad", "default"),
        [
            ("flash_attention", True, "enabled", None),
            ("n_gpu_layers", 12, "all", None),
            ("gpu_devices", "0,1", "cpu", None),
            ("semantic_chunking", True, "maybe", False),
        ],
    )
    def test_settings_set_refused_value_of_a_named_exception_is_an_error(
        self, isolated_env, key, good, bad, default
    ):
        """The losing field: the valid value stored first is still in cfg and the file."""
        cfg.data_root = isolated_env
        settings_set({key: good})
        assert getattr(cfg, key) != default
        stored = (isolated_env / "config.toml").read_text(encoding="utf-8")
        assert f"{key} = " in stored
        result = settings_set({key: bad})
        assert "updated" not in result
        assert f"{key} = {bad!r} " in result["error"]
        assert getattr(cfg, key) == good
        assert (isolated_env / "config.toml").read_text(encoding="utf-8") == stored

    def test_settings_set_a_list_for_a_named_exception_is_an_error(self, isolated_env):
        """Only text falls back; a list reaches the validator, which refuses it in words."""
        cfg.data_root = isolated_env
        settings_set({"n_gpu_layers": 12})
        result = settings_set({"n_gpu_layers": [1]})
        assert "n_gpu_layers" in result["error"]
        assert "use a whole number, cpu or auto" in result["error"]
        assert cfg.n_gpu_layers == 12

    def test_settings_set_refused_value_of_another_setting_is_an_error(self, isolated_env):
        cfg.data_root = isolated_env
        before = cfg.top_k
        result = settings_set({"top_k": "many"})
        assert "top_k" in result["error"]
        assert cfg.top_k == before

    def test_settings_set_ocr_returns_no_warning(self, isolated_env):
        cfg.data_root = isolated_env
        cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
        result = settings_set({"ocr": "off"})
        assert result == {
            "command": "settings_set",
            "updated": ["ocr"],
            "reindex_required": False,
            "warnings": [],
        }
        assert cfg.ocr is OcrMode.OFF

    def test_settings_set_treats_force_ocr_as_an_unknown_key(self, isolated_env):
        cfg.data_root = isolated_env
        assert settings_set({"force_ocr": False}) == {
            "error": "Unknown or read-only setting: force_ocr"
        }

    def test_settings_set_vision_model_with_ocr_off_returns_the_notice(self, isolated_env):
        cfg.data_root = isolated_env
        cfg.ocr = OcrMode.OFF
        ref = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
        with mock.patch("lilbee.app.settings._invalidate_caches"):
            result = settings_set({"vision_model": ref})
        assert result["warnings"] == [
            "Scanned pages stay skipped because ocr is off. "
            f"Set ocr to auto to read them with {ref}."
        ]
        assert cfg.ocr is OcrMode.OFF

    def test_settings_set_empty_vision_model_clears_it_for_tesseract(self, isolated_env):
        cfg.data_root = isolated_env
        cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
        result = settings_set({"vision_model": ""})
        assert result["updated"] == ["vision_model"]
        assert cfg.vision_model == ""
        persisted = (isolated_env / "config.toml").read_text(encoding="utf-8")
        assert 'vision_model = ""' in persisted
        assert resolve("vision_model", read_layers(isolated_env)).source is SettingSource.USER

    def test_settings_set_pre_validates_chunk_size(self, isolated_env):
        cfg.data_root = isolated_env
        cfg.top_k = 5
        result = settings_set({"top_k": 12, "chunk_size": 1})
        assert "error" in result
        assert cfg.top_k == 5

    def test_settings_set_validates_string_chunk_overlap(self, isolated_env):
        # MCP forwards raw JSON, so an agent can send a numeric as a string. The
        # chunk_overlap < chunk_size guard must still fire.
        cfg.data_root = isolated_env
        cfg.chunk_size = 512
        result = settings_set({"chunk_overlap": "1024"})
        assert "error" in result
        assert "chunk_overlap" in result["error"]
        assert cfg.chunk_overlap != 1024

    def test_settings_set_validates_string_chunk_size_minimum(self, isolated_env):
        cfg.data_root = isolated_env
        result = settings_set({"chunk_size": "1"})
        assert "error" in result
        assert "chunk_size must be >=" in result["error"]

    def test_settings_set_accepts_valid_string_numeric(self, isolated_env):
        cfg.data_root = isolated_env
        cfg.chunk_size = 512
        result = settings_set({"chunk_overlap": "64"})
        assert result["command"] == "settings_set"
        assert cfg.chunk_overlap == 64

    def test_settings_set_rolls_back_when_pydantic_rejects_second_field(self, isolated_env):
        cfg.data_root = isolated_env
        cfg.top_k = 5
        cfg.temperature = 0.6
        result = settings_set({"top_k": 9, "temperature": -1.0})
        assert "error" in result
        assert cfg.top_k == 5, "first field must roll back when second fails pydantic"
        assert cfg.temperature == 0.6

    @pytest.mark.parametrize(
        ("exc", "hint_expected"),
        [
            (PermissionError(13, "The process cannot access the file"), True),
            (OSError(28, "No space left on device"), False),
        ],
        ids=["locked-file", "disk-full"],
    )
    def test_settings_set_answers_a_failed_write_with_the_cause(
        self, isolated_env, monkeypatch, exc, hint_expected
    ):
        """The rename fails, cfg rolls back, and the tool names the file and the fix."""
        cfg.data_root = isolated_env
        cfg.top_k = 5

        def refuse(_src, _dst):
            raise exc

        monkeypatch.setattr(os, "replace", refuse)

        result = settings_set({"top_k": 9})

        assert "Could not write config.toml" in result["error"]
        assert exc.strerror in result["error"] or os.strerror(exc.errno) in result["error"]
        hint = "Close the program that holds config.toml open and try again."
        assert (hint in result["error"]) is hint_expected
        assert cfg.top_k == 5

    def test_settings_reset_answers_a_failed_write_with_the_cause(self, isolated_env, monkeypatch):
        cfg.data_root = isolated_env
        settings_set({"top_k": 99})

        def refuse(_src, _dst):
            raise PermissionError(13, "The process cannot access the file")

        monkeypatch.setattr(os, "replace", refuse)

        result = settings_reset(["top_k"])

        assert "Close the program that holds config.toml open" in result["error"]
        assert cfg.top_k == 99

    def test_settings_set_rejects_unknown_key(self, isolated_env):
        cfg.data_root = isolated_env
        result = settings_set({"not_a_real_field": 1})
        assert "error" in result

    def test_settings_set_clears_nullable_field(self, isolated_env):
        cfg.data_root = isolated_env
        settings_set({"max_tokens": 1024})
        persisted = (isolated_env / "config.toml").read_text(encoding="utf-8")
        assert "max_tokens" in persisted
        settings_set({"max_tokens": None})
        assert cfg.max_tokens is None  # the built-in, as a fresh Config() gives
        persisted = (isolated_env / "config.toml").read_text(encoding="utf-8")
        assert "max_tokens" not in persisted

    def test_settings_reset_restores_default(self, isolated_env):
        cfg.data_root = isolated_env
        cfg.top_k = 99
        result = settings_reset(["top_k"])
        assert result["command"] == "settings_reset"
        assert "top_k" in result["updated"]
        from lilbee.app.settings import get_setting

        assert cfg.top_k == get_setting("top_k").default

    def test_settings_reset_removes_the_user_key_and_resolves_the_profile_value(self, isolated_env):
        from lilbee.core import settings as persistent

        cfg.data_root = isolated_env
        (isolated_env / "config.toml").write_text(
            "max_distance = 0.3\ntop_k = 7\n[profile.values]\nmax_distance = 0.7\n",
            encoding="utf-8",
        )
        cfg.max_distance = 0.3
        result = settings_reset(["max_distance"])
        assert result["updated"] == ["max_distance"]
        assert cfg.max_distance == 0.7
        stored = persistent.load(isolated_env)
        assert "max_distance" not in stored
        assert stored["top_k"] == 7

    def test_settings_reset_shows_the_warnings_of_its_update(self, isolated_env, monkeypatch):
        cfg.data_root = isolated_env
        ref = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
        monkeypatch.setenv("LILBEE_VISION_MODEL", ref)
        (isolated_env / "config.toml").write_text("ocr = 'off'\n", encoding="utf-8")
        cfg.ocr = OcrMode.OFF
        cfg.vision_model = ""
        with mock.patch("lilbee.app.settings._invalidate_caches"):
            result = settings_reset(["vision_model"])
        assert len(result["warnings"]) == 1
        assert ref in result["warnings"][0]

    def test_settings_reset_with_duplicate_keys_removes_the_key_once(self, isolated_env):
        from lilbee.core import settings as persistent

        cfg.data_root = isolated_env
        settings_set({"top_k": 7, "seed": 3})
        result = settings_reset(["top_k", "top_k"])
        assert result["updated"] == ["top_k"]
        assert cfg.top_k == 12
        assert persistent.load(isolated_env) == {"seed": 3}

    def test_settings_default_is_the_profile_value_a_reset_resolves_to(self, isolated_env):
        cfg.data_root = isolated_env
        (isolated_env / "config.toml").write_text(
            "top_k = 99\n[profile.values]\ntop_k = 7\n", encoding="utf-8"
        )
        cfg.top_k = 99
        assert settings_get("top_k")["setting"]["default"] == 7
        listed = {row["key"]: row for row in settings_list()["settings"]}
        assert listed["top_k"]["default"] == 7
        assert listed["seed"]["default"] is None
        assert listed["temperature"]["default"] is None
        settings_reset(["top_k"])
        assert cfg.top_k == 7

    def test_settings_reset_under_env_pin_keeps_env(self, isolated_env, monkeypatch):
        from lilbee.core import settings as persistent

        cfg.data_root = isolated_env
        settings_set({"top_k": 7})
        monkeypatch.setenv("LILBEE_TOP_K", "9")
        result = settings_reset(["top_k"])
        assert result["updated"] == ["top_k"]
        assert cfg.top_k == 9
        assert "top_k" not in persistent.load(isolated_env)

    def test_settings_reset_unknown_key_returns_error(self, isolated_env):
        cfg.data_root = isolated_env
        result = settings_reset(["nope"])
        assert "error" in result

    def test_settings_reset_nullable_with_non_none_default_restores_value(self, isolated_env):
        """A nullable field whose pydantic default is non-None resets to that value, not None."""
        cfg.data_root = isolated_env
        cfg.temperature = 0.9
        result = settings_reset(["temperature"])
        assert "error" not in result
        from lilbee.app.settings import get_setting

        assert cfg.temperature == get_setting("temperature").default

    def test_settings_reset_refuses_path_sentinel_field(self, isolated_env):
        """documents_dir has no default to reset to; resetting must error instead of corrupting."""
        cfg.data_root = isolated_env
        result = settings_reset(["documents_dir"])
        assert "error" in result
        assert "documents_dir" in result["error"]

    def test_settings_list_unknown_group_returns_error(self, isolated_env):
        cfg.data_root = isolated_env
        result = settings_list(group="not-a-group")
        assert "error" in result

    def test_settings_list_filter_is_case_insensitive(self, isolated_env):
        cfg.data_root = isolated_env
        lower = settings_list(group="retrieval")
        upper = settings_list(group="Retrieval")
        assert lower["total"] == upper["total"]
        assert lower["total"] > 0

    def test_settings_list_excludes_write_only_api_keys(self, isolated_env):
        """API keys (write_only) must not appear in settings_list to avoid secret leak."""
        cfg.data_root = isolated_env
        cfg.openai_api_key = "sk-secret"
        result = settings_list()
        keys = {entry["key"] for entry in result["settings"]}
        assert "openai_api_key" not in keys
        assert "hf_token" not in keys

    def test_settings_get_refuses_write_only_field(self, isolated_env):
        """settings_get must refuse write_only fields so API keys cannot be read back."""
        cfg.data_root = isolated_env
        cfg.openai_api_key = "sk-secret"
        result = settings_get("openai_api_key")
        assert "error" in result
        assert "write-only" in result["error"].lower()

    def test_settings_set_rejects_overlap_at_or_above_chunk_size(self, isolated_env):
        """chunk_overlap must stay below chunk_size; the boundary catches the pair upfront."""
        cfg.data_root = isolated_env
        cfg.chunk_size = 512
        result = settings_set({"chunk_overlap": 1024})
        assert "error" in result

    def test_settings_set_rejects_overlap_equal_to_chunk_size(self, isolated_env):
        """chunk_overlap == chunk_size is also rejected (strict less-than)."""
        cfg.data_root = isolated_env
        cfg.chunk_size = 512
        result = settings_set({"chunk_overlap": 512})
        assert "error" in result

    def test_settings_set_writes_hf_token_and_keeps_it_out_of_reads(self, isolated_env):
        """hf_token is write_only: settings_set succeeds, but it stays out of every read."""
        cfg.data_root = isolated_env
        result = settings_set({"hf_token": "hf_abc123"})
        assert "command" in result and result["command"] == "settings_set"
        assert cfg.hf_token == "hf_abc123"
        keys = {entry["key"] for entry in settings_list()["settings"]}
        assert "hf_token" not in keys
        assert "error" in settings_get("hf_token")

    def test_list_settings_accepts_settinggroup_enum(self, isolated_env):
        """list_settings accepts a SettingGroup enum directly, not just a string."""
        cfg.data_root = isolated_env
        from lilbee.app.settings import list_settings
        from lilbee.app.settings_map import SettingGroup

        infos = list_settings(group=SettingGroup.RETRIEVAL)
        assert infos
        assert all(info.group == SettingGroup.RETRIEVAL for info in infos)

    def test_setting_default_handles_pydantic_undefined(self, isolated_env):
        """builtin_value returns None when the pydantic field has no default."""
        cfg.data_root = isolated_env
        from unittest.mock import MagicMock, patch

        from pydantic_core import PydanticUndefined

        from lilbee.core.config.resolve import builtin_value

        field_info = MagicMock()
        field_info.default_factory = None
        field_info.default = PydanticUndefined
        with patch("lilbee.core.config.resolve.Config.model_fields", {"top_k": field_info}):
            assert builtin_value("top_k") is None

    def test_is_nullable_returns_false_for_model_role_field(self, isolated_env):
        """Model role fields are not in WRITABLE_CONFIG_FIELDS; _is_nullable returns False."""
        cfg.data_root = isolated_env
        from lilbee.app.settings import _is_nullable

        assert _is_nullable("chat_model") is False
        assert _is_nullable("embedding_model") is False

    def test_settings_get_wire_format_nullable_matches_boundary(self, isolated_env):
        """settings_get's MCP wire format reports nullable=False for model role fields."""
        cfg.data_root = isolated_env
        for role in ("chat_model", "embedding_model", "vision_model", "reranker_model"):
            result = settings_get(role)
            assert result["setting"]["nullable"] is False, role

    def test_settings_list_includes_lilbee_name_and_show_path(self, isolated_env):
        """The two new naming knobs are reachable over MCP."""
        cfg.data_root = isolated_env
        keys = {entry["key"] for entry in settings_list()["settings"]}
        assert "lilbee_name" in keys
        assert "show_lilbee_path" in keys
        assert settings_get("show_lilbee_path")["setting"]["type"] == "bool"

    def test_settings_set_rolls_back_on_disk_failure(self, isolated_env):
        """OSError from the TOML write reverts cfg before re-raising."""
        from lilbee.app.settings import apply_settings_update

        cfg.data_root = isolated_env
        cfg.top_k = 5
        with (
            mock.patch(
                "lilbee.app.settings.persistent_settings.update_values",
                side_effect=OSError("disk full"),
            ),
            pytest.raises(OSError, match="disk full"),
        ):
            apply_settings_update({"top_k": 11}, caller=SettingCaller.HOST)
        assert cfg.top_k == 5

    def test_settings_reset_clears_nullable_with_none_default(self, isolated_env):
        """Resetting a nullable field whose pydantic default is None clears the entry."""
        cfg.data_root = isolated_env
        cfg.seed = 42
        settings_reset(["seed"])
        assert cfg.seed is None


class TestLilbeeLabel:
    """app.status.lilbee_label is the friendly name the TUI status bar shows."""

    def test_user_alias_wins(self, isolated_env):
        from lilbee.app.status import lilbee_label

        cfg.data_root = isolated_env
        cfg.lilbee_name = "my-project"
        cfg.show_lilbee_path = False
        assert lilbee_label() == "my-project"

    def test_path_toggle_shows_full_absolute(self, isolated_env):
        from lilbee.app.status import lilbee_label

        cfg.data_root = isolated_env
        cfg.lilbee_name = ""
        cfg.show_lilbee_path = True
        assert lilbee_label() == str(isolated_env.resolve())

    def test_project_local_label_strips_dotlilbee(self, isolated_env):
        """A project-local ``.lilbee`` data_root labels as the project path, not '.lilbee'."""
        from lilbee.app.status import lilbee_label
        from lilbee.core.system import LOCAL_ROOT_DIRNAME

        project = isolated_env / "my-godot-game"
        project.mkdir()
        cfg.data_root = project / LOCAL_ROOT_DIRNAME
        cfg.lilbee_name = ""
        cfg.show_lilbee_path = False
        label = lilbee_label()
        assert ".lilbee" not in label
        assert "my-godot-game" in label

    def test_global_data_dir_label(self, isolated_env):
        from lilbee.app.status import lilbee_label
        from lilbee.core.system import default_data_dir

        cfg.data_root = default_data_dir()
        cfg.lilbee_name = ""
        cfg.show_lilbee_path = False
        assert lilbee_label() == "global"

    def test_show_path_expands_global_to_default_data_dir(self, isolated_env):
        """F4 on global swaps 'global' for the actual platform-default path."""
        from lilbee.app.status import lilbee_label
        from lilbee.core.system import default_data_dir

        cfg.data_root = default_data_dir()
        cfg.lilbee_name = ""
        cfg.show_lilbee_path = True
        assert lilbee_label() == str(default_data_dir())

    def test_whitespace_alias_falls_through(self, isolated_env):
        """A whitespace-only alias is stripped so the path chain takes over."""
        import os

        from lilbee.app.status import lilbee_label

        cfg.data_root = isolated_env
        cfg.lilbee_name = "   "
        cfg.show_lilbee_path = False
        assert cfg.lilbee_name == ""
        label = lilbee_label()
        assert os.sep in label or label.startswith("~") or label == "global"

    def test_global_label_matches_when_data_root_has_trailing_slash(self, isolated_env):
        """A trailing-slash variant of the platform default still resolves to 'global'."""
        from pathlib import Path

        from lilbee.app.status import lilbee_label
        from lilbee.core.system import default_data_dir

        cfg.data_root = Path(f"{default_data_dir()}/")
        cfg.lilbee_name = ""
        cfg.show_lilbee_path = False
        assert lilbee_label() == "global"

    def test_home_paths_collapse_to_tilde(self, isolated_env, tmp_path, monkeypatch):
        """Compact labels substitute ``~`` for $HOME using the native separator."""
        import os
        from pathlib import Path

        from lilbee.app.status import lilbee_label

        # Path.home() reads HOME on POSIX and USERPROFILE on Windows; patch
        # the resolver directly so the test works on both.
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        project = tmp_path / "code" / "lilbee-mcp-settings"
        project.mkdir(parents=True)
        cfg.data_root = project / ".lilbee"
        cfg.lilbee_name = ""
        cfg.show_lilbee_path = False
        label = lilbee_label()
        assert label.startswith(f"~{os.sep}")
        assert "lilbee-mcp-settings" in label

    def test_long_path_truncates_from_left(self, isolated_env):
        """Paths over LILBEE_LABEL_MAX_LEN truncate with a leading ellipsis."""
        from lilbee.app.status import LILBEE_LABEL_MAX_LEN, lilbee_label

        deep = isolated_env
        for chunk in ("aaaaaaaaaa", "bbbbbbbbbb", "cccccccccc", "dddddddddd", "leaf"):
            deep = deep / chunk
        deep.mkdir(parents=True)
        cfg.data_root = deep
        cfg.lilbee_name = ""
        cfg.show_lilbee_path = False
        label = lilbee_label()
        assert label.startswith("…")
        assert len(label) <= LILBEE_LABEL_MAX_LEN
        assert "leaf" in label

    def test_pathological_leaf_still_respects_max_len(self, isolated_env):
        """A single huge leaf segment gets an internal ellipsis to honor the hard cap."""
        from lilbee.app.status import LILBEE_LABEL_MAX_LEN, lilbee_label

        # No mkdir; the label helper only reads the path, doesn't stat it.
        cfg.data_root = isolated_env / ("z" * 500)
        cfg.lilbee_name = ""
        cfg.show_lilbee_path = False
        label = lilbee_label()
        assert len(label) <= LILBEE_LABEL_MAX_LEN
        assert "…" in label

    def test_path_toggle_overrides_truncation(self, isolated_env):
        """show_lilbee_path returns the full untruncated absolute path."""
        from lilbee.app.status import LILBEE_LABEL_MAX_LEN, lilbee_label

        deep = isolated_env
        for chunk in ("aaaaaaaaaa", "bbbbbbbbbb", "cccccccccc", "dddddddddd", "leaf"):
            deep = deep / chunk
        deep.mkdir(parents=True)
        cfg.data_root = deep
        cfg.lilbee_name = ""
        cfg.show_lilbee_path = True
        label = lilbee_label()
        assert label == str(deep.resolve())
        assert len(label) > LILBEE_LABEL_MAX_LEN

    def test_compact_path_exactly_home_returns_tilde(self, tmp_path, monkeypatch):
        """When the project path IS $HOME with no subdir, compact rendering is just '~'."""
        from pathlib import Path

        from lilbee.app.status import _compact_path

        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        assert _compact_path(str(tmp_path)) == "~"

    def test_truncate_leaf_helper_handles_tight_budget(self):
        """``_truncate_leaf`` keeps a head + tail when budget allows, else just ellipsis."""
        from lilbee.app.status import _truncate_leaf

        assert _truncate_leaf("short", 10) == "short"
        out = _truncate_leaf("a" * 100, 9)
        assert len(out) == 9
        assert "…" in out
        assert _truncate_leaf("anything", 1) == "…"


class TestCatalogBrowseMcp:
    """MCP catalog_browse exposes the featured catalog + HF for any model role."""

    @pytest.mark.parametrize("pages, truncated", [(1, True), (10, False)])
    def test_browse_reports_whether_the_scan_was_cut_short(
        self, isolated_env, mock_svc, monkeypatch, pages, truncated
    ):
        """A scan that stops at its bound with rows unread says the listing is truncated."""
        import lilbee.catalog.query as query
        from conftest import make_test_catalog_model, stub_hf_listing

        monkeypatch.setattr(query, "_HF_SCAN_MAX_PAGES", pages)
        rows = [make_test_catalog_model(name=f"Hf{i}") for i in range(300)]
        stub_hf_listing(monkeypatch, {"text-generation": rows})
        result = catalog_browse(task="chat", search="zzz", featured=False)
        assert result["models"] == []
        assert result["has_more"] is False
        assert result["truncated"] is truncated

    def test_browse_returns_featured_embedding_models(self, isolated_env, mock_svc):
        """task=embedding + featured=true returns the curated embedding catalog."""
        # featured=True skips the live HF call; the real HfClient never runs.
        result = catalog_browse(task="embedding", featured=True, limit=5)
        assert result["command"] == "catalog_browse"
        assert result["total"] >= 1
        for entry in result["models"]:
            assert entry["task"] == "embedding"
            assert "ref" in entry
            assert "size_gb" in entry
            assert entry["featured"] is True

    def test_browse_returns_featured_vision_and_rerank(self, isolated_env, mock_svc):
        """The vision and rerank slots both have at least one curated entry."""
        for task in ("vision", "rerank"):
            result = catalog_browse(task=task, featured=True)
            assert result["total"] >= 1, f"no featured models for {task}"

    def test_browse_rejects_invalid_task(self, isolated_env, mock_svc):
        """An unknown task name returns the uniform error envelope."""
        result = catalog_browse(task="not-a-task", featured=True)
        assert "error" in result

    def test_browse_rejects_invalid_size(self, isolated_env, mock_svc):
        """An unknown size bucket returns the uniform error envelope."""
        result = catalog_browse(size="gigantic", featured=True)
        assert "error" in result

    def test_browse_rejects_invalid_sort(self, isolated_env, mock_svc):
        """An unknown sort key returns the uniform error envelope."""
        result = catalog_browse(sort="random", featured=True)
        assert "error" in result

    def test_browse_rejects_invalid_max_fit(self, isolated_env, mock_svc):
        """An unknown fit level returns the uniform error envelope."""
        result = catalog_browse(max_fit="roomy", featured=True)
        assert "error" in result

    def test_browse_max_fit_pages_only_rows_that_run_here(self, isolated_env, mock_svc):
        """The agent surface filters by host fit before the page window, like the route."""
        budget = FitBudget(8 * 1024**3, 8 * 1024**3)
        with mock.patch("lilbee.mcp_server.fit_budget", return_value=budget):
            result = catalog_browse(
                task="chat", featured=True, sort="size_desc", max_fit="fits", limit=3
            )
        assert [m["size_gb"] for m in result["models"]] == [4.6, 1.8, 0.6]
        assert result["total"] == 3

    @staticmethod
    def _browse_kwargs(monkeypatch, header):
        """The keyword arguments catalog_browse hands to get_catalog on an offload host."""
        from lilbee.catalog import compat
        from lilbee.catalog.models import CatalogResult

        monkeypatch.setattr(compat, "probe_header", lambda _url: header)
        empty = CatalogResult(total=0, limit=20, offset=0, models=[])
        with (
            mock.patch(
                "lilbee.mcp_server.fit_budget",
                return_value=FitBudget(
                    fleet_bytes=8 * 1024**3,
                    card_bytes=8 * 1024**3,
                    offload_headroom_bytes=16 * 1024**3,
                ),
            ),
            mock.patch("lilbee.catalog.query.get_catalog", return_value=empty) as get_catalog,
        ):
            catalog_browse(max_fit="fits")
        return get_catalog.call_args.kwargs

    @classmethod
    def _browse_filter(cls, monkeypatch, header):
        """The fit filter catalog_browse hands to get_catalog on an offload host."""
        return cls._browse_kwargs(monkeypatch, header)["fit_filter"]

    @staticmethod
    def _count_browse_reads(kwargs, rows) -> None:
        """Run the filter over *rows* in batches of 8, as get_catalog does."""
        for start in range(0, len(rows), 8):
            batch = rows[start : start + 8]
            kwargs["warm_fit"](batch)
            for row in batch:
                kwargs["fit_filter"](row)

    @staticmethod
    def _band_models(count):
        from tests.conftest import make_test_catalog_model

        return [
            make_test_catalog_model(
                hf_repo=f"acme/m{i}-GGUF", gguf_filename=f"m{i}-Q4_K_M.gguf", size_gb=20.0
            )
            for i in range(count)
        ]

    def test_browse_hidden_list_follows_the_max_fit_filter(
        self, isolated_env, mock_svc, monkeypatch
    ):
        from dataclasses import replace

        from lilbee.catalog import query
        from lilbee.catalog.types import ModelFormat, ModelTask
        from tests.conftest import make_test_catalog_model

        mlx = replace(
            make_test_catalog_model(name="MlxPick", featured=True, size_gb=20.0),
            formats=frozenset({ModelFormat.MLX}),
        )
        gguf = make_test_catalog_model(
            name="GgufPick", featured=True, size_gb=2.0, task=ModelTask.CHAT
        )
        with mock.patch(
            "lilbee.mcp_server.fit_budget",
            return_value=FitBudget(fleet_bytes=8 * 1024**3, card_bytes=8 * 1024**3),
        ):
            monkeypatch.setattr(query, "get_picks", lambda **_: [mlx, gguf])
            dropped = catalog_browse(task="chat", featured=True, max_fit="fits")
            monkeypatch.setattr(query, "get_picks", lambda **_: [replace(mlx, size_gb=2.0), gguf])
            kept = catalog_browse(task="chat", featured=True, max_fit="fits")
        assert (dropped["hidden"], dropped["hidden_summary"]) == ([], "")
        assert [h["hf_repo"] for h in kept["hidden"]] == ["test/MlxPick"]
        assert kept["hidden_summary"].startswith("1 hidden")

    def test_a_browse_request_reads_at_most_24_headers(self, isolated_env, mock_svc, monkeypatch):
        from lilbee.catalog import compat
        from lilbee.catalog.header_probe import GgufHeader

        reads: list[str] = []
        header = GgufHeader("qwen3", "model")
        kwargs = self._browse_kwargs(monkeypatch, header)
        monkeypatch.setattr(compat, "probe_header", lambda url: reads.append(url) or header)
        self._count_browse_reads(kwargs, self._band_models(30))
        assert len(reads) == 24

    def test_no_browse_header_read_starts_after_10_seconds(
        self, isolated_env, mock_svc, monkeypatch
    ):
        import itertools
        from types import SimpleNamespace

        from lilbee.catalog import compat
        from lilbee.catalog.header_probe import GgufHeader

        reads: list[str] = []
        header = GgufHeader("qwen3", "model")
        ticks = itertools.count(0, 4)
        monkeypatch.setattr(compat, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
        kwargs = self._browse_kwargs(monkeypatch, header)
        monkeypatch.setattr(compat, "probe_header", lambda url: reads.append(url) or header)
        self._count_browse_reads(kwargs, self._band_models(5))
        assert len(reads) == 2

    def test_mcp_dense_gets_no_offload_credit(self, isolated_env, mock_svc, monkeypatch):
        from lilbee.catalog.header_probe import GgufHeader
        from tests.conftest import make_test_catalog_model

        keep = self._browse_filter(monkeypatch, GgufHeader("qwen3", "model"))
        row = make_test_catalog_model(gguf_filename="m-Q4_K_M.gguf", size_gb=20.0)
        assert keep(row) is False

    def test_mcp_sparse_keeps_offload_credit(self, isolated_env, mock_svc, monkeypatch):
        from lilbee.catalog.header_probe import GgufHeader
        from tests.conftest import make_test_catalog_model

        keep = self._browse_filter(monkeypatch, GgufHeader("qwen3moe", "model", 128))
        row = make_test_catalog_model(gguf_filename="m-Q4_K_M.gguf", size_gb=20.0)
        assert keep(row) is True

    def test_browse_max_fit_drops_a_dense_encoder_the_offload_headroom_would_keep(
        self, isolated_env, mock_svc, monkeypatch
    ):
        """On a 6 GiB card with offload room, a dense embedding model past 6 GiB does not fit."""
        from conftest import make_test_catalog_model
        from lilbee.catalog.header_probe import ExpertLayout
        from lilbee.catalog.models import CatalogResult
        from lilbee.catalog.types import ModelTask

        offload = FitBudget(6 * 1024**3, 6 * 1024**3, offload_headroom_bytes=24 * 1024**3)
        monkeypatch.setattr("lilbee.mcp_server.fit_budget", lambda: offload)
        monkeypatch.setattr(
            "lilbee.catalog.compat.LayoutProbes.layout",
            lambda _self, _repo, _file: ExpertLayout.DENSE,
        )
        seen: list[bool] = []

        def fake_get_catalog(**kwargs):
            keep = kwargs["fit_filter"]
            model = make_test_catalog_model(task=ModelTask.EMBEDDING, size_gb=8.5)
            seen.append(keep(model))
            return CatalogResult(total=0, limit=0, offset=0, models=[])

        monkeypatch.setattr("lilbee.catalog.query.get_catalog", fake_get_catalog)
        catalog_browse(task="embedding", featured=True, max_fit="fits")
        assert seen == [False]

    def test_a_max_fit_browse_hands_the_catalog_a_filter_and_its_warm_step(
        self, isolated_env, mock_svc, monkeypatch
    ):
        from lilbee.catalog.models import CatalogResult

        offload = FitBudget(6 * 1024**3, 6 * 1024**3, offload_headroom_bytes=24 * 1024**3)
        monkeypatch.setattr("lilbee.mcp_server.fit_budget", lambda: offload)
        seen: list[dict] = []

        def fake_get_catalog(**kwargs):
            seen.append(kwargs)
            return CatalogResult(total=0, limit=0, offset=0, models=[])

        monkeypatch.setattr("lilbee.catalog.query.get_catalog", fake_get_catalog)
        catalog_browse(task="chat", featured=True, max_fit="fits")
        assert callable(seen[0]["fit_filter"])
        assert callable(seen[0]["warm_fit"])

    def test_browse_skips_host_probe_without_max_fit(self, isolated_env, mock_svc):
        """The agent surface reads host memory only when a fit was asked for."""
        with mock.patch("lilbee.mcp_server.fit_budget") as probe:
            result = catalog_browse(task="chat", featured=True)
        probe.assert_not_called()
        assert result["total"] > 0

    def test_browse_omits_chat_model_when_filtered_to_chat_only_role(self, isolated_env, mock_svc):
        """task=rerank never returns chat models even with no other filters."""
        result = catalog_browse(task="rerank", featured=True)
        assert all(m["task"] == "rerank" for m in result["models"])

    def test_browse_forwards_get_catalog_value_error(self, isolated_env, mock_svc):
        """A ValueError from get_catalog surfaces as the uniform error envelope."""
        with mock.patch("lilbee.catalog.query.get_catalog", side_effect=ValueError("bad filter")):
            result = catalog_browse(task="embedding", featured=True)
        assert result == {"error": UNEXPECTED_FAILURE_MESSAGE}


# Tool families whose registration depends on ambient state: ``wiki_`` on
# ``cfg.wiki``, ``memory_`` on ``cfg.memory_enabled``, ``session`` on
# ``cfg.mcp_sessions_enabled``, ``crawl`` on whether the crawler extra is
# installed. They are excluded from the budget so it measures
# one fixed surface. Counting them made the same commit measure 9672 bytes in
# the docs-site job and 10143 on a developer box, which is how a schema
# regression took down a website deploy while every release job stayed green.
_AMBIENT_TOOL_PREFIXES = ("wiki_", "memory_", "session", "crawl")

# Every tool a default install puts on the wire. Pinned by name so an
# unconditionally-registered addition fails here and names itself, rather than
# silently inflating a byte count in whichever environment happens to run it.
_DEFAULT_TOOL_NAMES = frozenset(
    {
        "add",
        "ask",
        "catalog_browse",
        "clear_placement",
        "export_dataset",
        "get_gpus",
        "get_placement",
        "import_dataset",
        "init",
        "list_documents",
        "model_list",
        "model_pull",
        "model_rm",
        "model_show",
        "preview_placement",
        "remove",
        "reset",
        "search",
        "set_placement",
        "settings_get",
        "settings_list",
        "settings_reset",
        "settings_set",
        "status",
        "sync",
    }
)


class TestInlineEnumDefs:
    """The tools wire inlines an enum parameter's ``$defs`` entry, without its title."""

    @staticmethod
    def _enum() -> dict[str, object]:
        return {"title": "Mode", "description": "d", "enum": ["a", "b"], "type": "string"}

    def test_an_enum_parameter_is_inlined_and_defs_go(self):
        from lilbee.mcp_server import _strip_schema

        schema = {
            "$defs": {"Mode": self._enum()},
            "properties": {"mode": {"$ref": "#/$defs/Mode", "title": "Mode"}},
        }
        assert _strip_schema(schema) == {
            "properties": {"mode": {"description": "d", "enum": ["a", "b"], "type": "string"}}
        }

    def test_a_def_still_referenced_elsewhere_stays(self):
        from lilbee.mcp_server import _strip_schema

        model = {"properties": {"x": {"type": "integer"}}, "type": "object"}
        schema = {
            "$defs": {"Mode": self._enum(), "Model": model},
            "properties": {
                "mode": {"$ref": "#/$defs/Mode"},
                "items": {"items": {"$ref": "#/$defs/Model"}, "type": "array"},
            },
        }
        stripped = _strip_schema(schema)
        assert stripped["$defs"] == {"Model": model}
        assert stripped["properties"]["mode"]["enum"] == ["a", "b"]

    def test_a_schema_without_defs_is_unchanged(self):
        from lilbee.mcp_server import _strip_schema

        schema = {"properties": {"n": {"type": "integer"}}}
        assert _strip_schema(schema) == schema


class TestStripSchemaOddShapes:
    """The tools wire trims what it understands and passes the rest through untouched."""

    def test_a_union_of_two_real_types_keeps_its_anyof(self):
        from lilbee.mcp_server import _strip_schema

        union = [{"type": "string"}, {"type": "integer"}]
        stripped = _strip_schema({"properties": {"v": {"anyOf": union, "title": "V"}}})
        assert stripped == {"properties": {"v": {"anyOf": union}}}

    def test_a_single_arm_anyof_without_null_keeps_its_anyof(self):
        from lilbee.mcp_server import _strip_schema

        only = [{"type": "string"}]
        stripped = _strip_schema({"properties": {"v": {"anyOf": only}}})
        assert stripped == {"properties": {"v": {"anyOf": only}}}

    def test_a_properties_value_that_is_not_a_mapping_is_left_alone(self):
        from lilbee.mcp_server import _strip_schema

        stripped = _strip_schema({"title": "T", "properties": ["a", "b"]})
        assert stripped == {"properties": ["a", "b"]}

    def test_a_property_that_is_not_a_mapping_is_skipped_and_its_siblings_stripped(self):
        from lilbee.mcp_server import _strip_schema

        stripped = _strip_schema(
            {"properties": {"odd": "free-form", "n": {"title": "N", "type": "integer"}}}
        )
        assert stripped == {"properties": {"odd": "free-form", "n": {"type": "integer"}}}


class TestListToolsWithoutDescription:
    """A tool the framework lists with no description stays without one."""

    async def test_a_tool_without_a_description_keeps_none_and_still_gets_a_trimmed_schema(self):
        from mcp.server.mcpserver import MCPServer
        from mcp.types import Tool

        from lilbee.mcp_server import build_mcp_server

        bare = Tool(
            name="bare",
            input_schema={"type": "object", "title": "BareArgs", "properties": {}},
        )
        assert bare.description is None
        with mock.patch.object(MCPServer, "list_tools", AsyncMock(return_value=[bare])):
            tools = await build_mcp_server().list_tools()
        assert [t.name for t in tools] == ["bare"]
        assert tools[0].description is None
        assert "title" not in tools[0].input_schema


class TestToolsSchemaSize:
    """Schema budget: keep the per-request OpenAI tools schema under a ceiling
    so any model with ``n_ctx >= ~16K`` has room for system + history + content
    after the tools schema is rendered. the original 20K-token schema on
    Qwen3-8B making 51% of the context unusable; trimming docstrings and
    gating the wiki / crawler tools dropped that significantly. A higher
    number doesn't fail builds, it forces a deliberate cap bump that
    reviewers can scrutinise.
    """

    def test_tool_if_rejects_a_pre_evaluated_condition(self) -> None:
        """``_tool_if(cfg.flag)`` freezes the gate at import; the decorator
        demands a callable so the mistake fails at decoration, not as a stale
        tool surface after a config change."""
        from lilbee.mcp_server import _tool_if

        with pytest.raises(TypeError, match="zero-arg callable"):
            _tool_if(True)  # type: ignore[arg-type]

    async def test_only_wiki_status_is_registered_when_wiki_disabled(self) -> None:
        """``cfg.wiki=False`` (the default) keeps the wiki tools off the wire.

        Two exceptions, both matching their HTTP routes: wiki_status so a
        client can read the disabled state rather than finding no tool, and
        wiki_wipe because turning the wiki off is exactly when the pages it
        already generated need deleting.
        """
        from lilbee.core.config import cfg as _cfg
        from lilbee.mcp_server import build_mcp_server

        _mcp = build_mcp_server()

        assert _cfg.wiki is False
        tools = await _mcp.list_tools()
        wiki_tool_names = [t.name for t in tools if t.name.startswith("wiki_")]
        assert sorted(wiki_tool_names) == ["wiki_status", "wiki_wipe"]

    async def test_default_install_registers_exactly_the_pinned_tools(self) -> None:
        """The unconditionally-registered surface is exactly ``_DEFAULT_TOOL_NAMES``.

        Adding a tool without gating it on a config flag or an installed extra
        lands here first, named, instead of surfacing as a byte overflow in
        whichever job happens to register the most tools.
        """
        from lilbee.mcp_server import build_mcp_server

        _mcp = build_mcp_server()

        tools = await _mcp.list_tools()
        registered = {t.name for t in tools if not t.name.startswith(_AMBIENT_TOOL_PREFIXES)}
        assert registered == _DEFAULT_TOOL_NAMES, (
            "default MCP tool surface changed: "
            f"added {sorted(registered - _DEFAULT_TOOL_NAMES)}, "
            f"removed {sorted(_DEFAULT_TOOL_NAMES - registered)}. Gate optional "
            "tools with _tool_if(...) like wiki/memory/crawler, or pin the new "
            "name here and check the budget below."
        )

    async def test_default_tools_schema_under_budget(self) -> None:
        """The pinned default surface must stay under the cap so small-context
        (16K) chat models keep room for the user's actual content.
        The ``LilbeeMCP`` wire transform removes title / default / null-arm-anyOf /
        additionalProperties=true noise.
        """
        import json as _json

        from lilbee.mcp_server import build_mcp_server

        _mcp = build_mcp_server()

        tools = await _mcp.list_tools()
        payload = [
            {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
            for t in sorted(tools, key=lambda t: t.name)
            if t.name in _DEFAULT_TOOL_NAMES
        ]
        total_bytes = len(_json.dumps(payload))
        # 8_800 originally, measured over whatever the environment registered.
        # Pinning the surface put it at 8_799; moving the session tools behind
        # mcp_sessions_enabled (off by default) takes them off the default wire
        # and drops it to 6_996. 7_500 leaves room for a tool or two. Each
        # tool's docstring becomes its schema description, so trim verbose Args
        # sections before raising this. The ask tool added 333 bytes (7_497 before).
        ceiling = 7_833
        assert total_bytes <= ceiling, (
            f"Default OpenAI tools schema is {total_bytes} bytes, exceeds {ceiling}."
        )

    async def test_no_title_noise_in_input_schema(self) -> None:
        """The wire transform keeps SDK-auto-generated title fields
        off the wire. Adding a tool whose schema contains a title fails here.
        """
        from lilbee.mcp_server import build_mcp_server

        _mcp = build_mcp_server()

        tools = await _mcp.list_tools()
        for t in tools:
            assert "title" not in t.input_schema, f"{t.name}: top-level title leaked into schema"
            for pname, pdef in t.input_schema.get("properties", {}).items():
                if isinstance(pdef, dict):
                    assert "title" not in pdef, (
                        f"{t.name}.{pname}: per-property title leaked into schema"
                    )

    async def test_descriptions_have_no_indented_body_lines(self) -> None:
        """The wire transform flattens docstring indentation before it ships. A
        triple-quoted docstring indents every continuation line; textwrap.dedent
        alone left those 4-space prefixes in place because the summary line's zero
        indent makes the common prefix empty."""
        from lilbee.mcp_server import build_mcp_server

        _mcp = build_mcp_server()

        tools = await _mcp.list_tools()
        for t in tools:
            for line in (t.description or "").splitlines():
                assert not line.startswith("    "), f"{t.name}: indented body line on the wire"

    def test_flatten_tool_description_dedents_body(self) -> None:
        from lilbee.mcp_server import _flatten_tool_description

        text = "Summary line.\n\n    Indented body.\n    Second line."
        assert _flatten_tool_description(text) == "Summary line.\n\nIndented body.\nSecond line."

    def test_flatten_tool_description_single_line(self) -> None:
        from lilbee.mcp_server import _flatten_tool_description

        assert _flatten_tool_description("Just a summary.") == "Just a summary."

    async def test_no_default_value_noise_in_input_schema(self) -> None:
        """The model picks tools from name + description; ``default`` values
        on properties are server-side trivia that cost tokens at every dispatch.
        """
        from lilbee.mcp_server import build_mcp_server

        _mcp = build_mcp_server()

        tools = await _mcp.list_tools()
        for t in tools:
            for pname, pdef in t.input_schema.get("properties", {}).items():
                if isinstance(pdef, dict):
                    assert "default" not in pdef, (
                        f"{t.name}.{pname}: default leaked into schema; "
                        "remove via _strip_property_noise"
                    )

    async def test_nullable_anyof_collapsed_in_input_schema(self) -> None:
        """``T | None`` should serialize as ``{type: T}``, not a two-arm
        ``anyOf`` with a null branch the model gains nothing from.
        """
        from lilbee.mcp_server import build_mcp_server

        _mcp = build_mcp_server()

        tools = await _mcp.list_tools()
        for t in tools:
            for pname, pdef in t.input_schema.get("properties", {}).items():
                if isinstance(pdef, dict):
                    arms = pdef.get("anyOf")
                    if isinstance(arms, list):
                        null_arms = [
                            a for a in arms if isinstance(a, dict) and a.get("type") == "null"
                        ]
                        assert not null_arms, (
                            f"{t.name}.{pname}: nullable anyOf branch leaked "
                            "into schema; collapse via _strip_property_noise"
                        )

    async def test_no_redundant_additional_properties_true(self) -> None:
        """``additionalProperties: true`` is JSON Schema's default; serializing
        it explicitly is bytes for nothing.
        """
        from lilbee.mcp_server import build_mcp_server

        _mcp = build_mcp_server()

        tools = await _mcp.list_tools()
        for t in tools:
            for pname, pdef in t.input_schema.get("properties", {}).items():
                if isinstance(pdef, dict):
                    assert pdef.get("additionalProperties") is not True, (
                        f"{t.name}.{pname}: additionalProperties=true leaked "
                        "into schema; remove via _strip_property_noise"
                    )


class _StubEmbedder:
    def embed_batch(self, texts, **_kwargs):
        return [[0.1] * cfg.embedding_dim for _ in texts]


@pytest.fixture()
def dataset_store(tmp_path):
    """Real store wired into services for the dataset tools."""
    from tests.conftest import make_mock_services

    store = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb"}))
    store.add_page_texts(
        [{"source": "doc.pdf", "page": 1, "text": "page one", "content_type": "pdf"}]
    )
    store.upsert_source("doc.pdf", "h", 1)
    svc_mod.set_services(make_mock_services(store=store, embedder=_StubEmbedder()))
    yield store
    svc_mod.set_services(None)


class TestExportDataset:
    def test_writes_file(self, dataset_store, tmp_path):
        out = tmp_path / "exports" / "pages.parquet"
        result = export_dataset(out.name)
        assert result == {
            "command": "export",
            "format": "parquet",
            "output": str(out),
            "pages": 1,
            "sources": 1,
        }
        assert out.exists()

    def test_error_envelope(self, dataset_store, tmp_path):
        result = export_dataset("pages.parquet", source="missing.pdf")
        assert "Source not found" in result["error"]

    def test_an_unwritable_path_is_an_error_envelope(self, dataset_store, tmp_path):
        blocker = tmp_path / "exports"
        blocker.write_text("a file, not a folder", encoding="utf-8")
        result = export_dataset("pages.parquet")
        assert str(blocker) in result["error"]


class _ProgressStubEmbedder:
    """Stub embedder that forwards one non-embed and one embed progress event."""

    def embed_batch(self, texts, source="", on_progress=noop_callback, **_kwargs):
        on_progress(
            EventType.FILE_START, FileStartEvent(file=source, total_files=1, current_file=1)
        )
        on_progress(
            EventType.EMBED, EmbedEvent(file=source, chunk=len(texts), total_chunks=len(texts))
        )
        return [[0.1] * cfg.embedding_dim for _ in texts]


class _RaisingEmbedder:
    """Embedder whose every batch fails with the given error."""

    def __init__(self, failure: Exception) -> None:
        self._failure = failure

    def embed_batch(self, texts, **_kwargs):
        raise self._failure


class TestImportDataset:
    async def test_round_trip(self, dataset_store, tmp_path):
        out = tmp_path / "exports" / "pages.jsonl"
        assert "error" not in export_dataset(out.name)
        result = await import_dataset(str(out))
        assert result["command"] == "import"
        assert result["sources"] == ["doc.pdf"]
        assert result["pages"] == 1

    async def test_error_envelope(self, dataset_store, tmp_path):
        result = await import_dataset(str(tmp_path / "nope.parquet"))
        assert "Dataset not found" in result["error"]

    async def test_an_import_that_cannot_open_its_sync_lock_returns_an_error(
        self, dataset_store, tmp_path
    ):
        out = tmp_path / "pages.jsonl"
        out.write_text(
            '{"source":"new.pdf","page":1,"text":"body","content_type":"pdf"}\n', encoding="utf-8"
        )
        refused = OSError(errno.EMFILE, "Too many open files")
        with mock.patch("lilbee.runtime.lock.AsyncReadWriteLock", side_effect=refused):
            result = await import_dataset(str(out))

        assert result == {
            "error": (
                f"Cannot change the library: {Path('<data folder>') / 'sync.lock'} "
                "cannot be locked ([Errno 24] Too many open files). "
                "Close some programs or raise the limit of open files, then try again."
            )
        }
        assert dataset_store.get_page_texts("new.pdf") == []

    async def test_reports_embed_progress_with_ctx(self, dataset_store, tmp_path):
        from tests.conftest import make_mock_services

        out = tmp_path / "exports" / "pages.jsonl"
        assert "error" not in export_dataset(out.name)
        svc_mod.set_services(
            make_mock_services(store=dataset_store, embedder=_ProgressStubEmbedder())
        )
        ctx = MagicMock(spec_set=Context)
        ctx.report_progress = AsyncMock()

        result = await import_dataset(str(out), ctx=ctx)
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert "error" not in result
        assert ctx.report_progress.await_count == 1
        kwargs = ctx.report_progress.await_args_list[0].kwargs
        assert kwargs["progress"] == kwargs["total"]
        assert kwargs["message"] == "doc.pdf"

    async def test_no_ctx_skips_progress(self, dataset_store, tmp_path):
        from tests.conftest import make_mock_services

        out = tmp_path / "exports" / "pages.jsonl"
        assert "error" not in export_dataset(out.name)
        svc_mod.set_services(
            make_mock_services(store=dataset_store, embedder=_ProgressStubEmbedder())
        )
        result = await import_dataset(str(out))
        assert "error" not in result

    @pytest.mark.parametrize(
        "failure",
        [
            for_client(
                ProviderError("The embedder is not available.", kind=ProviderErrorKind.NOT_FOUND)
            ),
            TokenCountError(),
        ],
        ids=["provider-error", "token-count-error"],
    )
    async def test_a_failed_re_embed_returns_the_failure_as_a_tool_error(
        self, dataset_store, tmp_path, failure
    ):
        from tests.conftest import make_mock_services

        out = tmp_path / "exports" / "pages.jsonl"
        assert "error" not in export_dataset(out.name)
        svc_mod.set_services(
            make_mock_services(store=dataset_store, embedder=_RaisingEmbedder(failure))
        )

        result = await import_dataset(str(out))

        assert result == {"error": str(failure)}


class TestMcpCommandExit:
    """A signal ends the server through SystemExit; the command finishes the exit."""

    def test_the_signal_status_goes_to_the_exit_after_teardown(self, tmp_path):
        from typer.testing import CliRunner

        from lilbee.cli import app

        with (
            mock.patch("lilbee.mcp_server.main", side_effect=SystemExit(143)),
            mock.patch("lilbee.cli.commands.servers.exit_after_signal") as mock_exit,
        ):
            result = CliRunner().invoke(app, ["mcp", "-d", str(tmp_path)])
        mock_exit.assert_called_once_with(143)
        assert result.exit_code == 143

    def test_a_failed_start_prints_one_plain_line_and_exits_one(self, tmp_path):
        from typer.testing import CliRunner

        from lilbee.cli import app

        with mock.patch("lilbee.mcp_server.main", side_effect=RuntimeError("no model")):
            result = CliRunner().invoke(app, ["mcp", "-d", str(tmp_path)])
        assert result.exit_code == 1
        assert "lilbee: the MCP server failed: no model" in result.output
        assert "Traceback" not in result.output

    def test_a_failure_with_an_empty_message_prints_the_exception_type(self, tmp_path):
        from typer.testing import CliRunner

        from lilbee.cli import app

        with mock.patch("lilbee.mcp_server.main", side_effect=ValueError("")):
            result = CliRunner().invoke(app, ["mcp", "-d", str(tmp_path)])
        assert result.exit_code == 1
        assert "lilbee: the MCP server failed: ValueError" in result.output

    def test_ctrl_c_reaches_the_stop_before_the_loop_starts(self, tmp_path):
        """The Ctrl-C handler is the stop path's before the loop starts, so asyncio leaves it."""
        from typer.testing import CliRunner

        from lilbee.app import services as services_mod
        from lilbee.cli import app

        # A worker started as a background job ignores SIGINT, and the command keeps an
        # inherited ignore. This test is about a terminal launch.
        signal.signal(signal.SIGINT, signal.default_int_handler)
        seen: list[object] = []
        with mock.patch(
            "lilbee.mcp_server.main",
            side_effect=lambda: seen.append(signal.getsignal(signal.SIGINT)),
        ):
            CliRunner().invoke(app, ["mcp", "-d", str(tmp_path)])
        assert seen == [services_mod._lifecycle._on_hard_exit]

    def test_a_non_numeric_exit_code_reports_failure(self, tmp_path):
        from typer.testing import CliRunner

        from lilbee.cli import app

        with (
            mock.patch("lilbee.mcp_server.main", side_effect=SystemExit("stop")),
            mock.patch("lilbee.cli.commands.servers.exit_after_signal") as mock_exit,
        ):
            CliRunner().invoke(app, ["mcp", "-d", str(tmp_path)])
        mock_exit.assert_called_once_with(1)

    def test_an_exit_without_a_code_reports_success(self, tmp_path):
        from typer.testing import CliRunner

        from lilbee.cli import app

        with (
            mock.patch("lilbee.mcp_server.main", side_effect=SystemExit(None)),
            mock.patch("lilbee.cli.commands.servers.exit_after_signal") as mock_exit,
        ):
            CliRunner().invoke(app, ["mcp", "-d", str(tmp_path)])
        mock_exit.assert_called_once_with(0)

    def test_a_clean_exit_stops_the_engine_before_it_returns(self, tmp_path):
        """stdin closing runs the teardown in the command, where a signal can set the status."""
        from typer.testing import CliRunner

        from lilbee.app import services as services_mod
        from lilbee.cli import app

        container = MagicMock()
        with mock.patch(
            "lilbee.mcp_server.main", side_effect=lambda: services_mod.set_services(container)
        ):
            result = CliRunner().invoke(app, ["mcp", "-d", str(tmp_path)])

        assert result.exit_code == 0
        container.provider.shutdown.assert_called_once_with()
        assert services_mod.peek_services() is None

    def test_a_signal_during_the_clean_exit_stop_sets_the_status(self, tmp_path):
        from typer.testing import CliRunner

        from lilbee.cli import app

        with (
            mock.patch("lilbee.mcp_server.main"),
            mock.patch("lilbee.cli.commands.servers.exit_status_after_stop", return_value=143),
        ):
            result = CliRunner().invoke(app, ["mcp", "-d", str(tmp_path)])
        assert result.exit_code == 143


class TestPlacementGuardConfigLock:
    def test_a_placement_write_without_its_config_lock_returns_a_plain_error(self):
        from lilbee.core.security import FileLockUnavailableError
        from lilbee.mcp_server import _placement_result

        def locked():
            raise FileLockUnavailableError("another lilbee process held the lock")

        result = _placement_result(locked)

        assert result["error"].startswith("Could not write config.toml: another lilbee process")
        assert "Nothing was changed." in result["error"]

    def test_another_os_error_still_surfaces_from_a_placement_write(self):
        from lilbee.mcp_server import _placement_result

        def denied():
            raise PermissionError("denied")

        with pytest.raises(PermissionError, match="denied"):
            _placement_result(denied)
