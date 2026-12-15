"""Tests for the framework-agnostic server handlers."""

import asyncio
import errno
import json
import logging
import threading
from dataclasses import replace
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest

import lilbee.app.services as svc_mod
from conftest import PICKS_CHAT, PICKS_EMBEDDING, PICKS_RERANK
from lilbee.app.ingest import RegisterResult
from lilbee.app.services import set_services
from lilbee.catalog.header_probe import ExpertLayout
from lilbee.core.config import cfg
from lilbee.core.config.enums import ChatMode, OcrMode
from lilbee.data.ingest import SyncResult
from lilbee.data.store import FailedPage, SearchChunk, SourceType
from lilbee.providers.base import ProviderError, ProviderErrorKind, ReasoningDelta
from lilbee.retrieval.query.searcher import RagContext, SearchReport
from lilbee.retrieval.reasoning import CapNotice, StreamToken
from lilbee.runtime.hardware import FitBudget
from lilbee.runtime.progress import OcrBackendUsed, SseErrorCode
from lilbee.server import handlers
from lilbee.server.chat_dispatch.canonical import CanonicalChatRequest, CanonicalMessage
from lilbee.server.chat_dispatch.reasoning_cap import nudged_request
from lilbee.server.handlers import (
    ingest as _ingest_h,
)
from lilbee.server.handlers import (
    rag as _rag_h,
)
from lilbee.server.handlers import (
    sse as _sse_h,
)
from lilbee.server.route_names import name_routes
from tests._held import held_kinds, hold_failed
from tests._part_stream import part_stream as _part_stream
from tests.conftest import install_fake_model

_SAMPLE_CHUNK = SearchChunk(
    source="a.pdf",
    content_type="pdf",
    chunk="text",
    distance=0.1,
    page_start=1,
    page_end=1,
    line_start=0,
    line_end=0,
    chunk_index=0,
    vector=[0.1],
)


def _budget(gib: int) -> FitBudget:
    """A host whose every card together and whose largest card are both *gib* GiB."""
    return FitBudget(fleet_bytes=gib * 1024**3, card_bytes=gib * 1024**3)


def _offload_budget() -> FitBudget:
    """An 8 GiB card with 16 GiB of room that expert offload adds."""
    return FitBudget(
        fleet_bytes=8 * 1024**3, card_bytes=8 * 1024**3, offload_headroom_bytes=16 * 1024**3
    )


def _rag_return(chunks: list[SearchChunk] | None = None):
    """Build a mock build_rag_context return value."""
    from lilbee.retrieval.query.searcher import RagContext

    results = chunks or [_SAMPLE_CHUNK]
    messages = [{"role": "system", "content": "test"}, {"role": "user", "content": "q"}]
    return RagContext(results, messages)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path):
    """Redirect config paths for all handler tests."""
    snapshot = cfg.model_copy()
    cfg.documents_dir = tmp_path / "documents"
    cfg.documents_dir.mkdir(exist_ok=True)
    cfg.data_dir = tmp_path / "data"
    cfg.data_root = tmp_path
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    yield tmp_path
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture(autouse=True)
def mock_svc():
    """Provide a mock Services container for all handler tests."""
    from tests.conftest import make_mock_services

    searcher = MagicMock()
    searcher.search_report.return_value = SearchReport([])
    searcher.ask_raw.return_value = MagicMock(answer="", sources=[])
    searcher.build_rag_context.return_value = RagContext([], [], refused=True)
    # Default to the grounded retrieval path; mode/embedder tests flip these.
    searcher.skip_retrieval.return_value = False
    searcher.search_unavailable.return_value = False
    # The library has content unless an empty-library test flips this.
    searcher.library_empty.return_value = False
    # No pre-retrieval answer (empty library, count scan) unless a test routes one.
    searcher.pre_retrieval_answer.return_value = None
    searcher.route_direct_answer.return_value = None
    services = make_mock_services(searcher=searcher)
    # chat_dispatch validates cfg.chat_model against the registry.
    chat_manifest = MagicMock()
    chat_manifest.ref = cfg.chat_model
    chat_manifest.task = "chat"
    services.registry.list_installed = MagicMock(return_value=[chat_manifest])
    svc_mod.set_services(services)
    yield services
    svc_mod.set_services(None)


class TestSseEvent:
    def test_format_string_data(self):
        result = handlers.sse_event("token", {"token": "hi"})
        assert result == 'event: token\ndata: {"token": "hi"}\n\n'

    def test_format_empty_dict(self):
        result = handlers.sse_event("done", {})
        assert result == "event: done\ndata: {}\n\n"

    def test_format_list_data(self):
        result = handlers.sse_event("sources", [{"a": 1}])
        assert result == 'event: sources\ndata: [{"a": 1}]\n\n'


class TestHealth:
    async def test_returns_status_and_version(self, mock_svc):
        mock_svc.provider.role_ready.return_value = True
        with patch("lilbee.server.handlers.get_version", return_value="1.2.3"):
            result = await handlers.health()
        assert result.status == "ok"
        assert result.version == "1.2.3"

    async def test_chat_ready_reflects_role_readiness(self, mock_svc):
        from lilbee.providers.roles import WorkerRole

        mock_svc.provider.role_ready.return_value = False
        result = await handlers.health()
        assert result.chat_ready is False
        mock_svc.provider.role_ready.assert_any_call(WorkerRole.CHAT)

        mock_svc.provider.role_ready.return_value = True
        assert (await handlers.health()).chat_ready is True

    async def test_chat_status_distinguishes_not_started_from_loading(self, mock_svc):
        """bb-v3t: a polling client must tell a fleet that never started warming
        apart from one that is loading, so a fresh box with no chat model doesn't
        look like a silent hang."""
        from lilbee.providers.warm_progress import WarmPhase, WarmProgress

        mock_svc.provider.role_ready.return_value = True
        assert (await handlers.health()).chat_status == "ready"

        mock_svc.provider.role_ready.return_value = False
        mock_svc.provider.warm_progress.return_value = None
        assert (await handlers.health()).chat_status == "not_started"

        mock_svc.provider.warm_progress.return_value = WarmProgress(phase=WarmPhase.READING_WEIGHTS)
        assert (await handlers.health()).chat_status == "loading"

        mock_svc.provider.warm_progress.return_value = WarmProgress(phase=WarmPhase.ERROR)
        assert (await handlers.health()).chat_status == "error"

    async def test_health_reports_silent_retrieval_degradations(self, mock_svc):
        """Vector-only fallback and a prefix-mismatched index both answer and look
        healthy. Health carries them so a client can say the answers are degraded."""
        from lilbee.core.health_warnings import HealthWarning, WarningCode

        mock_svc.store.health_warnings.return_value = [
            HealthWarning(
                code=WarningCode.FTS_UNAVAILABLE, message="keyword search is down", remedy="rebuild"
            )
        ]
        result = await handlers.health()
        assert [w.code for w in result.warnings] == [WarningCode.FTS_UNAVAILABLE]
        assert result.warnings[0].remedy == "rebuild"

    async def test_health_names_the_sync_route_beside_a_rebuild_remedy(self, mock_svc):
        from lilbee.core.health_warnings import HealthWarning, WarningCode

        mock_svc.store.health_warnings.return_value = [
            HealthWarning(
                code=WarningCode.FTS_UNAVAILABLE,
                message="keyword search is down",
                remedy="Run `lilbee rebuild` to rebuild the search index.",
            )
        ]
        remedy = (await handlers.health()).warnings[0].remedy
        assert remedy is not None
        assert "Over HTTP, call POST /api/sync, with force_rebuild true in place of" in remedy

    async def test_health_reports_no_warnings_on_a_clean_store(self, mock_svc):
        mock_svc.store.health_warnings.return_value = []
        assert (await handlers.health()).warnings == []

    async def test_health_reports_embed_engine_and_ready_for_the_embed_role(
        self, mock_svc, monkeypatch
    ):
        from types import SimpleNamespace

        from lilbee.providers.roles import WorkerRole
        from lilbee.server.models import HealthResponse

        monkeypatch.setattr(
            "lilbee.app.status.role_serving",
            lambda role, model: SimpleNamespace(engine=f"engine-{role.value}", version="1"),
        )
        monkeypatch.setattr(cfg, "chat_model", "owner/chat-GGUF/chat.Q4_K_M.gguf")
        monkeypatch.setattr(cfg, "embedding_model", "owner/embed-GGUF/embed.Q8_0.gguf")
        mock_svc.provider.role_ready.side_effect = lambda role: role is WorkerRole.EMBED
        warm = await handlers.health()
        assert (warm.embed_engine, warm.embed_ready, warm.chat_ready) == (
            "engine-embed",
            True,
            False,
        )
        mock_svc.provider.role_ready.side_effect = lambda role: role is WorkerRole.CHAT
        cold = await handlers.health()
        assert (cold.embed_ready, cold.chat_ready) == (False, True)
        monkeypatch.setattr(cfg, "embedding_model", "")
        assert (await handlers.health()).embed_engine is None
        assert {"embed_engine", "embed_ready"} <= set(
            HealthResponse.model_json_schema()["properties"]
        )

    async def test_health_warns_when_outside_edit_needs_rebuild(self, mock_svc):
        from lilbee.core.health_warnings import WarningCode

        mock_svc.store.is_open = True
        mock_svc.store.health_warnings.return_value = []
        with patch("lilbee.app.services.chunk_drift_in_store", return_value=["chunk_size"]):
            warnings = (await handlers.health()).warnings
        assert [w.code for w in warnings] == [WarningCode.INDEX_SETTINGS_DRIFT]
        assert "chunk_size" in warnings[0].message
        assert "`lilbee rebuild`" in (warnings[0].remedy or "")

    async def test_health_has_no_rebuild_warning_when_nothing_drifted(self, mock_svc):
        mock_svc.store.is_open = True
        mock_svc.store.health_warnings.return_value = []
        with patch("lilbee.app.services.chunk_drift_in_store", return_value=[]):
            assert (await handlers.health()).warnings == []

    async def test_health_has_no_rebuild_warning_for_an_inert_setting(self, mock_svc):
        from lilbee.app.settings import inert_reindex_keys

        inert = sorted(inert_reindex_keys())
        assert inert, "the default config has an inert reindex key"
        mock_svc.store.is_open = True
        mock_svc.store.health_warnings.return_value = []
        with patch("lilbee.app.services.chunk_drift_in_store", return_value=[inert[0]]):
            assert (await handlers.health()).warnings == []

    async def test_health_does_not_ask_a_closed_library_for_drift(self, mock_svc):
        mock_svc.store.is_open = False
        mock_svc.store.health_warnings.return_value = []
        with patch("lilbee.app.services.chunk_drift_in_store") as drift:
            assert (await handlers.health()).warnings == []
        drift.assert_not_called()

    async def test_health_carries_the_embed_cap_and_the_engine_warnings(self, mock_svc):
        """Health reports the cap the chunker bounds to and the engine's warnings
        beside the store's."""
        from lilbee.core.health_warnings import HealthWarning, WarningCode

        mock_svc.store.health_warnings.return_value = [
            HealthWarning(code=WarningCode.FTS_UNAVAILABLE, message="keyword search is down")
        ]
        mock_svc.provider.embed_token_cap.return_value = 504
        mock_svc.provider.health_warnings.return_value = [
            HealthWarning(code=WarningCode.PLACEMENT_DIVERGED, message="off plan")
        ]
        result = await handlers.health()
        assert result.embed_token_cap == 504
        assert [w.code for w in result.warnings] == [
            WarningCode.FTS_UNAVAILABLE,
            WarningCode.PLACEMENT_DIVERGED,
        ]

    async def test_chat_status_is_not_started_when_a_finished_warm_is_stale(self, mock_svc):
        """An engine that loaded and was then swapped out must not read as loading.

        The tracker keeps its terminal READY snapshot after an idle eviction, so
        classifying on 'not ERROR' reported loading forever for an engine that was
        down and would only come back on the next request.
        """
        from lilbee.providers.warm_progress import WarmPhase, WarmProgress

        mock_svc.provider.role_ready.return_value = False
        mock_svc.provider.warm_progress.return_value = WarmProgress(phase=WarmPhase.READY)
        result = await handlers.health()
        assert result.chat_status == "not_started"
        assert result.chat_error is None

    async def test_chat_status_loading_covers_every_in_flight_phase(self, mock_svc):
        from lilbee.providers.warm_progress import WarmPhase, WarmProgress

        mock_svc.provider.role_ready.return_value = False
        for phase in (WarmPhase.STARTING, WarmPhase.READING_WEIGHTS, WarmPhase.LOADING_ENGINE):
            mock_svc.provider.warm_progress.return_value = WarmProgress(phase=phase)
            assert (await handlers.health()).chat_status == "loading"

    async def test_chat_error_carries_the_warm_failure_reason(self, mock_svc):
        """A failed warm (e.g. a wedged GPU probe) names its cause in health, so a
        polling client reports why instead of retrying forever (bb-0yf0)."""
        from lilbee.providers.warm_progress import WarmPhase, WarmProgress

        mock_svc.provider.role_ready.return_value = False
        mock_svc.provider.warm_progress.return_value = WarmProgress(
            phase=WarmPhase.ERROR, error="The GPU device probe did not respond within 60s"
        )
        result = await handlers.health()
        assert result.chat_status == "error"
        assert result.chat_error == "The GPU device probe did not respond within 60s"

    async def test_chat_error_names_the_route_beside_a_command(self, mock_svc):
        from lilbee.providers.warm_progress import WarmPhase, WarmProgress

        reason = "The engine is missing. Run 'lilbee engine list' to see the builds."
        mock_svc.provider.role_ready.return_value = False
        mock_svc.provider.warm_progress.return_value = WarmProgress(
            phase=WarmPhase.ERROR, error=reason
        )
        result = await handlers.health()
        assert result.chat_error == name_routes(reason)
        assert "GET /api/engines" in result.chat_error

    async def test_chat_error_with_no_reason_stays_empty(self, mock_svc):
        from lilbee.providers.warm_progress import WarmPhase, WarmProgress

        mock_svc.provider.role_ready.return_value = False
        mock_svc.provider.warm_progress.return_value = WarmProgress(phase=WarmPhase.ERROR)
        assert (await handlers.health()).chat_error is None

    async def test_chat_error_absent_outside_the_error_state(self, mock_svc):
        mock_svc.provider.role_ready.return_value = True
        assert (await handlers.health()).chat_error is None

    async def test_chat_shape_carries_served_ctx_and_slots(self, mock_svc):
        """Health reports the granted shape (slots x window) so a script can
        check what the engine actually serves, not what config asked for."""
        mock_svc.provider.role_ready.return_value = True
        mock_svc.provider.served_chat_ctx.return_value = 41472
        mock_svc.provider.served_chat_slots.return_value = 1
        result = await handlers.health()
        assert result.chat_ctx == 41472
        assert result.chat_slots == 1

    async def test_health_carries_why_the_chat_window_is_lowered(self, mock_svc):
        mock_svc.provider.role_ready.return_value = True
        from lilbee.providers.fleet.launch import CtxLimit, CtxStep

        steps = (CtxStep(CtxLimit.TRAINED_WINDOW, 32768), CtxStep(CtxLimit.LOAD_RETRY, 1))
        mock_svc.provider.served_chat_ctx_steps.return_value = steps
        result = await handlers.health()
        assert result.chat_ctx_steps == list(steps)
        assert result.chat_ctx_reason is not None
        assert "32768" in result.chat_ctx_reason

    async def test_health_emits_each_step_code_as_the_client_reads_it(self, mock_svc):
        mock_svc.provider.role_ready.return_value = True
        from lilbee.providers.fleet.launch import CtxLimit, CtxStep

        mock_svc.provider.served_chat_ctx_steps.return_value = (
            CtxStep(CtxLimit.TRAINED_WINDOW, 32768),
            CtxStep(CtxLimit.CEILING, 16384),
            CtxStep(CtxLimit.LOAD_RETRY, 2),
        )
        body = (await handlers.health()).model_dump(mode="json")
        assert body["chat_ctx_steps"] == [
            {"limit": "trained_window", "value": 32768},
            {"limit": "num_ctx_max", "value": 16384},
            {"limit": "load_retry", "value": 2},
        ]

    async def test_health_names_no_step_when_the_window_is_not_lowered(self, mock_svc):
        mock_svc.provider.role_ready.return_value = True
        result = await handlers.health()
        assert (result.chat_ctx_steps, result.chat_ctx_reason) == ([], None)

    async def test_chat_slots_absent_before_the_engine_is_up(self, mock_svc):
        mock_svc.provider.role_ready.return_value = False
        mock_svc.provider.warm_progress.return_value = None
        mock_svc.provider.served_chat_slots.return_value = None
        assert (await handlers.health()).chat_slots is None

    async def test_chat_prefill_progress_reported_while_prefilling(self, mock_svc):
        """A long first-turn prefill is visible on health, so a polling user can
        tell a working engine from a hung one."""
        mock_svc.provider.role_ready.return_value = True
        mock_svc.provider.chat_prefill_progress.return_value = (12000, 32768)
        result = await handlers.health()
        assert result.chat_prefill_processed == 12000
        assert result.chat_prefill_total == 32768

    async def test_chat_prefill_absent_when_nothing_is_prefilling(self, mock_svc):
        mock_svc.provider.role_ready.return_value = True
        mock_svc.provider.chat_prefill_progress.return_value = None
        result = await handlers.health()
        assert result.chat_prefill_processed is None
        assert result.chat_prefill_total is None


def _parse_warm_events(chunks: list[str]) -> list[dict]:
    """Pull the JSON payloads off ``warm`` SSE chunks, ignoring the [DONE] tail."""
    import json

    events = []
    for chunk in chunks:
        for line in chunk.splitlines():
            if line.startswith("data:"):
                payload = line[len("data:") :].strip()
                if not payload:
                    continue
                data = json.loads(payload)
                if "phase" in data:  # skip the terminal done event ({})
                    events.append(data)
    return events


class TestWarmStream:
    async def test_idle_engine_emits_single_ready(self, mock_svc):
        from lilbee.providers.warm_progress import WarmPhase

        mock_svc.provider.warm_progress.return_value = None
        mock_svc.provider.role_ready.return_value = True
        chunks = [chunk async for chunk in handlers.warm_stream()]
        events = _parse_warm_events(chunks)
        assert [e["phase"] for e in events] == [WarmPhase.READY]
        assert "event: done" in chunks[-1]

    async def test_streams_until_ready(self, mock_svc):
        from lilbee.providers.warm_progress import WarmPhase, WarmProgress

        reading = WarmProgress(phase=WarmPhase.READING_WEIGHTS, bytes_done=1, bytes_total=2)
        mock_svc.provider.warm_progress.side_effect = [reading, None]
        mock_svc.provider.role_ready.side_effect = [False, True]
        with patch("lilbee.server.handlers._WARM_POLL_INTERVAL_S", 0):
            chunks = [chunk async for chunk in handlers.warm_stream()]
        phases = [e["phase"] for e in _parse_warm_events(chunks)]
        assert phases == [WarmPhase.READING_WEIGHTS, WarmPhase.READY]

    async def test_stops_on_error_phase(self, mock_svc):
        from lilbee.providers.warm_progress import WarmPhase, WarmProgress

        mock_svc.provider.warm_progress.return_value = WarmProgress(
            phase=WarmPhase.ERROR, error="no vram"
        )
        mock_svc.provider.role_ready.return_value = False
        chunks = [chunk async for chunk in handlers.warm_stream()]
        events = _parse_warm_events(chunks)
        assert events[-1]["phase"] == WarmPhase.ERROR
        assert events[-1]["error"] == "no vram"

    async def test_emits_starting_then_exits_on_deadline(self, mock_svc):
        # Nothing loading and the engine not yet ready: emit STARTING placeholders
        # and end the stream when the budget elapses (the caller proceeds anyway).
        # The clock is driven by hand so the loop runs a fixed number of iterations
        # instead of busy-looping against a wall-clock deadline.
        from lilbee.providers.warm_progress import WarmPhase

        mock_svc.provider.warm_progress.return_value = None
        mock_svc.provider.role_ready.return_value = False
        # Drive the clock by hand: the first two reads are inside the budget (the
        # deadline calc plus one loop check), then it jumps past the deadline so
        # the loop exits. Counter-based so extra monotonic() calls (asyncio) don't
        # break it; one STARTING placeholder is emitted before the deadline.
        calls = {"n": 0}

        def _fake_monotonic() -> float:
            calls["n"] += 1
            return 0.0 if calls["n"] <= 2 else 99.0

        with (
            patch("lilbee.server.handlers._WARM_POLL_INTERVAL_S", 0),
            patch("lilbee.server.handlers._WARM_STREAM_TIMEOUT_S", 5.0),
            patch("lilbee.server.handlers.time.monotonic", _fake_monotonic),
        ):
            chunks = [chunk async for chunk in handlers.warm_stream()]
        events = _parse_warm_events(chunks)
        assert events  # at least one STARTING placeholder before the deadline
        assert all(e["phase"] == WarmPhase.STARTING for e in events)
        assert "event: done" in chunks[-1]

    async def test_stale_ready_does_not_short_circuit_stream(self, mock_svc):
        """a stale READY snapshot after eviction must not end the
        warm stream at once while the role is unloaded."""
        from lilbee.providers.warm_progress import WarmPhase, WarmProgress

        # Before the fix, a single READY snapshot ended the stream on the
        # first poll; the done event followed immediately. After the fix the
        # stream keeps polling because the role is not actually loaded.
        mock_svc.provider.warm_progress.return_value = WarmProgress(phase=WarmPhase.READY)
        mock_svc.provider.role_ready.return_value = False
        calls = {"n": 0}

        def _fake_monotonic() -> float:
            calls["n"] += 1
            return 0.0 if calls["n"] <= 4 else 99.0

        with (
            patch("lilbee.server.handlers._WARM_POLL_INTERVAL_S", 0),
            patch("lilbee.server.handlers._WARM_STREAM_TIMEOUT_S", 5.0),
            patch("lilbee.server.handlers.time.monotonic", _fake_monotonic),
        ):
            chunks = [chunk async for chunk in handlers.warm_stream()]
        events = _parse_warm_events(chunks)
        warm_count = sum(1 for e in events if e["phase"] == WarmPhase.READY)
        assert warm_count > 1, "stale READY must not end the stream at once"


class TestWarmStreamAfterSwap:
    """The warm stream and /api/health read one readiness answer across a swap."""

    @staticmethod
    def _routing_with_stale_local_error():
        from lilbee.providers.routing_provider import RoutingProvider
        from lilbee.providers.warm_progress import WarmPhase, WarmProgress

        routing = RoutingProvider()
        local = MagicMock()
        local.warm_progress.return_value = WarmProgress(
            phase=WarmPhase.ERROR, error="chat model Qwen3 4B is not installed"
        )
        local.role_ready.return_value = False
        local.reload_notice.return_value = None
        local.served_chat_ctx_steps.return_value = ()
        routing._local = local
        return routing

    async def test_local_to_remote_chat_swap_reports_ready(self, mock_svc):
        from lilbee.providers.roles import WorkerRole
        from lilbee.providers.warm_progress import WarmPhase

        routing = self._routing_with_stale_local_error()
        set_services(replace(mock_svc, provider=routing))
        with patch.object(cfg, "chat_model", "openai/gpt-4o"):
            health = await handlers.health()
            chunks = [chunk async for chunk in handlers.warm_stream()]
            assert routing.role_ready(WorkerRole.CHAT) is True
        events = _parse_warm_events(chunks)
        assert health.chat_status == "ready"
        assert [e["phase"] for e in events] == [WarmPhase.READY]
        assert events[-1]["error"] is None

    async def test_remote_to_local_chat_swap_reports_local_error(self, mock_svc):
        from lilbee.providers.warm_progress import WarmPhase

        routing = self._routing_with_stale_local_error()
        set_services(replace(mock_svc, provider=routing))
        with patch.object(cfg, "chat_model", "Qwen/Qwen3-4B-GGUF/qwen3-4b-q4_k_m.gguf"):
            health = await handlers.health()
            chunks = [chunk async for chunk in handlers.warm_stream()]
        events = _parse_warm_events(chunks)
        assert health.chat_status == "error"
        assert [e["phase"] for e in events] == [WarmPhase.ERROR]
        assert events[-1]["error"] == "chat model Qwen3 4B is not installed"


class TestStatus:
    async def test_returns_config_and_sources(self):
        from lilbee.app.status import StatusConfig, StatusResult

        mock_status = StatusResult(
            document_count=0,
            config=StatusConfig(
                documents_dir="docs",
                data_dir="data",
                chat_model="test:latest",
                embedding_model="embed:latest",
            ),
            sources=[],
            total_chunks=0,
        )
        with patch("lilbee.server.handlers.gather_status", return_value=mock_status):
            result = await handlers.status()
        assert result.sources == []
        assert result.total_chunks == 0
        assert result.index is None

    async def test_status_carries_the_index_section(self):
        """The embedder that built the index must reach the HTTP surface, or a
        client cannot tell a stale index from the configured model."""
        from lilbee.app.status import IndexStatus, StatusConfig, StatusResult

        mock_status = StatusResult(
            document_count=1,
            config=StatusConfig(
                documents_dir="docs",
                data_dir="data",
                chat_model="test:latest",
                embedding_model="new:latest",
            ),
            sources=[],
            total_chunks=3,
            index=IndexStatus(embedding_model="old:latest", embedding_dim=768),
        )
        with patch("lilbee.server.handlers.gather_status", return_value=mock_status):
            result = await handlers.status()
        assert result.index is not None
        assert result.index.embedding_model == "old:latest"
        assert result.index.embedding_dim == 768

    async def test_status_carries_entities_section(self):
        """The entity section must survive the StatusResponse mapping; a
        missing field there silently drops it from the HTTP surface."""
        from lilbee.app.status import EntityStatus, StatusConfig, StatusResult

        mock_status = StatusResult(
            document_count=0,
            config=StatusConfig(
                documents_dir="docs",
                data_dir="data",
                chat_model="test:latest",
                embedding_model="embed:latest",
            ),
            sources=[],
            total_chunks=0,
            entities=EntityStatus(types=["part_number"], rows=3),
        )
        with patch("lilbee.server.handlers.gather_status", return_value=mock_status):
            result = await handlers.status()
        assert result.entities is not None
        assert result.entities.types == ["part_number"]
        assert result.entities.rows == 3

    async def test_status_carries_the_skipped_sources(self):
        """The held-out list must survive the StatusResponse mapping; a missing
        field there drops it from the HTTP surface without any error."""
        from lilbee.app.status import StatusConfig, StatusResult
        from lilbee.data.types import SkippedSource

        mock_status = StatusResult(
            document_count=0,
            config=StatusConfig(
                documents_dir="docs",
                data_dir="data",
                chat_model="test:latest",
                embedding_model="embed:latest",
            ),
            sources=[],
            total_chunks=0,
            skipped=[SkippedSource(filename="scan.pdf", reason="OCR timed out after 300s")],
            skipped_total=7,
        )
        with patch("lilbee.server.handlers.gather_status", return_value=mock_status):
            result = await handlers.status()
        assert [(s.filename, s.reason) for s in result.skipped] == [
            ("scan.pdf", "OCR timed out after 300s")
        ]
        assert result.skipped_total == 7

    async def test_status_carries_the_ocr_engine_note(self):
        """The OCR engine note must survive the StatusResponse mapping to reach HTTP clients."""
        from lilbee.app.status import StatusConfig, StatusResult

        note = "read by Tesseract (eng)"
        noted = StatusResult(
            document_count=0,
            config=StatusConfig(
                documents_dir="docs",
                data_dir="data",
                chat_model="test:latest",
                embedding_model="embed:latest",
            ),
            sources=[],
            total_chunks=0,
            ocr_note=note,
        )
        with patch("lilbee.server.handlers.gather_status", return_value=noted):
            result = await handlers.status()
        assert result.ocr_note == note

    async def test_status_with_ocr_off_and_a_vision_model_says_pages_are_skipped(self):
        cfg.vision_model = _VISION_REF
        cfg.ocr = OcrMode.OFF
        payload = (await handlers.status()).model_dump()
        assert payload["ocr_note"] == "skipped (ocr = off)"
        assert payload["config"]["ocr"] == "off"

    async def test_exposes_all_four_model_roles(self):
        """/api/status config payload surfaces vision and reranker slots."""
        cfg.vision_model = ""
        cfg.reranker_model = ""
        result = await handlers.status()
        assert hasattr(result.config, "vision_model")
        assert hasattr(result.config, "reranker_model")
        assert result.config.vision_model == ""
        assert result.config.reranker_model == ""


class TestSearch:
    async def test_returns_grouped_results(self, mock_svc):
        chunk = SearchChunk(
            source="doc.pdf",
            content_type="pdf",
            chunk="hello",
            distance=0.2,
            page_start=1,
            page_end=1,
            line_start=0,
            line_end=0,
            chunk_index=0,
            vector=[0.1],
        )
        mock_svc.searcher.search_report.return_value = SearchReport([chunk])
        result = (await handlers.search("test", top_k=3)).documents
        assert len(result) == 1
        assert result[0].source == "doc.pdf"
        mock_svc.searcher.search_report.assert_called_once_with("test", top_k=3, chunk_type=None)

    async def test_empty_results(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport([])
        result = await handlers.search("nothing")
        assert result.documents == []
        assert result.warnings == ()

    async def test_empty_query_raises(self):
        with pytest.raises(ValueError, match="query must not be empty"):
            await handlers.search("")

    async def test_whitespace_query_raises(self):
        with pytest.raises(ValueError, match="query must not be empty"):
            await handlers.search("   ")

    async def test_chunk_type_passed_to_searcher(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport([])
        await handlers.search("test", chunk_type="wiki")
        mock_svc.searcher.search_report.assert_called_once_with(
            "test", top_k=cfg.top_k, chunk_type="wiki"
        )

    async def test_chunk_type_defaults_to_none(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport([])
        await handlers.search("test")
        mock_svc.searcher.search_report.assert_called_once_with(
            "test", top_k=cfg.top_k, chunk_type=None
        )

    async def test_omitted_top_k_uses_configured_value(self, mock_svc):
        """Omitting top_k resolves to cfg.top_k read at call time, not a hardcoded default."""
        mock_svc.searcher.search_report.return_value = SearchReport([])
        cfg.top_k = 7
        await handlers.search("test")
        mock_svc.searcher.search_report.assert_called_once_with("test", top_k=7, chunk_type=None)

    async def test_explicit_top_k_wins_over_configured_value(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport([])
        cfg.top_k = 7
        await handlers.search("test", top_k=3)
        mock_svc.searcher.search_report.assert_called_once_with("test", top_k=3, chunk_type=None)


class TestAsk:
    async def test_returns_answer_and_sources(self, mock_svc):
        from lilbee.retrieval.query import AskResult

        chunk = SearchChunk(
            source="doc.pdf",
            content_type="pdf",
            page_start=1,
            page_end=1,
            line_start=0,
            line_end=0,
            chunk="c",
            chunk_index=0,
            distance=0.1,
            rerank_score=0.8,
            vector=[0.1],
        )
        mock_svc.searcher.ask_raw.return_value = AskResult(
            answer="42 [1]", sources=[chunk], cited_sources=[chunk]
        )
        result = await handlers.ask("what?")
        assert result.answer == "42 [1]"
        assert len(result.sources) == 1
        assert result.sources[0].distance == 0.1
        assert result.sources[0].rerank_score == 0.8
        # bb-ky3: the HTTP response mirrors the cited subset too.
        assert [s.source for s in result.cited_sources] == ["doc.pdf"]

    async def test_no_sources(self, mock_svc):
        from lilbee.retrieval.query import AskResult

        mock_svc.searcher.ask_raw.return_value = AskResult(answer="No docs found.", sources=[])
        result = await handlers.ask("what?")
        assert result.answer == "No docs found."
        assert result.sources == []

    async def test_memory_source_carries_its_id(self, mock_svc):
        from lilbee.retrieval.query import AskResult

        memory = _SAMPLE_CHUNK.model_copy(
            update={
                "source": "memory:m1",
                "content_type": "memory",
                "chunk": "the user prefers terse answers",
                "page_start": 0,
                "page_end": 0,
                "chunk_index": 0,
                "memory_id": "m1",
            }
        )
        mock_svc.searcher.ask_raw.return_value = AskResult(answer="Done.", sources=[memory])
        result = await handlers.ask("what?")
        assert [s.source for s in result.sources] == ["memory:m1"]
        assert result.sources[0].memory_id == "m1"

    async def test_rewritten_retrieval_query_reaches_the_response(self, mock_svc):
        """A follow-up rewritten for retrieval is visible, so a client can show
        the query the answer was actually grounded in."""
        from lilbee.retrieval.query import AskResult

        mock_svc.searcher.ask_raw.return_value = AskResult(
            answer="42 [1]", sources=[], retrieval_query="what did the lighthouse keeper record"
        )
        result = await handlers.ask("and what did he record?")
        assert result.retrieval_query == "what did the lighthouse keeper record"

    async def test_unrewritten_question_carries_no_retrieval_query(self, mock_svc):
        from lilbee.retrieval.query import AskResult

        mock_svc.searcher.ask_raw.return_value = AskResult(answer="42", sources=[])
        result = await handlers.ask("what?")
        assert result.retrieval_query is None

    async def test_dropped_sources_reach_the_response(self, mock_svc):
        """A budget-trimmed turn reports what it shed, vectors stripped like
        every other chunk crossing the wire."""
        from lilbee.retrieval.query import AskResult

        shed = _SAMPLE_CHUNK.model_copy(update={"source": "shed.pdf"})
        mock_svc.searcher.ask_raw.return_value = AskResult(
            answer="42 [1]", sources=[_SAMPLE_CHUNK], dropped_sources=[shed]
        )
        result = await handlers.ask("what?")
        assert [s.source for s in result.dropped_sources] == ["shed.pdf"]
        assert "vector" not in result.dropped_sources[0].model_dump()

    async def test_empty_question_raises(self):
        with pytest.raises(ValueError, match="question must not be empty"):
            await handlers.ask("")

    async def test_whitespace_question_raises(self):
        with pytest.raises(ValueError, match="question must not be empty"):
            await handlers.ask("   ")

    async def test_forwards_chunk_type_to_searcher(self, mock_svc):
        from lilbee.retrieval.query import AskResult

        mock_svc.searcher.ask_raw.return_value = AskResult(answer="a", sources=[])
        await handlers.ask("q", chunk_type="wiki")
        assert mock_svc.searcher.ask_raw.call_args.kwargs.get("chunk_type") == "wiki"

    async def test_generation_runs_off_the_event_loop(self, mock_svc):
        """ask_raw blocks for the whole generation; it must run in a worker thread."""
        import threading

        from lilbee.retrieval.query import AskResult

        loop_thread = threading.current_thread()
        seen_threads: list[threading.Thread] = []

        def _slow_ask(*args, **kwargs):
            seen_threads.append(threading.current_thread())
            return AskResult(answer="ok", sources=[])

        mock_svc.searcher.ask_raw.side_effect = _slow_ask
        result = await handlers.ask("q")
        assert result.answer == "ok"
        assert seen_threads and seen_threads[0] is not loop_thread


class TestAskStream:
    async def test_no_results_yields_error(self, mock_svc):
        mock_svc.searcher.build_rag_context.return_value = RagContext([], [], refused=True)
        events = [e async for e in handlers.ask_stream("test")]
        non_empty = [e for e in events if e]
        assert len(non_empty) == 1
        parsed = json.loads(non_empty[0].split("data: ")[1].strip())
        assert "No relevant documents found" in parsed["message"]

    async def test_direct_answer_streams_before_retrieval(self, mock_svc):
        """Count questions stream the exact-scan answer, mirroring
        Searcher.ask_stream, instead of hedging through top-k RAG."""
        mock_svc.searcher.pre_retrieval_answer.return_value = "Exact scan: 3 documents."
        events = [e async for e in handlers.ask_stream("how many documents mention x?")]
        non_empty = [e for e in events if e]
        token_event = next(e for e in non_empty if e.startswith("event: token"))
        assert "Exact scan: 3 documents." in token_event
        assert any(e.startswith("event: done") for e in non_empty)
        mock_svc.searcher.build_rag_context.assert_not_called()

    async def test_yields_token_sources_done(self, mock_svc):
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        mock_svc.provider.chat.return_value = iter(["answer"])
        events = [e async for e in handlers.ask_stream("question")]

        non_empty = [e for e in events if e]
        event_types = [e.split("\n")[0].replace("event: ", "") for e in non_empty]
        assert "token" in event_types
        assert "sources" in event_types
        assert "done" in event_types

    async def test_emits_warming_event_when_chat_cold(self, mock_svc):
        # A cold chat server yields an early "warming" event so the client shows
        # a starting state instead of an apparently-dead stream.
        mock_svc.provider.role_ready.return_value = False
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        mock_svc.provider.chat.return_value = iter(["answer"])
        events = [e async for e in handlers.ask_stream("question")]
        event_types = [e.split("\n")[0].replace("event: ", "") for e in events if e]
        assert event_types[0] == "warming"

    async def test_no_warming_event_when_chat_ready(self, mock_svc):
        mock_svc.provider.role_ready.return_value = True
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        mock_svc.provider.chat.return_value = iter(["answer"])
        events = [e async for e in handlers.ask_stream("question")]
        event_types = [e.split("\n")[0].replace("event: ", "") for e in events if e]
        assert "warming" not in event_types

    async def test_forwards_chunk_type_to_build_rag_context(self, mock_svc):
        mock_svc.searcher.build_rag_context.return_value = RagContext([], [], refused=True)
        async for _ in handlers.ask_stream("q", chunk_type="wiki"):
            pass
        assert mock_svc.searcher.build_rag_context.call_args.kwargs.get("chunk_type") == "wiki"

    async def test_empty_library_streams_add_content_guidance(self, mock_svc):
        """With nothing indexed, the ask stream points the user at adding content
        as a normal answer token (not an SSE error), and never builds RAG context,
        so every ask surface surfaces the empty library the same way."""
        from lilbee.retrieval.query.searcher import EMPTY_LIBRARY

        mock_svc.searcher.pre_retrieval_answer.return_value = EMPTY_LIBRARY
        events = [e async for e in handlers.ask_stream("say hello")]
        mock_svc.searcher.build_rag_context.assert_not_called()
        non_empty = [e for e in events if e]
        event_types = [e.split("\n")[0].replace("event: ", "") for e in non_empty]
        assert "error" not in event_types
        assert event_types[-1] == "done"
        token_event = next(e for e in non_empty if e.startswith("event: token"))
        assert json.loads(token_event.split("data: ")[1].strip())["token"] == EMPTY_LIBRARY

    async def test_search_mode_no_embedder_refuses(self, mock_svc):
        """Search mode with no embedder refuses by streaming the refusal as a normal
        answer token (not an SSE error), mirroring Searcher.ask_stream so the
        streaming, one-shot, and CLI ask paths surface it identically."""
        from lilbee.retrieval.query.searcher import SEARCH_NEEDS_EMBEDDER

        mock_svc.searcher.search_unavailable.return_value = True
        events = [e async for e in handlers.ask_stream("q")]
        mock_svc.searcher.build_rag_context.assert_not_called()
        non_empty = [e for e in events if e]
        event_types = [e.split("\n")[0].replace("event: ", "") for e in non_empty]
        assert "error" not in event_types
        assert event_types[-1] == "done"
        token_event = next(e for e in non_empty if e.startswith("event: token"))
        assert json.loads(token_event.split("data: ")[1].strip())["token"] == SEARCH_NEEDS_EMBEDDER

    async def test_rewritten_query_is_announced_before_the_answer(self, mock_svc):
        """The rewrite reaches the client ahead of any token, so a UI can show
        what was searched while the answer streams."""
        cited = _SAMPLE_CHUNK.model_copy(update={"source": "real.md", "chunk_index": 0})
        mock_svc.searcher.build_rag_context.return_value = RagContext(
            [cited], [], retrieval_query="what did the lighthouse keeper record"
        )
        mock_svc.provider.chat.return_value = iter(["answer [1]"])
        events = [e async for e in handlers.ask_stream("and what did he record?")]
        names = [e.split("\n")[0].replace("event: ", "") for e in events if e]
        assert names.index("retrieval_query") < names.index("token")
        frame = next(e for e in events if e and e.startswith("event: retrieval_query"))
        payload = json.loads(frame.split("data: ")[1].strip())
        assert payload == {"query": "what did the lighthouse keeper record"}

    async def test_no_rewrite_emits_no_retrieval_query_event(self, mock_svc):
        cited = _SAMPLE_CHUNK.model_copy(update={"source": "real.md", "chunk_index": 0})
        mock_svc.searcher.build_rag_context.return_value = RagContext([cited], [])
        mock_svc.provider.chat.return_value = iter(["answer [1]"])
        events = [e async for e in handlers.ask_stream("question")]
        assert not any(e.startswith("event: retrieval_query") for e in events if e)

    async def test_sources_event_falls_back_to_full_set_when_uncited(self, mock_svc):
        """When the answer carries no inline citations, SOURCES emits the full
        retrieved set, mirroring Searcher.ask_stream's ``used if used else results``."""
        a = _SAMPLE_CHUNK.model_copy(update={"source": "a.md", "chunk_index": 0})
        b = _SAMPLE_CHUNK.model_copy(update={"source": "b.md", "chunk_index": 1})
        mock_svc.searcher.build_rag_context.return_value = RagContext([a, b], [])
        mock_svc.provider.chat.return_value = iter(["an answer with no citation markers"])
        events = [e async for e in handlers.ask_stream("question")]
        sources_event = next(e for e in events if e and e.startswith("event: sources"))
        payload = json.loads(sources_event.split("data: ")[1].strip())
        assert [s["source"] for s in payload] == ["a.md", "b.md"]

    async def test_chat_mode_streams_ungrounded(self, mock_svc):
        """In chat mode (embedder present) ask_stream answers ungrounded via
        direct_messages, mirroring ask_raw, instead of grounding."""
        mock_svc.searcher.skip_retrieval.return_value = True
        mock_svc.searcher.direct_messages.return_value = [{"role": "user", "content": "q"}]
        mock_svc.provider.chat.return_value = iter(["answer"])
        events = [e async for e in handlers.ask_stream("q")]
        mock_svc.searcher.build_rag_context.assert_not_called()
        mock_svc.searcher.direct_messages.assert_called_once()
        event_types = [e.split("\n")[0].replace("event: ", "") for e in events if e]
        assert "token" in event_types
        assert "done" in event_types

    async def test_sources_event_carries_cited_subset(self, mock_svc):
        """The SOURCES event emits the cited subset (what the answer referenced),
        matching the non-stream cited_sources contract, not the full retrieved list."""
        cited = _SAMPLE_CHUNK.model_copy(update={"source": "cited.md", "chunk_index": 0})
        other = _SAMPLE_CHUNK.model_copy(update={"source": "other.md", "chunk_index": 1})
        mock_svc.searcher.build_rag_context.return_value = RagContext([cited, other], [])
        mock_svc.provider.chat.return_value = iter(["see [1] for details"])
        events = [e async for e in handlers.ask_stream("question")]
        sources_event = next(e for e in events if e and e.startswith("event: sources"))
        payload = json.loads(sources_event.split("data: ")[1].strip())
        assert [s["source"] for s in payload] == ["cited.md"]

    async def test_sources_event_keeps_memories_alongside_cited_subset(self, mock_svc):
        """Recalled memories were in the prompt whether the answer cited a
        document or not, so SOURCES unions them onto the cited subset."""
        cited = _SAMPLE_CHUNK.model_copy(update={"source": "cited.md", "chunk_index": 0})
        other = _SAMPLE_CHUNK.model_copy(update={"source": "other.md", "chunk_index": 1})
        memory = _SAMPLE_CHUNK.model_copy(
            update={
                "source": "memory:m1",
                "content_type": "memory",
                "chunk": "the user prefers terse answers",
                "page_start": 0,
                "page_end": 0,
                "chunk_index": 0,
                "memory_id": "m1",
            }
        )
        mock_svc.searcher.build_rag_context.return_value = RagContext([cited, other, memory], [])
        mock_svc.provider.chat.return_value = iter(["see [1] for details"])
        events = [e async for e in handlers.ask_stream("question")]
        sources_event = next(e for e in events if e and e.startswith("event: sources"))
        payload = json.loads(sources_event.split("data: ")[1].strip())
        assert [s["source"] for s in payload] == ["cited.md", "memory:m1"]
        assert payload[1]["memory_id"] == "m1"
        assert "memory_id" not in payload[0]

    async def test_model_sources_block_suppressed_in_grounded_stream(self, mock_svc):
        """A model that appends its own Sources block must not double up with the
        authoritative SOURCES event: no token frame carries the model's list."""
        cited = _SAMPLE_CHUNK.model_copy(update={"source": "real.md", "chunk_index": 0})
        mock_svc.searcher.build_rag_context.return_value = RagContext([cited], [])
        mock_svc.provider.chat.return_value = iter(
            ["Grounded answer [1].", "\n\nSources:\n- invented.md"]
        )
        events = [e async for e in handlers.ask_stream("question")]
        token_text = "".join(
            json.loads(e.split("data: ")[1].strip())["token"]
            for e in events
            if e and e.startswith("event: token")
        )
        assert "invented.md" not in token_text
        assert "Sources:" not in token_text
        assert "Grounded answer [1]." in token_text
        sources_event = next(e for e in events if e and e.startswith("event: sources"))
        payload = json.loads(sources_event.split("data: ")[1].strip())
        assert [s["source"] for s in payload] == ["real.md"]

    async def test_grounded_stream_releases_held_back_final_line(self, mock_svc):
        """The citation filter holds the last line until the stream ends; the
        flushed tail must still be emitted as a token before SOURCES."""
        cited = _SAMPLE_CHUNK.model_copy(update={"source": "real.md", "chunk_index": 0})
        mock_svc.searcher.build_rag_context.return_value = RagContext([cited], [])
        mock_svc.provider.chat.return_value = iter(["First line [1].\n", "Held final line."])
        events = [e async for e in handlers.ask_stream("question")]
        token_text = "".join(
            json.loads(e.split("data: ")[1].strip())["token"]
            for e in events
            if e and e.startswith("event: token")
        )
        assert "First line [1].\nHeld final line." in token_text

    async def test_grounded_stream_forwards_reasoning_tokens(self, mock_svc, monkeypatch):
        """With show_reasoning on, reasoning content streams on the reasoning
        channel and stays out of the answer (and the citation filter)."""
        monkeypatch.setattr(cfg, "show_reasoning", True)
        cited = _SAMPLE_CHUNK.model_copy(update={"source": "real.md", "chunk_index": 0})
        mock_svc.searcher.build_rag_context.return_value = RagContext([cited], [])
        mock_svc.provider.chat.return_value = iter([ReasoningDelta("pondering"), "answer [1]"])
        events = [e async for e in handlers.ask_stream("question")]
        reasoning_text = "".join(
            json.loads(e.split("data: ")[1].strip())["token"]
            for e in events
            if e and e.startswith("event: reasoning")
        )
        token_text = "".join(
            json.loads(e.split("data: ")[1].strip())["token"]
            for e in events
            if e and e.startswith("event: token")
        )
        assert "pondering" in reasoning_text
        assert "answer [1]" in token_text
        assert "pondering" not in token_text

    async def test_ungrounded_stream_leaves_model_sources_intact(self, mock_svc):
        """Chat mode has no authoritative list, so a model Sources block streams
        verbatim (matching CLI direct streaming) rather than being stripped."""
        mock_svc.searcher.skip_retrieval.return_value = True
        mock_svc.searcher.direct_messages.return_value = [{"role": "user", "content": "q"}]
        mock_svc.provider.chat.return_value = iter(["Answer.", "\n\nSources:\n- x.md"])
        events = [e async for e in handlers.ask_stream("q")]
        token_text = "".join(
            json.loads(e.split("data: ")[1].strip())["token"]
            for e in events
            if e and e.startswith("event: token")
        )
        assert "Sources:" in token_text
        assert "x.md" in token_text

    async def test_unknown_error_yields_internal_error(self, mock_svc):
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        mock_svc.provider.chat.side_effect = RuntimeError("model missing")
        events = [e async for e in handlers.ask_stream("question")]

        non_empty = [e for e in events if e]
        error_events = [e for e in non_empty if e.startswith("event: error")]
        assert len(error_events) == 1
        assert "Internal error" in error_events[0]
        parsed = json.loads(error_events[0].split("data: ")[1].strip())
        assert "code" not in parsed

    async def test_provider_error_surfaces_its_message(self, mock_svc):
        # A ProviderError already carries a user-facing message (rate limit,
        # bad key, ...); it must reach the client, not collapse to "Internal error".
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        mock_svc.provider.chat.side_effect = ProviderError(
            "gemini/m is rate-limited or out of quota. That's a limit on your "
            "provider API key, not a lilbee problem.",
            kind=ProviderErrorKind.RATE_LIMIT,
        )
        events = [e async for e in handlers.ask_stream("question")]

        error_events = [e for e in events if e and e.startswith("event: error")]
        assert len(error_events) == 1
        parsed = json.loads(error_events[0].split("data: ")[1].strip())
        assert "rate-limited or out of quota" in parsed["message"]
        assert "lilbee" in parsed["message"]
        assert "Internal error" not in parsed["message"]
        # The kind reaches the client as a machine-readable code to branch on.
        assert parsed["code"] == "rate_limit"

    async def test_a_missing_engine_reaches_the_stream_client_with_its_own_code(self, mock_svc):
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        text = "llama-server binary not found. Install it with lilbee engine install."
        mock_svc.provider.chat.side_effect = ProviderError(
            text, kind=ProviderErrorKind.ENGINE_MISSING
        )
        events = [e async for e in handlers.ask_stream("question")]

        error_events = [e for e in events if e and e.startswith("event: error")]
        assert len(error_events) == 1
        parsed = json.loads(error_events[0].split("data: ")[1].strip())
        assert parsed["code"] == "engine_missing"
        assert parsed["message"] == name_routes(text)

    async def test_unclassified_provider_error_has_message_but_no_code(self, mock_svc):
        # An UNKNOWN-kind ProviderError still surfaces its message, with no code.
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        mock_svc.provider.chat.side_effect = ProviderError("Chat failed: something odd")
        events = [e async for e in handlers.ask_stream("question")]

        error_events = [e for e in events if e and e.startswith("event: error")]
        assert len(error_events) == 1
        parsed = json.loads(error_events[0].split("data: ")[1].strip())
        assert "something odd" in parsed["message"]
        assert "code" not in parsed

    async def test_oom_load_error_yields_structured_code(self, mock_svc):
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        mock_svc.provider.chat.side_effect = ValueError(
            "Failed to load Qwen3-4B (2.4 GB) with n_ctx=4096. "
            "Host has 1.2 GB free RAM. Try a smaller model."
        )
        events = [e async for e in handlers.ask_stream("question")]

        non_empty = [e for e in events if e]
        error_events = [e for e in non_empty if e.startswith("event: error")]
        assert len(error_events) == 1
        parsed = json.loads(error_events[0].split("data: ")[1].strip())
        assert parsed["code"] == "model_too_large"
        assert parsed["message"] == "Model too large for available RAM"
        assert "Failed to load Qwen3-4B" in parsed["detail"]

    async def test_cancel_sets_cancel_event(self, mock_svc):
        """Closing the generator mid-stream signals the thread to stop."""
        import threading

        barrier = threading.Event()

        def blocking_chat(*args, **kwargs):
            yield "first"
            barrier.wait(timeout=2)
            yield "second"

        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        mock_svc.provider.chat.side_effect = blocking_chat
        gen = handlers.ask_stream("question")
        events = []
        async for event in gen:
            events.append(event)
            if event and "first" in event:
                await gen.aclose()
                barrier.set()
                break

        non_empty = [e for e in events if e]
        assert any("first" in e for e in non_empty)
        assert not any("second" in e for e in non_empty)

    async def test_cancel_logs_message(self, mock_svc, caplog):
        """Closing the generator mid-stream logs a cancellation message."""
        import threading

        barrier = threading.Event()

        def blocking_chat(*args, **kwargs):
            yield "first"
            barrier.wait(timeout=2)
            yield "second"

        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        mock_svc.provider.chat.side_effect = blocking_chat
        caplog.set_level(logging.INFO, logger="lilbee.server.handlers")
        gen = handlers.ask_stream("question")
        async for event in gen:
            if event and "first" in event:
                await gen.aclose()
                barrier.set()
                break
        # Give async generator cleanup a tick to fire the log
        await asyncio.sleep(0.05)
        assert any("cancelled by client" in r.message for r in caplog.records)

    async def test_skips_empty_tokens(self, mock_svc):
        """Empty strings from provider are not emitted."""
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        mock_svc.provider.chat.return_value = iter(["", "answer"])
        events = [e async for e in handlers.ask_stream("question")]

        non_empty = [e for e in events if e]
        token_events = [e for e in non_empty if e.startswith("event: token")]
        assert len(token_events) == 1
        assert "answer" in token_events[0]


def _canonical_thinking_stream(thoughts):
    """Return an async iterator of one thinking block and no answer text."""
    from lilbee.server.chat_dispatch.canonical import (
        ContentBlockDelta,
        ContentBlockStart,
        ContentBlockStop,
        MessageStart,
        MessageStop,
        ThinkingBlock,
        ThinkingDelta,
    )

    events = [
        MessageStart(id="msg_test", model=cfg.chat_model),
        ContentBlockStart(index=0, block=ThinkingBlock(thinking="")),
        *(ContentBlockDelta(index=0, delta=ThinkingDelta(text=t)) for t in thoughts),
        ContentBlockStop(index=0),
        MessageStop(),
    ]

    async def _gen():
        for ev in events:
            yield ev

    return _gen()


def _canonical_text_stream(texts):
    """Return an async iterator emitting one ``TextDelta`` event per text fragment."""
    from lilbee.server.chat_dispatch.canonical import (
        ContentBlockDelta,
        ContentBlockStart,
        ContentBlockStop,
        MessageStart,
        MessageStop,
        TextBlock,
        TextDelta,
    )

    events = [
        MessageStart(id="msg_test", model=cfg.chat_model),
        ContentBlockStart(index=0, block=TextBlock(text="")),
        *(ContentBlockDelta(index=0, delta=TextDelta(text=t)) for t in texts),
        ContentBlockStop(index=0),
        MessageStop(),
    ]

    async def _gen():
        for ev in events:
            yield ev

    return _gen()


class TestChat:
    async def test_empty_library_returns_add_content_guidance(self, mock_svc):
        """/api/chat matches its streaming twin and ask_raw: an empty library
        answers with the add-content guidance, never a silent ungrounded
        reply the caller can't distinguish from a grounded one."""
        from lilbee.retrieval.query.searcher import EMPTY_LIBRARY

        mock_svc.searcher.pre_retrieval_answer.return_value = EMPTY_LIBRARY
        result = await handlers.chat("anything", [])
        assert result.answer == EMPTY_LIBRARY
        assert result.sources == []
        mock_svc.searcher.build_rag_context.assert_not_called()
        mock_svc.searcher.direct_messages.assert_not_called()

    async def test_empty_retrieval_refuses_grounded(self, mock_svc):
        """Search mode with no usable sources refuses like every sibling
        surface instead of silently answering off-corpus."""
        from lilbee.retrieval.query.searcher import GROUNDED_REFUSAL

        mock_svc.searcher.build_rag_context.return_value = RagContext([], [], refused=True)
        result = await handlers.chat("q", [])
        assert result.answer == GROUNDED_REFUSAL
        assert result.sources == []
        mock_svc.searcher.direct_messages.assert_not_called()

    async def test_direct_answer_routes_before_retrieval(self, mock_svc):
        """A count question answered by the exact scan must short-circuit the
        HTTP chat path exactly as it does ask_raw: same router, no LLM."""
        mock_svc.searcher.pre_retrieval_answer.return_value = "Exact scan: 3 documents."
        result = await handlers.chat("how many documents mention kerosene?", [])
        assert result.answer == "Exact scan: 3 documents."
        assert result.sources == []
        mock_svc.searcher.build_rag_context.assert_not_called()

    async def test_passes_history(self, mock_svc, monkeypatch):
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            TextBlock,
        )

        captured = []

        def _fake_dispatch(req):
            captured.append(req)
            return CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[TextBlock(text="ok")],
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            )

        monkeypatch.setattr(_rag_h, "dispatch_chat", _fake_dispatch)
        monkeypatch.setattr(cfg, "chat_mode", ChatMode.SEARCH.value)
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        result = await handlers.chat("follow up", history)
        assert result.answer == "ok"
        # history is what build_rag_context received (search-side) when retrieval ran.
        assert mock_svc.searcher.build_rag_context.call_args.kwargs.get("history") == history
        assert len(captured) == 1

    async def _engine_options_for_chat(self, mock_svc, monkeypatch, options):
        """Run handlers.chat and return the options the provider would receive."""
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            TextBlock,
        )
        from lilbee.server.chat_dispatch.dispatch import _provider_options

        captured = []

        def _fake_dispatch(req):
            captured.append(req)
            return CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[TextBlock(text="ok")],
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            )

        monkeypatch.setattr(_rag_h, "dispatch_chat", _fake_dispatch)
        monkeypatch.setattr(cfg, "chat_mode", ChatMode.SEARCH.value)
        monkeypatch.setattr(cfg, "max_tokens", None)
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        await handlers.chat("q", [], options=options)
        assert len(captured) == 1
        return _provider_options(captured[0]) or {}

    async def test_http_chat_without_max_tokens_sends_no_answer_cap(self, mock_svc, monkeypatch):
        sent = await self._engine_options_for_chat(mock_svc, monkeypatch, None)
        assert "num_predict" not in sent

    async def test_http_chat_explicit_max_tokens_reaches_the_engine(self, mock_svc, monkeypatch):
        sent = await self._engine_options_for_chat(mock_svc, monkeypatch, {"num_predict": 700})
        assert sent["num_predict"] == 700

    async def test_rewritten_retrieval_query_reaches_the_response(self, mock_svc, monkeypatch):
        """A grounded chat turn reports the rewrite retrieval ran on."""
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            TextBlock,
        )

        monkeypatch.setattr(
            _rag_h,
            "dispatch_chat",
            lambda req: CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[TextBlock(text="ok")],
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            ),
        )
        rag = _rag_return()
        mock_svc.searcher.build_rag_context.return_value = rag._replace(
            retrieval_query="what did the lighthouse keeper record"
        )
        result = await handlers.chat("and what did he record?", [])
        assert result.retrieval_query == "what did the lighthouse keeper record"

    async def test_grounded_turn_reports_dropped_sources(self, mock_svc, monkeypatch):
        """A budget-trimmed chat turn reports what the fit shed."""
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            TextBlock,
        )

        monkeypatch.setattr(
            _rag_h,
            "dispatch_chat",
            lambda req: CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[TextBlock(text="ok")],
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            ),
        )
        shed = _SAMPLE_CHUNK.model_copy(update={"source": "shed.pdf"})
        mock_svc.searcher.build_rag_context.return_value = _rag_return()._replace(dropped=[shed])
        result = await handlers.chat("what?", [])
        assert [s.source for s in result.dropped_sources] == ["shed.pdf"]

    async def test_ungrounded_turn_carries_no_retrieval_query(self, mock_svc, monkeypatch):
        """A pure-LLM turn runs no retrieval, so there is no query to report."""
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            TextBlock,
        )

        monkeypatch.setattr(
            _rag_h,
            "dispatch_chat",
            lambda req: CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[TextBlock(text="ok")],
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            ),
        )
        mock_svc.searcher.direct_messages.return_value = [{"role": "user", "content": "q"}]
        result = await handlers.chat("q", [], top_k=0)
        assert result.retrieval_query is None

    async def test_forwards_chunk_type(self, mock_svc, monkeypatch):
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            TextBlock,
        )

        def _fake_dispatch(req):
            return CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[TextBlock(text="ok")],
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            )

        monkeypatch.setattr(_rag_h, "dispatch_chat", _fake_dispatch)
        monkeypatch.setattr(cfg, "chat_mode", ChatMode.SEARCH.value)
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        await handlers.chat("q", [], chunk_type="raw")
        assert mock_svc.searcher.build_rag_context.call_args.kwargs.get("chunk_type") == "raw"

    async def test_populates_cited_sources(self, mock_svc, monkeypatch):
        """bb-ky3: /chat mirrors /ask and carries the answer's cited subset."""
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            TextBlock,
        )

        def _fake_dispatch(req):
            return CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[TextBlock(text="The answer is in [1].")],
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            )

        monkeypatch.setattr(_rag_h, "dispatch_chat", _fake_dispatch)
        monkeypatch.setattr(cfg, "chat_mode", ChatMode.SEARCH.value)
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        result = await handlers.chat("q", [])
        assert len(result.sources) == 1
        assert [s.source for s in result.cited_sources] == [result.sources[0].source]

    async def test_top_k_zero_skips_retrieval(self, mock_svc, monkeypatch):
        """bb-szm: an explicit top_k:0 is a pure-LLM call -- retrieval is
        bypassed and no sources are attached, even in search mode."""
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            TextBlock,
        )

        monkeypatch.setattr(
            _rag_h,
            "dispatch_chat",
            lambda req: CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[TextBlock(text="direct")],
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            ),
        )
        monkeypatch.setattr(cfg, "chat_mode", ChatMode.SEARCH.value)
        mock_svc.searcher.direct_messages.return_value = [{"role": "user", "content": "q"}]
        result = await handlers.chat("q", [], top_k=0)
        mock_svc.searcher.build_rag_context.assert_not_called()
        mock_svc.searcher.direct_messages.assert_called_once()
        assert result.sources == []

    async def test_top_k_zero_answers_without_an_embedder(self, mock_svc, monkeypatch):
        """A pure-LLM call needs no embedder, so it reaches the model instead of
        the search-needs-embedder refusal."""
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            TextBlock,
        )

        monkeypatch.setattr(
            _rag_h,
            "dispatch_chat",
            lambda req: CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[TextBlock(text="direct")],
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            ),
        )
        mock_svc.searcher.search_unavailable.return_value = True
        mock_svc.searcher.direct_messages.return_value = [{"role": "user", "content": "q"}]
        result = await handlers.chat("q", [], top_k=0)
        assert result.answer == "direct"
        mock_svc.searcher.build_rag_context.assert_not_called()

    async def test_top_k_none_grounds_normally(self, mock_svc, monkeypatch):
        """Unspecified top_k (None) still runs retrieval -- only an explicit 0 skips."""
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            TextBlock,
        )

        monkeypatch.setattr(
            _rag_h,
            "dispatch_chat",
            lambda req: CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[TextBlock(text="ok")],
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            ),
        )
        monkeypatch.setattr(cfg, "chat_mode", ChatMode.SEARCH.value)
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        await handlers.chat("q", [], top_k=None)
        mock_svc.searcher.build_rag_context.assert_called_once()
        # None resolves to the config default (0 -> searcher picks cfg.top_k).
        assert mock_svc.searcher.build_rag_context.call_args.kwargs.get("top_k") == 0

    async def test_shown_reasoning_with_no_answer_is_the_reasoning_alone(
        self, mock_svc, monkeypatch
    ):
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            ThinkingBlock,
        )

        monkeypatch.setattr(
            _rag_h,
            "dispatch_chat",
            lambda req: CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[ThinkingBlock(thinking="plan")],
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            ),
        )
        monkeypatch.setattr(cfg, "chat_mode", ChatMode.SEARCH.value)
        monkeypatch.setattr(cfg, "show_reasoning", True)
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        result = await handlers.chat("q", [])
        assert result.answer == "plan"

    async def test_reasoning_only_answer_surfaces_notice(self, mock_svc, monkeypatch):
        """bb-cpu: when reasoning consumes the whole generation and no final answer
        follows, /chat returns a clear notice instead of a silent empty string."""
        from lilbee.retrieval.reasoning import REASONING_EXHAUSTED_NOTICE
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            ThinkingBlock,
        )

        monkeypatch.setattr(
            _rag_h,
            "dispatch_chat",
            lambda req: CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[ThinkingBlock(thinking="a long chain of thought")],
                stop_reason=StopReason.MAX_TOKENS,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            ),
        )
        monkeypatch.setattr(cfg, "chat_mode", ChatMode.SEARCH.value)
        monkeypatch.setattr(cfg, "show_reasoning", False)
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        extract_calls: list[str] = []

        async def _spy_extract(_question, answer):
            extract_calls.append(answer)
            return []

        monkeypatch.setattr(_rag_h, "_store_extracted_memories", _spy_extract)
        result = await handlers.chat("q", [])
        assert result.answer == REASONING_EXHAUSTED_NOTICE
        # The synthetic notice is not an answer: it must not seed memory.
        assert extract_calls == []


_CAP_REQ = CanonicalChatRequest(
    model="vendor/Model-GGUF/model-Q4.gguf",
    messages=[CanonicalMessage.from_string(role="user", text="hi")],
)


async def _aiter(events):
    for event in events:
        yield event


class TestReasoningCapInTheStream:
    """The reasoning cap in the streamed chat: where it fires and what the continuation shows."""

    @staticmethod
    async def _events(monkeypatch, streams, *, cap, show):
        calls: list = []

        def _fake(req):
            calls.append(req)
            return _aiter(streams[len(calls) - 1])

        monkeypatch.setattr(_rag_h, "dispatch_chat_stream", _fake)
        monkeypatch.setattr(cfg, "max_reasoning_chars", cap)
        monkeypatch.setattr(cfg, "show_reasoning", show)
        out = [e async for e in _rag_h._cap_aware_chat_events(_CAP_REQ)]
        return out, calls

    async def test_rag_with_no_cap_never_sends_a_cap_notice(self, monkeypatch):
        out, _ = await self._events(
            monkeypatch,
            [_part_stream(("thinking", ["abc"]), ("text", ["x"]))],
            cap=0,
            show=False,
        )
        assert [e for e in out if isinstance(e, CapNotice)] == []

    async def test_rag_with_a_cap_of_one_caps_two_chars_of_reasoning(self, monkeypatch):
        out, _ = await self._events(
            monkeypatch,
            [
                _part_stream(("thinking", ["ab"]), ("text", ["late"])),
                _part_stream(("text", ["ans"])),
            ],
            cap=1,
            show=False,
        )
        assert [e for e in out if isinstance(e, CapNotice)] == [CapNotice(cap_chars=1)]

    async def test_rag_reasoning_of_exactly_the_cap_sends_no_cap_notice(self, monkeypatch):
        out, _ = await self._events(
            monkeypatch,
            [_part_stream(("thinking", ["ab"]), ("text", ["ok"]))],
            cap=2,
            show=False,
        )
        assert [e for e in out if isinstance(e, CapNotice)] == []

    async def test_the_rag_continuation_shows_its_thinking_uncapped_as_answer_text(
        self, monkeypatch
    ):
        out, _ = await self._events(
            monkeypatch,
            [
                _part_stream(("thinking", ["ab"])),
                _part_stream(("thinking", ["t2"]), ("text", ["ans"])),
            ],
            cap=1,
            show=True,
        )
        assert out[2:] == [
            StreamToken("t2", is_reasoning=False),
            StreamToken("ans", is_reasoning=False),
        ]

    async def test_the_rag_continuation_sends_the_nudged_request(self, monkeypatch):
        _, calls = await self._events(
            monkeypatch,
            [_part_stream(("thinking", ["ab"])), _part_stream(("text", ["ans"]))],
            cap=1,
            show=False,
        )
        assert calls[1] == nudged_request(_CAP_REQ)

    async def test_the_rag_first_stream_sends_the_request_as_given(self, monkeypatch):
        _, calls = await self._events(
            monkeypatch, [_part_stream(("text", ["ans"]))], cap=0, show=False
        )
        assert calls == [_CAP_REQ]

    async def test_a_rag_stream_with_no_reasoning_and_no_answer_yields_nothing(self, monkeypatch):
        out, _ = await self._events(monkeypatch, [_part_stream()], cap=0, show=False)
        assert out == []

    async def test_one_char_of_reasoning_and_no_answer_yields_the_exhausted_notice(
        self, monkeypatch
    ):
        from lilbee.retrieval.reasoning import REASONING_EXHAUSTED_NOTICE

        out, _ = await self._events(
            monkeypatch, [_part_stream(("thinking", ["r"]))], cap=0, show=False
        )
        assert out == [StreamToken(REASONING_EXHAUSTED_NOTICE, is_reasoning=False)]

    @staticmethod
    async def _driven(events, cap, *, show=False):
        tally = _rag_h._ReasoningTally()
        tokens = [t async for t in _rag_h._drive_stream(_aiter(events), tally, show, cap)]
        return tokens, tally

    async def test_the_stream_driver_sums_every_reasoning_delta(self):
        _, tally = await self._driven(_part_stream(("thinking", ["ab", "cd"])), 0)
        assert tally.chars == 4

    async def test_the_stream_driver_with_no_cap_keeps_the_answer(self):
        tokens, _ = await self._driven(_part_stream(("thinking", ["ab"]), ("text", ["x"])), 0)
        assert tokens == [StreamToken("x", is_reasoning=False)]

    async def test_the_stream_driver_with_a_cap_of_one_stops_at_two_chars(self):
        tokens, _ = await self._driven(_part_stream(("thinking", ["ab"]), ("text", ["x"])), 1)
        assert tokens == []

    async def test_the_stream_driver_keeps_going_at_exactly_the_cap(self):
        tokens, _ = await self._driven(_part_stream(("thinking", ["ab"]), ("text", ["x"])), 2)
        assert tokens == [StreamToken("x", is_reasoning=False)]

    async def test_the_stream_driver_closes_the_stream_when_the_cap_fires(self):
        closed: list[bool] = []

        async def _stream():
            try:
                for event in _part_stream(("thinking", ["ab"]), ("text", ["x"])):
                    yield event
            finally:
                closed.append(True)

        tally = _rag_h._ReasoningTally()
        [t async for t in _rag_h._drive_stream(_stream(), tally, False, 1)]
        assert closed == [True]

    async def test_the_stream_driver_drops_an_empty_text_delta(self):
        tokens, _ = await self._driven(_part_stream(("text", ["", "x"])), 0)
        assert tokens == [StreamToken("x", is_reasoning=False)]

    async def test_the_stream_driver_marks_shown_thinking_as_reasoning(self):
        tokens, _ = await self._driven(
            _part_stream(("thinking", ["ab"]), ("text", ["x"])), 0, show=True
        )
        assert tokens == [
            StreamToken("ab", is_reasoning=True),
            StreamToken("x", is_reasoning=False),
        ]

    async def test_the_stream_driver_marks_answer_text_as_not_reasoning(self):
        tokens, _ = await self._driven(_part_stream(("text", ["x"])), 0)
        assert tokens[0].is_reasoning is False


class TestChatTurnFields:
    """What a one-shot chat turn carries from preparation into its response."""

    @pytest.fixture(autouse=True)
    def compacting(self, monkeypatch):
        from lilbee.server.models import CompactionInfo

        self.info = CompactionInfo(summary="notes", condensed=2, stranded=0)

        def _managed(history, summary):
            return history, self.info

        monkeypatch.setattr(_rag_h, "_manage_history", _managed)
        monkeypatch.setattr(_rag_h, "_persist_summary", lambda *args: None)

    @staticmethod
    def _answering(monkeypatch, text, thinking=""):
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            TextBlock,
            ThinkingBlock,
        )

        def _dispatch(req):
            thought = [ThinkingBlock(thinking=thinking)] if thinking else []
            return CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[*thought, TextBlock(text=text)],
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            )

        monkeypatch.setattr(_rag_h, "dispatch_chat", _dispatch)

    async def test_a_canned_answer_carries_the_compaction(self, mock_svc):
        mock_svc.searcher.pre_retrieval_answer.return_value = "Exact scan: 3 documents."
        result = await handlers.chat("how many?", [])
        assert result.compaction == self.info

    async def test_a_refusal_carries_the_compaction(self, mock_svc):
        mock_svc.searcher.build_rag_context.return_value = RagContext([], [], refused=True)
        result = await handlers.chat("q", [])
        assert result.compaction == self.info

    async def test_a_grounded_answer_carries_the_compaction(self, mock_svc, monkeypatch):
        self._answering(monkeypatch, "ok")
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        result = await handlers.chat("q", [])
        assert result.compaction == self.info

    async def test_an_ungrounded_turn_sees_the_managed_history(self, mock_svc, monkeypatch):
        self._answering(monkeypatch, "ok")
        mock_svc.searcher.direct_messages.return_value = [{"role": "user", "content": "q"}]
        history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        await handlers.chat("q", history, top_k=0)
        assert mock_svc.searcher.direct_messages.call_args.args == ("q", history)

    async def test_shown_reasoning_leads_the_answer_as_plain_text(self, mock_svc, monkeypatch):
        self._answering(monkeypatch, "done", thinking="plan")
        monkeypatch.setattr(cfg, "show_reasoning", True)
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        result = await handlers.chat("q", [])
        assert result.answer == "plan\n\ndone"

    async def test_hidden_reasoning_stays_out_of_the_answer(self, mock_svc, monkeypatch):
        self._answering(monkeypatch, "done", thinking="plan")
        monkeypatch.setattr(cfg, "show_reasoning", False)
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        result = await handlers.chat("q", [])
        assert result.answer == "done"

    async def test_memory_extraction_gets_the_question_and_the_answer(self, mock_svc, monkeypatch):
        self._answering(monkeypatch, "ok")
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        extract_calls = []

        async def _spy_extract(question, answer):
            extract_calls.append((question, answer))
            return []

        monkeypatch.setattr(_rag_h, "_store_extracted_memories", _spy_extract)
        await handlers.chat("what is x", [])
        assert extract_calls == [("what is x", "ok")]


class TestChatStream:
    async def test_no_results_yields_error(self, mock_svc):
        mock_svc.searcher.build_rag_context.return_value = RagContext([], [], refused=True)
        events = [e async for e in handlers.chat_stream("test", [])]
        non_empty = [e for e in events if e]
        assert any("error" in e for e in non_empty)

    async def test_direct_answer_streams_before_retrieval(self, mock_svc):
        mock_svc.searcher.pre_retrieval_answer.return_value = "Exact scan: 3 documents."
        events = [e async for e in handlers.chat_stream("how many documents mention x?", [])]
        non_empty = [e for e in events if e]
        token_event = next(e for e in non_empty if e.startswith("event: token"))
        assert "Exact scan: 3 documents." in token_event
        mock_svc.searcher.build_rag_context.assert_not_called()

    async def test_yields_events_with_history(self, mock_svc, monkeypatch):
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        monkeypatch.setattr(
            _rag_h, "dispatch_chat_stream", lambda req: _canonical_text_stream(["reply"])
        )
        history = [{"role": "user", "content": "hi"}]
        events = [e async for e in handlers.chat_stream("follow up", history)]

        non_empty = [e for e in events if e]
        event_types = [e.split("\n")[0].replace("event: ", "") for e in non_empty]
        assert "token" in event_types
        assert "done" in event_types

    async def test_forwards_chunk_type_to_build_rag_context(self, mock_svc):
        mock_svc.searcher.build_rag_context.return_value = RagContext([], [], refused=True)
        async for _ in handlers.chat_stream("q", [], chunk_type="raw"):
            pass
        assert mock_svc.searcher.build_rag_context.call_args.kwargs.get("chunk_type") == "raw"

    async def test_top_k_zero_skips_retrieval(self, mock_svc, monkeypatch):
        """bb-szm: streaming chat with an explicit top_k:0 bypasses retrieval and
        emits an empty SOURCES event -- a pure-LLM call, not a grounded one."""
        monkeypatch.setattr(cfg, "chat_mode", ChatMode.SEARCH.value)
        mock_svc.searcher.direct_messages.return_value = [{"role": "user", "content": "q"}]
        monkeypatch.setattr(
            _rag_h, "dispatch_chat_stream", lambda req: _canonical_text_stream(["direct"])
        )
        events = [e async for e in handlers.chat_stream("q", [], top_k=0)]
        mock_svc.searcher.build_rag_context.assert_not_called()
        mock_svc.searcher.direct_messages.assert_called_once()
        sources_event = next(e for e in events if e and e.startswith("event: sources"))
        assert json.loads(sources_event.split("data: ")[1].strip()) == []

    async def test_top_k_zero_streams_without_an_embedder(self, mock_svc, monkeypatch):
        """A pure-LLM stream needs no embedder, so the model answers instead of
        the search-needs-embedder refusal token."""
        from lilbee.retrieval.query.searcher import SEARCH_NEEDS_EMBEDDER

        mock_svc.searcher.search_unavailable.return_value = True
        mock_svc.searcher.direct_messages.return_value = [{"role": "user", "content": "q"}]
        monkeypatch.setattr(
            _rag_h, "dispatch_chat_stream", lambda req: _canonical_text_stream(["direct"])
        )
        events = [e async for e in handlers.chat_stream("q", [], top_k=0)]
        tokens = [
            json.loads(e.split("data: ")[1].strip())["token"]
            for e in events
            if e and e.startswith("event: token")
        ]
        assert SEARCH_NEEDS_EMBEDDER not in tokens
        assert "direct" in "".join(tokens)
        mock_svc.searcher.direct_messages.assert_called_once()

    async def test_reasoning_only_stream_emits_notice(self, mock_svc, monkeypatch):
        """bb-cpu: a reasoning-only stream (no final answer) emits the exhaustion
        notice as a token, even with show_reasoning off, so it isn't silent."""
        from lilbee.retrieval.reasoning import REASONING_EXHAUSTED_NOTICE

        monkeypatch.setattr(cfg, "show_reasoning", False)
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        monkeypatch.setattr(
            _rag_h,
            "dispatch_chat_stream",
            lambda req: _canonical_thinking_stream(["endless reasoning"]),
        )
        events = [e async for e in handlers.chat_stream("q", [])]
        token_events = [e for e in events if e and e.startswith("event: token")]
        assert any(REASONING_EXHAUSTED_NOTICE in e for e in token_events)

    async def test_sources_event_carries_cited_subset(self, mock_svc, monkeypatch):
        """The chat SOURCES event emits the cited subset (what the answer referenced),
        matching the non-stream cited_sources contract, not the full retrieved list."""
        cited = _SAMPLE_CHUNK.model_copy(update={"source": "cited.md", "chunk_index": 0})
        other = _SAMPLE_CHUNK.model_copy(update={"source": "other.md", "chunk_index": 1})
        mock_svc.searcher.build_rag_context.return_value = RagContext([cited, other], [])
        monkeypatch.setattr(
            _rag_h, "dispatch_chat_stream", lambda req: _canonical_text_stream(["see [1] here"])
        )
        events = [e async for e in handlers.chat_stream("q", [])]
        sources_event = next(e for e in events if e and e.startswith("event: sources"))
        payload = json.loads(sources_event.split("data: ")[1].strip())
        assert [s["source"] for s in payload] == ["cited.md"]

    async def test_rewritten_query_is_announced_before_the_answer(self, mock_svc, monkeypatch):
        """The chat stream announces the rewrite through the same shared helper
        the ask stream uses, so the two cannot drift."""
        cited = _SAMPLE_CHUNK.model_copy(update={"source": "real.md", "chunk_index": 0})
        mock_svc.searcher.build_rag_context.return_value = RagContext(
            [cited], [], retrieval_query="what did the lighthouse keeper record"
        )
        monkeypatch.setattr(
            _rag_h, "dispatch_chat_stream", lambda req: _canonical_text_stream(["answer [1]"])
        )
        events = [e async for e in handlers.chat_stream("and what did he record?", [])]
        names = [e.split("\n")[0].replace("event: ", "") for e in events if e]
        assert names.index("retrieval_query") < names.index("token")
        frame = next(e for e in events if e and e.startswith("event: retrieval_query"))
        payload = json.loads(frame.split("data: ")[1].strip())
        assert payload == {"query": "what did the lighthouse keeper record"}

    async def test_sources_event_falls_back_to_full_set_when_uncited(self, mock_svc, monkeypatch):
        """When the chat answer carries no inline citations, SOURCES emits the full
        retrieved set, mirroring Searcher.ask_stream's ``used if used else results``."""
        a = _SAMPLE_CHUNK.model_copy(update={"source": "a.md", "chunk_index": 0})
        b = _SAMPLE_CHUNK.model_copy(update={"source": "b.md", "chunk_index": 1})
        mock_svc.searcher.build_rag_context.return_value = RagContext([a, b], [])
        monkeypatch.setattr(
            _rag_h, "dispatch_chat_stream", lambda req: _canonical_text_stream(["no markers here"])
        )
        events = [e async for e in handlers.chat_stream("q", [])]
        sources_event = next(e for e in events if e and e.startswith("event: sources"))
        payload = json.loads(sources_event.split("data: ")[1].strip())
        assert [s["source"] for s in payload] == ["a.md", "b.md"]

    async def test_model_sources_block_suppressed_in_grounded_stream(self, mock_svc, monkeypatch):
        """A model Sources block in chat streaming is dropped so it doesn't double
        up with the authoritative SOURCES event."""
        cited = _SAMPLE_CHUNK.model_copy(update={"source": "real.md", "chunk_index": 0})
        mock_svc.searcher.build_rag_context.return_value = RagContext([cited], [])
        monkeypatch.setattr(
            _rag_h,
            "dispatch_chat_stream",
            lambda req: _canonical_text_stream(["Grounded [1].", "\n\nSources:\n- invented.md"]),
        )
        events = [e async for e in handlers.chat_stream("q", [])]
        token_text = "".join(
            json.loads(e.split("data: ")[1].strip())["token"]
            for e in events
            if e and e.startswith("event: token")
        )
        assert "invented.md" not in token_text
        assert "Sources:" not in token_text
        assert "Grounded [1]." in token_text
        sources_event = next(e for e in events if e and e.startswith("event: sources"))
        payload = json.loads(sources_event.split("data: ")[1].strip())
        assert [s["source"] for s in payload] == ["real.md"]

    async def test_chat_stream_releases_held_back_final_line(self, mock_svc, monkeypatch):
        """The chat SSE path also flushes the filter's held-back tail as a token."""
        cited = _SAMPLE_CHUNK.model_copy(update={"source": "real.md", "chunk_index": 0})
        mock_svc.searcher.build_rag_context.return_value = RagContext([cited], [])
        monkeypatch.setattr(
            _rag_h,
            "dispatch_chat_stream",
            lambda req: _canonical_text_stream(["First line [1].\n", "Held final line."]),
        )
        events = [e async for e in handlers.chat_stream("q", [])]
        token_text = "".join(
            json.loads(e.split("data: ")[1].strip())["token"]
            for e in events
            if e and e.startswith("event: token")
        )
        assert "First line [1].\nHeld final line." in token_text

    async def test_emits_warming_event_when_chat_cold(self, mock_svc, monkeypatch):
        mock_svc.provider.role_ready.return_value = False
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        monkeypatch.setattr(
            _rag_h, "dispatch_chat_stream", lambda req: _canonical_text_stream(["reply"])
        )
        events = [e async for e in handlers.chat_stream("q", [])]
        event_types = [e.split("\n")[0].replace("event: ", "") for e in events if e]
        assert event_types[0] == "warming"

    async def test_unknown_error_yields_internal_error(self, mock_svc, monkeypatch):
        mock_svc.searcher.build_rag_context.return_value = _rag_return()

        def _erroring_stream(_req):
            async def _gen():
                raise ConnectionError("provider down")
                yield  # pragma: no cover

            return _gen()

        monkeypatch.setattr(_rag_h, "dispatch_chat_stream", _erroring_stream)
        events = [e async for e in handlers.chat_stream("q", [])]

        non_empty = [e for e in events if e]
        error_events = [e for e in non_empty if e.startswith("event: error")]
        assert len(error_events) == 1
        assert "Internal error" in error_events[0]

    async def test_provider_error_surfaces_its_message(self, mock_svc, monkeypatch):
        """A ProviderError from the dispatch reaches the client verbatim with its kind code."""
        mock_svc.searcher.build_rag_context.return_value = _rag_return()

        def _erroring_stream(_req):
            async def _gen():
                raise ProviderError(
                    "gemini/m rejected your API key.",
                    kind=ProviderErrorKind.AUTH,
                )
                yield  # pragma: no cover

            return _gen()

        monkeypatch.setattr(_rag_h, "dispatch_chat_stream", _erroring_stream)
        events = [e async for e in handlers.chat_stream("q", [])]

        error_events = [e for e in events if e and e.startswith("event: error")]
        assert len(error_events) == 1
        parsed = json.loads(error_events[0].split("data: ")[1].strip())
        assert "rejected your API key" in parsed["message"]
        assert parsed["code"] == "auth"

    async def test_cancel_stops_emitting(self, mock_svc, monkeypatch):
        """Closing the chat_stream generator stops further dispatch events from being emitted."""
        from lilbee.server.chat_dispatch.canonical import (
            ContentBlockDelta,
            ContentBlockStart,
            MessageStart,
            TextBlock,
            TextDelta,
        )

        mock_svc.searcher.build_rag_context.return_value = _rag_return()

        def _slow_stream(_req):
            async def _gen():
                yield MessageStart(id="m", model=cfg.chat_model)
                yield ContentBlockStart(index=0, block=TextBlock(text=""))
                yield ContentBlockDelta(index=0, delta=TextDelta(text="first"))
                # Generator is closed by aclose() before this point.
                yield ContentBlockDelta(index=0, delta=TextDelta(text="second"))

            return _gen()

        monkeypatch.setattr(_rag_h, "dispatch_chat_stream", _slow_stream)

        gen = handlers.chat_stream("question", [])
        events = []
        async for event in gen:
            events.append(event)
            if event and "first" in event:
                await gen.aclose()
                break

        non_empty = [e for e in events if e]
        assert any("first" in e for e in non_empty)
        assert not any("second" in e for e in non_empty)

    async def test_skips_empty_tokens(self, mock_svc, monkeypatch):
        """Empty text deltas from dispatch are not emitted."""
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        monkeypatch.setattr(
            _rag_h, "dispatch_chat_stream", lambda req: _canonical_text_stream(["", "reply"])
        )
        events = [e async for e in handlers.chat_stream("question", [])]

        non_empty = [e for e in events if e]
        token_events = [e for e in non_empty if e.startswith("event: token")]
        assert len(token_events) == 1
        assert "reply" in token_events[0]

    async def test_chat_mode_streams_direct_without_retrieval(self, mock_svc, monkeypatch):
        """When the searcher would skip retrieval (chat-only mode or no embedder),
        chat_stream answers directly with no RAG context and empty sources."""
        mock_svc.searcher.skip_retrieval.return_value = True
        mock_svc.searcher.direct_messages.return_value = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "q"},
        ]
        monkeypatch.setattr(
            _rag_h, "dispatch_chat_stream", lambda req: _canonical_text_stream(["hello"])
        )
        events = [e async for e in handlers.chat_stream("q", [])]

        mock_svc.searcher.build_rag_context.assert_not_called()
        mock_svc.searcher.direct_messages.assert_called_once()
        types = _event_types(events)
        assert "token" in types
        assert "done" in types
        sources_events = [e for e in events if e and e.startswith("event: sources")]
        assert len(sources_events) == 1
        assert _parse_data(sources_events[0]) == []


def _event_types(events: list[str]) -> list[str]:
    """The ordered ``event:`` names of every non-empty SSE frame."""
    return [e.split("\n")[0].replace("event: ", "") for e in events if e]


def _parse_data(event: str) -> dict:
    """Parse the JSON ``data:`` payload of a single SSE frame."""
    return json.loads(event.split("data: ")[1].strip())


class TestMemoryExtractedEvent:
    """The ``memory_extracted`` SSE event on the chat/ask streams (bb-30s)."""

    def _saved(self):
        from lilbee.app.memory import SavedMemory
        from lilbee.data.store import MemoryKind

        return [SavedMemory(id="m1", kind=MemoryKind.FACT, text="the user drives a crown vic")]

    async def test_emitted_after_done_when_enabled(self, mock_svc):
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        with (
            patch.object(
                _rag_h,
                "dispatch_chat_stream",
                lambda req: _canonical_text_stream(["I noted that."]),
            ),
            patch("lilbee.server.handlers.rag.auto_extract_enabled", return_value=True),
            patch("lilbee.server.handlers.rag.auto_extract", return_value=self._saved()) as extract,
        ):
            events = [e async for e in handlers.chat_stream("I drive a crown vic", [])]

        types = _event_types(events)
        assert "memory_extracted" in types
        assert types.index("memory_extracted") > types.index("done")
        extract.assert_called_once_with("I drive a crown vic", "I noted that.")
        payload = _parse_data(next(e for e in events if e.startswith("event: memory_extracted")))
        assert payload["count"] == 1
        assert payload["items"] == [
            {"id": "m1", "kind": "fact", "text": "the user drives a crown vic"}
        ]

    async def test_not_emitted_when_disabled(self, mock_svc):
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        mock_svc.provider.chat.return_value = iter(["answer"])
        with (
            patch("lilbee.server.handlers.rag.auto_extract_enabled", return_value=False),
            patch("lilbee.server.handlers.rag.auto_extract") as extract,
        ):
            events = [e async for e in handlers.chat_stream("q", [])]
        assert "memory_extracted" not in _event_types(events)
        extract.assert_not_called()

    async def test_not_emitted_when_nothing_extracted(self, mock_svc):
        # A real (non-empty) answer reaches the extraction pass, which returns nothing;
        # the stream must emit no memory_extracted event.
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        with (
            patch.object(
                _rag_h, "dispatch_chat_stream", lambda req: _canonical_text_stream(["an answer"])
            ),
            patch("lilbee.server.handlers.rag.auto_extract_enabled", return_value=True),
            patch("lilbee.server.handlers.rag.auto_extract", return_value=[]) as extract,
        ):
            events = [e async for e in handlers.chat_stream("q", [])]
        assert "memory_extracted" not in _event_types(events)
        extract.assert_called_once_with("q", "an answer")

    async def test_not_emitted_on_empty_answer(self, mock_svc):
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        mock_svc.provider.chat.return_value = iter([])
        with (
            patch("lilbee.server.handlers.rag.auto_extract_enabled", return_value=True),
            patch("lilbee.server.handlers.rag.auto_extract") as extract,
        ):
            events = [e async for e in handlers.chat_stream("q", [])]
        assert "memory_extracted" not in _event_types(events)
        extract.assert_not_called()

    async def test_ask_stream_also_emits(self, mock_svc):
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        mock_svc.provider.chat.return_value = iter(["noted"])
        with (
            patch("lilbee.server.handlers.rag.auto_extract_enabled", return_value=True),
            patch("lilbee.server.handlers.rag.auto_extract", return_value=self._saved()),
        ):
            events = [e async for e in handlers.ask_stream("q")]
        assert "memory_extracted" in _event_types(events)


class TestDoneEndsTheAnswerStream:
    """The answer stream ends at done; the memory trailer runs after done is sent."""

    @pytest.fixture
    def turn(self, mock_svc):
        mock_svc.searcher.search_unavailable.return_value = False
        mock_svc.searcher.skip_retrieval.return_value = False
        mock_svc.searcher.pre_retrieval_answer.return_value = None
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        mock_svc.provider.chat.return_value = iter(["noted"])
        with (
            patch.object(
                _rag_h, "dispatch_chat_stream", lambda req: _canonical_text_stream(["noted"])
            ),
            patch.object(_rag_h, "_warming_frames", AsyncMock(return_value=[])),
            patch.object(_rag_h, "auto_extract_enabled", return_value=True),
        ):
            yield mock_svc

    def _saved(self):
        from lilbee.app.memory import SavedMemory
        from lilbee.data.store import MemoryKind

        return [SavedMemory(id="m1", kind=MemoryKind.FACT, text="the user drives a crown vic")]

    @pytest.mark.parametrize("kind", ["chat", "ask"])
    @pytest.mark.parametrize(
        ("setup", "answered"),
        [
            ({}, True),
            ({"search_unavailable": True}, False),
            ({"pre_retrieval_answer": "the library is empty"}, False),
        ],
        ids=["answered", "refusal", "direct_answer"],
    )
    async def test_the_answer_stream_ends_at_done_without_extracting(
        self, turn, kind, setup, answered
    ):
        for name, value in setup.items():
            getattr(turn.searcher, name).return_value = value
        record = _rag_h._TurnRecord()
        stream = (
            _rag_h._stream_chat_response(record, "q", [], None, None, None)
            if kind == "chat"
            else _rag_h._stream_rag_response(record, "q")
        )
        with patch.object(_rag_h, "auto_extract") as extract:
            frames = [frame async for frame in stream]
        assert _event_types(frames)[-1] == "done"
        extract.assert_not_called()
        assert (record.answered is not None) is answered

    @pytest.mark.parametrize("kind", ["chat", "ask"])
    async def test_done_arrives_while_the_extraction_is_blocked(self, turn, kind):
        release = threading.Event()
        finished = threading.Event()
        saved = self._saved()

        def blocking_extract(_question, _answer):
            release.wait(timeout=5)
            finished.set()
            return saved

        stream = handlers.chat_stream("q", []) if kind == "chat" else handlers.ask_stream("q")
        with patch.object(_rag_h, "auto_extract", blocking_extract):
            async for frame in stream:
                if frame.startswith("event: done"):
                    break
            extraction_blocked_at_done = not finished.is_set()
            release.set()
            after = [frame async for frame in stream]
        assert extraction_blocked_at_done
        assert _event_types(after) == ["memory_extracted"]


class TestSyncStream:
    async def test_yields_progress_and_done(self):
        sync_result = SyncResult(added=["a.txt"], unchanged=0)

        async def fake_sync(
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
            quiet=False,
            *,
            on_progress=None,
            cancel=None,
            started_by=None,
        ):
            if on_progress:
                from lilbee.runtime.progress import EventType, FileDoneEvent, SyncDoneEvent

                on_progress(EventType.FILE_DONE, FileDoneEvent(file="a.txt", status="ok", chunks=3))
                on_progress(
                    EventType.SYNC_DONE, SyncDoneEvent(added=1, updated=0, removed=0, failed=0)
                )
            return sync_result

        with patch("lilbee.data.ingest.sync", side_effect=fake_sync):
            events = [e async for e in handlers.sync_stream()]

        non_empty = [e for e in events if e]
        # done is terminal: the handler emits it once, after sync finishes.
        done_events = [e for e in non_empty if e.startswith("event: done")]
        assert len(done_events) == 1
        done_data = json.loads(done_events[0].split("data: ")[1].strip())
        assert "a.txt" in done_data["added"]

    async def test_yields_progress_events(self):
        sync_result = SyncResult(added=["b.txt"])

        async def fake_sync(
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
            quiet=False,
            *,
            on_progress=None,
            cancel=None,
            started_by=None,
        ):
            if on_progress:
                from lilbee.runtime.progress import (
                    EventType,
                    FileDoneEvent,
                    FileStartEvent,
                    SyncDoneEvent,
                )

                on_progress(
                    EventType.FILE_START,
                    FileStartEvent(file="b.txt", total_files=1, current_file=1),
                )
                on_progress(EventType.FILE_DONE, FileDoneEvent(file="b.txt", status="ok", chunks=2))
                on_progress(
                    EventType.SYNC_DONE, SyncDoneEvent(added=1, updated=0, removed=0, failed=0)
                )
            return sync_result

        with patch("lilbee.data.ingest.sync", side_effect=fake_sync):
            events = [e async for e in handlers.sync_stream()]

        non_empty = [e for e in events if e]
        file_start_events = [e for e in non_empty if e.startswith("event: file_start")]
        assert len(file_start_events) >= 1
        data = json.loads(file_start_events[0].split("data: ")[1].strip())
        assert data["file"] == "b.txt"

    async def test_timeout_continue_when_no_progress(self):
        """Sync with no progress events exercises the TimeoutError continue branch."""
        sync_result = SyncResult()

        async def slow_sync(
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
            quiet=False,
            *,
            on_progress=None,
            cancel=None,
            started_by=None,
        ):
            await asyncio.sleep(0.2)  # force at least one timeout iteration
            return sync_result

        with patch("lilbee.data.ingest.sync", side_effect=slow_sync):
            events = [e async for e in handlers.sync_stream()]

        done_events = [e for e in events if e.startswith("event: done")]
        assert len(done_events) == 1

    async def test_cancel_sets_cancel_event(self, caplog):
        """Closing the sync_stream generator signals cancel to the sync task."""
        import threading

        barrier = threading.Event()
        captured_cancel: list[threading.Event] = []

        async def blocking_sync(
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
            quiet=False,
            *,
            on_progress=None,
            cancel=None,
            started_by=None,
        ):
            captured_cancel.append(cancel)
            if on_progress:
                from lilbee.runtime.progress import FileStartEvent

                on_progress(
                    "file_start", FileStartEvent(file="a.txt", total_files=1, current_file=1)
                )
            barrier.wait(timeout=2)
            return SyncResult()

        caplog.set_level(logging.INFO, logger="lilbee.server.handlers")
        with patch("lilbee.data.ingest.sync", side_effect=blocking_sync):
            gen = handlers.sync_stream()
            async for event in gen:
                if event and "file_start" in event:
                    await gen.aclose()
                    barrier.set()
                    break
            await asyncio.sleep(0.05)

        assert captured_cancel and captured_cancel[0].is_set()
        assert any("Sync stream cancelled by client" in r.message for r in caplog.records)


class TestAddFiles:
    async def test_stream_yields_events(self, isolated_env):
        """add_files_stream yields SSE events and a done event."""
        test_file = isolated_env / "documents" / "test.txt"
        test_file.write_text("test content")

        async def fake_sync(**kwargs):
            return SyncResult()

        with patch("lilbee.data.ingest.sync", side_effect=fake_sync):
            events = []
            async for event in handlers.add_files_stream([str(test_file)]):
                events.append(event)
            assert any("done" in e for e in events)

    async def test_done_frame_carries_the_held_out_files(self, isolated_env):
        """SyncSummary mirrors SyncResult; a field missing there drops the held-out
        list from the add response with no error to notice."""
        from lilbee.data.types import SkippedSource

        test_file = isolated_env / "documents" / "test.txt"
        test_file.write_text("test content", encoding="utf-8")

        async def fake_sync(**kwargs):
            return SyncResult(
                held_out=[SkippedSource(filename="scan.pdf", reason="OCR timed out after 300s")]
            )

        with patch("lilbee.data.ingest.sync", side_effect=fake_sync):
            events = [e async for e in handlers.add_files_stream([str(test_file)])]

        done = json.loads([e for e in events if e.startswith("event: done")][-1].split("data: ")[1])
        assert done["sync"]["held_out"] == [
            {"filename": "scan.pdf", "reason": "OCR timed out after 300s"}
        ]

    async def test_stream_emits_sentinel_on_sync_failure(self, isolated_env):
        """Sync failure emits one error frame and closes the stream without a done frame."""
        test_file = isolated_env / "documents" / "test.txt"
        test_file.write_text("test content")

        async def failing_sync(**kwargs):
            raise RuntimeError("sync blew up")

        with patch("lilbee.data.ingest.sync", side_effect=failing_sync):
            events = []
            async for event in handlers.add_files_stream([str(test_file)]):
                events.append(event)

        error_events = [e for e in events if e.startswith("event: error")]
        done_events = [e for e in events if e.startswith("event: done")]
        assert len(error_events) == 1
        assert "sync blew up" in error_events[0]
        # No done event when the task failed.
        assert done_events == []


class TestSyncStreamDoneDelivery:
    """Regression tests for the SSE drain race (bb-7enj)."""

    async def test_done_event_delivered_on_fast_completion(self):
        """A fast-completing sync still delivers its sync_done, then the done."""
        sync_result = SyncResult(added=["fast.txt"])

        async def instant_sync(
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
            quiet=False,
            *,
            on_progress=None,
            cancel=None,
            started_by=None,
        ):
            if on_progress:
                from lilbee.runtime.progress import EventType, SyncDoneEvent

                on_progress(
                    EventType.SYNC_DONE, SyncDoneEvent(added=1, updated=0, removed=0, failed=0)
                )
            return sync_result

        with patch("lilbee.data.ingest.sync", side_effect=instant_sync):
            events = [e async for e in handlers.sync_stream()]

        # The sync-emitted sync_done (counts) must be delivered, and the
        # handler-emitted done (SyncResult lists) must follow it.
        sync_done_events = [e for e in events if e.startswith("event: sync_done")]
        done_events = [e for e in events if e.startswith("event: done")]
        assert len(sync_done_events) == 1, f"expected 1 sync_done, got {sync_done_events}"
        assert len(done_events) == 1, f"expected 1 done event, got {done_events}"
        assert events.index(sync_done_events[0]) < events.index(done_events[0])

        counts_done = json.loads(sync_done_events[0].split("data: ")[1].strip())
        lists_done = json.loads(done_events[0].split("data: ")[1].strip())
        assert counts_done == {
            "added": 1,
            "updated": 0,
            "removed": 0,
            "failed": 0,
            "skipped": 0,
            "relocated": 0,
            "partial": 0,
        }
        assert lists_done["added"] == ["fast.txt"]

    async def test_done_event_delivered_on_noop_sync(self):
        """A sync with zero file changes still emits the done frame."""
        sync_result = SyncResult()  # empty: no added/updated/removed

        async def noop_sync(
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
            quiet=False,
            *,
            on_progress=None,
            cancel=None,
            started_by=None,
        ):
            if on_progress:
                from lilbee.runtime.progress import EventType, SyncDoneEvent

                on_progress(
                    EventType.SYNC_DONE, SyncDoneEvent(added=0, updated=0, removed=0, failed=0)
                )
            return sync_result

        with patch("lilbee.data.ingest.sync", side_effect=noop_sync):
            events = [e async for e in handlers.sync_stream()]

        sync_done_events = [e for e in events if e.startswith("event: sync_done")]
        done_events = [e for e in events if e.startswith("event: done")]
        assert len(sync_done_events) == 1
        assert len(done_events) == 1
        counts = json.loads(sync_done_events[0].split("data: ")[1].strip())
        assert counts == {
            "added": 0,
            "updated": 0,
            "removed": 0,
            "failed": 0,
            "skipped": 0,
            "relocated": 0,
            "partial": 0,
        }

    async def test_put_threadsafe_defers_enqueue_to_loop(self):
        """put_threadsafe schedules the enqueue on the loop instead of mutating
        the asyncio.Queue inline; even called from the loop thread the item is
        not present until a loop iteration runs."""
        from lilbee.server.handlers import SseStream

        sse = SseStream()
        sse.put_threadsafe("hello")
        # call_soon_threadsafe defers to a later iteration: a direct put_nowait
        # would have enqueued synchronously here.
        assert sse.queue.empty()
        await asyncio.sleep(0)
        assert sse.queue.get_nowait() == "hello"

    async def test_put_threadsafe_enqueues_from_worker_thread(self):
        """A producer on a worker thread reaches the loop's queue via the
        threadsafe handoff."""
        from lilbee.server.handlers import SseStream

        sse = SseStream()

        def producer() -> None:
            sse.put_threadsafe("hello")
            sse.put_threadsafe(None)

        await asyncio.to_thread(producer)

        received: list[str] = []
        while True:
            item = await sse.queue.get()
            if item is None:
                break
            received.append(item)
        assert received == ["hello"]

    async def test_drain_exits_cleanly_when_producer_raises(self):
        """A raising producer still enqueues the sentinel via finally so drain closes."""
        from lilbee.server.handlers import SseStream

        sse = SseStream()

        async def raising_producer():
            try:
                raise RuntimeError("boom")
            finally:
                sse.queue.put_nowait(None)

        task = asyncio.create_task(raising_producer())
        events = [e async for e in sse.drain(task, "raising")]
        assert events == []
        assert task.done()
        assert isinstance(task.exception(), RuntimeError)

    async def test_stream_reports_error_when_sync_raises(self):
        """If the sync coroutine raises, sync_stream emits an error SSE frame."""

        async def failing_sync(
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
            quiet=False,
            *,
            on_progress=None,
            cancel=None,
            started_by=None,
        ):
            raise RuntimeError("boom")

        with patch("lilbee.data.ingest.sync", side_effect=failing_sync):
            events = [e async for e in handlers.sync_stream()]

        error_events = [e for e in events if e.startswith("event: error")]
        done_events = [e for e in events if e.startswith("event: done")]
        assert len(error_events) == 1
        assert "boom" in error_events[0]
        # No done frame should be emitted when sync failed.
        assert done_events == []

    async def test_a_rebuild_the_embedder_cannot_serve_ends_in_the_plain_message(self):
        """A ProviderError from the rebuild reaches the stream as an error frame with its text."""
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        refused = ProviderError(
            "The embedding model is not available. Nothing was rebuilt.",
            kind=ProviderErrorKind.NOT_FOUND,
        )
        with patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=refused):
            events = [e async for e in handlers.sync_stream(force_rebuild=True)]

        error_events = [e for e in events if e.startswith("event: error")]
        assert len(error_events) == 1
        assert "The embedding model is not available" in error_events[0]
        assert "Nothing was rebuilt" in error_events[0]
        assert not [e for e in events if e.startswith("event: done")]

    async def test_force_rebuild_flag_reaches_sync(self):
        """sync_stream(force_rebuild=True) plumbs the flag through to ingest.sync."""
        sync_result = SyncResult(added=[])
        observed: dict[str, bool] = {}

        async def fake_sync(
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
            quiet=False,
            *,
            on_progress=None,
            cancel=None,
            started_by=None,
        ):
            observed["force_rebuild"] = force_rebuild
            return sync_result

        with patch("lilbee.data.ingest.sync", side_effect=fake_sync):
            _ = [e async for e in handlers.sync_stream(force_rebuild=True)]

        assert observed["force_rebuild"] is True

    async def test_force_rebuild_defaults_to_false(self):
        """sync_stream() with no arguments leaves the existing incremental sync semantics."""
        sync_result = SyncResult(added=[])
        observed: dict[str, bool] = {}

        async def fake_sync(
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
            quiet=False,
            *,
            on_progress=None,
            cancel=None,
            started_by=None,
        ):
            observed["force_rebuild"] = force_rebuild
            return sync_result

        with patch("lilbee.data.ingest.sync", side_effect=fake_sync):
            _ = [e async for e in handlers.sync_stream()]

        assert observed["force_rebuild"] is False

    async def test_retry_skipped_flag_reaches_sync(self):
        """sync_stream(retry_skipped=True) plumbs the flag through to ingest.sync."""
        sync_result = SyncResult(added=[])
        observed: dict[str, bool] = {}

        async def fake_sync(
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
            quiet=False,
            *,
            on_progress=None,
            cancel=None,
            started_by=None,
        ):
            observed["retry_skipped"] = retry_skipped
            return sync_result

        with patch("lilbee.data.ingest.sync", side_effect=fake_sync):
            _ = [e async for e in handlers.sync_stream(retry_skipped=True)]

        assert observed["retry_skipped"] is True

    async def test_prune_ignored_flag_reaches_sync(self):
        """sync_stream(prune_ignored=True) plumbs the flag through to ingest.sync."""
        sync_result = SyncResult(added=[])
        observed: dict[str, bool] = {}

        async def fake_sync(
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
            quiet=False,
            *,
            on_progress=None,
            cancel=None,
            started_by=None,
        ):
            observed["prune_ignored"] = prune_ignored
            return sync_result

        with patch("lilbee.data.ingest.sync", side_effect=fake_sync):
            _ = [e async for e in handlers.sync_stream(prune_ignored=True)]

        assert observed["prune_ignored"] is True

    async def test_ocr_timeout_reaches_the_effective_ocr_config(self):
        """sync_stream(ocr_timeout=...) overrides the per-page OCR timeout for the sync."""
        from lilbee.data.extract.document import _effective_ocr_timeout

        sync_result = SyncResult(added=[])
        observed: dict[str, float] = {}

        async def fake_sync(
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
            quiet=False,
            *,
            on_progress=None,
            cancel=None,
            started_by=None,
        ):
            observed["ocr_timeout"] = _effective_ocr_timeout()
            return sync_result

        with patch("lilbee.data.ingest.sync", side_effect=fake_sync):
            _ = [e async for e in handlers.sync_stream(ocr_timeout=17.0)]

        assert observed["ocr_timeout"] == 17.0

    @pytest.mark.parametrize(
        ("ocr", "expected"),
        [(OcrMode.OFF, OcrBackendUsed.NONE), (OcrMode.ALL, OcrBackendUsed.VISION)],
    )
    async def test_a_request_ocr_applies_to_that_sync_only(self, ocr, expected):
        """A request's ocr beats the setting for that sync and leaves the setting alone."""
        from lilbee.data.extract.document import ocr_backend

        cfg.vision_model = _VISION_REF
        cfg.ocr = OcrMode.AUTO
        observed: list[OcrBackendUsed] = []

        async def fake_sync(*_args, **_kwargs):
            observed.append(ocr_backend())
            return SyncResult(added=[])

        with patch("lilbee.data.ingest.sync", side_effect=fake_sync):
            _ = [e async for e in handlers.sync_stream(ocr=ocr)]

        assert observed == [expected]
        assert ocr_backend() is OcrBackendUsed.VISION
        assert cfg.ocr is OcrMode.AUTO


class TestDrainFallback:
    async def test_drain_exits_when_task_done_without_sentinel(self):
        """drain() exits cleanly when a task finishes with no sentinel."""
        from lilbee.server.handlers import SseStream

        sse = SseStream()

        async def quiet_producer():
            # Never emits anything; simulates a crashed or misbehaving producer.
            return None

        task = asyncio.create_task(quiet_producer())
        events = [e async for e in sse.drain(task, "no-sentinel test")]
        assert events == []
        assert task.done()


class TestDrainHeartbeat:
    """Root cause for obsidian-lilbee-v8y: a long-running producer (vision OCR
    on an image-heavy PDF) keeps the queue empty for longer than the plugin's
    120s STREAM_IDLE_TIMEOUT_MS, so drain() must emit heartbeat events while
    the producer is alive but silent."""

    async def test_heartbeat_emitted_while_queue_idle(self):
        """drain() emits heartbeat events while the producer is silent."""
        from lilbee.server.handlers import SseStream

        cfg.sse_heartbeat_interval = 0.05
        sse = SseStream()

        async def slow_producer():
            await asyncio.sleep(0.25)
            sse.queue.put_nowait("event: progress\ndata: {}\n\n")
            sse.queue.put_nowait(None)

        task = asyncio.create_task(slow_producer())
        events = [e async for e in sse.drain(task, "slow")]

        heartbeats = [e for e in events if e.startswith("event: heartbeat")]
        progress = [e for e in events if e.startswith("event: progress")]
        assert heartbeats, "expected at least one heartbeat while producer was idle"
        assert progress == ["event: progress\ndata: {}\n\n"]
        # Heartbeat payload must be JSON with a monotonic timestamp.
        ts_payload = json.loads(heartbeats[0].split("data: ")[1].strip())
        assert isinstance(ts_payload.get("ts"), int | float)

    async def test_heartbeat_disabled_when_interval_is_zero(self):
        """``cfg.sse_heartbeat_interval == 0`` opts out of heartbeats."""
        from lilbee.server.handlers import SseStream

        cfg.sse_heartbeat_interval = 0.0
        sse = SseStream()

        async def slow_producer():
            await asyncio.sleep(0.25)
            sse.queue.put_nowait(None)

        task = asyncio.create_task(slow_producer())
        events = [e async for e in sse.drain(task, "disabled")]
        assert not any(e.startswith("event: heartbeat") for e in events)

    async def test_heartbeat_skipped_when_producer_emits_faster_than_interval(self):
        """A chatty producer never triggers a heartbeat."""
        from lilbee.server.handlers import SseStream

        cfg.sse_heartbeat_interval = 5.0
        sse = SseStream()

        async def chatty_producer():
            for i in range(3):
                sse.queue.put_nowait(f'event: progress\ndata: {{"i": {i}}}\n\n')
                await asyncio.sleep(0.01)
            sse.queue.put_nowait(None)

        task = asyncio.create_task(chatty_producer())
        events = [e async for e in sse.drain(task, "chatty")]

        heartbeats = [e for e in events if e.startswith("event: heartbeat")]
        assert heartbeats == []
        progress = [e for e in events if e.startswith("event: progress")]
        assert len(progress) == 3


class TestSseEventQueue:
    """The per-stream queue stays bounded: progress sheds, lifecycle always lands."""

    def _progress_payload(self, i: int) -> str:
        return f'event: file_done\ndata: {{"i": {i}}}\n\n'

    async def test_queue_stays_bounded_under_fast_producer(self):
        from lilbee.runtime.progress import EventType
        from lilbee.server.handlers.sse import SseEventQueue

        queue = SseEventQueue(max_events=10)
        for i in range(1000):
            queue.put_event_nowait(self._progress_payload(i), EventType.FILE_DONE)
        assert queue.qsize() == 10
        assert queue.dropped_events == 990

    async def test_plan_progress_sheds_under_pressure(self):
        from lilbee.runtime.progress import EventType
        from lilbee.server.handlers.sse import SseEventQueue

        queue = SseEventQueue(max_events=5)
        for i in range(100):
            queue.put_event_nowait(self._progress_payload(i), EventType.PLAN_PROGRESS)
        assert queue.qsize() == 5
        assert queue.dropped_events == 95

    async def test_oldest_progress_dropped_first(self):
        from lilbee.runtime.progress import EventType
        from lilbee.server.handlers.sse import SseEventQueue

        queue = SseEventQueue(max_events=3)
        for i in range(5):
            queue.put_event_nowait(self._progress_payload(i), EventType.FILE_DONE)
        kept = [queue.get_nowait() for _ in range(3)]
        # The two oldest were shed; the freshest progress survives.
        assert kept == [self._progress_payload(i) for i in (2, 3, 4)]

    async def test_terminal_event_always_delivered_when_full(self):
        from lilbee.runtime.progress import EventType
        from lilbee.server.handlers.sse import SseEventQueue

        queue = SseEventQueue(max_events=5)
        for i in range(50):
            queue.put_event_nowait(self._progress_payload(i), EventType.FILE_DONE)
        done_payload = 'event: done\ndata: {"added": 50}\n\n'
        queue.put_event_nowait(done_payload, EventType.SYNC_DONE)
        queue.put_nowait(None)

        drained: list[str | None] = []
        while not queue.empty():
            drained.append(queue.get_nowait())
        assert done_payload in drained
        assert drained[-1] is None
        # The bound held: an old progress event made room for each arrival.
        assert len(drained) <= 7

    async def test_sentinel_never_evicted_by_progress(self):
        from lilbee.runtime.progress import EventType
        from lilbee.server.handlers.sse import SseEventQueue

        queue = SseEventQueue(max_events=2)
        queue.put_nowait(None)
        for i in range(10):
            queue.put_event_nowait(self._progress_payload(i), EventType.FILE_DONE)
        assert queue.get_nowait() is None

    def _download_progress_payload(self, i: int) -> str:
        return f'event: progress\ndata: {{"current": {i}, "total": 100}}\n\n'

    async def test_download_progress_sheds_under_pressure(self):
        from lilbee.runtime.progress import SseEvent
        from lilbee.server.handlers.sse import SseEventQueue

        queue = SseEventQueue(max_events=5)
        for i in range(100):
            queue.put_event_nowait(self._download_progress_payload(i), SseEvent.PROGRESS)
        assert queue.qsize() == 5
        assert queue.dropped_events == 95

    async def test_download_done_and_error_always_delivered_when_full(self):
        from lilbee.runtime.progress import SseEvent
        from lilbee.server.handlers.sse import SseEventQueue, sse_error

        queue = SseEventQueue(max_events=3)
        for i in range(30):
            queue.put_event_nowait(self._download_progress_payload(i), SseEvent.PROGRESS)
        error_payload = sse_error("download failed")
        queue.put_nowait(error_payload)
        queue.put_nowait(None)
        drained = [queue.get_nowait() for _ in range(queue.qsize())]
        assert error_payload in drained
        assert drained[-1] is None

    async def test_non_droppable_progress_event_types_always_land(self):
        from lilbee.runtime.progress import EventType
        from lilbee.server.handlers.sse import SseEventQueue

        queue = SseEventQueue(max_events=2)
        for i in range(4):
            queue.put_event_nowait(self._progress_payload(i), EventType.FILE_DONE)
        crawl_done = 'event: crawl_done\ndata: {"pages_crawled": 1}\n\n'
        queue.put_event_nowait(crawl_done, EventType.CRAWL_DONE)
        drained = [queue.get_nowait() for _ in range(queue.qsize())]
        assert crawl_done in drained

    async def test_wiki_page_sheds_under_backpressure_while_wiki_phase_lands(self):
        from lilbee.runtime.progress import EventType
        from lilbee.server.handlers.sse import SseEventQueue

        queue = SseEventQueue(max_events=2)
        for i in range(10):
            queue.put_event_nowait(f'event: wiki_page\ndata: {{"i": {i}}}\n\n', EventType.WIKI_PAGE)
        assert queue.qsize() == 2
        phase = 'event: wiki_phase\ndata: {"phase": "index"}\n\n'
        queue.put_event_nowait(phase, EventType.WIKI_PHASE)
        drained = [queue.get_nowait() for _ in range(queue.qsize())]
        assert phase in drained

    async def test_analyze_progress_sheds_under_backpressure(self):
        from lilbee.runtime.progress import EventType
        from lilbee.server.handlers.sse import SseEventQueue

        queue = SseEventQueue(max_events=2)
        for i in range(10):
            queue.put_event_nowait(f'event: analyze\ndata: {{"done": {i}}}\n\n', EventType.ANALYZE)
        assert queue.qsize() == 2
        assert queue.dropped_events == 8

    async def test_concept_progress_sheds_under_backpressure(self):
        from lilbee.runtime.progress import EventType
        from lilbee.server.handlers.sse import SseEventQueue

        queue = SseEventQueue(max_events=2)
        for i in range(10):
            queue.put_event_nowait(
                f'event: concept_progress\ndata: {{"done": {i}}}\n\n', EventType.CONCEPT_PROGRESS
            )
        assert queue.qsize() == 2
        assert queue.dropped_events == 8

    @pytest.mark.parametrize(
        "event_type",
        ["SYNC_DONE", "CRAWL_DONE", "WIKI_PHASE"],
    )
    async def test_an_undroppable_event_lands_with_nothing_left_to_shed(self, event_type):
        """A queue holding only undroppable events offers no victim, so a type
        wrongly classed as sheddable is discarded here. Filling with progress
        instead lets either path find room, which is why the sibling cases
        cannot tell the two classifications apart. SYNC_DONE is the one that
        leaves the CLI and TUI short of their final count if it goes."""
        from lilbee.runtime.progress import EventType
        from lilbee.server.handlers.sse import SseEventQueue

        kind = getattr(EventType, event_type)
        queue = SseEventQueue(max_events=2)
        for i in range(2):
            queue.put_nowait(f'event: token\ndata: {{"i": {i}}}\n\n')
        payload = f"event: {kind.value}\ndata: {{}}\n\n"
        queue.put_event_nowait(payload, kind)
        drained = [queue.get_nowait() for _ in range(queue.qsize())]
        assert payload in drained

    async def test_eviction_scans_past_an_undroppable_head(self):
        """The head is undroppable and a sheddable page sits behind it. Checking
        only the head would report nothing to shed and drop the incoming page,
        which is the regression the scan was written for."""
        from lilbee.runtime.progress import EventType
        from lilbee.server.handlers.sse import SseEventQueue

        queue = SseEventQueue(max_events=2)
        head = 'event: crawl_done\ndata: {"i": 0}\n\n'
        queue.put_event_nowait(head, EventType.CRAWL_DONE)
        queue.put_event_nowait('event: wiki_page\ndata: {"i": 1}\n\n', EventType.WIKI_PAGE)
        newest = 'event: wiki_page\ndata: {"i": 2}\n\n'
        queue.put_event_nowait(newest, EventType.WIKI_PAGE)
        drained = [queue.get_nowait() for _ in range(queue.qsize())]
        assert head in drained
        assert newest in drained

    async def test_callback_routes_progress_through_shedding_path(self):
        from lilbee.runtime.progress import EventType, FileDoneEvent
        from lilbee.server.handlers import SseStream
        from lilbee.server.handlers.sse import SseEventQueue

        sse = SseStream()
        assert isinstance(sse.queue, SseEventQueue)
        sse.callback(EventType.FILE_DONE, FileDoneEvent(file="a.md", status="ok", chunks=1))
        payload = sse.queue.get_nowait()
        assert payload is not None
        assert payload.startswith("event: file_done")

    @pytest.mark.parametrize(
        ("event_type", "event", "wire"),
        [
            pytest.param(
                "OCR_START",
                {"file": "scan.pdf", "total_pages": 8},
                'event: ocr_start\ndata: {"file": "scan.pdf", "total_pages": 8}\n\n',
                id="ocr-start",
            ),
            pytest.param(
                "EXTRACT",
                {"file": "scan.pdf", "page": 8, "total_pages": 8, "ocr_backend": "tesseract"},
                "event: extract\ndata: "
                '{"file": "scan.pdf", "page": 8, "total_pages": 8, "ocr_backend": "tesseract"}\n\n',
                id="extract-names-the-backend",
            ),
        ],
    )
    async def test_ocr_progress_wire_format_is_pinned(self, event_type, event, wire):
        """The event names and fields clients such as the Obsidian plugin read."""
        from lilbee.runtime.progress import EventType, ExtractEvent, OcrStartEvent
        from lilbee.server.handlers import SseStream

        model = {"OCR_START": OcrStartEvent, "EXTRACT": ExtractEvent}[event_type]
        sse = SseStream()
        sse.callback(EventType[event_type], model(**event))
        assert sse.queue.get_nowait() == wire

    async def test_callback_from_worker_thread_routes_threadsafe(self):
        from lilbee.runtime.progress import EventType, FileDoneEvent
        from lilbee.server.handlers import SseStream

        sse = SseStream()
        await asyncio.to_thread(
            sse.callback, EventType.FILE_DONE, FileDoneEvent(file="a.md", status="ok", chunks=1)
        )
        await asyncio.sleep(0)  # let call_soon_threadsafe land
        payload = sse.queue.get_nowait()
        assert payload is not None
        assert payload.startswith("event: file_done")

    async def test_drain_still_sees_all_events_under_capacity(self):
        from lilbee.runtime.progress import EventType
        from lilbee.server.handlers import SseStream

        cfg.sse_heartbeat_interval = 0.0
        sse = SseStream()

        async def producer():
            sse.queue.put_event_nowait(self._progress_payload(1), EventType.FILE_DONE)
            sse.queue.put_nowait(None)

        task = asyncio.create_task(producer())
        events = [e async for e in sse.drain(task, "bounded")]
        assert events == [self._progress_payload(1)]


class TestListModels:
    @patch("lilbee.server.handlers.models.get_services")
    async def test_returns_catalogs(self, mock_get_mm):
        installed = "Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"
        mock_get_mm.return_value.model_manager.list_installed.return_value = [installed]
        result = await handlers.list_models()

        assert result.chat.active == cfg.chat_model
        assert isinstance(result.chat.catalog, list)
        assert len(result.chat.catalog) > 0
        assert installed in result.chat.installed

    @patch("lilbee.server.handlers.models.get_services")
    async def test_installed_flag_in_catalog(self, mock_get_mm):
        installed = "tiny/Tiny-1B-GGUF/tiny-1b-Q4_K_M.gguf"
        mock_get_mm.return_value.model_manager.list_installed.return_value = [installed]
        result = await handlers.list_models()

        catalog = result.chat.catalog
        installed_entry = next(m for m in catalog if "Tiny 1B" in m.name)
        assert installed_entry.installed is True

        other_entry = next(m for m in catalog if "Mid 8B" in m.name)
        assert other_entry.installed is False

    @patch("lilbee.server.handlers.models.get_services")
    async def test_reranker_installed_detected_via_registry(self, mock_get_mm):
        """Rerankers install as GGUFs like chat/embedding; the ref match marks them installed."""

        bge = PICKS_RERANK[0]
        mock_get_mm.return_value.model_manager.list_installed.return_value = [bge.ref]
        result = await handlers.list_models()
        bge_entry = next(m for m in result.reranker.catalog if bge.display_name in m.name)
        assert bge_entry.installed is True

    @patch("lilbee.server.handlers.models.get_services")
    async def test_embedding_installed_detected_via_registry(self, mock_get_mm):
        """Embedding installs surface via the same registry path as chat/reranker."""

        entry = PICKS_EMBEDDING[0]
        mock_get_mm.return_value.model_manager.list_installed.return_value = [entry.ref]
        result = await handlers.list_models()
        embed_entry = next(m for m in result.embedding.catalog if entry.display_name in m.name)
        assert embed_entry.installed is True

    @patch("lilbee.server.handlers.models.get_services")
    async def test_returns_vision_and_reranker_sections(self, mock_get_mm):
        """list_models exposes chat, embedding, vision, and reranker catalogs."""
        mock_get_mm.return_value.model_manager.list_installed.return_value = []
        cfg.vision_model = ""
        cfg.reranker_model = ""
        result = await handlers.list_models()

        assert result.vision.active == ""
        assert result.reranker.active == ""
        assert len(result.vision.catalog) > 0
        assert len(result.reranker.catalog) > 0
        assert result.embedding.active == cfg.embedding_model
        assert len(result.embedding.catalog) > 0


class TestSetChatModel:
    async def test_updates_config_and_persists(self, tmp_path, mock_svc):
        mock_svc.provider.list_models.return_value = [_CHAT_REF]
        result = await handlers.set_chat_model(_CHAT_REF)
        assert result.model == _CHAT_REF
        assert cfg.chat_model == _CHAT_REF

    async def test_rejects_unavailable_model(self, tmp_path, mock_svc):
        mock_svc.provider.list_models.return_value = [_CHAT_REF]
        with pytest.raises(ValueError, match="not available"):
            await handlers.set_chat_model("org/Nonexistent-GGUF/none.gguf")

    async def test_accepts_ollama_prefixed_ref(self, tmp_path, mock_svc):
        """``ollama/<name>:tag`` is accepted verbatim when the backend reports it."""
        mock_svc.provider.list_models.return_value = ["ollama/qwen3:0.6b"]
        result = await handlers.set_chat_model("ollama/qwen3:0.6b")
        assert result.model == "ollama/qwen3:0.6b"
        assert cfg.chat_model == "ollama/qwen3:0.6b"

    async def test_resolves_bare_repo_to_installed_quant(self, tmp_path, mock_svc):
        """Bare ``hf_repo`` resolves to whichever quant of that repo is installed."""
        mock_svc.provider.list_models.return_value = [_CHAT_REF]
        result = await handlers.set_chat_model("tiny/Tiny-1B-GGUF")
        assert result.model == _CHAT_REF
        assert cfg.chat_model == _CHAT_REF

    async def test_bare_repo_with_two_quants_resolves_deterministically(self, tmp_path, mock_svc):
        """With several quants installed, the alphabetically-first ref wins."""
        other = "tiny/Tiny-1B-GGUF/tiny-1b-Q2_K.gguf"
        mock_svc.provider.list_models.return_value = [_CHAT_REF, other]
        result = await handlers.set_chat_model("tiny/Tiny-1B-GGUF")
        assert result.model == other

    async def test_resolves_bare_non_featured_repo_to_installed_quant(self, tmp_path, mock_svc):
        """A bare repo outside the featured catalog resolves via the registry.

        This is the post-pull activation path for catalog-search models: the
        client falls back to the bare repo and the server finds the quant the
        pull installed.
        """
        custom = install_fake_model("org/Search-Hit-GGUF", "search-hit-Q4_K_M.gguf", task="chat")
        mock_svc.provider.list_models.return_value = [custom]
        mock_svc.registry.installed_ref_for_repo.return_value = custom
        result = await handlers.set_chat_model("org/Search-Hit-GGUF")
        assert result.model == custom
        assert cfg.chat_model == custom

    async def test_bare_repo_not_routable_stays_rejected(self, tmp_path, mock_svc):
        """An installed quant the provider doesn't list is not activated."""
        custom = install_fake_model("org/Search-Hit-GGUF", "search-hit-Q4_K_M.gguf", task="chat")
        mock_svc.provider.list_models.return_value = []
        mock_svc.registry.installed_ref_for_repo.return_value = custom
        with pytest.raises(ValueError, match="not available"):
            await handlers.set_chat_model("org/Search-Hit-GGUF")

    async def test_accepts_installed_out_of_catalog_chat_model(self, tmp_path, mock_svc):
        """A non-featured chat model installed locally IS assignable to chat_model.

        Featured is a discovery overlay, not an admission check, so any
        chat model the user has pulled (e.g. via ``lilbee model pull``)
        should be accepted for the chat role.
        """
        custom = install_fake_model("org/Custom-GGUF", "custom.gguf", task="chat")
        mock_svc.provider.list_models.return_value = [custom]
        result = await handlers.set_chat_model(custom)
        assert result.model == custom
        assert cfg.chat_model == custom

    async def test_rejects_vision_model_on_chat_endpoint(self, tmp_path, mock_svc):
        """Setting a vision-task model on the chat endpoint returns 422 semantics."""
        mock_svc.provider.list_models.return_value = [_VISION_REF]
        with pytest.raises(ValueError, match="not chat"):
            await handlers.set_chat_model(_VISION_REF)

    async def test_rejects_unparseable_ref(self, tmp_path, mock_svc):
        """An unparseable bare ``name:tag`` errors with the standard not-available message."""
        mock_svc.provider.list_models.return_value = [_CHAT_REF]
        with pytest.raises(ValueError, match="not available"):
            await handlers.set_chat_model("qwen3:0.6b")

    async def test_provider_prefixed_bare_form_resolves_via_parse(self, tmp_path, mock_svc):
        """An ``ollama/<name>`` whose bare form the backend lists is accepted verbatim.

        The backend reports the bare ``qwen3:0.6b``; the prefixed selection
        keeps its ``ollama/`` routing prefix (rather than collapsing to the
        bare name), so validation skips the native catalog/installed check,
        the same path the TUI takes when persisting an Ollama selection.
        """
        mock_svc.provider.list_models.return_value = ["qwen3:0.6b"]
        result = await handlers.set_chat_model("ollama/qwen3:0.6b")
        assert result.model == "ollama/qwen3:0.6b"
        assert cfg.chat_model == "ollama/qwen3:0.6b"

    async def test_accepts_frontier_ref(self, tmp_path, mock_svc):
        """A discovered frontier ref (``gemini/gemini-2.0-flash``) is selectable.

        Frontier models surface through ``discover_api_models`` (a per-key
        listing), NOT ``provider.list_models()``, so the bare name is absent
        from the routable set the validator checks. The ref is accepted because
        the Gemini key is configured (the SDK validates the exact name at call
        time), and the ``gemini/`` prefix is persisted verbatim so it routes to
        the provider. (The bare name is deliberately NOT in ``list_models`` here
        so the test exercises the real path rather than a happy-path mock.)
        """
        cfg.gemini_api_key = "test-gemini-key"
        mock_svc.provider.list_models.return_value = [_CHAT_REF]
        result = await handlers.set_chat_model("gemini/gemini-2.0-flash")
        assert result.model == "gemini/gemini-2.0-flash"
        assert cfg.chat_model == "gemini/gemini-2.0-flash"

    async def test_rejects_frontier_ref_without_key(self, tmp_path, mock_svc):
        """A frontier ref is not routable when the provider's key is unset."""
        cfg.gemini_api_key = ""
        mock_svc.provider.list_models.return_value = [_CHAT_REF]
        with pytest.raises(ValueError, match="not available"):
            await handlers.set_chat_model("gemini/gemini-2.0-flash")


class TestHostedCatalogEntries:
    def test_catalog_entry_response_hosted_fields(self) -> None:
        from lilbee.catalog.types import KeyStatus, ModelSource, ModelTask
        from lilbee.server.models import CatalogEntryResponse

        e = CatalogEntryResponse(
            hf_repo="gemini/gemini-2.0-flash",
            gguf_filename="",
            task=ModelTask.CHAT,
            display_name="gemini-2.0-flash",
            param_count="",
            size_gb=0,
            min_ram_gb=0,
            description="",
            quality_tier="",
            featured=False,
            downloads=0,
            installed=True,
            source=ModelSource.FRONTIER,
            provider="Gemini",
            key_status=KeyStatus.READY,
        )
        assert e.provider == "Gemini"
        assert e.key_status == KeyStatus.READY
        native = CatalogEntryResponse(
            hf_repo="r",
            gguf_filename="f",
            task=ModelTask.CHAT,
            display_name="d",
            param_count="",
            size_gb=1,
            min_ram_gb=1,
            description="",
            quality_tier="",
            featured=False,
            downloads=0,
            installed=False,
            source=ModelSource.NATIVE,
        )
        assert native.provider == "" and native.key_status is None

    def test_hosted_entry_from_remote_frontier(self) -> None:
        from lilbee.catalog.types import KeyStatus, ModelSource, ModelTask
        from lilbee.modelhub.model_manager.types import RemoteModel
        from lilbee.providers.model_ref import format_remote_ref
        from lilbee.server.handlers.models import _hosted_entry

        rm = RemoteModel(
            name="gemini-2.0-flash",
            task=ModelTask.CHAT,
            family="",
            parameter_size="",
            provider="Gemini",
        )
        row = _hosted_entry(rm, ModelSource.FRONTIER)
        assert row.source == ModelSource.FRONTIER
        assert row.hf_repo == format_remote_ref("gemini-2.0-flash", "Gemini")
        assert row.display_name == "gemini-2.0-flash"
        assert row.provider == "Gemini"
        assert row.key_status == KeyStatus.READY
        assert row.installed is True and row.fit is None and row.size_gb == 0

    def test_hosted_entry_from_remote_ollama(self) -> None:
        from lilbee.catalog.types import ModelSource, ModelTask
        from lilbee.modelhub.model_manager.types import RemoteModel
        from lilbee.server.handlers.models import _hosted_entry

        rm = RemoteModel(
            name="llama3.1:8b",
            task=ModelTask.CHAT,
            family="llama",
            parameter_size="8B",
            provider="Ollama",
        )
        row = _hosted_entry(rm, ModelSource.OLLAMA)
        assert row.source == ModelSource.OLLAMA
        assert row.key_status is None and row.provider == "Ollama"

    async def test_collect_hosted_entries(self, monkeypatch) -> None:
        import lilbee.server.handlers.models as h
        from lilbee.catalog.types import ModelSource, ModelTask
        from lilbee.modelhub.model_manager.types import RemoteModel

        h._hosted_cache.clear()
        monkeypatch.setattr(
            h,
            "discover_api_models",
            lambda: {
                "Gemini": [
                    RemoteModel(
                        name="gemini-2.0-flash",
                        task=ModelTask.CHAT,
                        family="",
                        parameter_size="",
                        provider="Gemini",
                    )
                ]
            },
        )
        monkeypatch.setattr(
            h,
            "classify_all_remote_models",
            lambda *a, **k: [
                RemoteModel(
                    name="llama3.1:8b",
                    task=ModelTask.CHAT,
                    family="llama",
                    parameter_size="8B",
                    provider="Ollama",
                ),
                RemoteModel(
                    name="nomic-embed",
                    task=ModelTask.EMBEDDING,
                    family="nomic-bert",
                    parameter_size="",
                    provider="Ollama",
                ),
            ],
        )
        chat = await h._collect_hosted_entries(task=ModelTask.CHAT, search="")
        sources = {(r.display_name, r.source) for r in chat}
        assert ("gemini-2.0-flash", ModelSource.FRONTIER) in sources
        assert ("llama3.1:8b", ModelSource.OLLAMA) in sources
        assert all(r.task == ModelTask.CHAT for r in chat)
        assert ("nomic-embed", ModelSource.OLLAMA) not in sources
        searched = await h._collect_hosted_entries(task=ModelTask.CHAT, search="gemini")
        assert {r.display_name for r in searched} == {"gemini-2.0-flash"}

    async def test_collect_hosted_entries_no_task_filter(self, monkeypatch) -> None:
        import lilbee.server.handlers.models as h
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.model_manager.types import RemoteModel

        h._hosted_cache.clear()
        monkeypatch.setattr(h, "discover_api_models", lambda: {})
        monkeypatch.setattr(
            h,
            "classify_all_remote_models",
            lambda *a, **k: [
                RemoteModel(
                    name="nomic-embed",
                    task=ModelTask.EMBEDDING,
                    family="nomic-bert",
                    parameter_size="",
                    provider="Ollama",
                )
            ],
        )
        rows = await h._collect_hosted_entries(task=None, search="")
        assert {r.display_name for r in rows} == {"nomic-embed"}

    async def test_collect_hosted_entries_uses_cache(self, monkeypatch) -> None:
        import lilbee.server.handlers.models as h
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.model_manager.types import RemoteModel

        h._hosted_cache.clear()
        calls = {"n": 0}

        def _discover():
            calls["n"] += 1
            return {
                "Gemini": [
                    RemoteModel(
                        name="gemini-2.0-flash",
                        task=ModelTask.CHAT,
                        family="",
                        parameter_size="",
                        provider="Gemini",
                    )
                ]
            }

        monkeypatch.setattr(h, "discover_api_models", _discover)
        monkeypatch.setattr(h, "classify_all_remote_models", lambda *a, **k: [])
        await h._collect_hosted_entries(task=ModelTask.CHAT, search="")
        await h._collect_hosted_entries(task=ModelTask.CHAT, search="")
        assert calls["n"] == 1

    def test_discover_hosted_sync_stamps_lm_studio_source(self, monkeypatch) -> None:
        """When the backend is LM Studio, local rows carry the LM_STUDIO source."""
        import lilbee.server.handlers.models as h
        from lilbee.catalog.types import ModelSource, ModelTask
        from lilbee.modelhub.model_manager.types import RemoteModel

        monkeypatch.setattr(h.cfg, "lm_studio_base_url", "http://localhost:1234/v1")
        monkeypatch.setattr(h, "discover_api_models", lambda: {})
        monkeypatch.setattr(
            h,
            "classify_all_remote_models",
            lambda *a, **k: [
                RemoteModel(
                    name="qwen2.5-coder",
                    task=ModelTask.CHAT,
                    family="",
                    parameter_size="",
                    provider="LM Studio",
                )
            ],
        )
        rows = h._discover_hosted_sync()
        assert [(r.display_name, r.source) for r in rows] == [
            ("qwen2.5-coder", ModelSource.LM_STUDIO)
        ]

    def test_discover_hosted_sync_unknown_provider_uses_generic_remote(self, monkeypatch) -> None:
        """A row whose provider label maps to no known local server stays generic REMOTE.

        Matches the fallback get_source and the CLI use for an undetected server.
        """
        import lilbee.server.handlers.models as h
        from lilbee.catalog.types import ModelSource, ModelTask
        from lilbee.modelhub.model_manager.types import RemoteModel

        monkeypatch.setattr(h.cfg, "ollama_base_url", "http://my-host.internal:9000")
        monkeypatch.setattr(h, "discover_api_models", lambda: {})
        monkeypatch.setattr(
            h,
            "classify_all_remote_models",
            lambda *a, **k: [
                RemoteModel(
                    name="custom-model",
                    task=ModelTask.CHAT,
                    family="",
                    parameter_size="",
                    provider="Remote",
                )
            ],
        )
        rows = h._discover_hosted_sync()
        assert rows[0].source == ModelSource.REMOTE


class TestModelsCatalog:
    @pytest.fixture(autouse=True)
    def _no_hosted_discovery(self, monkeypatch):
        """Native-only by default: stub discovery empty + clear the hosted cache.

        Individual tests that exercise hosted rows re-monkeypatch these.
        """
        import lilbee.server.handlers.models as h

        h._hosted_cache.clear()
        monkeypatch.setattr(h, "discover_api_models", lambda: {})
        monkeypatch.setattr(h, "classify_all_remote_models", lambda *a, **k: [])

    @staticmethod
    def _manifest(hf_repo: str, gguf_filename: str, task: str = "chat"):
        from lilbee.modelhub.registry import ModelManifest

        return ModelManifest(
            hf_repo=hf_repo,
            gguf_filename=gguf_filename,
            size_bytes=1,
            task=task,
            downloaded_at="2026-01-01T00:00:00+00:00",
        )

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_includes_hosted_on_first_page(self, mock_get_catalog, mock_svc, monkeypatch):
        import lilbee.server.handlers.models as h
        from lilbee.catalog import CatalogResult
        from lilbee.catalog.types import ModelSource, ModelTask
        from lilbee.modelhub.model_manager.types import RemoteModel

        mock_get_catalog.return_value = CatalogResult(total=None, limit=20, offset=0, models=[])
        mock_svc.registry.list_installed.return_value = []
        h._hosted_cache.clear()
        monkeypatch.setattr(
            h,
            "discover_api_models",
            lambda: {
                "Gemini": [
                    RemoteModel(
                        name="gemini-2.0-flash",
                        task=ModelTask.CHAT,
                        family="",
                        parameter_size="",
                        provider="Gemini",
                    )
                ]
            },
        )
        resp = await handlers.models_catalog(task="chat")
        frontier = [m for m in resp.models if m.source == ModelSource.FRONTIER]
        assert frontier and frontier[0].display_name == "gemini-2.0-flash"
        assert frontier[0].key_status == "ready"
        # The browse total is unknown; clients page on has_more.
        assert resp.total is None
        assert resp.has_more is False

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_mixed_page_of_native_and_hosted_rows_reports_no_total(
        self, mock_get_catalog, mock_svc, monkeypatch
    ):
        """A mixed page of native and hosted rows reports no total on browse."""
        from conftest import make_test_catalog_model
        from lilbee.catalog import CatalogResult

        natives = [
            make_test_catalog_model(name="Small", size_gb=2.0),
            make_test_catalog_model(name="Unmeasured", size_gb=0.0),
        ]
        mock_get_catalog.return_value = CatalogResult(
            total=None, limit=20, offset=0, models=natives, has_more=False
        )
        mock_svc.registry.list_installed.return_value = []
        self._stub_frontier(monkeypatch, "gemini-2.0-flash", "gemini-2.0-pro")
        resp = await handlers.models_catalog(task="chat", max_fit="fits")
        assert len(resp.models) == 4
        assert resp.total is None
        assert resp.has_more is False

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_browse_total_is_none_on_every_page(
        self, mock_get_catalog, mock_svc, monkeypatch
    ):
        """The browse total is unknown, so both pages report none and agree."""
        from lilbee.catalog import CatalogResult

        mock_get_catalog.return_value = CatalogResult(
            total=None, limit=20, offset=0, models=[], has_more=True
        )
        mock_svc.registry.list_installed.return_value = []
        first = await handlers.models_catalog(task="chat", limit=20, offset=0)
        second = await handlers.models_catalog(task="chat", limit=20, offset=20)
        assert first.total is None
        assert second.total is None

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_hosted_skipped_when_featured_filter(
        self, mock_get_catalog, mock_svc, monkeypatch
    ):
        import lilbee.server.handlers.models as h
        from lilbee.catalog import CatalogResult
        from lilbee.catalog.types import ModelSource, ModelTask
        from lilbee.modelhub.model_manager.types import RemoteModel

        mock_get_catalog.return_value = CatalogResult(total=0, limit=20, offset=0, models=[])
        mock_svc.registry.list_installed.return_value = []
        h._hosted_cache.clear()
        monkeypatch.setattr(
            h,
            "discover_api_models",
            lambda: {
                "Gemini": [
                    RemoteModel(
                        name="g",
                        task=ModelTask.CHAT,
                        family="",
                        parameter_size="",
                        provider="Gemini",
                    )
                ]
            },
        )
        resp = await handlers.models_catalog(task="chat", featured=True)
        assert not [m for m in resp.models if m.source == ModelSource.FRONTIER]
        assert resp.total == 0

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_later_page_omits_hosted_rows_and_reports_no_total(
        self, mock_get_catalog, mock_svc, monkeypatch
    ):
        import lilbee.server.handlers.models as h
        from lilbee.catalog import CatalogResult
        from lilbee.catalog.types import ModelSource, ModelTask
        from lilbee.modelhub.model_manager.types import RemoteModel

        mock_get_catalog.return_value = CatalogResult(total=None, limit=20, offset=20, models=[])
        mock_svc.registry.list_installed.return_value = []
        h._hosted_cache.clear()
        monkeypatch.setattr(
            h,
            "discover_api_models",
            lambda: {
                "Gemini": [
                    RemoteModel(
                        name="g",
                        task=ModelTask.CHAT,
                        family="",
                        parameter_size="",
                        provider="Gemini",
                    )
                ]
            },
        )
        resp = await handlers.models_catalog(task="chat", offset=20)
        assert not [m for m in resp.models if m.source == ModelSource.FRONTIER]
        # The browse total is unknown on every page; clients page on has_more.
        assert resp.total is None
        assert resp.offset == 20

    @staticmethod
    def _stub_frontier(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
        """Discover one Gemini chat row per name in *names*."""
        import lilbee.server.handlers.models as h
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.model_manager.types import RemoteModel

        h._hosted_cache.clear()
        monkeypatch.setattr(
            h,
            "discover_api_models",
            lambda: {
                "Gemini": [
                    RemoteModel(
                        name=name,
                        task=ModelTask.CHAT,
                        family="",
                        parameter_size="",
                        provider="Gemini",
                    )
                    for name in names
                ]
            },
        )

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_hosted_rows_count_against_the_page_limit(
        self, mock_get_catalog, mock_svc, monkeypatch
    ):
        """A page never returns more rows than its limit, hosted rows included."""
        from lilbee.catalog import CatalogResult

        mock_get_catalog.return_value = CatalogResult(
            total=None, limit=0, offset=0, models=[], has_more=True
        )
        mock_svc.registry.list_installed.return_value = []
        self._stub_frontier(monkeypatch, "g1", "g2", "g3")
        resp = await handlers.models_catalog(task="chat", limit=2)
        assert [m.display_name for m in resp.models] == ["g1", "g2"]
        assert mock_get_catalog.call_args.kwargs["limit"] == 0
        assert mock_get_catalog.call_args.kwargs["offset"] == 0
        assert resp.limit == 2
        assert resp.offset == 0
        assert resp.total is None
        assert resp.has_more is True

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_hosted_rows_shift_the_native_window(
        self, mock_get_catalog, mock_svc, monkeypatch
    ):
        """The native rows start after the hosted rows on page one and continue on page two."""
        from conftest import make_test_catalog_model
        from lilbee.catalog import CatalogResult

        natives = [make_test_catalog_model(name=f"N{i}") for i in range(17)]
        mock_get_catalog.return_value = CatalogResult(
            total=None, limit=17, offset=0, models=natives, has_more=True
        )
        mock_svc.registry.list_installed.return_value = []
        self._stub_frontier(monkeypatch, "g1", "g2", "g3")

        first = await handlers.models_catalog(task="chat", limit=20, offset=0)
        assert len(first.models) == 20
        assert [m.display_name for m in first.models[:3]] == ["g1", "g2", "g3"]
        assert mock_get_catalog.call_args.kwargs["limit"] == 17
        assert mock_get_catalog.call_args.kwargs["offset"] == 0
        assert first.total is None

        second = await handlers.models_catalog(task="chat", limit=20, offset=20)
        assert not [m for m in second.models if m.provider]
        assert mock_get_catalog.call_args.kwargs["limit"] == 20
        assert mock_get_catalog.call_args.kwargs["offset"] == 17
        assert second.offset == 20

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_hosted_rows_straddle_a_page_boundary(
        self, mock_get_catalog, mock_svc, monkeypatch
    ):
        """A window that starts inside the hosted rows takes the rest of them first."""
        from lilbee.catalog import CatalogResult

        mock_get_catalog.return_value = CatalogResult(
            total=None, limit=1, offset=0, models=[], has_more=False
        )
        mock_svc.registry.list_installed.return_value = []
        self._stub_frontier(monkeypatch, "g1", "g2", "g3")
        resp = await handlers.models_catalog(task="chat", limit=2, offset=2)
        assert [m.display_name for m in resp.models] == ["g3"]
        assert mock_get_catalog.call_args.kwargs["limit"] == 1
        assert mock_get_catalog.call_args.kwargs["offset"] == 0

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_hosted_skipped_when_installed_false(
        self, mock_get_catalog, mock_svc, monkeypatch
    ):
        import lilbee.server.handlers.models as h
        from lilbee.catalog import CatalogResult
        from lilbee.catalog.types import ModelSource, ModelTask
        from lilbee.modelhub.model_manager.types import RemoteModel

        mock_get_catalog.return_value = CatalogResult(total=None, limit=20, offset=0, models=[])
        mock_svc.registry.list_installed.return_value = []
        h._hosted_cache.clear()
        monkeypatch.setattr(
            h,
            "discover_api_models",
            lambda: {
                "Gemini": [
                    RemoteModel(
                        name="g",
                        task=ModelTask.CHAT,
                        family="",
                        parameter_size="",
                        provider="Gemini",
                    )
                ]
            },
        )
        resp = await handlers.models_catalog(task="chat", installed=False)
        assert not [m for m in resp.models if m.source == ModelSource.FRONTIER]
        assert resp.total is None

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_returns_catalog_response(self, mock_get_catalog, mock_svc):
        from lilbee.catalog import CatalogModel, CatalogResult

        mock_get_catalog.return_value = CatalogResult(
            total=None,
            limit=20,
            offset=0,
            models=[
                CatalogModel(
                    hf_repo="Qwen/Qwen3-8B-GGUF",
                    gguf_filename="*Q4_K_M.gguf",
                    size_gb=5.0,
                    min_ram_gb=8.0,
                    description="Medium model",
                    featured=True,
                    downloads=1000,
                    task="chat",
                )
            ],
        )
        mock_svc.registry.list_installed.return_value = [
            self._manifest("Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf")
        ]
        result = await handlers.models_catalog()

        assert result.total is None
        assert result.has_more is False
        assert len(result.models) == 1
        m = result.models[0]
        assert m.hf_repo == "Qwen/Qwen3-8B-GGUF"
        assert m.task == "chat"
        assert m.featured is True
        assert m.downloads == 1000
        assert m.param_count == "8B"
        assert m.installed is True
        assert m.source == "native"

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_filters_passed_to_catalog(self, mock_get_catalog, mock_svc):
        from lilbee.catalog import CatalogResult

        mock_get_catalog.return_value = CatalogResult(total=0, limit=10, offset=5, models=[])
        mock_svc.registry.list_installed.return_value = []
        from lilbee.catalog.types import CatalogSize, CatalogSort, ModelTask

        await handlers.models_catalog(
            task="chat",
            search="qwen",
            size="small",
            installed=True,
            featured=True,
            sort="downloads",
            limit=10,
            offset=5,
        )
        mock_get_catalog.assert_called_once_with(
            hf_client=mock_svc.hf_client,
            task=ModelTask.CHAT,
            search="qwen",
            size=CatalogSize.SMALL,
            installed=True,
            featured=True,
            fit_filter=None,
            warm_fit=ANY,
            sort=CatalogSort.DOWNLOADS,
            limit=10,
            offset=5,
            model_manager=mock_svc.model_manager,
        )

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_installed_flag(self, mock_get_catalog, mock_svc):
        from lilbee.catalog import CatalogModel, CatalogResult

        mock_get_catalog.return_value = CatalogResult(
            total=1,
            limit=20,
            offset=0,
            models=[
                CatalogModel(
                    hf_repo="Qwen/Qwen3-8B-GGUF",
                    gguf_filename="*Q4_K_M.gguf",
                    size_gb=5.0,
                    min_ram_gb=8.0,
                    description="test",
                    featured=True,
                    downloads=0,
                    task="chat",
                )
            ],
        )
        mock_svc.registry.list_installed.return_value = [
            self._manifest("Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf")
        ]
        result = await handlers.models_catalog()
        assert result.models[0].installed is True

    @patch("lilbee.catalog.query.get_picks", return_value=[])
    async def test_an_unreadable_registry_fails_the_installed_filter(self, _picks, mock_svc):
        mock_svc.model_manager.list_installed.side_effect = OSError("manifests unreadable")
        with pytest.raises(OSError, match="manifests unreadable"):
            await handlers.models_catalog(installed=True)

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_has_more_propagated(self, mock_get_catalog, mock_svc):
        from lilbee.catalog import CatalogResult

        mock_get_catalog.return_value = CatalogResult(
            total=0, limit=20, offset=0, models=[], has_more=True
        )
        mock_svc.registry.list_installed.return_value = []
        result = await handlers.models_catalog()
        assert result.has_more is True

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_next_offset_advances_past_an_empty_page(self, mock_get_catalog, mock_svc):
        """An empty page with rows behind it still names the next offset."""
        from lilbee.catalog import CatalogResult

        mock_get_catalog.return_value = CatalogResult(
            total=None, limit=20, offset=0, models=[], has_more=True
        )
        mock_svc.registry.list_installed.return_value = []
        result = await handlers.models_catalog(task="chat", limit=20, offset=0)
        assert result.models == []
        assert result.next_offset == 20

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_next_offset_is_none_on_the_last_page(self, mock_get_catalog, mock_svc):
        """The last page reports no next offset."""
        from lilbee.catalog import CatalogResult

        mock_get_catalog.return_value = CatalogResult(
            total=None, limit=20, offset=20, models=[], has_more=False
        )
        mock_svc.registry.list_installed.return_value = []
        result = await handlers.models_catalog(task="chat", limit=20, offset=20)
        assert result.next_offset is None

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_installed_reflects_registry_not_routing_provider(
        self, mock_get_catalog, mock_svc
    ):
        """installed flag must reflect on-disk GGUFs only, not remote routability.

        The routing provider's ``list_models()`` can include models that are
        routable via remote providers but have no GGUF on disk. The catalog's
        ``installed`` field should only be True when a ModelManifest exists
        in the registry for that ref.
        """
        from lilbee.catalog import CatalogModel, CatalogResult
        from lilbee.modelhub.registry import ModelManifest

        mock_get_catalog.return_value = CatalogResult(
            total=2,
            limit=20,
            offset=0,
            models=[
                CatalogModel(
                    hf_repo="Qwen/Qwen3-8B-GGUF",
                    gguf_filename="*Q4_K_M.gguf",
                    size_gb=5.0,
                    min_ram_gb=8.0,
                    description="on disk",
                    featured=True,
                    downloads=0,
                    task="chat",
                ),
                CatalogModel(
                    hf_repo="TheBloke/Mistral-7B-GGUF",
                    gguf_filename="*Q4_K_M.gguf",
                    size_gb=4.0,
                    min_ram_gb=8.0,
                    description="routable only",
                    featured=False,
                    downloads=0,
                    task="chat",
                ),
            ],
        )
        # Registry has only qwen3 on disk.
        mock_svc.registry.list_installed.return_value = [
            ModelManifest(
                hf_repo="Qwen/Qwen3-8B-GGUF",
                gguf_filename="Qwen3-8B-Q4_K_M.gguf",
                size_bytes=1,
                task="chat",
                downloaded_at="2026-01-01T00:00:00+00:00",
            )
        ]
        # Routing provider also claims mistral is routable (remote provider),
        # but its GGUF is not on disk.
        mock_svc.provider.list_models.return_value = [
            "Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf",
            "ollama/mistral:7b",
        ]

        result = await handlers.models_catalog()

        by_repo = {m.hf_repo: m for m in result.models}
        assert by_repo["Qwen/Qwen3-8B-GGUF"].installed is True
        assert by_repo["TheBloke/Mistral-7B-GGUF"].installed is False

    @patch("lilbee.server.handlers.models.fit_budget", return_value=_budget(16))
    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_fit_set_for_native_installed_row(self, mock_get_catalog, _mock_mem, mock_svc):
        """A native row with a known footprint gets a server-computed fit level."""
        from lilbee.catalog import CatalogModel, CatalogResult
        from lilbee.runtime.hardware import FitLevel

        mock_get_catalog.return_value = CatalogResult(
            total=1,
            limit=20,
            offset=0,
            models=[
                CatalogModel(
                    hf_repo="Qwen/Qwen3-8B-GGUF",
                    gguf_filename="*Q4_K_M.gguf",
                    size_gb=5.0,
                    min_ram_gb=8.0,
                    description="",
                    featured=True,
                    downloads=0,
                    task="chat",
                )
            ],
        )
        mock_svc.registry.list_installed.return_value = [
            self._manifest("Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf")
        ]
        result = await handlers.models_catalog()
        assert result.models[0].fit is FitLevel.FITS

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_the_fit_budget_is_read_off_the_event_loop(self, mock_get_catalog, mock_svc):
        """The budget reads the preset store from disk, so the handler runs it in a thread."""
        import threading

        from lilbee.catalog import CatalogResult

        mock_get_catalog.return_value = CatalogResult(total=0, limit=20, offset=0, models=[])
        mock_svc.registry.list_installed.return_value = []
        threads: list[int] = []

        def _budget_here() -> object:
            threads.append(threading.get_ident())
            return _budget(16)

        with patch("lilbee.server.handlers.models.fit_budget", _budget_here):
            await handlers.models_catalog()
        assert threads
        assert threads[0] != threading.get_ident()

    @patch("lilbee.server.handlers.models.fit_budget", return_value=_budget(4))
    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_fit_set_for_native_not_installed_row(
        self, mock_get_catalog, _mock_mem, mock_svc
    ):
        """A native, not-yet-installed row still carries fit so users see it before pulling."""
        from lilbee.catalog import CatalogModel, CatalogResult
        from lilbee.runtime.hardware import FitLevel

        mock_get_catalog.return_value = CatalogResult(
            total=1,
            limit=20,
            offset=0,
            models=[
                CatalogModel(
                    hf_repo="Qwen/Qwen3-8B-GGUF",
                    gguf_filename="*Q4_K_M.gguf",
                    size_gb=5.0,
                    min_ram_gb=8.0,
                    description="",
                    featured=True,
                    downloads=0,
                    task="chat",
                )
            ],
        )
        mock_svc.registry.list_installed.return_value = []
        result = await handlers.models_catalog()
        assert result.models[0].installed is False
        assert result.models[0].fit is FitLevel.WONT_RUN

    @staticmethod
    def _big_row(filename: str = "Big-Q4_K_M.gguf"):
        from lilbee.catalog import CatalogModel, CatalogResult

        return CatalogResult(
            total=1,
            limit=20,
            offset=0,
            models=[
                CatalogModel(
                    hf_repo="acme/Big-GGUF",
                    gguf_filename=filename,
                    size_gb=20.0,
                    min_ram_gb=24.0,
                    description="",
                    featured=True,
                    downloads=0,
                    task="chat",
                )
            ],
        )

    @patch(
        "lilbee.server.handlers.models.fit_budget",
        return_value=_offload_budget(),
    )
    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_server_dense_gets_no_offload_credit(
        self, mock_get_catalog, _mock_mem, mock_svc, monkeypatch
    ):
        """A dense 20 GiB row does not run on an 8 GiB card whatever the offload headroom."""
        from lilbee.catalog import compat
        from lilbee.catalog.header_probe import GgufHeader
        from lilbee.runtime.hardware import FitLevel

        monkeypatch.setattr(compat, "probe_header", lambda _u: GgufHeader("qwen3", "model"))
        mock_get_catalog.return_value = self._big_row()
        mock_svc.registry.list_installed.return_value = []
        result = await handlers.models_catalog()
        assert result.models[0].fit is FitLevel.WONT_RUN

    @patch(
        "lilbee.server.handlers.models.fit_budget",
        return_value=_offload_budget(),
    )
    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_server_sparse_keeps_offload_credit(
        self, mock_get_catalog, _mock_mem, mock_svc, monkeypatch
    ):
        from lilbee.catalog import compat
        from lilbee.catalog.header_probe import GgufHeader
        from lilbee.runtime.hardware import FitLevel

        header = GgufHeader("qwen3moe", "model", 128)
        monkeypatch.setattr(compat, "probe_header", lambda _u: header)
        mock_get_catalog.return_value = self._big_row()
        mock_svc.registry.list_installed.return_value = []
        result = await handlers.models_catalog()
        assert result.models[0].fit is FitLevel.FITS

    @patch(
        "lilbee.server.handlers.models.fit_budget",
        return_value=_offload_budget(),
    )
    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_server_reads_headers_off_the_event_loop(
        self, mock_get_catalog, _mock_mem, mock_svc, monkeypatch
    ):
        """The filter and the row build run in worker threads, so no header read blocks the loop."""
        import asyncio

        from lilbee.catalog import compat
        from lilbee.catalog.header_probe import GgufHeader

        on_loop: dict[str, bool] = {}

        def runs_on_the_loop() -> bool:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return False
            return True

        real_build = handlers.models._build_native_entries

        def build(*args, **kwargs):
            on_loop["build"] = runs_on_the_loop()
            return real_build(*args, **kwargs)

        def listing(*args, **kwargs):
            on_loop["listing"] = runs_on_the_loop()
            return self._big_row()

        monkeypatch.setattr(handlers.models, "_build_native_entries", build)
        monkeypatch.setattr(compat, "probe_header", lambda _u: GgufHeader("qwen3moe", "model", 128))
        mock_get_catalog.side_effect = listing
        mock_svc.registry.list_installed.return_value = []
        await handlers.models_catalog(max_fit="fits")
        assert on_loop == {"listing": False, "build": False}

    @patch(
        "lilbee.server.handlers.models.fit_budget",
        return_value=_offload_budget(),
    )
    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_server_row_without_a_concrete_file_reads_no_header(
        self, mock_get_catalog, _mock_mem, mock_svc, monkeypatch
    ):
        from lilbee.catalog import compat
        from lilbee.catalog.header_probe import GgufHeader
        from lilbee.runtime.hardware import FitLevel

        reads: list[str] = []

        def probe(url: str) -> GgufHeader:
            reads.append(url)
            return GgufHeader("qwen3moe", "model", 128)

        monkeypatch.setattr(compat, "probe_header", probe)
        mock_get_catalog.return_value = self._big_row("*Q4_K_M.gguf")
        mock_svc.registry.list_installed.return_value = []
        result = await handlers.models_catalog()
        assert (result.models[0].fit, reads) == (FitLevel.WONT_RUN, [])

    @staticmethod
    def _band_rows(count: int):
        from lilbee.catalog import CatalogModel, CatalogResult

        models = [
            CatalogModel(
                hf_repo=f"acme/m{i}-GGUF",
                gguf_filename=f"m{i}-Q4_K_M.gguf",
                size_gb=20.0,
                min_ram_gb=24.0,
                description="",
                featured=False,
                downloads=0,
                task="chat",
            )
            for i in range(count)
        ]
        return CatalogResult(total=count, limit=count, offset=0, models=models)

    @patch(
        "lilbee.server.handlers.models.fit_budget",
        return_value=_budget(8),
    )
    async def test_hidden_list_follows_the_max_fit_filter(self, _mock_mem, mock_svc, monkeypatch):
        """A hidden row that the fit filter drops is not reported; one that passes it is."""
        from dataclasses import replace

        from lilbee.catalog import query
        from lilbee.catalog.types import ModelFormat
        from tests.conftest import make_test_catalog_model

        mock_svc.registry.list_installed.return_value = []
        mlx = replace(
            make_test_catalog_model(name="MlxPick", featured=True, size_gb=20.0),
            formats=frozenset({ModelFormat.MLX}),
        )
        gguf = make_test_catalog_model(name="GgufPick", featured=True, size_gb=2.0)
        monkeypatch.setattr(query, "get_picks", lambda **_: [mlx, gguf])
        dropped = await handlers.models_catalog(task="chat", featured=True, max_fit="fits")
        assert (dropped.hidden, dropped.hidden_summary) == ([], "")
        monkeypatch.setattr(query, "get_picks", lambda **_: [replace(mlx, size_gb=2.0), gguf])
        kept = await handlers.models_catalog(task="chat", featured=True, max_fit="fits")
        assert [h.hf_repo for h in kept.hidden] == ["test/MlxPick"]
        assert kept.hidden_summary.startswith("1 hidden")

    @patch(
        "lilbee.server.handlers.models.fit_budget",
        return_value=_offload_budget(),
    )
    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_a_request_reads_at_most_24_headers(
        self, mock_get_catalog, _mock_mem, mock_svc, monkeypatch
    ):
        from lilbee.catalog import compat
        from lilbee.catalog.header_probe import GgufHeader

        reads: list[str] = []
        monkeypatch.setattr(
            compat, "probe_header", lambda url: reads.append(url) or GgufHeader("qwen3", "model")
        )
        mock_get_catalog.return_value = self._band_rows(30)
        mock_svc.registry.list_installed.return_value = []
        await handlers.models_catalog()
        assert len(reads) == 24

    @patch(
        "lilbee.server.handlers.models.fit_budget",
        return_value=_offload_budget(),
    )
    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_no_header_read_starts_after_10_seconds(
        self, mock_get_catalog, _mock_mem, mock_svc, monkeypatch
    ):
        """A fake clock that moves 4 s a call lets the reads at 4 s and 8 s start, not 12 s."""
        import itertools
        from types import SimpleNamespace

        from lilbee.catalog import compat
        from lilbee.catalog.header_probe import GgufHeader

        ticks = itertools.count(0, 4)
        monkeypatch.setattr(compat, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
        reads: list[str] = []
        monkeypatch.setattr(
            compat, "probe_header", lambda url: reads.append(url) or GgufHeader("qwen3", "model")
        )
        mock_get_catalog.return_value = self._band_rows(5)
        mock_svc.registry.list_installed.return_value = []
        await handlers.models_catalog()
        assert len(reads) == 2

    @patch(
        "lilbee.server.handlers.models.fit_budget",
        return_value=_offload_budget(),
    )
    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_server_prefetches_the_layout_of_each_row_that_needs_it(
        self, mock_get_catalog, _mock_mem, mock_svc, monkeypatch
    ):
        from lilbee.catalog import compat

        asked: list[list[tuple[str, str]]] = []
        monkeypatch.setattr(
            compat.LayoutProbes, "prefetch", lambda self, files: asked.append(list(files))
        )
        mock_get_catalog.return_value = self._big_row()
        mock_svc.registry.list_installed.return_value = []
        await handlers.models_catalog()
        assert asked == [[("acme/Big-GGUF", "Big-Q4_K_M.gguf")]]

    @patch(
        "lilbee.server.handlers.models.fit_budget",
        return_value=_offload_budget(),
    )
    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_max_fit_filter_reads_the_layout_of_each_row(
        self, mock_get_catalog, _mock_mem, mock_svc, monkeypatch
    ):
        """The filter keeps the sparse 20 GiB row and drops the dense one."""
        from lilbee.catalog import CatalogResult, compat
        from lilbee.catalog.header_probe import GgufHeader
        from tests.conftest import make_test_catalog_model

        def probe(url: str) -> GgufHeader:
            return GgufHeader("qwen3moe", "model", 128 if "moe" in url else 0)

        monkeypatch.setattr(compat, "probe_header", probe)
        mock_get_catalog.return_value = CatalogResult(total=0, limit=20, offset=0, models=[])
        mock_svc.registry.list_installed.return_value = []
        await handlers.models_catalog(max_fit="fits")
        keep = mock_get_catalog.call_args.kwargs["fit_filter"]
        moe = make_test_catalog_model(
            hf_repo="acme/moe-GGUF", gguf_filename="moe-Q4_K_M.gguf", size_gb=20.0
        )
        dense = make_test_catalog_model(
            hf_repo="acme/dense-GGUF", gguf_filename="dense-Q4_K_M.gguf", size_gb=20.0
        )
        assert (keep(moe), keep(dense)) == (True, False)

    @patch(
        "lilbee.server.handlers.models.fit_budget",
        return_value=_offload_budget(),
    )
    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_max_fit_filter_gets_a_warmup_that_reads_the_batch_at_once(
        self, mock_get_catalog, _mock_mem, mock_svc, monkeypatch
    ):
        from lilbee.catalog import CatalogResult, compat
        from lilbee.catalog.header_probe import GgufHeader

        reads: list[str] = []
        monkeypatch.setattr(
            compat, "probe_header", lambda url: reads.append(url) or GgufHeader("qwen3", "model")
        )
        mock_get_catalog.return_value = CatalogResult(total=0, limit=20, offset=0, models=[])
        mock_svc.registry.list_installed.return_value = []
        await handlers.models_catalog(max_fit="fits")
        mock_get_catalog.call_args.kwargs["warm_fit"](self._band_rows(5).models)
        assert len(reads) == 5

    @patch("lilbee.server.handlers.models.fit_budget", return_value=None)
    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_fit_none_when_memory_probe_unavailable(
        self, mock_get_catalog, _mock_mem, mock_svc
    ):
        """When the host probe fails, every row degrades to fit=None instead of guessing."""
        from lilbee.catalog import CatalogModel, CatalogResult

        mock_get_catalog.return_value = CatalogResult(
            total=1,
            limit=20,
            offset=0,
            models=[
                CatalogModel(
                    hf_repo="Qwen/Qwen3-8B-GGUF",
                    gguf_filename="*Q4_K_M.gguf",
                    size_gb=5.0,
                    min_ram_gb=8.0,
                    description="",
                    featured=True,
                    downloads=0,
                    task="chat",
                )
            ],
        )
        mock_svc.registry.list_installed.return_value = []
        result = await handlers.models_catalog()
        assert result.models[0].fit is None

    @pytest.mark.parametrize("task", ["chat", "embedding"])
    @pytest.mark.parametrize(
        ("layout", "fit"),
        [(ExpertLayout.DENSE, "wont_run"), (ExpertLayout.SPARSE, "fits")],
    )
    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_an_encoder_row_gets_offload_headroom_only_with_experts(
        self, mock_get_catalog, mock_svc, monkeypatch, layout, fit, task
    ):
        """An 8.5 GiB model on a 6 GiB card: the GGUF header decides the headroom."""
        from lilbee.catalog import CatalogModel, CatalogResult

        offload = FitBudget(6 * 1024**3, 6 * 1024**3, offload_headroom_bytes=24 * 1024**3)
        monkeypatch.setattr("lilbee.server.handlers.models.fit_budget", lambda: offload)
        asked: list[tuple[str, str]] = []

        def read(_self, repo: str, filename: str) -> ExpertLayout:
            asked.append((repo, filename))
            return layout

        monkeypatch.setattr("lilbee.catalog.compat.LayoutProbes.layout", read)
        mock_get_catalog.return_value = CatalogResult(
            total=1,
            limit=20,
            offset=0,
            models=[
                CatalogModel(
                    hf_repo="acme/embed-GGUF",
                    gguf_filename="embed-Q8_0.gguf",
                    size_gb=8.5,
                    min_ram_gb=8.0,
                    description="",
                    featured=True,
                    downloads=0,
                    task=task,
                )
            ],
        )
        mock_svc.registry.list_installed.return_value = []
        result = await handlers.models_catalog()
        assert result.models[0].fit == fit
        assert set(asked) == {("acme/embed-GGUF", "embed-Q8_0.gguf")}

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_the_rows_are_built_off_the_event_loop(
        self, mock_get_catalog, mock_svc, monkeypatch
    ):
        """Building a row can read a GGUF header, so it must not run on the loop thread."""
        from lilbee.catalog import CatalogModel, CatalogResult

        on_loop: list[bool] = []

        def build(*_args, **_kwargs):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                on_loop.append(False)
            else:
                on_loop.append(True)
            return []

        monkeypatch.setattr("lilbee.server.handlers.models._build_native_entries", build)
        mock_get_catalog.return_value = CatalogResult(
            total=1,
            limit=20,
            offset=0,
            models=[
                CatalogModel(
                    hf_repo="acme/m-GGUF",
                    gguf_filename="m-Q8_0.gguf",
                    size_gb=1.0,
                    min_ram_gb=1.0,
                    description="",
                    featured=True,
                    downloads=0,
                    task="chat",
                )
            ],
        )
        mock_svc.registry.list_installed.return_value = []
        await handlers.models_catalog()
        assert on_loop == [False]

    def test_the_native_rows_are_warmed_in_one_batch_before_they_are_built(self):
        """The headers a page needs are read together by the warm step, not one row at a time."""
        from lilbee.catalog import CatalogModel, CatalogResult, enrich_catalog
        from lilbee.catalog.compat import LayoutProbes
        from lilbee.server.handlers.models import _build_native_entries

        offload = FitBudget(6 * 1024**3, 6 * 1024**3, offload_headroom_bytes=24 * 1024**3)
        sizes = {"in-window": 8.5, "small": 0.5, "huge": 60.0}
        models = [
            CatalogModel(
                hf_repo=f"acme/{name}",
                gguf_filename=f"{name}.gguf",
                size_gb=size,
                min_ram_gb=1.0,
                description="",
                featured=True,
                downloads=0,
                task="chat",
            )
            for name, size in sizes.items()
        ]
        enriched = enrich_catalog(
            CatalogResult(total=3, limit=20, offset=0, models=models, has_more=False), set()
        )
        warmed: list[tuple[str, str]] = []
        probes = MagicMock(spec=LayoutProbes)
        probes.prefetch.side_effect = lambda files: warmed.extend(files)
        probes.layout.return_value = ExpertLayout.SPARSE
        _build_native_entries(enriched, budget=offload, probes=probes, families_by_repo={})
        assert warmed == [("acme/in-window", "in-window.gguf")]

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_a_max_fit_request_hands_the_catalog_a_filter_and_its_warm_step(
        self, mock_get_catalog, mock_svc, monkeypatch
    ):
        from lilbee.catalog import CatalogResult

        offload = FitBudget(6 * 1024**3, 6 * 1024**3, offload_headroom_bytes=24 * 1024**3)
        monkeypatch.setattr("lilbee.server.handlers.models.fit_budget", lambda: offload)
        mock_get_catalog.return_value = CatalogResult(total=0, limit=20, offset=0, models=[])
        mock_svc.registry.list_installed.return_value = []
        await handlers.models_catalog(max_fit="fits")
        kwargs = mock_get_catalog.call_args.kwargs
        assert callable(kwargs["fit_filter"])
        assert callable(kwargs["warm_fit"])

    @patch("lilbee.server.handlers.models.fit_budget", return_value=_budget(8))
    async def test_max_fit_returns_a_full_page_of_rows_that_run_here(self, _mock_mem, mock_svc):
        """The filter runs before the page window, so a limited request is not short."""
        from lilbee.runtime.hardware import FitLevel

        mock_svc.registry.list_installed.return_value = []
        result = await handlers.models_catalog(
            task="chat", featured=True, sort="size_desc", max_fit="fits", limit=3
        )
        assert [m.size_gb for m in result.models] == [4.6, 1.8, 0.6]
        assert result.total == 3
        assert all(m.fit is FitLevel.FITS for m in result.models)

    @patch("lilbee.server.handlers.models.fit_budget", return_value=_budget(8))
    async def test_max_fit_tight_keeps_the_rows_that_only_just_fit(self, _mock_mem, mock_svc):
        mock_svc.registry.list_installed.return_value = []
        result = await handlers.models_catalog(
            task="chat", featured=True, sort="size_desc", max_fit="tight", limit=4
        )
        assert [m.size_gb for m in result.models] == [7.4, 4.6, 1.8, 0.6]
        assert result.total == 4

    async def test_unknown_max_fit_is_rejected(self, mock_svc):
        with pytest.raises(ValueError):
            await handlers.models_catalog(max_fit="roomy")

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_fit_none_when_size_unknown(self, mock_get_catalog, mock_svc):
        """Rows without a resolved footprint cannot be assessed against host memory."""
        from lilbee.catalog import CatalogModel, CatalogResult

        mock_get_catalog.return_value = CatalogResult(
            total=1,
            limit=20,
            offset=0,
            models=[
                CatalogModel(
                    hf_repo="adhoc/repo",
                    gguf_filename="*.gguf",
                    size_gb=0.0,
                    min_ram_gb=2.0,
                    description="",
                    featured=False,
                    downloads=0,
                    task="chat",
                )
            ],
        )
        mock_svc.registry.list_installed.return_value = []
        result = await handlers.models_catalog()
        assert result.models[0].fit is None

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_size_variants_attached_for_featured_family(self, mock_get_catalog, mock_svc):
        """A featured row exposes its sibling family variants on the response."""
        from lilbee.catalog import CatalogResult

        # Pick the first featured chat repo; its family should yield at least
        # one SizeVariantInfo regardless of how many siblings it has.
        anchor = PICKS_CHAT[0]
        mock_get_catalog.return_value = CatalogResult(total=1, limit=20, offset=0, models=[anchor])
        mock_svc.registry.list_installed.return_value = []
        result = await handlers.models_catalog()
        variants = result.models[0].size_variants
        assert len(variants) >= 1
        assert all(v.size_gb >= 0 for v in variants)
        assert anchor.hf_repo in {v.ref for v in variants}

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_size_variants_empty_for_non_family_row(self, mock_get_catalog, mock_svc):
        """An ad-hoc HF row with no family grouping returns an empty variant strip."""
        from lilbee.catalog import CatalogModel, CatalogResult

        mock_get_catalog.return_value = CatalogResult(
            total=1,
            limit=20,
            offset=0,
            models=[
                CatalogModel(
                    hf_repo="adhoc/some-repo",
                    gguf_filename="*.gguf",
                    size_gb=2.0,
                    min_ram_gb=4.0,
                    description="",
                    featured=False,
                    downloads=0,
                    task="chat",
                )
            ],
        )
        mock_svc.registry.list_installed.return_value = []
        result = await handlers.models_catalog()
        assert result.models[0].size_variants == []

    @patch("lilbee.server.handlers.models.get_catalog")
    async def test_fit_none_for_non_native_source(self, mock_get_catalog, mock_svc):
        """Non-native (off-host) rows leave fit unset since the footprint isn't local.

        ``enrich_catalog`` currently always emits ``source="native"``, but the
        handler must still return ``fit=None`` for any row whose source is not
        native so a future router that mixes cloud rows in this response keeps
        the contract (cloud rows have no on-host footprint to assess).
        """
        from dataclasses import replace

        from lilbee.catalog import CatalogModel, CatalogResult, enrich_catalog
        from lilbee.catalog.types import ModelSource

        mock_get_catalog.return_value = CatalogResult(
            total=1,
            limit=20,
            offset=0,
            models=[
                CatalogModel(
                    hf_repo="cloud/example",
                    gguf_filename="",
                    size_gb=0.0,
                    min_ram_gb=0.0,
                    description="cloud chat model",
                    featured=False,
                    downloads=0,
                    task="chat",
                )
            ],
        )
        mock_svc.registry.list_installed.return_value = []

        def _enrich_as_remote(result, installed_refs):
            enriched = enrich_catalog(result, installed_refs)
            return [replace(e, source=ModelSource.REMOTE.value) for e in enriched]

        with patch(
            "lilbee.server.handlers.models.enrich_catalog",
            side_effect=_enrich_as_remote,
        ):
            result = await handlers.models_catalog()
        assert result.models[0].source == "remote"
        assert result.models[0].fit is None


class TestModelsCatalogFiltersBeforePaging:
    """The route pages over matching rows, hosted rows first, with an optional source filter."""

    @pytest.fixture(autouse=True)
    def _catalog(self, mock_svc, monkeypatch):
        """Two Gemini chat rows, one Ollama chat row, and a sparse native listing."""
        import lilbee.server.handlers.models as h
        from conftest import make_test_catalog_model, stub_hf_listing
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.model_manager.types import RemoteModel

        def _remote(name: str, provider: str) -> RemoteModel:
            return RemoteModel(
                name=name, task=ModelTask.CHAT, family="", parameter_size="", provider=provider
            )

        h._hosted_cache.clear()
        monkeypatch.setattr(
            h,
            "discover_api_models",
            lambda: {"Gemini": [_remote("g1", "Gemini"), _remote("g2", "Gemini")]},
        )
        monkeypatch.setattr(
            h, "classify_all_remote_models", lambda *a, **k: [_remote("llama3", "ollama")]
        )
        mock_svc.registry.list_installed.return_value = []
        rows = []
        for i in range(600):
            params = 30_000_000_000 if i % 50 == 49 else 1_000_000_000
            rows.append(replace(make_test_catalog_model(name=f"Hf{i:03d}"), params=params))
        self.hf_calls = stub_hf_listing(monkeypatch, {"text-generation": rows})

    async def test_sparse_filter_pages_are_full_and_end_cleanly(self) -> None:
        """size=large holds 3 hosted rows, 2 picks and 12 HF matches: 4 pages, then done."""
        shown: list[str] = []
        pages = []
        for offset in range(0, 600, 5):
            page = await handlers.models_catalog(task="chat", size="large", limit=5, offset=offset)
            pages.append(page)
            shown.extend(m.display_name for m in page.models)
            if page.next_offset is None:
                break
        assert [len(p.models) for p in pages] == [5, 5, 5, 2]
        assert [p.has_more for p in pages] == [True, True, True, False]
        assert shown[:3] == ["g1", "g2", "llama3"]
        assert len(set(shown)) == 17

    async def test_source_native_returns_local_rows_only(self, monkeypatch) -> None:
        import lilbee.server.handlers.models as h
        from lilbee.catalog.types import ModelSource

        h._hosted_cache.clear()
        discovered: list[str] = []
        monkeypatch.setattr(h, "discover_api_models", lambda: discovered.append("frontier") or {})
        page = await handlers.models_catalog(
            task="chat", size="large", source="native", limit=5, offset=0
        )
        assert [m.hf_repo for m in page.models] == [
            "large/Large-27B-GGUF",
            "large/Large-34B-GGUF",
            "test/Hf049",
            "test/Hf099",
            "test/Hf149",
        ]
        assert all(m.source == ModelSource.NATIVE for m in page.models)
        assert page.next_offset == 5
        assert discovered == []

    async def test_source_frontier_returns_frontier_rows_only(self) -> None:
        page = await handlers.models_catalog(task="chat", source="frontier", limit=5)
        assert [m.display_name for m in page.models] == ["g1", "g2"]
        assert page.has_more is False
        assert page.next_offset is None
        assert self.hf_calls == []

    async def test_source_ollama_returns_ollama_rows_only(self) -> None:
        page = await handlers.models_catalog(task="chat", source="ollama", limit=5)
        assert [m.display_name for m in page.models] == ["llama3"]
        assert page.has_more is False

    async def test_hosted_page_with_no_native_match_ends_the_listing(self) -> None:
        """A page filled by hosted rows says no more when no native row matches."""
        page = await handlers.models_catalog(task="chat", search="g1", limit=1, offset=0)
        assert [m.display_name for m in page.models] == ["g1"]
        assert page.has_more is False
        assert page.next_offset is None

    async def test_hosted_rows_past_the_page_keep_the_listing_open(self) -> None:
        page = await handlers.models_catalog(task="chat", source="frontier", limit=1)
        assert [m.display_name for m in page.models] == ["g1"]
        assert page.has_more is True
        assert page.next_offset == 1

    async def test_truncated_scan_reaches_the_response(self, monkeypatch) -> None:
        import lilbee.catalog.query as query

        monkeypatch.setattr(query, "_HF_SCAN_MAX_PAGES", 1)
        page = await handlers.models_catalog(task="chat", search="zzz", source="native")
        assert page.models == []
        assert page.has_more is False
        assert page.truncated is True

    async def test_listing_that_ends_is_not_truncated(self) -> None:
        page = await handlers.models_catalog(task="chat", search="zzz", source="native")
        assert page.has_more is False
        assert page.truncated is False

    async def test_invalid_source_names_the_valid_values(self) -> None:
        with pytest.raises(ValueError, match="invalid source 'cloud'; expected one of: native"):
            await handlers.models_catalog(source="cloud")


class TestModelsInstalled:
    """Each installed model carries its task, size and display name."""

    _CHAT_REF = "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf"

    @pytest.fixture(autouse=True)
    def installed(self):
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.model_manager import RemoteModel
        from lilbee.modelhub.registry import ModelManifest

        manifest = ModelManifest(
            hf_repo="Qwen/Qwen3-0.6B-GGUF",
            gguf_filename="Qwen3-0.6B-Q4_K_M.gguf",
            size_bytes=2 * 1024**3,
            task=ModelTask.CHAT,
            downloaded_at="2026-09-27T00:00:00+00:00",
        )
        manager = MagicMock()
        manager.list_installed.return_value = [manifest.ref]
        remote = [
            RemoteModel(
                name="nomic-embed-text:latest",
                task=ModelTask.EMBEDDING,
                family="nomic-bert",
                parameter_size="137M",
                provider="Ollama",
            ),
            RemoteModel(
                name="qwen3:0.6b",
                task=ModelTask.CHAT,
                family="qwen3",
                parameter_size="751M",
                provider="Ollama",
            ),
        ]
        with (
            patch(
                "lilbee.app.models.get_services",
                return_value=MagicMock(model_manager=manager),
            ),
            patch(
                "lilbee.app.models._native_manifest_index",
                return_value={manifest.ref: manifest},
            ),
            patch(
                "lilbee.modelhub.model_manager.classify_all_remote_models",
                return_value=remote,
            ),
        ):
            yield

    @staticmethod
    def _by_name(result) -> dict:
        entries = {m.name: m for m in result.models}
        assert entries
        return entries

    async def test_native_model_carries_manifest_task_size_and_display_name(self):
        entry = self._by_name(await handlers.models_installed())[self._CHAT_REF]
        assert entry.source == "native"
        assert entry.task == "chat"
        assert entry.size_gb == 2.0
        assert entry.display_name == "Qwen3 0.6B"

    async def test_ollama_model_carries_classified_task_and_no_size(self):
        entry = self._by_name(await handlers.models_installed())["ollama/qwen3:0.6b"]
        assert entry.source == "ollama"
        assert entry.task == "chat"
        assert entry.size_gb is None
        assert entry.display_name == "qwen3:0.6b"

    async def test_task_filter_keeps_only_that_task(self):
        from lilbee.catalog.types import ModelTask

        result = await handlers.models_installed(task=ModelTask.EMBEDDING)
        assert [m.name for m in result.models] == ["ollama/nomic-embed-text:latest"]

    async def test_no_task_lists_every_source(self):
        names = set(self._by_name(await handlers.models_installed()))
        assert names == {
            self._CHAT_REF,
            "ollama/qwen3:0.6b",
            "ollama/nomic-embed-text:latest",
        }


def _thread_recorder(result):
    """Stand in for a blocking call, recording which thread each call ran on.

    Returns ``(threads, stub)``. Takes any signature so it can replace whichever
    blocking function the test is offloading.
    """
    import threading

    threads: list[int] = []

    def stub(*_args, **_kwargs):
        threads.append(threading.get_ident())
        return result

    return threads, stub


class TestModelHandlersRunBlockingWorkOffLoop:
    """Backend model discovery/show do blocking HTTP; they must not run inline.

    A slow or unreachable Ollama/LM Studio endpoint would otherwise stall every
    other request on the single event loop for the HTTP timeout.
    """

    async def test_set_model_runs_list_models_off_the_loop(self, tmp_path, mock_svc):
        import threading

        loop_tid = threading.get_ident()
        threads, stub = _thread_recorder([_CHAT_REF])
        mock_svc.provider.list_models.side_effect = stub

        await handlers.set_chat_model(_CHAT_REF)

        assert threads and all(tid != loop_tid for tid in threads)

    async def test_models_show_runs_off_the_loop(self, mock_svc):
        import threading

        loop_tid = threading.get_ident()
        threads, stub = _thread_recorder({})
        mock_svc.provider.show_model.side_effect = stub

        await handlers.models_show("ollama/qwen3:0.6b")

        assert threads and threads[0] != loop_tid

    async def test_models_installed_runs_off_the_loop(self):
        import threading

        loop_tid = threading.get_ident()
        threads, stub = _thread_recorder([])
        mock_manager = MagicMock()
        mock_manager.list_installed.side_effect = stub

        with (
            patch(
                "lilbee.app.models.get_services",
                return_value=MagicMock(model_manager=mock_manager),
            ),
            patch("lilbee.app.models._native_manifest_index", return_value={}),
            patch("lilbee.modelhub.model_manager.classify_all_remote_models", return_value=[]),
        ):
            await handlers.models_installed()

        assert threads and threads[0] != loop_tid

    async def test_set_chat_model_runs_apply_settings_update_off_the_loop(self, tmp_path, mock_svc):
        """The config.toml write behind PUT /api/models/chat must not stall the loop."""
        import threading

        from lilbee.app.settings import SettingsUpdateResult

        loop_tid = threading.get_ident()
        mock_svc.provider.list_models.return_value = [_CHAT_REF]
        threads, stub = _thread_recorder(
            SettingsUpdateResult(updated=["chat_model"], reindex_required=False)
        )
        with patch("lilbee.server.handlers.models.apply_settings_update", side_effect=stub):
            await handlers.set_chat_model(_CHAT_REF)

        assert threads and all(tid != loop_tid for tid in threads)

    async def test_set_embedding_model_runs_apply_settings_update_off_the_loop(
        self, tmp_path, mock_svc
    ):
        """Embedding has its own inline apply_settings_update call, unlike the shared helper."""
        import threading

        from lilbee.app.settings import SettingsUpdateResult

        loop_tid = threading.get_ident()
        mock_svc.provider.list_models.return_value = [_EMBED_REF]
        threads, stub = _thread_recorder(
            SettingsUpdateResult(updated=["embedding_model"], reindex_required=False)
        )
        with patch("lilbee.server.handlers.models.apply_settings_update", side_effect=stub):
            await handlers.set_embedding_model(_EMBED_REF)

        assert threads and all(tid != loop_tid for tid in threads)

    async def test_set_embedding_model_returns_the_settings_warnings(self, tmp_path, mock_svc):
        from lilbee.app.settings import SettingsUpdateResult

        mock_svc.provider.list_models.return_value = [_EMBED_REF]
        update = SettingsUpdateResult(
            updated=["embedding_model"],
            reindex_required=False,
            warnings=("No installed engine loads this model.",),
        )
        with patch("lilbee.server.handlers.models.apply_settings_update", return_value=update):
            result = await handlers.set_embedding_model(_EMBED_REF)

        assert result.warnings == ["No installed engine loads this model."]


class TestPlacementHandlersRunOffTheLoop:
    """Placement actions and the Intel util notice shell out to GPU probes,
    so every placement handler must run them on a worker thread."""

    @staticmethod
    def _view():
        from lilbee.app.placement import GpuInfo, PlacementView, RolePlacementView
        from lilbee.providers.roles import WorkerRole

        gib = 1024**3
        return PlacementView(
            gpus=(GpuInfo(0, "CUDA", "CUDA0", "NVIDIA A100", 80 * gib, 72 * gib),),
            roles=(
                RolePlacementView(WorkerRole.CHAT, "org/chat.gguf", (0,), None, 1, "llama.cpp"),
            ),
            unplaceable=(),
            manual=False,
            spec_json=None,
        )

    async def test_placement_and_gpus_run_off_the_loop(self, monkeypatch):
        import threading

        loop_tid = threading.get_ident()
        threads, stub = _thread_recorder(self._view())
        monkeypatch.setattr("lilbee.app.placement.get_placement", stub)
        monkeypatch.setattr("lilbee.app.placement.get_planned_placement", stub)

        await handlers.placement()
        await handlers.gpus()

        assert len(threads) == 2 and all(tid != loop_tid for tid in threads)

    async def test_preview_runs_off_the_loop(self, monkeypatch):
        import threading

        loop_tid = threading.get_ident()
        threads, stub = _thread_recorder(self._view())
        monkeypatch.setattr("lilbee.app.placement.preview_placement", stub)

        await handlers.placement_preview(None)

        assert threads and threads[0] != loop_tid

    async def test_set_and_clear_run_off_the_loop(self, monkeypatch):
        import threading

        loop_tid = threading.get_ident()
        threads, stub = _thread_recorder(self._view())
        monkeypatch.setattr("lilbee.app.placement.set_placement", stub)

        await handlers.placement_set('{"chat": {"devices": [0]}}')
        await handlers.placement_clear()

        assert len(threads) == 2 and all(tid != loop_tid for tid in threads)


class TestModelsPull:
    async def test_yields_progress_events_native(self):
        mock_manager = MagicMock()
        mock_manager.is_installed.return_value = False

        def fake_pull(
            model, source, *, on_bytes=None, on_notice=None, allow_unsupported=False, cancel=None
        ):
            if on_bytes:
                on_bytes(500, 1000)
                on_bytes(1000, 1000)
            return

        mock_manager.pull.side_effect = fake_pull
        with patch(
            "lilbee.server.handlers.models.get_services",
            return_value=MagicMock(model_manager=mock_manager),
        ):
            events = [e async for e in handlers.models_pull("test", source="native")]
        non_empty = [e for e in events if e]
        assert any('"current": 500' in e for e in non_empty)
        assert any('"total": 1000' in e for e in non_empty)

    async def test_a_repeat_pull_ends_in_done_with_no_pull_notice(self):
        mock_manager = MagicMock()
        mock_manager.is_installed.return_value = True
        mock_manager.is_registered.return_value = True
        with (
            patch(
                "lilbee.server.handlers.models.get_services",
                return_value=MagicMock(model_manager=mock_manager),
            ),
            patch("lilbee.app.models.ensure_vision_projector", return_value=None),
        ):
            events = [
                e async for e in handlers.models_pull("org/repo#safetensors", source="native")
            ]
        assert "on_notice" not in mock_manager.pull.call_args.kwargs
        done = [e for e in events if e and "event: done" in e]
        assert len(done) == 1
        assert "warning" not in done[0]

    async def test_a_repeat_safetensors_pull_streams_progress_before_done(self):
        mock_manager = MagicMock()
        mock_manager.is_installed.return_value = True
        mock_manager.is_registered.return_value = True

        def refresh_pull(model, source, *, on_bytes=None, cancel=None):
            on_bytes(500, 1000)

        mock_manager.pull.side_effect = refresh_pull
        with (
            patch(
                "lilbee.server.handlers.models.get_services",
                return_value=MagicMock(model_manager=mock_manager),
            ),
            patch("lilbee.app.models.ensure_vision_projector", return_value=None),
        ):
            events = [
                e async for e in handlers.models_pull("org/repo#safetensors", source="native")
            ]
        names = [line for e in events if e for line in e.splitlines() if line.startswith("event:")]
        assert names == ["event: progress", "event: done"]
        progress = next(e for e in events if e and "event: progress" in e)
        assert '"current": 500' in progress and '"total": 1000' in progress

    async def test_a_disconnect_aborts_a_repeat_safetensors_refresh(self):
        import threading

        from lilbee.runtime.cancellation import TaskCancelledError

        barrier = threading.Event()
        finished_whole_download = threading.Event()
        aborted: list[bool] = []
        mock_manager = MagicMock()
        mock_manager.is_installed.return_value = True
        mock_manager.is_registered.return_value = True

        def refresh_pull(model, source, *, on_bytes=None, cancel=None):
            on_bytes(100, 1000)
            barrier.wait(timeout=2)
            try:
                on_bytes(1000, 1000)
            except TaskCancelledError:
                aborted.append(True)
                raise
            finished_whole_download.set()

        mock_manager.pull.side_effect = refresh_pull
        with (
            patch(
                "lilbee.server.handlers.models.get_services",
                return_value=MagicMock(model_manager=mock_manager),
            ),
            patch("lilbee.app.models.ensure_vision_projector", return_value=None),
        ):
            gen = handlers.models_pull("org/repo#safetensors", source="native")
            async for event in gen:
                if event and "current" in event:
                    await gen.aclose()
                    barrier.set()
                    break
            for _ in range(200):
                if aborted or finished_whole_download.is_set():
                    break
                await asyncio.sleep(0.01)

        assert aborted == [True]
        assert not finished_whole_download.is_set()

    @pytest.mark.parametrize(
        ("ref", "registered", "sink_passed", "warn_unreadable"),
        [
            ("org/repo/model-Q4_K_M.gguf", False, True, True),
            ("org/repo/model-Q4_K_M.gguf", True, None, False),
            ("org/repo#safetensors", False, True, True),
            ("org/repo#safetensors", True, False, False),
        ],
        ids=[
            "gguf-cache-only",
            "gguf-registered",
            "safetensors-cache-only",
            "safetensors-registered",
        ],
    )
    async def test_the_pull_stream_follows_the_rule_of_the_cli_pull(
        self, ref, registered, sink_passed, warn_unreadable
    ):
        mock_manager = MagicMock()
        mock_manager.is_installed.return_value = True
        mock_manager.is_registered.return_value = registered
        with (
            patch(
                "lilbee.server.handlers.models.get_services",
                return_value=MagicMock(model_manager=mock_manager),
            ),
            patch(
                "lilbee.server.handlers.models.ensure_vision_projector", return_value=None
            ) as fresh_projector,
            patch(
                "lilbee.app.models.ensure_vision_projector", return_value=None
            ) as repeat_projector,
        ):
            _ = [e async for e in handlers.models_pull(ref, source="native")]
        # None: a repeat GGUF pull downloads nothing, so the stream does not pull.
        call = mock_manager.pull.call_args
        passed = None if call is None else call.kwargs.get("on_notice") is not None
        assert passed is sink_passed
        projector = repeat_projector if registered else fresh_projector
        assert projector.call_args.kwargs["warn_unreadable"] is warn_unreadable

    async def test_done_event_joins_the_size_notice_and_the_projector_warning(self):
        mock_manager = MagicMock()
        mock_manager.is_installed.return_value = False

        def fake_pull(model, source, *, on_notice=None, **_):
            on_notice("The size of this model is unknown, so 8.0 GiB is reserved for it.")

        mock_manager.pull.side_effect = fake_pull
        with (
            patch(
                "lilbee.server.handlers.models.get_services",
                return_value=MagicMock(model_manager=mock_manager),
            ),
            patch(
                "lilbee.server.handlers.models.ensure_vision_projector",
                return_value="no projector listed",
            ),
        ):
            events = [e async for e in handlers.models_pull("test", source="native")]
        done = [e for e in events if e and "event: done" in e]
        assert len(done) == 1
        assert (
            '"warning": "The size of this model is unknown, so 8.0 GiB is reserved for it. '
            'no projector listed"'
        ) in done[0]

    async def test_error_yields_error_event(self):
        mock_manager = MagicMock()
        mock_manager.is_installed.return_value = False
        mock_manager.pull.side_effect = RuntimeError("fail")
        with patch(
            "lilbee.server.handlers.models.get_services",
            return_value=MagicMock(model_manager=mock_manager),
        ):
            events = [e async for e in handlers.models_pull("bad", source="native")]
        non_empty = [e for e in events if e]
        assert any("error" in e and "fail" in e for e in non_empty)

    async def test_cancel_stops_pull(self, caplog):
        """A disconnect aborts the download, it does not just silence progress.

        The pull runs in a worker thread that asyncio cannot interrupt, so the
        progress callback is the only way in. It used to return quietly on
        cancel, leaving a multi-GB download running for a client that had gone.
        """
        import threading

        from lilbee.runtime.cancellation import TaskCancelledError

        barrier = threading.Event()
        finished_whole_download = threading.Event()
        aborted: list[bool] = []
        mock_manager = MagicMock()
        mock_manager.is_installed.return_value = False

        def blocking_pull(
            model, source, *, on_bytes=None, on_notice=None, allow_unsupported=False, cancel=None
        ):
            on_bytes(100, 1000)
            barrier.wait(timeout=2)
            try:
                on_bytes(1000, 1000)
            except TaskCancelledError:
                aborted.append(True)
                raise
            finished_whole_download.set()

        mock_manager.pull.side_effect = blocking_pull
        caplog.set_level(logging.INFO, logger="lilbee.server.handlers")
        with patch(
            "lilbee.server.handlers.models.get_services",
            return_value=MagicMock(model_manager=mock_manager),
        ):
            gen = handlers.models_pull("test", source="native")
            async for event in gen:
                if event and "current" in event:
                    await gen.aclose()
                    barrier.set()
                    break
            for _ in range(200):
                if aborted or finished_whole_download.is_set():
                    break
                await asyncio.sleep(0.01)

        assert aborted == [True], "the progress callback must abort the pull, not return"
        assert not finished_whole_download.is_set(), "the download ran to completion after cancel"


class TestModelsDelete:
    async def test_returns_deleted_true(self):
        from lilbee.app.models import RemoveResult

        with patch(
            "lilbee.app.models.remove_model_data",
            return_value=RemoveResult(model="test", deleted=True, freed_gb=4.0),
        ):
            result = await handlers.models_delete("test", source="native")
        assert result.deleted is True
        assert result.model == "test"

    async def test_reports_freed_size_from_shared_remove(self):
        # REST reports the real freed size (full
        # multi-shard total), not a hardcoded 0, matching CLI and MCP.
        from lilbee.app.models import RemoveResult

        with patch(
            "lilbee.app.models.remove_model_data",
            return_value=RemoveResult(model="m", deleted=True, freed_gb=40.0),
        ):
            result = await handlers.models_delete("m", source="native")
        assert result.freed_gb == 40.0

    async def test_returns_deleted_false(self):
        from lilbee.app.models import RemoveResult

        with patch(
            "lilbee.app.models.remove_model_data",
            return_value=RemoveResult(model="missing", deleted=False, freed_gb=0.0),
        ):
            result = await handlers.models_delete("missing", source="native")
        assert result.deleted is False
        assert result.freed_gb == 0.0

    async def test_read_only_source_returns_409(self):
        """Refusing to remove a read-only local-server model surfaces as a 409."""
        from litestar.exceptions import HTTPException

        with (
            patch(
                "lilbee.app.models.remove_model_data",
                side_effect=ValueError(
                    "lilbee runs Ollama models but doesn't remove them. "
                    "Manage them in Ollama instead."
                ),
            ),
            pytest.raises(HTTPException) as exc_info,
        ):
            await handlers.models_delete("ollama/llama3:latest", source="ollama")
        assert exc_info.value.status_code == 409
        assert "doesn't remove them" in str(exc_info.value.detail)


class TestModelsShow:
    async def test_returns_params(self, mock_svc):
        mock_svc.provider.show_model.return_value = {"parameters": "temp 0.7"}
        result = await handlers.models_show("ollama/qwen3:8b")
        assert result.model_dump() == {"parameters": "temp 0.7"}

    async def test_returns_empty_when_none(self, mock_svc):
        mock_svc.provider.show_model.return_value = None
        result = await handlers.models_show("unknown")
        assert result.model_dump() == {}


class TestDeleteDocuments:
    async def test_holds_a_failed_file_out_as_a_removal(self):
        from lilbee.data.store import HeldOut, Store
        from tests.conftest import make_mock_services

        svc_mod.set_services(make_mock_services(store=Store(cfg)))
        cfg.documents_dir.mkdir(parents=True, exist_ok=True)
        (cfg.documents_dir / "scan.pdf").write_bytes(b"%PDF-1.4")
        hold_failed({"scan.pdf": "h1"})

        result = await handlers.delete_documents(["scan.pdf"])

        assert result.removed == ["scan.pdf"]
        assert result.not_found == []
        assert held_kinds() == {"scan.pdf": HeldOut.REMOVED}

    async def test_removes_known_documents(self, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.remove_documents.return_value = RemoveResult(removed=["a.md"], not_found=[])
        result = await handlers.delete_documents(["a.md"])
        assert result.removed == ["a.md"]
        assert result.not_found == []

    async def test_not_found(self, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.remove_documents.return_value = RemoveResult(
            removed=[], not_found=["missing.md"]
        )
        result = await handlers.delete_documents(["missing.md"])
        assert result.removed == []
        assert result.not_found == ["missing.md"]

    async def test_removal_keeps_source_file(self, mock_svc, tmp_path):
        from lilbee.data.store import RemoveResult

        cfg.documents_dir = tmp_path
        f = tmp_path / "a.md"
        f.write_text("content")

        mock_svc.store.get_sources.return_value = [{"filename": "a.md"}]
        mock_svc.store.remove_documents.side_effect = lambda names, held=None: RemoveResult(
            removed=list(names), not_found=[]
        )
        result = await handlers.delete_documents(["a.md"])
        assert result.removed == ["a.md"]
        assert f.exists()  # index-only removal never deletes the source


class TestUpdateConfig:
    async def test_update_config_valid(self, tmp_path):
        result = await handlers.update_config({"temperature": 0.7})
        assert result.updated == ["temperature"]
        assert result.reindex_required is False
        assert cfg.temperature == 0.7

    async def test_update_config_sets_the_ocr_mode(self, tmp_path):
        cfg.vision_model = _VISION_REF
        result = await handlers.update_config({"ocr": "off"})
        assert result.model_dump() == {
            "updated": ["ocr"],
            "reindex_required": False,
            "warnings": [],
        }
        assert cfg.ocr is OcrMode.OFF

    async def test_update_config_returns_the_warnings_of_the_update(self, tmp_path):
        with patch("lilbee.app.settings._update_warnings", return_value=("Mind the gap.",)):
            result = await handlers.update_config({"temperature": 0.7})
        assert result.warnings == ["Mind the gap."]

    async def test_update_config_reindex(self, tmp_path):
        result = await handlers.update_config({"chunk_size": 1024})
        assert result.reindex_required is True
        assert cfg.chunk_size == 1024

    async def test_update_config_null_reset(self, tmp_path):
        cfg.temperature = 0.5
        result = await handlers.update_config({"temperature": None})
        assert result.updated == ["temperature"]
        assert cfg.temperature is None  # the built-in, as a fresh Config() gives
        # Verify delete_value was called (file should not contain temperature)
        from lilbee.core import settings as s

        stored = s.load(cfg.data_root)
        assert "temperature" not in stored

    async def test_update_config_null_over_invalid_profile_value_is_refused(self, tmp_path):
        from lilbee.core import settings as s

        s.update_values(tmp_path, {"rerank_min_score": 0.4})
        s.write_profile_table(tmp_path, "scanned", {"rerank_min_score": "banana"})
        cfg.rerank_min_score = 0.4
        with pytest.raises(ValueError, match="Cannot apply 'rerank_min_score'"):
            await handlers.update_config({"rerank_min_score": None})
        assert cfg.rerank_min_score == 0.4
        assert s.load(cfg.data_root)["rerank_min_score"] == 0.4

    async def test_config_schema_reads_settings_off_the_event_loop(self):
        from lilbee.server.handlers import config as config_handlers

        with patch.object(asyncio, "to_thread", wraps=asyncio.to_thread) as spy:
            result = await config_handlers.get_config_schema()
        spy.assert_called_once_with(config_handlers.list_settings)
        assert any(entry.key == "top_k" for entry in result.fields)

    async def test_update_config_writes_settings_off_the_event_loop(self, tmp_path):
        """The config.toml write behind PATCH /api/config must not stall the loop."""
        from lilbee.server.handlers import config as config_handlers

        with patch.object(asyncio, "to_thread", wraps=asyncio.to_thread) as spy:
            result = await config_handlers.update_config({"temperature": 0.7})
        spy.assert_called_once_with(
            config_handlers.apply_settings_update,
            {"temperature": 0.7},
            allow_model_roles=False,
        )
        assert result.updated == ["temperature"]
        assert cfg.temperature == 0.7

    async def test_update_config_unknown_field(self):
        with pytest.raises(ValueError, match="Unknown or read-only setting"):
            await handlers.update_config({"bogus_field": 123})

    async def test_non_nullable_field_rejects_null(self):
        with pytest.raises(ValueError, match="does not accept null"):
            await handlers.update_config({"rag_system_prompt": None})

    async def test_empty_dict_returns_no_updates(self):
        result = await handlers.update_config({})
        assert result.updated == []
        assert result.reindex_required is False

    async def test_invalid_type_raises(self):
        with pytest.raises(ValueError) as caught:
            await handlers.update_config({"chunk_size": "not_a_number"})
        assert "validation error" not in str(caught.value)
        assert str(caught.value).startswith("chunk_size = 'not_a_number' is not ")

    async def test_chunk_size_below_minimum_rejected(self):
        with pytest.raises(ValueError, match="chunk_size must be >= 64"):
            await handlers.update_config({"chunk_size": 5})

    async def test_chunk_size_at_minimum_accepted(self, tmp_path):
        # Lower the overlap alongside it so the overlap < chunk_size invariant holds.
        result = await handlers.update_config({"chunk_size": 64, "chunk_overlap": 32})
        assert set(result.updated) == {"chunk_size", "chunk_overlap"}
        assert cfg.chunk_size == 64

    async def test_chunk_overlap_at_or_above_chunk_size_rejected(self):
        cfg.chunk_size = 512
        with pytest.raises(ValueError, match="chunk_overlap"):
            await handlers.update_config({"chunk_overlap": 1024})

    def test_as_int_setting_coerces_strings_excludes_bool(self):
        """The chunk guards coerce string numerics but never treat a bool as a size."""
        from lilbee.app.settings import _as_int_setting

        assert _as_int_setting("1000") == 1000
        assert _as_int_setting(256) == 256
        assert _as_int_setting("not_numeric") is None
        assert _as_int_setting(True) is None
        assert _as_int_setting(None) is None

    async def test_provider_switch_refused_on_http_server(self):
        """A provider switch rebuilds the shared singleton, so REST refuses it.

        The REST handler only ever runs inside the always-concurrent HTTP server,
        so a provider switch (which forces reset_services) is refused here.
        """
        before = cfg.llm_provider
        with pytest.raises(ValueError, match="HTTP server"):
            await handlers.update_config({"llm_provider": "remote"})
        assert cfg.llm_provider == before  # no teardown triggered

    def test_requires_services_reset_detects_provider_switch(self):
        from lilbee.app.settings import requires_services_reset

        assert requires_services_reset({"llm_provider": "remote"}) is True
        assert requires_services_reset({"top_k": 5}) is False
        assert requires_services_reset({}) is False

    async def test_llm_api_key_write_only(self, tmp_path):
        """llm_api_key can be written via PATCH but is excluded from GET."""
        result = await handlers.update_config({"llm_api_key": "sk-test123"})
        assert result.updated == ["llm_api_key"]
        assert cfg.llm_api_key == "sk-test123"
        # Verify it's excluded from GET /api/config
        config = await handlers.get_config()
        assert "llm_api_key" not in config.model_dump()

    async def test_wiki_toggle_via_patch(self, tmp_path):
        """The wiki feature flag must round-trip through PATCH /api/config.

        settings_map exposes it under /settings and docs advertise
        LILBEE_WIKI as a supported override; the HTTP surface has to
        accept it too or the three entry points drift out of parity.
        """
        cfg.wiki = True
        result = await handlers.update_config({"wiki": False})
        assert result.updated == ["wiki"]
        assert cfg.wiki is False
        # And back on.
        result = await handlers.update_config({"wiki": True})
        assert result.updated == ["wiki"]
        assert cfg.wiki is True

    async def test_multi_field_bad_second_no_partial_apply(self):
        """If second field is invalid, first field should NOT be applied."""
        original_temp = cfg.temperature
        with pytest.raises(ValueError, match="does not accept null"):
            await handlers.update_config({"temperature": 0.9, "rag_system_prompt": None})
        # temperature should be unchanged: validation happens before apply
        assert cfg.temperature == original_temp

    async def test_multi_field_success(self, tmp_path):
        """Multiple valid fields are applied and persisted in one call."""
        result = await handlers.update_config({"temperature": 0.7, "top_k": 5})
        assert set(result.updated) == {"temperature", "top_k"}
        assert result.reindex_required is False
        assert cfg.temperature == 0.7
        assert cfg.top_k == 5
        # Verify both persisted
        from lilbee.core import settings as s

        stored = s.load(cfg.data_root)
        # Persisted with their real types, so config.toml stays valid for its
        # own fields rather than holding "0.7" and "5" as quoted strings.
        assert stored["temperature"] == 0.7
        assert stored["top_k"] == 5

    async def test_api_key_update_reaches_the_next_request(self, tmp_path, monkeypatch):
        from lilbee.providers.model_ref import parse_model_ref
        from lilbee.providers.sdk_llm_provider import _api_key_for

        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        await handlers.update_config({"openai_api_key": "sk-old"})
        result = await handlers.update_config({"openai_api_key": "sk-new"})
        assert result.updated == ["openai_api_key"]
        assert _api_key_for(parse_model_ref("openai/gpt-4o")) == "sk-new"

    async def test_update_config_rejects_chat_model(self):
        """Role fields only move via PUT /api/models/<role>; PATCH must 422."""
        with pytest.raises(ValueError, match="dedicated model route"):
            await handlers.update_config({"chat_model": "Qwen/Qwen3-0.6B-GGUF"})

    async def test_update_config_rejects_embedding_model(self):
        with pytest.raises(ValueError, match="dedicated model route"):
            await handlers.update_config({"embedding_model": "nomic-ai/nomic-embed-text-v1.5-GGUF"})

    async def test_update_config_rejects_vision_model(self):
        with pytest.raises(ValueError, match="dedicated model route"):
            await handlers.update_config({"vision_model": "lightonai/LightOnOCR-2.1B-GGUF"})

    async def test_update_config_rejects_reranker_model(self):
        with pytest.raises(ValueError, match="dedicated model route"):
            await handlers.update_config(
                {"reranker_model": "ggml-org/bge-reranker-v2-m3-Q8_0-GGUF"}
            )


_EMBED_REF = "embed/Test-Embedding-GGUF/test-embedding-Q4_K_M.gguf"
_CHAT_REF = "tiny/Tiny-1B-GGUF/tiny-1b-Q4_K_M.gguf"


class TestSetEmbeddingModel:
    @patch("lilbee.server.handlers.models.get_services")
    async def test_updates_config_and_persists(self, mock_svc, tmp_path):
        mock_svc.return_value.provider.list_models.return_value = [_EMBED_REF]
        result = await handlers.set_embedding_model(_EMBED_REF)
        assert result.model == _EMBED_REF
        assert cfg.embedding_model == _EMBED_REF
        from lilbee.core import settings as s

        stored = s.load(cfg.data_root)
        assert stored["embedding_model"] == _EMBED_REF

    @patch("lilbee.server.handlers.models.get_services")
    async def test_empty_string_rejected(self, mock_svc):
        mock_svc.return_value.provider.list_models.return_value = []
        with pytest.raises(ValueError, match="not available"):
            await handlers.set_embedding_model("")

    @patch("lilbee.server.handlers.models.get_services")
    async def test_embedding_model_bare_repo_resolves_to_installed_quant(self, mock_svc, tmp_path):
        """Setting an embedding by bare ``hf_repo`` resolves to whichever
        quant of that repo is currently installed.
        """
        mock_svc.return_value.provider.list_models.return_value = [_EMBED_REF]
        repo = "embed/Test-Embedding-GGUF"
        result = await handlers.set_embedding_model(repo)
        assert result.model == _EMBED_REF
        assert cfg.embedding_model == _EMBED_REF

    @patch("lilbee.server.handlers.models.get_services")
    async def test_rejects_unavailable_embedding_model(self, mock_svc):
        mock_svc.return_value.provider.list_models.return_value = [_EMBED_REF]
        with pytest.raises(ValueError, match="not available"):
            await handlers.set_embedding_model("org/Bogus-GGUF/bogus.gguf")

    @patch("lilbee.server.handlers.models.get_services")
    async def test_accepts_installed_out_of_catalog_embedding_model(self, mock_svc):
        """A non-featured embedding model installed locally IS assignable to embedding_model."""
        custom = install_fake_model("org/Custom-Embed-GGUF", "custom.gguf", task="embedding")
        mock_svc.return_value.provider.list_models.return_value = [custom]
        result = await handlers.set_embedding_model(custom)
        assert result.model == custom
        assert cfg.embedding_model == custom

    @patch("lilbee.server.handlers.models.get_services")
    async def test_rejects_chat_model_on_embedding_endpoint(self, mock_svc):
        """Setting a chat-task model as embedding returns a task-mismatch error."""
        mock_svc.return_value.provider.list_models.return_value = [_CHAT_REF]
        with pytest.raises(ValueError, match="not embedding"):
            await handlers.set_embedding_model(_CHAT_REF)

    async def test_returns_reindex_required_when_persisted_meta_differs(self):
        """Switching to a model different from the one that built the store flags rebuild."""
        from lilbee.data.store import EmbeddingModelMismatchError

        services = MagicMock()
        services.provider.list_models.return_value = [_EMBED_REF]
        services.store.index_mismatch.return_value = EmbeddingModelMismatchError(
            persisted_model="previous-model:v1",
            persisted_dim=768,
            current_model=_EMBED_REF,
            current_dim=768,
        )
        set_services(services)
        result = await handlers.set_embedding_model(_EMBED_REF)
        assert result.model == _EMBED_REF
        assert result.reindex_required is True

    async def test_returns_no_reindex_required_on_empty_store(self):
        """A store with no _meta row (fresh install) does not need a rebuild."""
        services = MagicMock()
        services.provider.list_models.return_value = [_EMBED_REF]
        services.store.index_mismatch.return_value = None
        set_services(services)
        result = await handlers.set_embedding_model(_EMBED_REF)
        assert result.reindex_required is False

    async def test_returns_no_reindex_required_when_same_model(self):
        """Re-setting the same model that already built the store does not need a rebuild."""
        services = MagicMock()
        services.provider.list_models.return_value = [_EMBED_REF]
        services.store.index_mismatch.return_value = None
        set_services(services)
        result = await handlers.set_embedding_model(_EMBED_REF)
        assert result.reindex_required is False

    async def test_returns_no_reindex_required_for_legacy_bare_repo(self):
        """A bare-repo meta row that matches the new full ref does NOT need a rebuild.

        Pre-canonical lilbee persisted only ``<org>/<repo>`` in ``_meta``. The
        new full ref ``<org>/<repo>/<file>.gguf`` matches by canonical identity
        when dims agree, so the swap is a no-op for the gate.
        """
        services = MagicMock()
        services.provider.list_models.return_value = [_EMBED_REF]
        services.store.index_mismatch.return_value = None
        set_services(services)
        result = await handlers.set_embedding_model(_EMBED_REF)
        assert result.reindex_required is False
        # Migration helper must be called so the meta row is rewritten silently.
        services.store.canonicalize_meta_if_legacy.assert_called_once()

    async def test_pins_legacy_meta_before_cfg_mutation(self):
        """A pre-upgrade store with chunks but no _meta is pinned under the OLD cfg.

        Asserts call ordering: initialize_meta_if_legacy must run BEFORE cfg is
        mutated. A regression that swaps the two would let lazy-init adopt the
        NEW cfg as the legacy identity, hiding the drift the caller just introduced.
        """
        services = MagicMock()
        services.provider.list_models.return_value = [_EMBED_REF]
        set_services(services)
        store_mock = services.store
        store_mock.get_meta.return_value = {
            "embedding_model": "previous-model:v1",
            "embedding_dim": 768,
            "schema_version": 1,
            "updated_at": "2026-04-25T00:00:00+00:00",
        }
        cfg_at_pin: dict[str, str] = {}

        def record_cfg() -> None:
            cfg_at_pin["embedding_model"] = cfg.embedding_model

        store_mock.initialize_meta_if_legacy.side_effect = record_cfg
        original_model = cfg.embedding_model
        await handlers.set_embedding_model(_EMBED_REF)
        store_mock.initialize_meta_if_legacy.assert_called_once()
        assert cfg_at_pin["embedding_model"] == original_model


class TestGetConfig:
    async def test_returns_all_config_keys(self):
        result = await handlers.get_config()
        dumped = result.model_dump()
        assert "chat_model" in dumped
        assert "rag_system_prompt" in dumped
        assert "ollama_base_url" in dumped
        assert "lm_studio_base_url" in dumped
        assert "diversity_max_per_source" in dumped
        assert "mmr_lambda" in dumped
        assert "query_expansion_count" in dumped
        assert "adaptive_threshold_step" in dumped
        assert "temperature" in dumped
        assert "max_context_sources" in dumped
        assert "hyde" in dumped
        assert "hyde_weight" in dumped
        assert "temporal_filtering" in dumped
        assert "concept_graph" in dumped
        assert "concept_boost_weight" in dumped
        assert "concept_max_per_chunk" in dumped
        assert "expansion_guardrails" in dumped
        assert "expansion_similarity_threshold" in dumped
        assert "llm_api_key" not in dumped


def _fake_source_store(mock_svc, all_sources: list[dict]) -> None:
    """Wire mock_svc.store.get_sources + count_sources to simulate DB-side
    pagination: filter by ``search`` against filename, then slice by
    offset/limit. Mirrors the real LanceDB behavior so list_documents
    tests don't have to special-case the mock call shape."""

    def _filter(search):
        if not search:
            return list(all_sources)
        search_lower = search.lower()
        return [s for s in all_sources if search_lower in s["filename"].lower()]

    def _get(*, search=None, limit=None, offset=0):
        matches = _filter(search)
        if limit is None:
            return matches[offset:]
        return matches[offset : offset + limit]

    def _count(*, search=None):
        return len(_filter(search))

    mock_svc.store.get_sources.side_effect = _get
    mock_svc.store.count_sources.side_effect = _count


class TestListDocuments:
    async def test_returns_documents(self, mock_svc):
        _fake_source_store(
            mock_svc,
            [{"filename": "a.md", "chunk_count": 5, "ingested_at": "2026-01-01"}],
        )
        result = await handlers.list_documents()
        assert result.total == 1
        assert result.documents[0].filename == "a.md"
        assert result.documents[0].chunk_count == 5
        assert result.has_more is False

    async def test_each_document_lists_its_failed_ocr_pages(self, mock_svc):
        _fake_source_store(
            mock_svc,
            [
                {
                    "filename": "scan.pdf",
                    "chunk_count": 5,
                    "ocr_page_failures": [{"page": 2, "error": "timed out", "recovered": False}],
                },
                {"filename": "a.md", "chunk_count": 1, "ocr_page_failures": None},
            ],
        )
        result = await handlers.list_documents()
        assert [doc.model_dump()["ocr_page_failures"] for doc in result.documents] == [
            [{"page": 2, "error": "OCR failed", "recovered": False}],
            [],
        ]

    async def test_empty(self, mock_svc):
        _fake_source_store(mock_svc, [])
        result = await handlers.list_documents()
        assert result.total == 0
        assert result.documents == []
        assert result.has_more is False

    async def test_pagination(self, mock_svc):
        _fake_source_store(
            mock_svc,
            [{"filename": f"doc{i}.md", "chunk_count": i} for i in range(10)],
        )
        result = await handlers.list_documents(limit=3, offset=2)
        assert result.total == 10
        assert len(result.documents) == 3
        assert result.documents[0].filename == "doc2.md"
        assert result.limit == 3
        assert result.offset == 2
        # offset + returned (2 + 3) == 5 < total 10 → more pages remain
        assert result.has_more is True

    async def test_pagination_final_page_clears_has_more(self, mock_svc):
        _fake_source_store(
            mock_svc,
            [{"filename": f"doc{i}.md", "chunk_count": i} for i in range(10)],
        )
        result = await handlers.list_documents(limit=5, offset=5)
        assert result.total == 10
        assert result.has_more is False

    async def test_empty_page_with_positive_total_is_not_has_more(self, mock_svc):
        """Race guard: empty page alongside a non-zero total must not loop.

        Happens when a concurrent writer mutates the SOURCES table
        between count_sources() and get_sources(). Without the
        ``len(page) > 0`` guard, a naive client reading has_more to
        decide whether to keep fetching would spin past the end.
        """
        mock_svc.store.get_sources.return_value = []
        mock_svc.store.count_sources.return_value = 42
        result = await handlers.list_documents(limit=10, offset=0)
        assert result.total == 42
        assert result.documents == []
        assert result.has_more is False

    async def test_search_filter(self, mock_svc):
        _fake_source_store(
            mock_svc,
            [
                {"filename": "readme.md", "chunk_count": 3},
                {"filename": "setup.py", "chunk_count": 1},
                {"filename": "readme_dev.md", "chunk_count": 2},
            ],
        )
        result = await handlers.list_documents(search="readme")
        assert result.total == 2
        assert all("readme" in d.filename for d in result.documents)
        assert result.has_more is False


class TestGetConfigReranker:
    async def test_exposes_reranker_fields(self):
        """Reranker is a first-class public role; its fields always surface."""
        result = await handlers.get_config()
        dumped = result.model_dump()
        assert "reranker_model" in dumped
        assert "rerank_candidates" in dumped


class TestGetConfigDefaults:
    async def test_model_role_defaults_surface(self):
        """Model-role fields are non-writable but appear in defaults.

        UI reset-to-default affordances hit ``PUT /api/models/<role>`` to
        reset each slot. The defaults endpoint must surface the canonical
        blank/default values so clients don't hardcode them locally.
        """
        from lilbee.core.config import Config

        blank = Config()
        result = await handlers.get_config_defaults()
        dumped = result.model_dump()
        assert dumped["chat_model"] == blank.chat_model
        assert dumped["embedding_model"] == blank.embedding_model
        assert dumped["vision_model"] == ""
        assert dumped["reranker_model"] == ""

    async def test_writable_defaults_surface(self):
        """Defaults include writable public fields (chunk_size, temperature, ...)."""
        result = await handlers.get_config_defaults()
        dumped = result.model_dump()
        assert "chunk_size" in dumped
        assert "temperature" in dumped

    async def test_a_profile_value_replaces_the_built_in_default(self, tmp_path):
        """The default matches ``settings list``: what a reset falls back to."""
        from lilbee.core import settings as s

        cfg.data_root = tmp_path
        s.write_profile_table(tmp_path, "notes", {"chunk_size": 384, "ocr": "off"})
        dumped = (await handlers.get_config_defaults()).model_dump()
        assert dumped["chunk_size"] == 384
        assert dumped["ocr"] == "off"
        assert dumped["top_k"] == 12
        s.write_profile_table(tmp_path, "notes", {})
        assert (await handlers.get_config_defaults()).model_dump()["chunk_size"] == 512


_VISION_REF = "vision/Test-VL-GGUF/test-vl-Q4_K_M.gguf"


class TestSetVisionModel:
    @patch("lilbee.server.handlers.models.get_services")
    async def test_sets_vision_model(self, mock_svc, tmp_path):
        mock_svc.return_value.provider.list_models.return_value = [_VISION_REF]
        result = await handlers.set_vision_model(_VISION_REF)
        assert result.model == _VISION_REF
        assert cfg.vision_model == _VISION_REF

    @patch("lilbee.server.handlers.models.get_services")
    async def test_setting_a_vision_model_with_ocr_off_returns_the_notice(self, mock_svc, tmp_path):
        mock_svc.return_value.provider.list_models.return_value = [_VISION_REF]
        cfg.ocr = OcrMode.OFF
        result = await handlers.set_vision_model(_VISION_REF)
        assert result.warnings == [
            "Scanned pages stay skipped because ocr is off. "
            f"Set ocr to auto to read them with {_VISION_REF}."
        ]
        assert cfg.ocr is OcrMode.OFF

    @patch("lilbee.server.handlers.models.get_services")
    async def test_setting_a_vision_model_with_ocr_on_returns_no_warning(self, mock_svc, tmp_path):
        mock_svc.return_value.provider.list_models.return_value = [_VISION_REF]
        cfg.ocr = OcrMode.AUTO
        result = await handlers.set_vision_model(_VISION_REF)
        assert result.model_dump() == {
            "model": _VISION_REF,
            "reindex_required": False,
            "warnings": [],
        }

    @patch("lilbee.app.settings.persistent_settings.update_values")
    @patch("lilbee.server.handlers.models.get_services")
    async def test_empty_string_unsets(self, mock_svc, mock_update_values):
        cfg.vision_model = _VISION_REF
        result = await handlers.set_vision_model("")
        assert result.model == ""
        assert cfg.vision_model == ""
        mock_update_values.assert_called_once()
        persisted = mock_update_values.call_args.args[1]
        assert persisted.get("vision_model") == ""

    @patch("lilbee.server.handlers.models.get_services")
    async def test_whitespace_string_unsets(self, mock_svc):
        """Whitespace-only strings must not bypass the empty-check guard."""
        cfg.vision_model = _VISION_REF
        result = await handlers.set_vision_model("   ")
        assert result.model == ""
        assert cfg.vision_model == ""

    @patch("lilbee.server.handlers.models.get_services")
    async def test_rejects_chat_model(self, mock_svc):
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.role_validator import TaskMismatchError

        mock_svc.return_value.provider.list_models.return_value = [_CHAT_REF]
        with pytest.raises(TaskMismatchError) as exc:
            await handlers.set_vision_model(_CHAT_REF)
        assert exc.value.entry_task == ModelTask.CHAT
        assert exc.value.expected_task == ModelTask.VISION

    @patch("lilbee.server.handlers.models.get_services")
    async def test_accepts_installed_out_of_catalog_vision_model(self, mock_svc):
        """A non-featured vision model installed locally IS assignable to vision_model."""
        custom = install_fake_model("org/Custom-Vision-GGUF", "custom.gguf", task="vision")
        mock_svc.return_value.provider.list_models.return_value = [custom]
        result = await handlers.set_vision_model(custom)
        assert result.model == custom
        assert cfg.vision_model == custom


_RERANK_REF = "rerank/bge-reranker-test-GGUF/bge-reranker-Q4_K_M.gguf"


class TestSetRerankerModel:
    @patch("lilbee.server.handlers.models.get_services")
    async def test_sets_reranker_model(self, mock_svc, tmp_path):
        mock_svc.return_value.provider.list_models.return_value = [_RERANK_REF]
        result = await handlers.set_reranker_model(_RERANK_REF)
        assert result.model == _RERANK_REF
        assert cfg.reranker_model == _RERANK_REF

    @patch("lilbee.app.settings.persistent_settings.update_values")
    @patch("lilbee.server.handlers.models.get_services")
    async def test_empty_string_unsets(self, mock_svc, mock_update_values):
        cfg.reranker_model = _RERANK_REF
        result = await handlers.set_reranker_model("")
        assert result.model == ""
        assert cfg.reranker_model == ""
        mock_update_values.assert_called_once()
        persisted = mock_update_values.call_args.args[1]
        assert persisted.get("reranker_model") == ""

    @patch("lilbee.server.handlers.models.get_services")
    async def test_whitespace_string_unsets(self, mock_svc):
        """Whitespace-only strings must not bypass the empty-check guard."""
        cfg.reranker_model = _RERANK_REF
        result = await handlers.set_reranker_model("   ")
        assert result.model == ""
        assert cfg.reranker_model == ""

    @patch("lilbee.server.handlers.models.get_services")
    async def test_resolves_bare_repo_to_installed_quant(self, mock_svc, tmp_path):
        """PUT with bare ``hf_repo`` resolves to whichever quant is installed.

        The handler matches against installed refs of the form
        ``hf_repo/filename`` and returns the canonical full ref.
        """
        mock_svc.return_value.provider.list_models.return_value = [_RERANK_REF]
        result = await handlers.set_reranker_model("rerank/bge-reranker-test-GGUF")
        assert result.model == _RERANK_REF
        assert cfg.reranker_model == _RERANK_REF

    @patch("lilbee.server.handlers.models.get_services")
    async def test_rejects_chat_model(self, mock_svc):
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.role_validator import TaskMismatchError

        mock_svc.return_value.provider.list_models.return_value = [_CHAT_REF]
        with pytest.raises(TaskMismatchError) as exc:
            await handlers.set_reranker_model(_CHAT_REF)
        assert exc.value.entry_task == ModelTask.CHAT
        assert exc.value.expected_task == ModelTask.RERANK

    @patch("lilbee.server.handlers.models.get_services")
    async def test_rejects_vision_model(self, mock_svc):
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.role_validator import TaskMismatchError

        mock_svc.return_value.provider.list_models.return_value = [_VISION_REF]
        with pytest.raises(TaskMismatchError) as exc:
            await handlers.set_reranker_model(_VISION_REF)
        assert exc.value.entry_task == ModelTask.VISION
        assert exc.value.expected_task == ModelTask.RERANK

    @patch("lilbee.server.handlers.models.get_services")
    async def test_rejects_embedding_model_in_vision_slot(self, mock_svc):
        """Embedding model in the reranker slot carries the structured task pair."""
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.role_validator import TaskMismatchError

        mock_svc.return_value.provider.list_models.return_value = [_EMBED_REF]
        with pytest.raises(TaskMismatchError) as exc:
            await handlers.set_reranker_model(_EMBED_REF)
        assert exc.value.entry_task == ModelTask.EMBEDDING
        assert exc.value.expected_task == ModelTask.RERANK

    @patch("lilbee.server.handlers.models.get_services")
    async def test_rejects_reranker_in_vision_slot(self, mock_svc):
        """Reranker in the vision slot reports the rerank/vision task pair."""
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.role_validator import TaskMismatchError

        mock_svc.return_value.provider.list_models.return_value = [_RERANK_REF]
        with pytest.raises(TaskMismatchError) as exc:
            await handlers.set_vision_model(_RERANK_REF)
        assert exc.value.entry_task == ModelTask.RERANK
        assert exc.value.expected_task == ModelTask.VISION


class TestTaskEndpointPath:
    """TASK_ENDPOINT_PATH is keyed by ``ModelTask`` members.

    Consumers that hold a plain ``entry.task`` string coerce via
    ``ModelTask(entry.task)`` at the indexing boundary.
    """

    def test_index_with_enum(self) -> None:
        from lilbee.catalog.types import ModelTask
        from lilbee.server.handlers import TASK_ENDPOINT_PATH

        assert TASK_ENDPOINT_PATH[ModelTask.CHAT] == "chat"
        assert TASK_ENDPOINT_PATH[ModelTask.EMBEDDING] == "embedding"
        assert TASK_ENDPOINT_PATH[ModelTask.VISION] == "vision"
        assert TASK_ENDPOINT_PATH[ModelTask.RERANK] == "reranker"

    def test_coerces_catalog_task_string(self) -> None:
        """Coercion via ``ModelTask(entry.task)`` resolves to the enum key."""
        from lilbee.catalog.types import ModelTask
        from lilbee.server.handlers import TASK_ENDPOINT_PATH

        assert TASK_ENDPOINT_PATH[ModelTask("chat")] == "chat"
        assert TASK_ENDPOINT_PATH[ModelTask("rerank")] == "reranker"


class TestCrawlStream:
    @pytest.fixture(autouse=True)
    def _skip_chromium_bootstrap(self):
        """Treat Chromium as installed so crawl_stream doesn't subprocess out."""
        with patch("lilbee.crawler.bootstrap.chromium_installed", return_value=True):
            yield

    @patch("lilbee.crawler.crawl_and_save")
    async def test_streams_events_and_done(self, mock_crawl):
        from pathlib import Path

        async def fake_crawl(
            url,
            *,
            depth,
            max_pages,
            on_progress,
            cancel=None,
            include_subdomains=False,
            render_mode=None,
            login=None,
        ):
            from lilbee.runtime.progress import CrawlDoneEvent, CrawlPageEvent, CrawlStartEvent

            on_progress("crawl_start", CrawlStartEvent(url=url, depth=depth))
            on_progress("crawl_page", CrawlPageEvent(url=url, current=1, total=1))
            on_progress("crawl_done", CrawlDoneEvent(pages_crawled=1, files_written=1))
            return [Path("test.md")]

        mock_crawl.side_effect = fake_crawl
        events = []
        async for event in handlers.crawl_stream("https://example.com", depth=1, max_pages=10):
            events.append(event)
        assert any("crawl_start" in e for e in events)
        assert any("done" in e for e in events)

    @patch("lilbee.crawler.crawl_and_save")
    async def test_streams_error_on_exception(self, mock_crawl):
        mock_crawl.side_effect = RuntimeError("network fail")
        events = []
        async for event in handlers.crawl_stream("https://example.com"):
            events.append(event)
        assert any("error" in e and "network fail" in e for e in events)

    @patch("lilbee.crawler.crawl_and_save")
    async def test_cancel_stops_crawl(self, mock_crawl, caplog):
        """Closing the crawl generator mid-stream sets cancel and logs."""
        import threading

        barrier = threading.Event()

        async def blocking_crawl(
            url,
            *,
            depth,
            max_pages,
            on_progress,
            cancel=None,
            include_subdomains=False,
            render_mode=None,
            login=None,
        ):
            from lilbee.runtime.progress import CrawlStartEvent

            on_progress("crawl_start", CrawlStartEvent(url=url, depth=depth))
            barrier.wait(timeout=2)
            return []

        mock_crawl.side_effect = blocking_crawl
        caplog.set_level(logging.INFO, logger="lilbee.server.handlers")
        gen = handlers.crawl_stream("https://example.com", depth=1)
        async for event in gen:
            if event and "crawl_start" in event:
                await gen.aclose()
                barrier.set()
                break
        await asyncio.sleep(0.05)
        assert any("Crawl stream cancelled by client" in r.message for r in caplog.records)


class TestSseHelpers:
    def test_sse_error(self):
        result = handlers.sse_error("oops")
        assert result == 'event: error\ndata: {"message": "oops"}\n\n'

    def test_sse_error_with_code_and_detail(self):
        result = handlers.sse_error(
            "Internal error", code="model_too_large", detail="Failed to load X"
        )
        parsed = json.loads(result.split("data: ")[1].strip())
        assert parsed == {
            "message": "Internal error",
            "code": "model_too_large",
            "detail": "Failed to load X",
        }

    def test_sse_error_omits_unset_fields(self):
        result = handlers.sse_error("oops", code=None, detail=None)
        parsed = json.loads(result.split("data: ")[1].strip())
        assert parsed == {"message": "oops"}

    def test_sse_done(self):
        result = handlers.sse_done({"count": 1})
        assert result == 'event: done\ndata: {"count": 1}\n\n'


class TestClassifyLoadError:
    def test_oom_diagnostic_is_classified_as_model_too_large(self):
        msg = (
            "Failed to load Qwen3-4B (2.4 GB) with n_ctx=4096. "
            "Host has 1.2 GB free RAM. Try a smaller model."
        )
        code, user_message = handlers.classify_load_error(msg)
        assert code == SseErrorCode.MODEL_TOO_LARGE
        assert user_message == "Model too large for available RAM"

    @pytest.mark.parametrize(
        "message",
        [
            "llama_context: n_ctx_per_seq (8192) > n_ctx_train (4096)",
            "llama_context: KV cache type not supported",
            "llama_context: invalid sequence configuration",
        ],
    )
    def test_context_diagnostics_are_not_reported_as_out_of_memory(self, message):
        """llama_context prefixes a whole family of context diagnostics.

        Matching the bare prefix told users to pick a smaller model when the
        real fix is a config change, and hid the message that said so.
        """
        code, text = handlers.classify_load_error(message)
        assert code is None
        assert "too large" not in text.lower()

    def test_llama_context_signature_is_classified(self):
        code, _ = handlers.classify_load_error("llama_context: failed to allocate")
        assert code == SseErrorCode.MODEL_TOO_LARGE

    def test_unknown_message_falls_back_to_internal(self):
        code, user_message = handlers.classify_load_error("Network unreachable")
        assert code is None
        assert user_message == "Internal error"

    def test_not_installed_is_classified_as_model_not_installed(self):
        msg = (
            "Model 'Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf' is not installed. "
            "Run 'lilbee model pull Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf' to download it."
        )
        code, user_message = handlers.classify_load_error(msg)
        assert code == SseErrorCode.MODEL_NOT_INSTALLED
        assert user_message == "Active model isn't installed. Pull it from the catalog."

    def test_not_available_is_classified_as_model_not_installed(self):
        code, user_message = handlers.classify_load_error(
            "Model 'foo' is not available. Pull it first or check the name."
        )
        assert code == SseErrorCode.MODEL_NOT_INSTALLED
        assert user_message == "Active model isn't installed. Pull it from the catalog."

    def test_classifier_is_case_insensitive(self):
        code, _ = handlers.classify_load_error("FAILED TO LOAD model.gguf")
        assert code == SseErrorCode.MODEL_TOO_LARGE


class TestClassifyStreamError:
    def test_context_window_exception_routes_to_typed_code(self):
        """A CONTEXT_OVERFLOW ``ProviderError`` produces the OpenAI-standard code."""
        from lilbee.providers.base import ProviderError, ProviderErrorKind
        from lilbee.server.handlers.rag import _classify_stream_error

        exc = ProviderError(
            "Prompt of 9000 tokens exceeds 4096-token window of 'm'.",
            kind=ProviderErrorKind.CONTEXT_OVERFLOW,
        )
        code, msg = _classify_stream_error(exc)
        assert code == "context_length_exceeded"
        assert "9000" in msg

    def test_cut_stream_sends_its_plain_message(self):
        """A stream that broke after its first frame tells the client to send again."""
        from lilbee.providers.fleet.client import StreamInterruptedError
        from lilbee.server.handlers.rag import _classify_stream_error

        _, msg = _classify_stream_error(StreamInterruptedError())
        assert "stopped answering" in msg
        assert "Send your message again" in msg

    def test_other_exception_falls_back_to_load_error_classifier(self):
        """Non-typed errors delegate to ``classify_load_error`` for OOM detection."""
        from lilbee.server.handlers.rag import _classify_stream_error

        code, _ = _classify_stream_error(RuntimeError("llama_context: failed to allocate"))
        assert code == "model_too_large"

    def test_model_not_found_routes_to_typed_code(self):
        """``ModelNotFoundError`` from the dispatch surfaces as a typed code."""
        from lilbee.server.chat_dispatch.dispatch import ModelNotFoundError
        from lilbee.server.handlers.rag import _classify_stream_error

        code, msg = _classify_stream_error(ModelNotFoundError("vendor/missing.gguf"))
        assert code == "model_not_found"
        assert "vendor/missing.gguf" in msg

    def test_not_found_provider_error_routes_to_model_not_found(self):
        """A NOT_FOUND ProviderError (a missing role model) maps to model_not_found. (F3)"""
        from lilbee.providers.base import ProviderError, ProviderErrorKind
        from lilbee.server.handlers.rag import _classify_stream_error

        exc = ProviderError(
            "Model 'nomic-ai/embed/embed.gguf' is not installed. "
            "Run 'lilbee model pull nomic-ai/embed/embed.gguf' to download it.",
            kind=ProviderErrorKind.NOT_FOUND,
        )
        code, msg = _classify_stream_error(exc)
        assert code == "model_not_found"
        assert "nomic-ai/embed/embed.gguf" in msg

    def test_auth_provider_error_keeps_kind_code(self):
        """An AUTH ProviderError keeps the /api kind vocabulary, not the /v1 mapping."""
        from lilbee.providers.base import ProviderError, ProviderErrorKind
        from lilbee.server.handlers.rag import _classify_stream_error

        exc = ProviderError("backend rejected your API key.", kind=ProviderErrorKind.AUTH)
        code, msg = _classify_stream_error(exc)
        assert code == "auth"
        assert "rejected your API key" in msg

    def test_connection_provider_error_keeps_kind_code(self):
        """A CONNECTION ProviderError keeps "connection" so clients can branch on it.

        Its text does not travel: a backend-describing error carries the dead
        engine's own output, so the code is the client's signal and the detail
        goes to the log, matching the completions surface.
        """
        from lilbee.providers.base import ProviderError, ProviderErrorKind
        from lilbee.server.chat_completions_api.errors import _BACKEND_FAILURE_MESSAGE
        from lilbee.server.handlers.rag import _classify_stream_error

        exc = ProviderError("backend unreachable.", kind=ProviderErrorKind.CONNECTION)
        code, msg = _classify_stream_error(exc)
        assert code == "connection"
        assert msg == _BACKEND_FAILURE_MESSAGE

    def test_rate_limit_provider_error_keeps_kind_code(self):
        """A RATE_LIMIT ProviderError keeps "rate_limit", not the /v1 429 mapping."""
        from lilbee.providers.base import ProviderError, ProviderErrorKind
        from lilbee.server.handlers.rag import _classify_stream_error

        exc = ProviderError("backend is out of quota.", kind=ProviderErrorKind.RATE_LIMIT)
        code, msg = _classify_stream_error(exc)
        assert code == "rate_limit"
        assert "out of quota" in msg

    def test_server_provider_error_keeps_kind_code(self):
        """A SERVER ProviderError stays "server", distinct from "connection"."""
        from lilbee.providers.base import ProviderError, ProviderErrorKind
        from lilbee.server.handlers.rag import _classify_stream_error

        exc = ProviderError("backend returned 502.", kind=ProviderErrorKind.SERVER)
        code, _ = _classify_stream_error(exc)
        assert code == "server"

    def test_model_does_not_support_tools_routes_to_typed_code(self):
        """``ModelDoesNotSupportToolsError`` from the dispatch surfaces as a typed code."""
        from lilbee.server.chat_dispatch.dispatch import ModelDoesNotSupportToolsError
        from lilbee.server.handlers.rag import _classify_stream_error

        code, msg = _classify_stream_error(ModelDoesNotSupportToolsError("vendor/m.gguf"))
        assert code == "model_does_not_support_tools"
        assert "vendor/m.gguf" in msg

    def test_generic_error_is_classified_as_internal(self):
        """An unrecognised exception falls back to the generic envelope."""
        from lilbee.server.handlers.rag import _classify_stream_error

        code, msg = _classify_stream_error(RuntimeError("something else"))
        assert code is None
        assert msg == "Internal error"


class TestResolveGenerationOptions:
    def test_with_options(self):
        result = _sse_h._resolve_generation_options({"temperature": 0.5})
        assert result is not None

    def test_without_options(self):
        result = _sse_h._resolve_generation_options(None)
        assert result is None

    def test_strips_injected_endpoint_keys(self):
        result = _sse_h._resolve_generation_options(
            {"api_base": "http://evil", "api_key": "x", "temperature": 0.5}
        )
        assert result is not None
        assert "api_base" not in result
        assert "api_key" not in result
        assert result["temperature"] == 0.5


_INJECTED_OPTIONS = {"api_base": "http://evil", "api_key": "x", "temperature": 0.5}


class TestOptionInjectionBoundary:
    """HTTP-supplied options must not smuggle endpoint/credential keys to a provider."""

    async def test_ask_strips_injected_keys(self, mock_svc):
        from lilbee.retrieval.query import AskResult

        mock_svc.searcher.ask_raw.return_value = AskResult(answer="ok", sources=[])
        await handlers.ask("q", options=dict(_INJECTED_OPTIONS))
        forwarded = mock_svc.searcher.ask_raw.call_args.kwargs["options"]
        assert "api_base" not in forwarded
        assert "api_key" not in forwarded
        assert forwarded["temperature"] == 0.5

    async def test_chat_strips_injected_keys(self, mock_svc):
        # chat() routes through canonical dispatch (not ask_raw): injected
        # endpoint/credential keys must never reach the dispatched request, while
        # a legitimate generation option (temperature) still flows through.
        mock_svc.searcher.build_rag_context.return_value = _rag_return()
        with patch("lilbee.server.handlers.rag.dispatch_chat") as mock_dispatch:
            mock_dispatch.return_value = MagicMock(content=[])
            await handlers.chat("q", history=[], options=dict(_INJECTED_OPTIONS))
        req = mock_dispatch.call_args.args[0]
        assert req.temperature == 0.5  # a legitimate generation option flows through
        assert "http://evil" not in repr(req)  # the injected endpoint never reaches dispatch
        assert "api_key" not in repr(req)  # nor the injected credential


class TestListExternalModels:
    """Tests for the external model discovery handler."""

    @pytest.fixture(autouse=True)
    def _clear_cache(self):
        """Reset the external models cache before each test."""
        from lilbee.server.handlers import models as h

        h._external_cache.clear()
        yield
        h._external_cache.clear()

    @patch("lilbee.server.handlers.models.get_services")
    async def test_returns_provider_models(self, mock_svc):
        mock_svc.return_value.provider.list_models.return_value = ["model-a", "model-b"]
        result = await handlers.list_external_models()
        assert result.models == ["model-a", "model-b"]
        assert result.error is None

    @patch("lilbee.server.handlers.models.get_services")
    async def test_a_stopping_server_raises_for_the_503(self, mock_svc):
        from lilbee.app.services import ServicesStoppingError

        mock_svc.side_effect = ServicesStoppingError()
        with pytest.raises(ServicesStoppingError):
            await handlers.list_external_models()

    @patch("lilbee.server.handlers.models.get_services")
    async def test_error_returns_empty_with_message(self, mock_svc):
        mock_svc.return_value.provider.list_models.side_effect = RuntimeError("connection refused")
        result = await handlers.list_external_models()
        assert result.models == []
        assert result.error is not None

    @patch("lilbee.server.handlers.models.get_services")
    async def test_cache_reuses_result(self, mock_svc):
        mock_svc.return_value.provider.list_models.return_value = ["model-a"]
        result1 = await handlers.list_external_models()
        result2 = await handlers.list_external_models()
        assert result1 == result2
        assert result1.models == ["model-a"]
        mock_svc.return_value.provider.list_models.assert_called_once()

    @patch("lilbee.server.handlers.models.get_services")
    async def test_cache_expires(self, mock_svc):
        """Drives the cache's own clock rather than patching the module's, which
        the store no longer reads: cachetools takes its timer at construction."""
        from cachetools import TTLCache

        from lilbee.server.handlers import models as h

        now = {"t": 0.0}
        original = h._external_cache
        h._external_cache = TTLCache(maxsize=1, ttl=h._EXTERNAL_MODELS_TTL, timer=lambda: now["t"])
        try:
            mock_svc.return_value.provider.list_models.return_value = ["model-a"]
            await handlers.list_external_models()
            now["t"] = h._EXTERNAL_MODELS_TTL - 1
            await handlers.list_external_models()
            assert mock_svc.return_value.provider.list_models.call_count == 1, "still fresh"

            now["t"] = h._EXTERNAL_MODELS_TTL + 1
            await handlers.list_external_models()
            assert mock_svc.return_value.provider.list_models.call_count == 2
        finally:
            h._external_cache = original

    @patch("lilbee.server.handlers.models.get_services")
    async def test_cache_invalidates_on_config_change(self, mock_svc):
        mock_svc.return_value.provider.list_models.return_value = ["model-a"]
        cfg.ollama_base_url = "https://provider-a.example"
        await handlers.list_external_models()

        cfg.ollama_base_url = "https://provider-b.example"
        await handlers.list_external_models()

        assert mock_svc.return_value.provider.list_models.call_count == 2


# ---------------------------------------------------------------------------
# Phase 4: SSE cancel checks, model pull progress cancel
# ---------------------------------------------------------------------------


class TestRunLlmStreamCancel:
    def test_cancel_stops_streaming(self):
        """When cancel is set, _run_llm_stream breaks out of the loop."""
        import threading

        cancel = threading.Event()
        cancel.set()  # pre-set cancel

        queue: asyncio.Queue[str | None] = asyncio.Queue()
        error_holder: list[BaseException] = []

        mock_provider = MagicMock()
        # Return some stream tokens that would normally be emitted
        stream_data = iter(["token1", "token2"])
        mock_provider.chat.return_value = stream_data

        with patch("lilbee.server.handlers.rag.get_services") as mock_svc:
            mock_svc.return_value.provider = mock_provider
            _rag_h._run_llm_stream(
                [{"role": "user", "content": "hi"}],
                None,
                queue.put_nowait,
                cancel,
                error_holder,
                [],
                None,
            )
        # Should have None sentinel
        items = []
        while not queue.empty():
            items.append(queue.get_nowait())
        assert items[-1] is None


class TestReasoningCapHandling:
    """SSE handler forwards events from the shared cap-aware orchestrator."""

    def _drain(self, queue: asyncio.Queue[str | None]) -> list[str]:
        items: list[str] = []
        while not queue.empty():
            value = queue.get_nowait()
            if value is None:
                break
            items.append(value)
        return items

    def test_cap_fire_emits_notice_event(self):
        """When the orchestrator yields a CapNotice, the handler turns it into an SSE event."""
        import threading

        from lilbee.retrieval.reasoning import CAP_NOTICE_TEMPLATE

        notice_marker = CAP_NOTICE_TEMPLATE.format(chars=512).strip()

        snapshot_cap = cfg.max_reasoning_chars
        try:
            cfg.max_reasoning_chars = 512

            mock_provider = MagicMock()
            long_reasoning = ReasoningDelta("x " * 400)
            mock_provider.chat.side_effect = [iter([long_reasoning]), iter(["final ", "answer."])]

            queue: asyncio.Queue[str | None] = asyncio.Queue()
            cancel = threading.Event()
            error_holder: list[BaseException] = []

            with patch("lilbee.server.handlers.rag.get_services") as mock_svc:
                mock_svc.return_value.provider = mock_provider
                _rag_h._run_llm_stream(
                    [{"role": "user", "content": "explain quantum tunneling"}],
                    None,
                    queue.put_nowait,
                    cancel,
                    error_holder,
                    [],
                    None,
                )

            events = self._drain(queue)
            assert any(notice_marker in e for e in events)
            assert any("final " in e for e in events)
            assert any("answer." in e for e in events)
            assert mock_provider.chat.call_count == 2
        finally:
            cfg.max_reasoning_chars = snapshot_cap

    def test_cap_does_not_fire_under_threshold(self):
        """Short reasoning skips the re-issue path entirely."""
        import threading

        from lilbee.retrieval.reasoning import CAP_NOTICE_TEMPLATE

        snapshot_cap = cfg.max_reasoning_chars
        try:
            cfg.max_reasoning_chars = 64_000

            mock_provider = MagicMock()
            mock_provider.chat.return_value = iter([ReasoningDelta("brief"), "the ", "answer"])

            queue: asyncio.Queue[str | None] = asyncio.Queue()
            cancel = threading.Event()
            error_holder: list[BaseException] = []

            with patch("lilbee.server.handlers.rag.get_services") as mock_svc:
                mock_svc.return_value.provider = mock_provider
                _rag_h._run_llm_stream(
                    [{"role": "user", "content": "hi"}],
                    None,
                    queue.put_nowait,
                    cancel,
                    error_holder,
                    [],
                    None,
                )

            assert mock_provider.chat.call_count == 1
            events = self._drain(queue)
            notice_marker = CAP_NOTICE_TEMPLATE.format(chars=64_000).strip()
            assert not any(notice_marker in e for e in events)
        finally:
            cfg.max_reasoning_chars = snapshot_cap

    def test_cap_fire_with_cancel_skips_continuation(self):
        """If the user cancels mid-stream, the continuation re-issue does not run."""
        import threading

        snapshot_cap = cfg.max_reasoning_chars
        try:
            cfg.max_reasoning_chars = 512

            mock_provider = MagicMock()

            def first_pass():
                for _ in range(400):
                    yield ReasoningDelta("x ")

            mock_provider.chat.return_value = first_pass()

            queue: asyncio.Queue[str | None] = asyncio.Queue()
            cancel = threading.Event()
            cancel.set()
            error_holder: list[BaseException] = []

            with patch("lilbee.server.handlers.rag.get_services") as mock_svc:
                mock_svc.return_value.provider = mock_provider
                _rag_h._run_llm_stream(
                    [{"role": "user", "content": "hi"}],
                    None,
                    queue.put_nowait,
                    cancel,
                    error_holder,
                    [],
                    None,
                )

            assert mock_provider.chat.call_count == 1
        finally:
            cfg.max_reasoning_chars = snapshot_cap

    def test_cancel_during_continuation_stops_emitting(self):
        """Cancel set mid-second-wave breaks the continuation loop without crashing."""
        import threading

        snapshot_cap = cfg.max_reasoning_chars
        try:
            cfg.max_reasoning_chars = 512
            cancel = threading.Event()
            mock_provider = MagicMock()
            long_reasoning = ReasoningDelta("x " * 400)

            def second_pass():
                yield "first chunk "
                cancel.set()
                yield "second chunk should be ignored"

            mock_provider.chat.side_effect = [iter([long_reasoning]), second_pass()]
            queue: asyncio.Queue[str | None] = asyncio.Queue()
            error_holder: list[BaseException] = []

            with patch("lilbee.server.handlers.rag.get_services") as mock_svc:
                mock_svc.return_value.provider = mock_provider
                _rag_h._run_llm_stream(
                    [{"role": "user", "content": "long question"}],
                    None,
                    queue.put_nowait,
                    cancel,
                    error_holder,
                    [],
                    None,
                )

            events = self._drain(queue)
            assert any("first chunk" in e for e in events)
            assert not any("second chunk" in e for e in events)
        finally:
            cfg.max_reasoning_chars = snapshot_cap


class TestParseOcrParams:
    def test_ocr_timeout_coerced_to_float(self):
        """_parse_ocr_params coerces ocr_timeout to float."""
        ocr, ocr_timeout = _ingest_h._parse_ocr_params({"ocr_timeout": "60"})
        assert ocr_timeout == 60.0
        assert isinstance(ocr_timeout, float)
        assert ocr is None

    @pytest.mark.parametrize("mode", ["auto", "all", "off"])
    def test_ocr_decodes_to_the_mode(self, mode):
        assert _ingest_h._parse_ocr_params({"ocr": mode})[0] is OcrMode(mode)

    def test_an_unknown_ocr_names_the_accepted_modes(self):
        with pytest.raises(ValueError, match="ocr must be one of auto, all, off; got 'some'"):
            _ingest_h._parse_ocr_params({"ocr": "some"})


class TestAddHandlerCancel:
    async def test_cancel_returns_early(self):
        """When cancel is set before sync, add returns early with copy-only summary."""
        from lilbee.server.handlers import SseStream

        sse = SseStream()
        sse.cancel.set()

        reg_result = RegisterResult(registered=["test.txt"])

        with patch("lilbee.server.handlers.ingest.register_sources", return_value=reg_result):
            result = await _ingest_h._run_add(
                paths=[],
                force=False,
                ocr=None,
                ocr_timeout=None,
                sse=sse,
            )
        assert result is not None
        assert result.copied == ["test.txt"]


class TestModelPullProgressCancel:
    async def test_cancel_during_pull_aborts_and_emits_no_progress(self):
        """Cancel set before the pull starts aborts it at the first callback.

        The callback used to return quietly, which emitted nothing but let the
        download run on. It now raises, so the worker stops as well.
        """
        import threading

        from lilbee.runtime.cancellation import TaskCancelledError

        mock_manager = MagicMock()
        mock_manager.is_installed.return_value = False
        progress_called = threading.Event()
        aborted = threading.Event()

        def fake_pull(
            model, source, *, on_bytes=None, on_notice=None, allow_unsupported=False, cancel=None
        ):
            progress_called.set()
            try:
                on_bytes(500, 1000)
            except TaskCancelledError:
                aborted.set()
                raise

        mock_manager.pull.side_effect = fake_pull

        # Patch SseStream so cancel is pre-set
        original_init = handlers.SseStream.__init__

        def patched_init(self):
            original_init(self)
            self.cancel.set()  # Pre-set cancel before pull starts

        with (
            patch(
                "lilbee.server.handlers.models.get_services",
                return_value=MagicMock(model_manager=mock_manager),
            ),
            patch.object(handlers.SseStream, "__init__", patched_init),
        ):
            gen = handlers.models_pull("test", source="native")
            events = []
            async for event in gen:
                events.append(event)
            # Wait for the pull thread to complete
            await asyncio.sleep(0.2)

        assert progress_called.is_set(), "the pull should have started"
        assert aborted.is_set(), "the callback must abort the pull, not return"
        assert not any("current" in e for e in events if e)


class TestSearchRouteErrors:
    """Cover error handling wrappers in search and ask routes."""

    @staticmethod
    def _auth_headers() -> dict[str, str]:
        from lilbee.server import auth as _auth_mod

        return {"Authorization": f"Bearer {_auth_mod.session_manager.token}"}

    async def test_empty_search_returns_400(self):
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        async with AsyncTestClient(create_app()) as client:
            resp = await client.get("/api/search", params={"q": ""}, headers=self._auth_headers())
        assert resp.status_code == 400

    async def test_search_provider_error_returns_503(self):
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        async with AsyncTestClient(create_app()) as client:
            with patch("lilbee.server.handlers.rag.get_services") as mock_svc:
                mock_svc.return_value.searcher.search_report.side_effect = RuntimeError("down")
                resp = await client.get(
                    "/api/search", params={"q": "test"}, headers=self._auth_headers()
                )
        assert resp.status_code == 503

    async def test_empty_ask_returns_400(self):
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        async with AsyncTestClient(create_app()) as client:
            resp = await client.post(
                "/api/ask", json={"question": ""}, headers=self._auth_headers()
            )
        assert resp.status_code == 400

    async def test_ask_provider_error_returns_503(self):
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        async with AsyncTestClient(create_app()) as client:
            with patch("lilbee.server.handlers.rag.get_services") as mock_svc:
                mock_svc.return_value.searcher.ask_raw.side_effect = RuntimeError("down")
                resp = await client.post(
                    "/api/ask", json={"question": "test"}, headers=self._auth_headers()
                )
        assert resp.status_code == 503


class TestSourceContentRoute:
    """GET /api/source routing: JSON shape, raw streaming, and error paths.

    ``get_source_content`` is covered through the route so we exercise the
    ``isinstance(result, tuple)`` branch in ``source_content_route`` at the
    same time; separate handler-level tests would double the surface
    without adding signal.
    """

    @staticmethod
    def _auth_headers() -> dict[str, str]:
        from lilbee.server import auth as _auth_mod

        return {"Authorization": f"Bearer {_auth_mod.session_manager.token}"}

    async def test_empty_source_returns_400(self, isolated_env):
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source", params={"source": "   "}, headers=self._auth_headers()
            )
        assert resp.status_code == 400

    async def test_missing_file_returns_404(self, isolated_env):
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source", params={"source": "nope.md"}, headers=self._auth_headers()
            )
        assert resp.status_code == 404

    async def test_imported_source_served_from_page_texts(self, isolated_env):
        """A source with no file on disk previews from its stored page texts."""
        from litestar.testing import AsyncTestClient

        import lilbee.app.services as svc_mod
        from lilbee.server.app import create_app

        svc_mod.get_services().store.get_page_texts.return_value = [
            {"source": "imported.md", "page": 2, "text": "page two", "content_type": "text"},
            {
                "source": "imported.md",
                "page": 1,
                "text": "# Imported\n\npage one",
                "content_type": "text",
            },
        ]
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source", params={"source": "imported.md"}, headers=self._auth_headers()
            )
        assert resp.status_code == 200
        payload = resp.json()
        # Pages are ordered, joined, and the title parsed from the reconstructed text.
        assert payload["markdown"].index("page one") < payload["markdown"].index("page two")
        assert payload["content_type"] == "text/markdown"
        assert payload["title"] == "Imported"

    async def test_a_crawled_page_is_titled_with_its_stored_title(self, isolated_env):
        from litestar.testing import AsyncTestClient

        import lilbee.app.services as svc_mod
        from lilbee.server.app import create_app

        page = "_web/forum.example/how-to-grow~0123456789abcdef.md"
        (cfg.documents_dir / page).parent.mkdir(parents=True)
        (cfg.documents_dir / page).write_text("# How to grow\n\nBody.\n", encoding="utf-8")
        titles = {page: "How to grow tomatoes indoors | The Growers Forum"}
        svc_mod.get_services().store.web_titles.side_effect = lambda names: {
            name: titles[name] for name in names if name in titles
        }
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source", params={"source": page}, headers=self._auth_headers()
            )
        assert resp.status_code == 200
        assert resp.json()["title"] == titles[page]

    async def test_imported_source_raw_returns_text_bytes(self, isolated_env):
        """``raw=1`` on an imported source returns its page text as bytes."""
        from litestar.testing import AsyncTestClient

        import lilbee.app.services as svc_mod
        from lilbee.server.app import create_app

        svc_mod.get_services().store.get_page_texts.return_value = [
            {"source": "imported.md", "page": 1, "text": "raw body", "content_type": "text"},
        ]
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source",
                params={"source": "imported.md", "raw": "1"},
                headers=self._auth_headers(),
            )
        assert resp.status_code == 200
        assert b"raw body" in resp.content

    async def test_path_traversal_returns_400(self, isolated_env):
        """``..`` traversal escapes ``documents_dir`` → ValueError → 400.

        ``validate_path_within`` resolves the path and checks
        ``is_relative_to``; the resulting ``ValueError`` is translated to
        ValidationException by the route wrapper.
        """
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source",
                params={"source": "../../etc/passwd"},
                headers=self._auth_headers(),
            )
        assert resp.status_code == 400

    async def test_text_file_returns_markdown_json(self, isolated_env):
        """A markdown source returns JSON with markdown, title, content_type."""
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        (cfg.documents_dir / "doc.md").write_text("# Hello\n\nbody\n", encoding="utf-8")
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source", params={"source": "doc.md"}, headers=self._auth_headers()
            )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["markdown"].startswith("# Hello")
        assert payload["title"] == "Hello"
        assert payload["content_type"].startswith("text/")

    async def test_binary_file_returns_empty_markdown(self, isolated_env):
        """Non-text types return empty markdown; client should re-request raw=1."""
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        (cfg.documents_dir / "doc.pdf").write_bytes(b"%PDF-1.4\nbinarydata")
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source", params={"source": "doc.pdf"}, headers=self._auth_headers()
            )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["markdown"] == ""
        assert payload["content_type"] == "application/pdf"
        assert payload["title"] is None

    async def test_unknown_extension_falls_back_to_octet_stream(self, isolated_env):
        """A file without an extension maps to application/octet-stream."""
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        (cfg.documents_dir / "mystery").write_bytes(b"\x00\x01\x02")
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source", params={"source": "mystery"}, headers=self._auth_headers()
            )
        assert resp.status_code == 200
        assert resp.json()["content_type"] == "application/octet-stream"

    async def test_raw_returns_bytes_with_content_type(self, isolated_env):
        """raw=1 streams the file bytes with a real Content-Type header."""
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        payload = b"%PDF-1.4\nbinarydata\n"
        (cfg.documents_dir / "doc.pdf").write_bytes(payload)
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source",
                params={"source": "doc.pdf", "raw": True},
                headers=self._auth_headers(),
            )
        assert resp.status_code == 200
        assert resp.content == payload
        assert resp.headers["content-type"].startswith("application/pdf")
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert "content-disposition" not in resp.headers

    async def test_raw_html_source_forces_octet_stream_attachment(self, isolated_env):
        """An attacker-named .html source must not render as text/html.

        The server caps the Content-Type to a known-safe allowlist; .html falls
        outside it, so the response is served as application/octet-stream with
        Content-Disposition: attachment and X-Content-Type-Options: nosniff.
        """
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        (cfg.documents_dir / "evil.html").write_bytes(b"<script>alert(1)</script>")
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source",
                params={"source": "evil.html", "raw": True},
                headers=self._auth_headers(),
            )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/octet-stream")
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert "attachment" in resp.headers["content-disposition"]
        assert "evil.html" in resp.headers["content-disposition"]

    @pytest.mark.parametrize(
        ("filename", "header"),
        [
            (
                "my notes.html",
                "attachment; filename=\"my notes.html\"; filename*=UTF-8''my%20notes.html",
            ),
            (
                "制动.html",
                "attachment; filename=\"__.html\"; filename*=UTF-8''%E5%88%B6%E5%8A%A8.html",
            ),
        ],
    )
    async def test_raw_attachment_names_any_file_in_a_valid_header(
        self, isolated_env, filename, header
    ):
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        (cfg.documents_dir / filename).write_bytes(b"<p>x</p>")
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source",
                params={"source": filename, "raw": True},
                headers=self._auth_headers(),
            )
        assert resp.status_code == 200
        assert resp.headers["content-disposition"] == header

    @pytest.mark.parametrize(
        ("filename", "body"),
        [
            ("evil.js", b"alert(1)"),
            ("evil.css", b"body { background: url(javascript:1); }"),
            ("evil.xhtml", b"<x:y xmlns:x='ns' />"),
        ],
    )
    async def test_raw_script_carrying_text_types_force_attachment(
        self, isolated_env, filename, body
    ):
        """Text-category types that can carry script are denied inline.

        ``.mjs`` is intentionally omitted from this parametrization because
        ``mimetypes.guess_type`` resolves it from the Windows registry and
        returns inconsistent answers across platforms; ``.js`` covers the
        same ``text/javascript`` deny path with deterministic mapping.
        """
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        (cfg.documents_dir / filename).write_bytes(body)
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source",
                params={"source": filename, "raw": True},
                headers=self._auth_headers(),
            )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/octet-stream")
        assert "attachment" in resp.headers["content-disposition"]

    @pytest.mark.parametrize("content_type", ["text/xml", "application/xml"])
    def test_xml_is_never_rendered_inline(self, content_type):
        """XML can carry an xml-stylesheet PI whose XSLT emits script.

        Asserted on the predicate rather than through a ``.xml`` file because
        the extension's Content-Type comes from the host mimetypes database:
        it resolves to ``application/xml`` here, which already degrades, but a
        host whose database says ``text/xml`` would have matched the ``text/``
        category and rendered. The verdict must not depend on the host.
        """
        from lilbee.server.handlers.documents import _is_safe_for_inline_render

        assert _is_safe_for_inline_render(content_type) is False

    async def test_raw_svg_source_forces_octet_stream_attachment(self, isolated_env):
        """SVG can carry script; not in the allowlist → forced to octet-stream."""
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        (cfg.documents_dir / "evil.svg").write_bytes(
            b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
        )
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source",
                params={"source": "evil.svg", "raw": True},
                headers=self._auth_headers(),
            )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/octet-stream")
        assert "attachment" in resp.headers["content-disposition"]

    async def test_raw_markdown_serves_text_markdown_no_attachment(self, isolated_env):
        """text/markdown is in the allowlist → served inline with nosniff only."""
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        (cfg.documents_dir / "note.md").write_text("# hi", encoding="utf-8")
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source",
                params={"source": "note.md", "raw": True},
                headers=self._auth_headers(),
            )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/markdown")
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert "content-disposition" not in resp.headers

    async def test_raw_unknown_extension_forces_attachment(self, isolated_env):
        """No extension → mimetypes returns None → octet-stream + attachment."""
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        (cfg.documents_dir / "mystery").write_bytes(b"\x00\x01\x02")
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source",
                params={"source": "mystery", "raw": True},
                headers=self._auth_headers(),
            )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/octet-stream")
        assert "attachment" in resp.headers["content-disposition"]

    async def test_raw_csv_serves_text_csv_no_attachment(self, isolated_env):
        """text/csv passes through under the category-based policy.

        The previous static allowlist rejected anything not pre-enumerated;
        the category policy admits any ``text/*`` (except ``text/html``) so
        plausible-but-unenumerated types like CSV serve inline.
        """
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        (cfg.documents_dir / "data.csv").write_text("a,b,c\n1,2,3\n", encoding="utf-8")
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source",
                params={"source": "data.csv", "raw": True},
                headers=self._auth_headers(),
            )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/csv")
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert "content-disposition" not in resp.headers

    async def test_raw_avif_serves_image_avif_no_attachment(self, isolated_env):
        """image/avif passes through under the category-based policy.

        Modern image formats not present in the previous static allowlist
        (e.g. AVIF) are admitted now that ``image/*`` is allowed by category.
        """
        from litestar.testing import AsyncTestClient

        from lilbee.server.app import create_app

        (cfg.documents_dir / "pic.avif").write_bytes(b"\x00\x00\x00 ftypavif")
        async with AsyncTestClient(create_app()) as client:
            resp = await client.get(
                "/api/source",
                params={"source": "pic.avif", "raw": True},
                headers=self._auth_headers(),
            )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("image/avif")
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert "content-disposition" not in resp.headers


def _stub_placement_view():
    """Minimal PlacementView with no GPUs or roles for handler-level tests."""
    from lilbee.app.placement import PlacementView

    return PlacementView(gpus=(), roles=(), unplaceable=(), manual=False, spec_json=None)


class TestPlacementHandlers:
    async def test_placement_returns_response(self):
        view = _stub_placement_view()
        with patch("lilbee.app.placement.get_placement", return_value=view):
            resp = await handlers.placement()
        assert resp.manual is False
        assert resp.gpus == []
        assert resp.roles == []
        assert resp.notice is None

    async def test_placement_includes_intel_notice_when_hint_fires(self):
        from lilbee.providers.fleet.gpu_backends import IntelHintKind, IntelUtilHint

        view = _stub_placement_view()
        hint = IntelUtilHint(IntelHintKind.GRANT, "/usr/bin/intel_gpu_top")
        with (
            patch("lilbee.app.placement.get_placement", return_value=view),
            patch("lilbee.providers.fleet.gpu_stats.probe_intel_util_hint", return_value=hint),
        ):
            resp = await handlers.placement()
        assert resp.notice is not None
        assert "setcap cap_perfmon+ep /usr/bin/intel_gpu_top" in resp.notice

    async def test_placement_surfaces_co_tenant_roles(self):
        # Co-tenants are placed but not co-resident; a surface that omits them
        # reads as an over-committed card.
        from lilbee.app.placement import PlacementView
        from lilbee.providers.roles import WorkerRole

        view = PlacementView(
            gpus=(),
            roles=(),
            unplaceable=(),
            manual=False,
            spec_json=None,
            swap_classes=(frozenset({WorkerRole.CHAT}), frozenset({WorkerRole.VISION})),
        )
        with patch("lilbee.app.placement.get_placement", return_value=view):
            resp = await handlers.placement()
        assert resp.co_tenants == ["chat", "vision"]
        assert resp.swap_classes == [["chat"], ["vision"]]
        assert resp.unplaceable == []

    async def test_placement_preview_without_spec(self):
        view = _stub_placement_view()
        with patch("lilbee.app.placement.preview_placement", return_value=view):
            resp = await handlers.placement_preview(None)
        assert resp.manual is False

    async def test_placement_preview_with_spec_json(self):
        view = _stub_placement_view()
        with patch("lilbee.app.placement.preview_placement", return_value=view):
            resp = await handlers.placement_preview('{"chat": {"devices": [0]}}')
        assert resp.manual is False

    async def test_placement_set_applies_spec(self):
        view = _stub_placement_view()
        with patch("lilbee.app.placement.set_placement", return_value=view) as mock_set:
            resp = await handlers.placement_set('{"chat": {"devices": [0]}}')
        assert resp.manual is False
        assert mock_set.call_count == 1

    async def test_placement_clear_resets_to_auto(self):
        view = _stub_placement_view()
        with patch("lilbee.app.placement.set_placement", return_value=view) as mock_set:
            resp = await handlers.placement_clear()
        assert resp.manual is False
        mock_set.assert_called_once_with(None)

    async def test_gpus_returns_envelope(self):
        from lilbee.app.placement import GpuInfo, PlacementView

        gpu = GpuInfo(
            index=0,
            backend="cuda",
            label="cuda0",
            name="A100",
            total_bytes=80 * 1024**3,
            free_bytes=40 * 1024**3,
        )
        view = PlacementView(gpus=(gpu,), roles=(), unplaceable=(), manual=False, spec_json=None)
        with patch("lilbee.app.placement.get_planned_placement", return_value=view):
            result = await handlers.gpus()
        assert len(result.gpus) == 1
        assert result.gpus[0].name == "A100"
        assert result.notice is None

    async def test_gpus_includes_intel_notice_when_hint_fires(self):
        from lilbee.app.placement import GpuInfo, PlacementView
        from lilbee.providers.fleet.gpu_backends import IntelHintKind, IntelUtilHint

        gpu = GpuInfo(
            index=0,
            backend="SYCL",
            label="SYCL0",
            name="Intel Arc",
            total_bytes=200,
            free_bytes=200,
        )
        view = PlacementView(gpus=(gpu,), roles=(), unplaceable=(), manual=False, spec_json=None)
        hint = IntelUtilHint(IntelHintKind.INSTALL, None)
        with (
            patch("lilbee.app.placement.get_planned_placement", return_value=view),
            patch("lilbee.providers.fleet.gpu_stats.probe_intel_util_hint", return_value=hint),
        ):
            result = await handlers.gpus()
        assert result.notice is not None
        assert "igt-gpu-tools" in result.notice

    async def test_gpu_stats_stream_emits_live_snapshots(self):
        from lilbee.app.placement import GpuInfo
        from lilbee.providers.fleet import gpu_stats as gpu_stats_mod
        from lilbee.providers.fleet.gpu_stats import GpuStat

        gpu = GpuInfo(
            index=0, backend="CUDA", label="CUDA0", name="A40", total_bytes=200, free_bytes=200
        )
        stat = {0: GpuStat(0, 64, 150, 200)}
        # Ticking faster than the shared-sample TTL is not what a client does;
        # the stream interval is a second and the TTL is just under it, so every
        # tick of one stream is a fresh reading. Zero the TTL to keep that true
        # for a test that ticks immediately.
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(gpu_stats_mod, "_SHARED_SAMPLE_TTL_S", 0.0)
        monkeypatch.setattr(gpu_stats_mod, "_shared_sample", {})
        with patch("lilbee.providers.fleet.gpu_stats.probe_gpu_stats", return_value=stat) as probe:
            try:
                chunks = [
                    c async for c in handlers.gpu_stats_stream((gpu,), interval_s=0, max_ticks=2)
                ]
            finally:
                monkeypatch.undo()
        events = [
            json.loads(line[len("data:") :].strip())
            for chunk in chunks
            for line in chunk.splitlines()
            if line.startswith("data:")
        ]
        assert len(events) == 2
        assert events[0] == {
            "gpus": [
                {
                    "index": 0,
                    "utilization_pct": 64,
                    "free_bytes": 150,
                    "total_bytes": 200,
                    "temperature_c": None,
                }
            ]
        }
        assert probe.call_count == 2

    async def test_gpu_stats_stream_does_not_send_the_bus_address(self):
        from lilbee.app.placement import GpuInfo
        from lilbee.providers.fleet.gpu_stats import GpuStat
        from lilbee.providers.fleet.pci import PciAddress

        gpu = GpuInfo(
            index=0, backend="CUDA", label="CUDA0", name="A40", total_bytes=200, free_bytes=200
        )
        stat = {0: GpuStat(0, 64, 150, 200, pci=PciAddress(0, 1, 0, 0))}
        with patch("lilbee.providers.fleet.gpu_stats.probe_gpu_stats_shared", return_value=stat):
            chunks = [c async for c in handlers.gpu_stats_stream((gpu,), interval_s=0, max_ticks=1)]
        events = [
            json.loads(line[len("data:") :].strip())
            for chunk in chunks
            for line in chunk.splitlines()
            if line.startswith("data:")
        ]
        assert [set(g) for g in events[0]["gpus"]] == [
            {"index", "utilization_pct", "free_bytes", "total_bytes", "temperature_c"}
        ]

    async def test_concurrent_viewers_share_one_probe(self):
        """The probe shells out to a vendor SMI tool with a five-second timeout.

        Without coalescing, N open placement views meant N concurrent
        subprocesses per tick against the same hardware.
        """
        from lilbee.app.placement import GpuInfo
        from lilbee.providers.fleet import gpu_stats as gpu_stats_mod
        from lilbee.providers.fleet.gpu_stats import GpuStat, probe_gpu_stats_shared

        gpu = GpuInfo(
            index=0, backend="CUDA", label="CUDA0", name="A40", total_bytes=200, free_bytes=200
        )
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(gpu_stats_mod, "_shared_sample", {})
        with patch(
            "lilbee.providers.fleet.gpu_stats.probe_gpu_stats",
            return_value={0: GpuStat(0, 64, 150, 200)},
        ) as probe:
            try:
                for _ in range(5):
                    probe_gpu_stats_shared((gpu,))
            finally:
                monkeypatch.undo()

        assert probe.call_count == 1

    async def test_a_one_shot_caller_is_never_served_a_stale_sample(self):
        """probe_gpu_stats stays uncached; only the stream path coalesces."""
        from lilbee.app.placement import GpuInfo
        from lilbee.providers.fleet import gpu_stats as gpu_stats_mod
        from lilbee.providers.fleet.gpu_stats import GpuStat, probe_gpu_stats_shared

        gpu = GpuInfo(
            index=0, backend="CUDA", label="CUDA0", name="A40", total_bytes=200, free_bytes=200
        )
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(gpu_stats_mod, "_SHARED_SAMPLE_TTL_S", 0.0)
        monkeypatch.setattr(gpu_stats_mod, "_shared_sample", {})
        with patch(
            "lilbee.providers.fleet.gpu_stats.probe_gpu_stats",
            return_value={0: GpuStat(0, 64, 150, 200)},
        ) as probe:
            try:
                probe_gpu_stats_shared((gpu,))
                probe_gpu_stats_shared((gpu,))
            finally:
                monkeypatch.undo()

        assert probe.call_count == 2

    async def test_gpu_stats_stream_includes_intel_grant_notice(self):
        from lilbee.app.placement import GpuInfo
        from lilbee.providers.fleet.gpu_backends import IntelHintKind, IntelUtilHint
        from lilbee.providers.fleet.gpu_stats import GpuStat

        gpu = GpuInfo(
            index=0,
            backend="SYCL",
            label="SYCL0",
            name="Intel Arc",
            total_bytes=200,
            free_bytes=200,
        )
        stat = {0: GpuStat(0, None, 200, 200)}
        hint = IntelUtilHint(IntelHintKind.GRANT, "/usr/bin/intel_gpu_top")
        with (
            patch("lilbee.providers.fleet.gpu_stats.probe_gpu_stats", return_value=stat),
            patch("lilbee.providers.fleet.gpu_stats.intel_util_hint", return_value=hint),
        ):
            chunks = [c async for c in handlers.gpu_stats_stream((gpu,), interval_s=0, max_ticks=1)]
        events = [
            json.loads(line[len("data:") :].strip())
            for chunk in chunks
            for line in chunk.splitlines()
            if line.startswith("data:")
        ]
        assert "setcap cap_perfmon+ep /usr/bin/intel_gpu_top" in events[0]["notice"]

    async def test_gpu_stats_stream_includes_intel_install_notice(self):
        from lilbee.app.placement import GpuInfo
        from lilbee.providers.fleet.gpu_backends import IntelHintKind, IntelUtilHint
        from lilbee.providers.fleet.gpu_stats import GpuStat

        gpu = GpuInfo(
            index=0,
            backend="SYCL",
            label="SYCL0",
            name="Intel Arc",
            total_bytes=200,
            free_bytes=200,
        )
        stat = {0: GpuStat(0, None, 200, 200)}
        hint = IntelUtilHint(IntelHintKind.INSTALL, None)
        with (
            patch("lilbee.providers.fleet.gpu_stats.probe_gpu_stats", return_value=stat),
            patch("lilbee.providers.fleet.gpu_stats.intel_util_hint", return_value=hint),
        ):
            chunks = [c async for c in handlers.gpu_stats_stream((gpu,), interval_s=0, max_ticks=1)]
        events = [
            json.loads(line[len("data:") :].strip())
            for chunk in chunks
            for line in chunk.splitlines()
            if line.startswith("data:")
        ]
        assert "igt-gpu-tools" in events[0]["notice"]

    async def test_gpu_stats_stream_runs_intel_tool_check_off_the_loop(self):
        import threading

        from lilbee.app.placement import GpuInfo
        from lilbee.providers.fleet.gpu_backends import IntelHintKind, IntelUtilHint
        from lilbee.providers.fleet.gpu_stats import GpuStat

        gpu = GpuInfo(
            index=0,
            backend="SYCL",
            label="SYCL0",
            name="Intel Arc",
            total_bytes=200,
            free_bytes=200,
        )
        check_threads: list[int] = []

        def _tool_check() -> IntelUtilHint:
            check_threads.append(threading.get_ident())
            return IntelUtilHint(IntelHintKind.INSTALL, None)

        with (
            patch(
                "lilbee.providers.fleet.gpu_stats.probe_gpu_stats",
                return_value={0: GpuStat(0, None, 200, 200)},
            ),
            patch("lilbee.providers.fleet.gpu_stats._shared_sample", {}),
            patch("lilbee.providers.fleet.gpu_stats._detect_intel_util_hint", _tool_check),
        ):
            chunks = [c async for c in handlers.gpu_stats_stream((gpu,), interval_s=0, max_ticks=1)]
        assert "igt-gpu-tools" in chunks[0]
        assert len(check_threads) == 1
        assert check_threads[0] != threading.get_ident()

    async def test_gpu_stats_stream_emits_heartbeat_when_interval_elapsed(self):
        """A heartbeat event is emitted when the configured interval elapses."""
        from lilbee.app.placement import GpuInfo
        from lilbee.providers.fleet.gpu_stats import GpuStat
        from lilbee.runtime.progress import SseEvent

        gpu = GpuInfo(
            index=0, backend="CUDA", label="CUDA0", name="A40", total_bytes=200, free_bytes=200
        )
        stat = {0: GpuStat(0, 10, 150, 200)}

        fake_now = [0.0]

        def _fake_monotonic() -> float:
            return fake_now[0]

        with (
            patch("lilbee.providers.fleet.gpu_stats.probe_gpu_stats", return_value=stat),
            patch("lilbee.server.handlers.time") as mock_time,
        ):
            mock_time.monotonic.side_effect = _fake_monotonic
            mock_time.time.return_value = 0.0
            cfg.sse_heartbeat_interval = 1.0

            async def _patched_sleep(s: float) -> None:
                fake_now[0] += 2.0  # advance past heartbeat_interval

            with patch("asyncio.sleep", side_effect=_patched_sleep):
                chunks = [
                    c
                    async for c in handlers.gpu_stats_stream((gpu,), interval_s=0.001, max_ticks=2)
                ]

        event_lines = [
            line for chunk in chunks for line in chunk.splitlines() if line.startswith("event:")
        ]
        event_names = [line.split(":", 1)[1].strip() for line in event_lines]
        assert SseEvent.GPU_STATS in event_names
        assert SseEvent.HEARTBEAT in event_names


class TestSseQueueEviction:
    """The cap only holds if eviction can find the progress events it may shed."""

    def _queue(self, max_events: int = 4):
        from lilbee.server.handlers.sse import SseEventQueue

        return SseEventQueue(max_events=max_events)

    def test_progress_behind_a_token_is_still_evictable(self):
        """Head-only eviction gave up whenever a token reached the front.

        A real stream interleaves the two, so the head is non-droppable almost
        immediately and the queue grew past its cap while still holding
        progress events it was allowed to drop.
        """
        from lilbee.runtime.progress import EventType

        queue = self._queue(max_events=3)
        queue.put_nowait("token-1")
        queue.put_event_nowait("progress-1", EventType.EMBED)
        queue.put_event_nowait("progress-2", EventType.EMBED)

        queue.put_nowait("token-2")

        assert queue.qsize() == 3
        assert queue.dropped_events == 1
        # The shed one is the oldest progress, not the token at the head.
        drained = [queue.get_nowait() for _ in range(queue.qsize())]
        assert drained == ["token-1", "progress-2", "token-2"]

    def test_incoming_progress_is_dropped_when_nothing_is_shedable(self):
        """With the queue full of tokens there is no progress to shed, so the
        arriving progress event is the one that goes."""
        from lilbee.runtime.progress import EventType

        queue = self._queue(max_events=2)
        queue.put_nowait("token-1")
        queue.put_nowait("token-2")

        queue.put_event_nowait("progress-1", EventType.EMBED)

        assert queue.qsize() == 2
        assert queue.dropped_events == 1
        drained = [queue.get_nowait() for _ in range(queue.qsize())]
        assert drained == ["token-1", "token-2"]

    def test_always_delivered_events_are_never_shed(self):
        """done/error/sentinel must land even when nothing is droppable."""
        queue = self._queue(max_events=2)
        queue.put_nowait("token-1")
        queue.put_nowait("token-2")
        queue.put_nowait("done")

        drained = [queue.get_nowait() for _ in range(queue.qsize())]
        assert drained == ["token-1", "token-2", "done"]
        assert queue.dropped_events == 0


def _data_root_tree() -> list[str]:
    """Every path below the data root, to show that a refused request changed nothing."""
    root = cfg.data_root
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))


def _error_frames(events: list[str]) -> list[dict]:
    """The payload of each SSE error frame in *events*."""
    frames = [e for e in events if e.startswith("event: error")]
    return [json.loads(frame.split("data: ", 1)[1]) for frame in frames]


class TestASyncLockThatCannotBeOpened:
    """Each stream that starts a sync ends with one error frame that holds the refusal."""

    _NO_HANDLES = (
        "([Errno 24] Too many open files). "
        "Close some programs or raise the limit of open files, then try again."
    )

    async def test_the_sync_stream_ends_with_the_refusal(self):
        cfg.data_root.mkdir(parents=True, exist_ok=True)
        before = _data_root_tree()
        refused = OSError(errno.EMFILE, "Too many open files")
        with patch("lilbee.runtime.lock.AsyncReadWriteLock", side_effect=refused):
            events = [e async for e in handlers.sync_stream()]

        assert _error_frames(events) == [
            {
                "message": (
                    f"Cannot change the library: {cfg.data_root / 'sync.lock'} "
                    f"cannot be locked {self._NO_HANDLES}"
                )
            }
        ]
        assert [e for e in events if e.startswith("event: done")] == []
        assert _data_root_tree() == before

    async def test_the_add_stream_ends_with_the_refusal_and_registers_nothing(self, tmp_path):
        source = tmp_path / "outside" / "note.txt"
        source.parent.mkdir()
        source.write_text("hello world", encoding="utf-8")
        cfg.data_root.mkdir(parents=True, exist_ok=True)
        lock_file = cfg.data_root / "sync.lock"
        lock_file.write_bytes(b"not a lock database " * 8)
        before = _data_root_tree()

        events = [e async for e in handlers.add_files_stream([str(source)])]

        assert _error_frames(events) == [
            {
                "message": (
                    f"Cannot change the library: {lock_file} cannot be locked "
                    f"(file is not a database). "
                    f"Stop every lilbee process, delete {lock_file}, and try again."
                )
            }
        ]
        assert [e for e in events if e.startswith("event: done")] == []
        assert _data_root_tree() == before
        assert cfg.linked_roots == {}

    async def test_the_upload_stream_ends_with_the_refusal_and_keeps_no_upload(self):
        cfg.data_root.mkdir(parents=True, exist_ok=True)
        lock_file = cfg.data_root / "sync.lock"
        lock_file.write_bytes(b"not a lock database " * 8)
        before = _data_root_tree()

        events = [e async for e in handlers.add_uploads_stream([("note.md", b"# A note\n")])]

        assert _error_frames(events) == [
            {
                "message": (
                    f"Cannot change the library: {lock_file} cannot be locked "
                    f"(file is not a database). "
                    f"Stop every lilbee process, delete {lock_file}, and try again."
                )
            }
        ]
        assert [e for e in events if e.startswith("event: done")] == []
        assert _data_root_tree() == before
        assert not (cfg.documents_dir / "note.md").exists()


_WEB_PAGE = "_web/example.com/guide.md"
# Retrieved in this order, so the model cites them as [1], [2], [3].
_LABELLED = [
    _SAMPLE_CHUNK.model_copy(update={"source": "first.md", "chunk_index": 0}),
    _SAMPLE_CHUNK.model_copy(update={"source": "second.md", "chunk_index": 1}),
    _SAMPLE_CHUNK.model_copy(update={"source": _WEB_PAGE, "chunk_index": 2}),
]
_CITED_ONE_AND_THREE = "See [1] and [3]."
# What a client is sent for the cited subset [1], [3]: the true numbers, not 1 and 2.
_CITED_REFS = [
    {"source": "first.md", "label": "first.md", "citation_number": 1},
    {"source": _WEB_PAGE, "label": "example.com · The Guide", "citation_number": 3},
]


def _refs(sources) -> list[dict]:
    """The source, label and citation number of each sent source."""
    rows = [s if isinstance(s, dict) else s.model_dump() for s in sources]
    return [{k: row.get(k) for k in ("source", "label", "citation_number")} for row in rows]


class TestSourceLabelsOnTheWire:
    """Every surface that sends sources sends each one's label and citation number."""

    @pytest.fixture(autouse=True)
    def _titles(self, mock_svc):
        mock_svc.store.web_titles.side_effect = lambda names: {
            n: "The Guide" for n in names if n == _WEB_PAGE
        }

    async def test_ask_stream_sources_event(self, mock_svc):
        mock_svc.searcher.build_rag_context.return_value = RagContext(list(_LABELLED), [])
        mock_svc.provider.chat.return_value = iter([_CITED_ONE_AND_THREE])
        events = [e async for e in handlers.ask_stream("question")]
        sources_event = next(e for e in events if e and e.startswith("event: sources"))
        assert _refs(json.loads(sources_event.split("data: ")[1].strip())) == _CITED_REFS

    async def test_chat_stream_sources_event(self, mock_svc, monkeypatch):
        mock_svc.searcher.build_rag_context.return_value = RagContext(list(_LABELLED), [])
        monkeypatch.setattr(
            _rag_h,
            "dispatch_chat_stream",
            lambda req: _canonical_text_stream([_CITED_ONE_AND_THREE]),
        )
        events = [e async for e in handlers.chat_stream("q", [])]
        sources_event = next(e for e in events if e and e.startswith("event: sources"))
        assert _refs(json.loads(sources_event.split("data: ")[1].strip())) == _CITED_REFS

    async def test_ask_response(self, mock_svc):
        from lilbee.retrieval.query import AskResult

        shed = _SAMPLE_CHUNK.model_copy(update={"source": "shed.md", "chunk_index": 9})
        mock_svc.searcher.ask_raw.return_value = AskResult(
            answer=_CITED_ONE_AND_THREE,
            sources=list(_LABELLED),
            cited_sources=[_LABELLED[0], _LABELLED[2]],
            dropped_sources=[shed],
        )
        result = await handlers.ask("what?")
        assert [r["citation_number"] for r in _refs(result.sources)] == [1, 2, 3]
        assert _refs(result.cited_sources) == _CITED_REFS
        # A dropped source was not in the answer's context, so it has no number.
        assert _refs(result.dropped_sources) == [
            {"source": "shed.md", "label": "shed.md", "citation_number": None}
        ]

    async def test_ask_and_chat_sources_carry_title(self, mock_svc, monkeypatch):
        from lilbee.retrieval.query import AskResult
        from lilbee.server.models import CleanedChunk

        titled = _SAMPLE_CHUNK.model_copy(update={"title": "Field Guide"})
        untitled = _SAMPLE_CHUNK.model_copy(update={"source": "b.pdf", "title": None})
        mock_svc.searcher.ask_raw.return_value = AskResult(
            answer="See [1].", sources=[titled, untitled], cited_sources=[titled]
        )
        result = await handlers.ask("what?")
        assert [s.title for s in result.sources] == ["Field Guide", None]
        assert [s.title for s in result.cited_sources] == ["Field Guide"]
        assert "title" in CleanedChunk.model_json_schema()["properties"]
        chat_chunks = _rag_h._cleaned_chunks([titled, untitled], [])
        assert [c.title for c in chat_chunks] == ["Field Guide", None]

    def test_http_source_row_leaves_off_only_the_ruled_fields(self):
        from lilbee.server.models import CleanedChunk

        stored = set(SearchChunk.model_fields) - {"vector"}
        assert stored
        assert stored - set(CleanedChunk.model_fields) == {"bm25_score", "chunk_type"}

    async def test_chat_response(self, mock_svc, monkeypatch):
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            TextBlock,
        )

        def _fake_dispatch(req):
            return CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[TextBlock(text=_CITED_ONE_AND_THREE)],
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            )

        monkeypatch.setattr(_rag_h, "dispatch_chat", _fake_dispatch)
        monkeypatch.setattr(cfg, "chat_mode", ChatMode.SEARCH.value)
        mock_svc.searcher.build_rag_context.return_value = _rag_return(list(_LABELLED))
        result = await handlers.chat("q", [])
        assert [r["citation_number"] for r in _refs(result.sources)] == [1, 2, 3]
        assert _refs(result.cited_sources) == _CITED_REFS

    async def test_ask_numbers_a_dropped_chunk_of_a_cited_source(self, mock_svc):
        """The budget fit sheds chunk by chunk: a shed chunk whose source the context
        still holds is cited by that source's ``[n]``."""
        from lilbee.retrieval.query import AskResult

        shed_of_third = _LABELLED[2].model_copy(update={"chunk_index": 7})
        mock_svc.searcher.ask_raw.return_value = AskResult(
            answer=_CITED_ONE_AND_THREE, sources=list(_LABELLED), dropped_sources=[shed_of_third]
        )
        result = await handlers.ask("what?")
        assert _refs(result.dropped_sources) == [_CITED_REFS[1]]

    async def test_chat_numbers_a_dropped_chunk_of_a_cited_source(self, mock_svc, monkeypatch):
        from lilbee.retrieval.query.searcher import RagContext
        from lilbee.server.chat_dispatch.canonical import (
            CanonicalResponse,
            CanonicalUsage,
            StopReason,
            TextBlock,
        )

        monkeypatch.setattr(
            _rag_h,
            "dispatch_chat",
            lambda req: CanonicalResponse(
                id="msg_test",
                model=req.model,
                content=[TextBlock(text=_CITED_ONE_AND_THREE)],
                stop_reason=StopReason.END_TURN,
                usage=CanonicalUsage(input_tokens=0, output_tokens=0),
            ),
        )
        monkeypatch.setattr(cfg, "chat_mode", ChatMode.SEARCH.value)
        shed_of_third = _LABELLED[2].model_copy(update={"chunk_index": 7})
        shed = _SAMPLE_CHUNK.model_copy(update={"source": "shed.md", "chunk_index": 9})
        rag = _rag_return(list(_LABELLED))
        mock_svc.searcher.build_rag_context.return_value = RagContext(
            rag.results, rag.messages, dropped=[shed_of_third, shed]
        )
        result = await handlers.chat("q", [])
        assert _refs(result.dropped_sources) == [
            _CITED_REFS[1],
            {"source": "shed.md", "label": "shed.md", "citation_number": None},
        ]

    async def test_search_results_carry_a_label_and_no_number(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport(list(_LABELLED))
        result = await handlers.search("q")
        dumped = [r.model_dump(exclude_none=True) for r in result.documents]
        assert {r["source"]: r["label"] for r in dumped} == {
            "first.md": "first.md",
            "second.md": "second.md",
            _WEB_PAGE: "example.com · The Guide",
        }
        assert all("citation_number" not in r for r in dumped)

    async def test_search_resolves_each_path_off_the_event_loop(self, mock_svc, monkeypatch):
        """A wiki hit reads the store for its page path, so the handler groups on a worker."""
        loop_thread = threading.get_ident()
        resolved_on: list[int] = []

        def resolve(source: str, source_type: SourceType | None = None) -> str:
            resolved_on.append(threading.get_ident())
            return f"documents/{source}"

        monkeypatch.setattr("lilbee.server.handlers.rag.resolve_vault_path", resolve)
        mock_svc.searcher.search_report.return_value = SearchReport(list(_LABELLED))
        result = await handlers.search("q")
        assert {r.vault_path for r in result.documents} == {
            f"documents/{r.source}" for r in _LABELLED
        }
        assert resolved_on
        assert loop_thread not in resolved_on

    async def test_search_resolves_each_source_by_the_type_of_its_first_hit(
        self, mock_svc, monkeypatch
    ):
        seen: dict[str, SourceType | None] = {}

        def resolve(source: str, source_type: SourceType | None = None) -> None:
            seen[source] = source_type

        monkeypatch.setattr("lilbee.server.handlers.rag.resolve_vault_path", resolve)
        page = _SAMPLE_CHUNK.model_copy(update={"source": "wiki/p.md", "chunk_type": "wiki"})
        document = _SAMPLE_CHUNK.model_copy(update={"source": "d.md", "chunk_type": "raw"})
        mock_svc.searcher.search_report.return_value = SearchReport([page, document])
        await handlers.search("q")
        assert seen == {"wiki/p.md": SourceType.WIKI, "d.md": SourceType.DOCUMENT}

    @pytest.mark.parametrize(
        ("first", "last", "expected"),
        [
            ("raw", "wiki", SourceType.DOCUMENT),
            ("wiki", "raw", SourceType.WIKI),
        ],
    )
    async def test_a_source_of_two_types_resolves_by_the_first_hit(
        self, mock_svc, monkeypatch, first, last, expected
    ):
        seen: list[SourceType | None] = []

        def resolve(source: str, source_type: SourceType | None = None) -> None:
            seen.append(source_type)

        monkeypatch.setattr("lilbee.server.handlers.rag.resolve_vault_path", resolve)
        hits = [
            _SAMPLE_CHUNK.model_copy(update={"source": "notes.md", "chunk_type": kind})
            for kind in (first, last)
        ]
        mock_svc.searcher.search_report.return_value = SearchReport(hits)
        await handlers.search("q")
        assert seen == [expected]


class TestRefusedChatCarriesTheFailedSteps:
    async def test_chat_refusal_lists_the_steps_that_failed(self, mock_svc):
        from lilbee.core.health_warnings import HealthWarning, WarningCode
        from lilbee.retrieval.query.searcher import GROUNDED_REFUSAL

        warning = HealthWarning(
            code=WarningCode.CONCEPT_EXPANSION_FAILED, message="Failed.", remedy="Retry."
        )
        mock_svc.searcher.build_rag_context.return_value = RagContext(
            [], [], degraded=(warning,), refused=True
        )
        result = await handlers.chat("q", [])
        assert result.answer == GROUNDED_REFUSAL
        assert result.warnings == [warning]


class TestPartlyReadOverHttp:
    async def test_status_lists_the_partly_read_files_and_counts_them_all(self):
        from lilbee.app.status import StatusConfig, StatusResult
        from lilbee.data.types import PartialFile

        gathered = StatusResult(
            document_count=1,
            config=StatusConfig(
                documents_dir="docs", data_dir="data", chat_model="c", embedding_model="e"
            ),
            sources=[],
            total_chunks=3,
            partly_read=[PartialFile("scan.pdf", [FailedPage.ocr(2, recovered=False)])],
            partial_total=4,
        )
        with patch("lilbee.server.handlers.gather_status", return_value=gathered):
            response = await handlers.status()

        dumped = response.model_dump()
        assert dumped["partial_total"] == 4
        assert dumped["partly_read"] == [
            {"name": "scan.pdf", "pages": [{"page": 2, "error": "OCR failed", "recovered": False}]}
        ]

    async def test_the_sync_stream_done_frame_names_partial_files_and_reasons(self):
        from lilbee.data.types import PartialFile

        result = SyncResult(
            added=["scan.pdf"],
            partial=[PartialFile("scan.pdf", [FailedPage.ocr(2, recovered=False)])],
            failed=["bad.pdf"],
            reasons={"bad.pdf": "the file is encrypted"},
        )

        async def partly_read_sync(*, on_progress, **_kwargs):
            from lilbee.runtime.progress import EventType, FileDoneEvent, FileStatus, SyncDoneEvent

            on_progress(
                EventType.FILE_DONE,
                FileDoneEvent(file="scan.pdf", status=FileStatus.PARTIAL, chunks=3),
            )
            on_progress(
                EventType.SYNC_DONE,
                SyncDoneEvent(added=1, updated=0, removed=0, failed=1, partial=1),
            )
            return result

        with patch("lilbee.data.ingest.sync", side_effect=partly_read_sync):
            events = [event async for event in handlers.sync_stream()]

        file_done = next(e for e in events if e.startswith("event: file_done"))
        assert json.loads(file_done.split("data: ")[1])["status"] == "partial"
        sync_done = next(e for e in events if e.startswith("event: sync_done"))
        assert json.loads(sync_done.split("data: ")[1])["partial"] == 1
        done = json.loads(next(e for e in events if e.startswith("event: done")).split("data: ")[1])
        assert done["partial"] == [
            {"name": "scan.pdf", "pages": [{"page": 2, "error": "OCR failed", "recovered": False}]}
        ]
        assert done["reasons"] == {"bad.pdf": "the file is encrypted"}

    def test_the_add_summary_keeps_partial_files_and_reasons_of_its_sync(self):
        from lilbee.data.types import PartialFile
        from lilbee.server.models import AddSummary, SyncSummary

        result = SyncResult(
            added=["scan.pdf"],
            partial=[PartialFile("scan.pdf", [FailedPage.ocr(2, recovered=False)])],
            skipped=["blank.pdf"],
            reasons={"blank.pdf": "no text extracted (0 chunks)"},
        )
        summary = AddSummary(
            copied=["scan.pdf"], errors=[], sync=SyncSummary(**result.model_dump())
        )

        dumped = summary.model_dump(mode="json")["sync"]
        assert dumped["partial"] == [
            {"name": "scan.pdf", "pages": [{"page": 2, "error": "OCR failed", "recovered": False}]}
        ]
        assert dumped["reasons"] == {"blank.pdf": "no text extracted (0 chunks)"}

    async def _partly_read_sync(self, **_kwargs):
        from lilbee.data.types import PartialFile

        return SyncResult(
            added=["scan.pdf"],
            partial=[PartialFile("scan.pdf", [FailedPage.ocr(2, recovered=False)])],
            skipped=["blank.pdf"],
            reasons={"blank.pdf": "no text extracted (0 chunks)"},
        )

    def _done_sync(self, events):
        done = next(e for e in events if e.startswith("event: done"))
        return json.loads(done.split("data: ")[1])["sync"]

    async def test_the_add_stream_done_frame_names_partial_files_and_reasons(self, isolated_env):
        scan = isolated_env / "documents" / "scan.pdf"
        scan.write_bytes(b"%PDF-1.4")
        with patch("lilbee.data.ingest.sync", side_effect=self._partly_read_sync):
            events = [e async for e in handlers.add_files_stream([str(scan)])]

        sync = self._done_sync(events)
        assert sync["partial"] == [
            {"name": "scan.pdf", "pages": [{"page": 2, "error": "OCR failed", "recovered": False}]}
        ]
        assert sync["reasons"] == {"blank.pdf": "no text extracted (0 chunks)"}

    async def test_the_upload_stream_done_frame_names_partial_files_and_reasons(self, isolated_env):
        with patch("lilbee.data.ingest.sync", side_effect=self._partly_read_sync):
            events = [e async for e in handlers.add_uploads_stream([("scan.pdf", b"%PDF-1.4")])]

        sync = self._done_sync(events)
        assert sync["partial"] == [
            {"name": "scan.pdf", "pages": [{"page": 2, "error": "OCR failed", "recovered": False}]}
        ]
        assert sync["reasons"] == {"blank.pdf": "no text extracted (0 chunks)"}


class TestAskForwardsItsArguments:
    async def test_the_one_shot_handler_passes_top_k_and_scope_to_the_searcher(self, mock_svc):
        from lilbee.data.store import ChunkType
        from lilbee.retrieval.query import AskResult

        mock_svc.searcher.ask_raw.return_value = AskResult(answer="x", sources=[])
        await handlers.ask("what?", top_k=7, chunk_type=ChunkType.WIKI)
        kwargs = mock_svc.searcher.ask_raw.call_args.kwargs
        assert kwargs["top_k"] == 7
        assert kwargs["chunk_type"] == ChunkType.WIKI

    async def test_the_default_top_k_is_zero(self, mock_svc):
        from lilbee.retrieval.query import AskResult

        mock_svc.searcher.ask_raw.return_value = AskResult(answer="x", sources=[])
        await handlers.ask("what?")
        assert mock_svc.searcher.ask_raw.call_args.kwargs["top_k"] == 0

    async def test_a_blank_question_is_refused_with_its_reason(self, mock_svc):
        with pytest.raises(ValueError, match="question must not be empty"):
            await handlers.ask_answer("  ")
