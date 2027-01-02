"""Tests for the Litestar HTTP adapter."""

import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import get_args
from unittest import mock
from unittest.mock import AsyncMock

import pytest
from litestar import Litestar
from litestar.exceptions import (
    ClientException,
    HTTPException,
    NotAuthorizedException,
    NotFoundException,
)
from litestar.response import Stream
from litestar.routes import HTTPRoute
from litestar.testing import TestClient

from lilbee.catalog.types import ModelTask
from lilbee.core.client_text import UNEXPECTED_FAILURE_MESSAGE, for_client
from lilbee.core.config import Config, cfg
from lilbee.core.config.enums import OcrMode
from lilbee.core.config.model import _TAKES_DEFAULT_WHEN_REFUSED, _refusals
from lilbee.core.security import FileLockUnavailableError
from lilbee.data.store import SourceType
from lilbee.modelhub.role_validator import TaskMismatchError
from lilbee.retrieval.query.searcher import SearchReport
from lilbee.runtime.progress import EmbedEvent, EventType
from lilbee.server.handlers.rag import SearchResponse
from tests._crawlberg_stub import StubCrawlberg, refusing_patterns
from tests.server.conftest import parse_sse_events


@pytest.fixture(autouse=True)
def isolated_env(tmp_path):
    """Redirect config paths for all adapter tests."""
    snapshot = cfg.model_copy()
    cfg.documents_dir = tmp_path / "documents"
    cfg.documents_dir.mkdir(exist_ok=True)
    cfg.data_dir = tmp_path / "data"
    cfg.data_root = tmp_path
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    yield tmp_path
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture()
def client():
    import lilbee.server.auth as auth_mod
    from lilbee.server.app import create_app

    auth_mod.session_manager.disable()  # disable auth for route-level tests
    app = create_app()
    yield TestClient(app)
    auth_mod.session_manager.cleanup()


async def mock_async_gen(*events):
    for e in events:
        yield e


async def mock_failing_gen(*events, exc):
    for e in events:
        yield e
    raise exc


class TestHealthRoute:
    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        return_value={"status": "ok", "version": "1.0.0"},
    )
    def test_returns_json(self, mock_patched, client):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["version"] == "1.0.0"


class TestStatusRoute:
    @mock.patch(
        "lilbee.server.handlers.status",
        new_callable=AsyncMock,
        return_value={"config": {}, "sources": [], "total_chunks": 0},
    )
    def test_returns_json(self, mock_patched, client):
        resp = client.get("/api/status")
        assert resp.status_code == 200
        assert resp.json()["total_chunks"] == 0


class TestWarmStreamRoute:
    def test_streams_warm_events(self, client):
        async def _fake_warm():
            yield 'event: warm\ndata: {"phase": "ready"}\n\n'
            yield "event: done\ndata: {}\n\n"

        with mock.patch("lilbee.server.handlers.warm_stream", return_value=_fake_warm()):
            resp = client.get("/api/warm/stream")
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        assert '"phase": "ready"' in resp.text


class TestGpuStatsStreamRoute:
    def test_streams_gpu_stats(self, client):
        from lilbee.app.placement import PlacementView

        async def _fake_stats(devices):
            gpu = {"index": 0, "utilization_pct": 71, "free_bytes": 1, "total_bytes": 2}
            yield f"event: gpu_stats\ndata: {json.dumps({'gpus': [gpu]})}\n\n"

        view = PlacementView(gpus=(), roles=(), unplaceable=(), manual=False, spec_json=None)
        with (
            mock.patch("lilbee.app.placement.get_planned_placement", return_value=view),
            mock.patch("lilbee.server.handlers.gpu_stats_stream", side_effect=_fake_stats),
        ):
            resp = client.get("/api/gpus/stream")
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        assert '"utilization_pct": 71' in resp.text


COMPAT_ROUTES = ["/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"]


class TestNonUtf8JsonBody:
    @pytest.mark.parametrize("route", ["/api/chat", "/api/ask", "/api/config"])
    def test_a_body_that_is_not_utf8_gets_400(self, route, client):
        body = b'{"question": "\xff\xfe"}'
        resp = client.request(
            "PATCH" if route == "/api/config" else "POST",
            route,
            content=body,
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 400, resp.text
        assert resp.json()["detail"] == "Invalid UTF-8 encoded string"

    @pytest.mark.parametrize("route", COMPAT_ROUTES)
    def test_a_compat_route_answers_in_its_own_envelope(self, route, client):
        resp = client.post(
            route, content=b'{"model": "\xff"}', headers={"content-type": "application/json"}
        )
        assert resp.status_code == 400, resp.text
        assert resp.json()["error"]["message"] == "Invalid UTF-8 encoded string"
        assert resp.json()["error"]["type"] == "invalid_request_error"

    @pytest.mark.parametrize("route", COMPAT_ROUTES)
    def test_malformed_json_on_a_compat_route_answers_in_its_own_envelope(self, route, client):
        resp = client.post(
            route, content=b'{"model": ', headers={"content-type": "application/json"}
        )
        assert resp.status_code == 400, resp.text
        assert resp.json()["error"]["message"] == "Input data was truncated"
        assert resp.json()["error"]["type"] == "invalid_request_error"

    @pytest.mark.parametrize("route", COMPAT_ROUTES)
    def test_a_client_error_with_another_status_is_not_rewritten_as_400(self, route, client):
        from litestar import Request

        error = ClientException(
            "conflict", status_code=409, headers={"x-reason": "busy"}, extra={"key": "value"}
        )
        with mock.patch.object(Request, "json", new_callable=AsyncMock, side_effect=error):
            resp = client.post(route, json={"model": "m"})
        assert resp.status_code == 409, resp.text
        assert resp.headers["x-reason"] == "busy"
        assert resp.json()["detail"] == "conflict"
        assert resp.json()["extra"] == {"key": "value"}

    @pytest.mark.parametrize("route", COMPAT_ROUTES)
    def test_a_client_error_subclass_is_not_rewritten_as_400(self, route, client):
        from litestar import Request

        error = NotFoundException("gone")
        with mock.patch.object(Request, "json", new_callable=AsyncMock, side_effect=error):
            resp = client.post(route, json={"model": "m"})
        assert resp.status_code == 404, resp.text
        assert resp.json()["detail"] == "gone"

    @pytest.mark.parametrize("body", [b'{"model": "\xff"}', b'{"model": '])
    def test_the_openai_envelope_carries_the_invalid_request_code(self, body, client):
        resp = client.post(
            "/v1/chat/completions", content=body, headers={"content-type": "application/json"}
        )
        assert resp.status_code == 400, resp.text
        assert resp.json()["error"]["code"] == "invalid_request"

    def test_an_error_that_is_not_a_body_read_400_goes_to_the_app_handler_with_its_request(self):
        from lilbee.server.validation_format import body_read_handler

        seen: list[tuple[object, object]] = []

        def app_handler(request, exc):
            seen.append((request, exc))
            return "app answer"

        request = mock.Mock()
        request.app.exception_handlers = {HTTPException: app_handler}
        error = ClientException("conflict", status_code=409)
        handler = body_read_handler(lambda message: "envelope " + message)
        assert handler(request, error) == "app answer"
        assert seen == [(request, error)]
        assert handler(request, ClientException("bad body")) == "envelope bad body"

    def test_malformed_json_that_is_valid_utf8_keeps_its_400(self, client):
        resp = client.post(
            "/api/chat", content=b'{"question": ', headers={"content-type": "application/json"}
        )
        assert resp.status_code == 400, resp.text
        assert resp.json()["detail"] == "Input data was truncated"


class TestSearchRoute:
    @mock.patch(
        "lilbee.server.handlers.search",
        new_callable=AsyncMock,
        return_value=SearchResponse([], ()),
    )
    def test_empty_results(self, mock_search, client):
        resp = client.get("/api/search", params={"q": "hello", "top_k": "3"})
        assert resp.status_code == 200
        assert resp.json() == []
        mock_search.assert_awaited_once_with("hello", top_k=3, chunk_type=None, cancel=mock.ANY)

    @mock.patch(
        "lilbee.server.handlers.search",
        new_callable=AsyncMock,
        return_value=SearchResponse([{"source": "a.md", "chunks": []}], ()),
    )
    def test_with_results(self, mock_patched, client):
        resp = client.get("/api/search", params={"q": "test"})
        assert resp.status_code == 200
        assert len(resp.json()) == 1

    @mock.patch(
        "lilbee.server.handlers.search",
        new_callable=AsyncMock,
        return_value=SearchResponse([], ()),
    )
    def test_omitted_top_k_forwarded_as_none(self, mock_search, client):
        """The route carries no hardcoded default; the handler resolves an omitted top_k."""
        client.get("/api/search", params={"q": "x"})
        mock_search.assert_awaited_once_with("x", top_k=None, chunk_type=None, cancel=mock.ANY)

    def test_omitted_top_k_uses_configured_value_end_to_end(self, client):
        """The real route and handler resolve an omitted top_k from cfg, not a hardcoded default."""
        from lilbee.app.services import set_services
        from tests.conftest import make_mock_services

        searcher = mock.MagicMock()
        searcher.search_report.return_value = SearchReport([])
        services = make_mock_services(searcher=searcher)
        cfg.top_k = 7
        set_services(services)
        try:
            resp = client.get("/api/search", params={"q": "x"})
            assert resp.status_code == 200
            searcher.search_report.assert_called_once_with(
                "x", top_k=7, chunk_type=None, cancel=mock.ANY
            )
        finally:
            set_services(None)

    def test_invalid_chunk_type_rejected_with_400(self, client):
        resp = client.get("/api/search", params={"q": "x", "chunk_type": "bogus"})
        assert resp.status_code == 400


def test_a_request_after_the_engine_stop_began_gets_a_503(client):
    """The stop refuses new containers; the request learns lilbee is stopping."""
    from lilbee.app.services import ServicesStoppingError

    with mock.patch(
        "lilbee.server.handlers.status",
        new_callable=AsyncMock,
        side_effect=ServicesStoppingError(),
    ):
        resp = client.get("/api/status")
    assert resp.status_code == 503
    assert "lilbee is stopping" in resp.json()["detail"]


class TestSearchDoesNotLeakInternals:
    """/api/search errors stay generic even for authorized callers."""

    def test_unexpected_failure_hides_the_exception_text(self, client, caplog):
        boom = RuntimeError("no such table '/home/tobias/data/lancedb/chunks'")
        with (
            mock.patch("lilbee.server.handlers.search", new_callable=AsyncMock, side_effect=boom),
            caplog.at_level("ERROR"),
        ):
            resp = client.get("/api/search", params={"q": "x"})
        assert resp.status_code == 503
        body = resp.text
        assert "/home/tobias" not in body
        assert "lancedb" not in body
        # The operator still needs the real cause; it goes to the log, not the wire.
        assert "no such table" in caplog.text


class TestAskRoute:
    @mock.patch(
        "lilbee.server.handlers.ask",
        new_callable=AsyncMock,
        return_value={"answer": "42", "sources": []},
    )
    def test_returns_answer(self, mock_ask, client):
        resp = client.post("/api/ask", json={"question": "meaning?"})
        assert resp.status_code == 200
        assert resp.json()["answer"] == "42"
        mock_ask.assert_awaited_once_with(
            question="meaning?", top_k=0, options=None, chunk_type=None, cancel=mock.ANY
        )

    @mock.patch(
        "lilbee.server.handlers.ask",
        new_callable=AsyncMock,
        return_value={"answer": "yes", "sources": []},
    )
    def test_forwards_top_k(self, mock_ask, client):
        resp = client.post("/api/ask", json={"question": "q", "top_k": 10})
        assert resp.status_code == 200
        mock_ask.assert_awaited_once_with(
            question="q", top_k=10, options=None, chunk_type=None, cancel=mock.ANY
        )

    @mock.patch(
        "lilbee.server.handlers.ask",
        new_callable=AsyncMock,
        return_value={
            "answer": "ok",
            "sources": [
                {
                    "source": "doc.pdf",
                    "content_type": "pdf",
                    "chunk": "text",
                    "distance": 0.1,
                    "page_start": 1,
                    "page_end": 1,
                    "line_start": 0,
                    "line_end": 0,
                    "chunk_index": 0,
                }
            ],
        },
    )
    def test_returns_sources_as_typed_models(self, mock_patched, client):
        resp = client.post("/api/ask", json={"question": "q"})
        assert resp.status_code == 200
        sources = resp.json()["sources"]
        assert len(sources) == 1
        assert sources[0]["source"] == "doc.pdf"
        assert sources[0]["distance"] == 0.1

    @mock.patch(
        "lilbee.server.handlers.ask",
        new_callable=AsyncMock,
        return_value={"answer": "yes", "sources": []},
    )
    def test_forwards_chunk_type_raw(self, mock_ask, client):
        resp = client.post("/api/ask", json={"question": "q", "chunk_type": "raw"})
        assert resp.status_code == 200
        assert mock_ask.call_args.kwargs.get("chunk_type") == "raw"

    @mock.patch(
        "lilbee.server.handlers.ask",
        new_callable=AsyncMock,
        return_value={"answer": "yes", "sources": []},
    )
    def test_chunk_type_both_normalizes_to_none(self, mock_ask, client):
        resp = client.post("/api/ask", json={"question": "q", "chunk_type": "both"})
        assert resp.status_code == 200
        assert mock_ask.call_args.kwargs.get("chunk_type") is None

    def test_invalid_chunk_type_rejected_with_400(self, client):
        resp = client.post("/api/ask", json={"question": "q", "chunk_type": "bogus"})
        assert resp.status_code == 400

    @mock.patch("lilbee.server.handlers.ask", new_callable=AsyncMock)
    def test_model_not_found_returns_404(self, mock_ask, client):
        from lilbee.server.chat_dispatch.dispatch import ModelNotFoundError

        mock_ask.side_effect = ModelNotFoundError("vendor/missing.gguf")
        resp = client.post("/api/ask", json={"question": "q"})
        assert resp.status_code == 404
        assert "vendor/missing.gguf" in resp.text
        assert "lilbee model pull" in resp.text

    @mock.patch("lilbee.server.handlers.ask", new_callable=AsyncMock)
    def test_model_without_tool_support_returns_400(self, mock_ask, client):
        from lilbee.server.chat_dispatch.dispatch import ModelDoesNotSupportToolsError

        mock_ask.side_effect = ModelDoesNotSupportToolsError("vendor/m.gguf")
        resp = client.post("/api/ask", json={"question": "q"})
        assert resp.status_code == 400
        assert "vendor/m.gguf" in resp.text
        assert "tool-aware" in resp.text

    @mock.patch("lilbee.server.handlers.ask", new_callable=AsyncMock)
    def test_context_window_exceeded_returns_400(self, mock_ask, client):
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        mock_ask.side_effect = for_client(
            ProviderError(
                "Prompt of 9000 tokens exceeds...", kind=ProviderErrorKind.CONTEXT_OVERFLOW
            )
        )
        resp = client.post("/api/ask", json={"question": "q"})
        assert resp.status_code == 400
        assert "9000" in resp.text

    @mock.patch("lilbee.server.handlers.ask", new_callable=AsyncMock)
    def test_not_found_provider_error_returns_404(self, mock_ask, client):
        # A NOT_FOUND ProviderError (e.g. a role model isn't installed) maps to
        # 404, matching the typed ModelNotFoundError path through one classifier.
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        mock_ask.side_effect = ProviderError(
            "embed model missing", kind=ProviderErrorKind.NOT_FOUND
        )
        resp = client.post("/api/ask", json={"question": "q"})
        assert resp.status_code == 404


class TestAskStreamRoute:
    @mock.patch("lilbee.server.handlers.ask_stream")
    def test_returns_sse(self, mock_stream, client):
        mock_stream.return_value = mock_async_gen("event: token\ndata: {}\n\n")
        resp = client.post("/api/ask/stream", json={"question": "hi"})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        assert b"event: token" in resp.content

    @mock.patch("lilbee.server.handlers.ask_stream")
    def test_forwards_chunk_type(self, mock_stream, client):
        mock_stream.return_value = mock_async_gen("")
        resp = client.post("/api/ask/stream", json={"question": "hi", "chunk_type": "wiki"})
        assert resp.status_code == 200
        assert mock_stream.call_args.kwargs.get("chunk_type") == "wiki"


class TestChatRoute:
    @mock.patch(
        "lilbee.server.handlers.chat",
        new_callable=AsyncMock,
        return_value={"answer": "reply", "sources": []},
    )
    def test_forwards_history(self, mock_chat, client):
        history = [{"role": "user", "content": "hi"}]
        resp = client.post("/api/chat", json={"question": "q", "history": history})
        assert resp.status_code == 200
        mock_chat.assert_awaited_once_with(
            question="q",
            history=history,
            top_k=None,
            options=None,
            chunk_type=None,
            summary="",
            session_id=None,
            cancel=mock.ANY,
        )

    @mock.patch(
        "lilbee.server.handlers.chat",
        new_callable=AsyncMock,
        return_value={"answer": "a", "sources": []},
    )
    def test_default_empty_history(self, mock_chat, client):
        client.post("/api/chat", json={"question": "q"})
        mock_chat.assert_awaited_once_with(
            question="q",
            history=[],
            top_k=None,
            options=None,
            chunk_type=None,
            summary="",
            session_id=None,
            cancel=mock.ANY,
        )

    @mock.patch("lilbee.server.handlers.chat", new_callable=AsyncMock)
    def test_model_not_found_returns_404(self, mock_chat, client):
        """Dispatch's ``ModelNotFoundError`` becomes a 404 with the actionable hint."""
        from lilbee.server.chat_dispatch.dispatch import ModelNotFoundError

        mock_chat.side_effect = ModelNotFoundError("vendor/missing.gguf")
        resp = client.post("/api/chat", json={"question": "q", "history": []})
        assert resp.status_code == 404
        assert "vendor/missing.gguf" in resp.text
        assert "lilbee model pull" in resp.text

    @mock.patch("lilbee.server.handlers.chat", new_callable=AsyncMock)
    def test_model_without_tool_support_returns_400(self, mock_chat, client):
        """``ModelDoesNotSupportToolsError`` becomes a 400 with the actionable hint."""
        from lilbee.server.chat_dispatch.dispatch import ModelDoesNotSupportToolsError

        mock_chat.side_effect = ModelDoesNotSupportToolsError("vendor/m.gguf")
        resp = client.post("/api/chat", json={"question": "q", "history": []})
        assert resp.status_code == 400
        assert "vendor/m.gguf" in resp.text
        assert "tool-aware" in resp.text

    @mock.patch("lilbee.server.handlers.chat", new_callable=AsyncMock)
    def test_context_window_exceeded_returns_400(self, mock_chat, client):
        """A CONTEXT_OVERFLOW ``ProviderError`` from the dispatch becomes a 400."""
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        mock_chat.side_effect = for_client(
            ProviderError(
                "Prompt of 9000 tokens exceeds...", kind=ProviderErrorKind.CONTEXT_OVERFLOW
            )
        )
        resp = client.post("/api/chat", json={"question": "q", "history": []})
        assert resp.status_code == 400
        assert "9000" in resp.text

    @mock.patch("lilbee.server.handlers.chat", new_callable=AsyncMock)
    def test_value_error_becomes_validation_exception(self, mock_chat, client):
        """Plain ValueError surfaces as a 400 / ValidationException, mirroring /api/ask."""
        mock_chat.side_effect = for_client(ValueError("question must not be empty"))
        resp = client.post("/api/chat", json={"question": "q", "history": []})
        assert resp.status_code == 400
        assert "empty" in resp.text

    @mock.patch("lilbee.server.handlers.chat", new_callable=AsyncMock)
    def test_unexpected_exception_becomes_503(self, mock_chat, client):
        """An uncaught provider failure surfaces as 503 instead of 500, mirroring /api/ask."""
        mock_chat.side_effect = RuntimeError("downstream broke")
        resp = client.post("/api/chat", json={"question": "q", "history": []})
        assert resp.status_code == 503
        assert UNEXPECTED_FAILURE_MESSAGE in resp.text
        assert "downstream broke" not in resp.text

    @mock.patch("lilbee.server.handlers.chat", new_callable=AsyncMock)
    def test_engine_that_cannot_start_returns_503_with_the_reason(self, mock_chat, client):
        """A fleet that failed to start (e.g. a wedged GPU probe) 503s with the
        cause instead of answering 2xx with a polite refusal a scripted caller
        cannot tell from a real answer (bb-0yf0)."""
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        reason = "The GPU device probe (llama-server --list-devices) did not respond within 60s"
        mock_chat.side_effect = ProviderError(
            reason, kind=ProviderErrorKind.SERVER, public_message=reason
        )
        resp = client.post("/api/chat", json={"question": "q", "history": []})
        assert resp.status_code == 503
        assert "GPU device probe" in resp.text

    @mock.patch("lilbee.server.handlers.chat", new_callable=AsyncMock)
    def test_upstream_auth_error_stays_503(self, mock_chat, client):
        """An upstream AUTH failure keeps the generic 503, never the /v1 401: the
        shipped /api client reads 401/403 as a lilbee session-token failure and
        would tell the user to reconnect instead of fixing the backend API key."""
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        mock_chat.side_effect = for_client(
            ProviderError("gemini/m rejected your API key.", kind=ProviderErrorKind.AUTH)
        )
        resp = client.post("/api/chat", json={"question": "q", "history": []})
        assert resp.status_code == 503
        assert "rejected your API key" in resp.text

    @mock.patch("lilbee.server.handlers.chat", new_callable=AsyncMock)
    def test_upstream_rate_limit_error_stays_503(self, mock_chat, client):
        """An upstream RATE_LIMIT failure keeps the generic 503, never the /v1 429:
        the shipped /api client reads 429 as its own stream-in-flight limit."""
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        mock_chat.side_effect = for_client(
            ProviderError(
                "gemini/m is rate-limited or out of quota.", kind=ProviderErrorKind.RATE_LIMIT
            )
        )
        resp = client.post("/api/chat", json={"question": "q", "history": []})
        assert resp.status_code == 503
        assert "rate-limited" in resp.text


class TestChatStreamRoute:
    @mock.patch("lilbee.server.handlers.chat_stream")
    def test_returns_sse(self, mock_stream, client):
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        resp = client.post(
            "/api/chat/stream",
            json={"question": "hi", "history": []},
        )
        assert resp.status_code == 200
        assert b"event: done" in resp.content

    @mock.patch("lilbee.server.handlers.chat_stream")
    def test_forwards_chunk_type(self, mock_stream, client):
        mock_stream.return_value = mock_async_gen("")
        resp = client.post(
            "/api/chat/stream",
            json={"question": "hi", "history": [], "chunk_type": "raw"},
        )
        assert resp.status_code == 200
        assert mock_stream.call_args.kwargs.get("chunk_type") == "raw"


class TestStreamErrorEvents:
    """A failure inside a streaming handler surfaces as an SSE error event."""

    @mock.patch("lilbee.server.handlers.chat_stream")
    def test_chat_stream_failure_yields_sse_error(self, mock_stream, client):
        mock_stream.return_value = mock_failing_gen(
            exc=for_client(ValueError("Embedding dimension mismatch: expected 768, got 384"))
        )
        resp = client.post("/api/chat/stream", json={"question": "hi", "history": []})
        assert resp.status_code == 200
        assert b"event: error" in resp.content
        assert b"Embedding dimension mismatch" in resp.content

    @mock.patch("lilbee.server.handlers.chat_stream")
    def test_chat_stream_failure_mid_stream_yields_sse_error(self, mock_stream, client):
        mock_stream.return_value = mock_failing_gen(
            "event: token\ndata: {}\n\n", exc=RuntimeError("worker died")
        )
        resp = client.post("/api/chat/stream", json={"question": "hi", "history": []})
        assert b"event: token" in resp.content
        assert b"event: error" in resp.content
        assert UNEXPECTED_FAILURE_MESSAGE.encode() in resp.content
        assert b"worker died" not in resp.content

    @mock.patch("lilbee.server.handlers.ask_stream")
    def test_ask_stream_failure_yields_sse_error(self, mock_stream, client):
        mock_stream.return_value = mock_failing_gen(exc=RuntimeError("boom"))
        resp = client.post("/api/ask/stream", json={"question": "hi"})
        assert resp.status_code == 200
        assert b"event: error" in resp.content
        assert UNEXPECTED_FAILURE_MESSAGE.encode() in resp.content
        assert b"boom" not in resp.content

    @mock.patch("lilbee.server.handlers.chat_stream")
    def test_lock_released_after_stream_failure(self, mock_stream, client):
        mock_stream.return_value = mock_failing_gen(exc=RuntimeError("boom"))
        client.post("/api/chat/stream", json={"question": "hi", "history": []})
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        resp = client.post("/api/chat/stream", json={"question": "hi", "history": []})
        assert resp.status_code == 200
        assert b"event: done" in resp.content


class TestChatRouteErrorMapping:
    """chat_route maps errors like ask_route: ValueError 400, others 503."""

    @mock.patch("lilbee.server.handlers.chat", new_callable=AsyncMock)
    def test_value_error_maps_to_400(self, mock_chat, client):
        mock_chat.side_effect = for_client(
            ValueError("Embedding dimension mismatch: expected 768, got 384")
        )
        resp = client.post("/api/chat", json={"question": "q", "history": []})
        assert resp.status_code == 400
        assert "Embedding dimension mismatch" in resp.json()["detail"]

    @mock.patch("lilbee.server.handlers.chat", new_callable=AsyncMock)
    def test_unexpected_error_maps_to_503(self, mock_chat, client):
        mock_chat.side_effect = RuntimeError("worker died")
        resp = client.post("/api/chat", json={"question": "q", "history": []})
        assert resp.status_code == 503
        assert resp.json()["detail"] == UNEXPECTED_FAILURE_MESSAGE


class TestStreamSingleFlightGate:
    """The chat endpoints admit up to the backend's slot capacity, then 429."""

    @pytest.fixture(autouse=True)
    def _isolate_gate(self):
        """Reset the lru_cache-backed gate so each test starts at zero in-flight."""
        from lilbee.server.chat_dispatch.concurrency import chat_gate

        chat_gate.cache_clear()
        yield
        chat_gate.cache_clear()

    @staticmethod
    def _fill_gate() -> None:
        """Mark every chat slot busy so the next request must wait, then 429."""
        from lilbee.server.chat_dispatch.concurrency import chat_gate

        chat_gate()._in_flight = 999

    @mock.patch("lilbee.server.handlers.ask_stream")
    def test_concurrent_ask_stream_returns_429_after_wait_timeout(self, mock_stream, client):
        """A second /api/ask/stream while every slot is busy waits, then 429s."""
        from lilbee.server.chat_dispatch import concurrency as concurrency_mod

        mock_stream.return_value = mock_async_gen("event: token\ndata: {}\n\n")
        self._fill_gate()
        with mock.patch.object(concurrency_mod, "DEFAULT_BUSY_WAIT_S", 0.05):
            resp = client.post("/api/ask/stream", json={"question": "hi"})
        assert resp.status_code == 429
        assert resp.headers.get("retry-after") == "1"

    @mock.patch("lilbee.server.handlers.chat_stream")
    def test_concurrent_chat_stream_returns_429_after_wait_timeout(self, mock_stream, client):
        """A second /api/chat/stream while every slot is busy waits, then 429s."""
        from lilbee.server.chat_dispatch import concurrency as concurrency_mod

        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        self._fill_gate()
        with mock.patch.object(concurrency_mod, "DEFAULT_BUSY_WAIT_S", 0.05):
            resp = client.post("/api/chat/stream", json={"question": "hi", "history": []})
        assert resp.status_code == 429
        assert resp.headers.get("retry-after") == "1"

    @mock.patch("lilbee.server.handlers.ask", new_callable=AsyncMock)
    def test_concurrent_ask_returns_429_after_wait_timeout(self, mock_ask, client):
        """Non-streaming /api/ask shares the same admission gate."""
        from lilbee.server.chat_dispatch import concurrency as concurrency_mod

        mock_ask.return_value = {"answer": "x", "sources": []}
        self._fill_gate()
        with mock.patch.object(concurrency_mod, "DEFAULT_BUSY_WAIT_S", 0.05):
            resp = client.post("/api/ask", json={"question": "hi"})
        assert resp.status_code == 429
        assert resp.headers.get("retry-after") == "1"

    @mock.patch("lilbee.server.handlers.chat", new_callable=AsyncMock)
    def test_concurrent_chat_returns_429_after_wait_timeout(self, mock_chat, client):
        """Non-streaming /api/chat shares the same admission gate."""
        from lilbee.server.chat_dispatch import concurrency as concurrency_mod

        mock_chat.return_value = {"answer": "x", "sources": []}
        self._fill_gate()
        with mock.patch.object(concurrency_mod, "DEFAULT_BUSY_WAIT_S", 0.05):
            resp = client.post("/api/chat", json={"question": "hi", "history": []})
        assert resp.status_code == 429
        assert resp.headers.get("retry-after") == "1"

    @mock.patch("lilbee.server.handlers.ask_stream")
    def test_sequential_streams_succeed(self, mock_stream, client):
        """After the first stream completes, its slot frees and the second is allowed."""
        from lilbee.server.chat_dispatch.concurrency import chat_gate

        mock_stream.return_value = mock_async_gen("event: token\ndata: {}\n\n")
        resp1 = client.post("/api/ask/stream", json={"question": "first"})
        assert resp1.status_code == 200
        assert b"event: token" in resp1.content
        # The slot must have been released by the gated_stream's finally.
        assert chat_gate().in_flight == 0
        mock_stream.return_value = mock_async_gen("event: token\ndata: {}\n\n")
        resp2 = client.post("/api/ask/stream", json={"question": "second"})
        assert resp2.status_code == 200

    @mock.patch("lilbee.server.handlers.ask_stream")
    def test_slot_released_on_provider_error(self, mock_stream, client):
        """When the SSE generator raises, the slot is still freed for the next caller."""
        from lilbee.server.chat_dispatch.concurrency import chat_gate

        async def _raising_gen():
            yield "event: token\ndata: {}\n\n"
            raise RuntimeError("provider blew up")

        mock_stream.return_value = _raising_gen()
        import contextlib

        # The TestClient sees the partial response; the generator's finally
        # block still runs and frees the slot.
        with contextlib.suppress(Exception):
            client.post("/api/ask/stream", json={"question": "boom"})
        assert chat_gate().in_flight == 0

    @mock.patch("lilbee.server.handlers.ask_stream")
    async def test_disconnect_before_first_iteration_frees_slot(self, mock_stream):
        """A client that vanishes between admission and the first chunk must not leak its slot."""
        from lilbee.app.services import set_services
        from lilbee.server.chat_dispatch.concurrency import chat_gate
        from lilbee.server.models import AskRequest
        from lilbee.server.routes.search import ask_stream_route
        from tests.conftest import make_mock_services

        mock_stream.return_value = mock_async_gen("event: token\ndata: {}\n\n")
        services = make_mock_services()
        services.provider.max_concurrent_chats.return_value = 1
        set_services(services)
        try:
            response = await ask_stream_route.fn(data=AskRequest(question="hi"))
            assert chat_gate().in_flight == 1
            # Litestar never starts the generator when the disconnect lands
            # first; its response cleanup still runs the background task.
            assert response.background is not None
            await response.background()
            assert chat_gate().in_flight == 0
            # Late generator cleanup must stay a no-op, not a double release.
            await response.iterator.aclose()
            assert chat_gate().in_flight == 0
        finally:
            set_services(None)


class TestEmbeddingMismatchSurfacing:
    """A downloaded index built with a different embedder surfaces as an actionable
    error, not a generic 503/stream failure. The store raises
    EmbeddingModelMismatchError; the token-gated non-stream routes translate it to
    a 409 whose ``extra`` carries the index's embedder so the client can offer to
    adopt it, and the streaming path emits an SSE error carrying the
    INDEX_EMBEDDER_MISMATCH code plus that embedder in ``detail``. The
    unauthenticated search route reports the same 409 with the embedder refs
    redacted."""

    PERSISTED = "orgA/repoA/modelA.gguf"

    def _mismatch(self, *, dims_match: bool = True):
        from lilbee.data.store import EmbeddingModelMismatchError

        return EmbeddingModelMismatchError(
            persisted_model=self.PERSISTED,
            persisted_dim=768,
            current_model="orgB/repoB/modelB.gguf",
            current_dim=768 if dims_match else 384,
        )

    @mock.patch("lilbee.server.handlers.search", new_callable=AsyncMock)
    def test_search_route_returns_409_without_naming_the_embedders(self, mock_search, client):
        """Search is the one unauthenticated route here, so it redacts.

        The adoptable flag stays, since a client renders its recovery hint from
        it and a bare yes/no identifies nothing; the embedder refs do not, since
        anyone who can reach the port would otherwise learn which models the
        machine runs.
        """
        mock_search.side_effect = self._mismatch()
        resp = client.get("/api/search", params={"q": "x"})
        assert resp.status_code == 409
        body = resp.json()
        assert self.PERSISTED not in resp.text
        assert "persisted_model" not in body.get("extra", {})
        assert body["extra"]["adoptable"] is True

    def _engine_changed(self):
        from lilbee.data.store import EmbeddingEngineChangedError

        return EmbeddingEngineChangedError(
            model=self.PERSISTED, dim=768, distance=0.2, verified=True
        )

    @mock.patch("lilbee.server.handlers.search", new_callable=AsyncMock)
    def test_search_route_answers_an_engine_change_with_its_code(self, mock_search, client):
        mock_search.side_effect = self._engine_changed()
        resp = client.get("/api/search", params={"q": "x"})
        assert resp.status_code == 409
        body = resp.json()
        assert body["extra"] == {"code": "embedding_mismatch"}
        assert "lilbee rebuild" in body["detail"]

    @mock.patch("lilbee.server.handlers.ask", new_callable=AsyncMock)
    def test_ask_route_answers_an_engine_change_with_its_code(self, mock_ask, client):
        mock_ask.side_effect = self._engine_changed()
        resp = client.post("/api/ask", json={"question": "q"})
        assert resp.status_code == 409
        assert resp.json()["extra"] == {"code": "embedding_mismatch"}

    def test_ask_stream_emits_the_engine_change_code(self):
        from lilbee.runtime.progress import SseErrorCode
        from lilbee.server.handlers import rag

        async def _collect():
            with mock.patch.object(rag, "get_services") as mock_services:
                searcher = mock_services.return_value.searcher
                searcher.search_unavailable.return_value = False
                searcher.skip_retrieval.return_value = False
                searcher.library_empty.return_value = False
                searcher.pre_retrieval_answer.return_value = None
                searcher.route_direct_answer.return_value = None
                searcher.build_rag_context.side_effect = self._engine_changed()
                return [event async for event in rag.ask_stream(question="q")]

        events = asyncio.run(_collect())
        payloads = [
            json.loads(e.split("data: ", 1)[1]) for e in events if e.startswith("event: error")
        ]
        assert [p["code"] for p in payloads] == [SseErrorCode.EMBEDDING_MISMATCH]

    @mock.patch("lilbee.server.handlers.ask", new_callable=AsyncMock)
    def test_ask_route_returns_structured_409(self, mock_ask, client):
        mock_ask.side_effect = self._mismatch()
        resp = client.post("/api/ask", json={"question": "q"})
        assert resp.status_code == 409
        assert resp.json()["extra"]["persisted_model"] == self.PERSISTED

    @mock.patch("lilbee.server.handlers.chat", new_callable=AsyncMock)
    def test_chat_route_returns_structured_409(self, mock_chat, client):
        mock_chat.side_effect = self._mismatch()
        resp = client.post("/api/chat", json={"question": "q", "history": []})
        assert resp.status_code == 409
        assert resp.json()["extra"]["persisted_model"] == self.PERSISTED

    @mock.patch("lilbee.server.handlers.search", new_callable=AsyncMock)
    def test_dim_incompatible_index_is_not_adoptable(self, mock_search, client):
        mock_search.side_effect = self._mismatch(dims_match=False)
        resp = client.get("/api/search", params={"q": "x"})
        assert resp.status_code == 409
        assert resp.json()["extra"]["adoptable"] is False

    def test_chat_stream_emits_mismatch_code_and_embedder(self):
        """The chat stream catches the mismatch and emits a coded SSE error."""
        self._assert_stream_emits_mismatch(lambda rag: rag.chat_stream(question="q", history=[]))

    def test_ask_stream_emits_mismatch_code_and_embedder(self):
        """The ask stream catches the mismatch and emits the same coded SSE error."""
        self._assert_stream_emits_mismatch(lambda rag: rag.ask_stream(question="q"))

    def _assert_stream_emits_mismatch(self, make_stream):
        from lilbee.runtime.progress import SseErrorCode
        from lilbee.server.handlers import rag

        async def _collect():
            with mock.patch.object(rag, "get_services") as mock_services:
                searcher = mock_services.return_value.searcher
                # A mismatch only surfaces while retrieving: search mode with an
                # embedder present (search available, retrieval runs).
                searcher.search_unavailable.return_value = False
                searcher.skip_retrieval.return_value = False
                # The library has content: the empty-library route must pass.
                searcher.library_empty.return_value = False
                searcher.pre_retrieval_answer.return_value = None
                # Not a count question: the direct-answer route must pass.
                searcher.route_direct_answer.return_value = None
                searcher.build_rag_context.side_effect = self._mismatch()
                return [event async for event in make_stream(rag)]

        events = asyncio.run(_collect())
        payloads = [
            json.loads(e.split("data: ", 1)[1]) for e in events if e.startswith("event: error")
        ]
        assert len(payloads) == 1
        assert payloads[0]["code"] == SseErrorCode.INDEX_EMBEDDER_MISMATCH
        assert payloads[0]["detail"] == self.PERSISTED


class TestModelsPullArchPrecheck:
    """The unsupported-arch refusal must be a real HTTP 409 from the route, not an
    in-stream abort after the 200 SSE headers have flushed (bb-ziks.24)."""

    def test_pull_route_returns_409_before_stream(self, client):
        from lilbee.catalog.compat import UnsupportedArchError

        manager = mock.MagicMock()
        manager.enforce_arch_compat.side_effect = UnsupportedArchError(
            "acme/foo-GGUF", "kimi_k2", frozenset()
        )
        with mock.patch(
            "lilbee.server.handlers.models.get_services",
            return_value=mock.MagicMock(model_manager=manager),
        ):
            resp = client.post(
                "/api/models/pull", json={"model": "acme/foo-GGUF", "source": "native"}
            )
        assert resp.status_code == 409
        assert resp.json()["extra"]["code"] == "unsupported_arch"

    def test_the_refusal_body_names_five_supported_examples(self, client):
        from lilbee.catalog.compat import UnsupportedArchError

        manager = mock.MagicMock()
        manager.enforce_arch_compat.side_effect = UnsupportedArchError(
            "acme/foo-GGUF",
            "kimi_k2",
            frozenset({"qwen2", "llama", "gemma", "phi3", "mistral", "falcon", "bert"}),
        )
        services = mock.MagicMock(model_manager=manager)
        with mock.patch("lilbee.server.handlers.models.get_services", return_value=services):
            resp = client.post(
                "/api/models/pull", json={"model": "acme/foo-GGUF", "source": "native"}
            )
        assert resp.status_code == 409
        body = resp.json()
        assert body["detail"] == "unsupported_arch"
        assert body["extra"] == {
            "code": "unsupported_arch",
            "arch": "kimi_k2",
            "ref": "acme/foo-GGUF",
            "supported_examples": ["bert", "falcon", "gemma", "llama", "mistral"],
            "total_supported": 7,
        }


class TestSyncRoute:
    @mock.patch("lilbee.server.handlers.sync_stream")
    def test_returns_sse(self, mock_stream, client):
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        resp = client.post("/api/sync")
        assert resp.status_code == 200
        assert b"event: done" in resp.content
        mock_stream.assert_called_once_with(
            ocr=None,
            ocr_timeout=None,
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
        )

    @mock.patch("lilbee.server.handlers.sync_stream")
    def test_ocr_plumbs_through(self, mock_stream, client):
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        client.post("/api/sync", json={"ocr": "all"})
        mock_stream.assert_called_once_with(
            ocr=OcrMode.ALL,
            ocr_timeout=None,
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
        )

    @mock.patch("lilbee.server.handlers.sync_stream")
    def test_ocr_timeout_plumbs_through(self, mock_stream, client):
        """REST callers can override the per-page OCR timeout via {"ocr_timeout": ...}."""
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        resp = client.post("/api/sync", json={"ocr_timeout": 45})
        assert resp.status_code == 200
        mock_stream.assert_called_once_with(
            ocr=None,
            ocr_timeout=45,
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=False,
        )

    @mock.patch("lilbee.server.handlers.sync_stream")
    def test_negative_ocr_timeout_is_rejected(self, mock_stream, client):
        """A negative ocr_timeout is a 400, mirroring the CLI's ge=0.0 rejection."""
        resp = client.post("/api/sync", json={"ocr_timeout": -5})
        assert resp.status_code == 400
        mock_stream.assert_not_called()

    @mock.patch("lilbee.server.handlers.sync_stream")
    def test_force_rebuild_plumbs_through(self, mock_stream, client):
        """REST callers can request a full rebuild via {"force_rebuild": true}."""
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        resp = client.post("/api/sync", json={"force_rebuild": True})
        assert resp.status_code == 200
        mock_stream.assert_called_once_with(
            ocr=None,
            ocr_timeout=None,
            force_rebuild=True,
            retry_skipped=False,
            prune_ignored=False,
        )

    @mock.patch("lilbee.server.handlers.sync_stream")
    def test_retry_skipped_plumbs_through(self, mock_stream, client):
        """REST callers can retry previously-skipped files via {"retry_skipped": true}."""
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        resp = client.post("/api/sync", json={"retry_skipped": True})
        assert resp.status_code == 200
        mock_stream.assert_called_once_with(
            ocr=None,
            ocr_timeout=None,
            force_rebuild=False,
            retry_skipped=True,
            prune_ignored=False,
        )

    @mock.patch("lilbee.server.handlers.sync_stream")
    def test_prune_ignored_plumbs_through(self, mock_stream, client):
        """REST callers can drop newly-excluded sources via {"prune_ignored": true}."""
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        resp = client.post("/api/sync", json={"prune_ignored": True})
        assert resp.status_code == 200
        mock_stream.assert_called_once_with(
            ocr=None,
            ocr_timeout=None,
            force_rebuild=False,
            retry_skipped=False,
            prune_ignored=True,
        )


class TestModelsListRoute:
    @mock.patch(
        "lilbee.server.handlers.list_models",
        new_callable=AsyncMock,
    )
    def test_returns_json(self, mock_patched, client):
        from lilbee.server.handlers import ModelCatalogSection, ModelsResponse

        empty_section = ModelCatalogSection(active="", catalog=[], installed=[])
        mock_patched.return_value = ModelsResponse(
            chat=empty_section,
            embedding=empty_section,
            vision=empty_section,
            reranker=empty_section,
        )
        resp = client.get("/api/models")
        assert resp.status_code == 200
        body = resp.json()
        assert "chat" in body
        assert "embedding" in body
        assert "vision" in body
        assert "reranker" in body


class TestModelsExternalRoute:
    @mock.patch(
        "lilbee.server.handlers.list_external_models",
        new_callable=AsyncMock,
        return_value={"models": ["model-large", "model-small"]},
    )
    def test_returns_json(self, mock_patched, client):
        resp = client.get("/api/models/external")
        assert resp.status_code == 200
        assert resp.json()["models"] == ["model-large", "model-small"]


class TestModelsSetChatRoute:
    @mock.patch(
        "lilbee.server.handlers.set_chat_model",
        new_callable=AsyncMock,
        return_value={"model": "llama3:8b"},
    )
    def test_returns_model(self, mock_set, client):
        resp = client.put("/api/models/chat", json={"model": "llama3:8b"})
        assert resp.status_code == 200
        assert resp.json()["model"] == "llama3:8b"

    @mock.patch(
        "lilbee.server.handlers.set_chat_model",
        new_callable=AsyncMock,
        side_effect=for_client(ValueError("Model 'bogus:latest' is not available.")),
    )
    def test_returns_422_for_unavailable_model(self, mock_set, client):
        resp = client.put("/api/models/chat", json={"model": "bogus"})
        assert resp.status_code == 422
        assert "not available" in resp.json()["detail"]


class TestSetEmbeddingModelRoute:
    @mock.patch(
        "lilbee.server.handlers.set_embedding_model",
        new_callable=AsyncMock,
        side_effect=for_client(ValueError("Model 'bogus:latest' is not available.")),
    )
    def test_returns_422_for_unavailable_embedding(self, mock_set, client):
        resp = client.put("/api/models/embedding", json={"model": "bogus"})
        assert resp.status_code == 422
        assert "not available" in resp.json()["detail"]


class TestSetVisionModelRoute:
    @mock.patch(
        "lilbee.server.handlers.set_vision_model",
        new_callable=AsyncMock,
        return_value={"model": "lightonocr:2-1b"},
    )
    def test_returns_model(self, mock_set, client):
        resp = client.put("/api/models/vision", json={"model": "lightonocr:2-1b"})
        assert resp.status_code == 200
        assert resp.json()["model"] == "lightonocr:2-1b"

    @mock.patch(
        "lilbee.server.handlers.set_vision_model",
        new_callable=AsyncMock,
        return_value={"model": ""},
    )
    def test_accepts_empty_string_to_unset(self, mock_set, client):
        resp = client.put("/api/models/vision", json={"model": ""})
        assert resp.status_code == 200
        assert resp.json()["model"] == ""

    @mock.patch(
        "lilbee.server.handlers.set_vision_model",
        new_callable=AsyncMock,
        side_effect=TaskMismatchError("qwen3:0.6b", ModelTask.CHAT, ModelTask.VISION),
    )
    def test_returns_422_for_task_mismatch(self, mock_set, client):
        resp = client.put("/api/models/vision", json={"model": "qwen3:0.6b"})
        assert resp.status_code == 422
        assert "not vision" in resp.json()["detail"]
        assert "/api/models/chat" in resp.json()["detail"]


class TestSetRerankerModelRoute:
    @mock.patch(
        "lilbee.server.handlers.set_reranker_model",
        new_callable=AsyncMock,
        return_value={"model": "bge-reranker-v2-m3:latest"},
    )
    def test_returns_model(self, mock_set, client):
        resp = client.put("/api/models/reranker", json={"model": "bge-reranker-v2-m3:latest"})
        assert resp.status_code == 200
        assert resp.json()["model"] == "bge-reranker-v2-m3:latest"

    @mock.patch(
        "lilbee.server.handlers.set_reranker_model",
        new_callable=AsyncMock,
        return_value={"model": ""},
    )
    def test_accepts_empty_string_to_unset(self, mock_set, client):
        resp = client.put("/api/models/reranker", json={"model": ""})
        assert resp.status_code == 200
        assert resp.json()["model"] == ""

    @mock.patch(
        "lilbee.server.handlers.set_reranker_model",
        new_callable=AsyncMock,
        side_effect=TaskMismatchError("qwen3:0.6b", ModelTask.CHAT, ModelTask.RERANK),
    )
    def test_returns_422_for_task_mismatch(self, mock_set, client):
        resp = client.put("/api/models/reranker", json={"model": "qwen3:0.6b"})
        assert resp.status_code == 422
        assert "not rerank" in resp.json()["detail"]

    @mock.patch("lilbee.server.handlers.models._require_model_available")
    @mock.patch("lilbee.server.handlers.models._set_model", new_callable=AsyncMock)
    def test_route_resolves_bare_repo_to_installed_quant(self, mock_set, mock_available, client):
        """POSTing a bare ``hf_repo`` resolves to whichever quant is installed.

        Locks the Litestar pipeline (route serialization + handler +
        ``_require_model_for_task`` resolution) so the response body
        carries the canonical full ref of the installed quant, not the
        bare repo the user posted.
        """
        full_ref = "rerank/bge-reranker-test-GGUF/bge-reranker-Q4_K_M.gguf"
        mock_available.return_value = full_ref
        mock_set.return_value = {"model": full_ref}
        resp = client.put(
            "/api/models/reranker",
            json={"model": "rerank/bge-reranker-test-GGUF"},
        )
        assert resp.status_code == 200
        assert resp.json()["model"] == full_ref
        assert mock_set.call_args.args[1] == full_ref


class TestSetModelConfigUnreadable:
    @mock.patch(
        "lilbee.providers.server_registry.stored_entries",
        side_effect=PermissionError(13, "Permission denied"),
    )
    def test_set_chat_model_answers_503_with_the_config_read_text(self, mock_store, client):
        services = mock.Mock()
        services.provider.list_models.return_value = []
        with mock.patch("lilbee.server.handlers.models.get_services", return_value=services):
            resp = client.put("/api/models/chat", json={"model": "wired/m"})
        assert resp.status_code == 503
        assert "Could not read config.toml" in resp.json()["detail"]


class TestModelsCatalogRoute:
    @mock.patch(
        "lilbee.server.handlers.models_catalog",
        new_callable=AsyncMock,
        return_value={"total": 0, "limit": 20, "offset": 0, "models": []},
    )
    def test_returns_json(self, mock_cat, client):
        resp = client.get("/api/models/catalog")
        assert resp.status_code == 200
        assert resp.json()["total"] == 0

    def test_invalid_sort_returns_422(self, client):
        """An unknown sort value must surface as 422, not 500."""
        resp = client.get("/api/models/catalog?sort=random&featured=true")
        assert resp.status_code == 422

    def test_invalid_size_returns_422(self, client):
        """An unknown size bucket must surface as 422, not 500."""
        resp = client.get("/api/models/catalog?size=gigantic&featured=true")
        assert resp.status_code == 422

    def test_invalid_task_returns_422(self, client):
        """An unknown task must surface as 422, not 500."""
        resp = client.get("/api/models/catalog?task=bogus&featured=true")
        assert resp.status_code == 422

    def test_invalid_max_fit_returns_422(self, client):
        """An unknown fit level must surface as 422, not 500."""
        resp = client.get("/api/models/catalog?max_fit=roomy&featured=true")
        assert resp.status_code == 422

    def test_invalid_source_returns_422_with_the_valid_values(self, client):
        """An unknown row source surfaces as 422 naming the accepted values."""
        resp = client.get("/api/models/catalog?source=cloud")
        assert resp.status_code == 422
        assert "expected one of: native" in resp.json()["detail"]

    def test_source_reaches_the_handler(self, client):
        """The route forwards the row source instead of dropping it."""
        with mock.patch(
            "lilbee.server.handlers.models_catalog",
            new_callable=AsyncMock,
            return_value={"total": 0, "limit": 20, "offset": 0, "models": []},
        ) as mock_cat:
            resp = client.get("/api/models/catalog?source=native")
        assert resp.status_code == 200
        assert mock_cat.call_args.kwargs["source"] == "native"

    def test_max_fit_reaches_the_handler(self, client):
        """The route forwards the fit threshold instead of dropping it."""
        with mock.patch(
            "lilbee.server.handlers.models_catalog",
            new_callable=AsyncMock,
            return_value={"total": 0, "limit": 20, "offset": 0, "models": []},
        ) as mock_cat:
            resp = client.get("/api/models/catalog?max_fit=fits&featured=true")
        assert resp.status_code == 200
        assert mock_cat.call_args.kwargs["max_fit"] == "fits"


class TestModelsInstalledRoute:
    @mock.patch(
        "lilbee.server.handlers.models_installed",
        new_callable=AsyncMock,
        return_value={"models": []},
    )
    def test_returns_json(self, mock_inst, client):
        resp = client.get("/api/models/installed")
        assert resp.status_code == 200
        assert resp.json()["models"] == []

    @mock.patch(
        "lilbee.server.handlers.models_installed",
        new_callable=AsyncMock,
        return_value={"models": []},
    )
    def test_task_query_reaches_the_handler(self, mock_inst, client):
        resp = client.get("/api/models/installed?task=embedding")
        assert resp.status_code == 200
        assert mock_inst.call_args.kwargs["task"] == "embedding"

    def test_unknown_task_is_refused(self, client):
        resp = client.get("/api/models/installed?task=bogus")
        assert resp.status_code == 422
        assert "'bogus' is not a valid ModelTask" in resp.json()["detail"]

    def test_schema_publishes_task_size_and_display_name(self, client):
        schema = client.get("/schema/openapi.json").json()
        ok = schema["paths"]["/api/models/installed"]["get"]["responses"]["200"]
        response_ref = ok["content"]["application/json"]["schema"]["$ref"]
        components = schema["components"]["schemas"]
        response = components[response_ref.rsplit("/", 1)[-1]]
        entry_ref = response["properties"]["models"]["items"]["$ref"]
        entry = components[entry_ref.rsplit("/", 1)[-1]]
        assert {"name", "source", "task", "size_gb", "display_name"} <= set(entry["properties"])


class TestModelsPullRoute:
    @mock.patch("lilbee.server.handlers.models_pull")
    def test_returns_sse(self, mock_pull, client):
        mock_pull.return_value = mock_async_gen("event: progress\ndata: {}\n\n")
        resp = client.post("/api/models/pull", json={"model": "test", "source": "native"})
        assert resp.status_code == 200


class TestModelsPullByFormat:
    """A pull names the weight format with the ``<repo>#<format>`` reference."""

    def test_pull_of_a_repo_hash_mlx_fetches_the_mlx_files(self, client, tmp_path, monkeypatch):
        from lilbee.catalog import runnable
        from lilbee.catalog.types import ModelFormat
        from lilbee.providers.fleet.engines import choice
        from lilbee.providers.fleet.engines.base import EngineName
        from lilbee.providers.fleet.engines.host_gate import PASS
        from lilbee.providers.fleet.host_caps import collect
        from tests.conformance.fake_adapter import BundledFakeAdapter

        class _MlxEngine(BundledFakeAdapter):
            name = "mlx"
            formats = frozenset({"mlx"})

            def host_gate(self, host):
                return PASS

        monkeypatch.setitem(choice.ADAPTERS, EngineName.MLX, _MlxEngine())
        monkeypatch.setattr(
            runnable,
            "session_host",
            lambda: collect(system="Darwin", machine="arm64", cpu_info={}, nvidia=None),
        )
        fetched = []

        def _download(entry, engine, **_kw):
            fetched.append((entry.hf_repo, entry.format))
            return tmp_path / "unused"

        with (
            mock.patch("lilbee.catalog.download_model", _download),
            mock.patch("lilbee.server.handlers.models.ensure_vision_projector", return_value=None),
        ):
            resp = client.post(
                "/api/models/pull", json={"model": "acme/two#mlx", "source": "native"}
            )
        events = parse_sse_events(resp.content)
        assert resp.status_code == 200
        assert [e for e in events if e[0] == "error"] == []
        assert fetched == [("acme/two", ModelFormat.MLX)]


class TestModelsShowRoute:
    @mock.patch(
        "lilbee.server.handlers.models_show",
        new_callable=AsyncMock,
        return_value={"parameters": "temp 0.7"},
    )
    def test_returns_json(self, mock_show, client):
        resp = client.post("/api/models/show", json={"model": "test"})
        assert resp.status_code == 200
        assert resp.json()["parameters"] == "temp 0.7"

    @pytest.mark.parametrize(
        ("body", "part"), [({}, None), ({"description_part": 2}, 2)], ids=["none", "second"]
    )
    @mock.patch("lilbee.server.handlers.models_show", new_callable=AsyncMock, return_value={})
    def test_passes_the_description_part_on(self, mock_show, client, body, part):
        resp = client.post("/api/models/show", json={"model": "test", **body})
        assert resp.status_code == 200
        mock_show.assert_awaited_once_with(model="test", description_part=part)


class TestModelsDeleteRoute:
    @mock.patch(
        "lilbee.server.handlers.models_delete",
        new_callable=AsyncMock,
        return_value={"deleted": True, "model": "test", "freed_gb": 0.0},
    )
    def test_returns_json(self, mock_del, client):
        resp = client.delete("/api/models/test")
        assert resp.status_code == 200
        assert resp.json()["deleted"] is True


class TestConfigRoute:
    @mock.patch(
        "lilbee.server.handlers.get_config",
        new_callable=AsyncMock,
        return_value={"chat_model": "qwen3:8b", "rag_system_prompt": "You are helpful."},
    )
    def test_returns_json(self, mock_cfg, client):
        resp = client.get("/api/config")
        assert resp.status_code == 200
        assert resp.json()["chat_model"] == "qwen3:8b"
        assert "rag_system_prompt" in resp.json()


class TestConfigSourcesRoute:
    def test_config_sources_route_covers_every_public_key(self, client):
        """The sources payload names every key GET /api/config answers, and no other."""
        config_keys = set(client.get("/api/config").json())
        resp = client.get("/api/config/sources")
        assert resp.status_code == 200
        sources = resp.json()["sources"]
        assert config_keys
        assert set(sources) == config_keys

    def test_each_key_carries_the_layer_that_supplies_it(self, client, isolated_env, monkeypatch):
        """Env beats config.toml on top_k; chunk_size, named only in config.toml, stays user."""
        from lilbee.core import settings

        settings.update_values(isolated_env, {"top_k": 7, "chunk_size": 900})
        monkeypatch.setenv("LILBEE_TOP_K", "9")
        monkeypatch.setenv("LILBEE_TEMPERATURE", "")
        sources = client.get("/api/config/sources").json()["sources"]
        assert sources["top_k"] == "env"
        assert sources["chunk_size"] == "user"
        assert sources["temperature"] == "built_in"
        assert sources["num_ctx"] == "auto"

    def test_get_config_shape_has_no_source_key(self, client, isolated_env):
        """GET /api/config stays a flat key-to-value map beside the new route."""
        from lilbee.core import settings

        settings.update_values(isolated_env, {"top_k": 7})
        cfg.top_k = 7
        data = client.get("/api/config").json()
        assert "sources" not in data
        assert "source" not in data
        assert data["top_k"] == 7


class TestConfigDefaultsRoute:
    def test_returns_writable_defaults(self, client):
        from lilbee.core.config import DEFAULT_CRAWL_EXCLUDE_PATTERNS

        resp = client.get("/api/config/defaults")
        assert resp.status_code == 200
        data = resp.json()
        # Scalar defaults present.
        assert data["chunk_size"] == 512
        assert data["top_k"] == 12
        # Nullable defaults come through as null.
        assert data["crawl_max_depth"] is None
        assert data["crawl_max_pages"] is None
        # default_factory fields come through as their evaluated list.
        assert data["crawl_exclude_patterns"] == list(DEFAULT_CRAWL_EXCLUDE_PATTERNS)
        # Model role defaults surface so UI reset affordances can restore
        # them via PUT /api/models/<role>, even though the fields are
        # non-writable on PATCH /api/config. The default is unconfigured.
        assert data["chat_model"] == ""
        # Wiki cfg fields are writable and appear with their declared defaults.
        assert data["wiki_prune_raw"] is False
        assert data["wiki_embedding_faithfulness_threshold"] == 0.5


class TestConfigSchemaRoute:
    @staticmethod
    def _by_key(client):
        resp = client.get("/api/config/schema")
        assert resp.status_code == 200
        entries = resp.json()["fields"]
        assert entries
        return {entry["key"]: entry for entry in entries}

    def test_covers_every_field_the_settings_boundary_lists(self, client):
        """The payload's key set is the boundary's own, so a new field cannot be omitted."""
        from lilbee.app.settings import list_settings

        assert set(self._by_key(client)) == {info.key for info in list_settings()}

    def test_choices_are_the_whole_value_set_the_validator_enforces(self, client):
        """The served set equals the accepted set, so a trimmed list fails."""
        import pydantic

        from lilbee.core.config import Config
        from lilbee.core.config.enums import FtsLanguage

        served = self._by_key(client)["fts_language"]["choices"]
        assert served == [member.value for member in FtsLanguage]
        for language in served:
            assert Config(fts_language=language).fts_language == language
        rejected = "Klingon"
        assert rejected not in served
        with pytest.raises(pydantic.ValidationError):
            Config(fts_language=rejected)

    def test_no_entry_reports_a_python_class_as_its_type(self, client):
        """``type`` is the wire type, so a client can switch on it."""
        wire_types = {"bool", "int", "float", "str", "list", "dict", "null"}
        served = {
            part for entry in self._by_key(client).values() for part in entry["type"].split("|")
        }
        assert served <= wire_types
        assert self._by_key(client)["reranker_type"]["type"] == "str"

    def test_help_falls_back_to_the_field_description(self, client):
        """A setting with no settings-map entry still carries its own prose."""
        from lilbee.core.config import Config

        entries = self._by_key(client)
        assert not [key for key, entry in entries.items() if not entry["help"]]
        for key in ("embed_batch_sequences", "ingest_max_inflight"):
            assert entries[key]["help"] == Config.model_fields[key].description

    def test_choices_of_an_enum_typed_field_are_the_enums_values(self, client):
        """An enum-typed setting is served with the enum's own values."""
        from lilbee.core.config.enums import RerankerType

        entry = self._by_key(client)["reranker_type"]
        assert entry["choices"] == [member.value for member in RerankerType]

    def test_flags_match_the_write_and_reindex_boundaries(self, client):
        """``writable`` and ``reindex_required`` are read off config_meta, not restated."""
        from lilbee.config_meta import REINDEX_FIELDS, WRITABLE_CONFIG_FIELDS

        entries = self._by_key(client)
        # A person sets these two at the computer that runs lilbee.
        host_only = {"llama_server_path", "crawl_browser_extra_args"}
        assert host_only <= set(entries) & set(WRITABLE_CONFIG_FIELDS)
        assert {key for key, entry in entries.items() if entry["writable"]} == {
            key for key in entries if key in WRITABLE_CONFIG_FIELDS
        } - host_only
        assert {key for key, entry in entries.items() if entry["reindex_required"]} == {
            key for key in entries if key in REINDEX_FIELDS
        }
        # The model role slots are the fields PATCH /api/config refuses.
        assert entries["chat_model"]["writable"] is False
        assert entries["fts_language"]["reindex_required"] is True

    def test_carries_the_help_text_and_group_the_settings_map_defines(self, client):
        from lilbee.app.settings_map import SETTINGS_MAP

        entry = self._by_key(client)["fts_language"]
        assert entry["help"] == SETTINGS_MAP["fts_language"].help_text
        assert entry["group"] == SETTINGS_MAP["fts_language"].group.value
        assert entry["type"] == "str"
        assert entry["nullable"] is False

    def test_advanced_flag_matches_the_settings_map(self, client):
        """``advanced`` is read off SETTINGS_MAP, not restated per field."""
        from lilbee.app.settings_map import SETTINGS_MAP

        entries = self._by_key(client)
        assert entries["reranker_type"]["advanced"] is True
        assert entries["top_k"]["advanced"] is False
        assert {key for key, entry in entries.items() if entry["advanced"]} == {
            key for key, defn in SETTINGS_MAP.items() if defn.advanced
        }


# Each setting that takes its default when refused: a valid write, a refused one, the default.
_DEFAULT_WHEN_REFUSED_WRITES = [
    ("flash_attention", True, "enabled", None),
    ("n_gpu_layers", 12, "all", None),
    ("gpu_devices", "0,1", "cpu", None),
    ("semantic_chunking", True, "maybe", False),
]


class TestConfigUpdateRoute:
    @mock.patch(
        "lilbee.server.handlers.update_config",
        new_callable=AsyncMock,
        return_value={"updated": ["temperature"], "reindex_required": False},
    )
    def test_returns_json(self, mock_update, client):
        resp = client.patch("/api/config", json={"temperature": 0.7})
        assert resp.status_code == 200
        assert resp.json()["updated"] == ["temperature"]

    @mock.patch(
        "lilbee.server.handlers.update_config",
        new_callable=AsyncMock,
        side_effect=ValueError("Unknown or read-only config field: bogus"),
    )
    def test_unknown_field_returns_error(self, mock_update, client):
        resp = client.patch("/api/config", json={"bogus": 1})
        assert resp.status_code == 400

    def test_pydantic_validation_error_returns_400(self, client):
        from pydantic import ValidationError

        @mock.patch(
            "lilbee.server.handlers.update_config",
            new_callable=AsyncMock,
            side_effect=ValidationError.from_exception_data(
                "Config",
                [
                    {
                        "type": "int_parsing",
                        "loc": ("chunk_size",),
                        "msg": "Input should be a valid integer",
                        "input": "not_a_number",
                    }
                ],
            ),
        )
        def _inner(mock_update):
            resp = client.patch("/api/config", json={"chunk_size": "not_a_number"})
            assert resp.status_code == 400

        _inner()

    def test_crawl_exclude_patterns_rejects_invalid_regex(self, client):
        # crawlberg refuses a pattern its regex rules cannot compile; the PATCH answers 400
        # rather than crashing the next crawl with an opaque error.
        stub = StubCrawlberg(refuse=refusing_patterns("[wp-a]"))
        with stub.installed():
            resp = client.patch("/api/config", json={"crawl_exclude_patterns": ["[wp-a]"]})
        assert resp.status_code == 400
        body = resp.text
        assert "crawl_exclude_patterns" in body or "regex" in body or "[0]" in body

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_a_blank_optional_number_clears_the_setting(self, client, blank):
        """PATCH hands the blank to Config, which reads it as unset and not as a number."""
        cfg.temperature = 0.7
        cfg.seed = 5
        resp = client.patch("/api/config", json={"temperature": blank, "seed": blank})
        assert resp.status_code == 200
        assert set(resp.json()["updated"]) == {"temperature", "seed"}
        assert cfg.temperature == Config.model_fields["temperature"].default
        assert cfg.seed is None

    @pytest.mark.parametrize(("key", "good", "bad", "default"), _DEFAULT_WHEN_REFUSED_WRITES)
    def test_a_refused_value_of_a_named_exception_is_a_400_and_keeps_the_stored_one(
        self, client, key, good, bad, default
    ):
        """The losing field: the valid value written first is still there after the refusal."""
        assert client.patch("/api/config", json={key: good}).status_code == 200
        assert getattr(cfg, key) != default
        resp = client.patch("/api/config", json={key: bad})
        assert resp.status_code == 400
        assert f"{key} = {bad!r} {_refusals(Config, {key: bad})[key]}" in resp.json()["detail"]
        assert getattr(cfg, key) == good

    def test_the_named_exceptions_are_every_setting_a_load_gives_its_default(self, client):
        """The twin: a refused value of any other setting is a 400 and changes nothing."""
        assert {key for key, *_ in _DEFAULT_WHEN_REFUSED_WRITES} == _TAKES_DEFAULT_WHEN_REFUSED
        before = cfg.top_k
        resp = client.patch("/api/config", json={"top_k": "many"})
        assert (resp.status_code, cfg.top_k) == (400, before)

    @pytest.mark.parametrize("flag", ["--lang=fr", "--headless=new"])
    def test_every_browser_launch_flag_is_refused(self, client, flag):
        before = list(cfg.crawl_browser_extra_args)
        resp = client.patch("/api/config", json={"crawl_browser_extra_args": [flag]})
        assert (resp.status_code, cfg.crawl_browser_extra_args) == (400, before)
        assert "'crawl_browser_extra_args' cannot be changed from here" in resp.json()["detail"]

    def test_crawl_user_agent_is_stored(self, client):
        resp = client.patch("/api/config", json={"crawl_user_agent": "Probe/1.0"})
        assert resp.status_code == 200
        assert resp.json()["updated"] == ["crawl_user_agent"]
        assert cfg.crawl_user_agent == "Probe/1.0"

    def test_crawl_respect_robots_txt_is_stored(self, client):
        cfg.crawl_respect_robots_txt = True
        resp = client.patch("/api/config", json={"crawl_respect_robots_txt": False})
        assert resp.status_code == 200
        assert resp.json()["updated"] == ["crawl_respect_robots_txt"]
        assert cfg.crawl_respect_robots_txt is False

    def test_crawl_browser_extra_wait_ms_is_stored(self, client):
        cfg.crawl_browser_extra_wait_ms = 1000
        resp = client.patch("/api/config", json={"crawl_browser_extra_wait_ms": 0})
        assert resp.status_code == 200
        assert resp.json()["updated"] == ["crawl_browser_extra_wait_ms"]
        assert cfg.crawl_browser_extra_wait_ms == 0

    def test_a_negative_crawl_browser_extra_wait_ms_is_refused(self, client):
        cfg.crawl_browser_extra_wait_ms = 1000
        resp = client.patch("/api/config", json={"crawl_browser_extra_wait_ms": -1})
        assert (resp.status_code, cfg.crawl_browser_extra_wait_ms) == (400, 1000)
        assert "crawl_browser_extra_wait_ms" in resp.text

    def test_a_crawl_browser_extra_wait_ms_the_engine_cannot_hold_is_refused(self, client):
        cfg.crawl_browser_extra_wait_ms = 1000
        resp = client.patch("/api/config", json={"crawl_browser_extra_wait_ms": 2**64})
        assert (resp.status_code, cfg.crawl_browser_extra_wait_ms) == (400, 1000)
        assert "crawl_browser_extra_wait_ms" in resp.text

    def test_a_crawl_max_pages_the_engine_cannot_hold_is_refused(self, client):
        cfg.crawl_max_pages = None
        resp = client.patch("/api/config", json={"crawl_max_pages": 2**64})
        assert (resp.status_code, cfg.crawl_max_pages) == (400, None)
        assert "crawl_max_pages" in resp.text

    @pytest.mark.parametrize("name", ["crawl_max_depth", "crawl_max_pages"])
    @pytest.mark.parametrize("value", [-1, -5])
    def test_a_negative_crawl_limit_is_refused(self, client, name, value):
        setattr(cfg, name, None)
        resp = client.patch("/api/config", json={name: value})
        assert (resp.status_code, getattr(cfg, name)) == (400, None)
        assert name in resp.text

    @pytest.mark.parametrize(("name", "lowest"), [("crawl_max_depth", 0), ("crawl_max_pages", 1)])
    def test_the_lowest_crawl_limit_is_accepted(self, client, name, lowest):
        setattr(cfg, name, None)
        assert client.patch("/api/config", json={name: lowest}).status_code == 200
        assert getattr(cfg, name) == lowest

    def test_crawl_user_agent_with_a_control_character_is_refused(self, client):
        before = cfg.crawl_user_agent
        resp = client.patch("/api/config", json={"crawl_user_agent": "Probe\n1.0"})
        assert (resp.status_code, cfg.crawl_user_agent) == (400, before)
        assert "crawl_user_agent" in resp.text

    @pytest.mark.parametrize("name", ["ollama_base_url", "lm_studio_base_url"])
    @pytest.mark.parametrize(
        "address", ["http://ollama:abc", "http://localhost:11434 x", "http://[::1", "http://xn--:1"]
    )
    def test_a_local_server_address_httpx_cannot_parse_is_refused(self, client, name, address):
        before = getattr(cfg, name)
        resp = client.patch("/api/config", json={name: address})
        assert (resp.status_code, getattr(cfg, name)) == (400, before)
        assert name in resp.text
        assert "http://localhost" in resp.text

    @pytest.mark.parametrize("name", ["ollama_base_url", "lm_studio_base_url"])
    def test_a_refused_local_server_address_keeps_its_credentials_out_of_the_reply(
        self, client, name
    ):
        resp = client.patch("/api/config", json={name: "http://user:s3cret@ollama:abc"})
        assert resp.status_code == 400
        assert "s3cret" not in resp.text
        assert resp.text.count(name) == 1

    def test_a_local_server_address_with_a_port_is_accepted(self, client):
        resp = client.patch("/api/config", json={"ollama_base_url": "http://my-host:9000"})
        assert (resp.status_code, cfg.ollama_base_url) == (200, "http://my-host:9000")

    def test_a_list_setting_stores_every_item(self, client):
        resp = client.patch("/api/config", json={"crawl_exclude_patterns": ["/tag/", "/page/"]})
        assert resp.status_code == 200
        assert resp.json()["updated"] == ["crawl_exclude_patterns"]
        assert cfg.crawl_exclude_patterns == ["/tag/", "/page/"]

    def test_crawl_exclude_patterns_accepts_valid_regex(self, client):
        resp = client.patch(
            "/api/config", json={"crawl_exclude_patterns": [r"/page/\d+/?$", r"/tag/"]}
        )
        assert resp.status_code == 200
        assert "crawl_exclude_patterns" in resp.json()["updated"]

    @mock.patch(
        "lilbee.server.handlers.update_config",
        new_callable=AsyncMock,
        side_effect=PermissionError(13, "The process cannot access the file"),
    )
    def test_an_unwritable_config_file_returns_503_naming_the_file(self, mock_update, client):
        """A held config.toml is transient, so the client gets a cause it can act on."""
        resp = client.patch("/api/config", json={"documents_dir": "/vault"})
        assert resp.status_code == 503
        detail = resp.json()["detail"]
        assert "config.toml" in detail
        assert "Permission denied" in detail

    def test_a_config_toml_held_open_rolls_back_and_answers_503(self, client, monkeypatch):
        """The rename fails, cfg rolls back, and the route answers 503 with the cause."""

        def refuse(_src, _dst):
            raise PermissionError(13, "The process cannot access the file")

        monkeypatch.setattr(os, "replace", refuse)

        resp = client.patch("/api/config", json={"temperature": 0.42})

        assert resp.status_code == 503
        detail = resp.json()["detail"]
        assert "Could not write config.toml" in detail
        assert "Close the program that holds config.toml open" in detail
        assert cfg.temperature != 0.42

    def test_a_read_only_config_toml_answers_503_naming_the_file(self, client, isolated_env):
        from lilbee.core import settings

        settings.update_values(isolated_env, {"top_k": 7})
        path = isolated_env / "config.toml"
        path.chmod(0o444)
        try:
            resp = client.patch("/api/config", json={"temperature": 0.42})
        finally:
            path.chmod(0o644)

        assert resp.status_code == 503
        detail = resp.json()["detail"]
        assert detail == "config.toml is read-only; make it writable and try again."
        assert detail.count("config.toml") == 1
        assert settings.load(isolated_env) == {"top_k": 7}

    def test_a_disk_error_names_no_program_to_close(self):

        from lilbee.app.settings import config_write_failure_message

        detail = config_write_failure_message(OSError(28, "No space left on device"))

        assert detail == "Could not write config.toml: [Errno 28] No space left on device."

    def test_path_settings_persist_as_strings(self, client, isolated_env):
        """documents_dir and vault_base are Path fields; save() must not hand tomli_w a Path."""
        from lilbee.core import settings

        vault = isolated_env / "vault"
        resp = client.patch(
            "/api/config",
            json={"documents_dir": str(vault / "lilbee"), "vault_base": str(vault)},
        )
        assert resp.status_code == 200
        assert set(resp.json()["updated"]) >= {"documents_dir", "vault_base"}
        saved = settings.load(isolated_env)
        assert saved["documents_dir"] == str(vault / "lilbee")
        assert saved["vault_base"] == str(vault)


class TestConfigResetRoute:
    def test_removes_the_user_value_and_answers_the_reset_keys(self, client, isolated_env):
        from lilbee.core import settings

        settings.update_values(isolated_env, {"top_k": 7, "chunk_size": 900})
        cfg.top_k = 7
        resp = client.post("/api/config/reset", json={"keys": ["top_k"]})
        assert resp.status_code == 200
        assert resp.json() == {"updated": ["top_k"], "reindex_required": False, "warnings": []}
        assert settings.load(isolated_env) == {"chunk_size": 900}
        assert cfg.top_k == 12

    def test_resolves_to_the_env_value_when_one_is_set(self, client, isolated_env, monkeypatch):
        from lilbee.core import settings

        settings.update_values(isolated_env, {"top_k": 7})
        monkeypatch.setenv("LILBEE_TOP_K", "9")
        resp = client.post("/api/config/reset", json={"keys": ["top_k"]})
        assert resp.status_code == 200
        assert cfg.top_k == 9
        assert "top_k" not in settings.load(isolated_env)

    def test_duplicate_keys_reset_the_key_once(self, client, isolated_env):
        from lilbee.core import settings

        settings.update_values(isolated_env, {"top_k": 7, "seed": 3})
        cfg.top_k = 7
        resp = client.post("/api/config/reset", json={"keys": ["top_k", "top_k"]})
        assert resp.status_code == 200
        assert resp.json() == {"updated": ["top_k"], "reindex_required": False, "warnings": []}
        assert settings.load(isolated_env) == {"seed": 3}
        assert cfg.top_k == 12

    def test_a_reset_answers_the_config_update_shape_with_no_warnings(self, client, isolated_env):
        (isolated_env / "config.toml").write_text(
            "ocr = 'all'\n[profile.values]\nocr = 'off'\n", encoding="utf-8"
        )
        cfg.ocr = OcrMode.ALL
        cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
        resp = client.post("/api/config/reset", json={"keys": ["ocr"]})
        assert resp.status_code == 200
        assert resp.json()["warnings"] == []
        assert cfg.ocr is OcrMode.OFF

    def test_resolves_to_the_profile_value(self, client, isolated_env):
        from lilbee.core import settings

        (isolated_env / "config.toml").write_text(
            "top_k = 99\nseed = 3\n[profile.values]\ntop_k = 7\n", encoding="utf-8"
        )
        cfg.top_k = 99
        resp = client.post("/api/config/reset", json={"keys": ["top_k"]})
        assert resp.status_code == 200
        assert cfg.top_k == 7
        assert settings.load(isolated_env) == {"seed": 3, "profile": {"values": {"top_k": 7}}}

    def test_an_invalid_profile_value_answers_400_and_changes_nothing(self, client, isolated_env):
        from lilbee.core import settings

        (isolated_env / "config.toml").write_text(
            "max_distance = 0.3\n[profile.values]\nmax_distance = -5.0\n", encoding="utf-8"
        )
        cfg.max_distance = 0.3
        resp = client.post("/api/config/reset", json={"keys": ["max_distance"]})
        assert resp.status_code == 400
        assert "Cannot reset 'max_distance': its profile value -5.0 is invalid" in resp.text
        assert cfg.max_distance == 0.3
        assert settings.load(isolated_env)["max_distance"] == 0.3

    def test_documents_dir_answers_400_without_naming_an_mcp_tool(self, client, isolated_env):
        resp = client.post("/api/config/reset", json={"keys": ["documents_dir"]})
        assert resp.status_code == 400
        assert "'documents_dir' has no default to reset to; set a folder path" in resp.text
        assert "settings_set" not in resp.text

    def test_an_unknown_key_answers_400_naming_it(self, client, isolated_env):
        resp = client.post("/api/config/reset", json={"keys": ["bogus"]})
        assert resp.status_code == 400
        assert "Unknown or read-only setting: bogus" in resp.text

    def test_a_model_role_answers_400_and_changes_nothing(self, client, isolated_env):
        from lilbee.core import settings

        settings.update_values(isolated_env, {"chat_model": "acme/a-GGUF/a.gguf"})
        resp = client.post("/api/config/reset", json={"keys": ["chat_model"]})
        assert resp.status_code == 400
        assert "dedicated model route" in resp.text
        assert settings.load(isolated_env) == {"chat_model": "acme/a-GGUF/a.gguf"}

    def test_a_provider_switch_answers_400(self, client, isolated_env):
        resp = client.post("/api/config/reset", json={"keys": ["llm_provider"]})
        assert resp.status_code == 400
        assert "Resetting the model provider is unavailable on the HTTP server" in resp.text

    def test_a_body_without_keys_answers_400(self, client, isolated_env):
        resp = client.post("/api/config/reset", json={"top_k": 1})
        assert resp.status_code == 400

    def test_a_config_toml_held_open_answers_503(self, client, isolated_env, monkeypatch):
        from lilbee.core import settings

        settings.update_values(isolated_env, {"top_k": 7})
        cfg.top_k = 7

        def refuse(_src, _dst):
            raise PermissionError(13, "The process cannot access the file")

        monkeypatch.setattr(os, "replace", refuse)
        resp = client.post("/api/config/reset", json={"keys": ["top_k"]})
        assert resp.status_code == 503
        assert "Close the program that holds config.toml open" in resp.json()["detail"]
        assert cfg.top_k == 7


class TestModelsSetEmbeddingRoute:
    @mock.patch(
        "lilbee.server.handlers.set_embedding_model",
        new_callable=AsyncMock,
        return_value={"model": "nomic-embed-text:latest"},
    )
    def test_returns_model(self, mock_set, client):
        resp = client.put("/api/models/embedding", json={"model": "nomic-embed-text:latest"})
        assert resp.status_code == 200
        assert resp.json()["model"] == "nomic-embed-text:latest"


class TestDocumentsListRoute:
    @mock.patch(
        "lilbee.server.handlers.list_documents",
        new_callable=AsyncMock,
        return_value={"documents": [], "total": 0},
    )
    def test_returns_json(self, mock_list, client):
        resp = client.get("/api/documents")
        assert resp.status_code == 200
        assert resp.json()["total"] == 0


class TestDocumentsRemoveRoute:
    @mock.patch(
        "lilbee.server.handlers.delete_documents",
        new_callable=AsyncMock,
        return_value={"removed": ["a.md"], "not_found": []},
    )
    def test_returns_json(self, mock_remove, client):
        resp = client.post("/api/documents/remove", json={"names": ["a.md"]})
        assert resp.status_code == 200
        assert resp.json()["removed"] == ["a.md"]

    def test_a_library_that_cannot_lock_files_is_a_conflict(self, client):
        from lilbee.runtime.lock import LockingUnsupportedError

        refused = "The library is on a filesystem that does not support file locking."
        with mock.patch(
            "lilbee.app.ingest.remove_documents_durably",
            side_effect=for_client(
                LockingUnsupportedError("The disk of /data has no locks."), refused
            ),
        ):
            resp = client.post("/api/documents/remove", json={"names": ["a.md"]})

        assert resp.status_code == 409
        assert resp.json()["detail"] == refused

    def test_a_refusal_without_a_client_text_does_not_show_its_own(self, client, caplog):
        from lilbee.runtime.lock import LibraryUnlockableError

        with mock.patch(
            "lilbee.app.ingest.remove_documents_durably",
            side_effect=LibraryUnlockableError("Cannot read /data/lancedb/a.lance"),
        ):
            resp = client.post("/api/documents/remove", json={"names": ["a.md"]})

        assert resp.status_code == 409
        assert "/data" not in resp.text
        assert resp.json()["detail"] == UNEXPECTED_FAILURE_MESSAGE
        assert "/data/lancedb/a.lance" in caplog.text


INLINE_SSE_ROUTES = {("post", "/v1/chat/completions"), ("post", "/v1/messages")}
JSON_SPEC_SSE_ROUTES = {("post", "/api/profiles/discard"), ("post", "/api/profiles/{name}/apply")}


def _stream_routes(app: Litestar) -> dict[tuple[str, str], str]:
    """The decorator media type of each (method, openapi path) whose handler holds a ``Stream``."""
    found = {}
    for route in app.routes:
        # Litestar mixes HTTP, websocket and ASGI routes; only HTTP routes hold handlers
        if not isinstance(route, HTTPRoute):
            continue
        path = route.path.replace(":path}", "}").replace(":str}", "}")
        for handler in route.route_handlers:
            annotation = handler.parsed_fn_signature.return_type.annotation
            if annotation is Stream or Stream in get_args(annotation):
                for method in handler.http_methods:
                    found[(method.lower(), path)] = str(handler.media_type)
    return found


class TestOpenAPISchema:
    def test_streaming_routes_publish_the_sse_media_type(self, client):
        """Litestar reads the documented content type off the decorator, not off
        the returned Stream, so a missing media_type publishes these as JSON and
        no client can tell an SSE route from a body route. The routes are the ones
        whose handler return annotation holds a Stream, bare or in a union with a
        JSON response, so a new stream route joins the check. The OpenAI and
        Anthropic chat routes set the media type on the Stream they return and
        publish no SSE entry in the schema, so they are named and left out. The
        profile discard and apply routes declare their 200 as JSON for the
        non-stream arm, so only their decorator media type is checked."""
        schema = client.get("/schema/openapi.json").json()
        stream_routes = _stream_routes(client.app)
        for route in [
            ("post", "/api/analyze"),
            ("post", "/api/wiki/generate/{slug}"),
            ("post", "/api/wiki/build"),
            *INLINE_SSE_ROUTES,
            *JSON_SPEC_SSE_ROUTES,
        ]:
            assert route in stream_routes
        checked = {
            route: media_type
            for route, media_type in stream_routes.items()
            if route not in INLINE_SSE_ROUTES
        }
        assert {route for route, kind in checked.items() if kind != "text/event-stream"} == set()
        published_as_json = [
            (method, path)
            for method, path in checked
            if (method, path) not in JSON_SPEC_SSE_ROUTES
            and "text/event-stream"
            not in {
                media_type
                for response in schema["paths"][path][method]["responses"].values()
                for media_type in (response.get("content") or {})
            }
        ]
        assert published_as_json == []

    def test_greedy_path_params_publish_the_path_format(self, client):
        """OpenAPI writes ``{slug:path}`` as ``{slug}``, the same as a one-segment
        param, so a client cannot tell that ``/api/wiki/{slug}`` also matches
        ``/api/wiki/entities/foo``. Every greedy param says so with ``format: path``,
        and no other param does."""
        greedy = {
            (route.path.replace(":path}", "}").replace(":str}", "}"), name)
            for route in client.app.routes
            for name, param in route.path_parameters.items()
            if param.type is Path and not route.path.startswith("/schema")
        }
        assert greedy, "the app has no {name:path} routes to check"
        schema = client.get("/schema/openapi.json").json()
        marked = {
            (path, param["name"])
            for path, ops in schema["paths"].items()
            for op in ops.values()
            for param in op.get("parameters", [])
            if param["in"] == "path" and param["schema"].get("format") == "path"
        }
        assert marked == greedy

    def test_profile_routes_publish_their_error_statuses(self, client):
        """A client reads each profile route's errors from the schema: 404 for a
        missing name, 409 for a name clash, 413 for an upload over the cap, 400 for
        a refusal and 503 for an unreadable or unwritable file."""
        ok_503 = {"200", "401", "503"}
        refusal = {"200", "400", "401", "503"}
        named = {"200", "400", "401", "404", "503"}
        write = {"200", "400", "401", "409", "503"}
        named_write = {"200", "400", "401", "404", "409", "503"}
        upload = {"401", "413"}
        expected = {
            ("get", "/api/profiles"): ok_503,
            ("get", "/api/profiles/active"): ok_503,
            ("post", "/api/profiles"): write,
            ("post", "/api/profiles/discard"): refusal,
            ("post", "/api/profiles/new"): named_write,
            ("post", "/api/profiles/import"): write | upload,
            ("post", "/api/profiles/validate"): refusal | upload,
            ("get", "/api/profiles/{name}"): named,
            ("get", "/api/profiles/{name}/diff"): named,
            ("post", "/api/profiles/{name}/apply"): named,
            ("put", "/api/profiles/{name}"): named_write,
            ("post", "/api/profiles/{name}/duplicate"): named_write,
            ("patch", "/api/profiles/{name}"): named_write,
            ("delete", "/api/profiles/{name}"): named,
            ("get", "/api/profiles/{name}/export"): named,
        }
        paths = client.get("/schema/openapi.json").json()["paths"]
        published = {
            (method, path): set(operation["responses"])
            for path, operations in paths.items()
            if path.startswith("/api/profiles")
            for method, operation in operations.items()
        }
        assert published == expected

    def test_every_route_that_answers_401_publishes_it_and_the_bearer_scheme(self, client):
        """A route that answers 401 to a caller with no token lists the 401 and
        the bearer requirement in the schema, whoever checks the token."""
        import re

        from litestar.routes import HTTPRoute

        from lilbee.server.auth import BEARER_SCHEME, session_manager

        schema = client.get("/schema/openapi.json").json()
        assert schema["components"]["securitySchemes"][BEARER_SCHEME] == {
            "type": "http",
            "scheme": "bearer",
        }
        session_manager.token = "secret"
        answers_401, bare = set(), set()
        for route in client.app.routes:
            if not isinstance(route, HTTPRoute):
                continue
            path = re.sub(r"\{[^}]*\}", "1", route.path_format)
            for method in route.methods:
                if method == "OPTIONS" or route.path_format not in schema["paths"]:
                    continue
                operation = schema["paths"][route.path_format].get(method.lower())
                if operation is None or client.request(method, path).status_code != 401:
                    continue
                key = (method, route.path_format)
                answers_401.add(key)
                if "401" not in operation["responses"] or {BEARER_SCHEME: []} not in operation.get(
                    "security", []
                ):
                    bare.add(key)
        assert len(answers_401) > 90, "the walk found too few routes that answer 401"
        assert ("GET", "/v1/models") in answers_401
        assert bare == set()

    def test_export_publishes_the_octet_stream_media_type(self, client):
        """/api/export answers with a parquet or jsonl body. It set its media
        type on the returned Response only, so the schema promised JSON and a
        generated client would have parsed the bytes as text. The error arm
        stays JSON, which is what the exception handler is for."""
        responses = client.get("/schema/openapi.json").json()["paths"]["/api/export"]["get"][
            "responses"
        ]
        assert set(responses["200"]["content"]) == {"application/octet-stream"}
        assert set(responses["400"]["content"]) == {"application/json"}

    def test_analyze_stream_publishes_its_report_schema(self, client):
        """The done event carries the report, so the stream arm names it and the report's
        parts are registered components."""
        schema = client.get("/schema/openapi.json").json()
        ok = schema["paths"]["/api/analyze"]["post"]["responses"]["200"]
        assert ok["content"]["text/event-stream"]["schema"]["$ref"].endswith("/AnalyzeResponse")
        assert {"AnalyzeResponse", "AnalyzeRecommendationResponse"} <= set(
            schema["components"]["schemas"]
        )

    def test_session_markdown_publishes_the_markdown_media_type(self, client):
        """The export route answers with a markdown document, and the schema
        must say so; the validation and not-found arms stay JSON."""
        paths = client.get("/schema/openapi.json").json()["paths"]
        responses = paths["/api/sessions/{session_id}/markdown"]["get"]["responses"]
        assert set(responses["200"]["content"]) == {"text/markdown"}
        assert set(responses["400"]["content"]) == {"application/json"}
        assert set(responses["404"]["content"]) == {"application/json"}

    def test_session_markdown_documents_the_file_name_header(self, client):
        paths = client.get("/schema/openapi.json").json()["paths"]
        ok = paths["/api/sessions/{session_id}/markdown"]["get"]["responses"]["200"]
        assert set(ok["headers"]) == {"Content-Disposition"}

    def test_schema_serializes_to_json(self):
        """A ResponseSpec generates examples whatever create_examples says, and
        polyfactory fills them with live pydantic instances, which stdlib json
        cannot encode. The published asset is dumped that way rather than served
        through litestar's own encoder, so the dump is what has to hold."""
        from tools.gen_openapi import render_schema

        assert json.loads(render_schema())["info"]["title"] == "lilbee"

    def test_schema_endpoint_returns_json(self, client):
        resp = client.get("/schema/openapi.json")
        assert resp.status_code == 200
        schema = resp.json()
        assert schema["info"]["title"] == "lilbee"
        assert schema["info"]["description"] == "Local knowledge base REST API"
        assert "/api/health" in schema["paths"]
        assert "/api/ask" in schema["paths"]

    def test_dry_run_payload_stays_in_the_schema(self, client):
        """The build route's return annotation unions a Stream with a generic
        Response, which litestar does not unwrap, so the dry-run payload is
        declared on the decorator under its own 200. Without that the published
        schema shows an empty object and the model is not registered at all. The
        route is registered unconditionally, so this holds with the wiki
        disabled."""
        schema = client.get("/schema/openapi.json").json()
        responses = schema["paths"]["/api/wiki/build"]["post"]["responses"]
        content = responses["200"]["content"]
        assert "WikiBuildDryRunResult" in content["application/json"]["schema"]["$ref"]
        assert "WikiBuildDryRunResult" in schema["components"]["schemas"]
        assert set(responses["201"]["content"]) == {"text/event-stream"}

    def test_redoc_endpoint(self, client):
        resp = client.get("/schema/redoc")
        assert resp.status_code == 200
        assert b"redoc" in resp.content.lower()

    def test_swagger_endpoint(self, client):
        resp = client.get("/schema/swagger")
        assert resp.status_code == 200


@pytest.fixture()
def stub_services():
    """Give a server start a stub container, so its startup build cannot fail."""
    from lilbee.app.services import set_services
    from tests.conftest import make_mock_services

    set_services(make_mock_services())
    yield
    set_services(None)


@pytest.mark.usefixtures("stub_services")
class TestCors:
    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        return_value={"status": "ok", "version": "1.0.0"},
    )
    def test_configured_origin_allowed(self, mock_patched):
        from litestar.testing import TestClient

        cfg.cors_origins = ["app://custom.example"]
        from lilbee.server.app import create_app

        with TestClient(create_app()) as c:
            resp = c.options(
                "/api/health",
                headers={
                    "Origin": "app://custom.example",
                    "Access-Control-Request-Method": "GET",
                },
            )
        assert resp.headers.get("access-control-allow-origin") == "app://custom.example"

    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        return_value={"status": "ok", "version": "1.0.0"},
    )
    def test_multiple_origins_allowed(self, mock_patched):
        from litestar.testing import TestClient

        cfg.cors_origins = ["app://obsidian.md", "https://my-app.com"]
        from lilbee.server.app import create_app

        with TestClient(create_app()) as c:
            for origin in cfg.cors_origins:
                resp = c.options(
                    "/api/health",
                    headers={
                        "Origin": origin,
                        "Access-Control-Request-Method": "GET",
                    },
                )
                assert resp.headers.get("access-control-allow-origin") == origin

    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        return_value={"status": "ok", "version": "1.0.0"},
    )
    def test_localhost_origin_allowed(self, mock_patched):
        from litestar.testing import TestClient

        cfg.cors_origins = ["http://localhost:7433"]
        from lilbee.server.app import create_app

        with TestClient(create_app()) as c:
            resp = c.options(
                "/api/health",
                headers={
                    "Origin": "http://localhost:7433",
                    "Access-Control-Request-Method": "GET",
                },
            )
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:7433"

    @pytest.mark.parametrize("method", ["GET", "POST", "PUT", "DELETE", "PATCH"])
    def test_preflight_admits_each_method_the_clients_use(self, method):
        from lilbee.server.app import create_app

        cfg.cors_origins = ["app://custom.example"]
        with TestClient(create_app()) as c:
            resp = c.options(
                "/api/health",
                headers={
                    "Origin": "app://custom.example",
                    "Access-Control-Request-Method": method,
                },
            )
        assert resp.status_code == 204
        assert resp.headers["access-control-allow-origin"] == "app://custom.example"

    def test_preflight_lists_exactly_the_allowed_methods(self):
        from lilbee.server.app import create_app

        cfg.cors_origins = ["app://custom.example"]
        with TestClient(create_app()) as c:
            resp = c.options(
                "/api/health",
                headers={
                    "Origin": "app://custom.example",
                    "Access-Control-Request-Method": "PUT",
                },
            )
        listed = {m.strip() for m in resp.headers["access-control-allow-methods"].split(",")}
        assert listed == {"GET", "POST", "PUT", "DELETE", "PATCH"}

    def test_preflight_refuses_a_method_outside_the_list(self):
        from lilbee.server.app import create_app

        cfg.cors_origins = ["app://custom.example"]
        with TestClient(create_app()) as c:
            resp = c.options(
                "/api/health",
                headers={
                    "Origin": "app://custom.example",
                    "Access-Control-Request-Method": "TRACE",
                },
            )
        assert resp.status_code == 400


class TestRequestBodyLimit:
    """The app caps a request body at 10 MiB; a body past the cap is refused before the handler."""

    _LIMIT = 10 * 1024 * 1024

    @staticmethod
    def _ask_body(size: int) -> bytes:
        """A JSON body for /api/ask of exactly *size* bytes."""
        frame = b'{"question": ""}'
        return b'{"question": "' + b"a" * (size - len(frame)) + b'"}'

    @mock.patch(
        "lilbee.server.handlers.ask",
        new_callable=AsyncMock,
        return_value={"answer": "42", "sources": []},
    )
    def test_a_body_at_the_limit_is_accepted(self, mock_ask, client):
        body = self._ask_body(self._LIMIT)
        assert len(body) == self._LIMIT
        resp = client.post("/api/ask", content=body, headers={"Content-Type": "application/json"})
        assert resp.status_code == 200
        mock_ask.assert_awaited_once()

    @mock.patch(
        "lilbee.server.handlers.ask",
        new_callable=AsyncMock,
        return_value={"answer": "42", "sources": []},
    )
    def test_a_body_one_byte_over_the_limit_is_refused(self, mock_ask, client):
        body = self._ask_body(self._LIMIT + 1)
        resp = client.post("/api/ask", content=body, headers={"Content-Type": "application/json"})
        assert resp.status_code == 413
        mock_ask.assert_not_awaited()


@pytest.mark.usefixtures("stub_services")
class TestCorsDefaultRegex:
    """Default cors_origin_regex should allow Obsidian (desktop + mobile) and any
    localhost origin out of the box, without any config or env var."""

    @staticmethod
    def _preflight(origin: str) -> str | None:
        from lilbee.server.app import create_app

        with TestClient(create_app()) as c:
            resp = c.options(
                "/api/health",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "GET",
                },
            )
        return resp.headers.get("access-control-allow-origin")

    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        return_value={"status": "ok", "version": "1.0.0"},
    )
    def test_allows_obsidian_desktop(self, mock_patched):
        assert self._preflight("app://obsidian.md") == "app://obsidian.md"

    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        return_value={"status": "ok", "version": "1.0.0"},
    )
    def test_allows_obsidian_mobile_capacitor(self, mock_patched):
        assert self._preflight("capacitor://localhost") == "capacitor://localhost"

    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        return_value={"status": "ok", "version": "1.0.0"},
    )
    def test_allows_http_localhost_any_port(self, mock_patched):
        assert self._preflight("http://localhost:3000") == "http://localhost:3000"
        assert self._preflight("http://localhost:8080") == "http://localhost:8080"
        assert self._preflight("https://localhost:8443") == "https://localhost:8443"

    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        return_value={"status": "ok", "version": "1.0.0"},
    )
    def test_allows_loopback_ipv4(self, mock_patched):
        assert self._preflight("http://127.0.0.1:7433") == "http://127.0.0.1:7433"

    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        return_value={"status": "ok", "version": "1.0.0"},
    )
    def test_allows_loopback_ipv6(self, mock_patched):
        assert self._preflight("http://[::1]:7433") == "http://[::1]:7433"

    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        return_value={"status": "ok", "version": "1.0.0"},
    )
    def test_rejects_random_remote(self, mock_patched):
        assert self._preflight("https://evil.example.com") is None
        assert self._preflight("app://some-other-app.md") is None

    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        return_value={"status": "ok", "version": "1.0.0"},
    )
    def test_regex_and_explicit_list_combine(self, mock_patched):
        # User adds an explicit remote origin; default regex is untouched.
        cfg.cors_origins = ["https://my-remote-app.example"]
        assert self._preflight("https://my-remote-app.example") == "https://my-remote-app.example"
        # Default regex still applies on top.
        assert self._preflight("app://obsidian.md") == "app://obsidian.md"

    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        return_value={"status": "ok", "version": "1.0.0"},
    )
    def test_match_nothing_regex_disables_default(self, mock_patched):
        # Documented opt-out: set regex to ^$ so only the explicit list is consulted.
        cfg.cors_origin_regex = "^$"
        cfg.cors_origins = ["https://only-this.example"]
        assert self._preflight("https://only-this.example") == "https://only-this.example"
        assert self._preflight("app://obsidian.md") is None
        assert self._preflight("http://localhost:3000") is None


class TestCrawlRoute:
    @mock.patch("lilbee.server.handlers.crawl_stream")
    def test_post_crawl_passes_the_login_to_the_crawl(self, mock_stream, client):
        from lilbee.crawler.models import CrawlLogin

        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        login = {"username": "alice", "password": "pw-4Rv", "cookie": "sid=3"}
        resp = client.post("/api/crawl", json={"url": "https://example.com", "login": login})
        assert resp.status_code == 200
        assert mock_stream.call_args.kwargs["login"] == CrawlLogin(**login)
        assert b"pw-4Rv" not in resp.content

    @mock.patch("lilbee.server.handlers.crawl_stream")
    def test_post_crawl_sends_the_stored_login_only_to_its_host(
        self, mock_stream, client, monkeypatch
    ):
        from lilbee.core.config import cfg
        from lilbee.crawler.models import CrawlLogin

        # The URL check resolves the host name; the second host does not resolve offline.
        monkeypatch.setattr("lilbee.crawler.require_valid_crawl_url", lambda url: None)
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        monkeypatch.setattr(cfg, "crawl_login_host", "example.com")
        monkeypatch.setattr(cfg, "crawl_cookie", "sid=stored")
        client.post("/api/crawl", json={"url": "https://example.com/a"})
        assert mock_stream.call_args.kwargs["login"] == CrawlLogin(cookie="sid=stored")
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        client.post("/api/crawl", json={"url": "https://other.example/a"})
        assert mock_stream.call_args.kwargs["login"] == CrawlLogin()

    @mock.patch("lilbee.server.handlers.crawl_stream")
    def test_post_crawl_refuses_a_bad_login_without_echoing_it(self, mock_stream, client):
        login = {"authorization": "Bearer t-7Hn", "username": "alice"}
        resp = client.post("/api/crawl", json={"url": "https://example.com", "login": login})
        assert resp.status_code == 400
        assert "not both" in resp.text
        assert "t-7Hn" not in resp.text
        mock_stream.assert_not_called()

    @mock.patch("lilbee.server.handlers.crawl_stream")
    def test_post_crawl_streams_sse(self, mock_stream, client):
        mock_stream.return_value = mock_async_gen(
            "event: crawl_start\ndata: {}\n\n",
            "event: done\ndata: {}\n\n",
        )
        resp = client.post("/api/crawl", json={"url": "https://example.com", "depth": 1})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        assert b"crawl_start" in resp.content

    @mock.patch(
        "lilbee.server.handlers.crawl_stream",
        side_effect=ValueError("URL must start with http:// or https://"),
    )
    def test_post_crawl_invalid_url(self, mock_stream, client):
        resp = client.post("/api/crawl", json={"url": "ftp://bad.com"})
        assert resp.status_code == 400

    @mock.patch(
        "lilbee.server.handlers.crawl_stream",
        side_effect=ValueError("URL must start with http:// or https://"),
    )
    def test_error_on_a_streaming_route_stays_json(self, mock_stream, client):
        """Litestar builds an error response with the handler's media type, so a
        streaming route would otherwise label a JSON error body as SSE."""
        resp = client.post("/api/crawl", json={"url": "ftp://bad.com"})
        assert resp.headers["content-type"].startswith("application/json")
        assert resp.json()["status_code"] == 400

    @mock.patch("lilbee.server.handlers.crawl_stream")
    def test_post_crawl_accepts_null_max_pages(self, mock_stream, client):
        """null max_pages / depth passes through as None (unbounded)."""
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        resp = client.post(
            "/api/crawl",
            json={"url": "https://example.com", "depth": None, "max_pages": None},
        )
        assert resp.status_code == 200
        kwargs = mock_stream.call_args.kwargs
        assert kwargs["depth"] is None
        assert kwargs["max_pages"] is None

    @mock.patch("lilbee.server.handlers.crawl_stream")
    def test_post_crawl_omitted_fields_default_to_none(self, mock_stream, client):
        """When depth/max_pages are omitted, the handler receives None (unbounded)."""
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        resp = client.post("/api/crawl", json={"url": "https://example.com"})
        assert resp.status_code == 200
        kwargs = mock_stream.call_args.kwargs
        assert kwargs["depth"] is None
        assert kwargs["max_pages"] is None
        # Omitted render_mode reaches the handler as None (resolves to config default).
        assert kwargs["render_mode"] is None

    @mock.patch("lilbee.server.handlers.crawl_stream")
    def test_post_crawl_forwards_render_mode(self, mock_stream, client):
        """An explicit render_mode in the body reaches the handler as the enum."""
        from lilbee.core.config.enums import CrawlRenderMode

        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        resp = client.post(
            "/api/crawl", json={"url": "https://example.com", "render_mode": "browser"}
        )
        assert resp.status_code == 200
        assert mock_stream.call_args.kwargs["render_mode"] is CrawlRenderMode.BROWSER

    @mock.patch("lilbee.server.handlers.crawl_stream")
    def test_post_crawl_forwards_include_subdomains(self, mock_stream, client):
        """include_subdomains in the body reaches the handler (CLI/TUI parity)."""
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        resp = client.post(
            "/api/crawl", json={"url": "https://example.com", "include_subdomains": True}
        )
        assert resp.status_code == 200
        assert mock_stream.call_args.kwargs["include_subdomains"] is True

    @mock.patch("lilbee.server.handlers.crawl_stream")
    def test_post_crawl_include_subdomains_defaults_false(self, mock_stream, client):
        """Omitted include_subdomains defaults to False (host-only scope)."""
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        resp = client.post("/api/crawl", json={"url": "https://example.com"})
        assert resp.status_code == 200
        assert mock_stream.call_args.kwargs["include_subdomains"] is False

    @mock.patch("lilbee.server.handlers.crawl_stream")
    def test_post_crawl_accepts_zero_max_pages_as_unlimited(self, mock_stream, client):
        """max_pages=0 is the explicit unlimited sentinel honored by TUI/crawler."""
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        resp = client.post("/api/crawl", json={"url": "https://example.com", "max_pages": 0})
        assert resp.status_code == 200
        assert mock_stream.call_args.kwargs["max_pages"] == 0

    def test_post_crawl_rejects_negative_max_pages(self, client):
        """A negative max_pages is still a validation error."""
        resp = client.post("/api/crawl", json={"url": "https://example.com", "max_pages": -1})
        assert resp.status_code == 400

    @pytest.mark.parametrize("body", [{"depth": -1}, {"depth": -5}, {"max_pages": -5}])
    def test_post_crawl_rejects_a_negative_depth_or_page_count_naming_it(self, client, body):
        resp = client.post("/api/crawl", json={"url": "https://example.com", **body})
        assert resp.status_code == 400
        assert next(iter(body)) in resp.text

    @mock.patch("lilbee.server.handlers.crawl_stream")
    def test_post_crawl_accepts_zero_depth(self, mock_stream, client):
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        body = {"url": "https://example.com", "depth": 0, "max_pages": 0}
        assert client.post("/api/crawl", json=body).status_code == 200

    @pytest.mark.parametrize(
        "body",
        [{"depth": 101}, {"depth": 2**64}, {"max_pages": 10_000_001}, {"max_pages": 2**64}],
    )
    def test_post_crawl_rejects_a_depth_or_page_count_the_engine_cannot_hold(self, client, body):
        resp = client.post("/api/crawl", json={"url": "https://example.com", **body})
        assert resp.status_code == 400
        assert next(iter(body)) in resp.text

    @mock.patch("lilbee.server.handlers.crawl_stream")
    def test_post_crawl_accepts_the_largest_depth_and_page_count(self, mock_stream, client):
        mock_stream.return_value = mock_async_gen("event: done\ndata: {}\n\n")
        body = {"url": "https://example.com", "depth": 100, "max_pages": 10_000_000}
        assert client.post("/api/crawl", json=body).status_code == 200


class TestSetupCrawlerRoutes:
    """bb-wq8g: GET /setup/crawler/status + POST /setup/crawler."""

    @mock.patch("lilbee.server.routes.setup.crawler_available", return_value=True)
    @mock.patch("lilbee.server.routes.setup.chromium_installed", return_value=True)
    def test_status_when_installed(self, _mock_chromium, _mock_pkg, client):
        resp = client.get("/setup/crawler/status")
        assert resp.status_code == 200
        body = resp.json()
        assert body["installed"] is True
        assert body["package_installed"] is True
        assert body["chromium_installed"] is True
        assert body["component"] == "chromium"
        assert "browsers_path" in body

    def test_status_reports_the_folder_the_resolver_names(self, tmp_path, monkeypatch, client):
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "chosen-browsers"))
        body = client.get("/setup/crawler/status").json()
        assert body["browsers_path"] == str(tmp_path / "chosen-browsers")

    def test_status_reports_the_expanded_folder_not_the_raw_variable(
        self, tmp_path, monkeypatch, client
    ):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "~/browsers")
        body = client.get("/setup/crawler/status").json()
        assert body["browsers_path"] == str(tmp_path / "browsers")

    @mock.patch("lilbee.server.routes.setup.chromium_installed", return_value=False)
    def test_status_when_missing(self, _mock, client):
        resp = client.get("/setup/crawler/status")
        assert resp.status_code == 200
        assert resp.json()["installed"] is False

    @mock.patch("lilbee.server.routes.setup.chromium_installed", return_value=True)
    def test_status_with_a_crawler_that_cannot_load(self, _mock_chromium, client, broken_crawlberg):
        body = client.get("/setup/crawler/status").json()
        assert body["package_installed"] is False
        assert body["installed"] is False

    def test_status_route_is_gated_by_the_middleware(self):
        """Reports whether Chromium is installed, which is host inventory."""
        from lilbee.server.auth import authenticates_itself
        from lilbee.server.routes.setup import setup_crawler_status_route

        assert not authenticates_itself(setup_crawler_status_route.fn)

    def test_post_setup_crawler_streams_setup_events(self, client):
        """Stub bootstrap_chromium to emit a setup_done event via on_progress."""
        from lilbee.runtime.progress import EventType, SetupDoneEvent, SetupStartEvent

        async def _fake_bootstrap(on_progress=None):
            if on_progress is not None:
                on_progress(EventType.SETUP_START, SetupStartEvent(component="chromium"))
                on_progress(
                    EventType.SETUP_DONE,
                    SetupDoneEvent(component="chromium", success=True, error=None),
                )

        with mock.patch("lilbee.server.routes.setup.bootstrap_chromium", new=_fake_bootstrap):
            resp = client.post("/setup/crawler")
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            assert b"event: setup_start" in resp.content
            assert b"event: setup_done" in resp.content

    def test_post_setup_crawler_emits_error_when_bootstrap_raises(self, client):
        """Non-zero-exit bootstrap routes through sse_error before done."""
        from lilbee.crawler import CrawlerBrowserError

        async def _fake_bootstrap(on_progress=None):
            raise for_client(CrawlerBrowserError("network unreachable"))

        with mock.patch("lilbee.server.routes.setup.bootstrap_chromium", new=_fake_bootstrap):
            resp = client.post("/setup/crawler")
            assert resp.status_code == 200
            assert b"event: error" in resp.content
            assert b"network unreachable" in resp.content


class TestCreateAppReexport:
    @mock.patch("lilbee.server.app.create_app")
    def test_lazy_import(self, mock_create):
        from lilbee.server import create_app

        create_app()
        mock_create.assert_called_once()


class TestLifespan:
    @mock.patch("lilbee.server.app.get_services")
    async def test_calls_get_services(self, mock_get_svc):
        mock_svc = mock.MagicMock()
        mock_get_svc.return_value = mock_svc
        from lilbee.server.app import _lifespan

        async with _lifespan(mock.MagicMock()):
            pass
        mock_get_svc.assert_called()
        mock_svc.embedder.validate_model.assert_called_once()

    @mock.patch("lilbee.server.app.get_services", side_effect=RuntimeError("no provider"))
    async def test_a_failed_build_ends_the_startup_and_logs_the_error(self, mock_get_svc, caplog):
        from lilbee.server.app import _lifespan, _server_loop
        from lilbee.server.auth import server_json_path

        with (
            caplog.at_level(logging.ERROR, logger="lilbee.server.app"),
            pytest.raises(RuntimeError, match="no provider"),
        ):
            async with _lifespan(mock.MagicMock()):
                pytest.fail("the server served after a failed services build")
        assert "The services build failed" in caplog.text
        assert "no provider" in caplog.text
        assert not server_json_path().exists()
        assert _server_loop.running() is None

    async def test_a_stop_during_the_build_ends_the_startup_without_a_build_error(self, caplog):
        from lilbee.app.services import ServicesStoppingError
        from lilbee.server.app import _lifespan

        with (
            mock.patch("lilbee.server.app.get_services", side_effect=ServicesStoppingError),
            caplog.at_level(logging.INFO, logger="lilbee.server.app"),
            pytest.raises(ServicesStoppingError),
        ):
            async with _lifespan(mock.MagicMock()):
                pytest.fail("the server served after a stop during its build")
        assert "A stop arrived during the services build" in caplog.text
        assert "The services build failed" not in caplog.text

    @mock.patch("lilbee.server.app.get_services")
    async def test_a_raising_embedding_check_warns_and_does_not_block(self, mock_get_svc, caplog):
        """A check that raises leaves the server usable for everything but embedding."""
        mock_svc = mock.MagicMock()
        mock_svc.embedder.validate_model.side_effect = RuntimeError("model file is corrupt")
        mock_get_svc.return_value = mock_svc
        from lilbee.server.app import _lifespan

        with caplog.at_level(logging.WARNING, logger="lilbee.server.app"):
            async with _lifespan(mock.MagicMock()):
                pass
        assert "Failed to validate embedding model" in caplog.text

    @mock.patch("lilbee.server.app.get_services")
    async def test_unavailable_embedding_model_warns_and_does_not_block(
        self, mock_get_svc, caplog, monkeypatch
    ):
        mock_svc = mock.MagicMock()
        mock_svc.embedder.validate_model.return_value = False
        mock_get_svc.return_value = mock_svc
        from lilbee.core.config import cfg
        from lilbee.server.app import _lifespan

        # A configured-but-unavailable ref is the warn case; unconfigured is INFO.
        monkeypatch.setattr(cfg, "embedding_model", "owner/embed-GGUF/embed.Q8_0.gguf")

        with caplog.at_level(logging.WARNING, logger="lilbee.server.app"):
            async with _lifespan(mock.MagicMock()):
                pass
        mock_get_svc.assert_called()
        assert "Embedding model validated" not in caplog.text
        assert "embedding" in caplog.text.lower()

    async def test_clears_the_container_and_shuts_down_once_on_exit(self):
        from lilbee.app.services import peek_services, reset_services_on_exit, set_services
        from lilbee.server.app import _lifespan

        svc = mock.MagicMock()
        set_services(svc)
        try:
            async with _lifespan(mock.MagicMock()):
                svc.provider.shutdown.assert_not_called()
            assert peek_services() is None
            reset_services_on_exit()
            svc.provider.shutdown.assert_called_once_with()
            svc.store.close.assert_called_once_with()
        finally:
            set_services(None)


class _HeldOpenStore:
    """A store whose background open runs until a waiter arrives, or never when *hangs*."""

    def __init__(self, *, hangs: bool = False) -> None:
        self.hangs = hangs
        self.waits: list[float] = []
        self.opened = threading.Event()
        self.release = threading.Event()
        self._open_thread: threading.Thread | None = None

    def open_in_background(self) -> None:
        self._open_thread = threading.Thread(target=self._open, daemon=True)
        self._open_thread.start()

    def _open(self) -> None:
        self.release.wait()
        self.opened.set()

    def wait_for_open(self, timeout: float) -> bool:
        self.waits.append(timeout)
        if self.hangs:
            return False
        assert self._open_thread is not None
        self.release.set()
        self._open_thread.join()
        return True


class TestLifespanWaitsForTheOpen:
    """The lifespan does not end while the library open it started still runs."""

    @pytest.fixture()
    def _registered_stores(self):
        """Give each test a clean registry; a fake store joins it like a built one."""
        from lilbee.app.services import _state

        with _state.stores_lock:
            saved = list(_state.stores)
            _state.stores.clear()
        yield _state.stores
        with _state.stores_lock:
            _state.stores.clear()
            _state.stores.update(saved)

    @mock.patch("lilbee.server.app.peek_services", return_value=None)
    @mock.patch("lilbee.server.app.get_services")
    async def test_the_shutdown_waits_for_an_open_still_in_progress(
        self, mock_get_svc, _peek, _registered_stores
    ):
        store = _HeldOpenStore()
        _registered_stores.add(store)
        mock_get_svc.return_value = mock.MagicMock(store=store)
        from lilbee.server.app import _lifespan

        async with _lifespan(mock.MagicMock()):
            assert not store.opened.is_set()
        assert store.opened.is_set()

    @mock.patch("lilbee.server.app.peek_services", return_value=None)
    @mock.patch("lilbee.server.app.get_services")
    async def test_the_shutdown_returns_within_the_bound_when_the_open_hangs(
        self, mock_get_svc, _peek, caplog, _registered_stores
    ):
        from lilbee.cli.launchers.server import _TERMINATE_GRACE_S
        from lilbee.server.app import _lifespan

        store = _HeldOpenStore(hangs=True)
        _registered_stores.add(store)
        mock_get_svc.return_value = mock.MagicMock(store=store)
        with caplog.at_level(logging.WARNING, logger="lilbee.server.app"):
            async with _lifespan(mock.MagicMock()):
                pass
        assert len(store.waits) == 1
        assert 0 < store.waits[0] < _TERMINATE_GRACE_S
        assert not store.opened.is_set()
        assert "still opening" in caplog.text
        store.release.set()

    @mock.patch("lilbee.server.app.peek_services", return_value=None)
    @mock.patch("lilbee.server.app.get_services")
    async def test_the_shutdown_waits_for_an_open_on_a_store_made_after_start(
        self, mock_get_svc, _peek, _registered_stores
    ):
        from lilbee.server.app import _lifespan

        first = _HeldOpenStore()
        first.release.set()
        _registered_stores.add(first)
        mock_get_svc.return_value = mock.MagicMock(store=first)
        later = _HeldOpenStore()
        async with _lifespan(mock.MagicMock()):
            # What /reset does: a new store, opened later on a request thread.
            _registered_stores.add(later)
            later.open_in_background()
            assert not later.opened.is_set()
        assert later.opened.is_set()
        assert len(later.waits) == 1

    @mock.patch("lilbee.server.app.get_services")
    async def test_the_shutdown_waits_for_the_open_after_a_real_reset(
        self, mock_get_svc, monkeypatch
    ):
        from lilbee.app import services as services_mod
        from lilbee.data.store import Store
        from lilbee.server.app import _lifespan
        from tests.conftest import make_mock_services

        started = threading.Event()
        release = threading.Event()
        done = threading.Event()

        def blocked_open(self):
            started.set()
            release.wait(timeout=30)
            self._db = mock.MagicMock()
            done.set()
            return self._db

        monkeypatch.setattr(Store, "_open_held", blocked_open)
        mock_get_svc.return_value = mock.MagicMock()
        services_mod.set_services(make_mock_services())
        opener = None
        try:
            async with _lifespan(mock.MagicMock()):
                services_mod.reset_store()
                new_store = services_mod.peek_services().store
                opener = threading.Thread(target=new_store.get_db, daemon=True)
                opener.start()
                assert started.wait(timeout=10)
                # Let the exit's wait begin, then let the open finish.
                threading.Timer(0.3, release.set).start()
            assert done.is_set()
        finally:
            release.set()
            services_mod.set_services(None)
            if opener is not None:
                opener.join(timeout=10)

    @mock.patch("lilbee.server.app.peek_services", return_value=None)
    @mock.patch("lilbee.server.app.get_services")
    async def test_the_shutdown_waits_once_for_all_opens_within_the_one_bound(
        self, mock_get_svc, _peek
    ):
        from lilbee.server.app import _lifespan

        mock_get_svc.return_value = mock.MagicMock()
        with mock.patch("lilbee.server.app.wait_for_opens", return_value=True) as waited:
            async with _lifespan(mock.MagicMock()):
                pass
        waited.assert_called_once_with(5.0)

    @mock.patch("lilbee.server.app.get_services")
    async def test_the_open_wait_runs_beside_the_services_teardown(self, mock_get_svc):
        """Each side waits on a barrier the other must reach, so a run in sequence breaks it."""
        from lilbee.server.app import _lifespan

        mock_get_svc.return_value = mock.MagicMock()
        both = threading.Barrier(2, timeout=10)
        met: list[str] = []

        def shutdown() -> None:
            both.wait()
            met.append("shutdown")

        def wait(timeout: float) -> bool:
            both.wait()
            met.append("open wait")
            return True

        with (
            mock.patch("lilbee.app.services.reset_services", side_effect=shutdown),
            mock.patch("lilbee.server.app.wait_for_opens", side_effect=wait),
        ):
            async with _lifespan(mock.MagicMock()):
                pass
        assert sorted(met) == ["open wait", "shutdown"]

    @mock.patch("lilbee.server.app.get_services")
    async def test_a_failed_teardown_still_awaits_the_open_wait(self, mock_get_svc, caplog):
        """The teardown error is logged, and the open wait finishes before the server exits."""
        from lilbee.server.app import _lifespan

        mock_get_svc.return_value = mock.MagicMock()
        waited: list[float] = []

        def wait(timeout: float) -> bool:
            time.sleep(0.2)
            waited.append(timeout)
            return True

        with (
            mock.patch(
                "lilbee.app.services.reset_services",
                side_effect=RuntimeError("the fleet stop failed"),
            ),
            mock.patch("lilbee.server.app.wait_for_opens", side_effect=wait),
            caplog.at_level("WARNING"),
        ):
            async with _lifespan(mock.MagicMock()):
                pass
        assert len(waited) == 1
        assert "the fleet stop failed" in caplog.text


class TestSessionManagerPersistence:
    """Cover SessionManager.load_or_generate token-reuse semantics."""

    @pytest.fixture()
    def fresh_manager(self):
        """Yield a new SessionManager + clean server.json path between tests."""
        from lilbee.server.auth import SessionManager, server_json_path

        path = server_json_path()
        path.unlink(missing_ok=True)
        yield SessionManager()
        path.unlink(missing_ok=True)

    def test_creates_new_token_when_file_missing(self, fresh_manager):
        from lilbee.server.auth import server_json_path

        token = fresh_manager.load_or_generate()
        assert isinstance(token, str)
        assert len(token) >= 32
        assert fresh_manager.token == token
        assert server_json_path().exists()

    def test_reuses_existing_valid_token(self, fresh_manager):
        first = fresh_manager.load_or_generate()
        # Simulate a server restart: drop the in-memory token, keep file.
        fresh_manager.token = None
        second = fresh_manager.load_or_generate()
        assert second == first

    def test_concurrent_boots_converge_on_one_token(self, fresh_manager):
        """Two workers booting together must end up with the same token.

        Without serialization both see no file and mint their own; the last
        write wins and the loser rejects every client that read the file.
        """
        import threading
        import time

        from lilbee.server import auth as auth_mod
        from lilbee.server.auth import SessionManager

        first_inside_generate = threading.Event()
        resume_first = threading.Event()
        real_generate = auth_mod.secrets.token_urlsafe
        gated = {"done": False}

        def slow_first_generate(n: int) -> str:
            if not gated["done"]:
                gated["done"] = True
                first_inside_generate.set()
                resume_first.wait(timeout=5)
            return real_generate(n)

        second = SessionManager()
        with mock.patch.object(auth_mod.secrets, "token_urlsafe", slow_first_generate):
            t1 = threading.Thread(target=fresh_manager.load_or_generate)
            t1.start()
            assert first_inside_generate.wait(timeout=5)
            # First manager is past its read, paused before its write.
            t2 = threading.Thread(target=second.load_or_generate)
            t2.start()
            time.sleep(0.1)
            resume_first.set()
            t1.join(timeout=5)
            t2.join(timeout=5)

        assert fresh_manager.token is not None
        assert second.token == fresh_manager.token

    def test_regenerates_when_file_is_empty(self, fresh_manager):
        from lilbee.server.auth import server_json_path

        path = server_json_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
        token = fresh_manager.load_or_generate()
        assert isinstance(token, str)
        assert len(token) >= 32

    def test_regenerates_when_json_invalid(self, fresh_manager):
        from lilbee.server.auth import server_json_path

        path = server_json_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{not-json")
        token = fresh_manager.load_or_generate()
        assert isinstance(token, str)
        assert len(token) >= 32

    def test_regenerates_when_payload_not_dict(self, fresh_manager):
        from lilbee.server.auth import server_json_path

        path = server_json_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(["array", "not", "dict"]))
        token = fresh_manager.load_or_generate()
        assert isinstance(token, str)
        assert len(token) >= 32

    def test_regenerates_when_token_field_missing(self, fresh_manager):
        from lilbee.server.auth import server_json_path

        path = server_json_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"other": "value"}))
        token = fresh_manager.load_or_generate()
        assert isinstance(token, str)
        assert len(token) >= 32

    def test_regenerates_when_token_too_short(self, fresh_manager):
        from lilbee.server.auth import server_json_path

        path = server_json_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"token": "short"}))
        token = fresh_manager.load_or_generate()
        assert token != "short"
        assert len(token) >= 32

    def test_regenerates_when_token_not_string(self, fresh_manager):
        from lilbee.server.auth import server_json_path

        path = server_json_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"token": 12345}))
        token = fresh_manager.load_or_generate()
        assert isinstance(token, str)
        assert len(token) >= 32

    def test_returns_no_keys_when_path_unreadable(self, tmp_path):
        # read_text of a directory raises IsADirectoryError, an OSError subclass.
        from lilbee.server.auth import SessionManager, _PersistedKeys

        unreadable = tmp_path / "as_dir"
        unreadable.mkdir()
        assert SessionManager._read_persisted_keys(unreadable) == _PersistedKeys(None, None)

    def test_the_file_holds_two_different_keys(self, fresh_manager):
        from lilbee.server.auth import server_json_path

        token = fresh_manager.load_or_generate()
        saved = json.loads(server_json_path().read_text(encoding="utf-8"))
        assert saved == {"token": token, "agent_token": fresh_manager.agent_token}
        assert saved["token"] != saved["agent_token"]
        assert min(len(key) for key in saved.values()) >= 43

    def test_a_start_after_a_crash_keeps_both_keys(self, fresh_manager):
        from lilbee.server.auth import SessionManager

        fresh_manager.load_or_generate()
        again = SessionManager()
        again.load_or_generate()
        assert (again.token, again.agent_token) == (fresh_manager.token, fresh_manager.agent_token)

    def test_a_clean_stop_ends_both_keys(self, fresh_manager):
        fresh_manager.load_or_generate()
        before = {fresh_manager.token, fresh_manager.agent_token}
        fresh_manager.cleanup()
        assert (fresh_manager.token, fresh_manager.agent_token) == (None, None)
        fresh_manager.load_or_generate()
        assert before.isdisjoint({fresh_manager.token, fresh_manager.agent_token})

    @pytest.mark.parametrize(
        "agent_token",
        [None, "short", 12345, "p" * 43, "\u00e9" * 43],
        ids=["missing", "short", "not-a-string", "the-key-of-the-person", "not-ascii"],
    )
    def test_an_unusable_agent_key_is_replaced_and_the_other_key_stays(
        self, fresh_manager, agent_token
    ):
        from lilbee.server.auth import server_json_path

        person = "p" * 43
        path = server_json_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        saved = {"token": person} if agent_token is None else {}
        saved = saved or {"token": person, "agent_token": agent_token}
        path.write_text(json.dumps(saved), encoding="utf-8")
        assert fresh_manager.load_or_generate() == person
        assert fresh_manager.agent_token not in (None, agent_token, person)
        assert json.loads(path.read_text(encoding="utf-8")) == {
            "token": person,
            "agent_token": fresh_manager.agent_token,
        }

    def test_an_unusable_key_of_the_person_replaces_both_keys(self, fresh_manager):
        from lilbee.server.auth import server_json_path

        agent = "a" * 43
        path = server_json_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        saved = {"token": "short", "agent_token": agent}
        path.write_text(json.dumps(saved), encoding="utf-8")
        assert fresh_manager.load_or_generate() != "short"
        assert fresh_manager.agent_token not in (None, agent)

    def test_load_or_generate_on_win32_skips_chmod(self, fresh_manager, monkeypatch) -> None:
        """On Windows the chmod branch is skipped; file must still be created and readable."""
        # The platform check lives in core.security now, with auth and settings
        # both calling through it.
        monkeypatch.setattr("lilbee.core.security.sys.platform", "win32")
        token = fresh_manager.load_or_generate()
        assert isinstance(token, str)
        assert len(token) >= 32
        from lilbee.server.auth import server_json_path

        assert server_json_path().exists()
        # File must be readable and round-trippable via UTF-8.
        import json as _json

        data = _json.loads(server_json_path().read_text(encoding="utf-8"))
        assert data["token"] == token

    @mock.patch("lilbee.server.app.get_services")
    async def test_lifespan_reuses_token_across_consecutive_runs(self, mock_get_svc):
        """Two _lifespan invocations against the same data_dir reuse the token.

        Simulates ``lilbee serve`` restart: after the first lifespan exits,
        ``cleanup()`` removes server.json, so by design a fresh token is
        generated next time. This regression test pins the contract: if the
        cleanup hook is suppressed (e.g. crash exit), the next startup
        REUSES the persisted token rather than rotating.
        """
        from lilbee.server import auth as auth_mod
        from lilbee.server.app import _lifespan

        mock_svc = mock.MagicMock()
        mock_get_svc.return_value = mock_svc

        # First "serve": generate fresh.
        async with _lifespan(mock.MagicMock()):
            first = auth_mod.session_manager.token
        assert first is not None
        # Simulate a crash exit: cleanup did run normally, but the token
        # file remains on disk to prove reuse semantics under intact files.
        # Manually rewrite the file to the same token (mimicking a clean
        # write that survived the crash) and clear the in-memory state.
        auth_mod.server_json_path().parent.mkdir(parents=True, exist_ok=True)
        auth_mod.server_json_path().write_text(json.dumps({"token": first}))
        auth_mod.session_manager.token = None

        # Second "serve": must reuse the same token.
        async with _lifespan(mock.MagicMock()):
            second = auth_mod.session_manager.token
        assert second == first


class TestSessionManagerFailClosed:
    """validate() must fail closed until auth is initialized or explicitly disabled."""

    def test_validate_denies_when_uninitialized(self):
        from lilbee.server.auth import SessionManager

        mgr = SessionManager()  # never load_or_generate()'d, never disabled
        with pytest.raises(NotAuthorizedException):
            mgr.validate("Bearer anything")

    def test_validate_denies_after_cleanup(self):
        from lilbee.server.auth import SessionManager

        mgr = SessionManager()
        mgr.disable()
        mgr.cleanup()
        with pytest.raises(NotAuthorizedException):
            mgr.validate("Bearer anything")

    def test_cleanup_tolerates_locked_token_file(self, monkeypatch):
        # A still-open handle on Windows makes unlink raise PermissionError;
        # shutdown cleanup is best-effort and must not crash the lifespan exit.
        from pathlib import Path

        from lilbee.server.auth import SessionManager

        def _locked(self, missing_ok=False):
            raise PermissionError(13, "Access is denied")

        monkeypatch.setattr(Path, "unlink", _locked)
        mgr = SessionManager()
        mgr.cleanup()  # must not raise
        assert mgr.token is None

    def test_disable_takes_every_caller_for_the_person(self):
        from lilbee.server.auth import Caller, SessionManager

        mgr = SessionManager()
        mgr.token, mgr.agent_token = "s3cret", "ag3nt"
        mgr.disable()
        assert mgr.agent_token is None
        assert mgr.validate("") is Caller.PERSON
        assert mgr.validate("Bearer ag3nt") is Caller.PERSON

    @pytest.mark.parametrize("agent_token", ["ag3nt", None])
    def test_validate_tells_whose_key_the_header_carries(self, agent_token):
        from lilbee.server.auth import Caller, SessionManager

        mgr = SessionManager()
        mgr.token, mgr.agent_token = "s3cret", agent_token
        mgr._initialized = True
        assert mgr.validate("Bearer s3cret") is Caller.PERSON
        assert mgr.validate("Bearer ag3nt") is (Caller.AGENT if agent_token else None)
        for header in ("", "Bearer ", "Bearer wrong", "Bearer None", "ag3nt", "Bearer cl\u00e9"):
            assert mgr.validate(header) is None, header


class TestAuthMiddleware:
    @pytest.fixture()
    def middleware(self):
        from lilbee.server.auth import AuthMiddleware

        app = AsyncMock()
        return AuthMiddleware(app)

    @pytest.mark.asyncio
    async def test_non_http_scope_passes_through(self, middleware):
        scope = {"type": "websocket"}
        await middleware(scope, AsyncMock(), AsyncMock())
        middleware.app.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_options_method_passes_through(self, middleware):
        import lilbee.server.auth as auth_mod

        old = auth_mod.session_manager.token
        auth_mod.session_manager.token = "secret"
        try:
            scope = {"type": "http", "method": "OPTIONS", "headers": []}
            await middleware(scope, AsyncMock(), AsyncMock())
            middleware.app.assert_awaited_once()
        finally:
            auth_mod.session_manager.token = old

    @pytest.mark.asyncio
    async def test_a_self_authenticating_handler_passes_through(self, middleware):
        import lilbee.server.auth as auth_mod

        old = auth_mod.session_manager.token
        auth_mod.session_manager.token = "secret"
        try:
            handler = mock.MagicMock()

            @auth_mod.auth_checked_in_handler
            def _ro_route() -> None: ...

            handler.fn = _ro_route
            scope = {"type": "http", "method": "GET", "headers": [], "route_handler": handler}
            await middleware(scope, AsyncMock(), AsyncMock())
            middleware.app.assert_awaited_once()
        finally:
            auth_mod.session_manager.token = old

    @pytest.mark.asyncio
    async def test_invalid_token_raises(self, middleware):
        import lilbee.server.auth as auth_mod

        old = auth_mod.session_manager.token
        old_init = auth_mod.session_manager._initialized
        auth_mod.session_manager.token = "valid_token"
        auth_mod.session_manager._initialized = True
        try:
            scope = {
                "type": "http",
                "method": "POST",
                "headers": [(b"authorization", b"Bearer wrong_token")],
            }
            with pytest.raises(NotAuthorizedException):
                await middleware(scope, AsyncMock(), AsyncMock())
        finally:
            auth_mod.session_manager.token = old
            auth_mod.session_manager._initialized = old_init

    @pytest.mark.asyncio
    async def test_uninitialized_denies(self, middleware):
        """Before the lifespan initializes auth, mutating requests are denied."""
        import lilbee.server.auth as auth_mod

        old = auth_mod.session_manager.token
        old_init = auth_mod.session_manager._initialized
        auth_mod.session_manager.token = None
        auth_mod.session_manager._initialized = False
        try:
            scope = {
                "type": "http",
                "method": "POST",
                "headers": [(b"authorization", b"Bearer anything")],
            }
            with pytest.raises(NotAuthorizedException, match="not initialized"):
                await middleware(scope, AsyncMock(), AsyncMock())
        finally:
            auth_mod.session_manager.token = old
            auth_mod.session_manager._initialized = old_init


class TestAuthRequiredRoutes:
    """Verify mutating endpoints return 401 without a valid bearer token."""

    @pytest.fixture()
    def auth_client(self):
        import lilbee.server.auth as auth_mod
        from lilbee.server.app import create_app

        previous_init = auth_mod.session_manager._initialized
        auth_mod.session_manager.token = "test-secret"
        # Mark initialized so 401s come from the token comparison, not the
        # uninitialized fail-closed gate (the app is built without its lifespan).
        auth_mod.session_manager._initialized = True
        app = create_app()
        yield TestClient(app)
        auth_mod.session_manager.token = None
        auth_mod.session_manager._initialized = previous_init

    def test_patch_config_requires_auth(self, auth_client):
        resp = auth_client.patch("/api/config", json={"temperature": 0.5})
        assert resp.status_code == 401

    def test_patch_config_accepts_valid_bearer(self, auth_client):
        resp = auth_client.patch(
            "/api/config",
            json={"temperature": 0.5},
            headers={"Authorization": "Bearer test-secret"},
        )
        assert resp.status_code != 401

    def test_put_models_embedding_requires_auth(self, auth_client):
        resp = auth_client.put("/api/models/embedding", json={"model": "nomic-embed-text:latest"})
        assert resp.status_code == 401

    def test_shutdown_requires_auth(self, auth_client):
        # The remote shutdown is the most abuse-sensitive mutating route; pin that
        # it is bearer-protected so a future @read_only slip fails loud here.
        resp = auth_client.post("/api/shutdown")
        assert resp.status_code == 401


class _StubEmbedder:
    def embed_batch(self, texts, source="", on_progress=None, **_kwargs):
        if on_progress is not None:
            on_progress(
                EventType.EMBED,
                EmbedEvent(file=source, chunk=len(texts), total_chunks=len(texts)),
            )
        return [[0.1] * cfg.embedding_dim for _ in texts]


@pytest.fixture()
def dataset_store(tmp_path):
    """Real store with one indexed page wired into services."""
    import lilbee.app.services as svc_mod
    from lilbee.data.store import Store
    from tests.conftest import make_mock_services

    store = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb"}))
    store.add_page_texts(
        [{"source": "doc.pdf", "page": 1, "text": "page one", "content_type": "pdf"}]
    )
    store.upsert_source("doc.pdf", "h", 1)
    svc_mod.set_services(make_mock_services(store=store, embedder=_StubEmbedder()))
    yield store
    svc_mod.set_services(None)


class TestExportRoute:
    def test_parquet_download_by_default(self, dataset_store, client):
        resp = client.get("/api/export")
        assert resp.status_code == 200
        assert resp.content.startswith(b"PAR1")
        assert resp.headers["content-disposition"] == 'attachment; filename="pages.parquet"'

    def test_jsonl_format(self, dataset_store, client):
        resp = client.get("/api/export", params={"format": "jsonl"})
        assert resp.status_code == 200
        row = json.loads(resp.content.decode().splitlines()[0])
        assert row["source"] == "doc.pdf"
        assert resp.headers["content-disposition"] == 'attachment; filename="pages.jsonl"'

    def test_a_caller_without_the_token_gets_nothing(self, dataset_store):
        """/api/export serializes the entire corpus; this asserted a 200."""
        import lilbee.server.auth as auth_mod
        from lilbee.server.app import create_app

        auth_mod.session_manager.token = "test-secret"
        try:
            resp = TestClient(create_app()).get("/api/export")
        finally:
            auth_mod.session_manager.token = None
        assert resp.status_code == 401

    def test_unknown_source_is_400(self, dataset_store, client):
        resp = client.get("/api/export", params={"source": "missing.pdf"})
        assert resp.status_code == 400
        assert "Source not found" in resp.json()["detail"]

    def test_bad_format_is_400(self, dataset_store, client):
        resp = client.get("/api/export", params={"format": "csv"})
        assert resp.status_code == 400

    async def test_serialization_runs_off_the_event_loop(self, dataset_store):
        """export_to_bytes serializes the whole dataset in memory; a large export
        must not stall every other request, so it runs in a worker thread."""
        import threading

        from litestar.testing import AsyncTestClient

        from lilbee.app import dataset as dataset_mod
        from lilbee.server.app import create_app

        real = dataset_mod.export_to_bytes
        seen: list[int] = []

        def record(fmt, source=None):
            seen.append(threading.get_ident())
            return real(fmt, source)

        loop_tid = threading.get_ident()
        import lilbee.server.auth as auth_mod

        with mock.patch.object(dataset_mod, "export_to_bytes", record):
            async with AsyncTestClient(create_app()) as client:
                # The app lifespan mints the token, so read it after startup
                # rather than planting one that startup would overwrite.
                token = auth_mod.session_manager.token
                resp = await client.get(
                    "/api/export",
                    params={"format": "jsonl"},
                    headers={"Authorization": f"Bearer {token}"},
                )
        assert resp.status_code == 200
        assert seen and seen[0] != loop_tid


class TestImportRoute:
    def test_round_trip_streams_progress_and_done(self, dataset_store, client):
        data = client.get("/api/export", params={"format": "jsonl"}).content
        dataset_store.delete_by_source("doc.pdf", SourceType.DOCUMENT)

        resp = client.post("/api/import", params={"format": "jsonl"}, content=data)
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        events = parse_sse_events(resp.content)
        assert any(name == "embed" for name, _ in events), events
        done = next(payload for name, payload in events if name == "done")
        assert done["command"] == "import"
        assert done["sources"] == ["doc.pdf"]
        assert done["pages"] == 1
        assert done["chunks"] > 0

    def test_format_required(self, dataset_store, client):
        resp = client.post("/api/import", content=b"{}")
        assert resp.status_code == 400
        assert "format is required" in resp.json()["detail"]

    def test_bad_format_is_400(self, dataset_store, client):
        resp = client.post("/api/import", params={"format": "csv"}, content=b"{}")
        assert resp.status_code == 400

    def test_empty_body_streams_error(self, dataset_store, client):
        resp = client.post("/api/import", params={"format": "jsonl"}, content=b"")
        assert resp.status_code == 200
        error = next(p for name, p in parse_sse_events(resp.content) if name == "error")
        assert "no pages" in error["message"]

    def test_requires_auth(self, dataset_store):
        import lilbee.server.auth as auth_mod
        from lilbee.server.app import create_app

        previous_init = auth_mod.session_manager._initialized
        auth_mod.session_manager.token = "test-secret"
        auth_mod.session_manager._initialized = True
        try:
            resp = TestClient(create_app()).post(
                "/api/import", params={"format": "jsonl"}, content=b""
            )
        finally:
            auth_mod.session_manager.token = None
            auth_mod.session_manager._initialized = previous_init
        assert resp.status_code == 401


class TestPlacementSetRoute:
    def test_put_refused_on_daemon(self, client):
        """PUT placement is refused on the shared HTTP daemon; change it from the CLI/TUI."""
        resp = client.put("/api/placement", json={"spec": {"chat": {"devices": [0]}}})
        assert resp.status_code == 409
        assert "CLI" in resp.json()["detail"]

    def test_delete_refused_on_daemon(self, client):
        """DELETE placement is refused on the shared HTTP daemon."""
        resp = client.delete("/api/placement")
        assert resp.status_code == 409


class TestShutdownRoute:
    def test_raises_sigterm_only_after_the_response_is_sent(self, client):
        """No guessed delay: the ordering is the framework's, not a timer's."""
        import signal as signal_mod

        with mock.patch.object(signal_mod, "raise_signal") as raise_signal:
            response = client.post("/api/shutdown")
            assert response.status_code == 202
            assert response.json() == {"status": "shutting_down"}
            # The background task runs as part of the same ASGI cycle, after the
            # body is handed to the transport -- so by the time the client holds
            # the response the signal has already been raised, with no window in
            # which a slow flush could lose the race to a wall-clock timer.
            raise_signal.assert_called_once_with(signal_mod.SIGTERM)

    def test_registered_exit_hook_replaces_the_signal(self, client):
        """A serving loop stops through its own exit flag, not a self-signal.

        Regression: the route raised SIGTERM at its own process, and the
        handler's SystemExit landed back inside the request's ASGI stack,
        where uvicorn's BaseException wrapper swallowed it; the server kept
        serving after the 202.
        """
        import signal as signal_mod

        from lilbee.app.services import set_server_exit_hook

        calls: list[int] = []
        set_server_exit_hook(calls.append)
        try:
            with mock.patch.object(signal_mod, "raise_signal") as raise_signal:
                response = client.post("/api/shutdown")
                assert response.status_code == 202
                assert response.json() == {"status": "shutting_down"}
                assert calls == [0]
                raise_signal.assert_not_called()
        finally:
            set_server_exit_hook(None)


class TestPaginationAndTopKLowerBounds:
    """Upper bounds without lower bounds let 0 and negatives through.

    LanceDB's plain-query ``limit`` treats anything <= 0 as no limit, so
    ``?limit=0`` returned the whole table, which is what pagination exists to
    prevent. A negative ``top_k`` reached the store and surfaced as a 503,
    blaming the server for a bad request.
    """

    @pytest.mark.parametrize("value", [0, -1])
    def test_documents_limit_rejects_non_positive(self, client, value):
        resp = client.get("/api/documents", params={"limit": value})
        assert resp.status_code == 400

    @pytest.mark.parametrize("value", [0, -1])
    def test_catalog_limit_rejects_non_positive(self, client, value):
        resp = client.get("/api/models/catalog", params={"limit": value})
        assert resp.status_code == 400

    @pytest.mark.parametrize("value", [0, -1])
    def test_search_top_k_rejects_non_positive(self, client, value):
        resp = client.get("/api/search", params={"q": "x", "top_k": value})
        assert resp.status_code == 400

    def test_ask_rejects_negative_top_k_but_keeps_zero(self, client):
        """Zero is a documented pure-LLM call, so only negatives are invalid."""
        assert client.post("/api/ask", json={"question": "q", "top_k": -1}).status_code == 400

        with mock.patch(
            "lilbee.server.handlers.ask",
            new_callable=AsyncMock,
            return_value={"answer": "a", "sources": []},
        ):
            resp = client.post("/api/ask", json={"question": "q", "top_k": 0})
        assert resp.status_code == 200

    def test_chat_rejects_negative_top_k(self, client):
        resp = client.post("/api/chat", json={"question": "q", "history": [], "top_k": -1})
        assert resp.status_code == 400


class TestReadOnlyDecoratorOrdering:
    """The registry keys on the raw function, so stacking order is load-bearing.

    Applied above the route decorator it registers the handler object instead;
    the middleware's handler.fn lookup then misses. Reversed, the same class of
    mistake silently opens a route, so the ordering is enforced.
    """

    def test_applying_it_above_the_route_decorator_is_rejected(self):
        from litestar import get

        from lilbee.server.auth import auth_checked_in_handler

        with pytest.raises(TypeError, match="below the route decorator"):

            @auth_checked_in_handler
            @get("/api/example")
            async def _wrong_order() -> dict[str, str]:
                return {}

    def test_applying_it_below_the_route_decorator_registers(self):
        from litestar import get

        from lilbee.server.auth import auth_checked_in_handler, authenticates_itself

        @get("/api/example-ok")
        @auth_checked_in_handler
        async def _right_order() -> dict[str, str]:
            return {}

        assert authenticates_itself(_right_order.fn)


class TestUnhandledErrorsReachTheLog:
    """A 500 must never leave the server without a line in server.log."""

    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        side_effect=RuntimeError("engine exploded"),
    )
    def test_an_unhandled_failure_is_logged_with_the_request_path(
        self, mock_health, client, caplog
    ):
        with caplog.at_level(logging.ERROR, logger="lilbee.server.app"):
            resp = client.get("/api/health")

        assert resp.status_code == 500
        assert resp.json()["status_code"] == 500
        assert "GET" in caplog.text
        assert "/api/health" in caplog.text
        assert "engine exploded" in caplog.text


class TestADecodeErrorAfterTheBodyIsParsed:
    """A UnicodeDecodeError raised after the body is parsed is a logged 500, not a 400."""

    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        side_effect=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
    )
    def test_a_decode_error_after_the_body_is_parsed_is_a_500_and_is_logged(
        self, mock_health, client, caplog
    ):
        with caplog.at_level(logging.ERROR, logger="lilbee.server.app"):
            resp = client.get("/api/health")

        assert resp.status_code == 500
        assert "invalid start byte" in caplog.text


class TestBodyOfTheWrongKind:
    """A body that is not an object is refused without the name of an internal class."""

    @pytest.mark.parametrize("path", ["/api/profiles/new", "/api/config/reset"])
    def test_a_string_body_gets_a_plain_message(self, client, path):
        resp = client.post(path, content='"Hq"', headers={"content-type": "application/json"})
        assert resp.status_code == 400
        assert resp.json()["extra"] == [{"message": "The request body must be a JSON object."}]
        assert "instance of" not in resp.text


class TestPlainValidation:
    def test_other_messages_and_other_shapes_stay_as_they_are(self):
        from litestar.exceptions import ValidationException

        from lilbee.server.validation_format import plain_validation

        other = ValidationException(extra=[{"key": "top_k", "message": "Input should be a number"}])
        assert plain_validation(other).extra == [
            {"key": "top_k", "message": "Input should be a number"}
        ]
        bare = ValidationException(extra={"detail": "x"})
        assert plain_validation(bare).extra == {"detail": "x"}


class TestConfigWriteWithoutItsLock:
    """A config write that cannot take its lock answers 503 with a plain message."""

    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        side_effect=FileLockUnavailableError("another lilbee process held the lock"),
    )
    def test_the_route_answers_503_and_names_the_fix(self, mock_health, client, caplog):
        with caplog.at_level(logging.ERROR, logger="lilbee.server.app"):
            resp = client.get("/api/health")

        assert resp.status_code == 503
        detail = resp.json()["detail"]
        assert detail.startswith("Could not write config.toml: another lilbee process")
        assert "Nothing was changed." in detail
        assert "Unhandled error" not in caplog.text

    @mock.patch(
        "lilbee.server.handlers.health",
        new_callable=AsyncMock,
        side_effect=PermissionError("denied"),
    )
    def test_another_os_error_still_answers_500(self, mock_health, client):
        assert client.get("/api/health").status_code == 500
