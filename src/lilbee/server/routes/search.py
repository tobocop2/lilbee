"""Search, ask, ask_stream, chat, and chat_stream route handlers.

Every route needs the token: these return the user's own documents.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from typing import Annotated, NoReturn

from litestar import Request, get, post
from litestar.background_tasks import BackgroundTask
from litestar.exceptions import HTTPException, ValidationException
from litestar.params import FromQuery, QueryParameter
from litestar.response import Response, Stream

from lilbee.app.services import ServicesStoppingError, server_is_stopping
from lilbee.core.client_text import client_text, client_words
from lilbee.core.health_warnings import warnings_payload
from lilbee.data.store import EmbeddingEngineChangedError, EmbeddingModelMismatchError
from lilbee.providers.base import SERVER_STOPPING_MESSAGE, ProviderError, ProviderErrorKind
from lilbee.retrieval.query import ChatMessage as ChatMessageDict
from lilbee.runtime.progress import SseErrorCode
from lilbee.server import handlers
from lilbee.server.chat_completions_api.errors import (
    classify_provider_error,
    response_message,
)
from lilbee.server.chat_dispatch.concurrency import (
    ChatBusyError,
    ChatSlotGuard,
    acquire_chat_slot_or_busy,
    release_chat_slot,
)
from lilbee.server.chat_dispatch.dispatch import (
    ModelDoesNotSupportToolsError,
    ModelNotFoundError,
)
from lilbee.server.disconnect import until_client_leaves
from lilbee.server.handlers.sse import SSE_MEDIA_TYPE, sse_error
from lilbee.server.models import (
    AskRequest,
    AskResponse,
    ChatRequest,
    decode_chunk_type,
)
from lilbee.server.provider_status import CLIENT_FAULT_STATUSES, retry_after_headers
from lilbee.server.results import DocumentResult
from lilbee.server.route_names import name_routes, name_warnings

_BAD_REQUEST_STATUS = 400
_NOT_FOUND_STATUS = 404
_SERVICE_UNAVAILABLE_STATUS = 503

SEARCH_WARNINGS_HEADER = "X-Lilbee-Warnings"
"""Response header on ``GET /api/search``: a JSON list of the search steps that failed."""

# Shipped clients read /api 401/429 as lilbee-session signals, so upstream kinds stay 503.
_API_PROVIDER_KIND_STATUSES: dict[ProviderErrorKind, int] = {
    **CLIENT_FAULT_STATUSES,
    ProviderErrorKind.CONTEXT_OVERFLOW: _BAD_REQUEST_STATUS,
    ProviderErrorKind.NOT_FOUND: _NOT_FOUND_STATUS,
}

log = logging.getLogger(__name__)


def _embedding_mismatch_http(exc: EmbeddingModelMismatchError) -> HTTPException:
    """Translate an embedder mismatch into a 409 carrying the facts to adopt.

    The client renders its own confirm-to-adopt prompt from ``extra`` and, on
    confirm, sets the embedder via ``PUT /api/models/embedding`` then retries.
    The server never switches embedder unprompted. An engine change carries the
    ``embedding_mismatch`` code and no adopt facts.
    """
    if isinstance(exc, EmbeddingEngineChangedError):
        return HTTPException(
            status_code=409,
            detail=client_text(exc),
            extra={"code": SseErrorCode.EMBEDDING_MISMATCH},
        )
    return HTTPException(
        status_code=409,
        detail=client_text(exc),
        extra={
            "persisted_model": exc.persisted_model,
            "persisted_dim": exc.persisted_dim,
            "current_model": exc.current_model,
            "adoptable": exc.dims_match,
        },
    )


def _raise_chat_http_error(exc: Exception) -> NoReturn:
    """Translate a chat/RAG failure into the Litestar HTTP envelope.

    ValueError is a 422 validation error; a typed dispatch error or a
    kind-mapped ProviderError carries its own status; an ``HTTPException``
    keeps its own; anything else is a 503.
    """
    if isinstance(exc, (ServicesStoppingError, HTTPException)):
        raise exc
    if isinstance(exc, ValueError):
        raise ValidationException(client_text(exc)) from exc
    headers: dict[str, str] = {}
    if isinstance(exc, ProviderError):
        headers = retry_after_headers(exc.kind)
        detail = response_message(exc)
    else:
        log.warning("Chat request failed", exc_info=exc)
        detail = client_words(exc)
    raise HTTPException(
        status_code=_api_chat_error_status(exc), detail=detail, headers=headers
    ) from exc


def _api_chat_error_status(exc: Exception) -> int:
    """HTTP status for a non-stream /api chat failure; unmapped kinds stay 503."""
    if isinstance(exc, ModelNotFoundError):
        return _NOT_FOUND_STATUS
    if isinstance(exc, ModelDoesNotSupportToolsError):
        return _BAD_REQUEST_STATUS
    if isinstance(exc, ProviderError):
        return _API_PROVIDER_KIND_STATUSES.get(exc.kind, _SERVICE_UNAVAILABLE_STATUS)
    return _SERVICE_UNAVAILABLE_STATUS


async def _acquire_chat_lock_or_raise() -> None:
    """Translate the canonical busy signal into Litestar's HTTP 429 envelope."""
    from lilbee.app.services import get_services

    try:
        await acquire_chat_slot_or_busy(get_services().provider.max_concurrent_chats())
    except ChatBusyError as exc:
        raise HTTPException(
            status_code=429, detail=client_text(exc), headers={"Retry-After": "1"}
        ) from exc


async def _gated_stream(
    generator: AsyncGenerator[str, None],
    guard: ChatSlotGuard,
) -> AsyncGenerator[str, None]:
    """Wrap *generator* so the chat lock is released when the stream ends.

    The lock must already be held when this is called. Release happens on
    natural completion, exception, and client-disconnect (GeneratorExit
    fires the ``finally`` block); a disconnect before the first iteration
    never enters this body, so the route also releases *guard* from the
    response's after-send hook. A failure inside the generator becomes an
    SSE error event; raising after the 200 headers would drop the connection
    with no body for the client to read. When a stopping server cancels the
    response, the stream ends with the stop error event before the cut.
    """
    try:
        async for chunk in generator:
            yield chunk
    except asyncio.CancelledError:
        if server_is_stopping():
            yield sse_error(SERVER_STOPPING_MESSAGE)
        raise
    except Exception as exc:
        log.exception("streaming chat handler failed")
        # Same mapper as the non-streaming sibling: without a code the stream
        # flattened unknown-model, no-tool-support and context-overflow into
        # one message, so a client could not tell "pull the model" from
        # "shorten the prompt". It also redacts the backend-failure kinds.
        classified = classify_provider_error(exc)
        if classified is None:
            yield sse_error(client_words(exc))
        else:
            yield sse_error(classified.message, code=classified.code)
    finally:
        await guard.release()


def _slot_gated_sse(generator: AsyncGenerator[str, None], guard: ChatSlotGuard) -> Stream:
    """SSE Stream whose chat slot is freed by the generator or the after-send hook."""
    return Stream(
        _gated_stream(generator, guard),
        media_type=SSE_MEDIA_TYPE,
        background=BackgroundTask(guard.release),
    )


@get("/api/search")
async def search_route(
    request: Request,
    q: FromQuery[str],
    top_k: Annotated[int | None, QueryParameter(ge=1, le=100)] = None,
    chunk_type: FromQuery[str | None] = None,
) -> Response[list[DocumentResult]]:
    """Search indexed documents by semantic similarity. No LLM call required."""
    try:
        parsed_chunk_type = decode_chunk_type(chunk_type)
    except ValueError as exc:
        raise ValidationException(client_text(exc)) from exc
    try:
        outcome = await until_client_leaves(
            request,
            lambda left: handlers.search(q, top_k=top_k, chunk_type=parsed_chunk_type, cancel=left),
        )
        headers = (
            {
                SEARCH_WARNINGS_HEADER: json.dumps(
                    warnings_payload(name_warnings(outcome.warnings, name_routes))
                )
            }
            if outcome.warnings
            else {}
        )
        return Response(outcome.documents, headers=headers)
    except EmbeddingModelMismatchError as exc:
        if isinstance(exc, EmbeddingEngineChangedError):
            raise _embedding_mismatch_http(exc) from exc
        # ``adoptable`` is a bare yes/no on whether switching embedder alone
        # fixes the index, which is what a client renders its hint from. The
        # embedder names stay out of the generic 503.
        raise HTTPException(
            status_code=409,
            detail="The index was built with a different embedding model than the one configured.",
            extra={"adoptable": exc.dims_match},
        ) from exc
    except ValueError as exc:
        raise ValidationException(client_text(exc)) from exc
    except (ServicesStoppingError, HTTPException):
        raise
    except Exception as exc:
        if isinstance(exc, ProviderError) and (
            exc.kind in CLIENT_FAULT_STATUSES or exc.kind is ProviderErrorKind.ENGINE_MISSING
        ):
            # The app's provider-error handler answers it: a 400 with the reason, or the
            # 503 whose text names the missing engine and the install step.
            raise
        # str(exc) here routinely carries data-root paths, LanceDB table names,
        # and model ids. Log the real cause for the operator; return a generic
        # message on the wire.
        log.exception("Search failed")
        starting = isinstance(exc, ProviderError) and exc.kind is ProviderErrorKind.STARTING
        detail = client_words(exc) if starting else "Search is temporarily unavailable."
        raise HTTPException(status_code=503, detail=detail) from exc


@post("/api/ask", status_code=200)
async def ask_route(request: Request, data: AskRequest) -> AskResponse:
    """One-shot RAG question returning an answer with source chunks."""
    await _acquire_chat_lock_or_raise()
    try:
        return await until_client_leaves(
            request,
            lambda left: handlers.ask(
                question=data.question,
                top_k=data.top_k,
                options=data.options,
                chunk_type=data.chunk_type,
                cancel=left,
            ),
        )
    except EmbeddingModelMismatchError as exc:
        raise _embedding_mismatch_http(exc) from exc
    except Exception as exc:
        # No separate ValueError arm: _raise_chat_http_error is the single
        # translation point and its first branch is ValueError -> 422, which is
        # what chat_route relies on. Two copies drift.
        _raise_chat_http_error(exc)
    finally:
        await release_chat_slot()


@post("/api/ask/stream", status_code=200, media_type=SSE_MEDIA_TYPE)
async def ask_stream_route(data: AskRequest) -> Stream:
    """Streaming SSE version of ask, emitting token-by-token answer chunks."""
    await _acquire_chat_lock_or_raise()
    return _slot_gated_sse(
        handlers.ask_stream(
            question=data.question,
            top_k=data.top_k,
            options=data.options,
            chunk_type=data.chunk_type,
        ),
        ChatSlotGuard(),
    )


@post("/api/chat", status_code=200)
async def chat_route(request: Request, data: ChatRequest) -> AskResponse:
    """RAG chat with conversation history, returning an answer with sources.

    If the session cannot save the turn's notes, the answer still returns, and
    ``warnings`` holds an entry with the code ``notes_not_saved``.
    """
    await _acquire_chat_lock_or_raise()
    history: list[ChatMessageDict] = [
        ChatMessageDict(role=m.role, content=m.content) for m in data.history
    ]
    try:
        return await until_client_leaves(
            request,
            lambda left: handlers.chat(
                question=data.question,
                history=history,
                top_k=data.top_k,
                options=data.options,
                chunk_type=data.chunk_type,
                summary=data.summary,
                session_id=data.session_id,
                cancel=left,
            ),
        )
    except EmbeddingModelMismatchError as exc:
        raise _embedding_mismatch_http(exc) from exc
    except Exception as exc:
        _raise_chat_http_error(exc)
    finally:
        await release_chat_slot()


@post("/api/chat/stream", status_code=200, media_type=SSE_MEDIA_TYPE)
async def chat_stream_route(data: ChatRequest) -> Stream:
    """Streaming SSE version of chat with conversation history.

    If the session cannot save the turn's notes, the answer still streams, and an
    ``error`` event with the code ``notes_not_saved`` ends the stream, after
    ``done`` and any ``memory_extracted`` event.
    """
    await _acquire_chat_lock_or_raise()
    history: list[ChatMessageDict] = [
        ChatMessageDict(role=m.role, content=m.content) for m in data.history
    ]
    return _slot_gated_sse(
        handlers.chat_stream(
            question=data.question,
            history=history,
            top_k=data.top_k,
            options=data.options,
            chunk_type=data.chunk_type,
            summary=data.summary,
            session_id=data.session_id,
        ),
        ChatSlotGuard(),
    )
