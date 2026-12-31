"""Session route handlers: list, get, markdown, create, append, fork, rename, forget.

Reads and mutations go through the process ``SessionStore`` on the services
container. A missing session id surfaces as a 404.
"""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial

from litestar.exceptions import ClientException, NotFoundException
from litestar.status_codes import HTTP_409_CONFLICT, HTTP_422_UNPROCESSABLE_ENTITY

from lilbee.app.services import get_services
from lilbee.app.session_export import default_export_name, session_markdown
from lilbee.app.session_sources import LocatorError, message_payload, posted_message
from lilbee.core.client_text import client_text
from lilbee.server.models import (
    SessionCreateRequest,
    SessionDeleteResponse,
    SessionDetailResponse,
    SessionForkRequest,
    SessionListResponse,
    SessionMessageCreateRequest,
    SessionMessageItem,
    SessionMetaItem,
    SessionRenameResponse,
    SessionSummaryRequest,
)
from lilbee.sessions import (
    HUMAN_ORIGINS,
    SESSIONS_DISABLED_HINT,
    Session,
    SessionForkRangeError,
    SessionMeta,
    SessionNotFoundError,
    SessionOrigin,
    SessionOwnershipError,
    SessionStore,
    StoredSourceRef,
    TitleSource,
    sessions_enabled,
)


@dataclass(frozen=True)
class SessionMarkdown:
    """A session's markdown export and the file name it is saved under."""

    filename: str
    markdown: str


def _require_sessions() -> None:
    """Raise 404 if session persistence is disabled (on by default)."""
    if not sessions_enabled():
        raise NotFoundException(detail=SESSIONS_DISABLED_HINT)


def _store() -> SessionStore:
    _require_sessions()
    return get_services().session_store


@contextmanager
def _session_errors() -> Generator[None, None, None]:
    """Map the store's typed failures onto the statuses the handlers document.

    Wraps the *whole* handler body, not just the mutation. Each of these
    handlers mutates and then re-reads the session to build its response, and
    the TUI and HTTP surfaces share one store: a session deleted between the
    two calls made the trailing read raise an unguarded SessionNotFoundError
    that escaped as a 500 instead of the promised 404.
    """
    try:
        yield
    except SessionNotFoundError as exc:
        raise NotFoundException(detail=client_text(exc)) from exc
    except SessionOwnershipError as exc:
        # 409, not 403: the resource exists and the token is fine; the session
        # is owned elsewhere, and claiming it is the documented resolution.
        raise ClientException(detail=client_text(exc), status_code=HTTP_409_CONFLICT) from exc
    except SessionForkRangeError as exc:
        raise ClientException(
            detail=client_text(exc), status_code=HTTP_422_UNPROCESSABLE_ENTITY
        ) from exc


def _meta_item(meta: SessionMeta) -> SessionMetaItem:
    return SessionMetaItem(
        id=meta.id,
        title=meta.title,
        created_at=meta.created_at,
        updated_at=meta.updated_at,
        model_ref=meta.model_ref,
        scope=meta.scope,
        message_count=meta.message_count,
        origin=meta.origin.value,
        forked_from=meta.forked_from,
    )


def _detail(session: Session) -> SessionDetailResponse:
    return SessionDetailResponse(
        meta=_meta_item(session.meta),
        messages=[SessionMessageItem(**message_payload(message)) for message in session.messages],
        summary=session.summary,
    )


async def list_sessions() -> SessionListResponse:
    """Return every session's metadata, newest first."""
    return SessionListResponse(
        sessions=[
            _meta_item(meta)
            for meta in await asyncio.to_thread(_store().list, origins=HUMAN_ORIGINS)
        ]
    )


async def get_session(session_id: str) -> SessionDetailResponse:
    """Return a session's metadata and transcript, or 404 if unknown."""
    with _session_errors():
        return _detail(await asyncio.to_thread(_store().get, session_id))


async def get_session_markdown(session_id: str) -> SessionMarkdown:
    """Return a session as a markdown document with its file name, or 404 if unknown."""
    with _session_errors():
        session = await asyncio.to_thread(_store().get, session_id)
        return SessionMarkdown(
            filename=default_export_name(session.meta), markdown=session_markdown(session)
        )


async def create_session(data: SessionCreateRequest) -> SessionDetailResponse:
    """Start a new conversation and return it (empty transcript, no summary)."""
    store = _store()
    with _session_errors():
        session_id = await asyncio.to_thread(
            partial(
                store.create, model_ref=data.model_ref, scope=data.scope, origin=SessionOrigin.HTTP
            )
        )
        return _detail(await asyncio.to_thread(store.get, session_id))


async def add_session_message(
    session_id: str, data: SessionMessageCreateRequest
) -> SessionDetailResponse:
    """Append one turn to a conversation and return it, 404 if unknown, 422 for a
    locator lilbee never writes."""
    refs = data.source_refs
    try:
        message = posted_message(
            data.role,
            data.content,
            data.sources,
            None
            if refs is None
            else [StoredSourceRef(r.source, r.citation_number, r.locator) for r in refs],
        )
    except LocatorError as exc:
        raise ClientException(
            detail=client_text(exc), status_code=HTTP_422_UNPROCESSABLE_ENTITY
        ) from exc
    store = _store()
    with _session_errors():
        await asyncio.to_thread(
            partial(store.add_message, session_id, message, surface=SessionOrigin.HTTP)
        )
        return _detail(await asyncio.to_thread(store.get, session_id))


async def fork_session(session_id: str, data: SessionForkRequest | None) -> SessionDetailResponse:
    """Copy a conversation's leading messages into a new one and return it."""
    message_count = data.message_count if data is not None else None
    store = _store()
    with _session_errors():
        fork_id = await asyncio.to_thread(
            partial(store.fork, session_id, message_count=message_count, origin=SessionOrigin.HTTP)
        )
        return _detail(await asyncio.to_thread(store.get, fork_id))


async def claim_session(session_id: str) -> SessionDetailResponse:
    """Claim a conversation for the HTTP surface, or 404 if unknown."""
    store = _store()
    with _session_errors():
        await asyncio.to_thread(store.transfer, session_id, SessionOrigin.HTTP)
        return _detail(await asyncio.to_thread(store.get, session_id))


async def set_session_summary(
    session_id: str, data: SessionSummaryRequest
) -> SessionDetailResponse:
    """Replace a conversation's compaction summary, or 404 if unknown."""
    store = _store()
    with _session_errors():
        await asyncio.to_thread(store.set_summary, session_id, data.summary)
        return _detail(await asyncio.to_thread(store.get, session_id))


async def rename_session(session_id: str, title: str) -> SessionRenameResponse:
    """Rename a session, or 404 if unknown."""
    with _session_errors():
        await asyncio.to_thread(_store().set_title, session_id, title, TitleSource.CUSTOM)
    return SessionRenameResponse(id=session_id, title=title)


async def delete_session(session_id: str) -> SessionDeleteResponse:
    """Delete a session, or 404 if unknown."""
    with _session_errors():
        await asyncio.to_thread(_store().delete, session_id)
    return SessionDeleteResponse(id=session_id, deleted=True)
