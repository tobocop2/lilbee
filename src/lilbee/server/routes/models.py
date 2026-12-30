"""Model management route handlers: catalog, installed, pull, show, delete, set.

Every route needs the token: the reads describe what the user has installed
and what their machine fits, which is host inventory.
"""

from __future__ import annotations

from typing import Annotated

from litestar import delete, get, post, put
from litestar.exceptions import HTTPException
from litestar.params import FromQuery, Parameter, QueryParameter
from litestar.response import Stream
from pydantic import BaseModel

from lilbee.catalog.types import HubReadError, ModelSource, ModelTask
from lilbee.core.client_text import client_text
from lilbee.modelhub.role_validator import TaskMismatchError
from lilbee.server import handlers
from lilbee.server.handlers import ModelsResponse, format_task_mismatch
from lilbee.server.handlers.sse import SSE_MEDIA_TYPE
from lilbee.server.models import (
    ExternalModelsResponse,
    ModelsCatalogResponse,
    ModelsDeleteResponse,
    ModelsInstalledResponse,
    ModelsShowResponse,
    SetModelRequest,
    SetModelResponse,
    ShowModelRequest,
)
from lilbee.server.routes.engines import NO_LIBRARY_KEY


def _task_mismatch_detail(exc: ValueError) -> str:
    """Format a 422 detail string, expanding TaskMismatchError into HTTP guidance."""
    if isinstance(exc, TaskMismatchError):
        return format_task_mismatch(exc.ref, exc.entry_task, exc.expected_task)
    return client_text(exc)


class PullRequest(BaseModel):
    """Request body for /api/models/pull."""

    model: str
    source: str = ModelSource.NATIVE.value
    allow_unsupported: bool = False


@get("/api/models", opt={NO_LIBRARY_KEY: True})
async def models_list_route() -> ModelsResponse:
    """Available chat, embedding, vision, and reranker models."""
    return await handlers.list_models()


@get("/api/models/external", opt={NO_LIBRARY_KEY: True})
async def models_external_route() -> ExternalModelsResponse:
    """Discover models available from the configured external provider."""
    return await handlers.list_external_models()


@put("/api/models/chat")
async def models_set_chat_route(data: SetModelRequest) -> SetModelResponse:
    """Switch the active chat model used for RAG answers."""
    try:
        return await handlers.set_chat_model(model=data.model)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=_task_mismatch_detail(exc)) from exc


@put("/api/models/embedding")
async def models_set_embedding_route(data: SetModelRequest) -> SetModelResponse:
    """Switch the active embedding model."""
    try:
        return await handlers.set_embedding_model(model=data.model)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=_task_mismatch_detail(exc)) from exc


@put("/api/models/vision")
async def models_set_vision_route(data: SetModelRequest) -> SetModelResponse:
    """Switch the active vision model for scanned PDF OCR. Empty falls back to Tesseract."""
    try:
        return await handlers.set_vision_model(model=data.model)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=_task_mismatch_detail(exc)) from exc


@put("/api/models/reranker")
async def models_set_reranker_route(data: SetModelRequest) -> SetModelResponse:
    """Switch the active reranker model. Empty disables reranking."""
    try:
        return await handlers.set_reranker_model(model=data.model)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=_task_mismatch_detail(exc)) from exc


@get("/api/models/catalog", opt={NO_LIBRARY_KEY: True})
async def models_catalog_route(
    task: FromQuery[str | None] = None,
    search: FromQuery[str] = "",
    size: FromQuery[str | None] = None,
    installed: FromQuery[bool | None] = None,
    featured: FromQuery[bool | None] = None,
    max_fit: FromQuery[str | None] = None,
    sort: FromQuery[str] = "featured",
    limit: Annotated[int, QueryParameter(ge=1, le=1000)] = 20,
    offset: Annotated[int, QueryParameter(ge=0)] = 0,
    source: FromQuery[str | None] = None,
) -> ModelsCatalogResponse:
    """Browse the model catalog with optional filters, applied before paging.

    ``max_fit`` is the worst hardware fit to return: ``fits``, ``tight``, or
    ``wont_run``. A row whose ``fit`` is null was not judged yet, and ``max_fit``
    keeps it. ``source`` keeps one row source, e.g. ``native`` for local
    GGUF rows only.
    """
    try:
        return await handlers.models_catalog(
            task=task,
            search=search,
            size=size,
            installed=installed,
            featured=featured,
            max_fit=max_fit,
            sort=sort,
            limit=limit,
            offset=offset,
            source=source,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=client_text(exc)) from exc
    except HubReadError as exc:
        raise HTTPException(status_code=502, detail=client_text(exc)) from exc


@get("/api/models/installed", opt={NO_LIBRARY_KEY: True})
async def models_installed_route(task: FromQuery[str | None] = None) -> ModelsInstalledResponse:
    """List installed models with source, task, size and display name; ``task`` keeps one role."""
    try:
        parsed_task = ModelTask(task) if task else None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=client_text(exc)) from exc
    return await handlers.models_installed(task=parsed_task)


@post("/api/models/pull", status_code=200, media_type=SSE_MEDIA_TYPE)
async def models_pull_route(data: PullRequest) -> Stream:
    """Pull a model with streaming SSE progress events.

    Progress and done events of a native pull carry ``format``, the weight format, and
    ``engine``, the engine that runs it (null when none does). A native pull sets
    the model of an empty role, and the done event names it in ``role_set``.
    """
    # Validate before opening the stream so an unsupported arch is a real 409, not
    # an in-stream abort after the 200 SSE headers have flushed. An unknown source
    # is a client error (422), mirroring the catalog route, not a 500.
    try:
        await handlers.enforce_pull_arch_compat(
            data.model, source=data.source, allow_unsupported=data.allow_unsupported
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=client_text(exc)) from exc
    return Stream(
        handlers.models_pull(
            data.model, source=data.source, allow_unsupported=data.allow_unsupported
        ),
        media_type=SSE_MEDIA_TYPE,
    )


@post("/api/models/show", status_code=200)
async def models_show_route(data: ShowModelRequest) -> ModelsShowResponse:
    """Get a model's facts, its file metadata and, on request, part of its description."""
    return await handlers.models_show(model=data.model, description_part=data.description_part)


# OpenAPI writes ``{model:path}`` as ``{model}``, the same as a one-segment param.
# The format tells a client that the ref can span segments, as ``org/repo/m.gguf`` does.
ModelRefPath = Annotated[str, Parameter(schema_extra={"format": "path"})]


@delete("/api/models/{model:path}", status_code=200)
async def models_delete_route(
    model: ModelRefPath, source: FromQuery[str] = ModelSource.NATIVE.value
) -> ModelsDeleteResponse:
    """Delete a model from the specified source.

    The files that lilbee downloaded for it go, even when another program uses
    them. ``kept_files`` holds the full path of each file that stays.

    The ref holds slashes (``org/repo/model.gguf``), so the path parameter spans
    segments; Litestar hands it over with a leading slash, which is dropped here.
    """
    try:
        return await handlers.models_delete(model.lstrip("/"), source=source)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=client_text(exc)) from exc
