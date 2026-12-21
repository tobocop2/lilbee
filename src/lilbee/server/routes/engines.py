"""Engine choice routes: read the engine of each role and write the choice."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import asdict
from typing import TypeVar

from litestar import delete, get, post, put
from litestar.connection import ASGIConnection
from litestar.exceptions import HTTPException
from litestar.handlers.base import BaseRouteHandler
from litestar.params import FromPath, FromQuery
from litestar.response import Stream

import lilbee.app.engine_service as service
from lilbee.catalog.refs import canonical_ref
from lilbee.core.config import cfg
from lilbee.runtime.progress import SseErrorCode
from lilbee.server.handlers.engines import (
    EngineInstallRunningError,
    EngineUpdateRunningError,
    cancel_engine_install,
    cancel_engine_update,
    engine_install_stream,
    engine_update_stream,
    installed_response,
    updated_response,
)
from lilbee.server.handlers.sse import SSE_MEDIA_TYPE
from lilbee.server.models import (
    EngineBuildsResponse,
    EngineChoicesResponse,
    EngineChosenResponse,
    EngineInstallBody,
    EngineInstallCancelBody,
    EngineInstallCancelResponse,
    EngineInstalledResponse,
    EngineOptionResponse,
    EngineOptionsResponse,
    EnginePreferBody,
    EngineRemovedResponse,
    EngineRoleResponse,
    EngineRolesResponse,
    EngineRowResponse,
    EngineRowsResponse,
    EngineUpdateBody,
    EngineUpdateCancelBody,
    EngineUpdateCancelResponse,
    EngineUpdatedResponse,
    EngineUseBody,
)
from lilbee.server.route_names import name_damaged_folders, name_routes

_T = TypeVar("_T")
_HTTP_BAD_REQUEST = 400
_HTTP_NOT_FOUND = 404
_HTTP_CONFLICT = 409
_HTTP_UNPROCESSABLE = 422
_HTTP_UNAVAILABLE = 503


async def _call(action: Callable[[], _T]) -> _T:
    """Run a service call off the loop; a refusal is a 422, a failed save or apply a 503."""
    try:
        return await asyncio.to_thread(action)
    except service.EngineInstallRefusedError as exc:
        raise HTTPException(
            status_code=_HTTP_UNPROCESSABLE,
            detail=str(exc),
            extra={"code": SseErrorCode.ENGINE_INSTALL_REFUSED},
        ) from exc
    except service.EngineRefusedError as exc:
        raise HTTPException(status_code=_HTTP_UNPROCESSABLE, detail=str(exc)) from exc
    except service.EmbedConfirmRequiredError as exc:
        raise HTTPException(
            status_code=_HTTP_CONFLICT,
            detail=f"{exc} Send confirm_embed_change: true to confirm.",
            extra={
                "code": service.CONFIRM_CODE,
                "library": exc.library,
                "documents": exc.documents,
            },
        ) from exc
    except service.EngineNotSavedError as exc:
        raise HTTPException(status_code=_HTTP_UNAVAILABLE, detail=str(exc)) from exc
    except service.EngineNotAppliedError as exc:
        raise HTTPException(
            status_code=_HTTP_UNAVAILABLE,
            detail=str(exc),
            extra={"code": service.NOT_APPLIED_CODE, "saved": True},
        ) from exc


def _require_engines_enabled(_connection: ASGIConnection, _handler: BaseRouteHandler) -> None:
    """Refuse a write while allow_http_engines is off. A guard runs before the body is parsed."""
    if not cfg.allow_http_engines:
        raise HTTPException(status_code=_HTTP_CONFLICT, detail=service.http_refused_message())


#: Route option that tells the library-open middleware this route never reads the library.
NO_LIBRARY_KEY = "no_library"


@get("/api/engines", opt={NO_LIBRARY_KEY: True})
async def engine_builds_route() -> EngineBuildsResponse:
    """The engine builds installed beside the models."""
    view = await _call(service.engine_list)
    return EngineBuildsResponse.model_validate(name_damaged_folders(view.payload(), name_routes))


@get("/api/engines/options", opt={NO_LIBRARY_KEY: True})
async def engine_options_route(model: FromQuery[str]) -> EngineOptionsResponse:
    """The engines a model can run on, for the engine picker. The model is a query parameter."""
    view = await _call(lambda: service.model_engines(model))
    return EngineOptionsResponse(
        model=view.model,
        format=view.format,
        saved=view.saved,
        auto_now=view.auto_now,
        options=[EngineOptionResponse.model_validate(asdict(row)) for row in view.options],
    )


@delete(
    "/api/engines/{engine:str}/{version:str}/{backend:str}",
    status_code=200,
    guards=[_require_engines_enabled],
)
async def engine_remove_route(
    engine: FromPath[str],
    version: FromPath[str],
    backend: FromPath[str],
    confirm_embed_change: FromQuery[bool] = False,
) -> EngineRemovedResponse:
    """Remove one installed engine build. Refused unless allow_http_engines is enabled.

    A build that the embedder runs on answers 409 until confirm_embed_change is true.
    """
    removed = await _call(
        lambda: service.remove_build(engine, version, backend, confirmed=confirm_embed_change)
    )
    return EngineRemovedResponse(removed=removed)


@get("/api/engines/roles", opt={NO_LIBRARY_KEY: True})
async def engine_roles_route() -> EngineRolesResponse:
    """The engine of every role, with the notice for a role that fell back or has none."""
    views = await _call(service.roles)
    return EngineRolesResponse(
        roles=[
            EngineRoleResponse(
                role=v.role,
                model=v.model,
                format=v.format,
                engine=v.engine,
                notice=name_routes(v.notice) if v.notice else v.notice,
            )
            for v in views
        ]
    )


@put("/api/engines/roles/{role:str}", status_code=200, guards=[_require_engines_enabled])
async def engine_use_route(role: FromPath[str], data: EngineUseBody) -> EngineChosenResponse:
    """Choose the engine for the model of one role. Refused unless allow_http_engines is enabled."""
    try:
        parsed = service.parse_role(role)
    except service.EngineRefusedError as exc:
        raise HTTPException(status_code=_HTTP_BAD_REQUEST, detail=str(exc)) from exc
    chosen = await _call(
        lambda: service.use_for_role(
            parsed, data.model, data.engine, confirmed=data.confirm_embed_change
        )
    )
    return EngineChosenResponse(engine=chosen)


@get("/api/engines/choices", opt={NO_LIBRARY_KEY: True})
async def engine_choices_route() -> EngineChoicesResponse:
    """The preferred engine and the engine saved for each model."""
    preferred, models = await _call(service.engine_choices)
    return EngineChoicesResponse(preferred_engine=preferred, models=models)


@get("/api/engines/rows", opt={NO_LIBRARY_KEY: True})
async def engine_rows_route() -> EngineRowsResponse:
    """The rows of the engine table: each build, the bundled engine and each missing engine."""
    rows = await _call(service.engine_rows)
    return EngineRowsResponse(rows=[EngineRowResponse.model_validate(asdict(row)) for row in rows])


@put("/api/engines/models", status_code=200, guards=[_require_engines_enabled])
async def engine_use_model_route(data: EngineUseBody) -> EngineChosenResponse:
    """Choose the engine for any model, with no role named.

    Refused unless allow_http_engines is enabled. The engine ``auto`` removes the choice.
    """
    chosen = await _call(
        lambda: service.use(canonical_ref(data.model), data.engine, data.confirm_embed_change)
    )
    return EngineChosenResponse(engine=chosen)


@post("/api/engines/install", status_code=200, guards=[_require_engines_enabled])
async def engine_install_route(data: EngineInstallBody) -> EngineInstalledResponse:
    """Install an engine build from its pack. Refused unless allow_http_engines is enabled."""
    built = await _call(lambda: service.install(data.engine))
    return installed_response(built)


@post("/api/engines/update", status_code=200, guards=[_require_engines_enabled])
async def engine_update_route(data: EngineUpdateBody) -> EngineUpdatedResponse:
    """Update installed engine builds to the newest pack. Refused unless allow_http_engines is on.

    The body names one engine, or none to update every engine. A build that the embedder
    runs on answers 409 until confirm_embed_change is true.
    """
    changed = await _call(lambda: service.update(data.engine, confirmed=data.confirm_embed_change))
    return updated_response(changed)


@post(
    "/api/engines/update/stream",
    media_type=SSE_MEDIA_TYPE,
    status_code=200,
    guards=[_require_engines_enabled],
)
async def engine_update_stream_route(data: EngineUpdateBody) -> Stream:
    """Update installed engine builds and stream the progress. Refused unless allow_http_engines.

    The body names one engine, or none to update every engine. The events are ``progress``,
    ``retry``, then ``done`` or ``error``. A refusal inside the update arrives as an ``error``
    event. An unknown engine answers 422, and a change of the embedder answers 409 until
    confirm_embed_change is true. Answers 409 while an update of the engine runs.
    """
    await _call(lambda: service.check_update(data.engine, data.confirm_embed_change))
    try:
        stream = engine_update_stream(data.engine, data.confirm_embed_change)
    except EngineUpdateRunningError as exc:
        raise HTTPException(status_code=_HTTP_CONFLICT, detail=str(exc)) from exc
    return Stream(stream, status_code=200)


@post("/api/engines/update/cancel", status_code=200, guards=[_require_engines_enabled])
async def engine_update_cancel_route(
    data: EngineUpdateCancelBody,
) -> EngineUpdateCancelResponse:
    """Stop an engine update. Refused unless allow_http_engines is enabled.

    The body names the engine of the update, or none for the update of every engine. The
    stream of the update ends with a ``done`` event that carries ``cancelled``. Answers 404
    when no such update runs.
    """
    if not cancel_engine_update(data.engine):
        what = "every engine" if data.engine is None else f"the engine '{data.engine}'"
        raise HTTPException(
            status_code=_HTTP_NOT_FOUND, detail=f"No update of {what} is running"
        )
    return EngineUpdateCancelResponse(engine=data.engine, cancelling=True)


@post(
    "/api/engines/install/stream",
    media_type=SSE_MEDIA_TYPE,
    status_code=200,
    guards=[_require_engines_enabled],
)
async def engine_install_stream_route(data: EngineInstallBody) -> Stream:
    """Install an engine build and stream its progress. Refused unless allow_http_engines is on.

    The events are ``progress``, ``retry``, then ``done`` or ``error``. A refusal inside the
    install arrives as an ``error`` event. Answers 409 while an install of the engine runs.
    """
    try:
        stream = engine_install_stream(data.engine)
    except EngineInstallRunningError as exc:
        raise HTTPException(status_code=_HTTP_CONFLICT, detail=str(exc)) from exc
    return Stream(stream, status_code=200)


@post("/api/engines/install/cancel", status_code=200, guards=[_require_engines_enabled])
async def engine_install_cancel_route(
    data: EngineInstallCancelBody,
) -> EngineInstallCancelResponse:
    """Stop the install of an engine. Refused unless allow_http_engines is enabled.

    The stream of the install ends with a ``done`` event that carries ``cancelled``.
    Answers 404 when no install of the engine runs.
    """
    if not cancel_engine_install(data.engine):
        raise HTTPException(
            status_code=_HTTP_NOT_FOUND,
            detail=f"No install of the engine '{data.engine}' is running",
        )
    return EngineInstallCancelResponse(engine=data.engine, cancelling=True)


@put("/api/engines/preferred", status_code=200, guards=[_require_engines_enabled])
async def engine_prefer_route(data: EnginePreferBody) -> EngineChosenResponse:
    """Set the global engine preference. Refused unless allow_http_engines is enabled."""
    chosen = await _call(lambda: service.prefer(data.engine, data.confirm_embed_change))
    return EngineChosenResponse(engine=chosen)
