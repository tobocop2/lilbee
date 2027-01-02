"""Litestar application factory: imports routes from modules, creates app with lifespan."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import anyio.to_thread
from litestar import Litestar, MediaType, Request, Response
from litestar.config.cors import CORSConfig
from litestar.enums import HttpMethod
from litestar.exceptions import HTTPException, ValidationException
from litestar.exceptions.responses import create_exception_response
from litestar.middleware import ASGIMiddleware
from litestar.middleware.base import DefineMiddleware
from litestar.openapi import OpenAPIConfig
from litestar.openapi.spec import Components, SecurityScheme
from litestar.routes import HTTPRoute
from litestar.status_codes import HTTP_409_CONFLICT, HTTP_503_SERVICE_UNAVAILABLE

from lilbee.app import services as app_services
from lilbee.app.endpoints import MCP_PATH
from lilbee.app.services import (
    ServicesStoppingError,
    follow_config_long_running,
    get_services,
    logged_services_build,
    peek_services,
    wait_for_opens,
)
from lilbee.app.settings import client_config_failure_message, fill_empty_chat_model
from lilbee.app.version import get_version
from lilbee.core.client_text import client_text, client_words
from lilbee.core.config import cfg
from lilbee.core.config.context import request_config_scope
from lilbee.core.config.keys import PROVIDER_SWITCHING_KEYS
from lilbee.core.remedy import Worded
from lilbee.core.security import FileLockUnavailableError
from lilbee.core.settings import ReadOnlyConfigError
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.server_registry import ConfigReadError
from lilbee.runtime.lock import LibraryRefusedError
from lilbee.runtime.progress import LibraryUpgradeEvent
from lilbee.server.anthropic_api.errors import anthropic_error_body, anthropic_error_type
from lilbee.server.anthropic_api.routes import anthropic_router
from lilbee.server.auth import (
    BEARER_SCHEME,
    AuthMiddleware,
    GuardSchemaPlugin,
    refuse_agents,
    session_manager,
)
from lilbee.server.chat_completions_api.errors import (
    CompletionsErrorCode,
    completions_error_body,
    response_message,
)
from lilbee.server.chat_completions_api.routes import completions_router
from lilbee.server.content_disposition import CONTENT_DISPOSITION
from lilbee.server.mcp_mount import build_mcp_mount
from lilbee.server.no_library_schema import NoLibrarySchemaPlugin
from lilbee.server.provider_status import APP_ERROR_STATUSES, retry_after_headers
from lilbee.server.route_names import name_routes
from lilbee.server.routes import engines as engine_routes
from lilbee.server.routes import presets as preset_routes
from lilbee.server.routes.agent_config import (
    agent_config_index_route,
    agent_config_route,
)
from lilbee.server.routes.analyze import analyze_router
from lilbee.server.routes.crawl import crawl_route
from lilbee.server.routes.documents import (
    add_cancel_route,
    add_route,
    add_upload_route,
    documents_list_route,
    documents_remove_route,
    export_route,
    import_route,
    sync_route,
)
from lilbee.server.routes.general import (
    config_defaults_route,
    config_reset_route,
    config_route,
    config_schema_route,
    config_sources_route,
    config_update_route,
    health_route,
    shutdown_route,
    source_content_route,
    status_route,
    warm_stream_route,
)
from lilbee.server.routes.memory import (
    memories_list_route,
    memories_remember_route,
    memories_remove_route,
    memories_update_route,
)
from lilbee.server.routes.models import (
    models_catalog_route,
    models_delete_route,
    models_external_route,
    models_installed_route,
    models_list_route,
    models_pull_route,
    models_set_chat_route,
    models_set_embedding_route,
    models_set_reranker_route,
    models_set_vision_route,
    models_show_route,
)
from lilbee.server.routes.placement import (
    gpu_stats_stream_route,
    gpus_route,
    placement_clear_route,
    placement_preview_route,
    placement_route,
    placement_set_route,
)
from lilbee.server.routes.profiles import profiles_router
from lilbee.server.routes.search import (
    SEARCH_WARNINGS_HEADER,
    ask_route,
    ask_stream_route,
    chat_route,
    chat_stream_route,
    search_route,
)
from lilbee.server.routes.sessions import (
    session_add_message_route,
    session_claim_route,
    session_create_route,
    session_delete_route,
    session_fork_route,
    session_get_route,
    session_markdown_route,
    session_rename_route,
    session_set_summary_route,
    sessions_list_route,
)
from lilbee.server.routes.setup import (
    setup_crawler_route,
    setup_crawler_status_route,
)
from lilbee.server.validation_format import plain_validation
from lilbee.server.wiki import (
    wiki_build_route,
    wiki_citations_reverse_route,
    wiki_draft_accept_route,
    wiki_draft_diff_route,
    wiki_draft_reject_route,
    wiki_drafts_route,
    wiki_generate_route,
    wiki_index_route,
    wiki_lint_route,
    wiki_list_route,
    wiki_prune_route,
    wiki_read_route,
    wiki_status_route,
    wiki_stubs_route,
    wiki_synthesize_route,
    wiki_update_route,
    wiki_wipe_route,
)

if TYPE_CHECKING:
    from litestar.types import ASGIApp, Receive, Scope, Send

    from lilbee.retrieval.embedder import Embedder

log = logging.getLogger(__name__)


# Below this soft open-file limit a large agent fleet meets the limit as
# connection failures before it saturates the machine.
_FD_SOFT_LIMIT_NUDGE = 4096


def _warn_if_few_file_descriptors() -> None:
    """Log an advisory when the open-file limit is low enough to cap the agent fleet."""
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows has no resource module
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY or soft >= _FD_SOFT_LIMIT_NUDGE:
        return
    log.info(
        "Open-file limit is %d. Each connected agent holds a socket, so a large "
        "fleet will hit this before it saturates the machine; raise it with "
        "'ulimit -n %d' before starting the server (this shell allows up to %s).",
        soft,
        _FD_SOFT_LIMIT_NUDGE,
        "unlimited" if hard == resource.RLIM_INFINITY else hard,
    )


def _raise_thread_pool_ceiling() -> None:
    """Set anyio's shared thread-pool size to ``mcp_tool_threads``.

    Resizes anyio's own default limiter, not a private one, so every offload in
    the process is lifted (Litestar and MCP sync handlers included), not only ours.
    Must run on the server event loop, where the default limiter lives.
    """
    limiter = anyio.to_thread.current_default_thread_limiter()
    if limiter.total_tokens != cfg.mcp_tool_threads:
        limiter.total_tokens = cfg.mcp_tool_threads


class _ServerLoop:
    """Holds the running server's event loop so a config change off the loop can reach it.

    A settings write from a worker thread (the MCP handler) needs the loop to
    resize its thread pool there; nothing is held when no server runs (CLI/TUI).
    """

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None

    def set(self, loop: asyncio.AbstractEventLoop | None) -> None:
        self._loop = loop

    def running(self) -> asyncio.AbstractEventLoop | None:
        loop = self._loop
        return loop if loop is not None and not loop.is_closed() else None


_server_loop = _ServerLoop()


def reapply_thread_pool_ceiling() -> None:
    """Resize the running server's thread pool after ``mcp_tool_threads`` changes.

    Marshalled onto the server loop, so it is safe from the HTTP handler (on the
    loop) and the MCP handler (a worker thread) alike. With no server running the
    new value simply takes effect at the next start.
    """
    loop = _server_loop.running()
    if loop is not None:
        loop.call_soon_threadsafe(_raise_thread_pool_ceiling)


def _log_embedding_model_state(embedder: Embedder) -> None:
    """Report whether embeddings will work, without letting that check stop startup.

    A model that reports itself unavailable and one whose check raises both leave
    the server usable for everything that does not embed, so neither is fatal.
    """
    try:
        validated = embedder.validate_model()
    except Exception:
        log.warning("Failed to validate embedding model", exc_info=True)
        return
    if validated:
        log.info("Embedding model validated")
    elif cfg.embedding_model:
        log.warning(
            "Embedding model %s is unavailable; search and chat will run without embeddings",
            cfg.embedding_model,
        )
    # Unconfigured: validate_model already logged the one INFO line.


_UPGRADE_WAIT_SECONDS = 10.0
# How long a stopping server waits for the library open it started, beside the provider
# shutdown; an open still running then ends the process at once (exit_if_opens_remain).
_OPEN_EXIT_WAIT_SECONDS = 5.0
_UPGRADE_RETRY_AFTER_SECONDS = 10
_UPGRADING_MESSAGE = "lilbee is upgrading the library. Try again in a few seconds."
_OPENING_MESSAGE = "lilbee is opening the library. Try again in a few seconds."


def _upgrading_response(path: str, upgrade: LibraryUpgradeEvent | None) -> Response:
    """The 503 for a request that waited out the limit, in the error shape of its API.

    The text names the upgrade only when one runs. Every shape also carries the upgrade's
    progress, as health reports it.
    """
    code = CompletionsErrorCode.INTERNAL_ERROR
    message = _OPENING_MESSAGE if upgrade is None else _UPGRADING_MESSAGE
    body: dict[str, Any]
    if path.startswith("/v1/messages"):
        body = anthropic_error_body(anthropic_error_type(code), message)
    elif path.startswith("/v1/"):
        body = completions_error_body(code, message)
    else:
        body = {"status_code": 503, "detail": message}
    body["upgrade"] = None if upgrade is None else upgrade.model_dump(mode="json")
    return Response(
        body,
        status_code=503,
        headers={"Retry-After": str(_UPGRADE_RETRY_AFTER_SECONDS)},
        media_type=MediaType.JSON,
    )


class _LibraryOpenWait(ASGIMiddleware):
    """Hold a request up to 10 s for the library to open, then answer 503 with Retry-After.

    The wait runs off the loop, so an upgrade never blocks it. The limit sits under the
    15 s timeout of the Obsidian plugin, so the plugin shows the reason. Health, the warm
    stream and shutdown pass at once: health reports the upgrade. The engine list and
    roles routes never read the library, so they pass too. MCP tool calls wait
    for the library where they use it. A process with no services has no open to wait
    for, and the request passes without building them.
    """

    exclude_path_pattern = (f"^{MCP_PATH}(/.*)?$",)
    exclude_opt_key = engine_routes.NO_LIBRARY_KEY

    async def handle(self, scope: Scope, receive: Receive, send: Send, next_app: ASGIApp) -> None:
        services = peek_services()
        store = None if services is None else services.store
        if (
            store is not None
            and not store.is_open
            and not await asyncio.to_thread(store.wait_for_open, _UPGRADE_WAIT_SECONDS)
        ):
            response = _upgrading_response(scope["path"], store.upgrade_progress())
            await response.to_asgi_response(None, Request(scope, receive, send))(
                scope, receive, send
            )
            return
        await next_app(scope, receive, send)


class _ConfigFileReload(ASGIMiddleware):
    """Take what another process changed in config.toml before each request runs.

    The request then reads the Config published by its check, plus its own writes,
    while another request's check takes a later change. The MCP mount is served by
    this middleware too, so its server does not follow the file itself.
    """

    def __init__(self) -> None:
        # Built with the app; the engine's retry takes through it too.
        self._follower = follow_config_long_running(PROVIDER_SWITCHING_KEYS, keeper="the server")

    async def handle(self, scope: Scope, receive: Receive, send: Send, next_app: ASGIApp) -> None:
        await self._follower.take()
        with request_config_scope():
            await next_app(scope, receive, send)


def _start_services() -> None:
    """Build the services before the server serves; a failed build ends the startup.

    An empty chat model is filled first, so the services and the chat routes see the
    same model. The fill takes the first cloud model with an accepted API key, or else
    the first installed local model. A chat model that is set stays as set, and the
    embedding model is never swapped.
    """
    with logged_services_build(log):
        for notice in fill_empty_chat_model():
            log.info("%s", notice)
        services = get_services()
    log.info("LLM provider pre-loaded")
    _log_embedding_model_state(services.embedder)
    services.store.open_in_background()


@asynccontextmanager
async def _lifespan(app: Litestar) -> AsyncIterator[None]:
    """Pre-load LLM provider and embedding model on server startup."""
    _raise_thread_pool_ceiling()
    _server_loop.set(asyncio.get_running_loop())
    _warn_if_few_file_descriptors()
    session_manager.load_or_generate()

    try:
        _start_services()
        yield
    finally:
        _server_loop.set(None)
        session_manager.cleanup()
        # Terminate the provider's worker/fleet subprocesses so they don't
        # outlive the server (e.g. on parent-death shutdown in managed mode). The reset
        # clears the container, so the teardown at interpreter exit does not repeat this
        # and a stuck engine start is waited for once. The open wait starts first and runs
        # on its own thread beside it, so its bound counts from the same start. The reset
        # runs on this thread, so a second Ctrl-C ends a stuck teardown.
        opens = asyncio.get_running_loop().run_in_executor(
            None, wait_for_opens, _OPEN_EXIT_WAIT_SECONDS
        )
        try:
            app_services.reset_services()
        except Exception:
            # A failed shutdown must not leave the open wait unawaited.
            log.warning("A server shutdown step failed", exc_info=True)
        await _report_the_opens(opens)


async def _report_the_opens(opens: asyncio.Future[bool]) -> None:
    """Wait, within one bound, for every open; an open in LanceDB at exit aborts 3.12 on Linux."""
    if not await opens:
        log.warning(
            "The library is still opening after %.0f s; the server exits anyway.",
            _OPEN_EXIT_WAIT_SECONDS,
        )


def _json_error_response(request: Request, exc: Exception) -> Response:
    """Answer errors as JSON even on a route whose success media type is SSE.

    Litestar builds an error response with the route handler's media type, so a
    streaming route would label a JSON error body text/event-stream.

    An HTTP caller has no command line, so a command in the detail gets its route beside it.
    """
    if isinstance(exc, HTTPException):
        exc = HTTPException(
            status_code=exc.status_code,
            detail=name_routes(exc.detail),
            headers=exc.headers,
            extra=exc.extra,
        )
    response = create_exception_response(request, exc)
    response.media_type = MediaType.JSON
    return response


def _validation_error_response(request: Request, exc: ValidationException) -> Response:
    """Answer a body that fails validation as the JSON 400, with no internal class name."""
    return _json_error_response(request, plain_validation(exc))


def _unhandled_error_response(request: Request, exc: Exception) -> Response:
    """Log an unmapped failure, then answer it as the same JSON 500.

    Litestar's own handler logs nothing outside debug mode.
    """
    log.error("Unhandled error serving %s %s", request.method, request.url.path, exc_info=exc)
    return _json_error_response(request, exc)


def _provider_error_response(request: Request, exc: ProviderError) -> Response:
    """Answer an engine that is starting, missing or slow to start as 503.

    A bad request is 400 and a missing model is 404. Only a starting engine gets a
    Retry-After: another request to a slow engine starts the same launch again.
    """
    if exc.kind in (
        ProviderErrorKind.STARTING,
        ProviderErrorKind.WARM_TIMEOUT,
        ProviderErrorKind.ENGINE_MISSING,
    ):
        unavailable = HTTPException(
            status_code=HTTP_503_SERVICE_UNAVAILABLE,
            detail=response_message(exc),
            headers=retry_after_headers(exc.kind),
        )
        return _json_error_response(request, unavailable)
    status = APP_ERROR_STATUSES.get(exc.kind)
    if status is not None:
        return _json_error_response(
            request, HTTPException(status_code=status, detail=response_message(exc))
        )
    return _unhandled_error_response(request, exc)


def _config_locked_response(request: Request, exc: FileLockUnavailableError) -> Response:
    """Answer a config write that could not take its lock as a 503 with a plain message."""
    unavailable = HTTPException(
        status_code=HTTP_503_SERVICE_UNAVAILABLE,
        detail=client_config_failure_message(exc),
        headers=retry_after_headers(),
    )
    return _json_error_response(request, unavailable)


def _config_read_only_response(request: Request, exc: ReadOnlyConfigError) -> Response:
    """Answer a write to a read-only config.toml as a 503 with the shared refusal text.

    One handler for every route, so a route that writes config.toml cannot forget the arm.
    """
    unavailable = HTTPException(
        status_code=HTTP_503_SERVICE_UNAVAILABLE, detail=client_config_failure_message(exc)
    )
    return _json_error_response(request, unavailable)


def _library_refused_response(request: Request, exc: LibraryRefusedError) -> Response:
    """Answer a change that the library refuses as a 409; the log has the folder."""
    log.warning("The library refused %s %s: %s", request.method, request.url.path, exc)
    conflict = HTTPException(status_code=HTTP_409_CONFLICT, detail=client_words(exc))
    return _json_error_response(request, conflict)


def _services_stopping_response(request: Request, exc: ServicesStoppingError) -> Response:
    """Answer a request that lands after the engine stop began as a 503."""
    unavailable = HTTPException(
        status_code=HTTP_503_SERVICE_UNAVAILABLE,
        detail=client_text(exc),
        headers=retry_after_headers(),
    )
    return _json_error_response(request, unavailable)


def _config_unreadable_response(request: Request, exc: ConfigReadError) -> Response:
    """Answer a config.toml that cannot be read as a 503 with its text."""
    unavailable = HTTPException(status_code=HTTP_503_SERVICE_UNAVAILABLE, detail=client_text(exc))
    return _json_error_response(request, unavailable)


def _pass_added_options_handlers(app: Litestar) -> None:
    """Mark the OPTIONS handler litestar adds to a route that has a declared free handler."""
    for route in app.routes:
        if not isinstance(route, HTTPRoute):
            continue
        added = [h for h in route.route_handlers if set(h.http_methods) == {HttpMethod.OPTIONS}]
        declared = [h for h in route.route_handlers if h not in added]
        if any(h.opt.get(engine_routes.NO_LIBRARY_KEY) for h in declared):
            for handler in added:
                handler.opt[engine_routes.NO_LIBRARY_KEY] = True


# Worded.__str__ keeps its type, so Litestar's own str encoder would recurse.
TYPE_ENCODERS = {Worded: str.__str__}


def create_app() -> Litestar:
    """Create the Litestar application instance."""
    cors = CORSConfig(
        allow_origins=cfg.cors_origins,
        allow_origin_regex=cfg.cors_origin_regex,
        allow_methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
        allow_headers=["Content-Type", "Authorization"],
        expose_headers=[CONTENT_DISPOSITION, SEARCH_WARNINGS_HEADER],
    )
    mcp_route, mcp_session_lifespan = build_mcp_mount()
    app = Litestar(
        lifespan=[_lifespan, mcp_session_lifespan],
        logging_config=None,
        type_encoders=TYPE_ENCODERS,
        middleware=[DefineMiddleware(AuthMiddleware), _LibraryOpenWait(), _ConfigFileReload()],
        guards=[refuse_agents],
        exception_handlers={
            HTTPException: _json_error_response,
            ValidationException: _validation_error_response,
            FileLockUnavailableError: _config_locked_response,
            ConfigReadError: _config_unreadable_response,
            ReadOnlyConfigError: _config_read_only_response,
            ServicesStoppingError: _services_stopping_response,
            LibraryRefusedError: _library_refused_response,
            ProviderError: _provider_error_response,
            Exception: _unhandled_error_response,
        },
        route_handlers=[
            mcp_route,
            health_route,
            warm_stream_route,
            status_route,
            shutdown_route,
            config_route,
            config_defaults_route,
            config_reset_route,
            config_schema_route,
            config_sources_route,
            config_update_route,
            source_content_route,
            search_route,
            ask_route,
            ask_stream_route,
            chat_route,
            chat_stream_route,
            completions_router,
            anthropic_router,
            sync_route,
            add_route,
            add_upload_route,
            add_cancel_route,
            models_list_route,
            models_external_route,
            models_set_chat_route,
            models_set_embedding_route,
            models_set_vision_route,
            models_set_reranker_route,
            models_catalog_route,
            models_installed_route,
            models_pull_route,
            models_show_route,
            models_delete_route,
            documents_list_route,
            documents_remove_route,
            memories_list_route,
            memories_remember_route,
            memories_update_route,
            memories_remove_route,
            sessions_list_route,
            session_get_route,
            session_markdown_route,
            session_create_route,
            session_add_message_route,
            session_fork_route,
            session_claim_route,
            session_set_summary_route,
            session_rename_route,
            session_delete_route,
            export_route,
            import_route,
            profiles_router,
            analyze_router,
            placement_route,
            placement_preview_route,
            placement_set_route,
            placement_clear_route,
            gpus_route,
            gpu_stats_stream_route,
            engine_routes.engine_builds_route,
            engine_routes.engine_options_route,
            engine_routes.engine_remove_route,
            engine_routes.engine_roles_route,
            engine_routes.engine_use_route,
            engine_routes.engine_use_model_route,
            engine_routes.engine_choices_route,
            engine_routes.engine_rows_route,
            engine_routes.engine_prefer_route,
            engine_routes.engine_install_route,
            engine_routes.engine_install_stream_route,
            engine_routes.engine_install_cancel_route,
            preset_routes.presets_list_route,
            preset_routes.presets_add_route,
            preset_routes.presets_edit_route,
            preset_routes.presets_remove_route,
            crawl_route,
            agent_config_index_route,
            agent_config_route,
            setup_crawler_route,
            setup_crawler_status_route,
            wiki_list_route,
            wiki_read_route,
            wiki_drafts_route,
            wiki_draft_diff_route,
            wiki_draft_accept_route,
            wiki_draft_reject_route,
            wiki_citations_reverse_route,
            wiki_lint_route,
            wiki_prune_route,
            wiki_index_route,
            wiki_stubs_route,
            wiki_generate_route,
            wiki_wipe_route,
            wiki_build_route,
            wiki_update_route,
            wiki_status_route,
            wiki_synthesize_route,
        ],
        request_max_body_size=10 * 1024 * 1024,
        cors_config=cors,
        openapi_config=OpenAPIConfig(
            title="lilbee",
            description="Local knowledge base REST API",
            version=get_version(),
            path="/schema",
            components=Components(
                security_schemes={BEARER_SCHEME: SecurityScheme(type="http", scheme="bearer")}
            ),
        ),
        plugins=[GuardSchemaPlugin(), NoLibrarySchemaPlugin()],
    )
    _pass_added_options_handlers(app)
    return app
