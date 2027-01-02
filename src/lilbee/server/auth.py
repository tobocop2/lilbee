"""The two server keys, the middleware that checks them and the guard that refuses agents."""

from __future__ import annotations

import hmac
import json
import logging
import secrets
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from litestar import Router
from litestar.connection import ASGIConnection
from litestar.exceptions import NotAuthorizedException, PermissionDeniedException
from litestar.handlers import BaseRouteHandler, HTTPRouteHandler
from litestar.plugins import InitPlugin
from litestar.routes import HTTPRoute
from litestar.types import ASGIApp, Receive, Scope, Send

if TYPE_CHECKING:
    from litestar.config.app import AppConfig

from lilbee.core.config import cfg
from lilbee.core.security import file_lock_or_warn, harden_private_file, write_private_text

log = logging.getLogger(__name__)

_TOKEN_BYTES = 32

_BOOT_LOCK_TIMEOUT_S = 30

# Character floor for a persisted token. secrets.token_urlsafe(n) base64url-encodes
# n bytes, so the entropy count is not a length: reusing _TOKEN_BYTES here accepted
# tokens roughly a quarter weaker than the ones this module mints.
_MIN_TOKEN_CHARS = len(secrets.token_urlsafe(_TOKEN_BYTES))

# Handler ``opt`` key of a route that is open to an agent; every other route refuses one.
AGENT_ALLOWED_KEY = "agent_allowed"

_AGENT_REFUSED = (
    "An agent cannot use this route. Use the lilbee tools at /mcp, or ask the person who runs "
    "lilbee to do this."
)

F = TypeVar("F", bound=Callable[..., Any])


class Caller(StrEnum):
    """Who sends a request, as its key tells."""

    PERSON = "person"
    AGENT = "agent"


class KeyField(StrEnum):
    """The field of server.json that holds the key of each caller."""

    PERSON = "token"
    AGENT = "agent_token"


@dataclass(frozen=True)
class _PersistedKeys:
    """The usable keys of a server.json; None for a key that is missing or malformed."""

    person: str | None = None
    agent: str | None = None


def _usable_key(value: object) -> str | None:
    """*value* when it has the shape of a key that this module mints, else None."""
    # server.json is untyped JSON, so a key can be any JSON value.
    if isinstance(value, str) and value.isascii() and len(value) >= _MIN_TOKEN_CHARS:
        return value
    return None


def _carries(auth_header: str, key: str) -> bool:
    """Whether *auth_header* is the bearer header of *key*, compared in constant time."""
    # As bytes: compare_digest raises on a str that is not ASCII.
    return hmac.compare_digest(auth_header.encode(), f"Bearer {key}".encode())


def refuse_agents(
    connection: ASGIConnection[Any, Any, Any, Any], handler: BaseRouteHandler
) -> None:
    """Guard of the whole app: refuse an agent unless *handler* carries the agent mark."""
    # A handler that checks the key itself leaves no caller in the scope.
    if connection.scope.get("auth") is not Caller.AGENT:
        return
    if not handler.opt.get(AGENT_ALLOWED_KEY, False):
        raise PermissionDeniedException(_AGENT_REFUSED)


# Route handlers AuthMiddleware skips, registered at import by the decorator
# below. A module-level set rather than an attribute on the function object,
# which mypy cannot see and would put a # type: ignore on every check.
_SELF_AUTHENTICATING_HANDLERS: set[Callable[..., Any]] = set()


def auth_checked_in_handler(fn: F) -> F:
    """Mark a route whose token check runs inside the handler, not in middleware.

    Not an exemption: the route must still reject an unauthenticated caller
    itself. ``refuse_agents`` does not see its caller either, so the route is open
    to an agent unless the handler refuses one. Only ``/v1/*`` uses this, to answer
    a bad token with the error envelope of its API instead of Litestar's 401 shape.
    ``test_every_route_is_authenticated`` holds the line.

    Must sit *below* the route decorator so it receives the raw function, which
    is what ``AuthMiddleware`` looks up via ``handler.fn``; stacked the other
    way the lookup misses. Enforced below.
    """
    if hasattr(fn, "fn"):
        raise TypeError(
            "@auth_checked_in_handler must be applied below the route decorator, "
            "so it sees the function rather than the route handler."
        )
    _SELF_AUTHENTICATING_HANDLERS.add(fn)
    return fn


def authenticates_itself(fn: Callable[..., Any]) -> bool:
    """True iff *fn* was decorated with :func:`auth_checked_in_handler`."""
    return fn in _SELF_AUTHENTICATING_HANDLERS


def server_json_path() -> Path:
    """Return the path to the server session file."""
    return cfg.data_dir / "server.json"


class SessionManager:
    """The key of the person, the key of the agents, and the file that holds both."""

    def __init__(self) -> None:
        self.token: str | None = None
        self.agent_token: str | None = None
        # False until load_or_generate() or disable() runs. validate() fails
        # closed while unset so an app served without its lifespan (or after
        # cleanup) never silently accepts unauthenticated mutating requests.
        self._initialized: bool = False

    def load_or_generate(self) -> str:
        """Load both persisted keys, mint what is missing, and return the person's key.

        A new person key always comes with a new agent key. Read and write happen
        under a file lock so concurrent boots converge on one pair: without it both
        see no file, both mint, and the last write rejects every client that read
        the other's file.
        """
        path = server_json_path()
        with file_lock_or_warn(path, _BOOT_LOCK_TIMEOUT_S):
            saved = self._read_persisted_keys(path)
            self.token = saved.person or secrets.token_urlsafe(_TOKEN_BYTES)
            self.agent_token = saved.agent or secrets.token_urlsafe(_TOKEN_BYTES)
            if saved == _PersistedKeys(self.token, self.agent_token):
                # The keys are reused indefinitely and the file can arrive
                # world-readable (backup, older release), so narrow on every load.
                harden_private_file(path)
            else:
                keys = {KeyField.PERSON: self.token, KeyField.AGENT: self.agent_token}
                write_private_text(path, json.dumps(keys))
            self._initialized = True
            return self.token

    def disable(self) -> None:
        """Explicitly turn auth off (test harness / embedded read-only use).

        Distinct from the uninitialized state: validate() accepts any request
        once disabled, but denies until either this or load_or_generate() runs.
        """
        self.token = None
        self.agent_token = None
        self._initialized = True

    @staticmethod
    def _read_persisted_keys(path: Path) -> _PersistedKeys:
        """Return the usable keys of *path*.

        Total by design: every way the file can be unusable returns no keys so the
        caller mints fresh ones. A corrupt server.json must never be the reason the
        server refuses to boot, since nothing would point the user at the file to
        delete.
        """
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            # A truncated write leaves bytes that are not valid UTF-8.
            return _PersistedKeys()
        # server.json is untyped JSON; another tool can leave any value in it.
        if not isinstance(data, dict):
            return _PersistedKeys()
        person = _usable_key(data.get(KeyField.PERSON))
        agent = _usable_key(data.get(KeyField.AGENT))
        # Equal keys would make every agent the person.
        if person is None or agent == person:
            agent = None
        return _PersistedKeys(person, agent)

    def cleanup(self) -> None:
        """Remove server.json on shutdown and reset to the uninitialized state."""
        self.token = None
        self.agent_token = None
        self._initialized = False
        path = server_json_path()
        try:
            path.unlink(missing_ok=True)
        except OSError:
            # A still-open handle on Windows makes unlink raise; the token is
            # already invalidated above and the file is rewritten on next boot.
            log.debug("Could not remove %s at shutdown.", path, exc_info=True)

    def validate(self, auth_header: str) -> Caller | None:
        """Return whose key *auth_header* carries, or None when it carries neither.

        Fails closed until initialized: a request reaching auth before the
        lifespan ran (or after cleanup) is denied rather than allowed.
        """
        if not self._initialized:
            raise NotAuthorizedException("Server authentication is not initialized")
        if self.token is None:
            return Caller.PERSON  # auth explicitly disabled via disable()
        if _carries(auth_header, self.token):
            return Caller.PERSON
        if self.agent_token is not None and _carries(auth_header, self.agent_token):
            return Caller.AGENT
        return None


# Singleton instance: used by AuthMiddleware and the app lifespan.
session_manager = SessionManager()


class AuthMiddleware:
    """Check the bearer key of every request and put its caller in the scope."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "")
        if method == "OPTIONS":
            await self.app(scope, receive, send)
            return

        handler = scope.get("route_handler")
        if handler and authenticates_itself(handler.fn):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        auth_header = headers.get(b"authorization", b"").decode("latin-1")
        caller = session_manager.validate(auth_header)
        if caller is None:
            raise NotAuthorizedException("Missing or invalid bearer token")
        scope["auth"] = caller
        await self.app(scope, receive, send)


BEARER_SCHEME = "bearerAuth"


def iter_http_handlers(handlers: Iterable[Any]) -> Iterator[HTTPRouteHandler]:
    """Yield every HTTP route handler under the given handlers and routers."""
    for handler in handlers:
        if isinstance(handler, Router):
            for route in handler.routes:
                if isinstance(route, HTTPRoute):
                    yield from iter_http_handlers(route.route_handlers)
        elif isinstance(handler, HTTPRouteHandler):
            yield handler


def _document_guard(handlers: Iterable[Any]) -> None:
    """Add the 401 and the bearer requirement to every handler, which all answer 401."""
    requirement: dict[str, list[str]] = {BEARER_SCHEME: []}
    for handler in iter_http_handlers(handlers):
        raises = list(handler.raises or [])
        if NotAuthorizedException not in raises:
            handler.raises = [*raises, NotAuthorizedException]
        security = list(handler.security or [])
        if requirement not in security:
            handler.security = [*security, requirement]


class GuardSchemaPlugin(InitPlugin):
    """Publish in the OpenAPI schema the bearer token every route requires."""

    def on_app_init(self, app_config: AppConfig) -> AppConfig:
        _document_guard(app_config.route_handlers)
        return app_config
