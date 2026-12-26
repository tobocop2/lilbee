"""The OpenAPI schema publishes the routes that answer without an open library."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
from litestar import Litestar, Router, get, post, route
from litestar.handlers import HTTPRouteHandler
from litestar.routes import HTTPRoute
from litestar.testing import TestClient

from lilbee.server import app as app_mod
from lilbee.server.app import create_app
from lilbee.server.no_library_schema import (
    NO_LIBRARY_EXTENSION,
    NoLibrarySchemaPlugin,
)
from lilbee.server.routes.engines import NO_LIBRARY_KEY

PATH_PARAM = re.compile(r"\{([^}:]+)(?::[^}]*)?\}")
BODYLESS_METHODS = {"HEAD", "OPTIONS"}
PATH_BYPASSED = {("GET", "/api/health"), ("GET", "/api/warm/stream"), ("POST", "/api/shutdown")}

Route = tuple[str, str]


def _template(path: str) -> str:
    return PATH_PARAM.sub(r"{\1}", path)


def _live_routes(app: Litestar) -> dict[Route, HTTPRouteHandler]:
    routes: dict[Route, HTTPRouteHandler] = {}
    for http_route in app.routes:
        if not isinstance(http_route, HTTPRoute):
            continue
        for method, (handler, _model) in http_route.route_handler_map.items():
            if str(method) not in BODYLESS_METHODS:
                routes[(str(method), _template(http_route.path))] = handler
    return routes


def _operation(schema: dict[str, Any], route: Route) -> dict[str, Any]:
    method, path = route
    operation: dict[str, Any] = schema["paths"][path][method.lower()]
    return operation


def _passes_while_closed(app: Litestar, route: Route, handler: HTTPRouteHandler) -> bool:
    store = SimpleNamespace(
        is_open=False, wait_for_open=lambda _seconds: False, upgrade_progress=lambda: None
    )
    reached: list[bool] = []

    async def next_app(scope: Any, receive: Any, send: Any) -> None:
        reached.append(True)

    async def send(message: Any) -> None:
        return None

    method, path = route
    concrete = PATH_PARAM.sub("x", path)
    scope = {
        "type": "http",
        "path": concrete,
        "raw_path": concrete.encode(),
        "method": method,
        "headers": [],
        "app": app,
        "route_handler": handler,
    }
    with mock.patch.object(app_mod, "peek_services", return_value=SimpleNamespace(store=store)):
        asyncio.run(app_mod._LibraryOpenWait()(next_app)(scope, None, send))
    return bool(reached)


@pytest.fixture(scope="module")
def built() -> tuple[Litestar, dict[Route, HTTPRouteHandler], dict[str, Any]]:
    app = create_app()
    return app, _live_routes(app), app.openapi_schema.to_schema()


def _marked(routes: dict[Route, HTTPRouteHandler]) -> set[Route]:
    return {route for route, handler in routes.items() if handler.opt.get(NO_LIBRARY_KEY)}


def test_every_marked_route_is_published_in_the_schema(built: Any) -> None:
    _app, routes, schema = built
    marked = _marked(routes)
    assert marked
    assert [
        r for r in sorted(marked) if _operation(schema, r).get(NO_LIBRARY_EXTENSION) is not True
    ] == []


def test_an_unmarked_route_carries_no_marker_in_the_schema(built: Any) -> None:
    _app, routes, schema = built
    unmarked = [r for r in sorted(routes) if r not in _marked(routes) and r[1] in schema["paths"]]
    assert unmarked
    assert [r for r in unmarked if NO_LIBRARY_EXTENSION in _operation(schema, r)] == []


def test_the_health_shutdown_and_warm_routes_are_published(built: Any) -> None:
    _app, routes, schema = built
    assert set(routes) >= PATH_BYPASSED
    for bypassed in sorted(PATH_BYPASSED):
        assert _operation(schema, bypassed).get(NO_LIBRARY_EXTENSION) is True, bypassed


def test_the_published_set_equals_the_set_the_middleware_passes(built: Any) -> None:
    app, routes, schema = built
    in_schema = {r for r in routes if r[1] in schema["paths"]}
    published = {r for r in in_schema if _operation(schema, r).get(NO_LIBRARY_EXTENSION) is True}
    passed = {r for r in in_schema if _passes_while_closed(app, r, routes[r])}
    assert published
    assert published == passed


def test_a_falsy_opt_value_is_not_published() -> None:
    @get("/free", opt={NO_LIBRARY_KEY: True})
    async def free() -> str:
        return "free"

    @get("/waits", opt={NO_LIBRARY_KEY: False})
    async def waits() -> str:
        return "waits"

    @get("/plain")
    async def plain() -> str:
        return "plain"

    app = Litestar(
        route_handlers=[Router("/nested", route_handlers=[free]), waits, plain],
        plugins=[NoLibrarySchemaPlugin()],
        logging_config=None,
    )
    paths = app.openapi_schema.to_schema()["paths"]
    assert paths["/nested/free"]["get"][NO_LIBRARY_EXTENSION] is True
    assert NO_LIBRARY_EXTENSION not in paths["/waits"]["get"]
    assert NO_LIBRARY_EXTENSION not in paths["/plain"]["get"]


NO_LIBRARY_PATHS = ("/api/health", "/api/warm/stream", "/api/shutdown")


@pytest.fixture
def closed_library_client() -> Iterator[TestClient[Litestar]]:
    store = SimpleNamespace(
        is_open=False, wait_for_open=lambda _seconds: False, upgrade_progress=lambda: None
    )
    with mock.patch.object(app_mod, "peek_services", return_value=SimpleNamespace(store=store)):
        yield TestClient(create_app())


@pytest.mark.parametrize("path", NO_LIBRARY_PATHS)
def test_options_on_a_no_library_route_answers_while_the_library_is_closed(
    closed_library_client: TestClient[Litestar], path: str
) -> None:
    response = closed_library_client.options(path)
    assert response.status_code == 204
    assert response.headers["Allow"]


@pytest.mark.parametrize("path", NO_LIBRARY_PATHS)
def test_head_on_a_no_library_route_is_not_held_while_the_library_is_closed(
    closed_library_client: TestClient[Litestar], path: str
) -> None:
    assert closed_library_client.head(path).status_code == 405


def test_options_on_a_route_that_needs_the_library_waits_then_answers_503(
    closed_library_client: TestClient[Litestar],
) -> None:
    response = closed_library_client.options("/api/documents")
    assert response.status_code == 503
    assert response.headers["Retry-After"]


def test_the_options_handler_of_every_published_route_passes_the_wait(built: Any) -> None:
    app, routes, schema = built
    published = {
        r[1]
        for r in routes
        if r[1] in schema["paths"] and _operation(schema, r).get(NO_LIBRARY_EXTENSION) is True
    }
    options = {
        _template(http_route.path): http_route.route_handler_map["OPTIONS"][0]
        for http_route in app.routes
        if isinstance(http_route, HTTPRoute)
    }
    assert published
    assert [p for p in sorted(published) if not options[p].opt.get(NO_LIBRARY_KEY)] == []
    assert options["/api/documents"].opt.get(NO_LIBRARY_KEY) is None


def test_the_added_options_handler_follows_a_route_with_a_published_handler() -> None:
    @get("/free", opt={NO_LIBRARY_KEY: True})
    async def free() -> str:
        return "free"

    @get("/mixed", opt={NO_LIBRARY_KEY: True})
    async def mixed_get() -> str:
        return "get"

    @post("/mixed")
    async def mixed_post() -> str:
        return "post"

    @route("/declared", http_method="OPTIONS")
    async def declared_options() -> str:
        return "options"

    app = Litestar(
        route_handlers=[free, mixed_get, mixed_post, declared_options], logging_config=None
    )
    app_mod._pass_added_options_handlers(app)
    options = {
        http_route.path: http_route.route_handler_map["OPTIONS"][0].opt.get(NO_LIBRARY_KEY)
        for http_route in app.routes
        if isinstance(http_route, HTTPRoute) and http_route.path in {"/free", "/mixed", "/declared"}
    }
    assert options == {"/free": True, "/mixed": True, "/declared": None}
