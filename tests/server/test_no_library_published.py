"""The OpenAPI schema publishes the routes that answer without an open library."""

from __future__ import annotations

import asyncio
import re
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
from litestar import Litestar, Router, get
from litestar.handlers import HTTPRouteHandler
from litestar.routes import HTTPRoute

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
    for route in app.routes:
        if not isinstance(route, HTTPRoute):
            continue
        for method, (handler, _model) in route.route_handler_map.items():
            if str(method) not in BODYLESS_METHODS:
                routes[(str(method), _template(route.path))] = handler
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
    for route in sorted(PATH_BYPASSED):
        assert _operation(schema, route).get(NO_LIBRARY_EXTENSION) is True, route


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
    )
    paths = app.openapi_schema.to_schema()["paths"]
    assert paths["/nested/free"]["get"][NO_LIBRARY_EXTENSION] is True
    assert NO_LIBRARY_EXTENSION not in paths["/waits"]["get"]
    assert NO_LIBRARY_EXTENSION not in paths["/plain"]["get"]
