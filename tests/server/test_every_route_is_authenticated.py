"""No HTTP route answers a caller without a key, and an agent reaches only the marked ones.

Middleware covers everything, so a new route is authenticated by default. The
only way out is the registry below, and anything in it must prove it checks
the key itself. A new route also refuses the key of an agent until it carries
the mark that opens it.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest
from litestar.testing import TestClient

from lilbee.app import services as svc_mod
from lilbee.app.endpoints import MCP_PATH
from lilbee.core.config import cfg
from lilbee.server.app import create_app
from lilbee.server.auth import AGENT_ALLOWED_KEY, authenticates_itself, session_manager
from tests.conftest import make_mock_services

OPENAI, ANTHROPIC = "openai", "anthropic"

# Routes whose key check runs inside the handler instead of in middleware, with the
# API whose error envelope a bad key gets. The guard for agents does not see their
# caller, so both keys open them. Listed by hand: a new handler with its own check
# fails here until somebody decides that an agent can use it.
SELF_AUTHENTICATING = {
    ("GET", "/v1/models"): OPENAI,
    ("POST", "/v1/chat/completions"): OPENAI,
    ("POST", "/v1/messages"): ANTHROPIC,
    ("POST", "/v1/messages/count_tokens"): ANTHROPIC,
}
# Routes that carry the mark that opens them to an agent.
OPEN_TO_AGENTS = {("GET", "/api/health"), ("ASGI", MCP_PATH)}

MCP_INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}

NO_KEY: dict[str, str] = {}


@pytest.fixture()
def client(tmp_path):
    snapshot = cfg.model_copy()
    cfg.data_root = tmp_path
    cfg.data_dir = tmp_path / "data"
    cfg.wiki = True
    svc_mod.set_services(make_mock_services())
    # The MCP mount answers the local hosts only.
    with TestClient(app=create_app(), base_url="http://127.0.0.1:8000") as c:
        yield c
    svc_mod.set_services(None)
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


def _bearer(key: str | None) -> dict[str, str]:
    assert key
    return {"Authorization": f"Bearer {key}"}


def _get_with_raw_headers(app, path: str, headers: list[tuple[str, str]]) -> httpx.Response:
    """GET *path* with a repeated header sent twice; TestClient joins it into one value."""

    async def get() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as raw:
            return await raw.get(path, headers=headers)

    return asyncio.run(get())


def _handlers(app) -> dict[tuple[str, str], object]:
    """Every handler the app serves by (method, path); a mount has the method ASGI."""
    found: dict[tuple[str, str], object] = {}
    for route in app.routes:
        if hasattr(route, "route_handler"):
            found["ASGI", route.path] = route.route_handler
            continue
        for handler in route.route_handlers:
            for method in handler.http_methods:
                found[str(method), route.path] = handler
    return found


def _http_routes(app) -> list[tuple[str, str]]:
    """Every (method, path) that a plain request reaches, the schema pages included."""
    return sorted(key for key in _handlers(app) if key[0] not in ("ASGI", "OPTIONS"))


def _concrete(path: str) -> str:
    """Fill path params with a value that will 404, not 401, if auth passes."""
    return "/".join("x" if part.startswith("{") else part for part in path.split("/"))


def _unlike(client, headers: dict[str, str], status: int) -> list[str]:
    """The routes that middleware covers and that do not answer *headers* with *status*."""
    answered = []
    for method, path in _http_routes(client.app):
        if (method, path) in SELF_AUTHENTICATING:
            continue
        if status == 403 and (method, path) in OPEN_TO_AGENTS:
            continue
        resp = client.request(method, _concrete(path), json={}, headers=headers)
        if resp.status_code != status:
            answered.append(f"{method} {path} -> {resp.status_code}")
    return answered


class TestNoRouteAnswersWithoutAKey:
    def test_the_app_serves_the_routes_this_test_thinks_it_does(self, client):
        """Guard against the sweep silently covering nothing."""
        routes = _http_routes(client.app)
        assert len(routes) > 100
        expected_paths = {
            "/api/health",
            "/api/export",
            "/api/search",
            "/api/wiki",
            "/api/add/cancel",
            "/schema/openapi.json",
        }
        assert expected_paths <= {path for _, path in routes}

    @pytest.mark.parametrize(
        "headers",
        [
            NO_KEY,
            {"Authorization": "Bearer wrong"},
            {"Authorization": "Bearer cl\u00e9".encode("latin-1")},
        ],
        ids=["no-key", "wrong-key", "not-ascii"],
    )
    def test_no_route_answers_an_unauthenticated_caller(self, client, headers):
        """A 401 is the only acceptable answer to a request without a key of the server."""
        answered = _unlike(client, headers, 401)
        assert not answered, "routes answered without a key:\n" + "\n".join(answered)

    def test_the_handlers_that_check_the_key_are_the_listed_ones(self, client):
        found = {key for key, handler in _handlers(client.app).items() if _checks_itself(handler)}
        assert found == set(SELF_AUTHENTICATING)

    @pytest.mark.parametrize(("method", "path"), sorted(SELF_AUTHENTICATING))
    @pytest.mark.parametrize("key", ["", "wrong", "cl\u00e9"])
    def test_the_self_authenticating_routes_still_reject(self, client, method, path, key):
        """These skip middleware, so they carry the whole burden themselves."""
        headers = {"Authorization": f"Bearer {key}".encode("latin-1")} if key else NO_KEY
        resp = client.request(method, path, json={"model": "m", "messages": []}, headers=headers)
        assert resp.status_code == 401
        # And in the envelope of their API, which is the reason they opt out at all.
        error = resp.json()["error"]
        if SELF_AUTHENTICATING[method, path] == OPENAI:
            assert error["code"] == "invalid_api_key"
        else:
            assert error["type"] == "authentication_error"


def _checks_itself(handler) -> bool:
    return authenticates_itself(handler.fn)


class TestAnAgentReachesOnlyTheMarkedRoutes:
    def test_every_other_route_refuses_the_key_of_an_agent(self, client):
        answered = _unlike(client, _bearer(session_manager.agent_token), 403)
        assert not answered, "routes answered an agent:\n" + "\n".join(answered)

    def test_the_marked_routes_are_the_listed_ones(self, client):
        marked = {
            key
            for key, handler in _handlers(client.app).items()
            if handler.opt.get(AGENT_ALLOWED_KEY) and key[0] != "OPTIONS"
        }
        assert marked == OPEN_TO_AGENTS

    def test_the_refusal_names_the_way_for_an_agent_and_no_key(self, client):
        resp = client.get("/api/export", headers=_bearer(session_manager.agent_token))
        assert resp.status_code == 403
        assert "/mcp" in resp.text
        assert "the person who runs lilbee" in resp.text
        for word in ("token", "key", "server.json"):
            assert word not in resp.text.lower()

    def test_health_answers_an_agent(self, client):
        resp = client.get("/api/health", headers=_bearer(session_manager.agent_token))
        assert resp.status_code == 200

    @pytest.mark.parametrize("holder", ["token", "agent_token"])
    def test_both_keys_open_the_mcp_server(self, client, holder):
        headers = {
            **_bearer(getattr(session_manager, holder)),
            "Accept": "application/json, text/event-stream",
        }
        resp = client.post(MCP_PATH, json=MCP_INITIALIZE, headers=headers)
        assert resp.status_code == 200, resp.text
        assert '"serverInfo"' in resp.text

    @pytest.mark.parametrize(("method", "path"), sorted(SELF_AUTHENTICATING))
    @pytest.mark.parametrize("holder", ["token", "agent_token"])
    def test_both_keys_open_the_model_routes(self, client, method, path, holder):
        """A body without messages is refused for its content, which is past the key check."""
        headers = _bearer(getattr(session_manager, holder))
        resp = client.request(method, path, json={}, headers=headers)
        assert resp.status_code == (200 if method == "GET" else 400), resp.text

    def test_the_key_of_the_person_opens_a_route_that_refuses_agents(self, client):
        assert client.get("/api/config", headers=_bearer(session_manager.token)).status_code == 200

    @pytest.mark.parametrize(("last", "status"), [("token", 200), ("agent_token", 403)])
    def test_the_last_of_two_authorization_headers_decides(self, client, last, status):
        first = {"token": "agent_token", "agent_token": "token"}[last]
        headers = [
            ("Authorization", f"Bearer {getattr(session_manager, name)}") for name in (first, last)
        ]
        resp = _get_with_raw_headers(client.app, "/api/config", headers)
        assert resp.status_code == status, resp.text

    def test_a_name_that_the_caller_sends_changes_nothing(self, client):
        headers = {**_bearer(session_manager.agent_token), "X-Lilbee-Caller": "person"}
        assert client.get("/api/config", headers=headers).status_code == 403
