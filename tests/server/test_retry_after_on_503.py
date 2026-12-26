"""A 503 that clears by itself carries Retry-After; a 503 that needs a user change does not."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any
from unittest import mock
from unittest.mock import AsyncMock

import pytest
from litestar.testing import TestClient

from lilbee.app.services import (
    SERVICES_STOPPING_MESSAGE,
    ServicesStoppingError,
    _lifecycle,
    set_services,
)
from lilbee.core.security import FileLockUnavailableError
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.server_registry import ConfigReadError
from lilbee.server import auth as auth_mod
from lilbee.server.app import _UPGRADE_RETRY_AFTER_SECONDS, create_app
from lilbee.server.chat_completions_api.errors import classify_provider_error
from lilbee.server.provider_status import UNAVAILABLE_RETRY_AFTER_SECONDS, retry_after_headers

_RETRY_AFTER = str(UNAVAILABLE_RETRY_AFTER_SECONDS)
_CLEARING = (
    ProviderErrorKind.CONNECTION,
    ProviderErrorKind.CAPACITY,
    ProviderErrorKind.PORT_CONFLICT,
    ProviderErrorKind.STARTING,
)
_PERMANENT = (
    ProviderErrorKind.MISSING_LIBRARY,
    ProviderErrorKind.CPU_UNSUPPORTED,
    ProviderErrorKind.GPU_START_FAILED,
    ProviderErrorKind.MODEL_FILE_BROKEN,
    ProviderErrorKind.UNSUPPORTED_ARCHITECTURE,
)
_COMPLETIONS_BODY = {"model": "m", "messages": [{"role": "user", "content": "x"}]}


@pytest.fixture()
def client() -> Iterator[TestClient]:
    auth_mod.session_manager.disable()
    yield TestClient(create_app(), raise_server_exceptions=False)
    auth_mod.session_manager.cleanup()


def _health_raises(error: Exception) -> AbstractContextManager[Any]:
    return mock.patch("lilbee.server.handlers.health", new_callable=AsyncMock, side_effect=error)


def _completions_preflight_raises(kind: ProviderErrorKind) -> AbstractContextManager[Any]:
    return mock.patch(
        "lilbee.server.chat_completions_api.routes.preflight_chat_request",
        side_effect=ProviderError("x", kind=kind),
    )


def _api_chat_raises(error: Exception) -> AbstractContextManager[Any]:
    return mock.patch("lilbee.server.handlers.chat", new_callable=AsyncMock, side_effect=error)


@pytest.mark.parametrize("kind", ProviderErrorKind)
def test_only_the_kinds_that_clear_by_themselves_get_a_retry_hint(kind: ProviderErrorKind) -> None:
    expected = {"Retry-After": _RETRY_AFTER} if kind in _CLEARING else {}
    assert retry_after_headers(kind) == expected


@pytest.mark.parametrize("kind", ProviderErrorKind)
def test_a_classified_error_carries_the_hint_only_with_a_503(kind: ProviderErrorKind) -> None:
    classified = classify_provider_error(ProviderError("x", kind=kind))
    if classified is None:
        return
    assert bool(classified.headers) == (classified.http_status == 503 and kind in _CLEARING)


def test_a_failure_with_no_kind_gets_a_retry_hint() -> None:
    assert retry_after_headers() == {"Retry-After": _RETRY_AFTER}


@pytest.mark.parametrize(
    "error",
    [
        FileLockUnavailableError("another lilbee process held the lock"),
        ProviderError("The engines are still starting.", kind=ProviderErrorKind.STARTING),
    ],
    ids=["config-locked", "engines-starting"],
)
def test_a_503_from_an_app_level_handler_that_clears_carries_retry_after(
    client: TestClient, error: Exception
) -> None:
    with _health_raises(error):
        response = client.get("/api/health")
    assert response.status_code == 503
    assert response.headers["retry-after"] == _RETRY_AFTER


def test_a_503_for_an_unreadable_config_carries_no_retry_after(client: TestClient) -> None:
    with _health_raises(ConfigReadError("Could not read config.toml: denied")):
        response = client.get("/api/health")
    assert response.status_code == 503
    assert "retry-after" not in response.headers


@pytest.mark.parametrize("kind", _CLEARING)
def test_an_api_chat_503_of_a_clearing_kind_carries_retry_after(
    client: TestClient, kind: ProviderErrorKind
) -> None:
    with _api_chat_raises(ProviderError("busy", kind=kind)):
        response = client.post("/api/chat", json={"question": "q", "history": []})
    assert response.status_code == 503
    assert response.headers["retry-after"] == _RETRY_AFTER


@pytest.mark.parametrize("error", [ProviderError("x", kind=k) for k in _PERMANENT])
def test_an_api_chat_503_of_a_permanent_kind_carries_no_retry_after(
    client: TestClient, error: ProviderError
) -> None:
    with _api_chat_raises(error):
        response = client.post("/api/chat", json={"question": "q", "history": []})
    assert response.status_code == 503
    assert "retry-after" not in response.headers


def test_an_api_chat_503_with_no_known_cause_carries_no_retry_after(client: TestClient) -> None:
    with _api_chat_raises(RuntimeError("broke")):
        response = client.post("/api/chat", json={"question": "q", "history": []})
    assert response.status_code == 503
    assert "retry-after" not in response.headers


@pytest.mark.parametrize("kind", _CLEARING)
def test_a_completions_503_of_a_clearing_kind_carries_retry_after(
    client: TestClient, kind: ProviderErrorKind
) -> None:
    with _completions_preflight_raises(kind):
        response = client.post("/v1/chat/completions", json=_COMPLETIONS_BODY)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "internal_error"
    assert response.headers["retry-after"] == _RETRY_AFTER


@pytest.mark.parametrize(
    ("kind", "carries"),
    [(ProviderErrorKind.CONNECTION, True), (ProviderErrorKind.MISSING_LIBRARY, False)],
)
def test_a_completions_503_from_the_chat_call_carries_retry_after_only_when_it_clears(
    client: TestClient, kind: ProviderErrorKind, carries: bool
) -> None:
    with (
        mock.patch(
            "lilbee.server.chat_completions_api.routes.preflight_chat_request",
            return_value="m",
        ),
        mock.patch(
            "lilbee.server.chat_completions_api.routes.dispatch_chat",
            side_effect=ProviderError("x", kind=kind),
        ),
    ):
        response = client.post("/v1/chat/completions", json=_COMPLETIONS_BODY)
    assert response.status_code == 503
    assert ("retry-after" in response.headers) is carries


@pytest.mark.parametrize("kind", _PERMANENT)
def test_a_completions_503_of_a_permanent_kind_carries_no_retry_after(
    client: TestClient, kind: ProviderErrorKind
) -> None:
    with _completions_preflight_raises(kind):
        response = client.post("/v1/chat/completions", json=_COMPLETIONS_BODY)
    assert response.status_code == 503
    assert "retry-after" not in response.headers


@pytest.mark.parametrize(
    ("kind", "carries"),
    [(ProviderErrorKind.CONNECTION, True), (ProviderErrorKind.MISSING_LIBRARY, False)],
)
def test_a_messages_503_carries_retry_after_only_when_it_clears(
    client: TestClient, kind: ProviderErrorKind, carries: bool
) -> None:
    with mock.patch(
        "lilbee.server.anthropic_api.routes.resolve_counted_model",
        side_effect=ProviderError("x", kind=kind),
    ):
        response = client.post("/v1/messages/count_tokens", json=_COMPLETIONS_BODY)
    assert response.status_code == 503
    assert ("retry-after" in response.headers) is carries


def test_a_503_that_sets_its_own_retry_after_keeps_it(client: TestClient) -> None:
    assert _UPGRADE_RETRY_AFTER_SECONDS != UNAVAILABLE_RETRY_AFTER_SECONDS
    store = mock.MagicMock(is_open=False)
    store.wait_for_open.return_value = False
    store.upgrade_progress.return_value = None
    with mock.patch("lilbee.server.app.peek_services", return_value=mock.MagicMock(store=store)):
        response = client.get("/api/status")
    assert response.status_code == 503
    assert response.headers.get_list("retry-after") == [str(_UPGRADE_RETRY_AFTER_SECONDS)]


def test_an_answer_that_is_not_a_503_carries_no_retry_after(client: TestClient) -> None:
    with _health_raises(PermissionError("denied")):
        failed = client.get("/api/health")
    assert failed.status_code == 500
    assert "retry-after" not in failed.headers


_CONFIG_WRITES = [
    ("patch", "/api/config", "update_config", {"json": {"top_k": 3}}),
    ("post", "/api/config/reset", "reset_config", {"json": {"keys": ["top_k"]}}),
]
_CONFIG_WRITE_IDS = ["update", "reset"]


def _config_write_raises(handler: str, error: Exception) -> AbstractContextManager[Any]:
    return mock.patch(
        f"lilbee.server.handlers.{handler}", new_callable=AsyncMock, side_effect=error
    )


def test_the_retry_hint_is_five_seconds() -> None:
    assert UNAVAILABLE_RETRY_AFTER_SECONDS == 5
    assert retry_after_headers() == {"Retry-After": "5"}


@pytest.mark.parametrize(
    ("method", "path", "handler", "kwargs"), _CONFIG_WRITES, ids=_CONFIG_WRITE_IDS
)
def test_a_config_write_on_a_held_lock_carries_retry_after(
    client: TestClient, method: str, path: str, handler: str, kwargs: dict[str, Any]
) -> None:
    with _config_write_raises(handler, FileLockUnavailableError("another lilbee process held it")):
        response = getattr(client, method)(path, **kwargs)
    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert response.json()["detail"].startswith("Could not write config.toml")


@pytest.mark.parametrize(
    ("method", "path", "handler", "kwargs"), _CONFIG_WRITES, ids=_CONFIG_WRITE_IDS
)
def test_a_config_write_that_fails_for_another_reason_carries_no_retry_after(
    client: TestClient, method: str, path: str, handler: str, kwargs: dict[str, Any]
) -> None:
    with _config_write_raises(handler, PermissionError("denied")):
        response = getattr(client, method)(path, **kwargs)
    assert response.status_code == 503
    assert "retry-after" not in response.headers


@contextmanager
def _engine_stop_begun() -> Iterator[None]:
    """The state a stop leaves: no container is bound, so every get_services() raises."""
    set_services(None)
    _lifecycle.stop_requested = True
    try:
        yield
    finally:
        _lifecycle.stop_requested = False


_STOPPING_ROUTES = [
    ("GET", "/api/status", None),
    ("GET", "/api/health", None),
    ("GET", "/api/search?q=x", None),
    ("POST", "/api/chat", {"question": "q", "history": []}),
    ("POST", "/api/ask", {"question": "q"}),
    ("GET", "/api/models/installed", None),
    ("GET", "/api/models/external", None),
]


@pytest.mark.parametrize(("method", "path", "body"), _STOPPING_ROUTES)
def test_stopping_503_carries_retry_after_on_every_route(
    client: TestClient, method: str, path: str, body: dict | None
) -> None:
    with _engine_stop_begun():
        response = client.get(path) if method == "GET" else client.post(path, json=body)
    assert response.status_code == 503
    assert SERVICES_STOPPING_MESSAGE in response.text
    assert response.headers["retry-after"] == _RETRY_AFTER


def test_search_reports_stopping_not_unavailable(client: TestClient) -> None:
    with _engine_stop_begun():
        response = client.get("/api/search?q=x")
    assert response.json()["detail"] == SERVICES_STOPPING_MESSAGE
    assert "temporarily unavailable" not in response.text


def test_no_get_route_answers_the_stopping_503_without_retry_after() -> None:
    app = create_app()
    sweep = TestClient(app, raise_server_exceptions=False)
    skip = ("stream", "/api/export", "/mcp", "/schema", "/api/source", "/api/shutdown")
    paths = sorted(
        {
            route.path
            for route in app.routes
            if "{" not in route.path
            and not any(part in route.path for part in skip)
            and "GET" in {m for h in route.route_handlers for m in h.http_methods}
        }
    )
    assert paths
    stopping = []
    auth_mod.session_manager.disable()
    try:
        for path in paths:
            with _engine_stop_begun():
                response = sweep.get(path)
            if response.status_code == 503 and SERVICES_STOPPING_MESSAGE in response.text:
                stopping.append((path, response.headers.get("retry-after")))
    finally:
        auth_mod.session_manager.cleanup()
    assert stopping
    assert [path for path, header in stopping if header != _RETRY_AFTER] == []


@pytest.mark.parametrize(
    ("path", "body", "target"),
    [
        ("/api/chat", {"question": "q", "history": []}, "lilbee.server.handlers.chat"),
        ("/api/ask", {"question": "q"}, "lilbee.server.handlers.ask"),
    ],
)
def test_a_stop_that_lands_inside_a_chat_turn_answers_stopping_with_retry_after(
    client: TestClient, path: str, body: dict, target: str
) -> None:
    with mock.patch(target, new_callable=AsyncMock, side_effect=ServicesStoppingError()):
        response = client.post(path, json=body)
    assert response.status_code == 503
    assert response.json()["detail"] == SERVICES_STOPPING_MESSAGE
    assert response.headers["retry-after"] == _RETRY_AFTER
