"""Each MCP reply that builds its own body sends the client words of a reason."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from unittest import mock

import pytest

from lilbee import mcp_server
from lilbee.app import engine_service
from lilbee.app.services import set_services
from lilbee.app.settings import SettingsUpdateResult
from lilbee.core.client_text import for_client, split_text
from lilbee.core.config import cfg
from lilbee.data.store import EmbeddingModelMismatchError
from lilbee.data.store.types import EmbeddingEngineChangedError
from lilbee.providers.roles import WorkerRole
from lilbee.sessions import MessageRole
from tests.conftest import make_mock_services

_FULL = "ggml_abort: /home/someone/models/kernel.cu:12 failed"
_SHOWN = "The model server failed."
_NOTICE = split_text(_FULL, _SHOWN)


@pytest.fixture
def services() -> Iterator[SimpleNamespace]:
    held = make_mock_services()
    set_services(held)
    yield held
    set_services(None)


async def test_a_url_that_an_add_refuses(monkeypatch, services) -> None:
    refused = for_client(ValueError(_FULL), _SHOWN)
    monkeypatch.setattr(mcp_server, "crawler_available", lambda: True)
    monkeypatch.setattr(mcp_server, "require_valid_crawl_url", mock.Mock(side_effect=refused))

    reply = await mcp_server.add(["https://example.com/a"])

    assert f"https://example.com/a: {_SHOWN}" in str(reply)
    assert _FULL not in str(reply)


def test_a_message_that_a_session_refuses(monkeypatch, services) -> None:
    monkeypatch.setattr(cfg, "mcp_sessions_enabled", True)
    refused = for_client(ValueError(_FULL), _SHOWN)
    monkeypatch.setattr(mcp_server, "posted_message", mock.Mock(side_effect=refused))

    reply = mcp_server.session_add_message("s", MessageRole.USER, "hi")

    assert reply["error"].endswith(f": {_SHOWN}")


@pytest.mark.parametrize(
    ("applied", "call"),
    [
        ("apply_settings_update", lambda: mcp_server.settings_set({"top_k": 7})),
        ("reset_settings", lambda: mcp_server.settings_reset(["top_k"])),
    ],
)
def test_a_warning_of_a_settings_change(monkeypatch, services, applied, call) -> None:
    result = SettingsUpdateResult(["top_k"], reindex_required=False, warnings=(_NOTICE,))
    monkeypatch.setattr(mcp_server, applied, lambda _given, caller: result)

    assert call()["warnings"] == [_SHOWN]


@pytest.mark.parametrize(
    "error",
    [
        EmbeddingModelMismatchError(
            persisted_model="a", persisted_dim=1, current_model="b", current_dim=1
        ),
        EmbeddingEngineChangedError(model="a", dim=1, distance=0.5, verified=True),
    ],
)
def test_an_index_of_another_embedder(error: EmbeddingModelMismatchError) -> None:
    reply = mcp_server._embedding_mismatch_error(for_client(error, _SHOWN))

    assert reply["error"] == _SHOWN


def test_an_engine_install_that_is_refused() -> None:
    refused = for_client(engine_service.EngineInstallRefusedError(_FULL), _SHOWN)

    assert mcp_server._engine_result(mock.Mock(side_effect=refused))["error"] == _SHOWN


def test_the_notice_of_a_role(monkeypatch, services) -> None:
    role = engine_service.RoleView(WorkerRole.CHAT, "org/repo", "gguf", None, _NOTICE)
    monkeypatch.setattr(engine_service, "roles", lambda: [role])
    monkeypatch.setattr(cfg, "mcp_engines_enabled", True)

    [shown] = mcp_server.engine_roles_tool()["roles"]

    assert shown["notice"] == _SHOWN
