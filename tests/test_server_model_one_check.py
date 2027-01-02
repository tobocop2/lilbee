"""Every way that sets a server model asks one check, and so does the availability check."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lilbee import mcp_server
from lilbee.app import services as svc_mod
from lilbee.app.settings import apply_settings_update
from lilbee.core import settings
from lilbee.core.config import Config, cfg
from lilbee.core.config.enums import SettingCaller
from lilbee.providers import added_servers
from lilbee.retrieval.embedder import is_model_available
from lilbee.server.handlers import models as handlers
from tests.conftest import make_mock_services

STORED = "lm_studio/embed-a"
LISTED = ["Text-Embed-Two", "embed-a"]
HOSTED = "openai/text-embedding-3-small"
PRESET = "box/embed-a"


@pytest.fixture
def provider() -> MagicMock:
    provider = MagicMock()
    provider.list_models.return_value = list(LISTED)
    return provider


@pytest.fixture(autouse=True)
def isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: MagicMock
) -> Iterator[None]:
    snapshot = cfg.model_copy()
    cfg.data_root = tmp_path
    cfg.data_dir = tmp_path / "data"
    cfg.embedding_model = STORED
    monkeypatch.delenv("LILBEE_SKIP_MODEL_TASK_VALIDATION", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg.openai_api_key = ""
    svc_mod.set_services(make_mock_services(provider=provider))
    monkeypatch.setattr("lilbee.app.settings._pin_legacy_store_meta", lambda: None)
    monkeypatch.setattr("lilbee.app.settings._embed_reindex_required", lambda *_: False)
    yield
    svc_mod.set_services(None)
    for key in type(cfg).model_fields:
        setattr(cfg, key, getattr(snapshot, key))


def _add_preset(monkeypatch: pytest.MonkeyPatch, listed: list[str] | None) -> None:
    entry = {"name": "box", "url": "http://127.0.0.1:9/v1", "roles": ["embed"]}
    settings.update_values(cfg.data_root, {"server_presets": json.dumps([entry])})
    monkeypatch.setattr(added_servers.availability, "provider_sdk_available", lambda: True)
    library = MagicMock()
    library.list_models.return_value = listed
    monkeypatch.setattr(added_servers, "sdk_library", lambda: library)


def _set(ref: str) -> None:
    apply_settings_update({"embedding_model": ref}, caller=SettingCaller.AGENT)


class TestTheSettingsWrite:
    def test_the_mcp_tool_refuses_a_name_the_server_does_not_list(self) -> None:
        result = mcp_server.settings_set({"embedding_model": "lm_studio/not-listed"})

        assert "Model 'lm_studio/not-listed' is not available" in result["error"]
        assert cfg.embedding_model == STORED

    def test_the_mcp_tool_and_the_set_route_give_one_text(self) -> None:
        result = mcp_server.settings_set({"embedding_model": "lm_studio/not-listed"})

        with pytest.raises(ValueError) as refused:
            asyncio.run(handlers.set_embedding_model("lm_studio/not-listed"))

        assert result["error"].endswith(str(refused.value))

    def test_the_name_is_stored_as_the_server_lists_it(self) -> None:
        _set("lm_studio/text-embed-two")

        assert cfg.embedding_model == "lm_studio/Text-Embed-Two"
        assert settings.load(cfg.data_root)["embedding_model"] == "lm_studio/Text-Embed-Two"

    def test_the_stored_name_is_set_again_without_the_server(self, provider: MagicMock) -> None:
        provider.list_models.return_value = []

        _set(STORED)

        assert cfg.embedding_model == STORED
        provider.list_models.assert_not_called()

    def test_a_refused_role_key_asks_no_server(self, provider: MagicMock) -> None:
        with pytest.raises(ValueError, match="dedicated model route"):
            apply_settings_update(
                {"embedding_model": "lm_studio/not-listed"},
                allow_model_roles=False,
                caller=SettingCaller.CLIENT,
            )

        provider.list_models.assert_not_called()

    def test_a_config_load_asks_no_server(
        self, provider: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LILBEE_EMBEDDING_MODEL", "lm_studio/not-listed")

        assert Config().embedding_model == "lm_studio/not-listed"
        provider.list_models.assert_not_called()


class TestTheAvailabilityCheck:
    def test_a_hosted_model_with_a_key_is_available(
        self, provider: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setattr(
            "lilbee.providers.key_check._http_get",
            lambda url, headers: SimpleNamespace(status_code=200, is_error=False),
        )

        assert is_model_available(HOSTED, provider) is True

    def test_a_hosted_model_without_a_key_is_not(self, provider: MagicMock) -> None:
        assert is_model_available(HOSTED, provider) is False

    def test_a_model_of_an_added_server_is_available(
        self, provider: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _add_preset(monkeypatch, ["embed-a"])

        assert is_model_available(PRESET, provider) is True

    @pytest.mark.parametrize("listed", [["other"], None])
    def test_an_added_server_without_the_model_is_not(
        self, provider: MagicMock, monkeypatch: pytest.MonkeyPatch, listed: list[str] | None
    ) -> None:
        _add_preset(monkeypatch, listed)

        assert is_model_available(PRESET, provider) is False
