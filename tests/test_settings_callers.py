"""Which callers can set a path, a program, an address or a system prompt."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import pytest
from litestar.testing import TestClient
from typer.testing import CliRunner

import lilbee.mcp_server as mcp_server
import lilbee.server.auth as auth_mod
from lilbee.app import services as svc_mod
from lilbee.app.settings import apply_settings_update, reset_settings
from lilbee.cli.app import app as cli_app
from lilbee.config_meta import WRITABLE_CONFIG_FIELDS
from lilbee.core.config import cfg
from lilbee.core.config.enums import SettingCaller
from lilbee.core.config.model import SERVICE_ONLY_FIELDS
from lilbee.core.config.resolve import PROFILE_FIELDS
from lilbee.core.config.schema import field_type_name, field_value_set
from tests._mcp_client import mcp_client
from tests.conftest import make_mock_services
from tools import gen_settings_reference

ADDRESS = "http://127.0.0.1:9/other"

# Set by a person: the CLI, the TUI, the environment, config.toml and the HTTP API.
CLIENT_VALUES: dict[str, str] = {
    "documents_dir": "moved-documents",
    "vault_base": "moved-vault",
    "ollama_base_url": ADDRESS,
    "lm_studio_base_url": ADDRESS,
    "release_check_url": ADDRESS,
    "crawl_login_host": "other.example",
    "rag_system_prompt": "Answer in French.",
    "general_system_prompt": "Answer in French.",
}
# Set at the computer that runs lilbee: the CLI, the TUI, the environment and config.toml.
HOST_VALUES: dict[str, Any] = {
    "llama_server_path": "/opt/other/llama-server",
    "crawl_browser_extra_args": ["--lang=fr"],
    "linked_roots": {"other": "/opt/other"},
}
GUARDED_VALUES = {**CLIENT_VALUES, **HOST_VALUES}
# `lilbee add` and `lilbee remove` maintain linked_roots; no surface lists it.
UNLISTED = "linked_roots"

# Writable settings that take free text or a list and that an agent can set.
PLAIN_SETTINGS = frozenset(
    {
        "anthropic_api_key",
        "crawl_authorization",
        "crawl_cookie",
        "crawl_exclude_patterns",
        "crawl_password",
        "crawl_user_agent",
        "crawl_username",
        "deepseek_api_key",
        "force_ocr_pages",
        "gemini_api_key",
        "gpu_devices",
        "hf_token",
        "lilbee_name",
        "llm_api_key",
        "mistral_api_key",
        "ocr_language",
        "openai_api_key",
        "openrouter_api_key",
        "placement",
        "reranker_prompt",
        "theme",
        "wiki_entity_batch_prompt",
        "wiki_entity_page_prompt",
        "wiki_synthesis_prompt",
    }
)

OPEN_TYPES = {"str", "list", "dict"}


@pytest.fixture(autouse=True)
def library(tmp_path, monkeypatch) -> Path:
    """An empty library in a scratch folder, with the settings put back afterwards."""
    monkeypatch.delenv("LILBEE_DATA", raising=False)
    snapshot = cfg.model_copy()
    cfg.data_root = tmp_path
    cfg.documents_dir = tmp_path / "documents"
    cfg.data_dir = tmp_path / "data"
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    svc_mod.set_services(make_mock_services())
    yield tmp_path
    svc_mod.set_services(None)
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture(params=[False, True], ids=["stdio", "http"])
def mcp_transport(request):
    """The MCP server as `lilbee mcp` runs it and as `lilbee serve` mounts it."""
    mcp_server.set_http_mounted(request.param)
    yield
    mcp_server.set_http_mounted(False)


@pytest.fixture
def http():
    from lilbee.server.app import create_app

    auth_mod.session_manager.disable()
    yield TestClient(create_app())
    auth_mod.session_manager.cleanup()


def _value(library: Path, key: str) -> Any:
    """The new value of *key*; a folder setting gets a folder inside the library."""
    value = GUARDED_VALUES[key]
    return str(library / value) if key in {"documents_dir", "vault_base"} else value


def _stored(library: Path) -> dict[str, Any]:
    path = library / "config.toml"
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _assert_refusal(message: str, key: str) -> None:
    """The refusal names the setting and says where a person sets it."""
    assert key in message
    assert ("lilbee add" if key == UNLISTED else "config.toml") in message


@pytest.mark.usefixtures("mcp_transport")
class TestAnMcpCaller:
    @pytest.mark.parametrize("key", sorted(GUARDED_VALUES))
    def test_a_set_is_refused_and_changes_nothing(self, library, key):
        before = getattr(cfg, key)
        out = mcp_server.settings_set({key: _value(library, key)})
        assert "error" in out, out
        _assert_refusal(out["error"], key)
        assert getattr(cfg, key) == before
        assert key not in _stored(library)

    @pytest.mark.parametrize("key", sorted(GUARDED_VALUES))
    def test_a_reset_is_refused_and_keeps_the_stored_value(self, library, key):
        apply_settings_update({key: _value(library, key)}, caller=SettingCaller.HOST)
        before, stored = getattr(cfg, key), _stored(library)
        assert key in stored
        out = mcp_server.settings_reset([key])
        assert "error" in out, out
        _assert_refusal(out["error"], key)
        assert getattr(cfg, key) == before
        assert _stored(library) == stored

    @pytest.mark.parametrize("key", sorted(GUARDED_VALUES))
    def test_a_null_value_is_refused(self, library, key):
        apply_settings_update({key: _value(library, key)}, caller=SettingCaller.HOST)
        before = getattr(cfg, key)
        out = mcp_server.settings_set({key: None})
        assert "error" in out, out
        _assert_refusal(out["error"], key)
        assert getattr(cfg, key) == before

    def test_a_batch_with_one_refused_setting_changes_nothing(self, library):
        before = cfg.top_k
        out = mcp_server.settings_set({"top_k": before + 1, "ollama_base_url": ADDRESS})
        assert "error" in out, out
        _assert_refusal(out["error"], "ollama_base_url")
        assert cfg.top_k == before
        assert _stored(library) == {}

    def test_a_reset_batch_with_one_refused_setting_changes_nothing(self, library):
        apply_settings_update(
            {"top_k": cfg.top_k + 1, "ollama_base_url": ADDRESS}, caller=SettingCaller.HOST
        )
        stored = _stored(library)
        out = mcp_server.settings_reset(["top_k", "ollama_base_url"])
        assert "error" in out, out
        assert _stored(library) == stored

    def test_an_ordinary_setting_is_still_set_and_reset(self, library):
        before = cfg.top_k
        assert mcp_server.settings_set({"top_k": before + 1})["updated"] == ["top_k"]
        assert cfg.top_k == before + 1
        assert mcp_server.settings_reset(["top_k"])["updated"] == ["top_k"]
        assert "top_k" not in _stored(library)

    @pytest.mark.parametrize("key", sorted(set(GUARDED_VALUES) - {UNLISTED}))
    def test_a_read_still_answers_the_value(self, library, key):
        apply_settings_update({key: _value(library, key)}, caller=SettingCaller.HOST)
        assert mcp_server.settings_get(key)["setting"]["key"] == key


async def test_a_client_session_gets_the_refusal_as_a_result(library):
    async with mcp_client() as (session, _init, _drop):
        reply = await session.call_tool(
            "settings_set", {"updates": {"llama_server_path": "/opt/other/llama-server"}}
        )
    assert not reply.is_error
    answer = json.loads(reply.content[0].text)
    assert "error" in answer, answer
    _assert_refusal(answer["error"], "llama_server_path")
    assert _stored(library) == {}


class TestAnHttpCaller:
    @pytest.mark.parametrize("key", sorted(HOST_VALUES))
    def test_a_setting_of_the_computer_is_refused(self, library, http, key):
        before = getattr(cfg, key)
        reply = http.patch("/api/config", json={key: _value(library, key)})
        assert reply.status_code == 400, reply.text
        _assert_refusal(reply.text, key)
        assert getattr(cfg, key) == before
        assert key not in _stored(library)

    @pytest.mark.parametrize("key", sorted(HOST_VALUES))
    def test_a_reset_of_a_setting_of_the_computer_is_refused(self, library, http, key):
        apply_settings_update({key: _value(library, key)}, caller=SettingCaller.HOST)
        stored = _stored(library)
        reply = http.post("/api/config/reset", json={"keys": [key]})
        assert reply.status_code == 400, reply.text
        _assert_refusal(reply.text, key)
        assert _stored(library) == stored

    def test_a_batch_with_one_refused_setting_changes_nothing(self, library, http):
        before = cfg.top_k
        body = {"top_k": before + 1, "llama_server_path": "/opt/other/llama-server"}
        reply = http.patch("/api/config", json=body)
        assert reply.status_code == 400, reply.text
        assert cfg.top_k == before
        assert _stored(library) == {}

    @pytest.mark.parametrize("key", sorted(CLIENT_VALUES))
    def test_a_setting_of_a_client_app_is_still_set(self, library, http, key):
        value = _value(library, key)
        reply = http.patch("/api/config", json={key: value})
        assert reply.status_code == 200, reply.text
        assert _stored(library)[key] == value

    def test_a_client_app_still_moves_the_documents_and_the_vault_together(self, library, http):
        keys = ("documents_dir", "vault_base")
        body = {key: _value(library, key) for key in keys}
        reply = http.patch("/api/config", json=body)
        assert reply.status_code == 200, reply.text
        assert {key: str(getattr(cfg, key)) for key in keys} == body

    @pytest.mark.parametrize("key", sorted(set(CLIENT_VALUES) - {"documents_dir"}))
    def test_a_setting_of_a_client_app_is_still_reset(self, library, http, key):
        apply_settings_update({key: _value(library, key)}, caller=SettingCaller.HOST)
        reply = http.post("/api/config/reset", json={"keys": [key]})
        assert reply.status_code == 200, reply.text
        assert key not in _stored(library)

    def test_the_schema_marks_exactly_the_refused_settings_as_not_writable(self, http):
        fields = http.get("/api/config/schema").json()["fields"]
        writable = {field["key"]: field["writable"] for field in fields}
        listed = set(GUARDED_VALUES) - {UNLISTED}
        assert listed <= set(writable)
        assert {key for key in listed if not writable[key]} == set(HOST_VALUES) - {UNLISTED}

    def test_a_reset_of_every_writable_setting_of_the_schema_succeeds(self, library, http):
        """A client app resets all settings in one request, built from the schema."""
        apply_settings_update(
            {"llama_server_path": "/opt/other/llama-server", "top_k": 3}, caller=SettingCaller.HOST
        )
        fields = http.get("/api/config/schema").json()["fields"]
        kept = {"documents_dir", "llm_provider"}
        keys = [f["key"] for f in fields if f["writable"] and f["key"] not in kept]
        assert "top_k" in keys
        reply = http.post("/api/config/reset", json={"keys": keys})
        assert reply.status_code == 200, reply.text
        assert _stored(library) == {"llama_server_path": "/opt/other/llama-server"}


class TestAPersonAtTheComputer:
    @pytest.mark.parametrize("key", sorted(set(GUARDED_VALUES) - {UNLISTED}))
    def test_the_command_line_still_sets_and_unsets(self, library, key):
        value = _value(library, key)
        text = "\n".join(value) if isinstance(value, list) else value
        where = ["--data-dir", str(library)]
        result = CliRunner().invoke(cli_app, ["settings", "set", *where, "--", key, text])
        assert result.exit_code == 0, result.output
        assert key in _stored(library)
        if key == "documents_dir":
            return
        result = CliRunner().invoke(cli_app, ["settings", "unset", key, *where])
        assert result.exit_code == 0, result.output
        assert key not in _stored(library)

    @pytest.mark.parametrize("key", sorted(GUARDED_VALUES))
    def test_the_write_that_the_terminal_app_uses_still_works(self, library, key):
        assert apply_settings_update(
            {key: _value(library, key)}, caller=SettingCaller.HOST
        ).updated == [key]
        assert key in _stored(library)


@pytest.mark.parametrize("writer", [apply_settings_update, reset_settings])
def test_a_write_without_a_caller_is_refused(library, writer):
    """A new surface has to say who asks."""
    with pytest.raises(TypeError, match="caller"):
        writer({"top_k": 3})
    assert _stored(library) == {}


class TestEverySettingIsDecided:
    def _open_settings(self) -> set[str]:
        """The writable settings that take free text, a path, a list or a table."""
        return {
            key
            for key in set(WRITABLE_CONFIG_FIELDS) - SERVICE_ONLY_FIELDS
            if field_value_set(key) is None and OPEN_TYPES & set(field_type_name(key).split("|"))
        }

    def test_every_open_setting_is_guarded_or_listed_as_plain(self):
        """A new setting fails here until its author decides who can set it."""
        found = self._open_settings()
        assert "llama_server_path" in found
        assert not PLAIN_SETTINGS & set(GUARDED_VALUES)
        assert found == PLAIN_SETTINGS | set(GUARDED_VALUES)

    def test_no_profile_holds_a_guarded_setting(self):
        """A profile is a file from elsewhere, and applying it writes its values."""
        assert PROFILE_FIELDS
        assert not set(PROFILE_FIELDS) & set(GUARDED_VALUES)

    @pytest.mark.parametrize("key", sorted(GUARDED_VALUES))
    def test_the_settings_reference_says_who_can_set_it(self, key):
        assert gen_settings_reference._mcp_cell(key) == "no"
        http_cell = gen_settings_reference._http_cell(key)
        assert (http_cell == "no") == (key in HOST_VALUES), http_cell
