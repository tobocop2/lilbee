"""Each surface says that the set server embedding model is not available, and gives a step."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lilbee import mcp_server
from lilbee.app import embedder_health
from lilbee.app import services as svc_mod
from lilbee.app.models import AdoptStatus, adopt_embedder
from lilbee.app.status import gather_status
from lilbee.cli.commands import search_chat
from lilbee.cli.helpers import render_status_result
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens import status as status_screen
from lilbee.cli.tui.widgets.model_bar import ChatModeToggle
from lilbee.core.config import cfg
from lilbee.core.health_warnings import WarningCode
from lilbee.data.ingest.errors import NoEmbeddingModelError
from lilbee.data.ingest.pipeline import _require_embedding_model
from lilbee.data.store.lance_helpers import refs_compatible
from lilbee.retrieval.query.searcher import SEARCH_NEEDS_EMBEDDER, search_needs_embedder
from lilbee.server import handlers
from lilbee.server.route_names import name_routes, name_tools
from tests.conftest import _default_provider_mock, make_mock_services

STORED = "lm_studio/embed-a"


@pytest.fixture
def provider() -> MagicMock:
    provider = _default_provider_mock()
    provider.list_models.return_value = ["other-embed"]
    return provider


@pytest.fixture(autouse=True)
def services(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: MagicMock
) -> Iterator[MagicMock]:
    snapshot = cfg.model_copy()
    cfg.data_root = tmp_path
    cfg.data_dir = tmp_path / "data"
    cfg.documents_dir = tmp_path / "documents"
    cfg.embedding_model = STORED
    cfg.chat_mode = "search"
    built = make_mock_services(provider=provider)
    svc_mod.set_services(built)
    monkeypatch.setattr(embedder_health, "_probe", embedder_health._AvailabilityProbe())
    yield built
    svc_mod.set_services(None)
    for key in type(cfg).model_fields:
        setattr(cfg, key, getattr(snapshot, key))


class TestTheWarning:
    def test_it_names_the_model_and_a_step(self) -> None:
        warning = embedder_health.embedder_warning()

        assert warning is not None
        assert warning.code is WarningCode.EMBEDDER_UNAVAILABLE
        assert STORED in warning.message
        assert "lilbee use-embedder" in warning.line

    @pytest.mark.parametrize("ref", ["", "org/repo/embed.gguf"])
    def test_no_server_model_gives_none(self, ref: str, provider: MagicMock) -> None:
        cfg.embedding_model = ref

        assert embedder_health.embedder_warning() is None
        provider.list_models.assert_not_called()

    def test_a_listed_model_gives_none(self, provider: MagicMock) -> None:
        provider.list_models.return_value = ["embed-a"]

        assert embedder_health.embedder_warning() is None

    def test_a_server_that_hangs_costs_the_limit_once_and_one_thread(
        self, provider: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        release = threading.Event()

        def hang(**_: object) -> list[str]:
            release.wait(30)
            return []

        provider.list_models.side_effect = hang
        monkeypatch.setattr(embedder_health, "_ANSWER_TIMEOUT_S", 0.05)
        try:
            assert embedder_health.embedder_warning() is not None
            assert embedder_health.embedder_warning() is not None
            assert provider.list_models.call_count == 1
        finally:
            release.set()

    def test_a_check_that_fails_is_not_hidden(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail(ref: str, provider: object) -> bool:
            raise OSError("unreadable")

        monkeypatch.setattr(embedder_health, "is_model_available", fail)

        with pytest.raises(OSError, match="unreadable"):
            embedder_health.embedder_warning()


class TestSurfaces:
    def test_health_is_not_embed_ready(self) -> None:
        health = asyncio.run(handlers.health())

        assert health.embed_ready is False
        [warning] = [w for w in health.warnings if w.code is WarningCode.EMBEDDER_UNAVAILABLE]
        assert "PUT /api/models/embedding" in warning.line

    def test_health_is_ready_when_the_server_lists_the_model(self, provider: MagicMock) -> None:
        provider.list_models.return_value = ["embed-a"]

        health = asyncio.run(handlers.health())

        assert health.embed_ready is True
        assert health.warnings == []

    def test_status_carries_and_prints_the_warning(self) -> None:
        status = gather_status()

        assert [w.code for w in status.warnings] == [WarningCode.EMBEDDER_UNAVAILABLE]
        printed = " ".join(str(line) for line in render_status_result(status))
        assert "Warning" in printed
        assert STORED in printed

    def test_the_status_route_names_the_set_route(self) -> None:
        response = asyncio.run(handlers.status())

        assert "PUT /api/models/embedding" in response.warnings[0].line

    def test_the_mcp_status_names_the_settings_tool(self) -> None:
        [warning] = mcp_server.status()["warnings"]

        assert warning["code"] == "embedder_unavailable"
        assert "settings_set tool with embedding_model" in warning["remedy"]

    def test_the_status_screen_shows_the_warning(self) -> None:
        runtime = status_screen._read_runtime()

        shown = str(status_screen._build_config_content(runtime))

        assert f"'{STORED}' is not available" in shown

    def test_the_search_refusal_names_the_set_model(self) -> None:
        text = search_needs_embedder(STORED)

        assert STORED in text
        assert "lilbee use-embedder" in text
        assert search_needs_embedder("") == SEARCH_NEEDS_EMBEDDER

    def test_the_http_refusal_names_the_model_and_the_route(self, services: MagicMock) -> None:
        services.embedder.embedding_available.return_value = False
        cfg.chat_model = "lm_studio/chat-a"

        answer = asyncio.run(handlers.ask("what color is the sky")).answer

        assert STORED in answer
        assert "PUT /api/models/embedding" in answer

    def test_the_mcp_refusal_names_the_settings_tool(self, services: MagicMock) -> None:
        services.embedder.embedding_available.return_value = False
        cfg.chat_model = "lm_studio/chat-a"

        answer = asyncio.run(mcp_server.ask("what color is the sky"))["answer"]

        assert STORED in answer
        assert "settings_set tool" in answer

    @pytest.mark.parametrize("call", ["ask_stream", "chat_stream"])
    def test_a_streamed_refusal_names_the_route(self, call: str, services: MagicMock) -> None:
        services.embedder.embedding_available.return_value = False
        cfg.chat_model = "lm_studio/chat-a"
        stream = (
            handlers.ask_stream("what color is the sky")
            if call == "ask_stream"
            else handlers.chat_stream("what color is the sky", [])
        )

        async def read() -> str:
            return "".join([frame async for frame in stream])

        frames = asyncio.run(read())

        assert STORED in frames
        assert "PUT /api/models/embedding" in frames

    def test_the_chat_refusal_names_the_route(self, services: MagicMock) -> None:
        services.embedder.embedding_available.return_value = False
        cfg.chat_model = "lm_studio/chat-a"

        answer = asyncio.run(handlers.chat("what color is the sky", [])).answer

        assert STORED in answer
        assert "PUT /api/models/embedding" in answer

    def test_the_terminal_ask_names_the_set_model(
        self, services: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        services.embedder.embedding_available.return_value = False
        monkeypatch.setattr("lilbee.modelhub.models.ensure_chat_model", lambda **_: None)
        monkeypatch.setattr(search_chat, "_swap_stale_models_to_installed", lambda **_: None)

        with pytest.raises(RuntimeError, match=f"'{STORED}' is not available"):
            search_chat._prepare_ask(no_sync=True)

    def test_ingest_says_to_start_the_server(self, services: MagicMock) -> None:
        services.embedder.validate_model.return_value = False

        with pytest.raises(NoEmbeddingModelError, match="start the server that holds it"):
            _require_embedding_model()

    def test_the_mode_pill_names_the_set_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        toggle = MagicMock()
        toggle._search_ready = False
        cfg.chat_mode = "chat"
        monkeypatch.setattr(
            "lilbee.cli.tui.widgets.model_pick._open_catalog_for_key", lambda *_: None
        )

        assert ChatModeToggle.set_mode(toggle, "search") is False

        toggle.app.notify.assert_called_once_with(
            msg.SEARCH_EMBEDDER_UNAVAILABLE.format(
                model=STORED, fix="Start the server that holds it and load the model there"
            )
        )

    def test_the_commands_map_to_the_set_route_and_tool(self) -> None:
        text = "Run 'lilbee use-embedder <ref>'."

        assert "PUT /api/models/embedding" in name_routes(text)
        assert "settings_set" in name_tools(text)


class TestUseEmbedder:
    def test_a_server_model_is_set_without_a_download(
        self, provider: MagicMock, services: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider.list_models.return_value = ["Embed-B"]
        monkeypatch.delenv("LILBEE_SKIP_MODEL_TASK_VALIDATION", raising=False)
        monkeypatch.setattr("lilbee.app.settings._pin_legacy_store_meta", lambda: None)
        monkeypatch.setattr("lilbee.app.settings._embed_reindex_required", lambda *_: False)

        adopted = adopt_embedder("lm_studio/embed-b")

        assert (adopted.model, adopted.status) == ("lm_studio/Embed-B", AdoptStatus.ADOPTED)
        services.model_manager.is_installed.assert_not_called()
        assert adopt_embedder("lm_studio/Embed-B").status is AdoptStatus.ALREADY_ACTIVE

    def test_an_empty_name_does_not_clear_the_embedder(self, services: MagicMock) -> None:
        services.model_manager.is_installed.return_value = False
        services.model_manager.pull.side_effect = ValueError("no such model")

        with pytest.raises((ValueError, RuntimeError)):
            adopt_embedder("")

        assert cfg.embedding_model == STORED


class TestTwoSpellings:
    @pytest.mark.parametrize(
        ("built", "current"),
        [
            ("ollama/Nomic-Embed", "ollama/nomic-embed:latest"),
        ],
    )
    def test_are_one_model_to_the_index(self, built: str, current: str) -> None:
        assert refs_compatible(built, current, 768, 768)

    @pytest.mark.parametrize(
        ("built", "current"),
        [
            ("lm_studio/embed-a", "lm_studio/embed-b"),
            ("lm_studio/embed-a", "ollama/embed-a"),
            ("openai/Embed-A", "openai/embed-a"),
            ("lm_studio/Text-Embed-Two", "lm_studio/text-embed-two"),
            ("ollama/embed:v1", "ollama/embed:v2"),
        ],
    )
    def test_two_models_stay_two(self, built: str, current: str) -> None:
        assert not refs_compatible(built, current, 768, 768)

    def test_another_width_is_another_index(self) -> None:
        assert not refs_compatible("ollama/Embed", "ollama/embed", 768, 384)
