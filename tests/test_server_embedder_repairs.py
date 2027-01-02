"""No answer waits on a server it is not about, and each named step clears its warning."""

from __future__ import annotations

import asyncio
import functools
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from lilbee import mcp_server
from lilbee.app import embedder_health
from lilbee.app import services as svc_mod
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.widgets.model_pick import apply_model_pick
from lilbee.core import settings
from lilbee.core.config import cfg
from lilbee.data.ingest.errors import NoEmbeddingModelError
from lilbee.data.ingest.pipeline import _require_embedding_model
from lilbee.data.store.lance_helpers import refs_compatible
from lilbee.modelhub.model_availability import model_fix
from lilbee.providers import added_servers
from lilbee.providers.roles import RoleState
from lilbee.retrieval.embedder import Embedder, is_model_available
from lilbee.server import handlers
from lilbee.server.handlers import models as model_handlers
from tests._lilbee_app_test_host import await_chat, pump_until, ready_services
from tests.conftest import TEST_LOCAL_REF, _default_provider_mock, make_mock_services

STORED = "lm_studio/embed-a"
OTHER = "lm_studio/embed-b"
HOSTED = "openai/text-embedding-3-small"
PRESET = "box/embed-a"


@pytest.fixture
def release() -> Iterator[threading.Event]:
    """Lets a hung listing end."""
    event = threading.Event()
    yield event
    event.set()


@pytest.fixture
def provider() -> MagicMock:
    provider = _default_provider_mock()
    provider.list_models.return_value = ["embed-b"]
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
    cfg.vision_model = ""
    cfg.openai_api_key = ""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LILBEE_SKIP_MODEL_TASK_VALIDATION", raising=False)
    monkeypatch.setattr("lilbee.providers.key_check._checked_key_status", _ready)
    built = make_mock_services(provider=provider)
    built.embedder.embedding_available.return_value = False
    built.embedder.validate_model.return_value = False
    svc_mod.set_services(built)
    monkeypatch.setattr(embedder_health, "_probe", embedder_health._AvailabilityProbe())
    yield built
    svc_mod.set_services(None)
    for key in type(cfg).model_fields:
        setattr(cfg, key, getattr(snapshot, key))


@functools.cache
def _ready(provider: str, api_key: str) -> object:
    from lilbee.catalog.types import KeyStatus

    return KeyStatus.READY


def _hang(provider: MagicMock, release: threading.Event) -> None:
    def hang(**_: object) -> list[str]:
        release.wait(5)
        return ["embed-b"]

    provider.list_models.side_effect = hang


def _add_server(monkeypatch: pytest.MonkeyPatch, listed: list[str] | None) -> None:
    entry = {"name": "box", "url": "http://127.0.0.1:9/v1", "roles": ["embed"]}
    settings.update_values(cfg.data_root, {"server_presets": json.dumps([entry])})
    monkeypatch.setattr(added_servers.availability, "provider_sdk_available", lambda: True)
    library = MagicMock()
    library.list_models.return_value = listed
    monkeypatch.setattr(added_servers, "sdk_library", lambda: library)


def _remedy() -> str:
    warning = embedder_health.embedder_warning()
    assert warning is not None
    return str(warning.remedy)


class TestNoAnswerWaits:
    def test_health_answers_before_a_hung_server_does(
        self, provider: MagicMock, release: threading.Event
    ) -> None:
        _hang(provider, release)
        started = time.monotonic()

        asyncio.run(handlers.health())

        assert time.monotonic() - started < 1.5

    def test_health_says_it_once_the_question_is_old(
        self,
        provider: MagicMock,
        release: threading.Event,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _hang(provider, release)
        monkeypatch.setattr(embedder_health, "_ANSWER_TIMEOUT_S", 0.05)
        assert embedder_health.embedder_warning(0.0) is None
        time.sleep(0.1)

        assert embedder_health.embedder_warning(0.0) is not None

    def test_health_keeps_the_last_answer_while_it_asks_again(
        self, provider: MagicMock, release: threading.Event
    ) -> None:
        cfg.embedding_model = "lm_studio/kept-answer"
        assert embedder_health.embedder_warning() is not None
        _hang(provider, release)

        assert embedder_health.embedder_warning(0.0) is not None

    def test_a_hosted_model_with_a_key_asks_no_local_server(self, provider: MagicMock) -> None:
        cfg.openai_api_key = "sk-test"
        provider.list_models.side_effect = AssertionError("a local server was asked")

        assert is_model_available(HOSTED, provider)
        assert model_handlers._require_model_available(HOSTED) == HOSTED
        provider.list_models.assert_not_called()

    def test_a_cancelled_listing_prints_no_thread_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def cancel(ref: str, provider: object) -> bool:
            raise asyncio.CancelledError

        seen: list[object] = []
        monkeypatch.setattr(threading, "excepthook", seen.append)
        monkeypatch.setattr(embedder_health, "is_model_available", cancel)

        assert embedder_health.embedder_warning() is not None
        assert seen == []

    def test_the_set_route_asks_the_server_once(self, provider: MagicMock) -> None:
        asyncio.run(model_handlers.set_embedding_model(OTHER))

        assert provider.list_models.call_count == 1
        assert cfg.embedding_model == OTHER


class TestTheAppStaysLive:
    @pytest.fixture(autouse=True)
    def ready_app(self, provider: MagicMock) -> Iterator[None]:
        cfg.chat_model = TEST_LOCAL_REF
        with (
            ready_services() as built,
            patch("lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready", return_value=True),
        ):
            built.provider = provider
            provider.role_ready.return_value = True
            provider.role_state.return_value = RoleState.RUNNING
            provider.warm_progress.return_value = None
            provider.warm_pending.return_value = False
            provider.embed_train_window.return_value = None
            yield

    @pytest.mark.parametrize("way", ["slash", "picker", "resume"])
    async def test_a_hung_server_does_not_hold_the_event_loop(
        self, provider: MagicMock, release: threading.Event, way: str
    ) -> None:
        app = LilbeeApp()
        async with app.run_test(size=(120, 40)) as pilot:
            chat = await await_chat(app, pilot)
            _hang(provider, release)
            started = time.monotonic()
            if way == "slash":
                chat._handle_slash(f"/set vision_model {OTHER}")
            elif way == "picker":
                apply_model_pick(app, key="vision_model", ref=OTHER, on_done=lambda: None)
            else:
                chat._restore_session_model("lm_studio/chat-b")
            assert time.monotonic() - started < 3.0
            assert cfg.embedding_model == STORED
            assert cfg.vision_model == ""

    async def test_the_answer_is_stored_when_it_comes(self) -> None:
        app = LilbeeApp()
        async with app.run_test(size=(120, 40)) as pilot:
            chat = await await_chat(app, pilot)
            chat._handle_slash(f"/set vision_model {OTHER}")

            assert await pump_until(pilot, lambda: cfg.vision_model == OTHER)

    async def test_a_refusal_is_shown(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from lilbee.cli.tui.app import with_listed_ref

        app = LilbeeApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await await_chat(app, pilot)
            shown: list[str] = []
            monkeypatch.setattr(app, "notify", lambda text, **_: shown.append(text))
            stored: list[str] = []

            with_listed_ref(app, "embedding_model", "lm_studio/nope", stored.append)

            prefix = msg.MODEL_ASSIGN_REJECTED.format(error="")
            assert await pump_until(pilot, lambda: any(t.startswith(prefix) for t in shown))
            assert stored == []

    @pytest.mark.parametrize("writer", ["set_setting", "set_active_model"])
    async def test_a_later_write_drops_the_earlier_answer(
        self, provider: MagicMock, release: threading.Event, writer: str
    ) -> None:
        from lilbee.cli.tui.app import with_listed_ref

        app = LilbeeApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await await_chat(app, pilot)
            _hang(provider, release)
            stored: list[str] = []
            with_listed_ref(app, "vision_model", OTHER, stored.append)
            getattr(app, writer)("vision_model", "")
            release.set()
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert stored == []


class TestEachStepClearsTheWarning:
    def test_a_missing_key_names_its_setting(self) -> None:
        cfg.embedding_model = HOSTED

        assert "Set openai_api_key to a valid API key" in _remedy()

        cfg.openai_api_key = "sk-test"
        assert embedder_health.embedder_warning() is None

    def test_a_local_server_is_started_and_loaded(self, provider: MagicMock) -> None:
        provider.list_models.return_value = []

        assert "Start the server that holds it and load the model there" in _remedy()
        with pytest.raises(NoEmbeddingModelError, match="load the model there"):
            _require_embedding_model()

        provider.list_models.return_value = ["embed-a"]
        assert embedder_health.embedder_warning() is None

    def test_the_log_line_names_the_same_step(
        self, provider: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        provider.list_models.return_value = []

        assert not Embedder(cfg, provider).validate_model()

        assert "Start the server that holds it and load the model there" in caplog.text

    def test_a_refused_set_of_an_off_server_says_to_start_it(self) -> None:
        with pytest.raises(ValueError, match="Start the server that holds it"):
            model_handlers._require_model_available("lm_studio/gone")

    def test_a_removed_server_is_added_again(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg.embedding_model = PRESET

        assert "Pull it, or add its server again" in _remedy()

        _add_server(monkeypatch, ["embed-a"])
        assert embedder_health.embedder_warning() is None


def test_a_model_repository_that_was_never_installed_names_both_steps() -> None:
    cfg.embedding_model = "nomic-ai/nomic-embed-text-v1.5-GGUF"

    assert "Pull it, or add its server again" in _remedy()


def test_a_model_file_that_is_not_installed_is_pulled() -> None:
    assert model_fix("gone/model/model.gguf") == "Pull it"


def test_mcp_takes_a_key_and_its_model_in_one_call() -> None:
    reply = mcp_server.settings_set({"openai_api_key": "sk-test", "embedding_model": HOSTED})

    assert "error" not in reply
    assert cfg.embedding_model == HOSTED


def test_mcp_refuses_a_hosted_model_beside_an_empty_key() -> None:
    before = cfg.embedding_model

    reply = mcp_server.settings_set({"openai_api_key": "", "embedding_model": HOSTED})

    assert "is not available" in reply["error"]
    assert cfg.embedding_model == before


def test_names_that_differ_in_case_stay_two_models() -> None:
    assert not refs_compatible("lm_studio/Embed-A", "lm_studio/embed-a", 768, 768)
