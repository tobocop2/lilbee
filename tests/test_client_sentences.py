"""Each refusal gives a client its whole sentence, with the next step that it names."""

from __future__ import annotations

import errno
import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
import pytest
from litestar.exceptions import HTTPException
from pydantic import TypeAdapter, ValidationError

from lilbee._hub_load import HubSettingError
from lilbee.app import (
    analyze,
    dataset,
    engine_choice,
    engine_service,
    presets,
    profiles,
    settings,
)
from lilbee.app import models as app_models
from lilbee.app.ingest import AddRollback
from lilbee.app.placement import PlacementView, SkippedNoEngine
from lilbee.app.services import ServicesStoppingError, set_services
from lilbee.app.session_sources import LocatorError
from lilbee.app.settings import SettingsUpdateResult
from lilbee.catalog import runnable
from lilbee.catalog.compat import UnsupportedArchError, UnsupportedQuantError
from lilbee.catalog.formats import ModelFormat
from lilbee.catalog.types import HubReadError, ModelSource, ModelTask
from lilbee.core import client_text
from lilbee.core.client_text import (
    UNEXPECTED_FAILURE_MESSAGE,
    client_words,
    for_client,
    full_text,
    log_short_reasons,
    recorded,
    split_text,
)
from lilbee.core.config import cfg
from lilbee.core.config.enums import CrawlRenderMode
from lilbee.core.profile_files import (
    PlannedWrite,
    ProfileEntry,
    ProfileFile,
    ProfileFolder,
    plan_write,
)
from lilbee.core.security import FileLockUnavailableError
from lilbee.crawler import runner
from lilbee.crawler.backends.crawlberg import events
from lilbee.crawler.models import CrawlLogin
from lilbee.crawler.task import make_progress_updater
from lilbee.data.extract.chunk import ChunkLimitError, EmbedWindowError
from lilbee.data.store.types import EmbeddingEngineChangedError, EmbeddingModelMismatchError
from lilbee.modelhub import model_availability, role_validator
from lilbee.modelhub.model_manager import types as manager_types
from lilbee.modelhub.model_manager.core import ModelManager
from lilbee.modelhub.registry import ModelRegistry
from lilbee.providers.base import (
    ProviderError,
    ProviderErrorKind,
    StructuredOutputRefusedError,
)
from lilbee.providers.fleet import client as fleet_client
from lilbee.providers.fleet import engine_store, planning
from lilbee.providers.fleet import provider as fleet_provider
from lilbee.providers.fleet.adapters import RankPoolingMissingError
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engine_manifest import UnsupportedOsError
from lilbee.providers.fleet.engines import choice, lemonade
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import NoEngineError, PinError
from lilbee.providers.fleet.engines.host_gate import HostGate
from lilbee.providers.fleet.first_use import PackNotPublishedError
from lilbee.providers.fleet.placement_spec import PlacementError
from lilbee.providers.fleet.provider import FleetProvider, _no_server_message
from lilbee.providers.fleet.tool_install import ToolNotPublishedError
from lilbee.providers.roles import WorkerRole
from lilbee.providers.routing_provider import RoutingProvider
from lilbee.providers.server_registry import ConfigReadError
from lilbee.providers.warm_progress import WarmPhase
from lilbee.retrieval.embedder import Embedder
from lilbee.runtime.add_registry import AddIdRunningError
from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.runtime.lock import ResetRefusedError
from lilbee.runtime.progress import CrawlPageFailedEvent, EventType, SseErrorCode
from lilbee.server import handlers
from lilbee.server import models as server_models
from lilbee.server.chat_completions_api.errors import (
    CompletionsErrorCode,
    classify_provider_error,
)
from lilbee.server.chat_dispatch.concurrency import ChatBusyError
from lilbee.server.chat_dispatch.dispatch import ModelDoesNotSupportToolsError, ModelNotFoundError
from lilbee.server.handlers import config as config_handler
from lilbee.server.handlers import engines as engines_handler
from lilbee.server.handlers import ingest as ingest_handler
from lilbee.server.handlers import models as models_handler
from lilbee.server.handlers.engines import EngineInstallRunningError
from lilbee.server.route_names import name_engine_list
from lilbee.server.routes import engines as engine_routes
from lilbee.server.routes import search as search_routes
from lilbee.sessions import store as session_store
from lilbee.wiki.drafts import DraftAcceptError
from lilbee.wiki.lazy import NoValidCitationError, UnknownStubError
from lilbee.wiki.page import request_wiki_text
from lilbee.wiki.stats import BuildStats
from tests.conftest import make_mock_services

_FULL = "ggml_abort: /home/someone/models/kernel.cu:12 failed"
_SHOWN = "The model server failed."
_REASON = split_text(_FULL, _SHOWN)
_FAILED = for_client(RuntimeError(_FULL), _SHOWN)


def _refused(call: Callable[[], object]) -> BaseException:
    with pytest.raises((ValueError, KeyError, ProviderError, dataset.DatasetError)) as raised:
        call()
    return raised.value


def _entry(name: str, reason: str | None = None) -> ProfileEntry:
    return ProfileEntry(
        name, ProfileFolder.GLOBAL, Path(f"/home/someone/{name}.toml"), None, reason
    )


def _manifests(manifest: object) -> mock.Mock:
    return mock.Mock(**{"get_manifest.return_value": manifest})


@pytest.mark.parametrize(
    ("call", "sentence"),
    [
        pytest.param(
            lambda: presets._check_name("Bad Name"),
            "A preset name uses lower-case letters, digits, - and _, "
            "and starts with a letter or a digit.",
            id="preset-name",
        ),
        pytest.param(
            lambda: presets._check_name(sorted(presets.RESERVED_NAMES)[0]),
            f"The preset name {sorted(presets.RESERVED_NAMES)[0]!r} is a provider prefix. "
            "Choose another name.",
            id="preset-prefix",
        ),
        pytest.param(
            lambda: presets._checked_roles(["chat", "chat"]),
            "A preset names each role once.",
            id="preset-role-twice",
        ),
        pytest.param(
            lambda: presets._checked_wire("odd"),
            f"Unknown rerank wire 'odd'. Valid wires: {', '.join(presets.RerankWire)}.",
            id="preset-wire",
        ),
        pytest.param(
            lambda: presets._checked_reserve(65.0),
            "The memory reserve 65 is out of range. Use 0 to 64 GiB.",
            id="preset-reserve",
        ),
        pytest.param(
            lambda: presets._check_list([SimpleNamespace(name="a"), SimpleNamespace(name="a")]),
            "Two stored server presets share a name. Remove one of them.",
            id="preset-same-name",
        ),
        pytest.param(
            lambda: presets._check_edit_shape(1, clear_key=True),
            "Clear the key in its own edit. Do not give other changes with it.",
            id="preset-clear-key",
        ),
        pytest.param(
            lambda: presets._edit_changes(None, None, None, None, 1.0, clear_reserve=True),
            "Clear the memory reserve or give a new one, not both.",
            id="preset-clear-reserve",
        ),
        pytest.param(
            lambda: presets._edited(SimpleNamespace(name="p", raw={}), {}),
            "The stored preset 'p' is refused: The stored entry is not a valid preset. "
            "Fix or remove it in config.toml.",
            id="preset-unreadable",
        ),
        pytest.param(
            lambda: profiles._target_dir(ProfileFolder.BUILTIN),
            "Profiles are saved to this project or to all projects",
            id="profile-folder",
        ),
        pytest.param(
            lambda: settings._parse_group("odd"),
            "Unknown setting group: 'odd'. Valid groups: "
            + ", ".join(group.value for group in settings.SettingGroup),
            id="setting-group",
        ),
        pytest.param(
            lambda: settings.get_setting("odd"),
            "Unknown or read-only setting: odd",
            id="setting-key",
        ),
        pytest.param(
            lambda: settings.apply_profile_layer("p", {"odd_b": 1, "odd_a": 1}),
            "Profiles cannot set odd_a",
            id="profile-key",
        ),
        pytest.param(
            lambda: settings.apply_profile_layer("p", {}, absorb=("top_k", "chunk_size")),
            "The profile does not hold chunk_size, so it cannot take it over",
            id="profile-stray-key",
        ),
        pytest.param(
            lambda: CrawlLogin(username="a\n"),
            "the crawl login username holds a control character",
            id="login-control-character",
        ),
        pytest.param(
            lambda: CrawlLogin(cookie="é"),
            "the crawl login cookie holds a character outside ASCII, "
            "which an HTTP header cannot carry",
            id="login-ascii",
        ),
        pytest.param(
            lambda: CrawlLogin(password="p"),
            "the crawl login password needs a username",
            id="login-password",
        ),
        pytest.param(
            lambda: CrawlLogin(authorization="a", username="b"),
            "give the crawl login an authorization header or a username, not both",
            id="login-both",
        ),
        pytest.param(
            lambda: role_validator._resolve_installed_task(
                _manifests(SimpleNamespace(task=None)), "org/repo"
            ),
            role_validator.helper_refusal("org/repo"),
            id="drafter",
        ),
        pytest.param(
            lambda: role_validator._resolve_installed_task(
                _manifests(SimpleNamespace(task="odd")), "org/repo"
            ),
            "Model 'org/repo' has an unknown task 'odd', so it cannot be assigned to a role. "
            "Update lilbee, or remove the model with 'lilbee model rm <ref>'.",
            id="unknown-task",
        ),
        pytest.param(
            lambda: ingest_handler.validate_add_paths({"paths": []}),
            "'paths' must be a non-empty list of strings",
            id="no-paths",
        ),
        pytest.param(
            lambda: ingest_handler.validate_add_paths({"paths": ["/"]}),
            "'/' does not name a file",
            id="root-path",
        ),
        pytest.param(
            lambda: ingest_handler._clean_upload_name("/a.txt"),
            "upload filename must be relative: '/a.txt'",
            id="upload-absolute",
        ),
        pytest.param(
            lambda: ingest_handler._clean_upload_name("."),
            "invalid upload filename: '.'",
            id="upload-empty",
        ),
        pytest.param(
            lambda: ingest_handler._clean_upload_name("a/../b.txt"),
            "upload filename may not contain '..': 'a/../b.txt'",
            id="upload-parent",
        ),
        pytest.param(
            lambda: ingest_handler.validate_upload_names([]), "no files uploaded", id="no-upload"
        ),
        pytest.param(
            lambda: models_handler._require_model_available(""),
            "Model '' is not available. Pull it first or check the name.",
            id="no-model",
        ),
        pytest.param(
            lambda: server_models.decode_chunk_type("odd"),
            "chunk_type must be one of 'raw', 'wiki', 'both', or omitted; got 'odd'",
            id="chunk-type",
        ),
        pytest.param(
            lambda: Embedder.validate_vector(
                SimpleNamespace(_config=SimpleNamespace(embedding_dim=2)), [1.0]
            ),
            "Embedding dimension mismatch: expected 2, got 1. The embedding model changed width, "
            "so re-embed the index under it: run `lilbee rebuild` (CLI), `/rebuild` (TUI), "
            "POST /api/sync with force_rebuild true (REST), or the sync tool with force_rebuild "
            "true (MCP).",
            id="vector-width",
        ),
        pytest.param(
            lambda: Embedder.validate_vector(
                SimpleNamespace(_config=SimpleNamespace(embedding_dim=2)), [1.0, float("nan")]
            ),
            "Embedding contains invalid value at index 1: nan",
            id="vector-value",
        ),
        pytest.param(
            lambda: settings._refuse_model_roles(["chat_model"]),
            "'chat_model' must be set through the dedicated model route (on the command line, "
            f"{settings.role_command(settings.MODEL_FIELD_TO_ROLE['chat_model'])}), "
            "not the general settings update.",
            id="model-role",
        ),
    ],
)
def test_a_refusal_gives_its_whole_sentence(call: Callable[[], object], sentence: str) -> None:
    error = _refused(call)

    assert error.args == (sentence,)
    assert client_words(error).strip('"') == sentence


_NEXT_STEP = "Pick another name, then try again."


@pytest.mark.parametrize(
    "error",
    [
        HubSettingError(_NEXT_STEP),
        dataset.DatasetError(_NEXT_STEP),
        engine_service.EngineRefusedError(_NEXT_STEP),
        engine_service.EngineNotSavedError(_NEXT_STEP),
        engine_service.EmbedConfirmRequiredError("lib", 2),
        presets.PresetNotFoundError(_NEXT_STEP),
        presets.PresetExistsError(_NEXT_STEP),
        profiles.ProfileNotFoundError(_NEXT_STEP),
        ServicesStoppingError(),
        LocatorError(_NEXT_STEP),
        UnsupportedArchError("org/repo", "odd", frozenset({"llama"})),
        UnsupportedQuantError("org/repo", "Q9"),
        HubReadError(_NEXT_STEP),
        FileLockUnavailableError(_NEXT_STEP),
        EmbedWindowError(_NEXT_STEP),
        ChunkLimitError(5, 2),
        EmbeddingEngineChangedError(model="a", dim=1, distance=0.5, verified=True),
        manager_types.ModelNotFoundError(_NEXT_STEP),
        manager_types.ReadOnlySourceError(_NEXT_STEP),
        role_validator.TaskMismatchError("org/repo", ModelTask.CHAT, ModelTask.EMBEDDING),
        UnsupportedOsError(_NEXT_STEP),
        engine_store.EngineConflictError(_NEXT_STEP),
        engine_store.PackUrlError(_NEXT_STEP),
        engine_store.UnsupportedPlatformError(_NEXT_STEP),
        engine_store.EngineInUseError(_NEXT_STEP),
        engine_store.BundledEngineError(_NEXT_STEP),
        engine_store.EngineNotInstalledError(_NEXT_STEP),
        PackNotPublishedError(_NEXT_STEP),
        PlacementError(_NEXT_STEP),
        ToolNotPublishedError(_NEXT_STEP),
        AddIdRunningError("a"),
        ResetRefusedError(_NEXT_STEP),
        ChatBusyError(_NEXT_STEP),
        ModelNotFoundError("m"),
        ModelDoesNotSupportToolsError("m"),
        EngineInstallRunningError("tei"),
        session_store.SessionNotFoundError("s"),
        session_store.SessionForkRangeError("s", 5, 2),
        DraftAcceptError(_NEXT_STEP),
        UnknownStubError(_NEXT_STEP),
        NoValidCitationError("slug"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_an_error_that_lilbee_writes_for_a_client_keeps_its_words(error: Exception) -> None:
    assert str(error)
    assert client_words(error) == str(error)


class TestPresets:
    def test_a_key_that_would_move_to_another_server(self, monkeypatch) -> None:
        stored = SimpleNamespace(name="p", has_key=True, raw={"url": "http://a.example"})
        monkeypatch.setattr(presets, "_store", lambda change: change([stored]))
        monkeypatch.setattr(presets, "_edit_changes", lambda *_a: {"url": "http://b.example"})

        error = _refused(lambda: presets.edit_preset("p", url="http://b.example"))

        assert client_words(error) == presets._KEY_STAYS_WITH_ORIGIN


class TestProfiles:
    def test_a_project_folder_that_does_not_exist(self, monkeypatch) -> None:
        monkeypatch.setattr(profiles, "profile_folders", lambda _root: ())

        assert client_words(_refused(lambda: profiles._target_dir(ProfileFolder.PROJECT))) == (
            "lilbee is using the global data folder, so there is no project folder; "
            "save the profile for all projects instead"
        )

    def test_a_built_in_profile_that_is_broken(self) -> None:
        store = mock.Mock(**{"scan.return_value.find.return_value": _entry("Code")})

        error = _refused(lambda: analyze._builtin_values(store, "Code"))

        assert client_words(error) == "The built-in profile Code is missing or broken"

    def test_a_name_that_another_file_holds(self, tmp_path) -> None:
        text = '[profile]\nname = "Court"\n[values]\n'
        held = tmp_path / "court.toml"
        held.write_text(text, encoding="utf-8")

        error = _refused(lambda: plan_write(tmp_path, ProfileFolder.GLOBAL, text, stem="x"))

        assert str(error) == f"A profile named Court already exists: {held}"
        assert client_words(error) == "A profile named Court already exists: court.toml"

    def test_an_active_profile_with_no_file(self, monkeypatch) -> None:
        store = mock.Mock(**{"scan.return_value.find.return_value": None})
        table = SimpleNamespace(name="Mine")
        monkeypatch.setattr(profiles, "read_table_and_layers", lambda _root: (table, None))

        assert client_words(_refused(lambda: profiles.show(store, "Mine"))) == (
            "No profile named 'Mine'. 'Mine' is this project's active profile, but no profile "
            "file has that name; the copy saved when you applied it stays in use. Save or import "
            "a profile with that name, or apply another profile."
        )

    def test_a_broken_profile_with_no_reason(self) -> None:
        error = _refused(lambda: profiles._valid_file(_entry("Bad")))

        assert client_words(error) == "Profile 'Bad' cannot be used: "

    def test_a_switch_that_fails_after_the_save(self, monkeypatch) -> None:
        profile = mock.Mock(spec=ProfileFile, values={})
        profile.name = "Mine"
        path = Path("/home/someone/mine.toml")
        planned = mock.Mock(spec=PlannedWrite, profile=profile, path=path)

        def fail(*_a: object, write_first: Callable[[], object], **_k: object) -> None:
            write_first()
            raise OSError("disk full")

        monkeypatch.setattr(profiles, "apply_profile_layer", fail)

        error = _refused(lambda: profiles._switch_to(planned, ()))

        assert str(error) == (
            f"Saved the profile to {path}, but switching this project to it failed: disk full"
        )
        assert client_words(error) == "Saved the profile, but switching this project to it failed."

    def test_a_profile_that_changed_on_disk(self, monkeypatch) -> None:
        table = SimpleNamespace(name="Mine", values={"top_k": 1})
        file = SimpleNamespace(values={"top_k": 2})
        monkeypatch.setattr(profiles, "read_profile_table", lambda _root: table)
        monkeypatch.setattr(profiles, "_owned_file", lambda *_a: (_entry("Mine"), file))

        assert client_words(_refused(lambda: profiles.update(mock.Mock()))) == (
            "Mine changed on disk since it was applied; apply it again to use the file, "
            "or save your settings as a new profile"
        )

    def test_a_recommendation_with_the_name_of_your_profile(self, monkeypatch) -> None:
        monkeypatch.setattr(profiles, "_same_name_in", lambda *_a: Path("/home/someone/a.toml"))
        monkeypatch.setattr(profiles, "read_entry", lambda *_a: _entry("a"))

        error = _refused(
            lambda: profiles._analyze_file_to_replace(mock.Mock(), ProfileFolder.GLOBAL, "a")
        )

        assert client_words(error) == (
            "A profile named a already exists in the global folder; "
            "save the recommendation under another name with --save NAME"
        )

    def test_a_failed_file_change_with_no_file_name(self) -> None:
        words = profiles.client_file_failure_message(OSError(errno.ENOSPC, "x"))

        assert words.startswith("Could not save the change: No space left on device")


class TestSettings:
    @pytest.mark.parametrize(
        ("error", "lead"),
        [
            (OSError(errno.ENOSPC, "x"), "Could not write config.toml: No space left on device."),
            (OSError("x"), "Could not write config.toml."),
        ],
    )
    def test_a_config_write_that_fails(self, caplog, error: OSError, lead: str) -> None:
        with caplog.at_level(logging.WARNING, logger=settings.__name__):
            words = settings.client_config_failure_message(error)

        assert words.startswith(lead)
        [record] = caplog.records
        assert record.message == "A config write failed"
        assert record.exc_info is not None and record.exc_info[1] is error

    def test_a_secret_that_is_refused(self, monkeypatch) -> None:
        with pytest.raises(ValidationError) as invalid:
            TypeAdapter(int).validate_python("hunter2")
        monkeypatch.setattr(settings, "_coerce_value", mock.Mock(side_effect=invalid.value))

        error = _refused(lambda: settings._apply_updates(cfg, {"openrouter_api_key": "hunter2"}))

        assert client_words(error) == (
            "Setting 'openrouter_api_key' is refused: Input should be a valid integer, "
            "unable to parse string as an integer"
        )

    def test_a_reset_that_uncovers_a_value_that_is_not_valid(self) -> None:
        change = next(iter(settings._LayerChange))
        held = SimpleNamespace(value="many", source=SimpleNamespace(value="environment"))

        error = _refused(lambda: settings._refuse_invalid_fallbacks({"top_k": held}, change))

        assert client_words(error) == (
            f"Cannot {change.value} 'top_k': its environment value "
            f"{settings.shown_value('top_k', 'many')} is invalid. Fix or remove that value first."
        )


class TestAnalyze:
    def test_a_folder_that_cannot_be_read(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(analyze.os, "access", lambda *_args: False)
        request = analyze.AnalyzeRequest(directory=tmp_path)

        error = _refused(lambda: analyze.validate_request(request))

        assert client_words(error) == f"Path '{tmp_path}' is not readable."


class TestRecorded:
    @pytest.fixture(autouse=True)
    def _default_level(self) -> Iterator[None]:
        client_text.log.setLevel(logging.NOTSET)
        yield
        client_text.log.setLevel(logging.NOTSET)

    def test_the_log_keeps_the_text_that_a_client_does_not_get(self, caplog) -> None:
        with caplog.at_level(logging.INFO):
            recorded(_FAILED)

        assert [r.getMessage() for r in caplog.records] == [
            f"A client gets a short reason for: {_FULL}"
        ]

    def test_a_terminal_command_gets_no_line_about_a_client(self, caplog) -> None:
        with caplog.at_level(logging.WARNING):
            recorded(_FAILED)

        assert caplog.records == []

    @pytest.mark.parametrize(("level", "lines"), [(logging.WARNING, 1), (logging.ERROR, 0)])
    def test_a_stdio_server_logs_the_full_text_unless_warnings_are_off(
        self, caplog, level: int, lines: int
    ) -> None:
        with caplog.at_level(level):
            # The terminal handler of a command has no level of its own.
            caplog.handler.setLevel(logging.NOTSET)
            log_short_reasons()
            recorded(_FAILED)

        assert len(caplog.records) == lines

    def test_the_log_has_no_line_for_a_reason_that_a_client_gets_in_full(self, caplog) -> None:
        with caplog.at_level(logging.INFO):
            assert recorded(for_client(ValueError("Pick a name."))) == "Pick a name."

        assert caplog.records == []

    @pytest.mark.parametrize(
        ("error", "kept"),
        [(_FAILED, _FULL), (for_client(ValueError("")), "ValueError")],
    )
    @pytest.mark.parametrize("cancelled", [True, False])
    def test_a_stopped_add_names_the_error(self, error, kept: str, cancelled: bool) -> None:
        rollback = AddRollback()
        raised = error
        if cancelled:
            raised = TaskCancelledError()
            raised.__cause__ = error

        rollback.note_error(raised)

        assert full_text(rollback.error) == kept

    def test_the_words_of_a_failed_wiki_call_end_with_no_period(self) -> None:
        stats = BuildStats()

        stats.record_model_call(split_text(" Port 9 stopped X. . ", " No model on X. . "))

        assert full_text(stats.last_model_failure) == "Port 9 stopped X"
        assert stats.last_model_failure == "No model on X"

    def test_no_warnings_join_to_none(self) -> None:
        assert app_models.join_warnings(None, "") is None
        assert app_models.join_warnings("One.", None, "Two.") == "One. Two."


class TestDatasets:
    def test_a_missing_format(self) -> None:
        error = _refused(lambda: dataset.require_format(""))

        assert client_words(error) == "format is required (parquet or jsonl)"

    async def test_a_dataset_that_cannot_be_read(self, monkeypatch) -> None:
        broken = mock.Mock(side_effect=ValueError(_FULL))
        monkeypatch.setattr(dataset, "deserialize_dataset", broken)

        with pytest.raises(dataset.DatasetError) as raised:
            await dataset.import_from_bytes(b"", "jsonl")

        assert str(raised.value) == _FULL
        assert client_words(raised.value) == UNEXPECTED_FAILURE_MESSAGE.rstrip(".")


class TestCrawl:
    async def test_a_page_that_cannot_be_fetched(self, monkeypatch) -> None:
        monkeypatch.setattr(runner, "fetcher_from_config", mock.Mock(side_effect=_FAILED))

        page = await runner._fetch_single_page(
            "https://example.com", CrawlRenderMode.HTTP, None, CrawlLogin()
        )

        assert (page.url, page.success) == ("https://example.com", False)
        assert full_text(page.error) == _FULL
        assert page.error == _SHOWN

    def test_a_failed_page_adds_its_reason_to_the_task(self) -> None:
        task = SimpleNamespace(pages_failed=0, failure_reasons=[])
        failed = CrawlPageFailedEvent(url="https://example.com", reason=_REASON)

        make_progress_updater(task)(EventType.CRAWL_PAGE_FAILED, failed)

        assert task.failure_reasons == [f"https://example.com: {_SHOWN}"]

    def test_a_page_that_answers_with_an_error(self) -> None:
        text = events._error_text("HTTP 404 for https://example.com")

        assert full_text(text) == "HTTP 404 for https://example.com"
        assert text == events._PAGE_ANSWERED.format(status="404")

    def test_a_robots_file_that_cannot_be_read(self) -> None:
        text = events._error_text(f"{events._ROBOTS_UNREACHABLE_START}{_FULL}")

        assert full_text(text) == events.ROBOTS_UNREACHABLE_MESSAGE.format(reason=_FULL)
        assert text == events.ROBOTS_UNREACHABLE_MESSAGE.format(reason=events._SEE_THE_LOG)

    def test_a_browser_library_that_is_missing(self, monkeypatch) -> None:
        monkeypatch.setattr(events, "install_deps_command", lambda: "get-libs")

        assert full_text(events._missing_library_text("libx.so", _FULL)) == (
            events.CHROMIUM_LIBRARY_MISSING_MESSAGE.format(
                library="libx.so", command="get-libs", reason=_FULL
            )
        )


class TestModels:
    def test_a_pull_from_a_server_that_lilbee_only_reads(self, tmp_path) -> None:
        manager = ModelManager(tmp_path, cfg, hf_client=mock.Mock())

        with pytest.raises(Exception, match="doesn't download them") as raised:
            manager.pull("org/repo", ModelSource.OLLAMA)

        assert client_words(raised.value) == (
            "lilbee runs Ollama models but doesn't download them. "
            "Add the model in Ollama, then pick it here."
        )

    def test_a_format_that_this_computer_cannot_run(self, monkeypatch) -> None:
        hidden = runnable.Hidden(runnable.HiddenReason.HOST_UNSUPPORTED, "It needs a Mac.")
        monkeypatch.setattr(runnable, "explain", lambda *_a: hidden)

        with pytest.raises(NoEngineError) as raised:
            ModelManager._require_runnable_format(ModelFormat.MLX, mock.Mock())

        assert raised.value.kind is ProviderErrorKind.BAD_REQUEST
        assert client_words(raised.value) == (
            "It needs a Mac. Pass --allow-unsupported to download it anyway."
        )

    @pytest.mark.parametrize(
        ("backing", "sentence"),
        [(None, "Model org/repo not installed"), ("x", "Snapshot files missing for org/repo")],
    )
    def test_a_model_with_missing_files(self, tmp_path, monkeypatch, backing, sentence) -> None:
        registry = ModelRegistry(tmp_path)
        monkeypatch.setattr(registry, "_read_manifest", mock.Mock())
        monkeypatch.setattr(registry, "_manifest_backing_file", lambda _manifest: backing)
        monkeypatch.setattr(registry, "_snapshot_gguf_path", lambda *_a: None)

        error = _refused(
            lambda: registry._resolve_file_set("org/repo", "org/repo", ModelFormat.SAFETENSORS)
        )

        assert error.args == (sentence,)
        assert client_words(error).strip("'") == sentence

    def test_an_engine_choice_that_cannot_be_read(self, monkeypatch) -> None:
        chosen = choice.EngineChoice(name=None, notice=_REASON)
        monkeypatch.setattr(engine_choice, "_parse_choices", lambda _stored: None)
        monkeypatch.setattr(engine_choice, "choose_engine", lambda **_k: chosen)
        monkeypatch.setattr(engine_choice, "outdated_engines", lambda _installed: {})
        monkeypatch.setattr(engine_choice, "_listing_engines", lambda *_a: ())

        found = engine_choice._choice_for(cfg, "org/repo", mock.Mock(), WorkerRole.CHAT)

        unreadable = engine_choice._UNREADABLE_CHOICES
        assert full_text(found.notice) == f"{unreadable} {_FULL}"
        assert found.notice == f"{unreadable} {_SHOWN}"


class TestEngines:
    def test_a_system_under_the_floor_of_an_engine(self, monkeypatch) -> None:
        old = for_client(UnsupportedOsError(_FULL), _SHOWN)
        monkeypatch.setattr(choice, "pin_lock", lambda _pin: None)
        monkeypatch.setattr(choice, "host_cell", mock.Mock(side_effect=old))

        gate = choice.floor_gate({}, mock.Mock())

        assert gate.ok is False
        assert (full_text(gate.reason), gate.reason) == (_FULL, _SHOWN)

    def test_the_advice_for_a_pin_that_cannot_be_used(self, monkeypatch) -> None:
        broken = for_client(PinError(_FULL), "The pin is broken")
        monkeypatch.setattr(choice, "install_answer", lambda *_a: HostGate(True, ""))
        monkeypatch.setattr(choice, "pin_lock", mock.Mock(side_effect=broken))

        advice = choice.install_advice(choice.ADAPTERS[EngineName.TEI], mock.Mock())

        assert full_text(advice) == f"Engine tei cannot be installed: {_FULL}."
        assert advice == "Engine tei cannot be installed: The pin is broken."

    @pytest.mark.parametrize(
        ("engine", "lead"),
        [
            (EngineName.IK_LLAMA, f"Engine {EngineName.IK_LLAMA} is not installed. "),
            (EngineName.TEI, f"Engine {EngineName.TEI} is not installed. "),
            (EngineName.MISTRAL, "The mistral.rs engine is not installed. "),
            (EngineName.MLX, "The mlx engine is not installed. "),
            (EngineName.OPENVINO, "The OpenVINO engine is not installed. "),
            (EngineName.OVMS, "The OpenVINO Model Server engine is not installed. "),
        ],
    )
    def test_an_engine_that_is_not_installed(
        self, monkeypatch, tmp_path, engine: EngineName, lead: str
    ) -> None:
        adapter = choice.ADAPTERS[engine]
        monkeypatch.setattr(cfg, "models_dir", tmp_path)
        asked: list[tuple[object, object]] = []

        def advise(of: object, host: object) -> str:
            asked.append((of, host))
            return _REASON

        monkeypatch.setattr(choice, "install_advice", advise)

        error = _refused(adapter.binary)

        assert error.kind is ProviderErrorKind.NOT_FOUND
        assert (str(error), client_words(error)) == (f"{lead}{_FULL}", f"{lead}{_SHOWN}")
        assert asked == [(adapter, runnable.session_host())]

    def test_a_loaded_model_with_no_device_name(self) -> None:
        health = {"all_models_loaded": [{"model_name": "m", "device": 3}]}

        assert lemonade.npu_refusal(health, "m") == (
            f"Lemonade loaded m on {lemonade._OTHER_DEVICE}, not the NPU. {lemonade._NPU_FIX}"
        )

    def test_a_reply_with_too_few_vectors(self) -> None:
        reply = httpx.MockTransport(lambda _request: httpx.Response(200, json={"data": []}))
        client = LlamaServerClient(
            "http://gpu0", "m", http=httpx.Client(transport=reply, base_url="http://gpu0"),
            profile=choice.ADAPTERS[EngineName.LLAMA].request_profile(WorkerRole.EMBED),
        )  # fmt: skip

        assert client_words(_refused(lambda: client._embeddings_call(["a"]))) == (
            "Embedder returned 0 vectors for 1 inputs"
        )

    @pytest.mark.parametrize(
        ("refusal", "problem", "kind", "full", "shown"),
        [
            (_REASON, None, ProviderErrorKind.BAD_REQUEST, _FULL, _SHOWN),
            (None, None, ProviderErrorKind.NOT_FOUND, None, None),
            (None, _FAILED, ProviderErrorKind.ENGINE_MISSING, _FULL, _SHOWN),
        ],
    )
    def test_a_role_with_no_server(self, refusal, problem, kind, full, shown) -> None:
        fleet = SimpleNamespace(
            _engine_refusal=refusal, _refused_roles={}, _engine_problem=lambda: problem
        )

        error = _refused(lambda: FleetProvider._raise_no_clients(fleet, WorkerRole.CHAT))

        assert error.kind is kind
        if refusal is not None:
            assert (str(error), client_words(error)) == (full, shown)
        else:
            assert str(error) == _no_server_message(WorkerRole.CHAT, full)
            assert client_words(error) == _no_server_message(WorkerRole.CHAT, shown)


class TestReplies:
    @pytest.fixture
    def services(self) -> Iterator[SimpleNamespace]:
        held = make_mock_services()
        set_services(held)
        yield held
        set_services(None)

    @pytest.mark.parametrize(
        ("error", "status", "code"),
        [
            (ModelNotFoundError("m"), 404, CompletionsErrorCode.MODEL_NOT_FOUND),
            (ConfigReadError("m"), 503, CompletionsErrorCode.INTERNAL_ERROR),
        ],
    )
    def test_a_completions_failure(self, error: Exception, status: int, code: object) -> None:
        found = classify_provider_error(for_client(error, _SHOWN))

        assert found is not None
        assert (found.http_status, found.code, found.message) == (status, code, _SHOWN)

    async def test_a_provider_switch_over_http(self) -> None:
        with pytest.raises(ValueError) as raised:
            await config_handler.update_config({"llm_provider": "remote"})

        assert client_words(raised.value) == settings.provider_reset_refused_message("Switching")

    @pytest.mark.parametrize("query", ["", " "])
    async def test_an_empty_query(self, query: str) -> None:
        with pytest.raises(ValueError) as raised:
            await handlers.search(query)

        assert client_words(raised.value) == "query must not be empty"

    async def test_a_model_change_with_a_warning(self, monkeypatch) -> None:
        result = SettingsUpdateResult([], reindex_required=False, warnings=(_REASON,))
        monkeypatch.setattr(models_handler, "apply_settings_update", lambda _new, caller: result)

        reply = await models_handler._set_model("chat_model", "m")

        assert (reply.model, reply.warnings) == ("m", [_SHOWN])

    def test_a_model_that_a_server_refuses(self, monkeypatch) -> None:
        monkeypatch.setattr(model_availability, "added_server_ref", lambda _model: object())
        monkeypatch.setattr(model_availability, "server_refusal", lambda *_a: "it is off")
        held = SimpleNamespace(provider=None)
        monkeypatch.setattr(models_handler, "get_services", lambda: held)

        error = _refused(lambda: models_handler._require_model_available("org/repo"))

        assert client_words(error) == "Model 'org/repo' is not available: it is off."

    @pytest.mark.parametrize(
        ("model", "method"),
        [("org/repo/m.gguf", "require_engine"), ("org/repo#mlx", "enforce_arch_compat")],
    )
    async def test_a_pull_that_no_engine_loads(self, monkeypatch, model: str, method: str) -> None:
        refused = for_client(NoEngineError(_FULL), _SHOWN)
        manager = mock.Mock(**{f"{method}.side_effect": refused})
        held = SimpleNamespace(model_manager=manager)
        monkeypatch.setattr(models_handler, "get_services", lambda: held)

        with pytest.raises(HTTPException) as raised:
            await models_handler.enforce_pull_arch_compat(model, source="native")

        assert (raised.value.status_code, raised.value.detail) == (409, _SHOWN)

    @pytest.mark.parametrize(
        ("error", "status", "detail"),
        [
            (engine_service.EngineInstallRefusedError(_FULL), 422, _SHOWN),
            (engine_service.EngineRefusedError(_FULL), 422, _SHOWN),
            (engine_service.EngineNotSavedError(_FULL), 503, _SHOWN),
            (
                engine_service.EmbedConfirmRequiredError("lib", 2),
                409,
                f"{_SHOWN} Send confirm_embed_change: true to confirm.",
            ),
        ],
    )
    async def test_an_engine_call_that_fails(self, error, status: int, detail: str) -> None:
        with pytest.raises(HTTPException) as raised:
            await engine_routes._call(mock.Mock(side_effect=for_client(error, _SHOWN)))

        assert (raised.value.status_code, raised.value.detail) == (status, detail)

    @pytest.mark.parametrize(
        "error",
        [
            EmbeddingEngineChangedError(model="a", dim=1, distance=0.5, verified=True),
            EmbeddingModelMismatchError(
                persisted_model="a", persisted_dim=1, current_model="b", current_dim=1
            ),
        ],
    )
    def test_an_index_of_another_embedder(self, error: EmbeddingModelMismatchError) -> None:
        assert search_routes._embedding_mismatch_http(for_client(error, _SHOWN)).detail == _SHOWN

    async def test_a_busy_chat(self, monkeypatch, services) -> None:
        busy = for_client(search_routes.ChatBusyError(_FULL), _SHOWN)
        monkeypatch.setattr(
            search_routes, "acquire_chat_slot_or_busy", mock.AsyncMock(side_effect=busy)
        )

        with pytest.raises(HTTPException) as raised:
            await search_routes._acquire_chat_lock_or_raise()

        assert (raised.value.status_code, raised.value.detail) == (429, _SHOWN)

    @pytest.mark.parametrize(("notice", "shown"), [(None, None), (_REASON, f"<{_SHOWN}>")])
    def test_the_notice_of_the_engine_list(self, notice: str | None, shown: str | None) -> None:
        payload = {"notice": notice, "server_build": None, "damaged": []}

        assert name_engine_list(payload, lambda text: f"<{text}>")["notice"] == shown

    async def test_an_engine_install_that_is_refused(self, monkeypatch) -> None:
        sent: list[str] = []
        sse = SimpleNamespace(
            put_threadsafe=lambda frame: sent.append(frame), cancel=None, stopped_by_user=False
        )
        refused = for_client(engine_service.EngineInstallRefusedError(_FULL), _SHOWN)
        monkeypatch.setattr(engine_service, "install", mock.Mock(side_effect=refused))

        engines_handler._install_blocking("tei", sse)

        frame, end = sent
        data = json.loads(frame.split("data: ", 1)[1])
        assert end is None
        assert data["message"] == _SHOWN
        assert data["code"] == SseErrorCode.ENGINE_INSTALL_REFUSED


class TestNotices:
    """A notice with two texts reaches each reply as its client words."""

    def test_the_roles_with_no_engine(self) -> None:
        skipped = SkippedNoEngine(WorkerRole.CHAT, "org/repo", _REASON)
        view = PlacementView((), (), (), False, None, skipped_no_engine=(skipped,))

        [role] = server_models.PlacementResponse.from_view(view).skipped_no_engine

        assert role.notice == _SHOWN

    def test_the_warnings_of_a_profile_change(self, tmp_path) -> None:
        location = profiles.ProfileLocation("Mine", ProfileFolder.GLOBAL, tmp_path / "mine.toml")
        applied = profiles.ApplyResult("Mine", (), False, (), (), (_REASON,))
        saved = profiles.SaveResult(location, (), (_REASON,))
        discarded = profiles.DiscardResult((), False, (_REASON,))

        assert [
            server_models.ProfileApplyResponse.from_result(applied).warnings,
            server_models.ProfileSaveResponse.from_save(saved).warnings,
            server_models.ProfileDiscardResponse.from_result(discarded).warnings,
        ] == [[_SHOWN]] * 3

    async def test_the_engine_of_a_role(self, monkeypatch) -> None:
        role = engine_service.RoleView(WorkerRole.CHAT, "org/repo", "gguf", None, _REASON)
        monkeypatch.setattr(engine_service, "roles", lambda: [role])

        reply = await engine_routes.engine_roles_route.fn()

        assert [shown.notice for shown in reply.roles] == [_SHOWN]

    def test_the_health_warning_of_an_engine_choice(self) -> None:
        engines = choice.EngineAssignment({WorkerRole.CHAT: choice.EngineChoice(None, _REASON)})
        router = SimpleNamespace(reload_notice=lambda: None)

        [warning] = RoutingProvider._engine_fallbacks(router, engines)

        assert warning.message == _SHOWN

    def test_a_model_that_no_engine_loads(self) -> None:
        error = _refused(choice.EngineChoice(None, _REASON).require)

        assert (str(error), client_words(error)) == (_FULL, _SHOWN)

    def test_a_model_on_another_device(self) -> None:
        client = SimpleNamespace(
            _profile=SimpleNamespace(label="Lemonade"), _read_check=lambda _check: _REASON
        )

        error = _refused(lambda: LlamaServerClient._confirm_device(client, mock.Mock()))

        assert (str(error), client_words(error)) == (_FULL, _SHOWN)

    def test_an_engine_with_no_template_route(self, monkeypatch) -> None:
        monkeypatch.setattr(fleet_client, "_route_is_absent", lambda _resp: True)
        client = SimpleNamespace(
            _profile=SimpleNamespace(apply_template_path="/apply-template"), _post_count=mock.Mock()
        )

        with pytest.raises(NotImplementedError) as raised:
            LlamaServerClient._render_chat_prompt(client, {}, None)

        assert client_words(raised.value) == "This inference engine has no /apply-template route."

    @pytest.mark.parametrize(("refusal", "problem"), [(_REASON, None), (None, _FAILED)])
    def test_a_chat_model_that_never_started(self, monkeypatch, refusal, problem) -> None:
        monkeypatch.setattr(fleet_provider, "_chat_needs_local_engine", lambda: True)
        tracker = mock.Mock()
        tracker.snapshot.return_value = SimpleNamespace(phase=WarmPhase.STARTING)
        fleet = SimpleNamespace(
            _warm_tracker=tracker,
            _skipped_not_installed={},
            _engine_refusal=refusal,
            _refused_roles={},
            _engine_problem=lambda: problem,
        )

        FleetProvider._finalize_warm_if_chat_never_ran(fleet)

        [failure] = tracker.fail.call_args.args
        assert (full_text(failure), failure) == (_FULL, _SHOWN)

    def test_a_saved_placement_that_is_replaced(self, monkeypatch) -> None:
        auto = mock.Mock()
        refused = for_client(PlacementError(_FULL), _SHOWN)
        monkeypatch.setattr(planning, "_resolve_placement", mock.Mock(side_effect=[refused, auto]))
        monkeypatch.setattr(planning, "dropped_pins_sentence", lambda *_args: "")

        used, applied, reason = planning._placement_or_auto(
            mock.Mock(),
            [],
            {},
            [],
            engines={},
            unified_budget=None,
            host_cards=mock.Mock(),
            unpinned=lambda: ([], {}),
        )

        assert (used, applied) == (auto, False)
        assert (full_text(reason), reason) == (_FULL, _SHOWN)

    def test_a_role_that_its_launch_refuses(self, monkeypatch) -> None:
        refused = for_client(RankPoolingMissingError(_FULL), _SHOWN)
        monkeypatch.setattr(planning, "_draft_launch", mock.Mock(side_effect=refused))
        plan = SimpleNamespace(role=WorkerRole.RERANK, devices=(0,))
        monkeypatch.setattr(planning, "_non_chat_reservation", lambda *_args: {})
        monkeypatch.setattr(planning, "_reservation_past_the_card", lambda *_args: {})
        placement = SimpleNamespace(instances=[plan], swap_classes=(), tight_roles={})

        launches, reasons, _ = planning._launches_and_refusals(
            placement,
            [],
            {WorkerRole.RERANK: "org/repo"},
            {},
            engines={WorkerRole.RERANK: mock.Mock()},
            unified_budget=None,
            chat_reservation=0,
            capacity={},
            clean_box=False,
        )

        assert launches == []
        assert full_text(reasons[WorkerRole.RERANK]) == _FULL
        assert reasons[WorkerRole.RERANK] == _SHOWN

    def test_a_wiki_call_that_the_engine_refuses(self) -> None:
        refused = StructuredOutputRefusedError(_FULL, public_message=_SHOWN)
        provider = mock.Mock(**{"chat.side_effect": refused, "get_capabilities.return_value": []})
        stats = BuildStats()

        with pytest.raises(StructuredOutputRefusedError):
            request_wiki_text("Braking", "prompt", provider, cfg, stats, response_format={})

        assert full_text(stats.last_model_failure) == _FULL
        assert stats.last_model_failure == _SHOWN.rstrip(".")
