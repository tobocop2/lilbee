"""Each refusal that a client can act on keeps its words, without a path of this computer."""

from __future__ import annotations

import io
import socket
import sys
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
import pytest
from pydantic import ValidationError
from xberg import ExtractionConfig
from xberg.exceptions import MissingDependencyError

from lilbee._hub_load import HubSettingError
from lilbee.app import engine_choice, engine_service, placement, profiles
from lilbee.app import models as app_models
from lilbee.app.ingest import AddRollback
from lilbee.app.session_sources import LocatorError, posted_message
from lilbee.catalog import download, download_process, formats
from lilbee.catalog import refs as catalog_refs
from lilbee.catalog.compat import UnsupportedArchError, UnsupportedQuantError
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.types import ModelSource, ModelTask
from lilbee.core import blocked_networks
from lilbee.core.client_text import client_words, for_client, full_text, split_text
from lilbee.core.config import cfg, login_host, parsing
from lilbee.core.config.enums import CrawlRenderMode, LlmProvider
from lilbee.core.profile_files import ProfileEntry, ProfileFolder
from lilbee.crawler import runner, stored_login
from lilbee.crawler.backends.crawlberg import config as crawl_config
from lilbee.crawler.bootstrap import ChromiumMissingError
from lilbee.crawler.models import CrawlLogin
from lilbee.data.extract import xberg
from lilbee.data.extract.backends.tokenizer import TokenCountError
from lilbee.modelhub.cache_delete import removal_refusal
from lilbee.modelhub.model_manager.core import ModelManager
from lilbee.providers import factory, gguf_meta, model_ref
from lilbee.providers.backends.liter_llm import client as sdk_client
from lilbee.providers.base import NoAnswerError, ProviderError
from lilbee.providers.fleet import (
    adapters,
    binary,
    cuda_runtime,
    engine_store,
    rocm_runtime,
    tool_install,
    vram,
)
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.engine_manifest import UnsupportedOsError
from lilbee.providers.fleet.engines import canary
from lilbee.providers.fleet.engines.base import EngineName, SplitRefusedError
from lilbee.providers.fleet.engines.choice import NoEngineError
from lilbee.providers.fleet.first_use import PackNotPublishedError
from lilbee.providers.fleet.placement_spec import PlacementSpec
from lilbee.providers.roles import RoleTarget, WorkerRole
from lilbee.providers.routing_provider import RoutingProvider
from lilbee.providers.sdk_llm_provider import SdkLLMProvider
from lilbee.retrieval.query.searcher import Searcher
from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.server.anthropic_api.models import AnthropicThinking
from lilbee.server.chat_completions_api import translate
from lilbee.server.chat_completions_api.models import CompletionsMessage
from lilbee.sessions import MessageRole, StoredSourceRef
from lilbee.wiki.page import request_wiki_text
from lilbee.wiki.stats import BuildStats

_FOLDER = Path("/home/someone/models")
_MODEL = _FOLDER / "m.gguf"
_ENGINE_OUTPUT = f"ggml_abort: {_FOLDER}/kernel.cu:12 failed"
_CHAT_REF = "openai/gpt-x"
_ENTRY = CatalogModel(
    hf_repo="org/repo",
    gguf_filename="m.gguf",
    size_gb=1.0,
    min_ram_gb=2.0,
    description="",
    featured=False,
    downloads=0,
    task=ModelTask.CHAT,
)


def _refused(call: Callable[[], object], kind: type[BaseException] = ValueError) -> BaseException:
    with pytest.raises(kind) as caught:
        call()
    return caught.value


def _no_path(words: str) -> None:
    assert str(_FOLDER) not in words
    assert "ggml_abort" not in words


@pytest.mark.parametrize(
    "refuse",
    [
        pytest.param(lambda: formats._refuse_unsafe_names(["../x"]), id="unsafe-name"),
        pytest.param(
            lambda: formats._require_whole_shard_sets(
                ["model-00001-of-00002.safetensors"], ["model-00001-of-00002.safetensors"]
            ),
            id="shard-set",
        ),
        pytest.param(lambda: formats.require_declared_shards("{}", []), id="no-weight-map"),
        pytest.param(
            lambda: formats.require_declared_shards('{"weight_map": {"a": "x.safetensors"}}', []),
            id="declared-shard",
        ),
        pytest.param(
            lambda: formats._select_openvino(["openvino_language_model.xml"]), id="ir-weights"
        ),
        pytest.param(lambda: catalog_refs.parse_model_ref("org/repo#odd"), id="ref-format"),
        pytest.param(lambda: catalog_refs.parse_model_ref("org/repo#xdna"), id="ref-xdna"),
        pytest.param(lambda: catalog_refs.parse_model_ref("repo#safetensors"), id="ref-repo"),
        pytest.param(lambda: parsing.parse_bool("maybe"), id="bool"),
        pytest.param(lambda: parsing.parse_gpu_device_list("one"), id="device-index"),
        pytest.param(lambda: model_ref.parse_model_ref("bare"), id="model-ref"),
        pytest.param(lambda: translate._image_from_url("https://x.example/a.png"), id="image-url"),
        pytest.param(
            lambda: translate._message_from_request(CompletionsMessage(role="tool", content="x")),
            id="tool-call-id",
        ),
        pytest.param(
            lambda: posted_message(
                MessageRole.USER, "q", (), (StoredSourceRef("a", locator="odd"),)
            ),
            id="locator",
        ),
    ],
)
def test_a_refused_value_says_why_to_a_client(refuse: Callable[[], object]) -> None:
    error = _refused(refuse)

    assert client_words(error) == str(error)


@pytest.mark.parametrize(
    "url",
    [
        "http://a b",
        "http://host.example/?q=1",
        "http://host.example:0",
        "ftp://host.example",
        "http://user:pass@host.example",
        "http://host%20.example",
        "http://:80",
        "http://[v1.abc]",
        "http://[::1::2]",
        "http://1.2.3.4.5",
        "http://1.2.3.09",
        "http://1.2.3.256",
        "http://169.254.169.254",
    ],
)
def test_a_refused_server_url_says_why_to_a_client(url: str) -> None:
    error = _refused(lambda: blocked_networks.check_url_form(url))

    assert client_words(error) == str(error)


def test_a_url_that_the_http_library_refuses_says_so_to_a_client(monkeypatch) -> None:
    monkeypatch.setattr(httpx, "Request", mock.Mock(side_effect=httpx.InvalidURL(str(_FOLDER))))

    error = _refused(lambda: blocked_networks.check_url_form("http://host.example"))

    assert client_words(error) == "The server URL is not one lilbee can connect to."


def test_a_host_that_dns_cannot_encode_says_so_to_a_client(monkeypatch) -> None:
    refused = mock.Mock(side_effect=UnicodeError("label too long"))
    monkeypatch.setattr(socket, "getaddrinfo", refused)

    error = _refused(lambda: blocked_networks._resolved_addresses("host.example"))

    assert client_words(error) == "The URL host is not a valid host name."


def test_a_login_host_that_is_no_host_says_so_to_a_client(monkeypatch) -> None:
    monkeypatch.setattr(login_host, "login_host", lambda _value: None)

    error = _refused(lambda: login_host.refuse_unless_host("no host"))

    assert client_words(error) == login_host.LOGIN_HOST_NOT_A_HOST


def test_a_login_for_two_hosts_says_so_to_a_client(monkeypatch) -> None:
    monkeypatch.setattr(stored_login, "url_hosts", set)

    error = _refused(lambda: stored_login.crawl_login(["a", "b"], CrawlLogin(cookie="k=v")))

    assert client_words(error) == stored_login.ONE_HOST_MESSAGE.format(count=2)


def test_a_missing_browser_says_so_to_a_client(monkeypatch) -> None:
    monkeypatch.setattr(crawl_config.bootstrap, "headless_shell_executable", lambda: None)

    error = _refused(crawl_config._headless_shell, ChromiumMissingError)

    assert client_words(error) == str(error)


def test_a_thinking_budget_under_the_floor_says_so_to_a_client() -> None:
    error = _refused(lambda: AnthropicThinking(type="enabled", budget_tokens=1), ValidationError)

    assert "thinking.budget_tokens must be at least" in client_words(error)


@pytest.mark.parametrize(
    "error",
    [
        HubSettingError("HF_ENDPOINT is not a web address."),
        LocatorError("The locator is not a page."),
        UnsupportedArchError("org/repo", "odd", frozenset({"llama"})),
        UnsupportedQuantError("org/repo", "Q0"),
        UnsupportedOsError("Engine x needs a later system."),
        PackNotPublishedError("The pack is not published yet."),
        tool_install.ToolNotPublishedError("The router has no build for this computer."),
        SplitRefusedError("The engine takes no tensor split."),
        NoAnswerError("org/model gave no answer. Use another model."),
    ],
    ids=lambda error: type(error).__name__,
)
def test_an_error_class_that_lilbee_writes_for_a_client_keeps_its_words(error: Exception) -> None:
    assert client_words(error) == str(error)


class TestProviderCalls:
    """A failed call of a provider keeps its lead and loses the text of the library."""

    @pytest.fixture(autouse=True)
    def _models(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "chat_model", _CHAT_REF)
        monkeypatch.setattr(cfg, "embedding_model", _CHAT_REF)

    def _failing(self, error: Exception) -> SdkLLMProvider:
        backend = mock.Mock()
        for name in ("embed", "complete", "complete_stream", "list_chat_models"):
            getattr(backend, name).side_effect = error
        backend.pull_model.side_effect = backend.show_model.side_effect = error
        return SdkLLMProvider(backend)

    @pytest.mark.parametrize(
        ("call", "lead"),
        [
            (lambda p: p.embed(["a"]), "Embedding failed: "),
            (lambda p: p.list_chat_models("openai"), "Listing chat models failed: "),
            (lambda p: p.pull_model(_CHAT_REF), f"Cannot pull model '{_CHAT_REF}': "),
            (lambda p: p.show_model(_CHAT_REF), f"Showing model '{_CHAT_REF}' failed: "),
        ],
        ids=["embed", "list", "pull", "show"],
    )
    def test_a_library_failure(self, call: Callable[[SdkLLMProvider], object], lead: str) -> None:
        provider = self._failing(RuntimeError(_ENGINE_OUTPUT))

        error = _refused(lambda: call(provider), ProviderError)

        assert str(error) == f"{lead}{_ENGINE_OUTPUT}"
        assert client_words(error).startswith(lead)
        _no_path(client_words(error))

    def test_a_backend_that_cannot_pull(self) -> None:
        provider = self._failing(NotImplementedError())

        error = _refused(lambda: provider.pull_model(_CHAT_REF), ProviderError)

        assert client_words(error) == str(error)

    def test_a_page_with_no_text_reply(self, monkeypatch) -> None:
        provider = self._failing(RuntimeError())
        monkeypatch.setattr(provider, "chat", lambda *_a, **_k: iter(()))

        error = _refused(lambda: provider.vision_ocr(b"", _CHAT_REF), ProviderError)

        assert client_words(error) == str(error)

    def test_a_page_past_its_time(self, monkeypatch) -> None:
        provider = self._failing(RuntimeError())
        slow = mock.Mock(**{"wait.return_value": False})
        monkeypatch.setattr("lilbee.providers.sdk_llm_provider.DaemonCall", lambda *_a, **_k: slow)

        error = _refused(lambda: provider.vision_ocr(b"", _CHAT_REF, timeout=1.0), ProviderError)

        assert client_words(error) == "Vision OCR timed out after 1s."

    def test_a_setting_that_the_provider_does_not_take(self) -> None:
        ref = model_ref.parse_model_ref(_CHAT_REF)

        error = _refused(
            lambda: model_ref._refuse_unsupported({"seed": 1}, ref, ("seed",)), ProviderError
        )

        assert client_words(error) == str(error)

    def test_a_pull_with_no_library(self, monkeypatch) -> None:
        provider = RoutingProvider()
        library = SimpleNamespace(available=lambda: False)
        monkeypatch.setattr(provider, "_get_sdk_provider", lambda: library)

        error = _refused(lambda: provider.pull_model(_CHAT_REF), ProviderError)

        assert client_words(error) == str(error)

    def test_a_missing_library(self, monkeypatch) -> None:
        monkeypatch.setitem(sys.modules, "liter_llm", None)
        monkeypatch.setattr(factory.availability, "provider_sdk_available", lambda: False)
        remote = cfg.model_copy(update={"llm_provider": LlmProvider.REMOTE})

        for call in (sdk_client._require_sdk, lambda: factory.create_provider(remote)):
            error = _refused(call, ProviderError)
            assert client_words(error) == factory.availability.PROVIDER_SDK_MISSING_MESSAGE

    def test_a_hyde_search_with_no_passage(self) -> None:
        provider = mock.Mock(**{"chat.return_value": SimpleNamespace(text=" ")})
        searcher = Searcher(cfg, provider, mock.Mock(), mock.Mock(), mock.Mock(), mock.Mock())

        error = _refused(lambda: searcher._hyde_search("q", 3), ProviderError)

        assert client_words(error) == str(error)


class TestEngineChecks:
    """An engine refusal names what to do, and the log keeps the paths and the output."""

    @pytest.mark.parametrize(
        ("refuse", "reason"),
        [
            (lambda: vram._run_parser(["parser"], str(_MODEL)), "it is not a GGUF file."),
            (
                lambda: vram._parse_estimate("no json", str(_MODEL)),
                "unexpected estimator output.",
            ),
        ],
        ids=["not-gguf", "estimate"],
    )
    def test_a_model_that_cannot_be_sized_is_named_without_its_folder(
        self, refuse: Callable[[], object], reason: str
    ) -> None:
        error = _refused(refuse, ProviderError)

        assert str(_MODEL) in str(error)
        assert client_words(error) == f"Could not size the model 'm.gguf': {reason}"

    def test_an_unreadable_tensor_table_names_no_folder(self) -> None:
        with pytest.raises(ProviderError) as caught, vram._readable_tensors(str(_MODEL)):
            raise ValueError(_ENGINE_OUTPUT)

        assert str(_MODEL) in str(caught.value)
        assert client_words(caught.value) == (
            "Could not size the model 'm.gguf': the estimator returned unreadable output."
        )

    def test_an_estimator_that_fails_names_no_folder(self, monkeypatch, tmp_path) -> None:
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF")
        monkeypatch.setattr(vram, "run_bounded", lambda *_a, **_k: ("", 1))

        error = _refused(lambda: vram._run_parser(["parser"], str(model)), ProviderError)

        assert str(model) in str(error)
        assert client_words(error) == (
            "Could not size the model 'm.gguf': the memory estimator failed to run."
        )

    def test_an_unreadable_header_names_no_folder(self, monkeypatch) -> None:
        monkeypatch.setattr(vram, "resolve_gguf_parser", lambda: Path("parser"))
        monkeypatch.setattr(vram, "_run_parser", lambda *_a: "no json")
        vram._cached_attention_shape.cache_clear()

        error = _refused(
            lambda: vram._cached_attention_shape("engine", str(_MODEL), 0, 0), ProviderError
        )

        assert str(_MODEL) in str(error)
        assert client_words(error) == (
            "Could not size the model 'm.gguf': the estimator returned unreadable output."
        )

    def test_a_missing_projector_names_no_folder(self, tmp_path) -> None:
        error = _refused(
            lambda: gguf_meta.find_mmproj_for_model(tmp_path / "m.gguf"), ProviderError
        )

        assert str(tmp_path) in str(error)
        assert str(tmp_path) not in client_words(error)
        assert "No mmproj (CLIP projection) file found for vision model m.gguf" in client_words(
            error
        )

    def test_a_failed_start_check_keeps_its_detail(self, monkeypatch) -> None:
        verdict = SimpleNamespace(ok=False, detail=_ENGINE_OUTPUT)
        monkeypatch.setattr(canary, "gates", lambda *_a: True)
        monkeypatch.setattr(canary, "check", lambda *_a: verdict)
        adapter = SimpleNamespace(name="openvino", served_roles=())

        error = _refused(
            lambda: canary.require_pass(adapter, WorkerRole.EMBED, _MODEL, RoleTarget.CPU),
            ProviderError,
        )

        assert _ENGINE_OUTPUT in str(error)
        assert "its start check failed" in client_words(error)
        _no_path(client_words(error))

    def test_a_cuda_build_with_no_card_keeps_the_probe_output(self, monkeypatch) -> None:
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(cuda_runtime, "is_cuda_build", lambda _binary: True)
        monkeypatch.setattr(cuda_runtime.model_cache, "has_nvidia_gpu", lambda: True)

        error = _refused(
            lambda: cuda_runtime.assert_cuda_devices_usable(_MODEL, [], _ENGINE_OUTPUT),
            ProviderError,
        )

        assert "The engine found no GPU" in client_words(error)
        _no_path(client_words(error))

    def test_a_rocm_build_with_no_card_keeps_the_probe_output(self, monkeypatch) -> None:
        monkeypatch.setattr(sys, "platform", "linux")
        for name in ("is_rocm_build", "_amd_gpu_present", "_amd_discrete_gpu_proven"):
            monkeypatch.setattr(rocm_runtime, name, lambda *_a: True)

        error = _refused(
            lambda: rocm_runtime.assert_rocm_devices_usable(_MODEL, [], _ENGINE_OUTPUT),
            ProviderError,
        )

        assert "The engine found no GPU" in client_words(error)
        _no_path(client_words(error))

    def test_a_card_without_kernels_is_named_to_a_client(self, monkeypatch) -> None:
        monkeypatch.setattr(rocm_runtime, "_hsa_override_gfx", lambda: None)
        monkeypatch.setattr(rocm_runtime, "_host_amd_gfx_targets", lambda: {"gfx1031"})
        monkeypatch.setattr(rocm_runtime, "_bundled_rocblas_gfx_targets", lambda _b: {"gfx1030"})
        card = FleetDevice("ROCm", 0, "AMD", 1, 1)

        error = _refused(
            lambda: rocm_runtime._assert_rocblas_covers_enumerated_devices(_MODEL, [card]),
            ProviderError,
        )

        assert client_words(error) == str(error)

    def test_a_build_with_no_rank_pooling_names_no_path(self, monkeypatch) -> None:
        monkeypatch.setattr(adapters, "engine_help", lambda _binary: "--model PATH")
        spec = adapters.ROLE_SPECS[WorkerRole.RERANK]

        error = _refused(lambda: adapters._require_rank_pooling(_MODEL, spec), ProviderError)

        assert str(_MODEL) in str(error)
        assert "This engine build cannot score rerank results." in client_words(error)
        _no_path(client_words(error))


class TestFiles:
    """A failure on a file of this computer names no folder to a client."""

    def test_a_disk_with_no_room_names_the_shortfall(self, monkeypatch) -> None:
        monkeypatch.setattr(engine_store, "disk_shortfall", lambda *_a: "Not enough disk space.")

        error = _refused(
            lambda: engine_store.require_unpack_space(_FOLDER, "engine x", 1),
            engine_store.EngineDiskError,
        )

        assert client_words(error) == "Not enough disk space."

    def test_a_file_that_cannot_be_deleted_names_no_path(self) -> None:
        error = removal_refusal("org/repo", _MODEL, "denied", in_use=True)

        assert str(_MODEL) in str(error)
        assert client_words(error) == (
            "Could not delete a file of org/repo. Check the server logs for details."
        )

    def test_a_tool_archive_that_lacks_a_file_is_named(self, tmp_path) -> None:
        tar, bundle = tmp_path / "a.tar.gz", tmp_path / "a.zip"
        with tarfile.open(tar, "w:gz") as archive:
            folder = tarfile.TarInfo("tool")
            folder.type = tarfile.DIRTYPE
            archive.addfile(folder)
        with zipfile.ZipFile(bundle, "w") as archive:
            archive.writestr("other", b"")

        for unpack, path, name in (
            (tool_install._unpack_tar, tar, "gone"),
            (tool_install._unpack_tar, tar, "tool"),
            (tool_install._unpack_zip, bundle, "gone"),
        ):
            error = _refused(
                lambda unpack=unpack, path=path, name=name: unpack(path, (name,), tmp_path),
                tool_install.ToolArchiveError,
            )
            assert client_words(error) == str(error)

    def test_a_tool_archive_with_no_licence_is_named(self, tmp_path) -> None:
        path, stage = tmp_path / "a.tar.gz", tmp_path / "stage"
        stage.mkdir()
        with tarfile.open(path, "w:gz") as archive:
            for name in ("tool", tool_install.LICENCE_FILE):
                entry = tarfile.TarInfo(name)
                entry.size = 1
                archive.addfile(entry, io.BytesIO(b"x"))
        asset = tool_install.ToolAsset("a", "0", 1, tool_install.ArchiveKind.TAR_GZ, "tool")

        error = _refused(
            lambda: tool_install._unpack_archive(asset, path, stage, "The tool"),
            tool_install.ToolArchiveError,
        )

        assert client_words(error) == str(error)

    def test_a_download_child_that_ends_is_named(self) -> None:
        entry = SimpleNamespace(hf_repo="org/repo")

        error = download_process._died_silently(entry, SimpleNamespace(exitcode=9))

        assert client_words(error) == str(error)

    def test_a_download_that_stalls_is_named(self, monkeypatch, tmp_path) -> None:
        stalled = mock.Mock(side_effect=download_process._ChildStalledError)
        monkeypatch.setattr(download_process, "_run_one_attempt", stalled)

        error = _refused(
            lambda: download_process.download_in_subprocess(
                _ENTRY,
                tmp_path,
                None,
                on_progress=None,
                cancel=mock.Mock(**{"is_set.return_value": False}),
                engine=None,
            ),
            RuntimeError,
        )

        assert client_words(error) == str(error)

    def test_the_failure_of_a_download_child_keeps_its_client_words(self) -> None:
        cause = split_text(_ENGINE_OUTPUT, "The download failed.")
        failed = download_process._Failed(kind="failed", error_type="OSError", message=cause)

        error = _refused(
            lambda: download_process._apply(failed, None, None, mock.Mock(), []), RuntimeError
        )

        assert str(error) == _ENGINE_OUTPUT
        assert client_words(error) == "The download failed."


def test_a_model_of_a_local_server_says_where_to_remove_it(tmp_path) -> None:
    manager = ModelManager(tmp_path, cfg, hf_client=mock.Mock())

    error = _refused(lambda: manager.remove("ollama/x", ModelSource.OLLAMA))

    assert client_words(error) == str(error)


def test_the_notice_of_a_pull_that_no_engine_loads_keeps_its_cause(monkeypatch, tmp_path) -> None:
    manager = ModelManager(tmp_path, cfg, hf_client=mock.Mock())
    refused = NoEngineError(_ENGINE_OUTPUT)
    monkeypatch.setattr(manager, "require_engine", mock.Mock(side_effect=refused))

    engine, notice = manager._pull_engine("org/repo#safetensors")

    assert engine is None
    assert full_text(notice) == str(refused)
    assert notice == client_words(refused)


def test_an_unreadable_choice_keeps_the_client_words_of_the_engine_notice(monkeypatch) -> None:
    notice = split_text(_ENGINE_OUTPUT, "No engine runs it.")
    chosen = engine_choice.EngineChoice(None, notice=notice)
    monkeypatch.setattr(engine_choice, "_parse_choices", lambda _choices: None)
    monkeypatch.setattr(engine_choice, "choose_engine", lambda **_k: chosen)
    monkeypatch.setattr(engine_choice, "_listing_engines", lambda *_a: None)
    monkeypatch.setattr(engine_choice, "outdated_engines", lambda _installed: {})

    made = engine_choice._choice_for(cfg, "org/repo/m.gguf", mock.Mock(), WorkerRole.CHAT)

    assert made.notice is not None
    assert _ENGINE_OUTPUT in full_text(made.notice)
    assert made.notice.endswith("No engine runs it.")
    _no_path(made.notice)


def test_a_failed_wiki_call_records_its_client_words() -> None:
    provider = mock.Mock(**{"get_capabilities.return_value": []})
    provider.chat.side_effect = RuntimeError(_ENGINE_OUTPUT)
    stats = BuildStats()

    assert request_wiki_text("s", "p", provider, cfg, stats) is None

    assert full_text(stats.last_model_failure) == _ENGINE_OUTPUT
    _no_path(stats.last_model_failure)


class TestRecordedReasons:
    """A reason that lilbee keeps for later holds both the full text and the client's words."""

    @pytest.fixture
    def refused_spec(self, monkeypatch) -> None:
        """A saved placement whose refusal quotes the text of the JSON library."""
        monkeypatch.setattr(placement, "_active_spec", lambda: PlacementSpec.from_json("{"))

    def test_an_unread_placement_of_a_planned_host(self, monkeypatch, refused_spec) -> None:
        monkeypatch.setattr(placement, "_resolve", mock.Mock())
        monkeypatch.setattr(placement, "_view", lambda *_a, **fields: fields)

        refusal = placement._read_placement(mock.Mock())["refusal"]

        assert "Expecting" in full_text(refusal)
        assert "Expecting" not in refusal
        assert refusal.startswith("placement is not valid JSON: ")

    def test_an_unread_placement_of_a_host_with_no_engine(self, refused_spec) -> None:
        refusal = placement._no_engine_view(mock.Mock(notices={})).refusal

        assert refusal is not None and "Expecting" in full_text(refusal)
        assert "Expecting" not in refusal

    def test_a_model_that_no_engine_loads(self, monkeypatch) -> None:
        refused = for_client(NoEngineError(_ENGINE_OUTPUT), "No engine runs it.")
        manager = mock.Mock(**{"require_engine.side_effect": refused})
        services = SimpleNamespace(model_manager=manager)
        monkeypatch.setattr(app_models, "get_services", lambda: services)

        notice = app_models._no_engine_notice("org/repo")

        assert full_text(notice) == _ENGINE_OUTPUT
        assert notice == "No engine runs it."

    def test_the_write_that_a_cancelled_add_carries(self) -> None:
        cancelled = TaskCancelledError()
        cancelled.__cause__ = RuntimeError(_ENGINE_OUTPUT)
        rollback = AddRollback()

        rollback.note_error(cancelled)

        assert full_text(rollback.error) == _ENGINE_OUTPUT
        _no_path(rollback.error)

    def test_an_engine_of_the_package_whose_server_path_is_refused(self, monkeypatch) -> None:
        refusal = split_text(
            f"No llama-server at {_MODEL}. Correct or clear it.",
            "No llama-server there. Correct or clear it.",
        )
        monkeypatch.setattr(engine_service, "packs_supply_server", lambda: False)
        monkeypatch.setattr(engine_service, "configured_server_refusal", lambda: refusal)

        error = _refused(
            lambda: engine_service.install(EngineName.LLAMA.value),
            engine_service.EngineRefusedError,
        )

        assert str(_MODEL) in str(error)
        assert client_words(error).startswith("No llama-server there. Correct or clear it")
        _no_path(client_words(error))

    def test_a_broken_profile_that_is_used(self) -> None:
        reason = split_text(f"Cannot read {_FOLDER}.", "Cannot read the file.")
        entry = ProfileEntry("Bad", ProfileFolder.GLOBAL, _FOLDER / "bad.toml", None, reason)

        error = _refused(lambda: profiles._valid_file(entry))

        assert str(_FOLDER) in str(error)
        assert client_words(error) == "Profile 'Bad' cannot be used: Cannot read the file."

    def test_a_model_cache_that_cannot_be_read(self) -> None:
        error = download._unreadable_cache(_FOLDER, PermissionError(13, "denied"))

        assert str(_FOLDER) in str(error)
        assert client_words(error) == (
            "Cannot read the model cache folder. Check that lilbee can read and write that folder."
        )

    def test_a_set_server_path_that_is_not_a_file(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "llama_server_path", str(_MODEL))

        refusal = binary.configured_server_refusal()

        fix = "Correct or clear it."
        assert full_text(refusal) == f"LILBEE_LLAMA_SERVER_PATH is not a file: {_MODEL}. {fix}"
        assert refusal == f"LILBEE_LLAMA_SERVER_PATH is not a file. {fix}"

    def test_a_pull_that_no_engine_loads(self, tmp_path) -> None:
        refused = for_client(NoEngineError(_ENGINE_OUTPUT), "No engine runs it.")
        manager = ModelManager(tmp_path, cfg, hf_client=mock.Mock())
        manager.require_engine = mock.Mock(side_effect=refused)

        engine, notice = manager._pull_engine("org/repo#mlx")

        assert engine is None
        assert full_text(notice) == _ENGINE_OUTPUT
        assert notice == "No engine runs it."

    async def test_a_page_that_the_crawler_cannot_fetch(self, monkeypatch) -> None:
        monkeypatch.setattr(
            runner, "fetcher_from_config", mock.Mock(side_effect=RuntimeError(_ENGINE_OUTPUT))
        )

        page = await runner._fetch_single_page(
            "https://example.com", CrawlRenderMode.HTTP, None, CrawlLogin()
        )

        assert full_text(page.error) == _ENGINE_OUTPUT
        _no_path(page.error)

    async def test_a_batch_whose_reader_is_missing(self, monkeypatch) -> None:
        missing = MissingDependencyError(f"pdfium: could not load {_FOLDER}/libpdfium.so")
        monkeypatch.setattr("xberg.progress.extract_batch", mock.AsyncMock(side_effect=missing))
        item = xberg.BatchItem(b"%PDF", "application/pdf", "a.pdf", None)

        with pytest.raises(RuntimeError) as raised:
            await xberg.aextract_batch([item], ExtractionConfig())

        assert str(_FOLDER) in str(raised.value)
        assert client_words(raised.value) == xberg.UNREAD_FOR_CLIENT

    async def test_a_batch_item_that_its_reader_fails(self, monkeypatch) -> None:
        failed = SimpleNamespace(index=0, message=_ENGINE_OUTPUT)
        reply = SimpleNamespace(errors=[failed], results=[])
        monkeypatch.setattr("xberg.progress.extract_batch", mock.AsyncMock(return_value=reply))
        item = xberg.BatchItem(b"%PDF", "application/pdf", "a.pdf", None)

        [error] = await xberg.aextract_batch([item], ExtractionConfig())

        assert isinstance(error, RuntimeError)
        assert (str(error), client_words(error)) == (_ENGINE_OUTPUT, xberg.UNREAD_FOR_CLIENT)

    async def test_a_document_whose_reader_is_missing(self, monkeypatch) -> None:
        missing = MissingDependencyError(f"pdfium: could not load {_FOLDER}/libpdfium.so")
        monkeypatch.setattr("xberg.progress.extract", mock.AsyncMock(side_effect=missing))

        with pytest.raises(RuntimeError) as raised:
            await xberg.aextract_document(b"%PDF", "application/pdf", config=ExtractionConfig())

        assert str(_FOLDER) in str(raised.value)
        assert client_words(raised.value) == xberg.UNREAD_FOR_CLIENT

    async def test_a_document_that_its_reader_fails(self, monkeypatch) -> None:
        reply = SimpleNamespace(errors=[SimpleNamespace(message=_ENGINE_OUTPUT)], results=[])
        monkeypatch.setattr("xberg.progress.extract", mock.AsyncMock(return_value=reply))

        with pytest.raises(RuntimeError) as raised:
            await xberg.aextract_document(b"%PDF", "application/pdf", config=ExtractionConfig())

        said = (str(raised.value), client_words(raised.value))
        assert said == (_ENGINE_OUTPUT, xberg.UNREAD_FOR_CLIENT)

    def test_a_failed_token_count(self) -> None:
        error = TokenCountError()

        assert client_words(error) == str(error)
