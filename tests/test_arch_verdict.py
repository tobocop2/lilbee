"""The architecture verdict across the engines a computer can run."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from litestar.exceptions import HTTPException
from typer.testing import CliRunner

from conftest import make_test_catalog_model
from lilbee._generated.engine_archs import (
    IK_LLAMA_ARCHS,
    LLAMA_CPP_ARCHS,
    TEI_CPU_METAL_MODEL_TYPES,
    TEI_CUDA_MODEL_TYPES,
)
from lilbee.app import engine_choice
from lilbee.app.models import PullStatus
from lilbee.app.services import get_services
from lilbee.catalog import picks, runnable
from lilbee.catalog import query as _query
from lilbee.catalog.compat import (
    UnsupportedArchError,
    candidates,
    classify,
    listed_names,
)
from lilbee.catalog.download import rank_gguf_candidates, repo_role, resolve_filename
from lilbee.catalog.header_probe import GgufHeader
from lilbee.catalog.hf_client import config_identifiers
from lilbee.catalog.models import CatalogModel, CatalogResult
from lilbee.catalog.query import get_catalog
from lilbee.catalog.runnable import EngineOffer, EngineState, runnable_engines
from lilbee.catalog.types import (
    ArchKey,
    DeclaredArch,
    ModelCompat,
    ModelFormat,
    ModelSource,
    ModelTask,
)
from lilbee.cli.model import model_app
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.widgets.task_bar_controller import _download_target
from lilbee.core.config import DEFAULT_HTTP_TIMEOUT, cfg
from lilbee.mcp_server import model_pull
from lilbee.modelhub.model_manager import ModelManager
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS, NoEngineError, choose_engine
from lilbee.providers.fleet.engines.tei import BuildPick
from lilbee.providers.fleet.host_caps import collect
from lilbee.providers.roles import WorkerRole
from lilbee.server.handlers.models import enforce_pull_arch_compat
from lilbee.server.routes.models import models_pull_route
from tests._litestar_test_client import create_test_client
from tests.conftest import stub_hf_listing

LINUX = collect(system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=None)
IK = ADAPTERS[EngineName.IK_LLAMA]
MISTRAL = ADAPTERS[EngineName.MISTRAL]
OVMS = ADAPTERS[EngineName.OVMS]
GGUF = ModelFormat.GGUF
BOTH = {EngineName.LLAMA: frozenset({GGUF}), EngineName.IK_LLAMA: frozenset({GGUF})}


def test_declared_arch_names_each_identifier_by_key() -> None:
    declared = DeclaredArch(ModelFormat.SAFETENSORS, model_type="bert", classes=("BertModel",))
    assert declared.names(ArchKey.MODEL_TYPE) == {"bert"}
    assert declared.names(ArchKey.CLASSES) == {"BertModel"}
    assert declared.names(ArchKey.GGUF) == frozenset()
    assert declared.stated
    assert not DeclaredArch().stated


@pytest.mark.parametrize(
    ("engines", "arch", "expected"),
    [
        ([LLAMA], "llama", ModelCompat.SUPPORTED),
        ([LLAMA], "no-such-arch", ModelCompat.UNSUPPORTED),
        ([LLAMA, IK], "dflash-draft", ModelCompat.SUPPORTED),
        ([LLAMA], "dflash-draft", ModelCompat.UNSUPPORTED),
        ([], "llama", ModelCompat.UNKNOWN),
        ([LLAMA], "", ModelCompat.UNKNOWN),
    ],
)
def test_the_verdict_is_over_every_runnable_engine(
    engines: list, arch: str, expected: ModelCompat
) -> None:
    assert classify(DeclaredArch(gguf=arch), None, engines, LINUX) is expected


def test_an_engine_with_no_closed_set_never_refuses() -> None:
    declared = DeclaredArch(ModelFormat.OPENVINO, classes=("NoSuchForCausalLM",))
    assert classify(declared, None, [OVMS], LINUX) is not ModelCompat.UNSUPPORTED


def test_listed_names_join_the_sets_of_the_candidates() -> None:
    names = listed_names(DeclaredArch(gguf="llama"), None, [LLAMA, IK], LINUX)
    assert {"llama", "dflash-draft"} <= names


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"model_type": "bert", "architectures": ["BertModel"]}, ("bert", ("BertModel",))),
        ({"architectures": "BertModel"}, ("", ())),
        ({"model_type": 3}, ("", ())),
        (None, ("", ())),
    ],
)
def test_config_identifiers_read_only_well_formed_values(config, expected) -> None:
    assert config_identifiers(config) == expected


def test_runnable_engines_are_the_installed_and_the_installable(monkeypatch) -> None:
    monkeypatch.setattr("lilbee.providers.fleet.engines.choice.install_offered", lambda *_: True)
    offers = [
        EngineOffer(LLAMA, EngineState.INSTALLED),
        EngineOffer(IK, EngineState.INSTALLABLE),
        EngineOffer(MISTRAL, EngineState.UNAVAILABLE),
    ]
    assert runnable_engines(LINUX, offers) == [LLAMA, IK]


def _row(repo: str, arch: str) -> CatalogModel:
    return CatalogModel(
        hf_repo=repo,
        gguf_filename="*.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=10,
        task=ModelTask.CHAT,
        architecture=arch,
    )


def _listing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _query, "default_offers", lambda: [EngineOffer(LLAMA, EngineState.INSTALLED)]
    )
    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    stub_hf_listing(
        monkeypatch,
        {"text-generation": [_row("a/known", "llama"), _row("b/unlisted", "no-such-arch")]},
    )


def test_the_catalog_hides_a_row_no_engine_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    _listing(monkeypatch)
    result = get_catalog(task=ModelTask.CHAT, hf_client=get_services().hf_client)
    assert [m.hf_repo for m in result.models] == ["a/known"]
    assert [(h.hf_repo, h.reason) for h in result.hidden] == [("b/unlisted", "unsupported_arch")]


class _Installed:
    def list_installed(self) -> list[str]:
        return ["b/unlisted/model.gguf"]

    def installed_entries(self) -> list[CatalogModel]:
        return []


def test_an_installed_model_stays_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    _listing(monkeypatch)
    result = get_catalog(
        task=ModelTask.CHAT, hf_client=get_services().hf_client, model_manager=_Installed()
    )
    assert {m.hf_repo for m in result.models} == {"a/known", "b/unlisted"}


def _choose(listed: frozenset[EngineName] | None, preferred: str = "auto"):
    return choose_engine(
        fmt=GGUF,
        host=lambda: LINUX,
        installed=BOTH,
        preferred=preferred,
        override=None,
        role=WorkerRole.CHAT,
        model="org/m",
        listed=listed,
    )


def test_an_engine_that_does_not_list_the_model_is_not_the_default() -> None:
    assert _choose(None).name is EngineName.LLAMA
    only_ik = _choose(frozenset({EngineName.IK_LLAMA}))
    assert only_ik.name is not EngineName.LLAMA


def test_a_preference_that_does_not_list_the_model_is_skipped() -> None:
    choice = _choose(frozenset({EngineName.LLAMA}), preferred=EngineName.IK_LLAMA.value)
    assert choice.name is EngineName.LLAMA
    assert choice.notice == (
        "Engine ik_llama.cpp does not support the architecture of org/m. Using llama.cpp."
    )


def test_a_skipped_preference_with_no_default_says_why_there_is_no_engine() -> None:
    only_ik = frozenset({EngineName.IK_LLAMA})
    choice = _choose(only_ik, preferred=EngineName.LLAMA.value)
    assert choice.name is None
    assert choice.notice == _choose(only_ik).notice


def _installed(monkeypatch: pytest.MonkeyPatch, path: Path | None) -> None:
    def resolve(ref: str, registry: object) -> Path:
        if path is None:
            raise ProviderError("not installed")
        return path

    monkeypatch.setattr(engine_choice, "resolve_model_path", resolve)
    monkeypatch.setattr(runnable, "session_host", lambda: LINUX)


def test_a_gguf_install_names_the_engines_that_list_it(monkeypatch, tmp_path) -> None:
    _installed(monkeypatch, tmp_path / "m.gguf")
    monkeypatch.setattr(
        engine_choice, "read_gguf_metadata", lambda _: {"architecture": "dflash-draft"}
    )
    listed = engine_choice._listing_engines(cfg, "org/repo/m.gguf", BOTH, WorkerRole.CHAT)
    assert listed == {EngineName.IK_LLAMA}


def test_a_run_skips_a_preferred_engine_that_does_not_list_the_model(monkeypatch, tmp_path) -> None:
    only_llama = min(LLAMA_CPP_ARCHS - IK_LLAMA_ARCHS)
    _installed(monkeypatch, tmp_path / "m.gguf")
    monkeypatch.setattr(engine_choice, "installed_engines", lambda: BOTH)
    monkeypatch.setattr(engine_choice, "read_gguf_metadata", lambda _: {"architecture": only_llama})
    cfg.preferred_engine = EngineName.IK_LLAMA.value
    assert engine_choice.engine_for_ref("org/repo/m.gguf", cfg).name == EngineName.LLAMA


def test_a_folder_install_reads_its_config(monkeypatch, tmp_path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    _installed(monkeypatch, tmp_path)
    declared = engine_choice._installed_arch(cfg, "org/repo#mlx")
    assert declared == DeclaredArch(ModelFormat.MLX, model_type="llama")


@pytest.mark.parametrize("ref", ["", "org/repo/m.gguf"])
def test_a_model_that_is_not_installed_restricts_nothing(monkeypatch, ref) -> None:
    _installed(monkeypatch, None)
    assert engine_choice._listing_engines(cfg, ref, BOTH, WorkerRole.CHAT) is None


def test_an_architecture_no_installed_engine_lists_restricts_nothing(monkeypatch, tmp_path) -> None:
    _installed(monkeypatch, tmp_path / "m.gguf")
    monkeypatch.setattr(
        engine_choice, "read_gguf_metadata", lambda _: {"architecture": "no-such-arch"}
    )
    assert engine_choice._listing_engines(cfg, "org/repo/m.gguf", BOTH, WorkerRole.CHAT) is None


def test_a_catalog_model_declares_what_its_repo_states() -> None:
    model = make_test_catalog_model()
    assert model.declared == DeclaredArch(model.format, model.architecture)


@pytest.mark.parametrize(
    ("declared", "label"),
    [
        (DeclaredArch(gguf="llama"), "llama"),
        (DeclaredArch(ModelFormat.MLX, model_type="bert", classes=("BertModel",)), "BertModel"),
        (DeclaredArch(ModelFormat.MLX, model_type="bert"), "bert"),
        (DeclaredArch(ModelFormat.MLX), ""),
    ],
)
def test_declared_arch_label_names_what_the_model_states(
    declared: DeclaredArch, label: str
) -> None:
    assert declared.label == label


def test_an_npu_model_has_no_architecture_to_refuse(monkeypatch: pytest.MonkeyPatch) -> None:
    def read(*_: object) -> None:
        raise AssertionError("an NPU ref has no architecture to read")

    manager = get_services().model_manager
    monkeypatch.setattr(manager, "_header_arch", read)
    monkeypatch.setattr(manager, "_config_arch", read)
    manager.enforce_arch_compat("model:1b#xdna")


def test_the_terminal_catalog_passes_the_installed_models(monkeypatch) -> None:
    passed: list[object] = []

    def listing(**kwargs: object) -> CatalogResult:
        passed.append(kwargs["model_manager"])
        return CatalogResult(total=0, limit=1, offset=0, models=[])

    monkeypatch.setattr("lilbee.cli.tui.screens.catalog.get_catalog", listing)
    screen = CatalogScreen()
    screen._fetch_hf_page_for_task(ModelTask.CHAT, 0)
    CatalogScreen._fetch_hf_search.__wrapped__(screen, "query", ModelTask.CHAT, 0)
    assert passed == [get_services().model_manager] * 2


def test_the_terminal_download_says_no_engine_supports_the_model(monkeypatch) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise UnsupportedArchError("a/b", "no-such-arch", frozenset())

    monkeypatch.setattr("lilbee.app.models.pull_model_data", refuse)
    with pytest.raises(RuntimeError) as refused:
        _download_target(MagicMock(), make_test_catalog_model())
    assert str(refused.value) == "No engine on this computer supports architecture no-such-arch."


def test_mistral_lists_classes_for_a_folder_model() -> None:
    every = MISTRAL.arch_set(ModelFormat.SAFETENSORS, None, LINUX)
    chat = MISTRAL.arch_set(ModelFormat.SAFETENSORS, WorkerRole.CHAT, LINUX)
    assert every is not None and chat is not None
    assert every.key is ArchKey.CLASSES
    assert chat.names < every.names


UNLISTED = {"model_type": "no-such-type", "architectures": ["NoSuchForCausalLM"]}
TEI_ONLY = {"model_type": "nomic_bert", "architectures": ["NomicBertModel"]}
FOLDER_ENGINES = (EngineName.TEI, EngineName.MISTRAL)


def _hub(monkeypatch: pytest.MonkeyPatch, pipeline_tag: str, config: dict | None = None) -> None:
    """A Linux host with the folder engines installed, and one repo record on the Hub."""
    offers = [EngineOffer(ADAPTERS[name], EngineState.INSTALLED) for name in FOLDER_ENGINES]
    monkeypatch.setattr(runnable, "session_host", lambda: LINUX)
    monkeypatch.setattr(runnable, "default_offers", lambda: offers)
    record = SimpleNamespace(pipeline_tag=pipeline_tag, siblings=[])
    monkeypatch.setattr("lilbee.catalog.download._model_info", lambda *_: record)
    monkeypatch.setattr("lilbee.catalog.download.repo_role", repo_role)
    monkeypatch.setattr("lilbee.catalog.hf_client.read_model_config", lambda _: config)


def test_a_folder_pull_is_refused_for_an_architecture_no_engine_lists(monkeypatch) -> None:
    _hub(monkeypatch, "text-generation", UNLISTED)
    with pytest.raises(UnsupportedArchError) as refused:
        get_services().model_manager.enforce_arch_compat("acme/model#safetensors")
    assert refused.value.architecture == "NoSuchForCausalLM"


async def test_the_pull_route_refuses_a_folder_model_before_the_stream(monkeypatch) -> None:
    _hub(monkeypatch, "text-generation", UNLISTED)
    with pytest.raises(HTTPException) as refused:
        await enforce_pull_arch_compat("acme/model#safetensors")
    assert refused.value.status_code == 409
    assert refused.value.extra["total_supported"] > 0


@pytest.mark.parametrize(
    ("pipeline_tag", "refused"), [("text-generation", True), ("feature-extraction", False)]
)
def test_a_pull_judges_the_role_the_catalog_judges(monkeypatch, pipeline_tag, refused) -> None:
    _hub(monkeypatch, pipeline_tag, TEI_ONLY)
    expected = pytest.raises(UnsupportedArchError) if refused else nullcontext()
    with expected:
        get_services().model_manager.enforce_arch_compat("acme/model#safetensors")


@pytest.mark.parametrize(("pipeline_tag", "picked"), [("text-ranking", 1), ("text-generation", 0)])
def test_the_file_resolver_judges_the_role_of_the_repo(monkeypatch, pipeline_tag, picked) -> None:
    ranked = rank_gguf_candidates(["m-Q4_K_M.gguf", "m-Q8_0.gguf"])
    archs = {ranked[0]: min(IK_LLAMA_ARCHS - LLAMA_CPP_ARCHS), ranked[1]: "llama"}
    _hub(monkeypatch, pipeline_tag)
    offers = [EngineOffer(e, EngineState.INSTALLED) for e in (LLAMA, IK)]
    monkeypatch.setattr(runnable, "default_offers", lambda: offers)
    monkeypatch.setattr("lilbee.catalog.download._repo_sibling_files", lambda _: list(ranked))
    monkeypatch.setattr(
        "lilbee.catalog.download.file_header",
        lambda _, name: GgufHeader(architecture=archs[name]),
    )
    entry = replace(make_test_catalog_model(), gguf_filename="*.gguf")
    assert resolve_filename(entry, LLAMA) == ranked[picked]


@pytest.mark.parametrize("error", [PermissionError("gated"), RuntimeError("offline")])
def test_a_repo_the_hub_does_not_describe_has_no_role(monkeypatch, error) -> None:
    def fail(*_: object) -> None:
        raise error

    monkeypatch.setattr("lilbee.catalog.download._model_info", fail)
    assert repo_role("acme/model") is None


@pytest.mark.parametrize("offered", [True, False])
def test_an_installable_engine_counts_only_with_an_install_offer(monkeypatch, offered) -> None:
    monkeypatch.setattr("lilbee.providers.fleet.engines.choice.install_offered", lambda *_: offered)
    engines = runnable_engines(LINUX, [EngineOffer(LLAMA, EngineState.INSTALLABLE)])
    assert engines == ([LLAMA] if offered else [])


def test_an_engine_the_host_refuses_does_not_count() -> None:
    offers = [EngineOffer(ADAPTERS[EngineName.MLX], EngineState.INSTALLED)]
    assert runnable_engines(LINUX, offers) == []


def test_picks_leave_out_an_architecture_no_engine_lists(monkeypatch) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: LINUX)
    monkeypatch.setattr(
        runnable, "default_offers", lambda: [EngineOffer(LLAMA, EngineState.INSTALLED)]
    )
    stub_hf_listing(
        monkeypatch,
        {"text-generation": [_row("a/known", "llama"), _row("b/unlisted", "no-such-arch")]},
    )
    found = picks._fetch_trending(
        ModelTask.CHAT,
        10,
        hf_client=get_services().hf_client,
        reads=picks._ProjectorReads(answers={}),
    )
    assert [m.hf_repo for m in found] == ["a/known"]


def test_mlx_refuses_a_model_type_it_does_not_load() -> None:
    declared = DeclaredArch(ModelFormat.MLX, model_type="no-such-type")
    mlx = ADAPTERS[EngineName.MLX]
    assert classify(declared, WorkerRole.CHAT, [mlx], LINUX) is ModelCompat.UNSUPPORTED


@pytest.mark.parametrize(
    ("backend", "model_types"),
    [("cuda-sm80", TEI_CUDA_MODEL_TYPES), ("cpu", TEI_CPU_METAL_MODEL_TYPES)],
)
def test_tei_lists_the_set_of_the_build_for_the_host(monkeypatch, backend, model_types) -> None:
    tei = ADAPTERS[EngineName.TEI]
    monkeypatch.setattr(type(tei), "pick_build", lambda _self, _host: BuildPick(backend))
    known = tei.arch_set(ModelFormat.SAFETENSORS, WorkerRole.EMBED, LINUX)
    assert known is not None
    assert known.names == model_types


MAC = collect(system="Darwin", machine="arm64", cpu_info={}, nvidia=None)
CHAT_ONLY_CLASS = "Phi3ForCausalLM"
NO_NPU = collect(system="Linux", machine="x86_64", cpu_info={}, nvidia=None, accel_devices=[])
XDNA2 = collect(
    system="Linux",
    machine="x86_64",
    cpu_info={},
    nvidia=None,
    accel_devices=[("0x1022", "0x17f0")],
)


@pytest.mark.parametrize(
    ("ref", "host"),
    [("acme/model#mlx", LINUX), ("acme/model#openvino", MAC), ("model:1b#xdna", NO_NPU)],
)
async def test_a_format_the_catalog_hides_is_refused_by_the_pull(monkeypatch, ref, host) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    fetched = MagicMock()
    monkeypatch.setattr("lilbee.catalog.download_model", fetched)
    manager = get_services().model_manager
    with pytest.raises(NoEngineError, match="--allow-unsupported"):
        manager.pull(ref, ModelSource.NATIVE)
    fetched.assert_not_called()
    with pytest.raises(HTTPException) as refused:
        await enforce_pull_arch_compat(ref)
    assert refused.value.status_code == 409


def test_a_role_reads_only_its_own_set() -> None:
    declared = DeclaredArch(ModelFormat.SAFETENSORS, classes=(CHAT_ONLY_CLASS,))
    assert classify(declared, WorkerRole.CHAT, [MISTRAL], LINUX) is ModelCompat.SUPPORTED
    assert classify(declared, WorkerRole.EMBED, [MISTRAL], LINUX) is ModelCompat.UNSUPPORTED
    embed = MISTRAL.arch_set(ModelFormat.SAFETENSORS, WorkerRole.EMBED, LINUX)
    assert embed is not None
    assert listed_names(declared, WorkerRole.EMBED, [MISTRAL], LINUX) == embed.names


def test_candidates_leave_out_a_format_the_engine_refuses_for_the_role() -> None:
    assert candidates([MISTRAL], ModelFormat.GGUF, WorkerRole.EMBED) == []
    assert candidates([MISTRAL], ModelFormat.GGUF, WorkerRole.CHAT) == [MISTRAL]


def test_listed_names_read_only_the_engines_that_serve_the_role() -> None:
    declared = DeclaredArch(ModelFormat.SAFETENSORS, classes=(CHAT_ONLY_CLASS,))
    tei = ADAPTERS[EngineName.TEI]
    chat = MISTRAL.arch_set(ModelFormat.SAFETENSORS, WorkerRole.CHAT, LINUX)
    assert chat is not None
    assert listed_names(declared, WorkerRole.CHAT, [tei, MISTRAL], LINUX) == chat.names


def test_a_refused_pull_names_the_repo_the_role_and_the_host(monkeypatch) -> None:
    config = {"model_type": "no-such-type", "architectures": [CHAT_ONLY_CLASS]}
    _hub(monkeypatch, "feature-extraction", config)
    seen: list[object] = []
    monkeypatch.setattr(
        "lilbee.catalog.download.repo_role", lambda repo: seen.append(repo) or WorkerRole.EMBED
    )
    monkeypatch.setattr(
        "lilbee.catalog.hf_client.read_model_config",
        lambda repo: seen.append(repo) or config,
    )
    with pytest.raises(UnsupportedArchError) as refused:
        get_services().model_manager.enforce_arch_compat("acme/model#safetensors")
    assert seen == ["acme/model", "acme/model"]
    engines = [ADAPTERS[name] for name in FOLDER_ENGINES]
    declared = DeclaredArch(
        ModelFormat.SAFETENSORS, model_type="no-such-type", classes=(CHAT_ONLY_CLASS,)
    )
    assert refused.value.supported == listed_names(declared, WorkerRole.EMBED, engines, LINUX)
    assert CHAT_ONLY_CLASS not in refused.value.supported
    assert str(refused.value) == (
        f"Model 'acme/model#safetensors' uses architecture '{CHAT_ONLY_CLASS}', "
        "which no engine on this computer supports."
    )


def test_a_folder_pull_reads_the_type_and_the_classes(monkeypatch) -> None:
    asked: list[str] = []
    config = {"model_type": "bert", "architectures": ["BertModel"]}
    monkeypatch.setattr(
        "lilbee.catalog.hf_client.read_model_config", lambda repo: asked.append(repo) or config
    )
    declared = get_services().model_manager._config_arch("acme/model", ModelFormat.SAFETENSORS)
    assert declared == DeclaredArch(
        ModelFormat.SAFETENSORS, model_type="bert", classes=("BertModel",)
    )
    assert asked == ["acme/model"]


def test_a_gguf_pull_reads_the_header_of_the_named_file(monkeypatch) -> None:
    read: list[str] = []
    manager = get_services().model_manager
    monkeypatch.setattr(
        "lilbee.catalog.compat.resolve_arch_for_pull",
        lambda ref, _client: read.append(ref) or "llama",
    )
    monkeypatch.setattr(manager, "_resolved_file_ref", MagicMock(side_effect=AssertionError))
    monkeypatch.setattr(manager, "require_engine", lambda _: LLAMA)
    monkeypatch.setattr(runnable, "session_host", lambda: LINUX)
    manager.enforce_arch_compat("org/repo/m.gguf")
    assert read == ["org/repo/m.gguf"]


def test_listed_names_of_a_gguf_read_the_gguf_set() -> None:
    declared = DeclaredArch(gguf="no-such-arch")
    known = MISTRAL.arch_set(ModelFormat.GGUF, WorkerRole.CHAT, LINUX)
    assert known is not None
    assert listed_names(declared, WorkerRole.CHAT, [MISTRAL], LINUX) == known.names


def test_the_hub_record_is_read_for_the_repo_with_a_timeout(monkeypatch) -> None:
    asked: list[tuple[object, ...]] = []
    record = SimpleNamespace(pipeline_tag="feature-extraction")
    monkeypatch.setattr(
        "lilbee.catalog.download._model_info", lambda *args: asked.append(args) or record
    )
    assert repo_role("acme/model") is WorkerRole.EMBED
    assert asked == [("acme/model", DEFAULT_HTTP_TIMEOUT)]


def _spy_verdicts(monkeypatch: pytest.MonkeyPatch, module: str) -> list[tuple[object, object]]:
    """The (role, host) of each verdict that *module* asks for."""
    seen: list[tuple[object, object]] = []

    def spy(declared, role, engines, host):
        seen.append((role, host))
        return classify(declared, role, engines, host)

    monkeypatch.setattr(f"{module}.classify", spy)
    return seen


def test_the_file_resolver_asks_for_the_repo_on_this_host(monkeypatch) -> None:
    _hub(monkeypatch, "text-generation")
    asked: list[str] = []
    monkeypatch.setattr(
        "lilbee.catalog.download.repo_role", lambda repo: asked.append(repo) or WorkerRole.CHAT
    )
    monkeypatch.setattr("lilbee.catalog.download._repo_sibling_files", lambda _: ["m.gguf"])
    monkeypatch.setattr(
        "lilbee.catalog.download.file_header", lambda *_: GgufHeader(architecture="llama")
    )
    seen = _spy_verdicts(monkeypatch, "lilbee.catalog.download")
    entry = replace(make_test_catalog_model(), gguf_filename="*.gguf")
    resolve_filename(entry, LLAMA)
    assert asked == [entry.hf_repo]
    assert seen == [(WorkerRole.CHAT, LINUX)]


def test_a_catalog_row_is_judged_for_its_task_on_this_host(monkeypatch) -> None:
    seen = _spy_verdicts(monkeypatch, "lilbee.catalog.runnable")
    runnable.judged(_row("a/known", "llama"), [LLAMA], LINUX)
    assert seen == [(WorkerRole.CHAT, LINUX)]


def test_the_catalog_and_the_picks_judge_rows_on_this_host(monkeypatch) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: LINUX)
    monkeypatch.setattr(
        runnable, "default_offers", lambda: [EngineOffer(LLAMA, EngineState.INSTALLED)]
    )
    _listing(monkeypatch)
    seen = _spy_verdicts(monkeypatch, "lilbee.catalog.runnable")
    get_catalog(task=ModelTask.CHAT, hf_client=get_services().hf_client)
    listed = len(seen)
    picks._fetch_trending(
        ModelTask.CHAT,
        10,
        hf_client=get_services().hf_client,
        reads=picks._ProjectorReads(answers={}),
    )
    assert listed and len(seen) > listed
    assert {host for _, host in seen} == {LINUX}


def test_the_catalog_hides_an_unlisted_pick_and_engine_row(monkeypatch) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: XDNA2)
    offers = [
        EngineOffer(LLAMA, EngineState.INSTALLED),
        EngineOffer(ADAPTERS[EngineName.LEMONADE], EngineState.INSTALLED),
    ]
    monkeypatch.setattr(_query, "default_offers", lambda: offers)
    monkeypatch.setattr(_query, "get_picks", lambda **_: [_row("c/pick", "no-such-arch")])
    monkeypatch.setattr(
        get_services().hf_client,
        "fetch_engine_models",
        lambda _: [_row("d/engine", "no-such-arch"), _row("e/engine-known", "llama")],
    )
    stub_hf_listing(monkeypatch, {})
    result = get_catalog(task=ModelTask.CHAT, hf_client=get_services().hf_client)
    assert [m.hf_repo for m in result.models] == ["e/engine-known"]
    assert sorted(h.hf_repo for h in result.hidden) == ["c/pick", "d/engine"]


def test_an_install_offer_is_asked_for_the_engine_by_name(monkeypatch) -> None:
    asked: list[object] = []
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.choice.install_offered",
        lambda name, _: asked.append(name) or True,
    )
    runnable_engines(LINUX, [EngineOffer(LLAMA, EngineState.INSTALLABLE)])
    assert asked == [LLAMA.name]


def test_the_hidden_reason_of_an_unlisted_architecture() -> None:
    assert runnable.unsupported_arch().text == "No engine here supports the architecture."


@pytest.mark.parametrize("ref", ["", "model:1b#xdna"])
def test_a_ref_with_no_weights_file_is_not_looked_up(monkeypatch, ref) -> None:
    def resolve(*_: object) -> None:
        raise AssertionError("there is nothing to look up")

    monkeypatch.setattr(engine_choice, "resolve_model_path", resolve)
    assert engine_choice._installed_arch(cfg, ref) is None


def test_an_installed_gguf_is_read_from_its_path(monkeypatch, tmp_path) -> None:
    asked: list[object] = []
    weights = tmp_path / "m.gguf"
    monkeypatch.setattr(
        engine_choice, "resolve_model_path", lambda ref, _: asked.append(ref) or weights
    )
    monkeypatch.setattr(engine_choice, "read_gguf_metadata", lambda path: asked.append(path) or {})
    declared = engine_choice._installed_arch(cfg, "org/repo/m.gguf")
    assert declared == DeclaredArch(gguf="")
    assert asked == ["org/repo/m.gguf", weights]


def test_an_installed_folder_keeps_its_classes(monkeypatch, tmp_path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["LlamaForCausalLM"]}), encoding="utf-8"
    )
    _installed(monkeypatch, tmp_path)
    declared = engine_choice._installed_arch(cfg, "org/repo#safetensors")
    assert declared == DeclaredArch(ModelFormat.SAFETENSORS, classes=("LlamaForCausalLM",))


def test_the_engine_of_a_role_is_listed_for_that_role(monkeypatch) -> None:
    roles: list[object] = []
    monkeypatch.setattr(
        engine_choice, "_listing_engines", lambda _c, _r, _i, role, _d: roles.append(role)
    )
    engine_choice._choice_for(cfg, "org/repo/m.gguf", BOTH, WorkerRole.EMBED)
    assert roles == [WorkerRole.EMBED]


@pytest.mark.parametrize(
    ("fmt", "stated"), [(ModelFormat.SAFETENSORS, False), (ModelFormat.MLX, False)]
)
def test_a_folder_model_that_states_nothing_is_not_judged(fmt, stated) -> None:
    declared = DeclaredArch(fmt)
    assert declared.stated is stated
    assert classify(declared, WorkerRole.CHAT, [MISTRAL], LINUX) is ModelCompat.UNKNOWN


def test_a_catalog_row_declares_its_type_and_classes() -> None:
    model = replace(make_test_catalog_model(), model_type="bert", classes=("BertModel",))
    assert model.declared.model_type == "bert"
    assert model.declared.classes == ("BertModel",)


def test_mistral_reads_the_vision_set_for_vision() -> None:
    vision = MISTRAL.arch_set(ModelFormat.SAFETENSORS, WorkerRole.VISION, LINUX)
    chat = MISTRAL.arch_set(ModelFormat.SAFETENSORS, WorkerRole.CHAT, LINUX)
    assert vision is not None and chat is not None
    assert vision.names < chat.names


async def test_a_format_refusal_says_why_and_names_the_override(monkeypatch) -> None:
    hidden = runnable.Hidden(runnable.HiddenReason.HOST_UNSUPPORTED, "This computer has no AVX.")
    monkeypatch.setattr(runnable, "explain", lambda *_: hidden)
    message = "This computer has no AVX. Pass --allow-unsupported to download it anyway."
    with pytest.raises(NoEngineError) as refused:
        get_services().model_manager.enforce_arch_compat("acme/model#mlx")
    assert str(refused.value) == message
    assert refused.value.kind is ProviderErrorKind.BAD_REQUEST
    with pytest.raises(HTTPException) as answer:
        await enforce_pull_arch_compat("acme/model#mlx")
    assert (answer.value.status_code, answer.value.detail) == (409, message)


CUDA = collect(
    system="Linux",
    machine="x86_64",
    cpu_info={"flags": ["avx2"]},
    nvidia={"cuda_driver": 12080, "gpus": [{"name": "NVIDIA RTX", "cc": [8, 9]}]},
    accel_devices=[],
)


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        (WorkerRole.CHAT, {EngineName.LLAMA, EngineName.MISTRAL}),
        (WorkerRole.EMBED, {EngineName.LLAMA}),
    ],
)
def test_an_installed_model_is_listed_only_by_engines_of_its_role(
    monkeypatch, tmp_path, role, expected
) -> None:
    installed = {name: frozenset({GGUF}) for name in (EngineName.LLAMA, EngineName.MISTRAL)}
    _installed(monkeypatch, tmp_path / "m.gguf")
    monkeypatch.setattr(engine_choice, "read_gguf_metadata", lambda _: {"architecture": "llama"})
    assert engine_choice._listing_engines(cfg, "org/repo/m.gguf", installed, role) == expected


@pytest.mark.parametrize(("host", "expected"), [(CUDA, {EngineName.TEI}), (LINUX, frozenset())])
def test_an_installed_model_is_listed_by_the_set_of_this_host(
    monkeypatch, tmp_path, host, expected
) -> None:
    installed = {name: frozenset({ModelFormat.SAFETENSORS}) for name in FOLDER_ENGINES}
    only_cuda = min(TEI_CUDA_MODEL_TYPES - TEI_CPU_METAL_MODEL_TYPES)
    config = {**UNLISTED, "model_type": only_cuda}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    _installed(monkeypatch, tmp_path)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    ref = "org/repo#safetensors"
    assert engine_choice._listing_engines(cfg, ref, installed, WorkerRole.EMBED) == expected


INTEL_MAC = collect(system="Darwin", machine="x86_64", cpu_info={}, nvidia=None)
REPEAT_REF = "acme/model#safetensors"


def _route_pull(allow: bool) -> bool:
    body = {"model": REPEAT_REF, "allow_unsupported": allow}
    with create_test_client([models_pull_route]) as client:
        answer = client.post("/api/models/pull", json=body)
    return answer.status_code == 200 and "event: done" in answer.text


def _mcp_pull(allow: bool) -> bool:
    answer = asyncio.run(model_pull(REPEAT_REF, allow_unsupported=allow))
    return answer.get("status") == PullStatus.ALREADY_INSTALLED


def _cli_pull(allow: bool) -> bool:
    override = ["--allow-unsupported"] if allow else []
    answer = CliRunner().invoke(model_app, ["pull", REPEAT_REF, *override])
    return answer.exit_code == 0 and "is already installed" in answer.output


def _terminal_pull(allow: bool) -> bool:
    model = replace(make_test_catalog_model(hf_repo="acme/model"), format=ModelFormat.SAFETENSORS)
    assert model.pull_ref == REPEAT_REF
    try:
        _download_target(MagicMock(), model, allow_unsupported=allow)
    except RuntimeError:
        return False
    return True


@pytest.mark.parametrize("host", [LINUX, INTEL_MAC], ids=["unlisted-arch", "no-engine-here"])
@pytest.mark.parametrize("pull", [_route_pull, _mcp_pull, _cli_pull, _terminal_pull])
def test_a_repeat_pull_obeys_the_override(monkeypatch, pull: Callable[[bool], bool], host) -> None:
    _hub(monkeypatch, "text-generation", UNLISTED)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(ModelManager, "is_installed", lambda *_: True)
    monkeypatch.setattr(ModelManager, "is_registered", lambda *_: True)
    checked = MagicMock()
    monkeypatch.setattr("lilbee.catalog.download_model", checked)
    assert not pull(False)
    checked.assert_not_called()
    assert pull(True)
    checked.assert_called_once()
