"""The architecture verdict across the engines a computer can run."""

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from litestar.exceptions import HTTPException

from conftest import make_test_catalog_model
from lilbee._generated.engine_archs import (
    IK_LLAMA_ARCHS,
    LLAMA_CPP_ARCHS,
    TEI_CPU_METAL_MODEL_TYPES,
    TEI_CUDA_MODEL_TYPES,
)
from lilbee.app import engine_choice
from lilbee.app.services import get_services
from lilbee.catalog import picks, runnable
from lilbee.catalog import query as _query
from lilbee.catalog.compat import UnsupportedArchError, classify, listed_names
from lilbee.catalog.download import rank_gguf_candidates, repo_role, resolve_filename
from lilbee.catalog.header_probe import GgufHeader
from lilbee.catalog.hf_client import config_identifiers
from lilbee.catalog.models import CatalogModel, CatalogResult
from lilbee.catalog.query import get_catalog
from lilbee.catalog.runnable import EngineOffer, EngineState, runnable_engines
from lilbee.catalog.types import ArchKey, DeclaredArch, ModelCompat, ModelFormat, ModelTask
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.widgets.task_bar_controller import _download_target
from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.tei import BuildPick
from lilbee.providers.fleet.engines.choice import ADAPTERS, choose_engine
from lilbee.providers.fleet.host_caps import collect
from lilbee.providers.roles import WorkerRole
from lilbee.server.handlers.models import enforce_pull_arch_compat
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
    choice = _choose(frozenset(), preferred=EngineName.IK_LLAMA.value)
    assert choice.name is None
    assert choice.notice == _choose(frozenset()).notice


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
    screen._fetch_hf_page_for_task(ModelTask.CHAT)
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
    record = SimpleNamespace(pipeline_tag=pipeline_tag)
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
    [("cuda_sm80", TEI_CUDA_MODEL_TYPES), ("cpu", TEI_CPU_METAL_MODEL_TYPES)],
)
def test_tei_lists_the_set_of_the_build_for_the_host(monkeypatch, backend, model_types) -> None:
    tei = ADAPTERS[EngineName.TEI]
    monkeypatch.setattr(tei, "pick_build", lambda _: BuildPick(backend))
    known = tei.arch_set(ModelFormat.SAFETENSORS, WorkerRole.EMBED, LINUX)
    assert known is not None
    assert known.names == model_types
