"""The architecture verdict across the engines a computer can run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import make_test_catalog_model
from lilbee._generated.engine_archs import IK_LLAMA_ARCHS, LLAMA_CPP_ARCHS
from lilbee.app import engine_choice
from lilbee.app.services import get_services
from lilbee.catalog import query as _query
from lilbee.catalog import runnable
from lilbee.catalog.compat import classify, listed_names
from lilbee.catalog.hf_client import config_identifiers
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.query import get_catalog
from lilbee.catalog.runnable import EngineOffer, EngineState, runnable_engines
from lilbee.catalog.types import ArchKey, DeclaredArch, ModelCompat, ModelFormat, ModelTask
from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS, choose_engine
from lilbee.providers.fleet.host_caps import collect
from lilbee.providers.roles import WorkerRole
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
    assert (choice.name, choice.notice) == (EngineName.LLAMA, None)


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


def test_mistral_lists_classes_for_a_folder_model() -> None:
    every = MISTRAL.arch_set(ModelFormat.SAFETENSORS, None, LINUX)
    chat = MISTRAL.arch_set(ModelFormat.SAFETENSORS, WorkerRole.CHAT, LINUX)
    assert every is not None and chat is not None
    assert every.key is ArchKey.CLASSES
    assert chat.names < every.names
