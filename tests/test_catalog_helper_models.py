"""A speculative-decoding helper is not offered; a normal model with similar words is."""

from __future__ import annotations

import pytest

from lilbee.app.services import get_services
from lilbee.catalog import query as _query
from lilbee.catalog.content import is_drafter_arch, is_helper_model
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.picks import _serves_role, reset_picks
from lilbee.catalog.query import get_catalog
from lilbee.catalog.runnable import EngineOffer, EngineState
from lilbee.catalog.types import ModelCompat, ModelTask
from lilbee.providers.fleet.engines import LLAMA
from tests.conftest import stub_hf_listing

# Repo, the record's GGUF architecture, config model_type, config classes: the public Hub facts.
_HELPERS = [
    ("wew571/Qwen3.5-4B-Eagle3-Live-Trans", "", "", ("LlamaForCausalLMEagle3",)),
    ("ornith-ai/Ornith-1.5-9B-DFlash", "", "", ("DFlashDraftModel",)),
    ("RadixArk/Qwen4-35B-A3B-Dflash2", "", "", ("DFlash2DraftModel",)),
    ("RedHatAI/Qwen3-8B-speculator.eagle3", "", "", ("Eagle3Speculator",)),
    ("google/gemma-4-E2B-it-assistant", "", "gemma4_assistant", ()),
    ("google/gemma-4-31B-it-assistant", "", "", ("Gemma4UnifiedAssistantForCausalLM",)),
    ("someone/Qwen3-8B-DFlash", "", "", ()),
    ("someone/tiny-draft-model", "", "", ()),
]

_NORMAL = [
    ("alamios/Mistral-Small-3.1-DRAFT-0.5B-GGUF", "qwen2", "", ()),
    ("mradermacher/DFlash-Qwen3.5-27B-Uncensored-GGUF", "qwen35", "", ()),
    ("unsloth/gemma-4-E4B-it-GGUF", "gemma4", "gemma4", ("Gemma4ForConditionalGeneration",)),
    ("Qwen/Qwen2.5-0.5B-Instruct", "", "qwen2", ("Qwen2ForCausalLM",)),
    ("someone/Story-Drafting-7B", "", "", ()),
    ("someone/Draft-Writer-7B", "", "llama", ()),
]


def _no_header() -> str:
    raise AssertionError("no header is read")


def _marked(repo: str, arch: str, model_type: str, classes: tuple[str, ...]) -> bool:
    return is_helper_model(
        repo, arch=arch, model_type=model_type, classes=classes, weights_arch=_no_header
    )


@pytest.mark.parametrize(("repo", "arch", "model_type", "classes"), _HELPERS)
def test_helper_models_are_recognized(repo, arch, model_type, classes) -> None:
    assert _marked(repo, arch, model_type, classes)


@pytest.mark.parametrize(("repo", "arch", "model_type", "classes"), _NORMAL)
def test_normal_models_are_not_helpers(repo, arch, model_type, classes) -> None:
    assert not _marked(repo, arch, model_type, classes)


@pytest.mark.parametrize(
    ("arch", "drafter"),
    [
        ("dflash", True),
        ("dflash-draft", True),
        ("eagle3", True),
        ("gemma4_mtp", True),
        ("gemma4-assistant", True),
        ("llama", False),
        ("qwen35", False),
        ("", False),
    ],
)
def test_the_header_architecture_of_a_drafter(arch, drafter) -> None:
    assert is_drafter_arch(arch) is drafter


def _row(repo: str, *, helper: bool) -> CatalogModel:
    return CatalogModel(
        hf_repo=repo,
        gguf_filename="*.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=10,
        task=ModelTask.CHAT,
        architecture="llama",
        compat=ModelCompat.SUPPORTED,
        helper=helper,
    )


def _listing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _query, "default_offers", lambda: [EngineOffer(LLAMA, EngineState.INSTALLED)]
    )
    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    stub_hf_listing(
        monkeypatch,
        {"text-generation": [_row("a/full", helper=False), _row("b/helper", helper=True)]},
    )


@pytest.mark.parametrize("search", ["", "helper"])
def test_the_catalog_hides_a_helper_in_browse_and_search(monkeypatch, search) -> None:
    _listing(monkeypatch)

    result = get_catalog(task=ModelTask.CHAT, search=search, hf_client=get_services().hf_client)

    assert "b/helper" not in [m.hf_repo for m in result.models]
    assert [(h.hf_repo, h.reason) for h in result.hidden] == [("b/helper", "helper_model")]
    assert "cannot answer alone" in result.hidden[0].text


class _Installed:
    def list_installed(self) -> list[str]:
        return ["b/helper/model.gguf"]

    def installed_entries(self) -> list[CatalogModel]:
        return []


def test_an_installed_helper_stays_listed(monkeypatch) -> None:
    _listing(monkeypatch)

    result = get_catalog(
        task=ModelTask.CHAT, hf_client=get_services().hf_client, model_manager=_Installed()
    )

    assert "b/helper" in [m.hf_repo for m in result.models]


@pytest.mark.parametrize(("helper", "served"), [(False, True), (True, False)])
def test_a_helper_is_never_a_pick(helper, served) -> None:
    reset_picks()

    assert _serves_role(_row("a/model-GGUF", helper=helper), ModelTask.CHAT, {}) is served
