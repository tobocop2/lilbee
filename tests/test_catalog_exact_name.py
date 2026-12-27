"""A search for one model's exact name checks its file; every other row follows the Hub record."""

from __future__ import annotations

import pytest

from lilbee.app.services import get_services
from lilbee.catalog import query as _query
from lilbee.catalog.models import CatalogModel, CatalogResult
from lilbee.catalog.query import get_catalog
from lilbee.catalog.runnable import EngineOffer, EngineState, helper_model, listed_helper
from lilbee.catalog.types import (
    READ_FAILURE_TEXT,
    HubReadError,
    ModelCompat,
    ModelFormat,
    ModelTask,
    ReadFailure,
)
from lilbee.providers.fleet.engines import LLAMA
from tests.conftest import stub_hf_listing

_REPO = "peasantsmith/GLM-5.3-Flash-Maya-GGUF"
_TWIN = "someone/GLM-5.3-Flash-Maya-GGUF"
_OTHER = "peasantsmith/GLM-5.3-Flash-Maya-GGUF-v2"
_NAME = "GLM-5.3-Flash-Maya-GGUF"


def _row(repo: str, fmt: ModelFormat = ModelFormat.GGUF) -> CatalogModel:
    return CatalogModel(
        hf_repo=repo,
        gguf_filename="model.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=10,
        task=ModelTask.CHAT,
        architecture="dflash",
        compat=ModelCompat.SUPPORTED,
        helper=True,
        format=fmt,
        formats=frozenset({fmt}),
    )


class _Hub:
    """A listing of helper rows and the header answer of each repo, with the reads recorded."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.answer: str | HubReadError = "llama"
        self.checked: list[str] = []
        monkeypatch.setattr(
            _query, "default_offers", lambda: [EngineOffer(LLAMA, EngineState.INSTALLED)]
        )
        monkeypatch.setattr(_query, "get_picks", lambda **_: [])
        monkeypatch.setattr(get_services().hf_client, "weights_arch", self.weights_arch)
        self.lists(_row(_REPO), _row(_OTHER))

    def lists(self, *rows: CatalogModel) -> None:
        stub_hf_listing(self.monkeypatch, {"text-generation": list(rows)})

    def weights_arch(self, repo: str) -> str:
        self.checked.append(repo)
        if isinstance(self.answer, HubReadError):
            raise self.answer
        return self.answer

    def search(self, text: str, **kwargs: object) -> CatalogResult:
        return get_catalog(
            task=ModelTask.CHAT, search=text, hf_client=get_services().hf_client, **kwargs
        )


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> _Hub:
    return _Hub(monkeypatch)


def _texts(result: CatalogResult) -> dict[str, str]:
    return {h.hf_repo: h.text for h in result.hidden}


@pytest.mark.parametrize("text", [_REPO, _NAME, _NAME.lower()])
def test_the_exact_name_of_a_full_model_offers_it(hub, text) -> None:
    result = hub.search(text)

    assert [(m.hf_repo, m.architecture) for m in result.models] == [(_REPO, "llama")]
    assert hub.checked == [_REPO]
    assert _REPO not in _texts(result)


@pytest.mark.parametrize("text", ["", "GLM-5.3", "Flash-Maya-GGUF", "peasantsmith"])
def test_a_wider_search_reads_no_file(hub, text) -> None:
    result = hub.search(text)

    assert result.models == []
    assert hub.checked == []
    assert set(_texts(result).values()) == {listed_helper(ModelFormat.GGUF).text}


def test_a_name_that_two_owners_use_checks_neither(hub) -> None:
    hub.lists(_row(_REPO), _row(_TWIN))

    assert hub.search(_NAME).models == []
    assert hub.checked == []


def test_the_full_name_picks_one_of_two_owners(hub) -> None:
    hub.lists(_row(_REPO), _row(_TWIN))

    assert [m.hf_repo for m in hub.search(_TWIN).models] == [_TWIN]
    assert hub.checked == [_TWIN]


def test_a_helper_by_its_own_file_stays_hidden_and_says_so(hub) -> None:
    hub.answer = "dflash"

    result = hub.search(_REPO)

    assert result.models == []
    assert _texts(result)[_REPO] == helper_model().text


def test_a_failed_check_is_neither_a_model_nor_a_helper(hub) -> None:
    reason = READ_FAILURE_TEXT[ReadFailure.REFUSED]
    hub.answer = HubReadError(reason)

    result = hub.search(_REPO)
    (hidden,) = [h for h in result.hidden if h.hf_repo == _REPO]

    assert result.models == []
    assert hidden.reason == "unchecked_model"
    assert hidden.text == f"lilbee cannot tell whether it answers alone. {reason}"


def test_a_full_model_of_an_unknown_architecture_is_judged_by_its_file(hub) -> None:
    hub.answer = "no-such-arch"

    result = hub.search(_REPO)

    assert result.models == []
    assert _texts(result)[_REPO] == "No engine here supports the architecture."


class _TwoFormats(type(LLAMA)):
    formats = frozenset({ModelFormat.GGUF, ModelFormat.SAFETENSORS})


def test_a_helper_of_another_format_has_no_file_to_check(hub, monkeypatch) -> None:
    monkeypatch.setattr(
        _query, "default_offers", lambda: [EngineOffer(_TwoFormats(), EngineState.INSTALLED)]
    )
    hub.lists(_row(_REPO, ModelFormat.SAFETENSORS))

    result = hub.search(_REPO)

    assert hub.checked == []
    assert _texts(result) == {_REPO: "HuggingFace lists it as a helper."}


class _Installed:
    def list_installed(self) -> list[str]:
        return [f"{_REPO}/model.gguf"]

    def installed_entries(self) -> list[CatalogModel]:
        return []


def test_an_installed_row_is_not_checked(hub) -> None:
    result = hub.search(_REPO, model_manager=_Installed())

    assert [m.hf_repo for m in result.models] == [_REPO]
    assert hub.checked == []
