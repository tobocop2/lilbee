"""Offered picks are checked against the engine, and a refused one is replaced."""

from __future__ import annotations

import contextlib
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lilbee.app.services import get_services
from lilbee.catalog import header_standin
from lilbee.catalog import picks as picks_mod
from lilbee.catalog.compat import UnsupportedQuantError
from lilbee.catalog.models import CatalogModel, HfPage
from lilbee.catalog.query import pipeline_to_task
from lilbee.catalog.types import LoadAnswer, ModelCompat, ModelFormat, ModelTask
from lilbee.core.config import cfg
from lilbee.modelhub import pick_check
from lilbee.modelhub.fit_judge import ListedFile
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.load_check import LoadVerdict

pytestmark = pytest.mark.live_picks

_REFUSED = LoadVerdict(LoadAnswer.REFUSED, "tensor missing")
_ACCEPTED = LoadVerdict(LoadAnswer.ACCEPTED)
_UNANSWERED = LoadVerdict(LoadAnswer.NO_ANSWER)
# Captured before conftest switches the background check off for other tests.
_REAL_UNCHECKED = pick_check.unchecked_picks


def _model(repo: str) -> CatalogModel:
    return CatalogModel(
        hf_repo=repo,
        gguf_filename="model-Q4_K_M.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=1,
        task="embedding",
        architecture="llama",
        compat=ModelCompat.SUPPORTED,
        params=1,
    )


_MODELS = [_model(f"e/embed-{n}-GGUF") for n in range(11)]
_NAMES = [m.hf_repo for m in _MODELS]


@pytest.fixture(autouse=True)
def _picks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Eleven embedding candidates for eight places, checked for real."""
    monkeypatch.setattr(pick_check, "unchecked_picks", _REAL_UNCHECKED)
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(pick_check, "installed_llama_server", lambda: Path("llama-server"))

    def fetch(**kw: object) -> HfPage:
        task = pipeline_to_task(str(kw.get("pipeline_tag", "")))
        return HfPage(models=list(_MODELS) if task == "embedding" else [])

    picks_mod.reset_picks()
    monkeypatch.setattr(get_services().hf_client, "fetch_models", fetch)
    yield
    picks_mod.reset_picks()


def _offered() -> list[str]:
    picks = picks_mod.picks_for(ModelTask.EMBEDDING, hf_client=get_services().hf_client)
    return [m.hf_repo for m in picks]


def _answers(monkeypatch: pytest.MonkeyPatch, **by_index: LoadVerdict) -> list[str]:
    """Answer each pick by its place among the candidates; return the order asked."""
    verdicts = {_NAMES[int(key[1:])]: value for key, value in by_index.items()}
    asked: list[str] = []

    def check(model: CatalogModel, engine_of: object, budget: object) -> LoadVerdict:
        asked.append(model.hf_repo)
        return verdicts.get(model.hf_repo, _ACCEPTED)

    monkeypatch.setattr(pick_check, "check_pick", check)
    return asked


def _run(on_answer=lambda m, v: None, **kwargs) -> None:
    """Check the offered picks until none that can be checked is left."""
    asked: set[str] = set()
    while waiting := [m.hf_repo for m in picks_mod.unchecked_picks() if m.hf_repo not in asked]:
        asked.update(waiting)
        pick_check.check_picks(waiting, MagicMock(), on_answer, **kwargs)


def test_a_refused_pick_gives_its_place_to_the_next_candidate(monkeypatch) -> None:
    assert _offered() == _NAMES[:8]
    asked = _answers(monkeypatch, m1=_REFUSED, m8=_REFUSED)
    refused: list[str] = []

    _run(lambda m, v: refused.append(m.hf_repo) if v.answer is LoadAnswer.REFUSED else None)

    assert refused == [_NAMES[1], _NAMES[8]]
    assert _offered() == [_NAMES[0], *_NAMES[2:8], _NAMES[9]]
    assert sorted(asked) == sorted(_NAMES[:10])


def test_a_pick_with_no_answer_is_offered_behind_the_others(monkeypatch) -> None:
    _offered()
    _answers(monkeypatch, m0=_UNANSWERED)

    _run()
    assert _offered() == [*_NAMES[1:8], _NAMES[0]]


def test_with_no_answer_at_all_the_list_is_unchanged(monkeypatch) -> None:
    _offered()
    _answers(monkeypatch, **{f"m{n}": _UNANSWERED for n in range(8)})

    _run()

    assert _offered() == _NAMES[:8]


def test_only_the_named_picks_are_checked_and_a_stop_ends_the_run(monkeypatch) -> None:
    _offered()
    asked = _answers(monkeypatch)
    wanted = [_NAMES[3], "z/not-a-pick", _NAMES[0], _NAMES[1]]

    pick_check.check_picks(wanted, MagicMock(), lambda m, v: None, stopped=lambda: len(asked) == 2)

    assert asked == [_NAMES[3], _NAMES[0]]
    assert picks_mod.load_answer(_NAMES[3]) is LoadAnswer.ACCEPTED
    assert picks_mod.load_answer(_NAMES[1]) is None


def test_an_opening_downloads_no_more_header_than_its_limit(monkeypatch) -> None:
    """Eight picks with 10 MB headers: the headers stop at the limit."""
    _offered()
    monkeypatch.setattr(pick_check, "resolve_filename", lambda *a, **k: "m.gguf")
    monkeypatch.setattr(pick_check, "listed_file", lambda r, f: ListedFile("rev", 10**9, False))
    monkeypatch.setattr(pick_check, "size_alone_refuses", lambda size: False)
    monkeypatch.setattr(pick_check, "installed_llama_server", lambda: Path("llama-server"))
    monkeypatch.setattr(pick_check, "engine_build_identity", lambda: "build-1")
    monkeypatch.setattr(pick_check, "check_load", lambda path, binary: _ACCEPTED)
    header, block, downloaded = 10_000_000, 1_000_000, []

    class Response:
        status_code = 200

        def iter_bytes(self):
            for _ in range(64):
                downloaded.append(block)
                yield bytes(block)

    @contextlib.contextmanager
    def stream(*args: object, **kwargs: object):
        yield Response()

    monkeypatch.setattr(header_standin.httpx, "stream", stream)
    monkeypatch.setattr(
        header_standin,
        "complete_header",
        lambda blob, size: blob[:header] if len(blob) >= header else None,
    )
    budget = header_standin.ByteBudget(pick_check.AUTOMATIC_HEADER_BYTES)

    pick_check.check_picks(_NAMES[:8], MagicMock(), lambda m, v: None, budget=budget)

    assert sum(downloaded) <= 60_000_000
    checked = [n for n in _NAMES[:8] if picks_mod.load_answer(n) is not None]
    assert checked == _NAMES[:5]


def test_a_file_past_all_memory_has_no_header_read(monkeypatch) -> None:
    checked = _engine_stubs(monkeypatch, _ACCEPTED)
    monkeypatch.setattr(pick_check, "size_alone_refuses", lambda size: True)
    monkeypatch.setattr(pick_check, "fetch_header", MagicMock(side_effect=AssertionError))

    assert pick_check.check_file("a/b", "m.gguf") == _UNANSWERED
    assert checked == []


def _engine_stubs(monkeypatch, verdict: LoadVerdict, *, split: bool = False) -> list[Path]:
    """Stand in for the Hub listing, the header and the engine; return the files checked."""
    checked: list[Path] = []

    @contextlib.contextmanager
    def standin(header: bytes, size: int, folder: Path):
        yield folder / "standin.gguf"

    def check(path: Path, *, binary: Path) -> LoadVerdict:
        checked.append(path)
        return verdict

    monkeypatch.setattr(pick_check, "listed_file", lambda r, f: ListedFile("rev", 10, split))
    monkeypatch.setattr(pick_check, "installed_llama_server", lambda: Path("llama-server"))
    monkeypatch.setattr(pick_check, "fetch_header", lambda *a, **k: b"header")
    monkeypatch.setattr(pick_check, "sparse_standin", standin)
    monkeypatch.setattr(pick_check, "check_load", check)
    monkeypatch.setattr(pick_check, "engine_build_identity", lambda: "build-1")
    return checked


@pytest.mark.parametrize(("verdict", "runs"), [(_ACCEPTED, 1), (_REFUSED, 1), (_UNANSWERED, 2)])
def test_an_answer_is_kept_and_no_answer_is_asked_again(monkeypatch, verdict, runs) -> None:
    checked = _engine_stubs(monkeypatch, verdict)

    first = pick_check.check_file("a/b", "m.gguf")
    second = pick_check.check_file("a/b", "m.gguf")

    assert (first, second) == (verdict, verdict)
    assert len(checked) == runs


def test_a_new_engine_build_asks_again(monkeypatch) -> None:
    checked = _engine_stubs(monkeypatch, _ACCEPTED)
    pick_check.check_file("a/b", "m.gguf")
    monkeypatch.setattr(pick_check, "engine_build_identity", lambda: "build-2")
    pick_check.check_file("a/b", "m.gguf")

    assert len(checked) == 2


def test_a_split_model_and_a_missing_engine_give_no_answer(monkeypatch) -> None:
    checked = _engine_stubs(monkeypatch, _ACCEPTED, split=True)
    assert pick_check.check_file("a/b", "m.gguf") == _UNANSWERED

    _engine_stubs(monkeypatch, _ACCEPTED)

    def missing() -> Path:
        raise ProviderError("llama-server binary not found.")

    monkeypatch.setattr(pick_check, "installed_llama_server", missing)

    assert pick_check.check_file("a/b", "m.gguf") == _UNANSWERED
    assert checked == []


@pytest.mark.parametrize("missing", ["listed_file", "fetch_header"])
def test_no_listing_or_no_header_gives_no_answer(monkeypatch, missing: str) -> None:
    _engine_stubs(monkeypatch, _ACCEPTED)
    monkeypatch.setattr(pick_check, missing, lambda *a, **k: None)

    assert pick_check.check_file("a/b", "m.gguf") == _UNANSWERED


def test_no_standin_gives_no_answer(monkeypatch) -> None:
    _engine_stubs(monkeypatch, _ACCEPTED)

    @contextlib.contextmanager
    def none(header: bytes, size: int, folder: Path):
        yield None

    monkeypatch.setattr(pick_check, "sparse_standin", none)

    assert pick_check.check_file("a/b", "m.gguf") == _UNANSWERED


def test_a_pick_whose_every_file_cannot_be_decoded_is_refused(monkeypatch) -> None:
    def resolve(*a: object, **k: object) -> str:
        raise UnsupportedQuantError("model-Q4_K_M.gguf", "GGMLType 144")

    monkeypatch.setattr(pick_check, "resolve_filename", resolve)

    verdict = pick_check.check_pick(_MODELS[0], MagicMock())

    assert verdict.answer is LoadAnswer.REFUSED


def test_a_pick_is_checked_on_the_file_a_pull_fetches(monkeypatch) -> None:
    monkeypatch.setattr(pick_check, "resolve_filename", lambda *a, **k: "other.gguf")
    asked: list[tuple[str, str]] = []
    monkeypatch.setattr(
        pick_check, "check_file", lambda r, f, budget: asked.append((r, f)) or _ACCEPTED
    )

    assert pick_check.check_pick(_MODELS[0], MagicMock()) == _ACCEPTED
    assert asked == [(_NAMES[0], "other.gguf")]


def test_a_pick_that_is_not_a_gguf_gets_no_answer() -> None:
    model = replace(_MODELS[0], format=ModelFormat.SAFETENSORS)

    assert pick_check.check_pick(model, MagicMock()) == _UNANSWERED


def test_without_an_installed_engine_a_pick_is_not_resolved(monkeypatch) -> None:
    def missing() -> Path:
        raise ProviderError("llama-server binary not found.")

    monkeypatch.setattr(pick_check, "installed_llama_server", missing)
    engine_of = MagicMock()

    assert pick_check.check_pick(_MODELS[0], engine_of) == _UNANSWERED
    engine_of.assert_not_called()


def test_a_pick_that_no_engine_serves_gets_no_answer() -> None:
    def engine_of(repo: str) -> object:
        raise ProviderError("no engine")

    assert pick_check.check_pick(_MODELS[0], engine_of) == _UNANSWERED


def test_a_pull_waits_for_the_answer_and_refuses_in_plain_words(monkeypatch) -> None:
    _offered()
    _engine_stubs(monkeypatch, _REFUSED)
    notices: list[str] = []

    with pytest.raises(pick_check.ModelNotLoadableError) as refusal:
        pick_check.require_loadable(_MODELS[0], notices.append)

    assert _NAMES[0] in str(refusal.value) and "did not download" in str(refusal.value)
    assert "tensor" not in str(refusal.value)
    assert notices == ["Checking that the engine can load this model."]
    assert _NAMES[0] not in _offered()


def test_a_pull_of_a_model_that_is_not_offered_is_not_checked(monkeypatch) -> None:
    _offered()
    checked = _engine_stubs(monkeypatch, _REFUSED)

    pick_check.require_loadable(_model("z/other-GGUF"))
    _engine_stubs(monkeypatch, _ACCEPTED)
    pick_check.require_loadable(_MODELS[0])

    assert checked == []
