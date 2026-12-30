"""Offered picks are judged, and one that the engine refuses is replaced."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from lilbee.app.services import get_services
from lilbee.catalog import header_standin
from lilbee.catalog import picks as picks_mod
from lilbee.catalog.header_standin import ByteBudget
from lilbee.catalog.models import CatalogModel, HfPage
from lilbee.catalog.query import pipeline_to_task
from lilbee.catalog.types import LoadAnswer, ModelCompat, ModelFormat, ModelTask
from lilbee.modelhub import fit_judge, pick_check
from lilbee.modelhub.fit_judge import NO_ANSWER, FileAnswer, FitJudge
from lilbee.modelhub.pick_check import Walk, judge_models
from lilbee.providers.fleet.judgement import Judgement
from lilbee.providers.fleet.load_check import LoadVerdict
from lilbee.runtime.hardware import FitChip, FitLevel

pytestmark = [pytest.mark.live_picks, pytest.mark.live_fits]

_FITS = FileAnswer(LoadVerdict(LoadAnswer.ACCEPTED), FitChip(FitLevel.FITS))
_TOO_BIG = FileAnswer(LoadVerdict(LoadAnswer.ACCEPTED), FitChip(FitLevel.WONT_RUN, "No room."))
_REFUSED = FileAnswer(
    LoadVerdict(LoadAnswer.REFUSED, "tensor missing"), FitChip(FitLevel.WONT_RUN, "It is broken.")
)


def _model(repo: str) -> CatalogModel:
    return CatalogModel(
        hf_repo=repo,
        gguf_filename="model-Q4_K_M.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=1,
        task=ModelTask.EMBEDDING,
        architecture="llama",
        compat=ModelCompat.SUPPORTED,
        params=1,
    )


_MODELS = [_model(f"e/embed-{n}-GGUF") for n in range(11)]
_NAMES = [m.hf_repo for m in _MODELS]


@pytest.fixture(autouse=True)
def _picks(monkeypatch: pytest.MonkeyPatch):
    """Eleven embedding candidates for eight places."""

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


class _Judge(FitJudge):
    """Gives a set answer for each candidate by its place, and notes the order asked."""

    def __init__(self, **by_index: FileAnswer | None) -> None:
        self.answers = {_NAMES[int(key[1:])]: value for key, value in by_index.items()}
        self.asked: list[str] = []

    def check(
        self,
        model: CatalogModel,
        *,
        budget: ByteBudget | None = None,
        on_fetch: Callable[[], None] | None = None,
    ) -> FileAnswer | None:
        self.asked.append(model.hf_repo)
        if on_fetch is not None:
            on_fetch()
        return self.answers.get(model.hf_repo, _FITS)


def _judge_all(judge: _Judge) -> None:
    judge_models([Walk(tuple(_MODELS), len(_MODELS))], judge, lambda model, answer: None)


def test_a_refused_pick_gives_its_place_to_the_next_candidate() -> None:
    assert _offered() == _NAMES[:8]

    _judge_all(_Judge(m1=_REFUSED, m8=_REFUSED))

    assert _offered() == [_NAMES[0], *_NAMES[2:8], _NAMES[9]]


def test_a_pick_that_is_too_large_keeps_its_place() -> None:
    _offered()

    _judge_all(_Judge(m1=_TOO_BIG))

    assert _offered() == _NAMES[:8]


def test_a_pick_with_no_answer_is_offered_behind_the_others() -> None:
    _offered()

    _judge_all(_Judge(m0=NO_ANSWER))

    assert _offered() == [*_NAMES[1:8], _NAMES[0]]


def test_with_no_answer_at_all_the_list_is_unchanged() -> None:
    _offered()

    _judge_all(_Judge(**{f"m{n}": NO_ANSWER for n in range(11)}))

    assert _offered() == _NAMES[:8]


def test_a_walk_ends_at_the_wanted_number_of_models_that_run() -> None:
    judge = _Judge(m0=_TOO_BIG, m1=NO_ANSWER, m2=_FITS)
    answers: list[tuple[str, FileAnswer]] = []

    judge_models(
        [Walk(tuple(_MODELS), 1)], judge, lambda m, answer: answers.append((m.hf_repo, answer))
    )

    assert judge.asked == _NAMES[:3]
    assert answers == list(zip(_NAMES, [_TOO_BIG, NO_ANSWER, _FITS], strict=False))


def test_a_model_in_two_walks_is_judged_once_and_counts_in_both() -> None:
    judge = _Judge()

    judge_models(
        [Walk((_MODELS[0],), 1), Walk((_MODELS[0], _MODELS[1]), 1)], judge, lambda m, a: None
    )

    assert judge.asked == _NAMES[:1]


def test_a_stop_ends_the_run() -> None:
    judge = _Judge()

    judge_models(
        [Walk(tuple(_MODELS), 9)], judge, lambda m, a: None, stopped=lambda: len(judge.asked) == 2
    )

    assert judge.asked == _NAMES[:2]


def test_a_spent_budget_ends_the_run_and_an_unread_model_gets_no_answer() -> None:
    answered: list[str] = []
    judge = _Judge(m0=None)
    walks = [Walk((_MODELS[0],), 1)]

    judge_models(walks, judge, lambda m, a: answered.append(m.hf_repo), budget=ByteBudget(5))
    judge_models(walks, judge, lambda m, a: answered.append(m.hf_repo), budget=ByteBudget(0))

    assert judge.asked == _NAMES[:1]
    assert answered == []


def test_an_opening_downloads_no_more_header_than_its_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Eight picks with 10 MB headers: the headers stop at the limit."""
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

    info = SimpleNamespace(sha="r", siblings=[SimpleNamespace(rfilename="m.gguf", size=10**9)])
    monkeypatch.setattr(header_standin.httpx, "stream", stream)
    monkeypatch.setattr(
        header_standin,
        "complete_header",
        lambda blob, size: blob[:header] if len(blob) >= header else None,
    )
    monkeypatch.setattr(
        fit_judge, "HfApi", lambda: SimpleNamespace(model_info=lambda repo, **kwargs: info)
    )
    monkeypatch.setattr(fit_judge, "resolve_filename", lambda *a, **k: "m.gguf")
    monkeypatch.setattr(fit_judge, "engine_load_check", lambda engine, token: None)
    monkeypatch.setattr(fit_judge, "size_alone_refuses", lambda size: False)
    monkeypatch.setattr(fit_judge, "installed_llama_server", lambda: Path("llama-server"))
    monkeypatch.setattr(fit_judge, "engine_build_identity", lambda: "build-1")
    monkeypatch.setattr(fit_judge, "check_load", lambda path, *, binary: _FITS.load)
    monkeypatch.setattr(fit_judge, "judge_file", lambda *a, **k: Judgement(served=True))
    judge = FitJudge(tmp_path / "fit", engines=dict, engine_of=lambda ref: "engine")
    answered: list[str] = []

    judge_models(
        [Walk(tuple(_MODELS[:8]), 8)],
        judge,
        lambda model, answer: answered.append(model.hf_repo),
        budget=ByteBudget(pick_check.AUTOMATIC_HEADER_BYTES),
    )

    assert answered == _NAMES[:5]
    assert sum(downloaded) <= 60_000_000


def _require(
    model: CatalogModel, judge: _Judge, on_notice: Callable[[str], None] | None = None
) -> None:
    pick_check.require_loadable(model, judge, on_notice, hf_client=get_services().hf_client)


@pytest.mark.parametrize("place", [0, 9], ids=["offered", "spare"])
def test_a_pull_of_a_refused_pick_ends_in_plain_words(place: int) -> None:
    """The picks are not read before the pull, as in a new process."""
    notices: list[str] = []

    with pytest.raises(pick_check.ModelNotLoadableError) as refusal:
        _require(_MODELS[place], _Judge(**{f"m{place}": _REFUSED}), notices.append)

    assert str(refusal.value) == (
        f"The engine cannot load {_NAMES[place]}. The file is incomplete or made for another "
        "engine, so lilbee did not download it. Pick another model."
    )
    assert notices == ["Checking that the engine can load this model."]
    assert _NAMES[place] not in _offered()


def test_a_second_pull_of_a_refused_pick_is_refused_too() -> None:
    for _ in range(2):
        with pytest.raises(pick_check.ModelNotLoadableError):
            _require(_MODELS[0], _Judge(m0=_REFUSED))


def test_only_a_refusal_reads_the_picks(monkeypatch: pytest.MonkeyPatch) -> None:
    reads: list[object] = []
    monkeypatch.setattr(get_services().hf_client, "fetch_models", lambda **kw: reads.append(kw))

    _require(_MODELS[0], _Judge(m0=_TOO_BIG))

    assert reads == []


def test_a_pull_of_a_refused_model_that_is_no_pick_only_warns() -> None:
    other = _model("z/other-GGUF")
    judge = _Judge()
    judge.answers[other.hf_repo] = _REFUSED
    notices: list[str] = []

    _require(other, judge, notices.append)

    assert notices[1:] == ["z/other-GGUF does not run on this computer. It is broken."]


def test_a_pull_of_a_model_that_is_too_large_goes_on_with_a_notice() -> None:
    _offered()
    notices: list[str] = []

    _require(_MODELS[0], _Judge(m0=_TOO_BIG), notices.append)

    assert notices[1:] == [f"{_NAMES[0]} does not run on this computer. No room."]
    assert _NAMES[0] in _offered()


@pytest.mark.parametrize("answer", [_FITS, NO_ANSWER, None])
def test_a_pull_that_nothing_speaks_against_says_only_that_it_checks(
    answer: FileAnswer | None,
) -> None:
    notices: list[str] = []

    _require(_MODELS[0], _Judge(m0=answer), notices.append)
    _require(_MODELS[0], _Judge(m0=answer))

    assert notices == ["Checking that the engine can load this model."]


def test_a_pull_of_another_format_is_not_judged() -> None:
    judge = _Judge()

    _require(replace(_MODELS[0], format=ModelFormat.SAFETENSORS), judge)

    assert judge.asked == []
