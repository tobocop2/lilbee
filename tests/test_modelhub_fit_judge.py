"""Tests for modelhub.fit_judge: the fit of a model that is not installed."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest

from lilbee.catalog.header_probe import UnsoundHeaderError
from lilbee.core.config import cfg
from lilbee.modelhub import fit_judge, kept_answers
from lilbee.modelhub.fit_judge import FitAnswer, FitJudge
from lilbee.providers.fleet.judgement import Judgement
from lilbee.runtime.hardware import FitBudget, FitLevel

_GIB = 1024**3
_REPO = "org/model-GGUF"
_FILE = "model-Q4.gguf"
_POOL = 12 * _GIB
_CEILING = 14 * _GIB


class _World:
    """The listing, the header fetch and the planner, each counted."""

    def __init__(self, files: dict[str, int]) -> None:
        self.files = files
        self.revision = "rev1"
        self.header: bytes | None = b"header"
        self.judgement: Judgement | None = Judgement(served=True)
        self.fetched: list[str] = []
        self.offline = False

    def listing(self, repo: str, **kwargs: object) -> SimpleNamespace:
        if self.offline:
            raise httpx2.ConnectError("offline")
        siblings = [SimpleNamespace(rfilename=n, size=s) for n, s in self.files.items()]
        return SimpleNamespace(sha=self.revision, siblings=siblings)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    world = _World({_FILE: 2 * _GIB})

    def _fetch(url: str, size: int, **kwargs: object) -> bytes | None:
        world.fetched.append(url)
        return world.header

    @contextmanager
    def _standin(header: bytes, size: int, folder: Path) -> Iterator[Path]:
        yield folder / "x.standin"

    monkeypatch.setattr(fit_judge, "HfApi", lambda: SimpleNamespace(model_info=world.listing))
    monkeypatch.setattr(fit_judge, "fetch_header", _fetch)
    monkeypatch.setattr(fit_judge, "sparse_standin", _standin)
    monkeypatch.setattr(fit_judge, "judge_chat_file", lambda path, engines: world.judgement)
    monkeypatch.setattr(fit_judge, "fit_budget", lambda: FitBudget(_POOL, _POOL))
    monkeypatch.setattr(fit_judge, "size_alone_refuses", lambda size: size > _CEILING)
    return world


def _judge(tmp_path: Path) -> FitJudge:
    return FitJudge(tmp_path / "fit", engines=lambda: {})


@pytest.mark.parametrize(
    ("judgement", "level"),
    [
        (Judgement(served=True), FitLevel.FITS),
        (Judgement(served=True, tight=True), FitLevel.TIGHT),
        (Judgement(served=False, reason="no room"), FitLevel.WONT_RUN),
    ],
)
def test_the_planner_judgement_is_the_answer(
    world: _World, tmp_path: Path, judgement: Judgement, level: FitLevel
) -> None:
    world.judgement = judgement
    assert _judge(tmp_path).answer(_REPO, _FILE) == FitAnswer(level, judgement.reason)


def test_a_file_over_the_pool_that_the_planner_serves_is_not_refused_by_size(
    world: _World, tmp_path: Path
) -> None:
    world.files = {_FILE: 13 * _GIB}
    world.judgement = Judgement(served=True, tight=True)

    assert _judge(tmp_path).answer(_REPO, _FILE) == FitAnswer(FitLevel.TIGHT)
    assert len(world.fetched) == 1


def test_a_file_over_all_memory_reads_no_header(world: _World, tmp_path: Path) -> None:
    world.files = {_FILE: 20 * _GIB}
    answer = _judge(tmp_path).answer(_REPO, _FILE)
    assert answer is not None and answer.level is FitLevel.WONT_RUN
    assert not world.fetched


def _parts(each: int) -> dict[str, int]:
    return {f"big-{i:05d}-of-00003.gguf": each for i in (1, 2, 3)} | {"other.gguf": _GIB}


def test_a_split_model_over_the_pool_in_total_wont_run(world: _World, tmp_path: Path) -> None:
    world.files = _parts(5 * _GIB)
    answer = _judge(tmp_path).answer(_REPO, "big-00001-of-00003.gguf")
    assert answer is not None and answer.level is FitLevel.WONT_RUN
    assert not world.fetched


def test_a_split_model_under_the_pool_is_not_judged(world: _World, tmp_path: Path) -> None:
    world.files = _parts(_GIB)
    assert _judge(tmp_path).answer(_REPO, "big-00001-of-00003.gguf") is None
    assert not world.fetched


def test_a_kept_answer_fetches_no_header_again(world: _World, tmp_path: Path) -> None:
    first = _judge(tmp_path).answer(_REPO, _FILE)
    assert _judge(tmp_path).answer(_REPO, _FILE) == first
    assert len(world.fetched) == 1


@pytest.mark.parametrize("change", ["revision", "memory", "setting"])
def test_a_changed_input_judges_again(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    _judge(tmp_path).answer(_REPO, _FILE)
    if change == "revision":
        world.revision = "rev2"
    elif change == "memory":
        monkeypatch.setattr(fit_judge, "fit_budget", lambda: FitBudget(8 * _GIB, 8 * _GIB))
    else:
        monkeypatch.setattr(cfg, "embedding_model", "org/other/other.gguf")
    _judge(tmp_path).answer(_REPO, _FILE)
    assert len(world.fetched) == 2


@pytest.mark.parametrize("broken", ["offline", "header", "planner", "file", "budget"])
def test_no_answer_is_none_and_is_not_kept(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    if broken == "offline":
        world.offline = True
    elif broken == "header":
        world.header = None
    elif broken == "planner":
        world.judgement = None
    elif broken == "file":
        world.files = {}
    else:
        monkeypatch.setattr(fit_judge, "fit_budget", lambda: None)
    assert _judge(tmp_path).answer(_REPO, _FILE) is None
    assert not (tmp_path / "fit" / "answers.json").exists()


def test_an_unsound_header_is_fetched_once(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _unsound(url: str, size: int, **kwargs: object) -> bytes:
        world.fetched.append(url)
        raise UnsoundHeaderError("cannot size")

    monkeypatch.setattr(fit_judge, "fetch_header", _unsound)
    assert _judge(tmp_path).answer(_REPO, _FILE) is None
    assert _judge(tmp_path).answer(_REPO, _FILE) is None
    assert len(world.fetched) == 1


def test_a_damaged_answer_file_is_replaced(world: _World, tmp_path: Path) -> None:
    (tmp_path / "fit").mkdir()
    (tmp_path / "fit" / "answers.json").write_text("{not json", encoding="utf-8")
    assert _judge(tmp_path).answer(_REPO, _FILE) == FitAnswer(FitLevel.FITS)


def test_an_answer_that_cannot_be_kept_is_still_given(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _full(*args: object) -> None:
        raise OSError("no space")

    monkeypatch.setattr(kept_answers.os, "replace", _full)
    assert _judge(tmp_path).answer(_REPO, _FILE) == FitAnswer(FitLevel.FITS)
    assert not list((tmp_path / "fit").iterdir())


def test_answer_many_keeps_the_order_and_the_first_comes_first(
    world: _World, tmp_path: Path
) -> None:
    world.files = {"a.gguf": _GIB, "b.gguf": 20 * _GIB, "c.gguf": _GIB, "d.gguf": _GIB}
    seen: list[str] = []
    rows = [(_REPO, name) for name in world.files]
    _judge(tmp_path).answer_each(rows, lambda row, answer: seen.append(row[1]))
    assert seen[0] == "a.gguf"
    assert sorted(seen) == list(world.files)


def test_answer_each_of_nothing_asks_nothing(world: _World, tmp_path: Path) -> None:
    _judge(tmp_path).answer_each([], lambda row, answer: pytest.fail("nothing to deliver"))
    assert not world.fetched


def test_no_stand_in_is_no_answer(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def _none(header: bytes, size: int, folder: Path) -> Iterator[None]:
        yield None

    monkeypatch.setattr(fit_judge, "sparse_standin", _none)
    assert _judge(tmp_path).answer(_REPO, _FILE) is None


def test_answer_each_stops_when_told(world: _World, tmp_path: Path) -> None:
    world.files = {"a.gguf": _GIB, "b.gguf": _GIB}
    seen: list[str] = []
    rows = [(_REPO, name) for name in world.files]
    _judge(tmp_path).answer_each(
        rows, lambda row, answer: seen.append(row[1]), stopped=lambda: True
    )
    assert not seen
    assert not world.fetched
