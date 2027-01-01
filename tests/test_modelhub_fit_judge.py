"""Tests for modelhub.fit_judge: whether a model loads and fits, installed or not."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import httpx
import httpx2
import huggingface_hub
import pytest
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

from lilbee._hub_load import HubSettingError
from lilbee.catalog import download, header_standin
from lilbee.catalog.compat import UnsupportedQuantError
from lilbee.catalog.header_probe import UnsoundHeaderError
from lilbee.catalog.header_standin import ByteBudget
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.types import LoadAnswer, ModelFormat, ModelTask
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting
from lilbee.modelhub import fit_judge, kept_answers
from lilbee.modelhub.fit_judge import NO_ANSWER, NO_ANSWER_YET, FileAnswer, FitJudge
from lilbee.providers import engine_params
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import judgement, planning
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.judgement import Judgement
from lilbee.providers.fleet.load_check import LoadVerdict
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.hardware import FitBudget, FitChip, FitLevel
from tests._fleet_engines import CardEngine, Role, cards_of, model_file, prepare_host

pytestmark = pytest.mark.live_fits

_GIB = 1024**3
_REPO = "org/model-GGUF"
_FILE = "model-Q4.gguf"
_PROJECTOR = "mmproj-model-f16.gguf"
_POOL = 12 * _GIB
_CEILING = 14 * _GIB
_ACCEPTED = LoadVerdict(LoadAnswer.ACCEPTED)
_REFUSED = LoadVerdict(LoadAnswer.REFUSED, "tensor missing")
_FITS = FitChip(FitLevel.FITS)


class _World:
    """The listing, the header fetch, the engine and the planner, each counted."""

    def __init__(self, files: dict[str, int]) -> None:
        self.files = files
        self.filename = _FILE
        self.revision = "rev1"
        self.headers: dict[str, bytes | None] = {}
        self.load = _ACCEPTED
        self.judgement: Judgement | None = Judgement(served=True)
        self.fetched: list[str] = []
        self.judged: list[tuple[str, WorkerRole, list[str]]] = []
        self.engines: list[object] = []
        self.offline = False

    def listing(self, repo: str, **kwargs: object) -> SimpleNamespace:
        if self.offline:
            raise httpx2.ConnectError("offline")
        siblings = [SimpleNamespace(rfilename=n, size=s) for n, s in self.files.items()]
        return SimpleNamespace(sha=self.revision, siblings=siblings)

    def judge(self, model: str, role: WorkerRole, *, engines: dict) -> Judgement | None:
        root = Path(model).parent.parent
        beside = sorted(p.name[-12:] for p in root.rglob("*.gguf")) if root.is_dir() else []
        self.judged.append((model, role, beside))
        self.engines.append(engines.get(role))
        return self.judgement


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> _World:
    caplog.set_level(logging.DEBUG, logger="lilbee.catalog.header_standin")
    world = _World({_FILE: 2 * _GIB})

    def _fetch(url: str, size: int, **kwargs: object) -> bytes | None:
        name = url.rsplit("/", 1)[-1]
        world.fetched.append(name)
        return world.headers.get(name, b"header")

    monkeypatch.setattr(fit_judge, "HfApi", lambda: SimpleNamespace(model_info=world.listing))
    monkeypatch.setattr(fit_judge, "fetch_header", _fetch)
    monkeypatch.setattr(fit_judge, "resolve_filename", lambda *a, **k: world.filename)
    monkeypatch.setattr(fit_judge, "engine_load_check", lambda engine, token: None)
    monkeypatch.setattr(fit_judge, "installed_llama_server", lambda: Path("llama-server"))
    monkeypatch.setattr(fit_judge, "engine_build_identity", lambda: "build-1")
    monkeypatch.setattr(fit_judge, "check_load", lambda path, *, binary: world.load)
    monkeypatch.setattr(fit_judge, "judge_file", world.judge)
    monkeypatch.setattr(fit_judge, "fit_budget", lambda: FitBudget(_POOL, _POOL))
    monkeypatch.setattr(fit_judge, "size_alone_refuses", lambda size: size > _CEILING)
    monkeypatch.setattr(fit_judge, "largest_file_bytes", lambda: _CEILING)
    return world


def _model(**fields: object) -> CatalogModel:
    values: dict[str, object] = {
        "hf_repo": _REPO,
        "gguf_filename": _FILE,
        "size_gb": 2.0,
        "min_ram_gb": 4.0,
        "description": "",
        "featured": True,
        "downloads": 1,
        "task": ModelTask.CHAT,
    }
    return CatalogModel(**{**values, **fields})  # type: ignore[arg-type]


def _judge(tmp_path: Path, engine_of: Callable[[str], object] = lambda ref: "engine") -> FitJudge:
    return FitJudge(tmp_path / "fit", engines=dict, engine_of=engine_of)  # type: ignore[arg-type]


def _fit(tmp_path: Path) -> FitChip | None:
    answer = _judge(tmp_path).check(_model())
    assert answer is not None
    return answer.fit


@pytest.mark.parametrize(
    ("judgement", "level"),
    [
        (Judgement(served=True), FitLevel.FITS),
        (Judgement(served=True, tight=True), FitLevel.TIGHT),
        (Judgement(served=False, reason="no room"), FitLevel.WONT_RUN),
    ],
)
def test_the_planner_judgement_is_the_chip(
    world: _World, tmp_path: Path, judgement: Judgement, level: FitLevel
) -> None:
    world.judgement = judgement

    expected = FileAnswer(_ACCEPTED, FitChip(level, judgement.reason))
    assert _judge(tmp_path).check(_model()) == expected
    assert world.engines == ["engine"]


def test_a_stand_in_at_a_windows_path_gets_an_answer(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def _windows_standin(*args: object, **kwargs: object) -> Iterator[PureWindowsPath]:
        yield PureWindowsPath(r"C:\Users\u\AppData\Local\lilbee\fits\t\blobs\tmp1.standin")

    roles = (Role(WorkerRole.CHAT, 2),)
    prepare_host(monkeypatch, tmp_path, roles, 32 * _GIB)
    planning.clear_plan_probe()
    chat_file = tmp_path / model_file(WorkerRole.CHAT)
    monkeypatch.setattr(engine_params, "resolve_model_path", lambda ref: chat_file)
    monkeypatch.setattr(fit_judge, "sparse_standin", _windows_standin)
    monkeypatch.setattr(fit_judge, "judge_file", judgement.judge_file)
    engine = CardEngine(LLAMA.name, tmp_path / "llama-server", roles, cards_of((12,)))

    answer = _judge(tmp_path, engine_of=lambda ref: engine).check(_model())

    assert answer == FileAnswer(_ACCEPTED, _FITS)


def test_a_file_over_the_pool_that_the_planner_serves_is_not_refused_by_size(
    world: _World, tmp_path: Path
) -> None:
    world.files = {_FILE: 13 * _GIB}
    world.judgement = Judgement(served=True, tight=True)

    assert _fit(tmp_path) == FitChip(FitLevel.TIGHT)
    assert world.fetched == [_FILE]


def test_a_file_over_all_memory_reads_no_header(world: _World, tmp_path: Path) -> None:
    world.files = {_FILE: 20 * _GIB}

    chip = _fit(tmp_path)

    assert chip is not None and chip.level is FitLevel.WONT_RUN
    assert "larger than all the memory" in chip.reason
    assert not world.fetched


def _split_files(each: int) -> dict[str, int]:
    return {f"big-{i:05d}-of-00003.gguf": each for i in (1, 2, 3)} | {"other.gguf": _GIB}


def test_a_split_model_over_all_memory_in_total_wont_run(world: _World, tmp_path: Path) -> None:
    world.files, world.filename = _split_files(5 * _GIB), "big-00001-of-00003.gguf"

    chip = _fit(tmp_path)

    assert chip is not None and chip.level is FitLevel.WONT_RUN
    assert not world.fetched


def test_a_split_model_under_all_memory_is_not_judged(world: _World, tmp_path: Path) -> None:
    world.files, world.filename = _split_files(_GIB), "big-00001-of-00003.gguf"

    assert _judge(tmp_path).check(_model()) == NO_ANSWER
    assert not world.fetched


def test_a_kept_answer_fetches_no_header_again(world: _World, tmp_path: Path) -> None:
    first = _judge(tmp_path).check(_model())

    assert _judge(tmp_path).check(_model()) == first
    assert world.fetched == [_FILE]


@pytest.mark.parametrize(
    "change", ["revision", "memory", "setting", "engine", "choice", "preferred", "lilbee"]
)
def test_a_changed_input_judges_again(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    _fit(tmp_path)
    if change == "revision":
        world.revision = "rev2"
    elif change == "memory":
        monkeypatch.setattr(fit_judge, "fit_budget", lambda: FitBudget(8 * _GIB, 8 * _GIB))
    elif change == "engine":
        monkeypatch.setattr(fit_judge, "engine_build_identity", lambda: "build-2")
    elif change == "choice":
        monkeypatch.setattr(cfg, "engine_choices", '{"org/other": "ik_llama"}')
    elif change == "preferred":
        monkeypatch.setattr(cfg, "preferred_engine", EngineSetting.IK_LLAMA)
    elif change == "lilbee":
        monkeypatch.setattr(fit_judge, "version", lambda _name: "99.0")
    else:
        monkeypatch.setattr(cfg, "embedding_model", "org/other/other.gguf")

    _fit(tmp_path)

    assert len(world.fetched) == 2


def test_the_model_a_role_has_now_does_not_change_the_answers_for_that_role(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fit(tmp_path)
    monkeypatch.setattr(cfg, "chat_model", "org/other/other.gguf")
    _fit(tmp_path)

    assert len(world.fetched) == 1


def _break(world: _World, monkeypatch: pytest.MonkeyPatch, broken: str) -> None:
    if broken == "offline":
        world.offline = True
    elif broken == "header":
        world.headers[_FILE] = None
    elif broken == "planner":
        world.judgement = None
    elif broken == "file":
        world.files = {}
    elif broken == "load":
        world.load = NO_ANSWER.load
    else:

        def _missing() -> Path:
            raise ProviderError("llama-server binary not found.")

        monkeypatch.setattr(fit_judge, "installed_llama_server", _missing)


@pytest.mark.parametrize("broken", ["offline", "header", "planner", "file", "load", "engine"])
def test_a_missing_input_gives_no_chip_and_is_asked_again(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    _break(world, monkeypatch, broken)

    assert _fit(tmp_path) is None
    assert not (tmp_path / "fit" / "answers.json").exists()


def test_a_refusal_of_the_planner_stands_without_an_answer_of_the_engine(
    world: _World, tmp_path: Path
) -> None:
    world.load = NO_ANSWER.load
    world.judgement = Judgement(served=False, reason="no room")

    assert _fit(tmp_path) == FitChip(FitLevel.WONT_RUN, "no room")


def test_a_reason_names_the_model_and_not_the_file_that_stood_in_for_it(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _refuse(model: str, role: WorkerRole, *, engines: dict) -> Judgement:
        return Judgement(served=False, reason=f"chat model {model} does not fit")

    monkeypatch.setattr(fit_judge, "judge_file", _refuse)

    expected = FitChip(FitLevel.WONT_RUN, f"chat model {_REPO} does not fit")
    assert _fit(tmp_path) == expected
    assert _fit(tmp_path) == expected
    assert world.fetched == [_FILE]


def test_a_file_the_engine_refuses_does_not_run_and_is_not_planned(
    world: _World, tmp_path: Path
) -> None:
    world.load = _REFUSED

    answer = _judge(tmp_path).check(_model())

    assert answer is not None and answer.load == _REFUSED
    assert answer.fit == FitChip(FitLevel.WONT_RUN, "The engine cannot load this model.")
    assert not world.judged
    assert _judge(tmp_path).check(_model()) == answer
    assert len(world.fetched) == 1


def test_a_model_whose_every_file_cannot_be_decoded_does_not_run(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _undecodable(*args: object, **kwargs: object) -> str:
        raise UnsupportedQuantError(_FILE, "GGMLType 144")

    monkeypatch.setattr(fit_judge, "resolve_filename", _undecodable)

    answer = _judge(tmp_path).check(_model())

    assert answer is not None and answer.load.answer is LoadAnswer.REFUSED
    assert answer.fit is not None and answer.fit.level is FitLevel.WONT_RUN


def test_a_model_that_is_not_a_gguf_gets_no_answer(world: _World, tmp_path: Path) -> None:
    assert _judge(tmp_path).check(_model(format=ModelFormat.SAFETENSORS)) == NO_ANSWER
    assert not world.fetched


def test_an_unsound_header_is_fetched_once(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _unsound(url: str, size: int, **kwargs: object) -> bytes:
        world.fetched.append(url)
        raise UnsoundHeaderError("cannot size")

    monkeypatch.setattr(fit_judge, "fetch_header", _unsound)

    assert _judge(tmp_path).check(_model()) == NO_ANSWER
    assert _judge(tmp_path).check(_model()) == NO_ANSWER
    assert len(world.fetched) == 1


def test_a_web_page_in_place_of_the_file_is_not_kept(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages: list[str] = []

    def _page(request: httpx.Request) -> httpx.Response:
        pages.append(str(request.url))
        return httpx.Response(200, content=b"<html>Too many requests, try later.</html>")

    client = httpx.Client(transport=httpx.MockTransport(_page))
    monkeypatch.setattr(header_standin.httpx, "stream", client.stream)
    monkeypatch.setattr(fit_judge, "fetch_header", header_standin.fetch_header)
    assert _judge(tmp_path).check(_model()) == NO_ANSWER
    assert len(pages) == 1

    monkeypatch.setattr(fit_judge, "fetch_header", lambda *a, **k: b"header")

    assert _fit(tmp_path) == _FITS


def test_two_files_of_one_repo_have_their_own_answers(world: _World, tmp_path: Path) -> None:
    other = "model-Q8.gguf"
    world.files[other] = 2 * _GIB
    world.load = _REFUSED
    _fit(tmp_path)
    world.load, world.filename = _ACCEPTED, other

    second = _judge(tmp_path).check(_model(gguf_filename=other))

    assert second is not None and second.fit == _FITS
    assert _fit(tmp_path) != _FITS
    assert world.fetched == [_FILE, other]


@pytest.mark.parametrize("content", ["{not json", "[]", "3"])
def test_a_damaged_answer_file_is_replaced(world: _World, tmp_path: Path, content: str) -> None:
    (tmp_path / "fit").mkdir()
    kept = tmp_path / "fit" / "answers.json"
    kept.write_text(content, encoding="utf-8")

    assert _fit(tmp_path) == _FITS
    assert len(json.loads(kept.read_text(encoding="utf-8"))) == 1


def test_an_answer_that_cannot_be_kept_is_still_given(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _full(*args: object) -> None:
        raise OSError("no space")

    monkeypatch.setattr(kept_answers.os, "replace", _full)

    assert _fit(tmp_path) == _FITS
    assert not list((tmp_path / "fit").iterdir())


def test_no_stand_in_is_no_answer(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def _none(header: bytes, size: int, folder: Path, **kwargs: object) -> Iterator[None]:
        yield None

    monkeypatch.setattr(fit_judge, "sparse_standin", _none)

    assert _judge(tmp_path).check(_model()) == NO_ANSWER


def test_a_look_asks_for_no_engine_where_none_is_installed(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The choice of an engine can start its download, so it is not reached."""
    _break(world, monkeypatch, "engine")
    asked: list[str] = []

    assert _judge(tmp_path, engine_of=asked.append).check(_model()) == NO_ANSWER_YET
    assert asked == []


def test_a_second_model_keeps_the_answer_of_the_first(world: _World, tmp_path: Path) -> None:
    other = _model(hf_repo="org/other-GGUF")
    for model in (_model(), other, _model()):
        assert _judge(tmp_path).check(model) is not None

    assert len(world.fetched) == 2


def test_a_spent_budget_leaves_the_model_without_an_answer(world: _World, tmp_path: Path) -> None:
    world.headers[_FILE] = None

    assert _judge(tmp_path).check(_model(), budget=ByteBudget(0)) is None
    assert _judge(tmp_path).check(_model(), budget=ByteBudget(10)) == NO_ANSWER


def test_a_vision_model_is_judged_beside_its_projector(world: _World, tmp_path: Path) -> None:
    world.files = {_FILE: 2 * _GIB, _PROJECTOR: _GIB}

    answer = _judge(tmp_path).check(_model(task=ModelTask.VISION))

    assert answer == FileAnswer(_ACCEPTED, _FITS)
    [(_, role, beside)] = world.judged
    assert role is WorkerRole.VISION
    assert beside == ["-mmproj.gguf"]
    assert sorted(world.fetched) == [_PROJECTOR, _FILE]
    assert [p.name for p in (tmp_path / "fit").iterdir()] == ["answers.json"]


def test_a_vision_model_whose_projector_cannot_be_read_is_not_judged(
    world: _World, tmp_path: Path
) -> None:
    world.files = {_FILE: 2 * _GIB, _PROJECTOR: _GIB}
    world.headers[_PROJECTOR] = None

    assert _judge(tmp_path).check(_model(task=ModelTask.VISION)) == NO_ANSWER
    assert not world.judged


def test_a_vision_model_without_a_projector_stand_in_is_not_judged(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without its projector the plan would charge too little."""
    world.files = {_FILE: 2 * _GIB, _PROJECTOR: _GIB}

    @contextmanager
    def _model_only(
        header: bytes, size: int, folder: Path, *, suffix: str = ""
    ) -> Iterator[Path | None]:
        yield None if suffix else folder / "model"

    monkeypatch.setattr(fit_judge, "sparse_standin", _model_only)

    assert _judge(tmp_path).check(_model(task=ModelTask.VISION)) == NO_ANSWER
    assert not world.judged


def test_an_embedding_model_reads_no_projector(world: _World, tmp_path: Path) -> None:
    world.files = {_FILE: 2 * _GIB, _PROJECTOR: _GIB}

    _judge(tmp_path).check(_model(task=ModelTask.EMBEDDING))

    assert world.fetched == [_FILE]


def test_the_kept_fits_name_only_what_was_judged(world: _World, tmp_path: Path) -> None:
    _fit(tmp_path)
    kept = _judge(tmp_path).kept()

    assert kept.of_model(_model()) == _FITS
    assert kept.of_model(_model(hf_repo="org/other")) is None
    assert kept.of_model(_model(format=ModelFormat.MLX)) is None
    assert kept.of_model(_model(task=ModelTask.EMBEDDING)) is None


def test_a_listed_size_can_refuse_but_never_fits(world: _World, tmp_path: Path) -> None:
    kept = _judge(tmp_path).kept()

    assert kept.of_size(_CEILING) is None
    refusal = kept.of_size(_CEILING + 1)
    assert refusal is not None and refusal.level is FitLevel.WONT_RUN
    assert kept.of_model(_model(hf_repo="org/huge", size_gb=20.0)) == refusal


def test_without_a_memory_figure_no_size_is_refused(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fit_judge, "fit_budget", lambda: None)

    assert _judge(tmp_path).kept().of_size(10**15) is None


@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "installed.gguf"
    path.write_bytes(b"weights")
    monkeypatch.setattr(fit_judge, "resolve_model_path", lambda ref: path)
    return path


def test_an_installed_model_is_judged_by_its_own_file(
    world: _World, tmp_path: Path, installed: Path
) -> None:
    ref = f"{_REPO}/model-Q8.gguf"
    world.judgement = Judgement(served=False, reason="no room")

    chip = _judge(tmp_path).check_installed(ref, WorkerRole.CHAT)

    assert chip == FitChip(FitLevel.WONT_RUN, "no room")
    assert _judge(tmp_path).check_installed(ref, WorkerRole.CHAT) == chip
    assert [model for model, _, _ in world.judged] == [ref]
    assert not world.fetched
    kept = _judge(tmp_path).kept()
    assert kept.of_installed(ref, WorkerRole.CHAT) == chip
    assert kept.of_row(_model(), [ref]) == chip
    assert kept.of_row(_model(), []) is None


def test_a_replaced_installed_file_is_judged_again(
    world: _World, tmp_path: Path, installed: Path
) -> None:
    _judge(tmp_path).check_installed(_REPO, WorkerRole.CHAT)
    installed.write_bytes(b"other weights")
    _judge(tmp_path).check_installed(_REPO, WorkerRole.CHAT)

    assert len(world.judged) == 2


def test_an_installed_model_without_a_judgement_has_no_chip(
    world: _World, tmp_path: Path, installed: Path
) -> None:
    world.judgement = None
    assert _judge(tmp_path).check_installed(_REPO, WorkerRole.CHAT) is None

    installed.unlink()
    assert _judge(tmp_path).check_installed(_REPO, WorkerRole.CHAT) is None
    assert _judge(tmp_path).kept().of_installed(_REPO, WorkerRole.CHAT) is None


def _answered_error(status: int) -> HfHubHTTPError:
    request = httpx2.Request("GET", "http://recorded.invalid")
    return HfHubHTTPError(str(status), response=httpx2.Response(status, request=request))


_PASSING = [
    httpx2.ConnectError("offline"),
    httpx2.ReadTimeout("slow"),
    httpx2.RemoteProtocolError("broken"),
    ConnectionError("offline mode"),
    *(_answered_error(status) for status in (408, 429, 500, 503)),
]
_FINAL = [
    *(_answered_error(status) for status in (401, 403, 404)),
    ValueError("not a listing"),
    HubSettingError("a refused setting"),
]


@pytest.mark.parametrize(
    ("error", "expected"),
    [(e, NO_ANSWER_YET) for e in _PASSING] + [(e, NO_ANSWER) for e in _FINAL],
    ids=repr,
)
@pytest.mark.parametrize("read", ["HfApi", "resolve_filename"])
def test_only_a_failure_that_can_pass_is_marked_for_another_try(
    world: _World,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read: str,
    error: Exception,
    expected: FileAnswer,
) -> None:
    def _raise(*args: object, **kwargs: object) -> None:
        raise error

    broken = _raise if read == "resolve_filename" else lambda: SimpleNamespace(model_info=_raise)
    monkeypatch.setattr(fit_judge, read, broken)

    assert _judge(tmp_path).check(_model()) == expected


@pytest.mark.parametrize(
    ("status", "expected"),
    [(401, NO_ANSWER), (404, NO_ANSWER), (429, NO_ANSWER_YET), (503, NO_ANSWER_YET)],
)
def test_the_status_of_a_header_read_decides_another_try_and_is_not_kept(
    world: _World,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    expected: FileAnswer,
) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(status)))
    monkeypatch.setattr(header_standin.httpx, "stream", client.stream)
    monkeypatch.setattr(fit_judge, "fetch_header", header_standin.fetch_header)
    assert _judge(tmp_path).check(_model()) == expected

    monkeypatch.setattr(fit_judge, "fetch_header", lambda *a, **k: b"header")

    assert _fit(tmp_path) == _FITS


def _hub_refusal(kind: type[HfHubHTTPError], status: int) -> HfHubHTTPError:
    request = httpx2.Request("GET", "http://recorded.invalid")
    return kind(str(status), response=httpx2.Response(status, request=request))


@pytest.mark.parametrize(
    ("listing", "expected"),
    [
        (["readme.md"], NO_ANSWER),
        (["draft.gguf"], NO_ANSWER),
        (_hub_refusal(GatedRepoError, 403), NO_ANSWER),
        (_hub_refusal(RepositoryNotFoundError, 404), NO_ANSWER),
        (_hub_refusal(HfHubHTTPError, 429), NO_ANSWER_YET),
        (httpx2.ConnectError("offline"), NO_ANSWER_YET),
    ],
    ids=["no_weights", "drafters_only", "gated", "missing", "rate_limit", "no_network"],
)
def test_a_filename_that_cannot_be_named_is_retried_only_when_the_failure_can_pass(
    world: _World,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    listing: list[str] | Exception,
    expected: FileAnswer,
) -> None:
    def _model_info(*args: object, **kwargs: object) -> SimpleNamespace:
        if isinstance(listing, Exception):
            raise listing
        return SimpleNamespace(siblings=[SimpleNamespace(rfilename=name) for name in listing])

    monkeypatch.setattr(fit_judge, "resolve_filename", download.resolve_filename)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(model_info=_model_info))
    header = SimpleNamespace(is_model=True, architecture="llama")
    monkeypatch.setattr(download, "file_header", lambda *_a: header)
    monkeypatch.setattr(download, "is_drafter_file", lambda *_a: True)

    assert _judge(tmp_path).check(_model(gguf_filename="*.gguf")) == expected
