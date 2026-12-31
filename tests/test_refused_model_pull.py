"""A pull of a model that the engine refuses, on each surface of a process that read no picks."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import make_hf_client, make_mock_services
from lilbee.app.models import RoleAdoption
from lilbee.app.services import set_services
from lilbee.catalog import compat
from lilbee.catalog import picks as picks_mod
from lilbee.catalog.header_probe import GgufHeader
from lilbee.catalog.hf_client import HfClient
from lilbee.catalog.models import CatalogModel, HfPage
from lilbee.catalog.query import pipeline_to_task
from lilbee.catalog.types import LoadAnswer, ModelCompat, ModelTask
from lilbee.cli.app import app as root_app
from lilbee.cli.tui.task_queue import TaskStatus
from lilbee.cli.tui.widgets.task_bar_controller import _download_target
from lilbee.core.config import cfg
from lilbee.mcp_server import model_pull
from lilbee.modelhub import models as models_hub
from lilbee.modelhub.fit_judge import FileAnswer, FitJudge
from lilbee.modelhub.model_manager import ModelManager
from lilbee.providers.fleet.load_check import LoadVerdict
from lilbee.runtime.hardware import FitChip, FitLevel
from lilbee.server import handlers
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost

pytestmark = [pytest.mark.live_picks, pytest.mark.live_fits]

_REPO = "acme/foo-GGUF"
_FILE = "w-Q4_K_M.gguf"
_REFUSED = FileAnswer(
    LoadVerdict(LoadAnswer.REFUSED, "tensor missing"), FitChip(FitLevel.WONT_RUN, "It is broken.")
)
_REFUSAL = (
    f"The engine cannot load {_REPO}. The file is incomplete or made for another engine, "
    "so lilbee did not download it. Pick another model."
)
_FITS = FileAnswer(LoadVerdict(LoadAnswer.ACCEPTED), FitChip(FitLevel.FITS))
_NOTICE = f"{_REPO} does not run on this computer. It is broken."


def _chat_model(repo: str) -> CatalogModel:
    return CatalogModel(
        hf_repo=repo,
        gguf_filename="*.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=1,
        task=ModelTask.CHAT,
        architecture="llama",
        compat=ModelCompat.SUPPORTED,
        params=1_000_000_000,
    )


@pytest.fixture
def trending() -> list[CatalogModel]:
    """The chat models that the Hub ranks first."""
    return [_chat_model(_REPO)]


@pytest.fixture
def downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trending: list[CatalogModel]
) -> Iterator[list[str]]:
    """The repos whose weights were asked for, in a process that has read no picks."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    asked: list[str] = []

    def _download(entry: CatalogModel, _engine: object, **_kwargs: object) -> Path:
        asked.append(entry.hf_repo)
        return models_dir / _FILE

    def _page(_self: HfClient, **kwargs: object) -> HfPage:
        task = pipeline_to_task(str(kwargs.get("pipeline_tag", "")))
        return HfPage(models=list(trending) if task == ModelTask.CHAT else [])

    header = GgufHeader(architecture="llama", file_type="model")
    monkeypatch.setattr("lilbee.catalog.download_model", _download)
    monkeypatch.setattr("lilbee.catalog.download._repo_sibling_files", lambda _repo: [_FILE])
    monkeypatch.setattr(compat, "probe_header", lambda _url: header)
    monkeypatch.setattr(HfClient, "fetch_models", _page)
    monkeypatch.setattr(FitJudge, "check", lambda *_args, **_kwargs: _REFUSED)
    for module in ("lilbee.app.models", "lilbee.server.handlers.models"):
        monkeypatch.setattr(f"{module}.ensure_vision_projector", lambda *_a, **_k: None)
    monkeypatch.setattr("lilbee.app.models.adopt_pulled_model", lambda _ref: RoleAdoption())
    monkeypatch.setattr(cfg, "json_mode", False)
    picks_mod.reset_picks()
    manager = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
    set_services(make_mock_services(model_manager=manager))
    yield asked
    set_services(None)
    picks_mod.reset_picks()


def _check_that_calls_back(*_args: object, **listeners: object) -> FileAnswer:
    """A check that a model passes, and that calls each listener it gets."""
    for listener in listeners.values():
        if callable(listener):
            listener()
    return _FITS


async def _command_line() -> str:
    result = CliRunner().invoke(root_app, ["--json", "model", "pull", _REPO])
    last = json.loads(result.output.strip().splitlines()[-1])
    return str(last.get("error") or last.get("warning") or "")


async def _http() -> str:
    events = [chunk async for chunk in handlers.models_pull(_REPO, source="native")]
    last = json.loads(events[-1].split("data: ", 1)[1])
    return str(last.get("message") or last.get("warning") or "")


async def _mcp() -> str:
    result = await model_pull(model=_REPO)
    return str(result.get("error") or result.get("warning") or "")


class _Task:
    """The slice of a task reporter that a download of the terminal app writes to."""

    def __init__(self) -> None:
        self.warnings: list[str] = []

    def update(self, progress: float, detail: str = "") -> None:
        """Take a progress step."""

    def warn(self, text: str) -> None:
        self.warnings.append(text)

    def is_set(self) -> bool:
        return False


async def _terminal_app() -> str:
    task = _Task()
    try:
        _download_target(task, _chat_model(_REPO))  # type: ignore[arg-type]
    except RuntimeError as exc:
        return str(exc)
    return " ".join(task.warnings)


_SURFACES = pytest.mark.parametrize("pull", [_command_line, _http, _mcp, _terminal_app])


@_SURFACES
async def test_a_refused_pick_downloads_nothing_and_says_why(
    downloads: list[str], pull: Callable[[], Awaitable[str]]
) -> None:
    assert picks_mod.peek_pick(_REPO) is None

    said = await pull()

    assert downloads == []
    assert said == _REFUSAL


@_SURFACES
async def test_a_refused_model_that_is_no_pick_downloads_with_a_notice(
    downloads: list[str], trending: list[CatalogModel], pull: Callable[[], Awaitable[str]]
) -> None:
    trending[:] = [_chat_model("acme/other-GGUF")]

    said = await pull()

    assert downloads == [_REPO]
    assert said.endswith(_NOTICE)


@_SURFACES
async def test_a_good_pull_has_no_warning(
    downloads: list[str], monkeypatch: pytest.MonkeyPatch, pull: Callable[[], Awaitable[str]]
) -> None:
    monkeypatch.setattr(FitJudge, "check", _check_that_calls_back)

    said = await pull()

    assert downloads == [_REPO]
    assert said == ""


@pytest.fixture
def first_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """A first start whose user picks the model of these tests."""
    chosen = _chat_model(_REPO)
    monkeypatch.setattr(models_hub, "list_installed_models", lambda: [])
    monkeypatch.setattr(models_hub, "_added_server_chats", lambda: False)
    monkeypatch.setattr(models_hub, "_refuse_a_model_with_no_engine", lambda: None)
    monkeypatch.setattr(models_hub.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(models_hub, "get_free_disk_gb", lambda _path: 500.0)
    monkeypatch.setattr(models_hub, "prompt_model_choice", lambda _ram, **_kwargs: chosen)


def test_a_good_pull_at_the_first_start_has_no_warning(
    downloads: list[str],
    first_start: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(FitJudge, "check", _check_that_calls_back)
    monkeypatch.setattr(models_hub.sys, "__stderr__", None)

    models_hub.ensure_chat_model(
        hf_client=make_hf_client(cfg), describe=str, report_no_engine=False
    )

    said = capsys.readouterr().err
    assert downloads == [_REPO]
    assert "ready" in said
    assert "Warning" not in said


def test_the_first_start_refuses_the_pick_that_was_chosen(
    downloads: list[str], first_start: None
) -> None:
    with pytest.raises(RuntimeError) as refusal:
        models_hub.ensure_chat_model(hf_client=make_hf_client(cfg), describe=str)

    assert str(refusal.value) == _REFUSAL
    assert downloads == []


@pytest.mark.parametrize("held", ["", "acme/held-GGUF/held-Q4_K_M.gguf"], ids=["empty", "set"])
async def test_a_refused_model_leaves_the_picked_model_and_its_setting(
    downloads: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: str
) -> None:
    config = tmp_path / "config.toml"
    config.write_text(f'chat_model = "{held}"\n', encoding="utf-8")
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(cfg, "chat_model", held)
    monkeypatch.setattr(cfg, "engine_choices", None)
    app = LilbeeAppHost()
    async with app.run_test() as pilot:
        task_id = app.task_bar.start_download(_chat_model(_REPO))
        assert await wait_until(pilot, lambda: not app.task_bar.has_running_workers())
        await pilot.pause()
        task = app.task_bar.queue.get_task(task_id)
        assert task is not None
        assert (task.status, task.detail) == (TaskStatus.FAILED, _REFUSAL)
    assert downloads == []
    assert (cfg.chat_model, cfg.engine_choices) == (held, None)
    assert config.read_text(encoding="utf-8") == f'chat_model = "{held}"\n'
