"""A download task and its progress name the weight format and the engine that runs it.

Copy into ``tests/`` of a lilbee checkout to run. The expected strings come from the
issue text; the engine that ``auto`` picks is fixed here, so no host decides it.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from textual.widgets import TabbedContent

from lilbee.app.services import set_services
from lilbee.catalog.models import CatalogModel, CatalogResult
from lilbee.catalog.types import ModelFormat, ModelSource, ModelTask
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_utils import TAB_CHAT, TAB_LIBRARY
from lilbee.cli.tui.widgets.catalog_card_shared import _local_card_lines
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from lilbee.cli.tui.widgets.model_list import ModelList, _render_row
from lilbee.cli.tui.widgets.task_bar_controller import TaskBarController
from lilbee.server import handlers
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.conftest import make_mock_services

_CATALOG = "lilbee.cli.tui.screens.catalog"
_ENGINES = {ModelFormat.GGUF: "llama.cpp", ModelFormat.MLX: "mlx"}
# (format, repo, filename, ref a user configures, expected task name)
_CASES = [
    pytest.param(
        ModelFormat.GGUF,
        "acme/Qwen3-8B-GGUF",
        "Qwen3-8B-Q4_K_M.gguf",
        "acme/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf",
        "Qwen3 8B · GGUF · llama.cpp",
        id="gguf",
    ),
    pytest.param(
        ModelFormat.MLX,
        "acme/Qwen3-8B",
        "model.safetensors",
        "acme/Qwen3-8B#mlx",
        "Qwen3 8B · MLX · mlx",
        id="mlx",
    ),
]


@pytest.fixture(autouse=True)
def fixed_engines():
    def pick(fmt, *_args, **_kwargs):
        return SimpleNamespace(name=_ENGINES[ModelFormat(fmt)])

    with patch("lilbee.app.engine_service.engine_for_format", pick):
        yield


def _model(fmt, repo, filename) -> CatalogModel:
    return CatalogModel(
        hf_repo=repo,
        gguf_filename=filename,
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=10,
        task=ModelTask.CHAT,
        format=fmt,
        formats=frozenset({fmt}),
    )


@contextmanager
def _blocked_download():
    release = [False]

    def fake(*_args, **_kwargs):
        while not release[0]:
            time.sleep(0.01)
        return SimpleNamespace(warning=None)

    with patch("lilbee.app.models.pull_model_data", side_effect=fake):
        try:
            yield
        finally:
            release[0] = True


class _Host(LilbeeAppHost):
    pass


@pytest.mark.parametrize(("fmt", "repo", "filename", "ref", "expected"), _CASES)
async def test_task_name(fmt, repo, filename, ref, expected):
    app = _Host()
    async with app.run_test():
        controller = TaskBarController(app)
        with _blocked_download():
            task_id = controller.start_download(_model(fmt, repo, filename))
            assert controller.queue.get_task(task_id).name == expected


@pytest.mark.parametrize(("fmt", "repo", "filename", "ref", "expected"), _CASES)
async def test_ref_finds_its_download(fmt, repo, filename, ref, expected):
    """The "still downloading" warnings look a configured ref up and show the task name."""
    app = _Host()
    async with app.run_test():
        controller = TaskBarController(app)
        with _blocked_download():
            controller.start_download(_model(fmt, repo, filename))
            assert controller.downloading_label_for(ref) == expected


async def test_two_formats_of_one_repo_get_two_names():
    app = _Host()
    async with app.run_test():
        controller = TaskBarController(app)
        with _blocked_download():
            ids = [
                controller.start_download(_model(fmt, "acme/Qwen3-8B", name))
                for fmt, name in (
                    (ModelFormat.GGUF, "Qwen3-8B-Q4_K_M.gguf"),
                    (ModelFormat.MLX, "model.safetensors"),
                )
            ]
            names = [controller.queue.get_task(i).name for i in ids]
            assert len(set(names)) == 2, names


@pytest.mark.parametrize(("fmt", "repo", "filename", "ref", "expected"), _CASES)
def test_cli_progress_line(fmt, repo, filename, ref, expected):
    from lilbee.app.models import PullStatus
    from lilbee.cli import model as cli_model

    descriptions = []
    progress = MagicMock()
    progress.add_task.side_effect = lambda text, **_kw: descriptions.append(text)

    @contextmanager
    def fake_progress(*_args, **_kwargs):
        yield progress

    done = SimpleNamespace(status=PullStatus.OK, warning=None)
    with (
        patch.object(cli_model, "live_progress", fake_progress),
        patch.object(cli_model, "_run_pull", return_value=done),
    ):
        cli_model._pull_interactive_progress(ref, ModelSource.NATIVE, allow_unsupported=False)
    suffix = expected.removeprefix("Qwen3 8B")
    assert descriptions == [f"Downloading {ref}{suffix}"]


@pytest.mark.parametrize(("fmt", "repo", "filename", "ref", "expected"), _CASES)
def test_first_run_progress_line(fmt, repo, filename, ref, expected):
    """The download the CLI starts when no chat model is installed."""
    from lilbee.app.download_label import describe_download
    from lilbee.modelhub import models as hub

    descriptions = []
    progress = MagicMock()
    progress.add_task.side_effect = lambda text, **_kw: descriptions.append(text)

    @contextmanager
    def fake_progress(*_args, **_kwargs):
        yield progress

    from lilbee.app.services import set_services

    set_services(MagicMock())
    with (
        patch.object(hub, "live_progress", fake_progress),
        patch("lilbee.app.models.ensure_vision_projector", return_value=None),
    ):
        hub.pull_with_progress(ref, describe=describe_download, console=MagicMock())
    suffix = expected.removeprefix("Qwen3 8B")
    assert descriptions == [f"Downloading model '{ref}'{suffix}..."]


async def _pull_events(ref, source):
    manager = MagicMock()
    manager.is_installed.return_value = False

    def fake_pull(model, src, *, on_bytes=None, **_kwargs):
        on_bytes(500, 1000)

    manager.pull.side_effect = fake_pull
    with (
        patch(
            "lilbee.server.handlers.models.get_services",
            return_value=MagicMock(model_manager=manager),
        ),
        patch("lilbee.server.handlers.models.ensure_vision_projector", return_value=None),
    ):
        raw = [e async for e in handlers.models_pull(ref, source=source)]
    events = {}
    for chunk in filter(None, raw):
        lines = dict(line.split(": ", 1) for line in chunk.strip().splitlines())
        events[lines["event"]] = json.loads(lines["data"])
    return events


@pytest.mark.parametrize(("fmt", "repo", "filename", "ref", "expected"), _CASES)
@pytest.mark.parametrize("event", ["progress", "done"])
async def test_rest_pull_event(event, fmt, repo, filename, ref, expected):
    data = (await _pull_events(ref, "native"))[event]
    assert (data.get("format"), data.get("engine")) == (fmt.value, _ENGINES[fmt]), data


async def test_rest_remote_pull_names_no_engine():
    events = await _pull_events("llama3", "remote")
    assert events["progress"].get("engine") is None
    assert events["progress"]["current"] == 500


def test_engine_pack_task_name_is_unchanged():
    from lilbee.cli.tui.engine_install_flow import install_then

    app = MagicMock()
    install_then(app, "llama.cpp", lambda: None)
    assert app.task_bar.start_task.call_args.args[0] == "Install engine llama.cpp"


class _CatalogApp(LilbeeAppHost):
    def on_mount(self) -> None:
        self.push_screen(CatalogScreen())


@pytest.mark.parametrize(
    ("installed", "shown", "absent"),
    [
        pytest.param("acme/Qwen3-8B/Qwen3-8B-Q4_K_M.gguf", "GGUF", "MLX", id="gguf"),
        pytest.param("acme/Qwen3-8B#mlx", "MLX", "GGUF", id="mlx-under-gguf-listing"),
    ],
)
@pytest.mark.parametrize("view", ["grid", "list"])
async def test_library_row_shows_installed_format(monkeypatch, view, installed, shown, absent):
    listed = _model(ModelFormat.GGUF, "acme/Qwen3-8B", "Qwen3-8B-Q4_K_M.gguf")
    manager = MagicMock()
    manager.list_native_identities.return_value = [installed, "acme/Qwen3-8B"]
    listing = CatalogResult(total=1, limit=1, offset=0, models=[listed])
    monkeypatch.setattr(f"{_CATALOG}.get_catalog", lambda **_kw: listing)
    monkeypatch.setattr(f"{_CATALOG}.get_families", lambda **_kw: [])
    monkeypatch.setattr(f"{_CATALOG}.classify_all_remote_models", lambda: [])
    monkeypatch.setattr("lilbee.modelhub.model_manager.discover_api_model_groups", lambda: [])
    set_services(make_mock_services(model_manager=manager))
    try:
        async with _CatalogApp().run_test(size=(120, 40)) as pilot:
            assert await wait_until(pilot, lambda: isinstance(pilot.app.screen, CatalogScreen))
            screen = pilot.app.screen
            tabs = screen.query_one("#catalog-tabs", TabbedContent)
            assert await wait_until(
                pilot, lambda: bool(screen._hf_models) and tabs.active == TAB_CHAT, timeout=10.0
            )
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            if view == "list":
                await pilot.press("v")
            await pilot.press("6")
            assert await wait_until(pilot, lambda: tabs.active == TAB_LIBRARY, timeout=10.0)
            await pilot.pause()
            if view == "grid":
                grids = screen._grid_for_tab(TAB_LIBRARY).query(ModelGrid)
                [row] = [r for g in grids for r in g.rows]
                lines = _local_card_lines(row, selected=False, body_width=40)
                text = "\n".join(line.plain for line in lines if line is not None)
            else:
                ml = screen.query_one(f"#list-{TAB_LIBRARY}", ModelList)
                rows = [ml.row_at(o.id) for o in ml.options if o.id is not None]
                [row] = [r for r in rows if r is not None]
                text = _render_row(row).plain
            assert shown in text and absent not in text, text
    finally:
        set_services(None)
