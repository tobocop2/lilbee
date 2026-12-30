"""The download label on the JSON, MCP, toast and Library surfaces, and its lookup rules."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from textual.widgets import TabbedContent

from lilbee.app import engine_service
from lilbee.app.download_label import download_target, pull_wire_fields
from lilbee.app.models import PullResult, PullStatus, pull_model_data
from lilbee.app.services import set_services
from lilbee.catalog import DownloadProgress
from lilbee.catalog.models import CatalogResult
from lilbee.catalog.refs import ModelRef
from lilbee.catalog.types import ModelCompat, ModelFormat, ModelSource, ModelTask
from lilbee.cli import model as cli_model
from lilbee.cli.tui.screens.catalog import CatalogScreen, _shown_sections
from lilbee.cli.tui.screens.catalog_utils import (
    TAB_CHAT,
    TAB_LIBRARY,
    EngineTag,
    catalog_to_row,
    with_installed_formats,
)
from lilbee.cli.tui.task_queue import TaskType
from lilbee.cli.tui.widgets.catalog_card_shared import _local_card_lines
from lilbee.cli.tui.widgets.model_list import ModelList, _render_row
from lilbee.cli.tui.widgets.task_bar_controller import TaskBarController, download_label
from lilbee.core.config import cfg
from lilbee.modelhub.registry import ModelRegistry
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.roles import WorkerRole
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.conftest import install_fake_model, make_mock_services
from tests.test_2383_download_labels import (
    _blocked_download,
    _CatalogApp,
    _model,
    fixed_engines,  # noqa: F401  (autouse fixture)
)

_CATALOG = "lilbee.cli.tui.screens.catalog"
_GGUF_REF = "acme/Qwen3-8B/Qwen3-8B-Q4_K_M.gguf"
_MLX_REF = "acme/Qwen3-8B#mlx"
# Taken before the fixed-engine fixture replaces it.
_REAL_ENGINE_FOR_FORMAT = engine_service.engine_for_format


def _gguf_model():
    return _model(ModelFormat.GGUF, "acme/Qwen3-8B", "Qwen3-8B-Q4_K_M.gguf")


def _mlx_model():
    return _model(ModelFormat.MLX, "acme/Qwen3-8B", "model.safetensors")


@contextmanager
def _services(manager):
    set_services(make_mock_services(model_manager=manager))
    try:
        with patch("lilbee.app.models.ensure_vision_projector", return_value=None):
            yield
    finally:
        set_services(None)


def _manager(*, installed: bool):
    manager = MagicMock()
    manager.is_installed.return_value = installed
    manager.pull.return_value = None
    return manager


def test_json_pull_events_name_format_and_engine():
    def run_pull(ref, src, on_update, **_kwargs):
        on_update(DownloadProgress(percent=50.0, detail="half", is_cache_hit=False))
        return PullResult(
            model=ref, source=src.value, status=PullStatus.OK, format="mlx", engine="mlx"
        )

    with (
        patch.object(cli_model, "_run_pull", run_pull),
        patch.object(cli_model, "json_output") as out,
    ):
        cli_model._pull_json_stream(_MLX_REF, ModelSource.NATIVE, allow_unsupported=False)
    progress, done = [c.args[0] for c in out.call_args_list]
    assert (progress["format"], progress["engine"]) == ("mlx", "mlx")
    assert (done["format"], done["engine"]) == ("mlx", "mlx")


@pytest.mark.parametrize("installed", [False, True])
def test_pull_result_names_format_and_engine(installed):
    with _services(_manager(installed=installed)):
        result = pull_model_data(_GGUF_REF, ModelSource.NATIVE)
    assert (result.format, result.engine) == ("gguf", "llama.cpp")


def test_pull_result_of_a_remote_model_names_neither():
    with _services(_manager(installed=True)):
        result = pull_model_data("llama3", ModelSource.REMOTE)
    assert (result.format, result.engine) == (None, None)


def test_remote_pull_has_no_wire_fields():
    assert pull_wire_fields("llama3", ModelSource.REMOTE) == {}


def test_remote_progress_line_names_no_format():
    progress = MagicMock()

    @contextmanager
    def fake_progress(*_args, **_kwargs):
        yield progress

    done = PullResult(model="llama3", source="remote", status=PullStatus.OK)
    with (
        patch.object(cli_model, "live_progress", fake_progress),
        patch.object(cli_model, "_run_pull", return_value=done),
    ):
        cli_model._pull_interactive_progress("llama3", ModelSource.REMOTE, allow_unsupported=False)
    assert progress.add_task.call_args.args[0] == "Downloading llama3"


async def test_mcp_pull_result_names_format_and_engine():
    from lilbee.mcp_server import model_pull

    with _services(_manager(installed=False)):
        result = await model_pull(_MLX_REF)
    assert (result["format"], result["engine"]) == ("mlx", "mlx")


@pytest.mark.parametrize(
    ("fmt", "repo"),
    [(fmt, "llama3.2:1b" if fmt is ModelFormat.XDNA else "acme/Model") for fmt in ModelFormat],
)
def test_engine_matches_the_format_picker(fmt, repo):
    """The real engine rule, not the fixed one: the label names what the picker names."""
    with patch("lilbee.app.engine_service.engine_for_format", _REAL_ENGINE_FOR_FORMAT):
        [picked] = engine_service.format_engines(repo, [fmt])
        target = download_target(ModelRef(repo, "", fmt).canonical)
    assert (target.format, target.engine) == (fmt, picked.engine)


def test_format_without_an_engine_has_no_engine_part():
    with patch("lilbee.app.download_label.format_engine", return_value=(None, None)):
        target = download_target(_MLX_REF)
    assert target.label("Qwen3 8B") == "Qwen3 8B · MLX"
    assert target.wire_fields() == {"format": "mlx", "engine": None}


def test_saved_engine_wins_over_the_picker(monkeypatch):
    monkeypatch.setattr(cfg, "engine_choices", json.dumps({_MLX_REF: "vllm"}))
    assert download_target(_MLX_REF).label("Qwen3 8B") == "Qwen3 8B · MLX · vllm"
    assert download_target(_GGUF_REF).engine == "llama.cpp"


def test_bare_repo_takes_the_engine_saved_for_its_installed_file(monkeypatch):
    installed = install_fake_model("acme/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf", "chat")
    monkeypatch.setattr(cfg, "engine_choices", json.dumps({installed: "ik_llama"}))
    assert download_target("acme/Qwen3-8B-GGUF").engine == "ik_llama"
    assert download_target("acme/Other-GGUF").engine == "llama.cpp"


def test_engine_saved_for_the_bare_repo_wins_over_the_installed_file(monkeypatch):
    installed = install_fake_model("acme/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf", "chat")
    choices = {"acme/Qwen3-8B-GGUF": "vllm", installed: "ik_llama"}
    monkeypatch.setattr(cfg, "engine_choices", json.dumps(choices))
    assert download_target("acme/Qwen3-8B-GGUF").engine == "vllm"


def test_surfaces_with_and_without_a_task_name_one_engine_for_a_reranker():
    model = replace(
        _model(ModelFormat.SAFETENSORS, "acme/bge-reranker", "model.safetensors"),
        task=ModelTask.RERANK,
    )
    with patch("lilbee.app.engine_service.engine_for_format", _REAL_ENGINE_FOR_FORMAT):
        with_task = download_label(model)
        without_task = download_target(model.pull_ref).label(model.display_name)
    assert with_task == without_task
    assert with_task.endswith(" · safetensors · tei")


def test_installed_task_gives_the_role_when_the_name_gives_none():
    installed = install_fake_model("acme/plain-GGUF", "plain-Q4_K_M.gguf", "embedding")
    with patch("lilbee.app.download_label.format_engine", return_value=(None, None)) as engine:
        download_target(installed)
    assert engine.call_args.args[2] is WorkerRole.EMBED


class _Host(LilbeeAppHost):
    pass


@pytest.mark.parametrize(
    ("ref", "found"),
    [
        ("acme/Qwen3-8B", True),
        (_MLX_REF, True),
        (_GGUF_REF, False),
        ("acme/Other-8B", False),
        # A repo whose name starts the name of the repo that downloads.
        ("acme/Qwen3", False),
        ("acme/Qwen3-8B#nope", False),
    ],
)
async def test_ref_matches_only_its_own_format(ref, found):
    app = _Host()
    async with app.run_test():
        controller = TaskBarController(app)
        controller.queue.enqueue(
            lambda: None,
            "Qwen3 8B · MLX · mlx",
            TaskType.DOWNLOAD.value,
            dedupe_key=f"{_MLX_REF}::model.safetensors",
        )
        assert (controller.downloading_label_for(ref) is not None) is found


@pytest.mark.parametrize("first", [ModelFormat.GGUF, ModelFormat.MLX])
async def test_ref_finds_its_own_format_among_two_downloads(first):
    keys = {
        ModelFormat.GGUF: "acme/Qwen3-8B::Qwen3-8B-Q4_K_M.gguf",
        ModelFormat.MLX: f"{_MLX_REF}::model.safetensors",
    }
    app = _Host()
    async with app.run_test():
        controller = TaskBarController(app)
        for fmt in sorted(keys, key=lambda f: f is not first):
            controller.queue.enqueue(
                lambda: None, fmt.value, TaskType.DOWNLOAD.value, dedupe_key=keys[fmt]
            )
        assert controller.downloading_label_for(_MLX_REF) == ModelFormat.MLX.value
        assert controller.downloading_label_for(_GGUF_REF) == ModelFormat.GGUF.value


async def test_toasts_name_format_and_engine():
    app = _CatalogApp()
    async with app.run_test() as pilot:
        assert await wait_until(pilot, lambda: isinstance(app.screen, CatalogScreen))
        screen = app.screen
        model = _gguf_model()
        with _blocked_download(), patch.object(screen, "notify") as notify:
            screen._enqueue_download(model)
            assert screen._is_pending(model)
    queued, pending = [c.args[0] for c in notify.call_args_list]
    assert queued == "Queued download: Qwen3 8B · GGUF · llama.cpp"
    assert pending.startswith("Qwen3 8B · GGUF · llama.cpp is already downloading")


async def test_toast_after_the_compatibility_confirm_names_format_and_engine():
    app = _CatalogApp()
    async with app.run_test() as pilot:
        assert await wait_until(pilot, lambda: isinstance(app.screen, CatalogScreen))
        screen = app.screen
        model = replace(_gguf_model(), compat=ModelCompat.UNSUPPORTED)
        with _blocked_download(), patch.object(screen, "notify") as notify:
            screen._enqueue_download(model)
            await pilot.pause()
            await pilot.press("y")
            await pilot.pause()
    [queued] = [c.args[0] for c in notify.call_args_list]
    assert queued == "Queued download: Qwen3 8B · GGUF · llama.cpp"


def test_library_row_without_an_engine_gets_formats_only():
    row = catalog_to_row(_gguf_model(), installed=True)
    row.engine = None
    shown = with_installed_formats(row, [_GGUF_REF, "acme/Qwen3-8B"])
    assert (shown.formats, shown.engine) == (("GGUF",), None)


def test_library_row_of_a_remote_model_is_unchanged():
    row = catalog_to_row(_gguf_model(), installed=True)
    row.backend = "ollama"
    assert with_installed_formats(row, [_GGUF_REF]) is row


def test_library_row_with_no_installed_file_is_unchanged():
    row = catalog_to_row(_gguf_model(), installed=True)
    assert with_installed_formats(row, ["acme/Qwen3-8B"]) is row


def test_library_row_takes_the_engine_of_the_installed_file():
    row = catalog_to_row(_gguf_model(), installed=True)
    shown = with_installed_formats(row, [_MLX_REF, "acme/Qwen3-8B"])
    assert (shown.formats, shown.engine, shown.engine_tag) == (("MLX",), "mlx", EngineTag.DEFAULT)


def test_library_row_shows_the_file_of_the_listed_format():
    # The MLX ref sorts first, so only the listed format can select the GGUF file.
    row = catalog_to_row(_gguf_model(), installed=True)
    shown = with_installed_formats(row, [_MLX_REF, _GGUF_REF])
    assert (shown.formats, shown.engine) == (("GGUF", "MLX"), "llama.cpp")


def test_library_row_marks_a_saved_engine_as_not_automatic(monkeypatch):
    monkeypatch.setattr(cfg, "engine_choices", json.dumps({_GGUF_REF: "ik_llama"}))
    row = catalog_to_row(_gguf_model(), installed=True)
    shown = with_installed_formats(row, [_GGUF_REF])
    assert (shown.engine, shown.engine_tag) == ("ik_llama", None)


def test_a_role_that_no_engine_serves_names_no_engine():
    # Only Lemonade loads XDNA, and it does not serve rerank.
    lemonade = SimpleNamespace(name=EngineName.LEMONADE)
    model = replace(_model(ModelFormat.XDNA, "rank:8b", "model.xclbin"), task=ModelTask.RERANK)
    # A nested patch: monkeypatch would undo after the fixture's patch and leave it in place.
    with patch("lilbee.app.engine_service.engine_for_format", return_value=lemonade):
        assert download_label(model).endswith(" · XDNA")
        row = catalog_to_row(model, installed=True)
        shown = with_installed_formats(row, [model.pull_ref])
    assert (shown.formats, shown.engine) == (("XDNA",), "")


def test_engine_reads_of_the_caller_reach_the_engine_lookup():
    reads = engine_service.read_engines()
    row = catalog_to_row(_gguf_model(), installed=True)
    with patch(
        "lilbee.app.download_label.format_engine", return_value=("llama.cpp", None)
    ) as engine:
        download_target(_GGUF_REF, reads=reads)
        with_installed_formats(row, [_GGUF_REF], reads)
    assert [call.args[1] is reads for call in engine.call_args_list] == [True, True]


def test_library_row_with_no_catalog_model_takes_the_first_installed_file():
    row = replace(catalog_to_row(_gguf_model(), installed=True), catalog_model=None)
    shown = with_installed_formats(row, [_MLX_REF, _GGUF_REF])
    assert (shown.formats, shown.engine) == (("GGUF", "MLX"), "mlx")


def test_bare_repo_takes_the_role_of_its_installed_file():
    install_fake_model("acme/plain-GGUF", "plain-Q4_K_M.gguf", "embedding")
    with patch("lilbee.app.download_label.format_engine", return_value=(None, None)) as engine:
        download_target("acme/plain-GGUF")
    assert engine.call_args.args[2] is WorkerRole.EMBED


def test_only_a_gguf_repo_with_no_file_reads_the_installed_models():
    row = catalog_to_row(_gguf_model(), installed=True)
    with patch.object(ModelRegistry, "list_installed", return_value=[]) as scan:
        download_target(_MLX_REF)
        with_installed_formats(row, [_MLX_REF, _GGUF_REF])
        assert scan.call_count == 0
        download_target("acme/Qwen3-8B")
    assert scan.call_count == 1


@pytest.mark.parametrize("view", ["grid", "list"])
async def test_library_row_shows_both_installed_formats(monkeypatch, view):
    manager = MagicMock()
    manager.list_native_identities.return_value = [_GGUF_REF, _MLX_REF, "acme/Qwen3-8B"]
    listing = CatalogResult(total=1, limit=1, offset=0, models=[_gguf_model()])
    monkeypatch.setattr(f"{_CATALOG}.get_catalog", lambda **_kw: listing)
    monkeypatch.setattr(f"{_CATALOG}.get_families", lambda **_kw: [])
    monkeypatch.setattr(f"{_CATALOG}.classify_all_remote_models", lambda: [])
    monkeypatch.setattr("lilbee.modelhub.model_manager.discover_api_model_groups", lambda: [])
    reads_passed = []

    def spy(row, identities, reads=None):
        reads_passed.append(reads)
        return with_installed_formats(row, identities, reads)

    monkeypatch.setattr(f"{_CATALOG}.with_installed_formats", spy)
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
                grids, _headings = _shown_sections(screen._grid_for_tab(TAB_LIBRARY))
                [row] = [r for g in grids for r in g.rows]
                lines = _local_card_lines(row, selected=False, body_width=40)
                text = "\n".join(line.plain for line in lines if line is not None)
            else:
                ml = screen.query_one(f"#list-{TAB_LIBRARY}", ModelList)
                rows = [ml.row_at(o.id) for o in ml.options if o.id is not None]
                [row] = [r for r in rows if r is not None]
                text = _render_row(row).plain
            assert "GGUF, MLX" in text, text
            assert reads_passed and None not in reads_passed
    finally:
        set_services(None)


def test_a_catalog_row_with_no_installed_file_shows_the_default_engine():
    row = catalog_to_row(_gguf_model(), installed=False)
    assert "llama.cpp  (default)" in _render_row(row).plain
