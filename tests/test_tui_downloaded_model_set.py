"""A downloaded model can be set from the chat bar and the catalog without a restart."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import pytest
from textual.pilot import Pilot

from conftest import install_fake_model
from lilbee.app.services import get_services
from lilbee.catalog import CatalogModel
from lilbee.catalog.types import ModelSource, ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.model_picker import ModelPickerModal
from lilbee.cli.tui.widgets.model_bar import ModelPickerButton
from lilbee.core.config import cfg
from lilbee.modelhub.registry import ModelRegistry, RemovedModel
from lilbee.providers.fleet.engines.choice import NoEngineError
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import await_chat, ready_services, settle_workers
from tests._profile_fixtures import isolated_cfg  # noqa: F401 -- autouse fixture

pytestmark = pytest.mark.real_model_classify

_REPO = "acme/Second-GGUF"
_FILE = "second-Q4_K_M.gguf"
_REF = f"{_REPO}/{_FILE}"
_WAIT_S = 20.0
_MODEL = CatalogModel(
    hf_repo=_REPO,
    gguf_filename=_FILE,
    size_gb=0.1,
    min_ram_gb=1.0,
    description="",
    featured=False,
    downloads=0,
    task="chat",
)


def _installed() -> list:
    return ModelRegistry(cfg.models_dir).list_installed()


@contextmanager
def _download(gate: threading.Event | None = None) -> Iterator[None]:
    """A download that installs the fake model once *gate* is set."""

    def _target(_reporter: object, _model: CatalogModel, **_: object) -> None:
        if gate is not None:
            assert gate.wait(timeout=30)
        install_fake_model(_REPO, _FILE, "chat")

    with patch("lilbee.cli.tui.widgets.task_bar_controller._download_target", _target):
        yield


async def _bar_options(app: LilbeeApp, pilot: Pilot) -> ModelPickerModal:
    """Open the chat picker of the model bar by its own key."""
    # A pause delivers a pending models-changed event, which starts the bar's rescan.
    await pilot.pause()
    await settle_workers(pilot)
    app.screen.query_one("#model-pick-chat", ModelPickerButton).focus()
    await pilot.press("enter")
    assert await wait_until(
        pilot, lambda: isinstance(app.screen, ModelPickerModal), timeout=_WAIT_S
    )
    modal = app.screen
    assert isinstance(modal, ModelPickerModal)
    return modal


def _refs(modal: ModelPickerModal) -> list[str]:
    return [option.ref for option in modal._options.options]


async def test_the_chat_picker_lists_a_model_downloaded_on_another_screen() -> None:
    cfg.chat_model = install_fake_model("acme/First-GGUF", "first-Q4_K_M.gguf", "chat")
    with ready_services(), _download():
        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            app.switch_view("Settings")
            await pilot.pause()
            app.task_bar.start_download(_MODEL)
            assert await wait_until(
                pilot, lambda: app.task_bar.pending_download(_MODEL) is None, timeout=_WAIT_S
            )
            app.switch_view("Chat")
            await pilot.pause()
            assert _REF in _refs(await _bar_options(app, pilot))


async def test_a_closed_catalog_still_fills_the_empty_role() -> None:
    cfg.chat_model = ""
    gate = threading.Event()
    with ready_services(), _download(gate):
        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            catalog = CatalogScreen()
            await app.push_screen(catalog)
            catalog._enqueue_download(_MODEL)
            await pilot.press("q")
            assert await wait_until(pilot, lambda: not catalog.is_attached, timeout=_WAIT_S)
            gate.set()
            assert await wait_until(
                pilot, lambda: cfg.chat_model == _MODEL.pull_ref, timeout=_WAIT_S
            )


async def test_an_open_catalog_marks_a_finished_download_installed() -> None:
    cfg.chat_model = ""
    with ready_services(), _download():
        manager = get_services().model_manager
        manager.list_native_identities.side_effect = lambda: [m.ref for m in _installed()]
        manager.installed_entries.return_value = []
        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            catalog = CatalogScreen()
            await app.push_screen(catalog)
            await pilot.pause()
            app.task_bar.start_download(_MODEL)
            assert await wait_until(
                pilot, lambda: _REF in catalog._installed_names, timeout=_WAIT_S
            )


@pytest.mark.parametrize(
    ("task", "field"),
    [
        ("chat", "chat_model"),
        ("embedding", "embedding_model"),
        ("vision", "vision_model"),
        ("rerank", "reranker_model"),
    ],
)
async def test_the_catalog_sets_an_installed_model(task: str, field: str) -> None:
    setattr(cfg, field, install_fake_model("acme/First-GGUF", "first-Q4_K_M.gguf", task))
    install_fake_model(_REPO, _FILE, task)
    plan = patch("lilbee.cli.tui.screens.catalog.plan_pull")
    empty_index = patch("lilbee.cli.tui.widgets.model_pick.index_has_chunks", return_value=False)
    with ready_services(), empty_index, plan as plan_pull:
        plan_pull.return_value.files = [_FILE]
        plan_pull.return_value.missing = []
        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            catalog = CatalogScreen()
            await app.push_screen(catalog)
            await pilot.pause()
            with patch.object(app, "notify", wraps=app.notify) as notify:
                catalog._install_model(replace(_MODEL, task=ModelTask(task)))
                used = msg.CATALOG_USING_INSTALLED.format(name=_MODEL.display_name)
                assert await wait_until(
                    pilot,
                    lambda: any(call.args[0] == used for call in notify.call_args_list),
                    timeout=_WAIT_S,
                )
            assert getattr(cfg, field) == _MODEL.pull_ref


async def test_a_model_deleted_in_a_closed_catalog_leaves_the_chat_picker() -> None:
    cfg.chat_model = install_fake_model("acme/First-GGUF", "first-Q4_K_M.gguf", "chat")
    install_fake_model(_REPO, _FILE, "chat")
    gate = threading.Event()
    announced: list[None] = []

    def _remove(_ref: str, source: ModelSource | None = None) -> RemovedModel | None:
        assert gate.wait(timeout=30)
        return ModelRegistry(cfg.models_dir).remove(_REF)

    with ready_services():
        get_services().model_manager.remove.side_effect = _remove
        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await settle_workers(pilot)
            app.models_changed_signal.subscribe(app.screen, announced.append, immediate=True)
            catalog = CatalogScreen()
            await app.push_screen(catalog)
            await pilot.pause()
            catalog._run_delete(_REF)
            await pilot.press("q")
            assert await wait_until(pilot, lambda: not catalog.is_attached, timeout=_WAIT_S)
            gate.set()
            assert await wait_until(pilot, lambda: bool(announced), timeout=_WAIT_S)
            assert _REF not in _refs(await _bar_options(app, pilot))


async def test_a_model_removed_by_the_chat_command_leaves_the_chat_picker() -> None:
    cfg.chat_model = install_fake_model("acme/First-GGUF", "first-Q4_K_M.gguf", "chat")
    install_fake_model(_REPO, _FILE, "chat")
    with ready_services():
        get_services().model_manager.remove.side_effect = lambda _ref, source=None: ModelRegistry(
            cfg.models_dir
        ).remove(_REF)
        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await settle_workers(pilot)
            app.screen._handle_slash(f"/remove {_REF}")
            await settle_workers(pilot)
            assert _REF not in _refs(await _bar_options(app, pilot))


async def test_a_model_no_engine_loads_is_listed_with_the_reason() -> None:
    cfg.chat_model = ""
    install_fake_model(_REPO, _FILE, "chat")
    nothing_loads = patch(
        "lilbee.providers.fleet.engines.choice.installed_engines", return_value={}
    )
    no_engine = patch(
        "lilbee.cli.tui.screens.model_picker.engine_for_ref",
        side_effect=NoEngineError("none"),
    )
    with ready_services(), nothing_loads, no_engine:
        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            modal = await _bar_options(app, pilot)
            assert _REF in _refs(modal)
            assert modal._options.engines[_REF] == ("", False)
