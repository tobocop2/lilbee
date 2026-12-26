"""A pick of a model saves the engine it needs, and installs that engine first when asked."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from lilbee.app import engine_choice, engine_service
from lilbee.app import settings as appset
from lilbee.catalog import runnable
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.query import build_adhoc_entry
from lilbee.catalog.types import DeclaredArch, ModelFormat, ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.format_rows import format_rows
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_utils import catalog_to_row
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.cli.tui.task_queue import TaskStatus
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.cli.tui.widgets.model_pick import apply_model_pick
from lilbee.core import settings as persistent_settings
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting
from lilbee.providers import engine_params, folder_embed_width
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.host_caps import collect
from lilbee.providers.roles import WorkerRole
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests._toasts import posted_toasts

EMBEDDER = "org/embedder#safetensors"
GGUF = "org/Model-GGUF/m-Q4_K_M.gguf"
LINUX = collect(
    system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"], "brand_raw": "Xeon"}, nvidia=None
)
_SIZE = 1_000_000


@pytest.fixture
def engines(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> set[EngineName]:
    """A Linux host with llama.cpp; a test adds engines to the returned set."""
    installed = {EngineName.LLAMA}
    monkeypatch.setattr(runnable, "session_host", lambda: LINUX)
    for module in (engine_choice, engine_service):
        monkeypatch.setattr(
            module,
            "installed_engines",
            lambda: {name: ADAPTERS[name].formats for name in installed},
        )
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(cfg, "preferred_engine", EngineSetting.AUTO)
    monkeypatch.setattr(cfg, "engine_choices", None)
    monkeypatch.setattr(cfg, "embedding_model", "")
    return installed


def _saved() -> dict[str, str]:
    return json.loads(cfg.engine_choices or "{}")


def test_a_pick_saves_the_only_engine_that_runs_the_model(engines: set[EngineName]) -> None:
    engines.add(EngineName.TEI)
    appset.apply_settings_update({"embedding_model": EMBEDDER})
    assert cfg.embedding_model == EMBEDDER
    assert _saved() == {EMBEDDER: "tei"}
    stored = persistent_settings.load(cfg.data_root)
    assert json.loads(stored["engine_choices"]) == {EMBEDDER: "tei"}


@pytest.mark.parametrize(
    ("on_disk", "expected"),
    [
        ({"org/other#safetensors": "tei"}, {"org/other#safetensors": "tei", EMBEDDER: "tei"}),
        ({EMBEDDER: "mistral.rs"}, {EMBEDDER: "mistral.rs"}),
    ],
)
def test_a_pick_keeps_a_choice_another_process_stored(
    engines: set[EngineName], on_disk: dict[str, str], expected: dict[str, str]
) -> None:
    engines.add(EngineName.TEI)
    persistent_settings.update_values(cfg.data_root, {"engine_choices": json.dumps(on_disk)})
    appset.apply_settings_update({"embedding_model": EMBEDDER})
    assert _saved() == expected
    stored = persistent_settings.load(cfg.data_root)
    assert json.loads(stored["engine_choices"]) == expected


def test_a_pick_keeps_a_choice_the_user_made_before(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.add(EngineName.TEI)
    monkeypatch.setattr(cfg, "engine_choices", json.dumps({EMBEDDER: "mistral"}))
    appset.apply_settings_update({"embedding_model": EMBEDDER})
    assert _saved() == {EMBEDDER: "mistral"}


def test_a_choice_of_a_missing_engine_is_neither_replaced_nor_installed_over(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.add(EngineName.TEI)
    monkeypatch.setattr(cfg, "engine_choices", json.dumps({EMBEDDER: "mistral.rs"}))
    engine_service.save_pick(EMBEDDER, WorkerRole.EMBED)
    assert _saved() == {EMBEDDER: "mistral.rs"}
    engines.discard(EngineName.TEI)
    assert engine_service.engine_to_install(EMBEDDER, WorkerRole.EMBED) is None


_BERT = DeclaredArch(ModelFormat.SAFETENSORS, model_type="bert", classes=("BertModel",))


def test_a_pick_saves_no_engine_that_does_not_list_the_architecture(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine_choice, "_installed_arch", lambda _config, _ref: _BERT)
    engines.add(EngineName.MISTRAL)
    engine_service.save_pick(EMBEDDER, WorkerRole.EMBED)
    assert _saved() == {}
    offered = engine_service.engine_to_install(EMBEDDER, WorkerRole.EMBED)
    assert offered is not None and offered.name == str(EngineName.TEI)


def test_the_engine_offered_for_a_catalog_row_lists_its_architecture(
    engines: set[EngineName],
) -> None:
    unknown = engine_service.engine_to_install(EMBEDDER, WorkerRole.EMBED)
    offered = engine_service.engine_to_install(EMBEDDER, WorkerRole.EMBED, _BERT)
    assert unknown is not None and unknown.name == str(EngineName.MISTRAL)
    assert offered is not None and offered.name == str(EngineName.TEI)


def _bert_row() -> CatalogModel:
    return replace(_bare_row(), model_type=_BERT.model_type, classes=_BERT.classes)


def _bare_row() -> CatalogModel:
    repo = EMBEDDER.partition("#")[0]
    return build_adhoc_entry(repo, task=ModelTask.EMBEDDING, fmt=ModelFormat.SAFETENSORS)


def test_the_format_picker_and_the_catalog_name_an_engine_that_lists_the_row(
    engines: set[EngineName],
) -> None:
    rows = format_rows(_bert_row(), None, MagicMock())
    missing = [row.missing.name for row in rows if row.missing is not None]
    assert missing == [str(EngineName.TEI)]
    assert catalog_to_row(_bert_row(), False).engine == str(EngineName.TEI)


def test_a_catalog_row_that_states_no_architecture_is_read_from_the_hub(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    hub = {"model_type": "bert", "architectures": ["BertModel"]}
    monkeypatch.setattr(engine_service, "read_model_config", lambda repo: asked.append(repo) or hub)
    bare = _bare_row()
    assert engine_service.pull_declared(bare) == _BERT
    assert engine_service.pull_declared(_bert_row()) == _BERT
    assert asked == [bare.hf_repo]
    missing = [row.missing.name for row in format_rows(bare, None, MagicMock()) if row.missing]
    assert missing == [str(EngineName.TEI)]


def test_a_catalog_pick_saves_an_engine_that_lists_what_the_hub_states(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = {"model_type": "bert", "architectures": ["BertModel"]}
    monkeypatch.setattr(engine_service, "read_model_config", lambda _repo: hub)
    engines.update({EngineName.MISTRAL, EngineName.TEI})
    bare = _bare_row()
    screen = CatalogScreen()
    screen._offer_or_save_engine(MagicMock(), bare, WorkerRole.EMBED)
    assert _saved() == {EMBEDDER: str(EngineName.TEI)}


def test_an_embedding_row_counts_only_what_an_engine_lists_for_embedding(
    engines: set[EngineName],
) -> None:
    # mistral.rs lists this class for chat and not for embedding.
    row = replace(_bert_row(), classes=("MistralForCausalLM",))
    missing = [r.missing.name for r in format_rows(row, None, MagicMock()) if r.missing]
    assert missing == [str(EngineName.TEI)]


def test_the_width_of_a_new_embedder_is_read_with_the_config_that_takes_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[object] = []
    monkeypatch.setattr(engine_params, "resolve_model_path", lambda _ref, _registry=None: tmp_path)
    monkeypatch.setattr(
        appset, "_concatenates_pooling", lambda _ref, config: seen.append(config) or False
    )
    monkeypatch.setattr(folder_embed_width, "folder_embedding_width", lambda _path, **_kw: 16)
    draft = cfg.model_copy(update={"embedding_model": EMBEDDER})
    appset.reconcile_embedding_dim(config=draft)
    assert seen == [draft]
    assert draft.embedding_dim == 16


def test_a_model_that_a_default_engine_runs_saves_nothing(engines: set[EngineName]) -> None:
    appset.apply_settings_update({"chat_model": GGUF})
    assert cfg.engine_choices is None


def test_a_pick_with_no_installed_engine_saves_nothing(engines: set[EngineName]) -> None:
    appset.apply_settings_update({"embedding_model": EMBEDDER})
    assert cfg.engine_choices is None


def test_a_refused_config_write_puts_the_choice_back(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.add(EngineName.TEI)

    def _refuse(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("read only")

    monkeypatch.setattr(persistent_settings, "update_values", _refuse)
    with pytest.raises(OSError, match="read only"):
        appset.apply_settings_update({"embedding_model": EMBEDDER})
    assert (cfg.embedding_model, cfg.engine_choices) == ("", None)


@pytest.mark.parametrize("ref", ["", "openai/text-embedding-3-small"])
def test_no_engine_is_saved_for_a_model_that_is_not_local(
    engines: set[EngineName], ref: str
) -> None:
    engines.add(EngineName.TEI)
    assert engine_choice.engine_a_pick_saves(cfg, ref, WorkerRole.EMBED) is None


def test_unreadable_choices_are_left_alone(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.add(EngineName.TEI)
    monkeypatch.setattr(cfg, "engine_choices", "not json")
    assert engine_choice.engine_a_pick_saves(cfg, EMBEDDER, WorkerRole.EMBED) is None


def _offer_tei_for_download(
    monkeypatch: pytest.MonkeyPatch, engines: set[EngineName], fails: bool = False
) -> None:
    option = engine_service.EngineOption("tei", installed=False, download_bytes=_SIZE)

    def _format_engine(*_args: Any, **_kwargs: Any) -> tuple[str, engine_service.EngineOption]:
        return "tei", None if EngineName.TEI in engines else option

    def _install(name: str, **_kwargs: Any) -> None:
        if fails:
            raise engine_service.EngineRefusedError("The download failed.")
        engines.add(EngineName(name))

    monkeypatch.setattr(engine_service, "format_engine", _format_engine)
    monkeypatch.setattr(engine_service, "install", _install)


async def _pick_the_embedder(app: LilbeeAppHost, pilot: Any) -> None:
    await pilot.pause()
    apply_model_pick(app, key="embedding_model", ref=EMBEDDER, on_done=lambda: None)
    assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))


async def test_a_pick_downloads_the_missing_engine_then_saves_it(
    monkeypatch: pytest.MonkeyPatch, engines: set[EngineName]
) -> None:
    _offer_tei_for_download(monkeypatch, engines)
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await _pick_the_embedder(app, pilot)
        assert cfg.embedding_model == ""
        await pilot.press("y")
        assert await wait_until(pilot, lambda: cfg.embedding_model == EMBEDDER)
        assert _saved() == {EMBEDDER: "tei"}


async def test_a_failed_engine_download_chooses_nothing_and_says_what_to_do(
    monkeypatch: pytest.MonkeyPatch, engines: set[EngineName]
) -> None:
    _offer_tei_for_download(monkeypatch, engines, fails=True)
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await _pick_the_embedder(app, pilot)
        await pilot.press("y")
        assert await wait_until(
            pilot,
            lambda: [t.status for t in app.task_bar.queue.history] == [TaskStatus.FAILED],
        )
        assert msg.ENGINE_PICK_NOT_SAVED in app.task_bar.queue.history[0].detail
        assert (cfg.embedding_model, cfg.engine_choices) == ("", None)


def test_save_pick_stores_the_engine_the_model_needs(engines: set[EngineName]) -> None:
    engines.add(EngineName.TEI)
    engine_service.save_pick(EMBEDDER, WorkerRole.EMBED)
    assert _saved() == {EMBEDDER: "tei"}


async def test_the_model_command_asks_for_the_engine_before_it_sets_the_model(
    monkeypatch: pytest.MonkeyPatch, engines: set[EngineName]
) -> None:
    _offer_tei_for_download(monkeypatch, engines)
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = ChatScreen()
        await app.push_screen(screen)
        await pilot.pause()
        before = cfg.chat_model
        screen._cmd_model(EMBEDDER)
        assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
        await pilot.press("n")
        assert cfg.chat_model == before


async def test_a_catalog_save_that_is_refused_is_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _refuse(*_args: Any) -> None:
        raise engine_service.EngineRefusedError("No.")

    monkeypatch.setattr(engine_service, "engine_to_install", lambda *_a: None)
    monkeypatch.setattr(engine_service, "save_pick", _refuse)
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await app.push_screen(screen)
        await pilot.pause()
        model = build_adhoc_entry(EMBEDDER, task=ModelTask.EMBEDDING)
        offered = await asyncio.to_thread(
            screen._offer_or_save_engine, app, model, WorkerRole.EMBED
        )
        assert offered is False
        assert await wait_until(pilot, lambda: any(t.message == "No." for t in posted_toasts()))
