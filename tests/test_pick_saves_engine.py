"""A pick of a model saves the engine it needs, and installs that engine first when asked."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from conftest import make_hf_client
from lilbee.app import engine_choice, engine_service
from lilbee.app import models as appmodels
from lilbee.app import settings as appset
from lilbee.catalog import runnable
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.query import build_adhoc_entry
from lilbee.catalog.types import DeclaredArch, ModelFormat, ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.commands import LilbeeCommandProvider
from lilbee.cli.tui.format_rows import format_rows
from lilbee.cli.tui.screens import catalog as catalog_screen
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_utils import catalog_to_row
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.cli.tui.task_queue import TaskStatus
from lilbee.cli.tui.widgets import model_pick
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.cli.tui.widgets.model_pick import apply_model_pick, offer_missing_engine
from lilbee.core import settings as persistent_settings
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting, SettingCaller
from lilbee.modelhub.model_manager.core import ModelManager
from lilbee.providers import engine_params, folder_embed_width
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.host_caps import collect
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from lilbee.server.routes.models import models_pull_route
from tests._async_wait import wait_until
from tests._kept_fits import nothing_kept
from tests._lilbee_app_test_host import LilbeeAppHost
from tests._litestar_test_client import create_test_client
from tests._toasts import posted_toasts

EMBEDDER = "org/embedder#safetensors"
GGUF = "org/Model-GGUF/m-Q4_K_M.gguf"
CHATTER = "org/chatter#safetensors"
RERANKER = "org/reranker#safetensors"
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


def _on_disk() -> dict[str, str]:
    held = persistent_settings.load(cfg.data_root).get("engine_choices")
    return json.loads(held or "{}")


def _store_choices(monkeypatch: pytest.MonkeyPatch, choices: dict[str, str]) -> None:
    """Choices the user stored: in config.toml and loaded."""
    text = json.dumps(choices)
    persistent_settings.update_values(cfg.data_root, {"engine_choices": text})
    monkeypatch.setattr(cfg, "engine_choices", text)


def test_a_pick_saves_the_only_engine_that_runs_the_model(engines: set[EngineName]) -> None:
    engines.add(EngineName.TEI)
    appset.apply_settings_update({"embedding_model": EMBEDDER}, caller=SettingCaller.HOST)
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
    appset.apply_settings_update({"embedding_model": EMBEDDER}, caller=SettingCaller.HOST)
    assert _saved() == expected
    stored = persistent_settings.load(cfg.data_root)
    assert json.loads(stored["engine_choices"]) == expected


def test_a_pick_keeps_a_choice_the_user_made_before(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.add(EngineName.TEI)
    _store_choices(monkeypatch, {EMBEDDER: "mistral"})
    appset.apply_settings_update({"embedding_model": EMBEDDER}, caller=SettingCaller.HOST)
    assert _saved() == {EMBEDDER: "mistral"}
    assert _on_disk() == {EMBEDDER: "mistral"}


def test_a_choice_of_a_missing_engine_is_never_replaced_and_is_offered(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.add(EngineName.TEI)
    _store_choices(monkeypatch, {EMBEDDER: "mistral.rs"})
    engine_service.save_pick(EMBEDDER, WorkerRole.EMBED)
    assert _saved() == {EMBEDDER: "mistral.rs"}
    assert _on_disk() == {EMBEDDER: "mistral.rs"}
    engines.discard(EngineName.TEI)
    offered = engine_service.engine_to_install(EMBEDDER, WorkerRole.EMBED)
    assert offered is not None and offered.name == "mistral.rs"
    assert _saved() == {EMBEDDER: "mistral.rs"}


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
    rows = format_rows(_bert_row(), nothing_kept())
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
    missing = [row.missing.name for row in format_rows(bare, nothing_kept()) if row.missing]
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


@pytest.mark.parametrize(("saved", "asked"), [("tei", ["tei"]), ("mistral.rs", [])])
def test_a_catalog_download_offers_a_removed_saved_engine_only_if_it_lists_the_row(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch, saved: str, asked: list[str]
) -> None:
    _store_choices(monkeypatch, {EMBEDDER: saved})
    offered: list[str] = []
    monkeypatch.setattr(
        catalog_screen,
        "call_from_thread",
        lambda _app, _fn, _node, option, *_args: offered.append(option.name),
    )
    stopped = CatalogScreen()._offer_or_save_engine(MagicMock(), _bert_row(), WorkerRole.EMBED)
    assert offered == asked
    assert stopped is bool(asked)
    assert _saved() == {EMBEDDER: saved}


def test_an_embedding_row_counts_only_what_an_engine_lists_for_embedding(
    engines: set[EngineName],
) -> None:
    # mistral.rs lists this class for chat and not for embedding.
    row = replace(_bert_row(), classes=("MistralForCausalLM",))
    missing = [r.missing.name for r in format_rows(row, nothing_kept()) if r.missing]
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
    appset.apply_settings_update({"chat_model": GGUF}, caller=SettingCaller.HOST)
    assert cfg.engine_choices is None


def test_a_pick_with_no_installed_engine_saves_nothing(engines: set[EngineName]) -> None:
    appset.apply_settings_update({"embedding_model": EMBEDDER}, caller=SettingCaller.HOST)
    assert cfg.engine_choices is None


def test_a_refused_config_write_puts_the_choice_back(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.add(EngineName.TEI)

    def _refuse(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("read only")

    monkeypatch.setattr(persistent_settings, "update_values", _refuse)
    with pytest.raises(OSError, match="read only"):
        appset.apply_settings_update({"embedding_model": EMBEDDER}, caller=SettingCaller.HOST)
    assert (cfg.embedding_model, cfg.engine_choices) == ("", None)


@pytest.mark.parametrize("ref", ["", "openai/text-embedding-3-small"])
def test_no_engine_is_saved_for_a_model_that_is_not_local(
    engines: set[EngineName], ref: str
) -> None:
    engines.add(EngineName.TEI)
    assert engine_choice.engine_a_pick_saves(cfg, ref, WorkerRole.EMBED) is None


@pytest.mark.parametrize("held", ["not json", 3])
def test_unreadable_choices_are_left_alone(engines: set[EngineName], held: object) -> None:
    engines.add(EngineName.TEI)
    persistent_settings.update_values(cfg.data_root, {"engine_choices": held})
    appset.apply_settings_update({"embedding_model": EMBEDDER}, caller=SettingCaller.HOST)
    assert persistent_settings.load(cfg.data_root)["engine_choices"] == held
    assert cfg.embedding_model == EMBEDDER


def _offer_tei_for_download(
    monkeypatch: pytest.MonkeyPatch,
    engines: set[EngineName],
    fails: bool = False,
    engine: EngineName = EngineName.TEI,
) -> None:
    option = engine_service.EngineOption(str(engine), installed=False, download_bytes=_SIZE)

    def _format_engine(*_args: Any, **_kwargs: Any) -> tuple[str, engine_service.EngineOption]:
        return str(engine), None if engine in engines else option

    def _install(name: str, **_kwargs: Any) -> engine_service.InstalledBuild:
        if fails:
            raise engine_service.EngineRefusedError("The download failed.")
        engines.add(EngineName(name))
        return engine_service.InstalledBuild(name, "1", "cpu")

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


def _refuse_write(*_args: Any, **_kwargs: Any) -> None:
    raise OSError("read only")


async def _pick_in_catalog(
    app: LilbeeAppHost, pilot: Any, monkeypatch: pytest.MonkeyPatch
) -> list[CatalogModel]:
    """Pick the embedder on the catalog screen; return the list that takes its downloads."""
    monkeypatch.setattr(catalog_screen, "_pull_refusal", lambda _model: None)
    monkeypatch.setattr(engine_service, "read_model_config", lambda _repo: None)
    screen = CatalogScreen()
    await app.push_screen(screen)
    await pilot.pause()
    enqueued: list[CatalogModel] = []
    monkeypatch.setattr(screen, "_enqueue_unless_pending", enqueued.append)
    screen._install_format(
        build_adhoc_entry("org/embedder", task=ModelTask.EMBEDDING, fmt=ModelFormat.SAFETENSORS)
    )
    return enqueued


def _toasted(text: str) -> bool:
    return any(text in t.message for t in posted_toasts())


async def test_a_catalog_pick_that_cannot_save_its_engine_downloads_nothing(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.add(EngineName.TEI)
    monkeypatch.setattr(persistent_settings, "mutate_value", _refuse_write)
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        enqueued = await _pick_in_catalog(app, pilot, monkeypatch)
        assert await wait_until(pilot, lambda: _toasted(msg.ENGINE_PICK_NOT_SAVED))
        await app.workers.wait_for_complete()
        assert _toasted("The engine choice was not saved.")
        assert app.return_code is None
        assert enqueued == []


async def test_a_catalog_pick_a_running_server_cannot_apply_is_shown(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.add(EngineName.TEI)
    provider = MagicMock()
    provider.replan_fleet.side_effect = ProviderError("boom")
    monkeypatch.setattr(engine_service, "peek_services", lambda: MagicMock(provider=provider))
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        enqueued = await _pick_in_catalog(app, pilot, monkeypatch)
        # One wait for both: two in a row could reach pytest's own limit.
        await wait_until(
            pilot,
            lambda: len(enqueued) == 1 and _toasted("could not apply it: boom"),
            timeout=30.0,
        )
        toasts = [n.message for n in posted_toasts()]
        assert len(enqueued) == 1, f"the model was not downloaded; toasts: {toasts}"
        assert _toasted("could not apply it: boom"), f"no warning; toasts: {toasts}"
        assert app.return_code is None
        assert _on_disk() == {EMBEDDER: "tei"}


async def test_a_catalog_pick_downloads_after_the_engine_it_asked_for(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    _offer_tei_for_download(monkeypatch, engines)
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        enqueued = await _pick_in_catalog(app, pilot, monkeypatch)
        assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
        await pilot.press("y")
        assert await wait_until(pilot, lambda: len(enqueued) == 1)
        assert _on_disk() == {EMBEDDER: "tei"}


async def test_a_declined_engine_says_the_model_was_not_downloaded(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    _offer_tei_for_download(monkeypatch, engines)
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        enqueued = await _pick_in_catalog(app, pilot, monkeypatch)
        assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
        await pilot.press("n")
        assert await wait_until(pilot, lambda: _toasted(msg.ENGINE_PICK_NOT_DOWNLOADED))
        assert enqueued == []
        assert EngineName.TEI not in engines


async def test_the_model_command_sets_the_model_after_the_engine_download(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    _offer_tei_for_download(monkeypatch, engines, engine=EngineName.MISTRAL)
    monkeypatch.setattr(FleetProvider, "warm_up_pool", lambda *_a, **_k: None)
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = ChatScreen()
        await app.push_screen(screen)
        await pilot.pause()
        screen._cmd_model(CHATTER)
        assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
        await pilot.press("y")
        assert await wait_until(pilot, lambda: cfg.chat_model == CHATTER)
        assert _on_disk() == {CHATTER: "mistral.rs"}


async def test_the_command_palette_asks_for_the_engine_before_it_sets_the_model(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    _offer_tei_for_download(monkeypatch, engines, engine=EngineName.MISTRAL)
    monkeypatch.setattr(cfg, "chat_model", "")
    monkeypatch.setattr(FleetProvider, "warm_up_pool", lambda *_a, **_k: None)
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        provider = LilbeeCommandProvider(app.screen, match_style=None)
        provider._set_model("chat_model", CHATTER)
        assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
        assert cfg.chat_model == ""
        await pilot.press("y")
        assert await wait_until(pilot, lambda: cfg.chat_model == CHATTER)
        assert _on_disk() == {CHATTER: "mistral.rs"}


@pytest.mark.parametrize("way", ["model-command", "palette"])
async def test_a_refused_pick_does_not_claim_the_model_is_set(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch, way: str
) -> None:
    engines.add(EngineName.MISTRAL)
    monkeypatch.setattr(cfg, "chat_model", "")
    monkeypatch.setattr(persistent_settings, "mutate_value", _refuse_write)
    monkeypatch.setattr(FleetProvider, "warm_up_pool", lambda *_a, **_k: None)
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = ChatScreen()
        await app.push_screen(screen)
        await pilot.pause()
        if way == "palette":
            LilbeeCommandProvider(app.screen, match_style=None)._set_model("chat_model", CHATTER)
        else:
            screen._cmd_model(CHATTER)
        assert await wait_until(pilot, lambda: _toasted("read only"))
        await pilot.pause()
        assert not _toasted("chat_model:") and not _toasted(msg.CMD_MODEL_SET.format(name=""))
        assert cfg.chat_model == ""
        assert app.return_code is None


@pytest.mark.parametrize(
    ("key", "ref", "engine"),
    [("reranker_model", RERANKER, "tei"), ("chat_model", CHATTER, "mistral.rs")],
)
def test_a_pick_offers_an_engine_that_serves_its_role(
    engines: set[EngineName],
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    ref: str,
    engine: str,
) -> None:
    offered: list[str] = []
    monkeypatch.setattr(
        model_pick,
        "confirm_and_install",
        lambda _app, option, _then, **_kwargs: offered.append(option.name),
    )
    assert offer_missing_engine(MagicMock(), key, ref, lambda: None)
    assert offered == [engine]


@pytest.mark.parametrize(
    ("role", "ref", "engine"),
    [(WorkerRole.RERANK, RERANKER, "tei"), (WorkerRole.CHAT, CHATTER, "mistral.rs")],
)
def test_a_pick_saves_an_engine_that_serves_its_role(
    engines: set[EngineName], role: WorkerRole, ref: str, engine: str
) -> None:
    engines.update({EngineName.TEI, EngineName.MISTRAL})
    engine_service.save_pick(ref, role)
    assert _on_disk() == {ref: engine}


def test_one_update_of_two_roles_saves_both_engines(engines: set[EngineName]) -> None:
    engines.update({EngineName.TEI, EngineName.MISTRAL})
    appset.apply_settings_update(
        {"reranker_model": RERANKER, "chat_model": CHATTER}, caller=SettingCaller.HOST
    )
    assert _on_disk() == {RERANKER: "tei", CHATTER: "mistral.rs"}
    assert _saved() == _on_disk()


@pytest.mark.parametrize("way", ["catalog", "settings"])
def test_a_choice_another_process_removed_does_not_come_back(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch, way: str
) -> None:
    engines.add(EngineName.TEI)
    removed = {"org/x#safetensors": "tei", EMBEDDER: "tei"}
    monkeypatch.setattr(cfg, "engine_choices", json.dumps(removed))
    if way == "catalog":
        engine_service.save_pick(EMBEDDER, WorkerRole.EMBED)
    else:
        appset.apply_settings_update({"embedding_model": EMBEDDER}, caller=SettingCaller.HOST)
    assert _on_disk() == {EMBEDDER: "tei"}
    assert _saved() == {EMBEDDER: "tei"}


def test_a_catalog_pick_keeps_the_choice_another_process_stored(
    engines: set[EngineName],
) -> None:
    engines.update({EngineName.TEI, EngineName.MISTRAL})
    held = {EMBEDDER: "mistral.rs"}
    persistent_settings.update_values(cfg.data_root, {"engine_choices": json.dumps(held)})
    engine_service.save_pick(EMBEDDER, WorkerRole.EMBED)
    assert _on_disk() == held
    assert _saved() == held


def test_a_choice_stored_while_the_settings_are_written_is_kept(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.add(EngineName.TEI)
    update = persistent_settings.update_values

    def _after_another_writer(data_root: Path, values: dict[str, Any], **kwargs: Any) -> Any:
        other = json.dumps({"org/other#safetensors": "tei"})
        update(data_root, {"engine_choices": other})
        return update(data_root, values, **kwargs)

    monkeypatch.setattr(persistent_settings, "update_values", _after_another_writer)
    appset.apply_settings_update({"embedding_model": EMBEDDER}, caller=SettingCaller.HOST)
    assert _on_disk() == {"org/other#safetensors": "tei", EMBEDDER: "tei"}


def test_a_choice_that_cannot_be_stored_leaves_the_model_unset(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.add(EngineName.TEI)
    monkeypatch.setattr(persistent_settings, "mutate_value", _refuse_write)
    with pytest.raises(OSError, match="read only"):
        appset.apply_settings_update({"embedding_model": EMBEDDER}, caller=SettingCaller.HOST)
    assert (cfg.embedding_model, cfg.engine_choices) == ("", None)
    assert "embedding_model" not in persistent_settings.load(cfg.data_root)


@pytest.mark.parametrize("others", [{}, {"org/other#safetensors": "tei"}])
def test_an_update_that_fails_after_the_write_removes_the_choice(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch, others: dict[str, str]
) -> None:
    engines.add(EngineName.TEI)
    if others:
        stored = {"engine_choices": json.dumps(others)}
        persistent_settings.update_values(cfg.data_root, stored)

    def _fail(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("store")

    monkeypatch.setattr(appset, "_settle", _fail)
    with pytest.raises(RuntimeError, match="store"):
        appset.apply_settings_update({"embedding_model": EMBEDDER}, caller=SettingCaller.HOST)
    assert (cfg.embedding_model, cfg.engine_choices) == ("", None)
    assert _on_disk() == others


def test_the_embedder_and_its_engine_are_live_together(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.add(EngineName.TEI)
    update = persistent_settings.update_values
    live: list[dict[str, str]] = []

    def _record(data_root: Path, values: dict[str, Any], **kwargs: Any) -> Any:
        live.append(_saved())
        return update(data_root, values, **kwargs)

    monkeypatch.setattr(persistent_settings, "update_values", _record)
    appset.apply_settings_update({"embedding_model": EMBEDDER}, caller=SettingCaller.HOST)
    assert live == [{EMBEDDER: "tei"}]


def test_a_stored_choice_is_picked_again_on_a_read_only_config(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.add(EngineName.TEI)
    _store_choices(monkeypatch, {EMBEDDER: "tei"})
    config_file = cfg.data_root / "config.toml"
    config_file.chmod(0o400)
    engine_service.save_pick(EMBEDDER, WorkerRole.EMBED)
    assert _on_disk() == {EMBEDDER: "tei"}


def test_a_pick_that_changes_no_choice_replans_nothing(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch
) -> None:
    engines.add(EngineName.TEI)
    _store_choices(monkeypatch, {EMBEDDER: "tei"})
    services = MagicMock()
    monkeypatch.setattr(engine_service, "peek_services", lambda: services)
    engine_service.save_pick(EMBEDDER, WorkerRole.EMBED)
    services.provider.replan_fleet.assert_not_called()


def test_the_rest_pull_that_saves_an_engine_warns_of_no_missing_engine(
    engines: set[EngineName], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    engines.add(EngineName.TEI)
    hf_client = make_hf_client(cfg)
    manager = ModelManager(tmp_path / "models", cfg, hf_client=hf_client)
    services = SimpleNamespace(model_manager=manager, hf_client=hf_client)
    monkeypatch.setattr("lilbee.app.models.get_services", lambda: services)
    monkeypatch.setattr("lilbee.server.handlers.models.get_services", lambda: services)
    monkeypatch.setattr("lilbee.catalog.download_model", lambda *_a, **_k: None)
    installed = SimpleNamespace(ref=EMBEDDER, task=ModelTask.EMBEDDING)
    monkeypatch.setattr(appmodels, "_installed_model", lambda _ref: installed)
    monkeypatch.setattr(
        "lilbee.server.handlers.models.ensure_vision_projector", lambda *_a, **_k: None
    )
    with create_test_client([models_pull_route]) as client:
        response = client.post("/api/models/pull", json={"model": EMBEDDER})
    done = response.text.split("event: done")[-1]
    assert '"role_set":"embedding_model"' in done.replace(" ", "")
    assert "warning" not in done
    assert _on_disk() == {EMBEDDER: "tei"}
