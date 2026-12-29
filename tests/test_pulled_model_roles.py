"""A pull sets the model of an empty role, on every surface that pulls."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from conftest import install_fake_model
from lilbee import mcp_server
from lilbee.app import models as app_models
from lilbee.app.services import get_services, set_services
from lilbee.app.settings import OCR_OFF_VISION_NOTICE
from lilbee.catalog.types import ModelTask
from lilbee.cli.app import app
from lilbee.core import settings as persistent_settings
from lilbee.core.client_text import full_text
from lilbee.core.config import cfg
from lilbee.core.config.enums import OcrMode
from lilbee.server import handlers
from tests._lilbee_app_test_host import ready_services

_REPO = "acme/Pulled-GGUF"
_FILE = "pulled-Q4_K_M.gguf"
_OLD = "acme/Old-GGUF"
_FIELDS = {ModelTask.CHAT: "chat_model", ModelTask.EMBEDDING: "embedding_model"}


@pytest.fixture(autouse=True)
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    snapshot = cfg.model_copy()
    cfg.data_root = tmp_path
    monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
    monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
    cfg.models_dir = tmp_path / "models"
    for field in _FIELDS.values():
        monkeypatch.delenv(f"LILBEE_{field.upper()}", raising=False)
        setattr(cfg, field, "")
    with ready_services():
        get_services().provider.chat_write_refusal.return_value = None
        yield
    set_services(None)
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


def _installed_pull(ref: str, warning: str | None = None) -> app_models.PullResult:
    return app_models.PullResult(model=ref, source="native", status="ok", warning=warning)


def _cli(*args: str, warning: str | None = None) -> str:
    pulled = _installed_pull(_REPO, warning)
    with patch("lilbee.app.models.repeat_pull_result", return_value=pulled):
        result = CliRunner().invoke(app, [*args, "model", "pull", _REPO])
    assert result.exit_code == 0, result.output
    return result.output


def _cli_text(_field: str) -> str | None:
    output = _cli()
    return next(
        (f for f in _FIELDS.values() if f"Set as the {f.removesuffix('_model')} model." in output),
        None,
    )


def _cli_json(_field: str) -> str | None:
    done = json.loads(_cli("--json").strip().splitlines()[-1])
    return done["role_set"]


async def _server_done(warning: str | None = None) -> dict[str, str]:
    manager = MagicMock()
    with (
        patch(
            "lilbee.server.handlers.models.repeat_pull_result",
            return_value=_installed_pull(_REPO, warning),
        ),
        patch(
            "lilbee.server.handlers.models.get_services",
            return_value=MagicMock(model_manager=manager),
        ),
    ):
        frames = [frame async for frame in handlers.models_pull(_REPO, source="native")]
    done = next(frame for frame in frames if frame.startswith("event: done"))
    return json.loads(done.splitlines()[1].removeprefix("data: "))


async def _mcp_result(warning: str | None = None) -> dict[str, str]:
    pulled = _installed_pull(_REPO, warning)
    with patch("lilbee.app.models.pull_model_data", return_value=pulled):
        return await mcp_server.model_pull(_REPO)


def _set_in_cfg(field: str, monkeypatch: pytest.MonkeyPatch) -> None:
    setattr(cfg, field, f"{_OLD}/old.gguf")


def _set_in_environment(field: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(f"LILBEE_{field.upper()}", f"{_OLD}/old.gguf")


def _set_in_config_file(field: str, monkeypatch: pytest.MonkeyPatch) -> None:
    persistent_settings.update_values(cfg.data_root, {field: f"{_OLD}/old.gguf"})


_ALREADY_SET = [_set_in_cfg, _set_in_environment, _set_in_config_file]


@pytest.mark.parametrize("field", ["vision_model", "reranker_model"])
def test_a_role_turned_off_in_the_config_file_is_not_filled(
    field: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(f"LILBEE_{field.upper()}", raising=False)
    setattr(cfg, field, "")
    task = ModelTask.VISION if field == "vision_model" else ModelTask.RERANK
    assert app_models.empty_model_field(task) == field
    persistent_settings.update_values(cfg.data_root, {field: ""})
    assert app_models.empty_model_field(task) is None


@pytest.mark.parametrize("surface", [_cli_text, _cli_json])
@pytest.mark.parametrize("task", list(_FIELDS))
def test_a_cli_pull_fills_an_empty_role(surface, task: ModelTask) -> None:
    ref = install_fake_model(_REPO, _FILE, task)
    field = _FIELDS[task]
    assert surface(field) == field
    assert getattr(cfg, field) == ref
    assert persistent_settings.load(cfg.data_root)[field] == ref


@pytest.mark.parametrize("surface", [_cli_text, _cli_json])
@pytest.mark.parametrize("already", _ALREADY_SET)
@pytest.mark.parametrize("task", list(_FIELDS))
def test_a_cli_pull_keeps_a_set_role(
    surface, already, task: ModelTask, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = install_fake_model(_REPO, _FILE, task)
    field = _FIELDS[task]
    already(field, monkeypatch)
    stored = persistent_settings.load(cfg.data_root).get(field)
    assert surface(field) is None
    assert getattr(cfg, field) != ref
    assert persistent_settings.load(cfg.data_root).get(field) == stored


@pytest.mark.asyncio
@pytest.mark.parametrize("task", list(_FIELDS))
async def test_a_server_pull_fills_an_empty_role(task: ModelTask) -> None:
    ref = install_fake_model(_REPO, _FILE, task)
    done = await _server_done()
    assert done["role_set"] == _FIELDS[task]
    assert getattr(cfg, _FIELDS[task]) == ref


@pytest.mark.asyncio
@pytest.mark.parametrize("already", _ALREADY_SET)
@pytest.mark.parametrize("task", list(_FIELDS))
async def test_a_server_pull_keeps_a_set_role(
    already, task: ModelTask, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = install_fake_model(_REPO, _FILE, task)
    field = _FIELDS[task]
    already(field, monkeypatch)
    stored = persistent_settings.load(cfg.data_root).get(field)
    done = await _server_done()
    assert "role_set" not in done
    assert getattr(cfg, field) != ref
    assert persistent_settings.load(cfg.data_root).get(field) == stored


@pytest.mark.asyncio
async def test_an_mcp_pull_fills_an_empty_role() -> None:
    ref = install_fake_model(_REPO, _FILE, ModelTask.EMBEDDING)
    result = await _mcp_result()
    assert result["role_set"] == "embedding_model"
    assert cfg.embedding_model == ref


def test_a_ref_the_registry_does_not_hold_fills_nothing() -> None:
    assert app_models.adopt_pulled_model(_REPO) == app_models.RoleAdoption()


def test_a_refused_write_is_told_and_does_not_fail_the_pull() -> None:
    ref = install_fake_model(_REPO, _FILE, ModelTask.CHAT)
    with patch("lilbee.app.settings.apply_settings_update", side_effect=ValueError("no engine")):
        adopted = app_models.adopt_pulled_model(_REPO)
    assert adopted.role_set is None
    assert full_text(adopted.notice) == f"{ref} is not set as chat_model: no engine"


def test_an_embedder_that_does_not_match_the_index_names_the_rebuild() -> None:
    install_fake_model(_REPO, _FILE, ModelTask.EMBEDDING)
    written = MagicMock(reindex_required=True, warnings=())
    with patch("lilbee.app.settings.apply_settings_update", return_value=written):
        adopted = app_models.adopt_pulled_model(_REPO)
    assert adopted.role_set == "embedding_model"
    assert adopted.notice is not None and "lilbee rebuild" in adopted.notice


async def _cli_text_warning(warning: str) -> str:
    return " ".join((await asyncio.to_thread(_cli, warning=warning)).split())


async def _cli_json_warning(warning: str) -> str:
    output = await asyncio.to_thread(_cli, "--json", warning=warning)
    return json.loads(output.strip().splitlines()[-1])["warning"]


async def _server_warning(warning: str) -> str:
    return (await _server_done(warning))["warning"]


async def _mcp_warning(warning: str) -> str:
    return (await _mcp_result(warning))["warning"]


_WARNING_SURFACES = [_cli_text_warning, _cli_json_warning, _server_warning, _mcp_warning]
_PULL_NOTE = "The pull has its own note."


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", _WARNING_SURFACES)
async def test_a_filled_embedder_over_an_index_names_the_rebuild(surface) -> None:
    install_fake_model(_REPO, _FILE, ModelTask.EMBEDDING)
    with patch("lilbee.app.settings.index_has_chunks", return_value=True):
        warning = await surface(_PULL_NOTE)
    assert _PULL_NOTE in warning
    assert "Run lilbee rebuild." in warning


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", _WARNING_SURFACES)
async def test_a_filled_role_brings_the_settings_warning(
    surface, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LILBEE_VISION_MODEL", raising=False)
    monkeypatch.setenv("LILBEE_OCR", OcrMode.OFF.value)
    cfg.vision_model = ""
    cfg.ocr = OcrMode.OFF
    ref = install_fake_model(_REPO, _FILE, ModelTask.VISION)
    warning = await surface(_PULL_NOTE)
    assert _PULL_NOTE in warning
    assert " ".join(OCR_OFF_VISION_NOTICE.format(model=ref).split()) in warning


def test_two_pulls_that_end_together_fill_a_role_once() -> None:
    refs = [install_fake_model(repo, _FILE, ModelTask.CHAT) for repo in (_REPO, _OLD)]
    both_checked = threading.Barrier(2, timeout=30)
    real = app_models.empty_model_field

    def _checked(task: ModelTask) -> str | None:
        field = real(task)
        both_checked.wait()
        return field

    with patch.object(app_models, "empty_model_field", _checked), ThreadPoolExecutor(2) as pool:
        first, second = pool.map(app_models.adopt_pulled_model, refs)

    winner, loser = (first, second) if first.role_set else (second, first)
    won, lost = refs if first.role_set else refs[::-1]
    assert (winner.role_set, loser.role_set) == ("chat_model", None)
    assert loser.notice == f"{lost} is not set as chat_model: chat_model is already set"
    assert cfg.chat_model == won
    assert persistent_settings.load(cfg.data_root)["chat_model"] == won


@pytest.mark.parametrize(
    ("task", "field", "written"),
    [
        (ModelTask.CHAT, "chat_model", f"{_OLD}/old.gguf"),
        (ModelTask.VISION, "vision_model", ""),
    ],
)
def test_a_role_another_process_set_after_the_check_is_kept(
    task: ModelTask, field: str, written: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(f"LILBEE_{field.upper()}", raising=False)
    setattr(cfg, field, "")
    install_fake_model(_REPO, _FILE, task)
    real = app_models.empty_model_field

    def _checked(of_task: ModelTask) -> str | None:
        found = real(of_task)
        persistent_settings.update_values(cfg.data_root, {field: written})
        return found

    with patch.object(app_models, "empty_model_field", _checked):
        adopted = app_models.adopt_pulled_model(_REPO)

    assert adopted.role_set is None
    assert persistent_settings.load(cfg.data_root)[field] == written
    assert getattr(cfg, field) == ""
