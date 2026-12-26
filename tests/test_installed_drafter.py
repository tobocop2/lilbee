"""An installed drafter stays in the Library and never becomes the chat model."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from lilbee.app.models import adopt_pulled_model, installed_chat_model_refs, list_models_data
from lilbee.catalog.types import ModelSource, ModelTask
from lilbee.cli.commands.setup import _installed_model_path
from lilbee.cli.tui.widgets.model_bar import _collect_native_models
from lilbee.core.config import cfg
from lilbee.modelhub.model_manager.validation import _first_installed_local_ref
from lilbee.modelhub.models import list_installed_models
from lilbee.modelhub.registry import ModelRegistry
from lilbee.modelhub.role_validator import validate_model_task_assignment
from lilbee.providers import gguf_meta
from lilbee.providers.base import ProviderError
from lilbee.providers.engine_params import resolve_model_path
from lilbee.server.chat_completions_api import routes
from tests.test_providers import write_test_gguf

_REPO = "LiquidAI/LFM3-1.7B-DFlash2-GGUF"
_NAME = "LFM3-1.7B-DFlash2-Q4_K_M.gguf"
_REF = f"{_REPO}/{_NAME}"


def _no_client():
    raise AssertionError("an installed model needs no Hub client")


@pytest.fixture
def installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """One installed GGUF; the header that the parser program reports is the test's to set."""
    header = {"architecture": "dflash"}
    monkeypatch.delenv("LILBEE_SKIP_MODEL_TASK_VALIDATION", raising=False)
    monkeypatch.setattr(cfg, "models_dir", tmp_path / "models")
    monkeypatch.setattr(cfg, "chat_model", "")
    cfg.models_dir.mkdir()
    monkeypatch.setattr(gguf_meta, "read_gguf_metadata", lambda _path, *, install: header)
    snapshot = cfg.models_dir / f"models--{_REPO.replace('/', '--')}" / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    path = write_test_gguf(snapshot / _NAME, arch="dflash", fields={})
    ModelRegistry(cfg.models_dir)._reregister_from_cache(_REPO, _NAME, path)
    return header


def test_the_library_keeps_the_drafter(installed) -> None:
    (manifest,) = ModelRegistry(cfg.models_dir).list_installed()

    assert manifest.ref == _REF
    assert manifest.drafter


def test_the_drafter_mark_is_never_written(installed) -> None:
    written = [p.read_text(encoding="utf-8") for p in cfg.models_dir.rglob("*.json")]

    assert written
    assert not any('"drafter"' in text for text in written)


def test_no_chat_choice_holds_the_drafter(installed) -> None:
    assert installed_chat_model_refs() == []
    assert _REF not in list_installed_models()
    assert _first_installed_local_ref(ModelTask.CHAT) is None


def test_the_installed_listing_gives_the_drafter_no_job(installed) -> None:
    (entry,) = list_models_data(source=ModelSource.NATIVE).models

    assert entry.task is None
    assert list_models_data(source=ModelSource.NATIVE, task=ModelTask.CHAT).models == []


def test_an_assignment_is_refused_with_the_reason(installed) -> None:
    with pytest.raises(ValueError, match="only speeds up another model"):
        validate_model_task_assignment("chat_model", _REF, hf_client_for=_no_client)


def test_loading_a_configured_drafter_says_why(installed) -> None:
    with pytest.raises(ProviderError, match="only speeds up another model"):
        resolve_model_path(_REF, ModelRegistry(cfg.models_dir))


def test_a_pull_does_not_set_the_drafter_and_says_why(installed) -> None:
    adopted = adopt_pulled_model(_REF)

    assert adopted.role_set is None
    assert "only speeds up another model" in (adopted.notice or "")


def test_the_drafter_mark_needs_no_parser_program(installed, monkeypatch) -> None:
    monkeypatch.setattr(gguf_meta, "read_gguf_metadata", lambda _path, *, install: None)

    assert installed_chat_model_refs() == []


def test_a_full_model_is_still_a_chat_choice(installed) -> None:
    (manifest,) = ModelRegistry(cfg.models_dir).list_installed()
    path = ModelRegistry(cfg.models_dir).resolve(manifest.ref)
    # The same length as the name it replaces, so the file keeps its recorded size.
    write_test_gguf(path, arch="gemma4", fields={})
    installed["architecture"] = "gemma4"

    assert installed_chat_model_refs() == [_REF]
    assert validate_model_task_assignment("chat_model", _REF, hf_client_for=_no_client) == _REF


def test_a_model_installed_with_the_wrong_job_is_repaired_when_read(installed) -> None:
    installed.update(architecture="bert", pooling_type="1")

    (manifest,) = ModelRegistry(cfg.models_dir).list_installed()

    assert manifest.task == ModelTask.EMBEDDING


def test_a_pull_beside_a_set_chat_model_still_says_why(installed, monkeypatch) -> None:
    monkeypatch.setattr(cfg, "chat_model", "acme/other-GGUF/other.gguf")

    adopted = adopt_pulled_model(_REF)

    assert "only speeds up another model" in (adopted.notice or "")


def test_the_openai_model_list_leaves_the_drafter_out(installed, monkeypatch) -> None:
    services = mock.MagicMock()
    services.registry = ModelRegistry(cfg.models_dir)
    services.provider.served_chat_ctx.return_value = None
    services.provider.served_chat_slots.return_value = None
    monkeypatch.setattr(routes, "get_services", lambda: services)

    assert routes._build_models_list_payload().data == []


def test_the_self_check_does_not_load_the_drafter(installed) -> None:
    assert _installed_model_path(ModelTask.CHAT, _REF) is None


def test_the_chat_picker_leaves_the_drafter_out(installed) -> None:
    buckets: dict = {task: [] for task in ModelTask}

    _collect_native_models(buckets, set())

    assert buckets[ModelTask.CHAT] == []
