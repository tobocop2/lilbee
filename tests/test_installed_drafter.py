"""An installed drafter stays in the Library and never becomes the chat model."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from unittest import mock

import pytest

from lilbee.app.download_label import _pull_role, describe_download
from lilbee.app.models import (
    ManifestData,
    adopt_pulled_model,
    installed_chat_model_refs,
    list_models_data,
)
from lilbee.catalog.types import ModelSource, ModelTask
from lilbee.cli.commands.setup import _installed_model, _LegModel
from lilbee.cli.tui.widgets.model_bar import _collect_native_models
from lilbee.core.config import cfg
from lilbee.modelhub.model_manager.core import ModelManager
from lilbee.modelhub.model_manager.validation import _best_installed_local_ref
from lilbee.modelhub.models import list_installed_models
from lilbee.modelhub.registry import ModelManifest, ModelRegistry
from lilbee.modelhub.role_validator import validate_model_task_assignment
from lilbee.providers import gguf_meta
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.engine_params import resolve_model_path
from lilbee.server.chat_completions_api import routes
from lilbee.server.chat_dispatch import dispatch
from tests.conftest import make_hf_client
from tests.test_providers import write_test_gguf

_REPO = "LiquidAI/LFM3-1.7B-DFlash2-GGUF"
_NAME = "LFM3-1.7B-DFlash2-Q4_K_M.gguf"
_REF = f"{_REPO}/{_NAME}"


def _gguf_header(architecture: str, *, tensors: int, blocks: int) -> bytes:
    """A GGUF header of *tensors* tensors for an *architecture* of *blocks* layers."""

    def text(value: str) -> bytes:
        return struct.pack("<Q", len(value)) + value.encode()

    entries = [
        text("general.architecture") + struct.pack("<I", 8) + text(architecture),
        text(f"{architecture}.block_count") + struct.pack("<II", 4, blocks),
    ]
    return b"GGUF" + struct.pack("<IQQ", 3, tensors, len(entries)) + b"".join(entries)


def _no_client():
    raise AssertionError("an installed model needs no Hub client")


def _manager() -> ModelManager:
    return ModelManager(cfg.models_dir, cfg, hf_client=make_hf_client())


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
    assert manifest.task is None
    assert [m.hf_repo for m in _manager().installed_entries()] == [_REPO]


def test_the_record_on_disk_keeps_the_job_of_the_pull(installed) -> None:
    ModelRegistry(cfg.models_dir).list_installed()

    (written,) = [json.loads(p.read_text(encoding="utf-8")) for p in cfg.models_dir.rglob("*.json")]

    assert written["task"] == ModelTask.CHAT


def test_a_stored_record_with_no_job_is_a_chat_model_until_its_header_is_read() -> None:
    manifest = ModelManifest(_REPO, _NAME, size_bytes=1, task=None, downloaded_at="2026-01-01")

    assert manifest.task is ModelTask.CHAT


def test_the_details_of_the_drafter_state_no_job(installed) -> None:
    (manifest,) = ModelRegistry(cfg.models_dir).list_installed()

    assert ManifestData.from_manifest(manifest).task is None


def test_a_repeated_download_of_the_drafter_names_no_role(installed) -> None:
    assert _pull_role(ModelRegistry(cfg.models_dir), _REF) is None
    assert _REF in describe_download(_REF)


def test_a_request_that_names_the_drafter_is_refused(installed, monkeypatch) -> None:
    services = mock.MagicMock(registry=ModelRegistry(cfg.models_dir))
    monkeypatch.setattr(dispatch, "get_services", lambda: services)

    with pytest.raises(ProviderError) as raised:
        dispatch._ensure_local_chat_model(_REF)

    assert raised.value.kind is ProviderErrorKind.BAD_REQUEST


def test_no_chat_choice_holds_the_drafter(installed) -> None:
    assert installed_chat_model_refs() == []
    assert _REF not in list_installed_models()
    assert _best_installed_local_ref(ModelTask.CHAT) is None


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


def test_the_missing_job_needs_no_parser_program(installed, monkeypatch) -> None:
    monkeypatch.setattr(gguf_meta, "read_gguf_metadata", lambda _path, *, install: None)

    assert installed_chat_model_refs() == []


def test_a_full_model_is_still_a_chat_choice(installed) -> None:
    (manifest,) = ModelRegistry(cfg.models_dir).list_installed()
    path = ModelRegistry(cfg.models_dir).resolve(manifest.ref)
    # The same length as the name it replaces, so the file keeps its recorded size.
    write_test_gguf(path, arch="gemma4", fields={})
    installed["architecture"] = "gemma4"

    assert installed_chat_model_refs() == [_REF]
    assert _best_installed_local_ref(ModelTask.CHAT) == _REF
    assert validate_model_task_assignment("chat_model", _REF, hf_client_for=_no_client) == _REF


def test_a_model_installed_with_the_wrong_job_is_repaired_when_read(installed) -> None:
    installed.update(architecture="gemma2", pooling_type="1")
    # As long as "dflash": the registry drops a file whose size changed.
    write_test_gguf(ModelRegistry(cfg.models_dir).resolve(_REF), arch="gemma2", fields={})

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


def test_the_self_check_does_not_pick_the_drafter(installed) -> None:
    assert _installed_model(ModelTask.CHAT, "") == _LegModel()


def test_the_self_check_of_a_configured_drafter_says_why(installed, monkeypatch) -> None:
    monkeypatch.setattr(cfg, "chat_model", _REF)

    with pytest.raises(ProviderError, match="only speeds up another model"):
        _installed_model(ModelTask.CHAT, _REF)


def test_the_chat_picker_leaves_the_drafter_out(installed) -> None:
    buckets: dict = {task: [] for task in ModelTask}

    _collect_native_models(buckets, set())

    assert buckets[ModelTask.CHAT] == []


@pytest.mark.parametrize(("tensors", "task"), [(18, None), (753, ModelTask.CHAT)])
def test_an_installed_head_of_a_full_architecture_takes_no_job(
    installed, tensors: int, task: ModelTask | None
) -> None:
    name = "atlas-head-Q8_0.gguf"
    path = next(cfg.models_dir.rglob(_NAME)).with_name(name)
    path.write_bytes(_gguf_header("qwen35", tensors=tensors, blocks=65))
    ModelRegistry(cfg.models_dir)._reregister_from_cache(_REPO, name, path)

    manifests = ModelRegistry(cfg.models_dir).list_installed()

    assert [m.task for m in manifests if m.ref.endswith(name)] == [task]


_PROJECTOR_REF = f"{_REPO}/mmproj-model-f16.gguf"


def _install(filename: str, architecture: str) -> None:
    """Install one file of the repo, whose header states *architecture* and no type."""
    snapshot = cfg.models_dir / f"models--{_REPO.replace('/', '--')}" / "snapshots" / "rev"
    path = write_test_gguf(snapshot / filename, arch=architecture, fields={})
    ModelRegistry(cfg.models_dir)._reregister_from_cache(_REPO, filename, path)


@pytest.fixture
def projector(installed) -> None:
    """A projector that an earlier version installed as a model of its own."""
    ModelRegistry(cfg.models_dir).remove(_REF)
    installed["architecture"] = "clip"
    _install("mmproj-model-f16.gguf", "clip")


def test_an_installed_projector_has_no_job(projector) -> None:
    (manifest,) = ModelRegistry(cfg.models_dir).list_installed()

    assert manifest.ref == _PROJECTOR_REF
    assert manifest.task is None
    assert installed_chat_model_refs() == []
    assert list_models_data(source=ModelSource.NATIVE, task=ModelTask.CHAT).models == []


def test_an_installed_projector_is_refused_as_a_chat_model(projector) -> None:
    with pytest.raises(ValueError, match="is a helper file"):
        validate_model_task_assignment("chat_model", _PROJECTOR_REF, hf_client_for=_no_client)


def test_an_installed_projector_can_still_be_removed(projector) -> None:
    assert ModelRegistry(cfg.models_dir).remove(_PROJECTOR_REF) is not None
    assert ModelRegistry(cfg.models_dir).list_installed() == []


def test_a_projector_beside_its_model_still_makes_it_a_vision_model(installed) -> None:
    ModelRegistry(cfg.models_dir).remove(_REF)
    installed["architecture"] = "llama"
    _install("llava-Q4_K_M.gguf", "llama")
    snapshot = cfg.models_dir / f"models--{_REPO.replace('/', '--')}" / "snapshots" / "rev"
    write_test_gguf(snapshot / "mmproj-model-f16.gguf", arch="clip", fields={})
    ref = f"{_REPO}/llava-Q4_K_M.gguf"

    assert ModelRegistry(cfg.models_dir).has_vision_projector(ref) is True
    assert validate_model_task_assignment("vision_model", ref, hf_client_for=_no_client) == ref
