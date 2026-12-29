"""A GGUF embedder whose last step changes the vector length sets the store width to that length."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from unittest import mock

import pytest

from lilbee import Lilbee
from lilbee.app import settings as appset
from lilbee.app.services import set_services
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.types import ModelFormat, ModelTask
from lilbee.core.config import cfg
from lilbee.core.config.enums import SettingCaller
from lilbee.modelhub.registry import ModelRegistry, register_downloaded_model
from lilbee.providers import gguf_meta
from lilbee.providers.gguf_meta import gguf_embedding_width
from lilbee.providers.model_cache import kv_bytes_per_token

_REPO = "acme/projected-embedder-GGUF"
_FILE = "projected-embedder-Q8_0.gguf"
_REF = f"{_REPO}/{_FILE}"
_ARCH = "gemma-embedding2"
_INNER_WIDTH = 512
_OUTPUT_WIDTH = 1024
_DEFAULT_WIDTH = 768


def _report(**widths: int) -> str:
    """What the header reader prints for a file that states *widths*."""
    keys = [{"key": "general.architecture", "valueType": 8, "value": _ARCH}]
    keys += [{"key": f"{_ARCH}.{k}", "valueType": 4, "value": v} for k, v in widths.items()]
    return json.dumps({"header": {"metadataKV": keys}})


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ModelRegistry]:
    """A registry with one installed embedder that projects 512 inner values to 1024."""
    models = tmp_path / "models"
    cache = models / "models--acme--projected-embedder-GGUF"
    content = b"GGUF" + b"x" * 28
    blob = cache / "blobs" / hashlib.sha256(content).hexdigest()
    blob.parent.mkdir(parents=True)
    blob.write_bytes(content)
    snapshot = cache / "snapshots" / ("0" * 40) / _FILE
    snapshot.parent.mkdir(parents=True)
    snapshot.symlink_to(blob)
    report = _report(embedding_length=_INNER_WIDTH, embedding_length_out=_OUTPUT_WIDTH)
    monkeypatch.setattr("lilbee.core.system.default_cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setattr(gguf_meta, "_METADATA_CACHE", {})
    monkeypatch.setattr(
        "lilbee.providers.fleet.binary.present_helper", lambda tool: Path("/fake/gguf-parser")
    )
    monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", lambda *a, **k: (report, 0))
    monkeypatch.setattr(cfg, "models_dir", models)
    monkeypatch.setattr(appset, "_pin_legacy_store_meta", lambda: None)
    entry = CatalogModel(
        hf_repo=_REPO,
        gguf_filename=_FILE,
        size_gb=0.0,
        min_ram_gb=1.0,
        description="",
        featured=False,
        downloads=0,
        task=ModelTask.EMBEDDING,
        format=ModelFormat.GGUF,
    )
    register_downloaded_model(entry, snapshot)
    installed = ModelRegistry(models)
    set_services(mock.MagicMock(registry=installed, store=mock.MagicMock()))
    cfg.embedding_dim = _DEFAULT_WIDTH
    yield installed
    gguf_meta.forget_failed_runs()


@pytest.mark.parametrize(
    ("meta", "width"),
    [
        ({"embedding_length": "512", "embedding_length_out": "768"}, 768),
        ({"embedding_length": "1024", "embedding_length_out": "256"}, 256),
        ({"embedding_length": "384"}, 384),
        ({"embedding_length": "384", "embedding_length_out": "0"}, 384),
        ({"embedding_length": "0"}, None),
        ({"embedding_length": "wide"}, None),
        ({}, None),
        (None, None),
    ],
)
def test_the_output_length_wins_when_the_file_states_one(
    meta: dict[str, str] | None, width: int | None
) -> None:
    assert gguf_embedding_width(meta) == width


def test_startup_pins_the_output_width(registry: ModelRegistry) -> None:
    cfg.embedding_model = _REF
    appset.reconcile_embedding_dim(registry)
    assert cfg.embedding_dim == _OUTPUT_WIDTH


def test_a_settings_write_pins_the_output_width(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(appset, "_invalidate_caches", lambda keys: None)
    monkeypatch.setattr(appset, "_embed_reindex_required", lambda: False)
    appset.apply_settings_update({"embedding_model": _REF}, caller=SettingCaller.HOST)
    assert (cfg.embedding_model, cfg.embedding_dim) == (_REF, _OUTPUT_WIDTH)


def test_a_swap_for_one_run_pins_the_output_width(registry: ModelRegistry) -> None:
    appset.apply_ephemeral_model_swap("embedding_model", _REF)
    assert (cfg.embedding_model, cfg.embedding_dim) == (_REF, _OUTPUT_WIDTH)


def test_the_picker_compares_the_index_with_the_output_width(registry: ModelRegistry) -> None:
    store = mock.MagicMock()
    store.index_mismatch.return_value = None
    set_services(mock.MagicMock(registry=registry, store=store))
    appset.embed_pick_needs_rebuild(_REF)
    store.index_mismatch.assert_called_once_with(model=_REF, dim=_OUTPUT_WIDTH)


def test_a_saved_header_without_the_output_width_is_read_again(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = registry.resolve(_REF)
    key = gguf_meta._file_key(path)
    assert key is not None
    with monkeypatch.context() as previous:
        previous.setattr(gguf_meta, "_DISK_CACHE_VERSION", 10)
        gguf_meta._disk_cache_store(key, {"embedding_length": str(_INNER_WIDTH)})
    monkeypatch.setattr(gguf_meta, "_METADATA_CACHE", {})
    cfg.embedding_model = _REF
    appset.reconcile_embedding_dim(registry)
    assert cfg.embedding_dim == _OUTPUT_WIDTH


def test_the_cache_estimate_keeps_the_inner_width() -> None:
    """The attention cache holds inner values, so the output length does not change its size."""
    meta = {"block_count": "2", "head_count": "4", "embedding_length": str(_INNER_WIDTH)}
    projected = {**meta, "embedding_length_out": str(_OUTPUT_WIDTH)}
    assert kv_bytes_per_token(projected) == kv_bytes_per_token(meta) == 2 * 4 * 128 * 4


def _library(root: Path, **kwargs: object) -> Lilbee:
    """A library instance on its own config, which names the embedder and the default width."""
    config = cfg.model_copy(
        update={
            "embedding_model": _REF,
            "embedding_dim": _DEFAULT_WIDTH,
            "data_root": root,
            "documents_dir": root / "documents",
            "data_dir": root / "data",
            "lancedb_dir": root / "data" / "lancedb",
        }
    )
    return Lilbee(config=config, **kwargs)  # type: ignore[arg-type]


def test_a_library_instance_pins_the_output_width_on_its_own_config(
    registry: ModelRegistry, tmp_path: Path
) -> None:
    set_services(None)
    with mock.patch("lilbee.providers.factory.create_provider", return_value=mock.MagicMock()):
        bee = _library(tmp_path / "library")
    try:
        assert bee.config.embedding_dim == _OUTPUT_WIDTH
        assert cfg.embedding_dim == _DEFAULT_WIDTH
    finally:
        bee.close()


def test_a_library_start_without_a_header_parser_downloads_nothing(
    registry: ModelRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_services(None)
    download = mock.MagicMock(side_effect=OSError("no network"))
    connect = mock.MagicMock(side_effect=OSError("no network"))
    monkeypatch.setattr("lilbee.providers.fleet.binary.present_helper", lambda tool: None)
    monkeypatch.setattr("lilbee.providers.fleet.binary._download_on_first_use", download)
    monkeypatch.setattr("socket.socket.connect", connect)
    monkeypatch.setattr("socket.getaddrinfo", connect)
    with mock.patch("lilbee.providers.factory.create_provider", return_value=mock.MagicMock()):
        bee = _library(tmp_path / "library")
    try:
        download.assert_not_called()
        connect.assert_not_called()
        assert bee.config.embedding_dim == _DEFAULT_WIDTH
    finally:
        bee.close()


def test_a_library_instance_with_a_provider_of_its_own_keeps_its_width(
    registry: ModelRegistry, tmp_path: Path
) -> None:
    bee = _library(tmp_path / "library", provider=mock.MagicMock())
    try:
        assert bee.config.embedding_dim == _DEFAULT_WIDTH
    finally:
        bee.close()
