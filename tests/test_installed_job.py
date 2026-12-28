"""An installed model gets the job the Hub or its GGUF header states."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest import mock

import pytest

from conftest import make_hf_client
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.query import pipeline_to_task
from lilbee.catalog.types import ModelFormat, ModelTask
from lilbee.core.config import cfg
from lilbee.modelhub.model_manager.core import ModelManager
from lilbee.modelhub.registry import ModelRegistry, register_downloaded_model
from lilbee.providers import gguf_meta


def _hub_row(repo: str, pipeline: str, fmt: ModelFormat) -> CatalogModel:
    return CatalogModel(
        hf_repo=repo,
        gguf_filename="model.safetensors",
        size_gb=0.1,
        min_ram_gb=1.0,
        description="",
        featured=False,
        downloads=0,
        task=pipeline_to_task(pipeline),
        format=fmt,
    )


def _pulled_task(tmp_path: Path, ref: str, hub: CatalogModel | None) -> ModelTask:
    """Pull *ref* through the path every surface uses; return the job the download registers."""
    client = make_hf_client(cfg)
    downloaded: list[CatalogModel] = []

    def download(entry: CatalogModel, *_args: object, **_kwargs: object) -> Path:
        downloaded.append(entry)
        return tmp_path / "model.safetensors"

    manager = ModelManager(tmp_path, cfg, hf_client=client)
    with (
        mock.patch.object(client, "fetch_model", return_value=hub),
        mock.patch.object(manager, "_resolved_entry", lambda entry, *_a, **_k: entry),
        mock.patch.object(manager, "_log_memory_need", return_value=None),
        mock.patch("lilbee.catalog.download_model", side_effect=download),
    ):
        manager._pull_native(ref, None)
    return downloaded[0].task


@pytest.mark.parametrize(
    ("repo", "pipeline", "fmt", "job"),
    [
        (
            "sentence-transformers/all-MiniLM-L6-v2",
            "sentence-similarity",
            ModelFormat.SAFETENSORS,
            ModelTask.EMBEDDING,
        ),
        ("intfloat/e5-small", "feature-extraction", ModelFormat.SAFETENSORS, "embedding"),
        ("jinaai/jina-code-v2", "feature-extraction", ModelFormat.MLX, ModelTask.EMBEDDING),
        ("cross-encoder/ms-marco-MiniLM-L6-v2", "text-ranking", ModelFormat.SAFETENSORS, "rerank"),
        ("mixedbread-ai/mxbai-xsmall-v1", "text-classification", ModelFormat.SAFETENSORS, "rerank"),
        ("Qwen/Qwen2.5-0.5B-Instruct", "text-generation", ModelFormat.SAFETENSORS, "chat"),
        ("google/gemma-4-E4B-it", "image-text-to-text", ModelFormat.SAFETENSORS, "chat"),
        ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "text-generation", ModelFormat.GGUF, "chat"),
    ],
)
def test_a_pull_registers_the_job_of_the_repo(tmp_path, repo, pipeline, fmt, job) -> None:
    ref = repo if fmt is ModelFormat.GGUF else f"{repo}#{fmt.value}"

    assert _pulled_task(tmp_path, ref, _hub_row(repo, pipeline, fmt)) == job


def test_a_pull_the_hub_does_not_describe_uses_the_name(tmp_path: Path) -> None:
    assert _pulled_task(tmp_path, "acme/bge-small#safetensors", None) == ModelTask.EMBEDDING


def _cached_gguf(repo: str, name: str) -> Path:
    snapshot = cfg.models_dir / f"models--{repo.replace('/', '--')}" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    path = snapshot / name
    path.write_bytes(b"GGUF")
    return path


@pytest.fixture
def models_dir(tmp_path: Path):
    original = cfg.models_dir
    cfg.models_dir = tmp_path / "models"
    cfg.models_dir.mkdir()
    yield
    cfg.models_dir = original


@pytest.mark.parametrize(
    ("meta", "job"),
    [
        ({"pooling_type": "1"}, ModelTask.EMBEDDING),
        ({"pooling_type": "4"}, ModelTask.RERANK),
        ({"pooling_type": "0"}, ModelTask.CHAT),
        ({}, ModelTask.CHAT),
        (None, ModelTask.CHAT),
    ],
)
@pytest.mark.usefixtures("models_dir")
def test_a_gguf_found_on_the_disk_or_pulled_reads_its_header(monkeypatch, meta, job) -> None:
    monkeypatch.setattr(gguf_meta, "read_gguf_metadata", lambda _path, *, install: meta)
    repo, name = "acme/all-MiniLM-L6-v2-GGUF", "model-Q4_K_M.gguf"
    path = _cached_gguf(repo, name)
    registry = ModelRegistry(cfg.models_dir)

    registry._reregister_from_cache(repo, name, path)
    (found,) = registry.list_installed()
    register_downloaded_model(
        replace(_hub_row(repo, "text-generation", ModelFormat.GGUF), gguf_filename=name), path
    )
    (pulled,) = registry.list_installed()

    assert (found.task, pulled.task) == (job, job)


@pytest.mark.usefixtures("models_dir")
def test_the_job_of_the_repo_wins_over_the_header(monkeypatch) -> None:
    monkeypatch.setattr(
        gguf_meta, "read_gguf_metadata", lambda _path, *, install: {"pooling_type": "1"}
    )
    repo, name = "acme/Ranker-GGUF", "model-Q4_K_M.gguf"
    path = _cached_gguf(repo, name)

    register_downloaded_model(
        replace(_hub_row(repo, "text-ranking", ModelFormat.GGUF), gguf_filename=name), path
    )

    (manifest,) = ModelRegistry(cfg.models_dir).list_installed()
    assert manifest.task == ModelTask.RERANK
