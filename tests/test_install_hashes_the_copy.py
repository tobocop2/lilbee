"""An installed blob is named by the digest of the bytes that were copied."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from lilbee.modelhub import registry as registry_mod
from lilbee.modelhub.registry import ModelManifest, ModelRegistry, repo_to_dir

_REPO = "acme/Model-GGUF"
_FILENAME = "model-Q4_K_M.gguf"


def _manifest() -> ModelManifest:
    return ModelManifest(
        hf_repo=_REPO,
        gguf_filename=_FILENAME,
        size_bytes=1,
        task="chat",
        downloaded_at="2026-04-25T00:00:00+00:00",
        blob="",
    )


def test_a_file_that_changes_after_a_first_read_is_named_by_the_bytes_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second read of the source must not decide the blob name."""
    source = tmp_path / "source.gguf"
    before = b"GGUF" + b"a" * 256
    after = b"GGUF" + b"b" * 256
    source.write_bytes(before)
    real_hash = registry_mod._sha256_file

    def hash_then_replace(path: Path) -> str:
        digest = real_hash(path)
        path.write_bytes(after)
        return digest

    monkeypatch.setattr(registry_mod, "_sha256_file", hash_then_replace)

    blob = ModelRegistry(tmp_path / "models").install(_REPO, _FILENAME, source, _manifest())

    assert blob.name == hashlib.sha256(blob.read_bytes()).hexdigest()


def test_a_file_that_changes_after_the_copy_is_named_by_the_bytes_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The name comes from the copy itself, not from a read of the source after it."""
    source = tmp_path / "source.gguf"
    source.write_bytes(b"GGUF" + b"a" * 256)
    real_copy = registry_mod.shutil.copyfileobj

    def copy_then_replace(src: Any, dst: Any) -> None:
        real_copy(src, dst)
        source.write_bytes(b"GGUF" + b"b" * 300)

    monkeypatch.setattr(registry_mod.shutil, "copyfileobj", copy_then_replace)
    registry = ModelRegistry(tmp_path / "models")

    blob = registry.install(_REPO, _FILENAME, source, _manifest())

    assert blob.name == hashlib.sha256(blob.read_bytes()).hexdigest()
    manifest = registry.get_manifest(f"{_REPO}/{_FILENAME}")
    assert manifest is not None
    assert manifest.size_bytes == blob.stat().st_size


def test_the_manifest_records_the_digest_of_the_copied_bytes(tmp_path: Path) -> None:
    source = tmp_path / "source.gguf"
    source.write_bytes(b"GGUF" + b"c" * 256)
    models = tmp_path / "models"
    registry = ModelRegistry(models)

    blob = registry.install(_REPO, _FILENAME, source, _manifest())

    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert blob == models / f"models--{repo_to_dir(_REPO)}" / "blobs" / digest
    manifest = registry.get_manifest(f"{_REPO}/{_FILENAME}")
    assert manifest is not None
    assert manifest.blob == digest


def test_a_model_linked_into_another_repos_cache_is_copied_into_this_repo(
    tmp_path: Path,
) -> None:
    """A source named by a cache link, whose blob this repo lacks, still gets its blob."""
    content = b"GGUF" + b"d" * 256
    digest = hashlib.sha256(content).hexdigest()
    other_blobs = tmp_path / "other-cache" / "models--other--Repo" / "blobs"
    other_blobs.mkdir(parents=True)
    (other_blobs / digest).write_bytes(content)
    snapshot = tmp_path / "other-cache" / "snapshots" / "model.gguf"
    snapshot.parent.mkdir(parents=True)
    snapshot.symlink_to(other_blobs / digest)
    models = tmp_path / "models"

    blob = ModelRegistry(models).install(_REPO, _FILENAME, snapshot, _manifest())

    assert blob == models / f"models--{repo_to_dir(_REPO)}" / "blobs" / digest
    assert blob.read_bytes() == content
