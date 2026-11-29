"""An install keeps an existing blob, cleans up a failed copy, and trusts only hex names."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from lilbee.modelhub import registry as registry_mod
from lilbee.modelhub.registry import ModelManifest, ModelRegistry, repo_to_dir

_REPO = "acme/Model-GGUF"
_FILENAME = "model-Q4_K_M.gguf"
_CONTENT = b"GGUF" + b"e" * 256


def _manifest() -> ModelManifest:
    return ModelManifest(
        hf_repo=_REPO,
        gguf_filename=_FILENAME,
        size_bytes=1,
        task="chat",
        downloaded_at="2026-04-25T00:00:00+00:00",
        blob="",
    )


def _blobs_dir(models: Path) -> Path:
    return models / f"models--{repo_to_dir(_REPO)}" / "blobs"


def test_a_reinstall_of_a_plain_file_keeps_the_blob_it_already_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.gguf"
    source.write_bytes(_CONTENT)
    models = tmp_path / "models"
    registry = ModelRegistry(models)
    first = registry.install(_REPO, _FILENAME, source, _manifest())
    inode = first.stat().st_ino
    replaced: list[object] = []
    real_replace = registry_mod.os.replace

    def spy(src: Any, dst: Any) -> None:
        replaced.append(dst)
        real_replace(src, dst)

    monkeypatch.setattr(registry_mod.os, "replace", spy)

    second = registry.install(_REPO, _FILENAME, source, _manifest())

    assert second == first
    assert second.stat().st_ino == inode
    assert [dst for dst in replaced if Path(dst).parent == _blobs_dir(models)] == []
    assert [p.name for p in _blobs_dir(models).iterdir()] == [first.name]


def test_a_failed_copy_leaves_no_temp_file_in_the_blobs_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.gguf"
    source.write_bytes(_CONTENT)
    models = tmp_path / "models"

    def fail(_src: Any, _dst: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(registry_mod.shutil, "copyfileobj", fail)

    with pytest.raises(OSError, match="disk full"):
        ModelRegistry(models).install(_REPO, _FILENAME, source, _manifest())

    assert list(_blobs_dir(models).iterdir()) == []


@pytest.mark.parametrize(
    "blob_name",
    ["model", "a" * 63, "a" * 64 + "x", "A" * 64],
    ids=["word", "too short", "trailing text", "upper case"],
)
def test_a_cache_blob_that_is_not_named_by_a_digest_is_hashed_and_copied(
    tmp_path: Path, blob_name: str
) -> None:
    other_blobs = tmp_path / "other-cache" / "blobs"
    other_blobs.mkdir(parents=True)
    (other_blobs / blob_name).write_bytes(_CONTENT)
    snapshot = tmp_path / "other-cache" / "snapshots" / "model.gguf"
    snapshot.parent.mkdir(parents=True)
    snapshot.symlink_to(other_blobs / blob_name)
    models = tmp_path / "models"

    assert registry_mod._named_digest(snapshot) is None
    blob = ModelRegistry(models).install(_REPO, _FILENAME, snapshot, _manifest())

    assert blob.name == hashlib.sha256(_CONTENT).hexdigest()
    assert blob.read_bytes() == _CONTENT
