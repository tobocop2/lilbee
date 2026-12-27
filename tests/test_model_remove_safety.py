"""Removing a model on a real file system: what goes, what stays, what is reported."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from filelock import FileLock

from lilbee.app.models import remove_model_data, show_model_data
from lilbee.app.services import set_services
from lilbee.catalog.formats import with_whole_sets
from lilbee.catalog.transfers import note_transfer
from lilbee.catalog.types import ModelFormat, ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.core.config import cfg
from lilbee.modelhub import cache_delete
from lilbee.modelhub.cache_delete import DeletionPlan, ModelRemoveError
from lilbee.modelhub.model_manager import ModelNotFoundError
from lilbee.modelhub.model_manager.core import ModelManager
from lilbee.modelhub.registry import (
    ModelManifest,
    ModelRegistry,
    RemovedModel,
    _same_folder,
    repo_to_dir,
)
from lilbee.modelhub.role_validator import validate_model_task_assignment
from tests.conftest import make_hf_client, make_mock_services
from tests.test_registry import _seed_shared_store

_REPO = "org/model-GGUF"
_OTHER_REPO = "org/copy-GGUF"
_Q4 = "model-Q4_K_M.gguf"
_Q8 = "model-Q8_0.gguf"
_MMPROJ = "mmproj-model-f16.gguf"
_REV = "0123456789abcdef0123456789abcdef01234567"  # pragma: allowlist secret
_REV2 = "89abcdef0123456789abcdef0123456789abcdef"  # pragma: allowlist secret


def _weights(tag: str, size: int = 4096) -> bytes:
    return (b"GGUF" + tag.encode()).ljust(size, b"\0")


def _repo_dir(root: Path, repo: str = _REPO) -> Path:
    return root / f"models--{repo_to_dir(repo)}"


def _download(
    root: Path, filename: str, content: bytes, *, repo: str = _REPO, rev: str = _REV
) -> Path:
    """Seed one shared-store file as a download of lilbee leaves it; return the snapshot link."""
    link = _seed_shared_store(root, filename, content, repo=repo, rev=rev)
    note_transfer(root, link)
    return link


def _install(root: Path, filename: str, content: bytes, *, repo: str = _REPO) -> str:
    """Download one shared-store file and record the model, as a pull does; return the ref."""
    _download(root, filename, content, repo=repo)
    ref = f"{repo}/{filename}"
    ModelRegistry(root).resolve(ref)
    return ref


def _linked_paths(link: Path, content: bytes) -> list[str]:
    """A seeded snapshot link, the repo blob entry behind it and the shared-store file."""
    repo_dir = next(p for p in link.parents if p.name == "snapshots").parent
    root = repo_dir.parent
    xet = hashlib.sha256(b"xet" + content).hexdigest()
    entry = repo_dir / "blobs" / hashlib.sha256(content).hexdigest()
    return [str(root / "blobs" / xet[:2] / xet), str(entry), str(link)]


def _copy(root: Path, filename: str, content: bytes, *, rev: str = _REV) -> Path:
    """A cache file as the layout without links holds it: a plain file in the snapshot."""
    path = _repo_dir(root) / "snapshots" / rev / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _copy_model(root: Path, filename: str, content: bytes) -> str:
    """Pull one model in the layout without links; return the ref."""
    registry = ModelRegistry(root)
    path = _copy(root, filename, content)
    note_transfer(root, path)
    registry.install(_REPO, filename, path, _record(_REPO, filename))
    return f"{_REPO}/{filename}"


def _record(repo: str, filename: str, fmt: ModelFormat = ModelFormat.GGUF) -> ModelManifest:
    return ModelManifest(
        hf_repo=repo,
        gguf_filename=filename,
        size_bytes=1,
        task=ModelTask.CHAT,
        downloaded_at="2026-01-01T00:00:00+00:00",
        format=fmt,
    )


def _files(root: Path) -> dict[str, int]:
    """Every file and link under *root*, by relative name, with its own size."""
    return {
        p.relative_to(root).as_posix(): p.lstat().st_size
        for p in root.rglob("*")
        if p.is_symlink() or p.is_file()
    }


def _used(root: Path) -> int:
    """Bytes of the regular files that hold model data."""
    return sum(
        p.lstat().st_size
        for p in root.rglob("*")
        if p.is_file() and not p.is_symlink() and p.read_bytes()[:4] == b"GGUF"
    )


def _payloads(root: Path) -> set[bytes]:
    return {
        p.read_bytes() for p in (root / "blobs").rglob("*") if p.is_file() and len(p.name) == 64
    }


@pytest.fixture
def root(tmp_path: Path) -> Path:
    models = tmp_path / "models"
    models.mkdir()
    return models


def _refuse_unlink(monkeypatch: pytest.MonkeyPatch, refused: Path) -> None:
    """Make the file system refuse to delete *refused*, as Windows does for an open file."""
    real = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if os.path.abspath(self) == os.path.abspath(refused):
            error = PermissionError(13, "The file is in use", str(self))
            error.winerror = 32  # type: ignore[attr-defined]  # sharing violation
            raise error
        real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)


class TestSharedStore:
    """The issue itself: the bytes live in the store at the root of the cache."""

    def test_remove_frees_the_bytes_and_reports_them(self, root: Path) -> None:
        ref = _install(root, _Q4, _weights("q4", 8192))
        before = _used(root)

        removed = ModelRegistry(root).remove(ref)

        assert removed == RemovedModel(8192)
        assert before - _used(root) == 8192
        assert _payloads(root) == set()
        assert not _repo_dir(root).exists()


class TestBareRepoName:
    """A removal by the repository name alone, the form a pull accepts."""

    @pytest.mark.parametrize("named", [_REPO, "Org/MODEL-gguf"])
    def test_the_one_installed_model_of_the_repository_is_removed(
        self, root: Path, named: str
    ) -> None:
        ref = _install(root, _Q4, _weights("q4", 8192))

        removed = ModelRegistry(root).remove(named)

        assert removed == RemovedModel(8192)
        assert not ModelRegistry(root).is_installed(ref)

    def test_several_installed_models_are_named_and_none_is_removed(self, root: Path) -> None:
        first = _install(root, _Q4, _weights("q4"))
        second = _install(root, _Q8, _weights("q8"))

        with pytest.raises(ValueError, match=f"{_REPO} holds several models: {first}, {second}\\."):
            ModelRegistry(root).remove(_REPO)

        assert ModelRegistry(root).is_installed(first)
        assert ModelRegistry(root).is_installed(second)


class TestBareRepoNameAcrossFormats:
    """A bare repository name counts the installed models of every format."""

    @staticmethod
    def _mlx(root: Path) -> str:
        path = _copy(root, "model.safetensors", b"mlx weights")
        note_transfer(root, path)
        record = _record(_REPO, "model.safetensors", ModelFormat.MLX)
        ModelRegistry(root).install(_REPO, "model.safetensors", path, record)
        return f"{_REPO}#mlx"

    def test_the_only_model_is_removed_in_any_format(self, root: Path) -> None:
        ref = self._mlx(root)

        assert ModelRegistry(root).remove(_REPO) is not None
        assert not ModelRegistry(root).is_installed(ref)

    def test_a_gguf_and_an_mlx_model_are_named_and_kept(self, root: Path) -> None:
        mlx = self._mlx(root)
        gguf = _install(root, _Q4, _weights("q4"))

        with pytest.raises(ValueError, match=f"{_REPO} holds several models: {mlx}, {gguf}\\."):
            ModelRegistry(root).remove(_REPO)

        assert ModelRegistry(root).is_installed(mlx)
        assert ModelRegistry(root).is_installed(gguf)

    def test_a_record_with_no_file_does_not_count(self, root: Path) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        ModelRegistry(root)._write_manifest(_record(_REPO, _Q8))

        assert ModelRegistry(root).remove(_REPO) is not None
        assert not ModelRegistry(root).is_installed(ref)


class TestSharedWeights:
    """Case 1: two repositories, or two revisions, that share a weights file."""

    def test_the_other_repository_keeps_the_shared_file(self, root: Path) -> None:
        content = _weights("same")
        ref = _install(root, _Q4, content)
        other = _install(root, _Q4, content, repo=_OTHER_REPO)

        removed = ModelRegistry(root).remove(ref)

        assert removed == RemovedModel(0)
        assert ModelRegistry(root).resolve(other).read_bytes() == content
        assert not _repo_dir(root).exists()
        assert ModelRegistry(root).remove(other) == RemovedModel(len(content))

    def test_two_models_on_one_blob_of_one_repository(self, root: Path) -> None:
        content = _weights("same")
        ref = _install(root, _Q4, content)
        other = _install(root, _Q8, content)

        removed = ModelRegistry(root).remove(ref)

        assert removed == RemovedModel(0)
        assert ModelRegistry(root).resolve(other).read_bytes() == content

    def test_every_revision_of_the_removed_file_goes_and_the_others_stay(self, root: Path) -> None:
        old, new, kept = _weights("old", 100), _weights("new", 200), _weights("kept", 300)
        ref = _install(root, _Q4, old)
        other = _install(root, _Q8, kept)
        _second_revision(root, _Q4, new, shared_with=(_Q8, kept))

        removed = ModelRegistry(root).remove(ref)

        assert removed == RemovedModel(300)
        assert ModelRegistry(root).resolve(other).read_bytes() == kept
        assert _payloads(root) == {kept}


def _second_revision(
    root: Path, filename: str, content: bytes, *, shared_with: tuple[str, bytes]
) -> None:
    """A newer snapshot of the repository: one changed file, one unchanged."""
    for name, data in ((filename, content), shared_with):
        _download(root, name, data, rev=_REV2)


class TestTwoQuantizations:
    """Case 2: two files of one repository installed as two models."""

    def test_the_other_quantization_and_the_projector_stay(self, root: Path) -> None:
        _download(root, _MMPROJ, _weights("proj", 500))
        ref = _install(root, _Q4, _weights("q4", 1000))
        other = _install(root, _Q8, _weights("q8", 2000))

        assert ModelRegistry(root).remove(ref) == RemovedModel(1000)

        assert ModelRegistry(root).resolve(other).read_bytes() == _weights("q8", 2000)
        assert _payloads(root) == {_weights("q8", 2000), _weights("proj", 500)}

    def test_the_projector_goes_with_the_last_model(self, root: Path) -> None:
        _download(root, _MMPROJ, _weights("proj", 500))
        ref = _install(root, _Q4, _weights("q4", 1000))

        assert ModelRegistry(root).remove(ref) == RemovedModel(1500)

        assert _payloads(root) == set()
        assert not _repo_dir(root).exists()


class TestInUse:
    """Case 3: a program holds the file."""

    def test_a_refused_delete_keeps_the_model_and_says_so(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        content = _weights("q4")
        ref = _install(root, _Q4, content)
        store = next(p for p in (root / "blobs").rglob("*") if len(p.name) == 64)
        before = _files(root)

        with monkeypatch.context() as held:
            _refuse_unlink(held, store)
            with pytest.raises(ModelRemoveError, match=f"(?s){store.name}.*remove it again"):
                ModelRegistry(root).remove(ref)

        assert set(before) <= set(_files(root))
        assert ModelRegistry(root).resolve(ref).read_bytes() == content
        assert ModelRegistry(root).remove(ref) == RemovedModel(len(content))
        assert _payloads(root) == set()

    @pytest.mark.skipif(os.name == "nt", reason="Windows refuses to delete an open file")
    def test_an_open_file_on_posix_is_removed_and_still_reads(self, root: Path) -> None:
        content = _weights("q4")
        ref = _install(root, _Q4, content)

        with ModelRegistry(root).resolve(ref).open("rb") as engine:
            assert ModelRegistry(root).remove(ref) == RemovedModel(len(content))
            assert engine.read() == content


class TestFolderSharedWithOtherPrograms:
    """Case 4: lilbee deletes only what a record of its own names."""

    def test_files_and_models_of_others_stay(self, root: Path) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        _seed_shared_store(root, _Q8, _weights("theirs"), repo=_REPO)
        _seed_shared_store(root, _Q4, _weights("foreign"), repo=_OTHER_REPO)
        notes = _repo_dir(root) / "notes.txt"
        notes.write_text("mine", encoding="utf-8")
        studio = root / "lmstudio-community" / "m" / "m.gguf"
        studio.parent.mkdir(parents=True)
        studio.write_bytes(_weights("studio"))
        theirs = set(_files(root))

        ModelRegistry(root).remove(ref)

        gone = theirs - set(_files(root))
        etag = hashlib.sha256(_weights("q4")).hexdigest()
        xet = hashlib.sha256(b"xet" + _weights("q4")).hexdigest()
        assert gone == {
            f"manifests/org--model-GGUF/{_Q4}.json",
            "manifests/org--model-GGUF/transfers",
            f"models--org--model-GGUF/snapshots/{_REV}/{_Q4}",
            f"models--org--model-GGUF/blobs/{etag}",
            f"blobs/{xet[:2]}/{xet}",
            f"blobs/{xet[:2]}/{xet}.refs",
        }
        assert notes.read_text(encoding="utf-8") == "mine"

    @pytest.mark.parametrize("name", ["lmstudio-community/m/m.gguf", "loose.gguf"])
    def test_a_file_without_a_record_is_not_a_model(self, root: Path, name: str) -> None:
        stranger = root / name
        stranger.parent.mkdir(parents=True, exist_ok=True)
        stranger.write_bytes(_weights("x"))
        manager = ModelManager(root, cfg, hf_client=make_hf_client(cfg))

        assert manager.remove(name) is None
        assert stranger.read_bytes() == _weights("x")


class TestConcurrentDownload:
    """Case 5: another process downloads into the same repository."""

    def test_a_partial_download_and_its_folder_stay(self, root: Path) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        partial = _repo_dir(root) / "blobs" / f"{'a' * 64}.incomplete"
        partial.write_bytes(b"half")

        ModelRegistry(root).remove(ref)

        assert partial.read_bytes() == b"half"
        assert (_repo_dir(root) / "refs" / "main").is_file()


class TestOldLayout:
    """Case 6: the bytes sit inside the folder of the repository."""

    @pytest.mark.parametrize("linked", [True, False], ids=["blob-and-link", "no-symlinks"])
    def test_the_bytes_go(self, root: Path, linked: bool) -> None:
        content = _weights("old", 700)
        snapshot = _repo_dir(root) / "snapshots" / _REV
        snapshot.mkdir(parents=True)
        if linked:
            blob = _repo_dir(root) / "blobs" / hashlib.sha256(content).hexdigest()
            blob.parent.mkdir()
            blob.write_bytes(content)
            (snapshot / _Q4).symlink_to(blob)
        else:
            (snapshot / _Q4).write_bytes(content)
        note_transfer(root, snapshot / _Q4)
        ref = f"{_REPO}/{_Q4}"
        ModelRegistry(root).resolve(ref)

        assert ModelRegistry(root).remove(ref) == RemovedModel(700)
        assert _used(root) == 0
        assert not _repo_dir(root).exists()


class TestLinksOutsideTheModelsFolder:
    """Case 7: a link out of the models folder is never followed for a delete."""

    def test_a_snapshot_link_out_loses_the_link_only(self, root: Path, tmp_path: Path) -> None:
        outside = tmp_path / "outside.gguf"
        outside.write_bytes(_weights("outside"))
        snapshot = _repo_dir(root) / "snapshots" / _REV
        snapshot.mkdir(parents=True)
        (snapshot / _Q4).write_bytes(_weights("q4"))
        ref = f"{_REPO}/{_Q4}"
        ModelRegistry(root).resolve(ref)
        (snapshot / _Q4).unlink()
        (snapshot / _Q4).symlink_to(outside)
        note_transfer(root, snapshot / _Q4)

        assert ModelRegistry(root).remove(ref) == RemovedModel(0)
        assert outside.read_bytes() == _weights("outside")

    def test_a_blob_link_out_loses_the_link_only(self, root: Path, tmp_path: Path) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        outside = tmp_path / "outside.gguf"
        outside.write_bytes(_weights("outside"))
        entry = _repo_dir(root) / "blobs" / hashlib.sha256(_weights("q4")).hexdigest()
        entry.unlink()
        entry.symlink_to(outside)

        ModelRegistry(root).remove(ref)

        assert outside.read_bytes() == _weights("outside")

    def test_a_link_that_loops_is_dropped_and_frees_nothing(self, root: Path) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        entry = _repo_dir(root) / "blobs" / hashlib.sha256(_weights("q4")).hexdigest()
        entry.unlink()
        entry.symlink_to(entry.name)

        assert ModelRegistry(root).remove(ref) == RemovedModel(0)
        assert not os.path.lexists(entry)
        assert ModelRegistry(root).get_manifest(ref) is None

    @pytest.mark.parametrize("part", ["", "snapshots", "blobs"])
    def test_a_linked_folder_out_is_not_entered(
        self, root: Path, tmp_path: Path, part: str
    ) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        folder = _repo_dir(root) / part
        moved = tmp_path / "elsewhere"
        folder.rename(moved)
        folder.symlink_to(moved)
        before = _files(moved)

        link = _repo_dir(root) / "snapshots" / _REV / _Q4
        kept = tuple(_linked_paths(link, _weights("q4")))

        assert ModelRegistry(root).remove(ref) == RemovedModel(0, kept)

        assert _files(moved) == before


class TestOddFolders:
    def test_a_file_that_is_no_ir_model_completes_nothing(self) -> None:
        names = {"notes.xml", "openvino_notes.txt"}
        assert with_whole_sets(names) == names

    def test_a_partial_set_names_the_files_that_complete_it(self) -> None:
        shard, pair = "a-00002-of-00002.safetensors", "openvino_model.xml"

        assert with_whole_sets([shard, pair]) == {
            shard,
            "a-00001-of-00002.safetensors",
            pair,
            "openvino_model.bin",
        }

    def test_a_model_that_lost_a_part_still_frees_the_rest(self, root: Path) -> None:
        snapshot = _repo_dir(root) / "snapshots" / _REV
        snapshot.mkdir(parents=True)
        shard = snapshot / "model-00002-of-00002.safetensors"
        for path in (shard, snapshot / "config.json"):
            path.write_bytes(b"data")
            note_transfer(root, path)
        record = _record(_REPO, "model-00001-of-00002.safetensors", ModelFormat.MLX)
        ModelRegistry(root)._write_manifest(record)

        assert ModelRegistry(root).remove(f"{_REPO}#mlx") == RemovedModel(8)
        assert not shard.exists()

    def test_a_revision_linked_out_is_not_entered(self, root: Path, tmp_path: Path) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        (outside / _Q4).write_bytes(_weights("outside"))
        revision = _repo_dir(root) / "snapshots" / _REV2
        revision.symlink_to(outside)
        note_transfer(root, revision / _Q4)

        assert ModelRegistry(root).remove(ref).kept_files == (str(revision / _Q4),)

        assert (outside / _Q4).read_bytes() == _weights("outside")

    def test_a_record_whose_folder_is_gone_is_removed(self, root: Path, tmp_path: Path) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        _repo_dir(root).rename(tmp_path / "moved-away")

        assert ModelRegistry(root).remove(ref) == RemovedModel(0)
        assert ModelRegistry(root).get_manifest(ref) is None

    @pytest.mark.parametrize(
        ("target", "plain"),
        [
            ("\\\\?\\UNC\\server\\share", "\\\\server\\share"),
            ("\\\\?\\C:\\models", "C:\\models"),
        ],
    )
    def test_a_windows_link_target_loses_its_prefix(
        self, monkeypatch: pytest.MonkeyPatch, target: str, plain: str
    ) -> None:
        monkeypatch.setattr(cache_delete.os, "readlink", lambda _path: target)

        assert cache_delete._plain_target(Path("link")) == plain


class TestRecordWithoutTheFolder:
    def test_a_file_the_snapshot_keeps_in_a_folder_is_freed(self, root: Path) -> None:
        _download(root, f"Q4/{_Q4}", _weights("q4", 900))
        record = _record(_REPO, _Q4)
        record.blob = hashlib.sha256(_weights("q4", 900)).hexdigest()
        ModelRegistry(root)._write_manifest(record)

        assert ModelRegistry(root).remove(f"{_REPO}/{_Q4}") == RemovedModel(900)
        assert _payloads(root) == set()
        assert not _repo_dir(root).exists()

    def test_a_file_lilbee_did_not_download_stays_and_is_named(self, root: Path) -> None:
        link = _seed_shared_store(root, f"Q4/{_Q4}", _weights("q4", 900), repo=_REPO)
        ModelRegistry(root)._write_manifest(_record(_REPO, _Q4))

        removed = ModelRegistry(root).remove(f"{_REPO}/{_Q4}")

        assert removed == RemovedModel(0, tuple(_linked_paths(link, _weights("q4", 900))))
        assert _payloads(root) == {_weights("q4", 900)}


class TestOtherSpellings:
    def test_a_record_that_shares_the_folder_keeps_its_files(self, root: Path) -> None:
        shouted = _REPO.upper()
        first, second = "model-00001-of-00002.gguf", "model-00002-of-00002.gguf"
        _download(root, second, _weights("two", 700))
        ref = _install(root, first, _weights("one", 1000))
        if not _repo_dir(root, shouted).exists():  # some file systems ignore letter case
            _repo_dir(root, shouted).symlink_to(_repo_dir(root))
        # Another file name, so this record does not replace the first where case is ignored.
        ModelRegistry(root)._write_manifest(_record(shouted, second))

        assert ModelRegistry(root).remove(ref) == RemovedModel(0)
        assert _payloads(root) == {_weights("one", 1000), _weights("two", 700)}

    def test_a_record_with_a_folder_of_its_own_protects_nothing_here(self, root: Path) -> None:
        shouted = _REPO.upper()
        ref = _install(root, _Q4, _weights("q4", 1000))
        if _repo_dir(root, shouted).exists():
            pytest.skip("this file system has one folder for both letter cases")
        _install(root, _Q4, _weights("other", 2000), repo=shouted)

        assert ModelRegistry(root).remove(ref) == RemovedModel(1000)
        assert _payloads(root) == {_weights("other", 2000)}

    def test_a_folderless_record_leaves_the_file_another_record_names(self, root: Path) -> None:
        _download(root, f"sub/{_Q4}", _weights("q4", 900))
        record = _record(_REPO, _Q4)
        record.blob = hashlib.sha256(_weights("q4", 900)).hexdigest()
        ModelRegistry(root)._write_manifest(record)
        ModelRegistry(root)._write_manifest(_record(_REPO, f"sub/{_Q4}"))

        ModelRegistry(root).remove(f"{_REPO}/{_Q4}")

        assert _payloads(root) == {_weights("q4", 900)}


class TestGapsOfTheMutationRun:
    def test_two_downloaded_projectors_both_go(self, root: Path) -> None:
        _download(root, _MMPROJ, _weights("proj", 500))
        _download(root, "mmproj-two.gguf", _weights("two", 700))
        ref = _install(root, _Q4, _weights("q4", 1000))

        assert ModelRegistry(root).remove(ref) == RemovedModel(2200)

    def test_a_ref_to_a_linked_revision_stays(self, root: Path, tmp_path: Path) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        theirs = tmp_path / "their-revision"
        theirs.mkdir()
        (_repo_dir(root) / "snapshots" / _REV2).symlink_to(theirs)
        pin = _repo_dir(root) / "refs" / "their-pin"
        pin.parent.mkdir(exist_ok=True)
        pin.write_text(_REV2, encoding="utf-8")

        ModelRegistry(root).remove(ref)

        assert pin.read_text(encoding="utf-8") == _REV2

    def test_the_kept_files_of_every_revision_are_named(self, root: Path) -> None:
        ref = _install(root, _Q4, _weights("q4", 1000))
        one = _seed_shared_store(root, _MMPROJ, _weights("proj"), repo=_REPO)
        two = _seed_shared_store(root, "mmproj-two.gguf", _weights("two"), repo=_REPO, rev=_REV2)

        removed = ModelRegistry(root).remove(ref)

        kept = _linked_paths(one, _weights("proj")) + _linked_paths(two, _weights("two"))
        assert removed == RemovedModel(1000, tuple(sorted(kept)))

    def test_the_library_log_is_open_again_after_a_removal(self, root: Path) -> None:
        library = logging.getLogger(cache_delete._LIBRARY_DELETE_LOGGER)

        ModelRegistry(root).remove(_install(root, _Q4, _weights("q4")))

        assert cache_delete._keep_for_debug not in library.filters

    def test_an_entry_that_is_already_gone_is_no_refusal(self, root: Path) -> None:
        assert cache_delete._unlink([root / "gone"]) is None

    def test_folders_are_the_same_by_identity(self, root: Path) -> None:
        one, other, link = root / "one", root / "other", root / "link"
        one.mkdir()
        other.mkdir()
        link.symlink_to(one)

        assert _same_folder(one, link)
        assert not _same_folder(one, other)
        assert not _same_folder(one, root / "gone")
        assert not _same_folder(root / "gone", one)

    def test_a_linked_repository_folder_is_not_pruned(self, root: Path) -> None:
        ref = _copy_model(root, _Q4, _weights("q4", 1000))
        branch = _repo_dir(root) / "refs" / "main"
        branch.parent.mkdir()
        branch.write_text(_REV, encoding="utf-8")
        # Inside the models folder, so the removal deletes through the link and reaches the prune.
        elsewhere = root / "elsewhere"
        _repo_dir(root).rename(elsewhere)
        _repo_dir(root).symlink_to(elsewhere)

        assert ModelRegistry(root).remove(ref) == RemovedModel(2000)

        assert _repo_dir(root).is_symlink()
        assert (elsewhere / "refs" / "main").is_file()

    def test_a_longer_name_of_another_record_protects_its_file(self, root: Path) -> None:
        content = _weights("q4", 900)
        _download(root, f"x/sub/{_Q4}", content)
        record = _record(_REPO, _Q4)
        record.blob = hashlib.sha256(content).hexdigest()
        ModelRegistry(root)._write_manifest(record)
        ModelRegistry(root)._write_manifest(_record(_REPO, f"sub/{_Q4}"))

        ModelRegistry(root).remove(f"{_REPO}/{_Q4}")

        assert _payloads(root) == {content}


class TestRefusedByTheLibrary:
    def test_an_error_from_the_blob_delete_keeps_the_model(
        self, root: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        before = set(_files(root))

        def read_only(_self: object) -> None:
            raise OSError(30, "Read-only file system")

        monkeypatch.setattr("huggingface_hub.DeleteCacheStrategy.execute", read_only)

        with pytest.raises(ModelRemoveError, match="remove it again"):
            ModelRegistry(root).remove(ref)

        assert set(_files(root)) == before
        assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []

    @pytest.mark.parametrize("weights", ["m.bin", "m.gguf", "m.safetensors"])
    def test_weights_go_last(
        self, root: Path, monkeypatch: pytest.MonkeyPatch, weights: str
    ) -> None:
        repo_dir = _repo_dir(root)
        repo_dir.mkdir()
        files = (repo_dir / weights, repo_dir / "z.json")
        for path in files:
            path.write_bytes(b"data")
        _refuse_unlink(monkeypatch, repo_dir / "z.json")

        with pytest.raises(ModelRemoveError):
            DeletionPlan(root, repo_dir, files, ()).execute(_REPO)

        assert (repo_dir / weights).is_file()

    def test_a_blob_the_library_leaves_in_a_writable_folder(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        monkeypatch.setattr("huggingface_hub.DeleteCacheStrategy.execute", lambda _self: None)

        with pytest.raises(ModelRemoveError, match="the file is still there"):
            ModelRegistry(root).remove(ref)


class TestHalfFailedDelete:
    """Case 8: the message tells the truth and a second run finishes."""

    def test_a_second_run_finishes(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        first, second = "m-00001-of-00002.gguf", "m-00002-of-00002.gguf"
        _download(root, second, _weights("two", 200))
        ref = _install(root, first, _weights("one", 100))
        link = _repo_dir(root) / "snapshots" / _REV / second

        with monkeypatch.context() as held:
            _refuse_unlink(held, link)
            with pytest.raises(ModelRemoveError, match=second):
                ModelRegistry(root).remove(ref)

        assert ModelRegistry(root).get_manifest(ref) is not None
        assert _payloads(root) == {_weights("one", 100), _weights("two", 200)}
        assert ModelRegistry(root).remove(ref) == RemovedModel(300)
        assert _payloads(root) == set()

    def test_an_incomplete_file_set_is_still_removed(self, root: Path) -> None:
        first, second = "m-00001-of-00002.gguf", "m-00002-of-00002.gguf"
        _download(root, second, _weights("two", 200))
        ref = _install(root, first, _weights("one", 100))
        (_repo_dir(root) / "snapshots" / _REV / second).unlink()

        assert ModelRegistry(root).remove(ref) == RemovedModel(300)
        assert _payloads(root) == set()


@pytest.fixture
def installed(tmp_path: Path) -> Iterator[tuple[Path, str]]:
    """One shared-store model in ``cfg.models_dir``, served by a real model manager."""
    root = cfg.models_dir
    root.mkdir(parents=True, exist_ok=True)
    ref = _install(root, _Q4, _weights("q4", 2 * 1024**2))
    manager = ModelManager(root, cfg, hf_client=make_hf_client(cfg))
    set_services(make_mock_services(model_manager=manager, registry=ModelRegistry(root)))
    yield root, ref
    set_services(None)


class TestEverySurface:
    """CLI, REST, MCP and the TUI reach the one delete and report the same space."""

    _FREED_GB = round(2 / 1024, 2)

    def _assert_gone(self, root: Path) -> None:
        assert _payloads(root) == set()
        assert not _repo_dir(root).exists()

    def test_cli(self, installed: tuple[Path, str]) -> None:
        from typer.testing import CliRunner

        from lilbee.cli.app import app

        root, ref = installed
        result = CliRunner().invoke(app, ["--json", "model", "rm", ref, "--yes"])

        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["freed_gb"] == self._FREED_GB
        self._assert_gone(root)

    async def test_rest(self, installed: tuple[Path, str]) -> None:
        from lilbee.server.handlers.models import models_delete

        root, ref = installed
        response = await models_delete(ref)

        assert (response.deleted, response.freed_gb) == (True, self._FREED_GB)
        self._assert_gone(root)

    def test_mcp(self, installed: tuple[Path, str]) -> None:
        from lilbee.mcp_server import model_rm

        root, ref = installed
        result = model_rm(ref)

        assert (result["deleted"], result["freed_gb"]) == (True, self._FREED_GB)
        self._assert_gone(root)

    async def test_terminal_app(self, installed: tuple[Path, str]) -> None:
        from tests.test_tui_screens import ChatTestApp

        root, ref = installed
        app = ChatTestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            with patch.object(app.screen, "notify") as notify:
                app.screen._handle_slash(f"/remove {ref}")
                while app.screen.workers:
                    await pilot.pause()
                await pilot.pause()

        assert [c.args[0] for c in notify.call_args_list] == [
            msg.CMD_REMOVE_SUCCESS.format(name=ref)
        ]
        self._assert_gone(root)


class TestEverySurfaceByRepoName:
    """CLI, REST, MCP and the TUI take the repository name alone, by the same rule."""

    def _two(self, root: Path) -> str:
        first = f"{_REPO}/{_Q4}"
        second = _install(root, _Q8, _weights("q8"))
        return f"{_REPO} holds several models: {first}, {second}. Remove one by its full name."

    def test_cli(self, installed: tuple[Path, str]) -> None:
        from typer.testing import CliRunner

        from lilbee.cli.app import app

        _, ref = installed
        result = CliRunner().invoke(app, ["model", "rm", _REPO, "--yes"])

        assert result.exit_code == 0, result.output
        assert ref in "".join(result.output.split())

    def test_cli_refuses_several(self, installed: tuple[Path, str]) -> None:
        from typer.testing import CliRunner

        from lilbee.cli.app import app

        root, _ = installed
        refusal = self._two(root)
        result = CliRunner().invoke(app, ["--json", "model", "rm", _REPO])

        assert result.exit_code == 1
        assert json.loads(result.output)["error"] == refusal

    async def test_rest_refuses_several(self, installed: tuple[Path, str]) -> None:
        from litestar.exceptions import HTTPException

        from lilbee.server.handlers.models import models_delete

        root, _ = installed
        refusal = self._two(root)
        with pytest.raises(HTTPException) as excinfo:
            await models_delete(_REPO)

        assert (excinfo.value.status_code, excinfo.value.detail) == (409, refusal)

    def test_mcp_refuses_several(self, installed: tuple[Path, str]) -> None:
        from lilbee.mcp_server import model_rm

        root, _ = installed
        refusal = self._two(root)

        assert refusal in str(model_rm(_REPO))

    async def test_terminal_app_refuses_several(self, installed: tuple[Path, str]) -> None:
        from tests.test_tui_screens import ChatTestApp

        root, ref = installed
        refusal = self._two(root)
        app = ChatTestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            with patch.object(app.screen, "notify") as notify:
                app.screen._handle_slash(f"/remove {_REPO}")
                while app.screen.workers:
                    await pilot.pause()
                await pilot.pause()

        assert [c.args[0] for c in notify.call_args_list] == [
            msg.CMD_REMOVE_FAILED.format(name=_REPO, error=refusal)
        ]
        assert ModelRegistry(root).is_installed(ref)


class TestTypedGgufByRepoName:
    """A typed ``#gguf`` on a repository name counts the GGUF models only, on every surface."""

    _NAMED = f"{_REPO}#gguf"

    @pytest.fixture
    def mlx_only(self) -> Iterator[tuple[Path, str]]:
        root = cfg.models_dir
        root.mkdir(parents=True, exist_ok=True)
        ref = TestBareRepoNameAcrossFormats._mlx(root)
        manager = ModelManager(root, cfg, hf_client=make_hf_client(cfg))
        set_services(make_mock_services(model_manager=manager, registry=ModelRegistry(root)))
        yield root, ref
        set_services(None)

    def test_cli(self, mlx_only: tuple[Path, str]) -> None:
        from typer.testing import CliRunner

        from lilbee.cli.app import app

        root, ref = mlx_only
        result = CliRunner().invoke(app, ["model", "rm", self._NAMED, "--yes"])

        assert result.exit_code == 1, result.output
        assert f"Not found: {self._NAMED}" in result.output
        assert ModelRegistry(root).is_installed(ref)

    def test_json(self, mlx_only: tuple[Path, str]) -> None:
        from typer.testing import CliRunner

        from lilbee.cli.app import app

        root, ref = mlx_only
        result = CliRunner().invoke(app, ["--json", "model", "rm", self._NAMED])

        assert result.exit_code == 1, result.output
        assert json.loads(result.output)["deleted"] is False
        assert ModelRegistry(root).is_installed(ref)

    async def test_rest(self, mlx_only: tuple[Path, str]) -> None:
        from lilbee.server.handlers.models import models_delete

        root, ref = mlx_only
        response = await models_delete(self._NAMED)

        assert (response.deleted, response.model) == (False, self._NAMED)
        assert ModelRegistry(root).is_installed(ref)

    def test_mcp(self, mlx_only: tuple[Path, str]) -> None:
        from lilbee.mcp_server import model_rm

        root, ref = mlx_only

        assert model_rm(self._NAMED)["deleted"] is False
        assert ModelRegistry(root).is_installed(ref)

    async def test_terminal_app(self, mlx_only: tuple[Path, str]) -> None:
        from tests.test_tui_screens import ChatTestApp

        root, ref = mlx_only
        app = ChatTestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            with patch.object(app.screen, "notify") as notify:
                app.screen._handle_slash(f"/remove {self._NAMED}")
                while app.screen.workers:
                    await pilot.pause()
                await pilot.pause()

        assert [c.args[0] for c in notify.call_args_list] == [
            msg.CMD_REMOVE_NOT_FOUND.format(name=self._NAMED)
        ]
        assert ModelRegistry(root).is_installed(ref)

    def test_the_gguf_model_goes_and_the_mlx_model_stays(self, root: Path) -> None:
        mlx = TestBareRepoNameAcrossFormats._mlx(root)
        gguf = _install(root, _Q4, _weights("q4"))

        assert ModelRegistry(root).remove(self._NAMED) is not None

        assert not ModelRegistry(root).is_installed(gguf)
        assert ModelRegistry(root).is_installed(mlx)

    def test_several_gguf_models_are_named_without_the_mlx_model(self, root: Path) -> None:
        mlx = TestBareRepoNameAcrossFormats._mlx(root)
        first = _install(root, _Q4, _weights("q4"))
        second = _install(root, _Q8, _weights("q8"))

        with pytest.raises(ValueError, match=f"holds several models: {first}, {second}\\."):
            ModelRegistry(root).remove(self._NAMED)

        assert ModelRegistry(root).is_installed(mlx)

    def test_showing_it_does_not_show_the_mlx_model(self, mlx_only: tuple[Path, str]) -> None:
        with pytest.raises(ModelNotFoundError, match="model not found"):
            show_model_data(self._NAMED)

    def test_a_role_does_not_take_the_mlx_model(self, mlx_only: tuple[Path, str]) -> None:
        with pytest.raises(ValueError, match="is not installed"):
            validate_model_task_assignment(
                "chat_model",
                self._NAMED,
                hf_client_for=lambda: make_hf_client(cfg),
                allow_bypass=False,
            )


class TestTerminalAppByRepoName:
    """The catalog delete key and `/remove` follow the one removal rule."""

    async def test_the_delete_key_removes_none_of_several(
        self, installed: tuple[Path, str]
    ) -> None:
        from lilbee.cli.tui.screens.catalog import CatalogScreen
        from tests.test_tui_screens import CatalogTestApp

        root, first = installed
        second = _install(root, _Q8, _weights("q8"))
        app = CatalogTestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            screen = CatalogScreen()
            app.push_screen(screen)
            await pilot.pause()
            await screen.workers.wait_for_complete()
            screen._installed_names = {_REPO, first, second}
            with (
                patch.object(screen, "_get_highlighted_model_name", return_value=_REPO),
                patch.object(screen, "notify") as notify,
            ):
                screen.set_focus(None)
                await pilot.press("d")
                await pilot.press("d")
                await screen.workers.wait_for_complete()
                await pilot.pause()

        said = [c.args[0] for c in notify.call_args_list]
        refusal = f"{_REPO} holds several models: {first}, {second}. Remove one by its full name."
        assert said[-1] == msg.CATALOG_DELETE_FAILED.format(error=refusal)
        assert msg.CATALOG_DELETED.format(name=_REPO) not in said
        assert ModelRegistry(root).is_installed(first)
        assert ModelRegistry(root).is_installed(second)

    async def test_the_delete_key_names_the_model_it_removed(
        self, installed: tuple[Path, str]
    ) -> None:
        from lilbee.cli.tui.screens.catalog import CatalogScreen
        from tests.test_tui_screens import CatalogTestApp

        root, ref = installed
        app = CatalogTestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            screen = CatalogScreen()
            app.push_screen(screen)
            await pilot.pause()
            await screen.workers.wait_for_complete()
            screen._installed_names = {_REPO, ref}
            with (
                patch.object(screen, "_get_highlighted_model_name", return_value=_REPO),
                patch.object(screen, "notify") as notify,
            ):
                screen.set_focus(None)
                await pilot.press("d")
                await pilot.press("d")
                await screen.workers.wait_for_complete()
                await pilot.pause()

        assert msg.CATALOG_DELETED.format(name=ref) in [c.args[0] for c in notify.call_args_list]
        assert not ModelRegistry(root).is_installed(ref)

    async def test_the_remove_command_names_the_model_it_removed(
        self, installed: tuple[Path, str]
    ) -> None:
        from tests.test_tui_screens import ChatTestApp

        _, ref = installed
        app = ChatTestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            with patch.object(app.screen, "notify") as notify:
                app.screen._handle_slash(f"/remove {_REPO}")
                while app.screen.workers:
                    await pilot.pause()
                await pilot.pause()

        assert [c.args[0] for c in notify.call_args_list] == [
            msg.CMD_REMOVE_SUCCESS.format(name=ref)
        ]


class TestKeptFilesAreNamed:
    """The command line and the terminal app name a file that stays in doubt."""

    def test_the_command_line_names_it(self, installed: tuple[Path, str]) -> None:
        from typer.testing import CliRunner

        from lilbee.cli.app import app

        root, ref = installed
        kept = _seed_shared_store(root, _MMPROJ, _weights("proj", 500), repo=_REPO)

        result = CliRunner().invoke(app, ["model", "rm", ref, "--yes"])

        assert result.exit_code == 0, result.output
        paths = "\n".join(_linked_paths(kept, _weights("proj", 500)))
        said = "".join(result.output.split())
        assert "".join(msg.CMD_REMOVE_KEPT_FILES.format(paths=paths).split()) in said

    async def test_the_terminal_app_names_it(self, installed: tuple[Path, str]) -> None:
        from tests.test_tui_screens import ChatTestApp

        root, ref = installed
        kept = _seed_shared_store(root, _MMPROJ, _weights("proj", 500), repo=_REPO)
        app = ChatTestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            with patch.object(app.screen, "notify") as notify:
                app.screen._handle_slash(f"/remove {ref}")
                while app.screen.workers:
                    await pilot.pause()
                await pilot.pause()

        assert [c.args[0] for c in notify.call_args_list] == [
            msg.CMD_REMOVE_SUCCESS.format(name=ref),
            msg.CMD_REMOVE_KEPT_FILES.format(
                paths="\n".join(_linked_paths(kept, _weights("proj", 500)))
            ),
        ]


def _nested_name(content: bytes) -> str:
    """The blob name lilbee 0.6.90 recorded for bytes of the shared store."""
    xet = hashlib.sha256(b"xet" + content).hexdigest()
    return f"{xet[:2]}/{xet}"


def _earlier_record(root: Path, filename: str, name: str, **changes: Any) -> None:
    record = replace(_record(_REPO, filename), size_bytes=4096, blob=name, **changes)
    ModelRegistry(root)._write_manifest(record)


def _earlier_version_model(root: Path) -> tuple[str, Path, tuple[str, ...]]:
    """A model as lilbee 0.6.90 leaves it: its own nested copy and no download record.

    Returns the ref, the copy and the full paths that a removal keeps.
    """
    content = _weights("q4")
    link = _seed_shared_store(root, _Q4, content, repo=_REPO, rev=_REV)
    copy = _repo_dir(root) / "blobs" / _nested_name(content)
    copy.parent.mkdir()
    copy.write_bytes(content)
    _earlier_record(root, _Q4, _nested_name(content))
    return f"{_REPO}/{_Q4}", copy, tuple(_linked_paths(link, content))


class TestModelOfAnEarlierVersion:
    """A removal deletes the copy lilbee made; each surface prints where the rest is."""

    def test_the_copy_goes_and_the_rest_stays(
        self, root: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        ref, copy, kept = _earlier_version_model(root)
        before = _files(root)

        assert ModelRegistry(root).remove(ref) == RemovedModel(4096, kept)

        gone = set(before) - set(_files(root))
        assert gone == {copy.relative_to(root).as_posix(), f"manifests/org--model-GGUF/{_Q4}.json"}
        assert not copy.parent.exists()
        assert "outside models_dir" not in caplog.text

    def test_a_copy_of_a_shard_goes_too(self, root: Path) -> None:
        ref, copy, _ = _earlier_version_model(root)
        shard = _repo_dir(root) / "blobs" / _nested_name(b"shard")
        shard.parent.mkdir(exist_ok=True)
        shard.write_bytes(b"12345")
        _earlier_record(
            root, _Q4, _nested_name(_weights("q4")), shard_blobs=[_nested_name(b"shard")]
        )

        removed = ModelRegistry(root).remove(ref)

        assert removed is not None and removed.freed_bytes == 4096 + 5
        assert not shard.exists() and not copy.exists()

    def test_a_model_found_in_the_cache_keeps_every_file(self, root: Path) -> None:
        content = _weights("q4")
        link = _seed_shared_store(root, _Q4, content, repo=_REPO)
        _earlier_record(root, _Q4, _nested_name(content))
        before = set(_files(root))

        removed = ModelRegistry(root).remove(f"{_REPO}/{_Q4}")

        assert removed == RemovedModel(0, tuple(_linked_paths(link, content)))
        assert before - set(_files(root)) == {f"manifests/org--model-GGUF/{_Q4}.json"}

    def test_a_copy_that_another_model_names_stays(self, root: Path) -> None:
        ref, copy, _ = _earlier_version_model(root)
        _download(root, _Q8, _weights("q8"))
        _earlier_record(root, _Q8, _nested_name(_weights("q4")))

        ModelRegistry(root).remove(ref)

        assert copy.read_bytes() == _weights("q4")

    def test_a_link_at_the_nested_path_stays(self, root: Path) -> None:
        ref, copy, _ = _earlier_version_model(root)
        target = _repo_dir(root) / "blobs" / "theirs"
        copy.replace(target)
        copy.symlink_to(os.path.join("..", "theirs"))

        removed = ModelRegistry(root).remove(ref)

        assert copy.is_symlink() and target.is_file()
        assert removed is not None and {str(copy), str(target)} <= set(removed.kept_files)

    def test_a_folder_that_leaves_the_blobs_folder_keeps_its_file(
        self, root: Path, tmp_path: Path
    ) -> None:
        ref, copy, _ = _earlier_version_model(root)
        outside = tmp_path / "elsewhere"
        copy.parent.rename(outside)
        copy.parent.symlink_to(outside)

        removed = ModelRegistry(root).remove(ref)

        assert (outside / copy.name).read_bytes() == _weights("q4")
        assert removed is not None and str(copy) in removed.kept_files

    def test_a_folder_at_the_nested_path_stays(self, root: Path) -> None:
        ref, copy, _ = _earlier_version_model(root)
        copy.unlink()
        copy.mkdir()
        (copy / "inner").write_bytes(b"theirs")

        ModelRegistry(root).remove(ref)

        assert (copy / "inner").read_bytes() == b"theirs"

    @pytest.mark.parametrize(
        "name",
        [
            f"ab/{'c' * 64}",
            f"ab/ab{'c' * 10}",
            f"ab/ab{'z' * 62}",
            f"cd/ab/ab{'c' * 62}",
        ],
        ids=["other-prefix", "short", "not-hex", "deeper"],
    )
    def test_a_file_of_another_name_form_stays(self, root: Path, name: str) -> None:
        ref, _, _ = _earlier_version_model(root)
        other = _repo_dir(root) / "blobs" / name
        other.parent.mkdir(parents=True, exist_ok=True)
        other.write_bytes(b"theirs")
        _earlier_record(root, _Q4, name)

        ModelRegistry(root).remove(ref)

        assert other.read_bytes() == b"theirs"

    def test_a_copy_that_the_model_does_not_name_stays(self, root: Path) -> None:
        name = _nested_name(b"theirs")
        other = _repo_dir(root) / "blobs" / name
        other.parent.mkdir(parents=True)
        other.write_bytes(b"theirs")
        link = _repo_dir(root) / "snapshots" / _REV / _Q4
        link.parent.mkdir(parents=True)
        link.symlink_to(os.path.relpath(other, link.parent))
        note_transfer(root, link)
        ModelRegistry(root)._write_manifest(_record(_REPO, _Q4))

        ModelRegistry(root).remove(f"{_REPO}/{_Q4}")

        assert other.read_bytes() == b"theirs"

    def test_the_command_line(self, root: Path) -> None:
        from typer.testing import CliRunner

        from lilbee.cli.app import app

        ref, _, kept = _earlier_version_model(root)

        result = CliRunner().invoke(app, ["model", "rm", ref, "--yes"])

        assert result.exit_code == 0, result.output
        notice = msg.CMD_REMOVE_KEPT_FILES.format(paths="\n".join(kept))
        assert "".join(notice.split()) in "".join(result.output.split())

    def test_json(self, root: Path) -> None:
        from typer.testing import CliRunner

        from lilbee.cli.app import app

        ref, _, kept = _earlier_version_model(root)

        result = CliRunner().invoke(app, ["--json", "model", "rm", ref, "--yes"])

        assert json.loads(result.output)["kept_files"] == list(kept)

    def test_mcp(self, root: Path) -> None:
        from lilbee.mcp_server import model_rm

        ref, _, kept = _earlier_version_model(root)

        assert model_rm(ref)["kept_files"] == list(kept)

    async def test_http(self, root: Path) -> None:
        from lilbee.server.handlers.models import models_delete

        ref, _, kept = _earlier_version_model(root)

        assert (await models_delete(ref, source="native")).kept_files == list(kept)

    async def test_terminal_app(self, root: Path) -> None:
        from tests.test_tui_screens import ChatTestApp

        ref, _, kept = _earlier_version_model(root)
        app = ChatTestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            with patch.object(app.screen, "notify") as notify:
                app.screen._handle_slash(f"/remove {ref}")
                while app.screen.workers:
                    await pilot.pause()
                await pilot.pause()

        assert notify.call_args_list[-1].args[0] == msg.CMD_REMOVE_KEPT_FILES.format(
            paths="\n".join(kept)
        )


class TestDownloadInProgress:
    """No folder of a repository goes while a download holds its lock."""

    def _lock(self, root: Path) -> Path:
        lock = root / ".locks" / _repo_dir(root).name / "0123.lock"
        lock.parent.mkdir(parents=True)
        lock.touch()
        return lock

    def test_the_folders_stay_while_the_lock_is_held(self, root: Path) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        revision = _repo_dir(root) / "snapshots" / _REV

        with FileLock(self._lock(root)):
            assert ModelRegistry(root).remove(ref) == RemovedModel(4096)

        assert revision.is_dir()
        assert (_repo_dir(root) / "refs" / "main").is_file()

    def test_a_lock_file_that_nothing_holds_does_not_count(self, root: Path) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        self._lock(root)

        ModelRegistry(root).remove(ref)

        assert not _repo_dir(root).exists()

    def test_a_lock_that_cannot_be_probed_counts_as_held(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        self._lock(root)
        monkeypatch.setattr(cache_delete.FileLock, "acquire", _no_flock)

        ModelRegistry(root).remove(ref)

        assert _repo_dir(root).is_dir()


def _no_flock(*_args: object, **_kwargs: object) -> None:
    raise NotImplementedError


class TestBlobOfAnEarlierRevision:
    def test_a_kept_file_of_any_revision_holds_its_blob(self, root: Path) -> None:
        first, second = "m-00001-of-00002.gguf", "m-00002-of-00002.gguf"
        _download(root, second, _weights("two", 200))
        ref = _install(root, first, _weights("one", 100))
        _seed_shared_store(root, "mine-a.gguf", _weights("one", 100), repo=_REPO, rev=_REV)
        _seed_shared_store(root, "mine-b.gguf", _weights("two", 200), repo=_REPO, rev=_REV2)

        assert ModelRegistry(root).remove(ref) == RemovedModel(0)

        snapshots = _repo_dir(root) / "snapshots"
        assert (snapshots / _REV / "mine-a.gguf").read_bytes() == _weights("one", 100)
        assert (snapshots / _REV2 / "mine-b.gguf").read_bytes() == _weights("two", 200)


class TestFileSystemRefusals:
    """A permission fault prints one sentence with the file and the reason."""

    def _read_only_record(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        record = next((root / "manifests").rglob("*.json"))
        real = Path.unlink

        def unlink(self: Path, missing_ok: bool = False) -> None:
            if self == record:
                raise PermissionError(13, "Permission denied", str(self))
            real(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", unlink)
        return record

    @pytest.mark.parametrize("json_mode", [True, False])
    def test_the_command_line_says_the_file_and_the_reason(
        self, installed: tuple[Path, str], monkeypatch: pytest.MonkeyPatch, json_mode: bool
    ) -> None:
        from typer.testing import CliRunner

        from lilbee.cli.app import app

        root, ref = installed
        record = self._read_only_record(root, monkeypatch)
        args = ["model", "rm", ref, "--yes"]

        result = CliRunner().invoke(app, ["--json", *args] if json_mode else args)

        assert result.exit_code == 1
        said = json.loads(result.output)["error"] if json_mode else result.output
        said = "".join(said.split())
        assert "".join(f"Could not delete {record} of {ref}: Permission denied.".split()) in said
        assert "Stoptheprogram" not in said

    @pytest.mark.parametrize("folder", ["snapshots", "blobs"])
    def test_a_permission_fault_logs_no_warning(
        self,
        root: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        folder: str,
    ) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        real = Path.unlink

        def unlink(self: Path, missing_ok: bool = False) -> None:
            if self.is_relative_to(_repo_dir(root) / folder):
                raise PermissionError(13, "Permission denied", str(self))
            real(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", unlink)
        real_remove = os.remove

        def remove(path: str | Path) -> None:
            if Path(path).is_relative_to(_repo_dir(root) / folder):
                raise PermissionError(13, "Permission denied", str(path))
            real_remove(path)

        monkeypatch.setattr(os, "remove", remove)
        caplog.set_level("DEBUG")

        with pytest.raises(ModelRemoveError):
            ModelRegistry(root).remove(ref)

        assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []
        assert any(r.exc_info for r in caplog.records)

    def test_a_permission_fault_names_no_program(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        link = _repo_dir(root) / "snapshots" / _REV / _Q4
        real = Path.unlink

        def unlink(self: Path, missing_ok: bool = False) -> None:
            if self == link:
                raise PermissionError(13, "Permission denied", str(self))
            real(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", unlink)

        with pytest.raises(ModelRemoveError) as refused:
            ModelRegistry(root).remove(ref)

        assert str(refused.value) == f"Could not delete {link} of {ref}: Permission denied."

    def test_a_refused_weight_without_rights_names_no_program(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ref = _install(root, _Q4, _weights("q4"))
        monkeypatch.setattr("huggingface_hub.DeleteCacheStrategy.execute", lambda _self: None)
        monkeypatch.setattr(cache_delete.os, "access", lambda *_args: False)

        with pytest.raises(ModelRemoveError) as refused:
            ModelRegistry(root).remove(ref)

        assert str(refused.value).endswith("Permission denied.")

    def test_a_record_folder_that_cannot_be_read(
        self, installed: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _root, ref = installed

        def unreadable(_self: ModelRegistry, _ref: str) -> str:
            raise PermissionError(13, "Permission denied", "manifests")

        monkeypatch.setattr(ModelRegistry, "installed_ref", unreadable)

        with pytest.raises(ModelRemoveError, match=r"manifests of .*: Permission denied"):
            remove_model_data(ref)


class TestLayoutWithoutLinks:
    """The layout Windows writes without the link right: plain files, no store."""

    def test_two_models_and_a_projector(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        projector = _copy(root, _MMPROJ, _weights("proj", 500))
        note_transfer(root, projector)
        ref = _copy_model(root, _Q4, _weights("q4", 1000))
        other = _copy_model(root, _Q8, _weights("q8", 2000))
        weights = _repo_dir(root) / "snapshots" / _REV / _Q4
        blob = _repo_dir(root) / "blobs" / hashlib.sha256(_weights("q4", 1000)).hexdigest()

        with monkeypatch.context() as held:
            _refuse_unlink(held, weights)
            with pytest.raises(ModelRemoveError, match="remove it again"):
                ModelRegistry(root).remove(ref)

        assert ModelRegistry(root).remove(ref) == RemovedModel(2000)
        assert not weights.exists()
        assert not blob.exists()
        assert projector.is_file()
        assert ModelRegistry(root).remove(other) == RemovedModel(4500)
        assert not _repo_dir(root).exists()

    def test_another_programs_file_of_the_same_name_stays(self, root: Path) -> None:
        ref = _copy_model(root, _Q4, _weights("q4", 1000))
        theirs = _copy(root, f"BF16/{_Q4}", _weights("bf16", 2000))
        (_repo_dir(root) / "snapshots" / _REV / _Q4).unlink()

        ModelRegistry(root).remove(ref)

        assert theirs.read_bytes() == _weights("bf16", 2000)
