"""Removing a model that lilbee 0.6.90 downloaded: it left a manifest and no download record."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from huggingface_hub import DeleteCacheStrategy

from lilbee.catalog.transfers import note_transfer
from lilbee.catalog.types import ModelFormat
from lilbee.cli.tui import messages as msg
from lilbee.core.config import cfg
from lilbee.core.system import canonical_models_dir, is_own_models_dir
from lilbee.modelhub.cache_delete import ModelRemoveError
from lilbee.modelhub.registry import ModelRegistry, RemovedModel
from tests.conftest import HOME_VARIABLES
from tests.test_model_remove_safety import (
    _MMPROJ,
    _OTHER_REPO,
    _Q4,
    _Q8,
    _REPO,
    _REV,
    _REV2,
    _files,
    _nested_name,
    _record,
    _refuse_unlink,
    _repo_dir,
    _weights,
)
from tests.test_registry import _seed_shared_store

_REF = f"{_REPO}/{_Q4}"
_LAYOUTS = ["links", "plain"]
_FIRST, _SECOND = "m-00001-of-00002.gguf", "m-00002-of-00002.gguf"
both_layouts = pytest.mark.parametrize("layout", _LAYOUTS)


@pytest.fixture
def own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """lilbee's own models folder, below a home folder of the test."""
    for name in HOME_VARIABLES:
        monkeypatch.setenv(name, str(tmp_path / "home"))
    root = canonical_models_dir()
    assert root.is_relative_to(tmp_path)
    root.mkdir(parents=True)
    return root.resolve()


@pytest.fixture
def other(own: Path, tmp_path: Path) -> Path:
    """A models folder that is not lilbee's own one."""
    root = tmp_path.resolve() / "hub"
    root.mkdir()
    return root


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _blob(root: Path, content: bytes) -> Path:
    return _repo_dir(root) / "blobs" / _sha(content)


def _entry(
    root: Path, name: str, content: bytes, *, layout: str = "links", rev: str = _REV
) -> Path:
    """One cached file: a flat blob with a link to it, or a plain snapshot file."""
    path = _repo_dir(root) / "snapshots" / rev / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if layout == "plain":
        path.write_bytes(content)
    else:
        blob = _blob(root, content)
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(content)
        path.symlink_to(os.path.relpath(blob, path.parent))
    refs = _repo_dir(root) / "refs" / "main"
    refs.parent.mkdir(parents=True, exist_ok=True)
    refs.write_text(rev, encoding="utf-8")
    return path


def _manifest(root: Path, name: str, content: bytes, shards: tuple[bytes, ...] = ()) -> None:
    record = replace(
        _record(_REPO, name),
        size_bytes=len(content),
        blob=_sha(content),
        shard_blobs=[_sha(shard) for shard in shards],
    )
    ModelRegistry(root)._write_manifest(record)


def _older(root: Path, name: str, content: bytes, *, layout: str = "links") -> Path:
    """A model as 0.6.90 leaves it: a link and its blob, or a plain file and a copy of it."""
    path = _entry(root, name, content, layout=layout)
    blob = _blob(root, content)
    blob.parent.mkdir(exist_ok=True)
    blob.write_bytes(content)
    _manifest(root, name, content)
    return path


def _remove(root: Path, ref: str = _REF) -> tuple[RemovedModel, set[str]]:
    """Remove *ref*; return the answer and each cache file that is gone."""
    before = set(_files(root))
    removed = ModelRegistry(root).remove(ref)
    assert removed is not None
    gone = before - set(_files(root))
    return removed, {name for name in gone if not name.startswith("manifests/")}


def _names(root: Path, *paths: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in paths}


class TestOwnFolder:
    @both_layouts
    def test_every_byte_of_the_model_goes(self, own: Path, layout: str) -> None:
        content = _weights("q4")
        _older(own, _Q4, content, layout=layout)

        removed, _ = _remove(own)

        assert removed == RemovedModel(len(content) * (2 if layout == "plain" else 1))
        assert _files(own) == {}
        assert not _repo_dir(own).exists()

    @both_layouts
    def test_an_old_model_goes_after_a_new_pull_of_the_repository(
        self, own: Path, layout: str
    ) -> None:
        old, new = _weights("q4"), _weights("q8")
        entry = _older(own, _Q4, old, layout=layout)
        fresh = _older(own, _Q8, new, layout=layout)
        note_transfer(own, fresh)

        removed, gone = _remove(own)

        assert removed.kept_files == ()
        assert gone == _names(own, entry, _blob(own, old))
        assert fresh.read_bytes() == _blob(own, new).read_bytes() == new

    def test_a_blob_that_another_entry_links_to_stays(self, own: Path) -> None:
        content = _weights("q4")
        entry = _older(own, _Q4, content)
        theirs = _entry(own, "theirs.gguf", content)

        removed, gone = _remove(own)

        assert (removed.freed_bytes, gone) == (0, _names(own, entry))
        assert theirs.read_bytes() == content

    def test_a_link_with_another_spelling_of_the_folder_holds_its_blob(
        self, own: Path, tmp_path: Path
    ) -> None:
        content = _weights("q4")
        _older(own, _Q4, content)
        alias = tmp_path / "alias"
        alias.symlink_to(own)
        theirs = _repo_dir(own) / "snapshots" / _REV2 / "theirs.gguf"
        theirs.parent.mkdir()
        theirs.symlink_to(_blob(alias, content))

        _remove(own)

        assert theirs.read_bytes() == content

    def test_a_shared_blob_keeps_the_entry_that_the_old_version_kept(self, own: Path) -> None:
        content = _weights("same")
        kept = _entry(own, _Q4, content, rev=_REV2)
        picked = _older(own, _Q4, content)
        _older(own, _Q8, content)

        removed, gone = _remove(own)

        assert gone == _names(own, picked)
        assert removed.kept_files == tuple(sorted(map(str, (kept, _blob(own, content)))))

    @both_layouts
    def test_a_blob_that_another_manifest_names_stays(self, own: Path, layout: str) -> None:
        content = _weights("same")
        entry = _older(own, _Q4, content, layout=layout)
        sibling = _older(own, _Q8, content, layout=layout)

        _, gone = _remove(own)

        assert gone == _names(own, entry)
        assert sibling.read_bytes() == _blob(own, content).read_bytes() == content

    @both_layouts
    def test_an_older_revision_of_the_file_stays(self, own: Path, layout: str) -> None:
        old, new = _weights("old"), _weights("new")
        first = _entry(own, _Q4, old, layout=layout, rev=_REV2)
        entry = _older(own, _Q4, new, layout=layout)
        _older(own, _Q8, _weights("q8"), layout=layout)

        removed, gone = _remove(own)

        assert gone == _names(own, entry, _blob(own, new))
        assert first.read_bytes() == old
        assert str(first) in removed.kept_files

    def test_every_link_to_the_blob_of_the_manifest_goes(self, own: Path) -> None:
        content = _weights("q4")
        first = _entry(own, _Q4, content, rev=_REV2)
        entry = _older(own, _Q4, content)

        removed, gone = _remove(own)

        assert {*_names(own, first, entry, _blob(own, content))} <= gone
        assert removed == RemovedModel(len(content))

    def test_a_model_of_another_format_stays(self, own: Path) -> None:
        weights = _entry(own, "model.safetensors", b"weights")
        ModelRegistry(own)._write_manifest(
            replace(
                _record(_REPO, "model.safetensors", ModelFormat.MLX),
                size_bytes=7,
                blob=_sha(b"weights"),
            )
        )

        removed, gone = _remove(own, f"{_REPO}#mlx")

        assert gone == set()
        assert str(weights) in removed.kept_files

    def test_a_link_to_a_file_of_the_user_stays(self, own: Path) -> None:
        content = _weights("mine")
        mine = own / "mine.gguf"
        mine.write_bytes(content)
        entry = _repo_dir(own) / "snapshots" / _REV / _Q4
        entry.parent.mkdir(parents=True)
        entry.symlink_to(os.path.relpath(mine, entry.parent))
        _blob(own, content).parent.mkdir()
        _blob(own, content).write_bytes(content)
        _manifest(own, _Q4, content)

        removed, gone = _remove(own)

        assert gone == _names(own, _blob(own, content))
        assert removed.kept_files == tuple(sorted(map(str, (mine, entry))))

    @pytest.mark.parametrize("part", ["entry", "blob"])
    def test_a_link_out_of_the_models_folder_stays(
        self, own: Path, tmp_path: Path, part: str
    ) -> None:
        content = _weights("q4")
        entry = _older(own, _Q4, content)
        outside = tmp_path / "outside.gguf"
        outside.write_bytes(content)
        link = entry if part == "entry" else _blob(own, content)
        link.unlink()
        link.symlink_to(outside)

        removed, _ = _remove(own)

        assert outside.read_bytes() == content
        assert link.is_symlink()
        assert str(outside) in removed.kept_files

    def test_a_link_that_loops_is_no_error(self, own: Path) -> None:
        content = _weights("q4")
        entry = _older(own, _Q4, content)
        entry.unlink()
        entry.symlink_to(entry.name)

        removed, gone = _remove(own)

        assert removed.freed_bytes == len(content)
        assert gone == _names(own, _blob(own, content))

    @pytest.mark.parametrize("part", ["", "blobs", "snapshots", f"snapshots/{_REV}"])
    @both_layouts
    def test_nothing_goes_from_a_folder_that_is_a_link(
        self, own: Path, part: str, layout: str
    ) -> None:
        _older(own, _Q4, _weights("q4"), layout=layout)
        folder = _repo_dir(own) / part
        folder.rename(own / "kept")
        folder.symlink_to(own / "kept")
        before = _files(own / "kept")

        _remove(own)

        assert _files(own / "kept") == before

    def test_another_letter_case_of_the_repository_keeps_its_file(self, own: Path) -> None:
        shouted = _REPO.upper()
        content = _weights("q4")
        _older(own, _Q4, content)
        if not _repo_dir(own, shouted).exists():  # some file systems ignore letter case
            _repo_dir(own, shouted).symlink_to(_repo_dir(own))
        # Another file name, so this record does not replace the first where case is ignored.
        ModelRegistry(own)._write_manifest(
            replace(_record(shouted, _Q8), size_bytes=len(content), blob=_sha(content))
        )

        _remove(own)

        assert _blob(own, content).read_bytes() == content


class TestNameWithoutItsFolder:
    """An old manifest can hold a file name without the subfolder of the file."""

    def test_only_the_link_to_the_bytes_of_the_manifest_goes(self, own: Path) -> None:
        mine, theirs = _weights("mine"), _weights("theirs")
        entry = _entry(own, f"x/{_Q4}", mine)
        stays = _entry(own, f"y/{_Q4}", theirs)
        _manifest(own, _Q4, mine)
        _older(own, _Q8, _weights("q8"))

        _, gone = _remove(own)

        assert gone == _names(own, entry, _blob(own, mine))
        assert stays.read_bytes() == theirs

    @pytest.mark.parametrize("same", [True, False])
    def test_a_plain_file_goes_only_with_the_bytes_of_the_manifest(
        self, own: Path, same: bool
    ) -> None:
        content = _weights("mine")
        found = _weights("mine" if same else "theirs")
        entry = _entry(own, f"x/{_Q4}", found, layout="plain")
        _manifest(own, _Q4, content)

        removed, _ = _remove(own)

        assert entry.exists() is not same
        assert removed.kept_files == (() if same else (str(entry),))


class TestSplitModel:
    @both_layouts
    @pytest.mark.parametrize("digests", [True, False], ids=["digests", "no-digests"])
    def test_every_shard_goes(self, own: Path, layout: str, digests: bool) -> None:
        one, two = _weights("one", 100), _weights("two", 200)
        _entry(own, _SECOND, two, layout=layout)
        _older(own, _FIRST, one, layout=layout)
        _manifest(own, _FIRST, one, (two,) if digests else ())
        other_quant = _older(own, _Q8, _weights("q8"), layout=layout)

        removed, _ = _remove(own, f"{_REPO}/{_FIRST}")

        assert removed == RemovedModel(300 if layout == "links" else 400)
        assert not _blob(own, one).exists() and not _blob(own, two).exists()
        assert other_quant.is_file()

    def test_a_shard_of_another_revision_without_a_digest_stays(self, own: Path) -> None:
        one, two = _weights("one"), _weights("two")
        far = _entry(own, _SECOND, two, rev=_REV2)
        _older(own, _FIRST, one)

        removed, _ = _remove(own, f"{_REPO}/{_FIRST}")

        assert removed.freed_bytes == len(one)
        assert str(far) in removed.kept_files

    def test_a_missing_first_shard_leaves_the_others(self, own: Path) -> None:
        second = _entry(own, _SECOND, _weights("two"))
        _manifest(own, _FIRST, _weights("one"))

        removed, gone = _remove(own, f"{_REPO}/{_FIRST}")

        assert gone == set()
        assert str(second) in removed.kept_files

    def test_a_shard_blob_that_the_record_names_stays(self, own: Path) -> None:
        two = _weights("two")
        second = _entry(own, _SECOND, two)
        _older(own, _FIRST, _weights("one"))
        fresh = _entry(own, "fresh.gguf", two, rev=_REV2)
        note_transfer(own, fresh)
        fresh.unlink()
        _entry(own, "main.gguf", _weights("main"))

        removed, _ = _remove(own, f"{_REPO}/{_FIRST}")

        assert second.read_bytes() == two
        assert str(second) in removed.kept_files


class TestProjector:
    @both_layouts
    def test_it_goes_with_the_last_model(self, own: Path, layout: str) -> None:
        _entry(own, _MMPROJ, _weights("proj", 500), layout=layout)
        _older(own, _Q4, _weights("q4", 1000), layout=layout)

        removed, _ = _remove(own)

        assert removed == RemovedModel(1500 if layout == "links" else 2500)
        assert not _repo_dir(own).exists()

    def test_it_stays_for_another_model(self, own: Path) -> None:
        projector = _entry(own, _MMPROJ, _weights("proj"))
        _older(own, _Q8, _weights("q8"))
        _older(own, _Q4, _weights("q4"))

        _remove(own)

        assert projector.read_bytes() == _weights("proj")

    def test_one_that_the_new_version_downloaded_does_not_hold_the_old_model(
        self, own: Path
    ) -> None:
        note_transfer(own, _entry(own, _MMPROJ, _weights("proj", 500)))
        _older(own, _Q4, _weights("q4", 1000))

        assert _remove(own)[0] == RemovedModel(1500)

    def test_one_that_changed_since_the_download_stays(self, own: Path) -> None:
        projector = _entry(own, _MMPROJ, _weights("proj"), layout="plain")
        note_transfer(own, projector)
        os.utime(projector, ns=(1, 1))
        _older(own, _Q4, _weights("q4"))

        removed, _ = _remove(own)

        assert removed.kept_files == (str(projector),)
        assert projector.is_file()

    def test_a_link_out_stays(self, own: Path, tmp_path: Path) -> None:
        outside = tmp_path / "outside.gguf"
        outside.write_bytes(_weights("proj"))
        _older(own, _Q4, _weights("q4"))
        link = _repo_dir(own) / "snapshots" / _REV / _MMPROJ
        link.symlink_to(outside)

        removed, _ = _remove(own)

        assert link.is_symlink()
        assert removed.kept_files == tuple(sorted(map(str, (link, outside))))


class TestRecord:
    def test_a_link_put_back_that_it_does_not_name_gets_no_line(
        self, own: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        content = _weights("q4")
        projector = _entry(own, _MMPROJ, _weights("proj"))
        entry = _older(own, _Q4, content)
        note_transfer(own, projector)
        record = own / "manifests" / "org--model-GGUF" / "transfers"
        before = record.read_text(encoding="utf-8").splitlines()
        # The blobs stay after every link is gone, so both links come back in any order.
        monkeypatch.setattr(DeleteCacheStrategy, "execute", lambda _strategy: None)

        with pytest.raises(ModelRemoveError):
            ModelRegistry(own).remove(_REF)

        assert entry.is_symlink() and projector.is_symlink()
        added = record.read_text(encoding="utf-8").splitlines()[len(before) :]
        names = [line.partition(" ")[2] for line in added]
        ours = [projector, _blob(own, _weights("proj"))]
        assert names == [path.relative_to(_repo_dir(own)).as_posix() for path in ours]

    @both_layouts
    def test_a_recorded_file_that_changed_stays(self, own: Path, layout: str) -> None:
        entry = _older(own, _Q4, _weights("q4"), layout=layout)
        note_transfer(own, entry)
        recorded = entry.lstat().st_mtime_ns
        while entry.lstat().st_mtime_ns == recorded:
            entry.unlink()
            _entry(own, _Q4, _weights("q4"), layout=layout)

        removed, gone = _remove(own)

        assert _names(own, entry).isdisjoint(gone)
        assert str(entry) in removed.kept_files

    def test_it_outlives_the_removal_of_another_model(self, own: Path) -> None:
        entry = _entry(own, _Q8, _weights("q8"), layout="plain")
        _manifest(own, _Q8, _weights("q8"))
        note_transfer(own, entry)
        os.utime(entry, ns=(1, 1))
        note_transfer(own, _older(own, _Q4, _weights("q4")))

        _remove(own)
        removed, _ = _remove(own, f"{_REPO}/{_Q8}")

        assert removed.kept_files == (str(entry),)
        assert entry.is_file()

    def test_one_that_cannot_be_read_keeps_every_file(self, own: Path) -> None:
        _older(own, _Q4, _weights("q4"))
        (own / "manifests" / "org--model-GGUF" / "transfers").mkdir()

        assert _remove(own)[1] == set()

    def test_a_refused_delete_makes_none_and_a_second_run_finishes(
        self, own: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        content = _weights("q4")
        _entry(own, _MMPROJ, _weights("proj"))
        entry = _older(own, _Q4, content)
        with monkeypatch.context() as held:
            _refuse_unlink(held, _blob(own, content))
            _refuse_unlink(held, entry)
            with pytest.raises(ModelRemoveError):
                ModelRegistry(own).remove(_REF)

        assert entry.read_bytes() == content
        assert not (own / "manifests" / "org--model-GGUF" / "transfers").exists()
        assert _remove(own)[0].kept_files == ()
        assert not _repo_dir(own).exists()


class TestSharedStore:
    """The layout of a model that arrived with Xet."""

    def _flat(self, root: Path, content: bytes) -> None:
        _seed_shared_store(root, _Q4, content, repo=_REPO, rev=_REV)
        _manifest(root, _Q4, content)

    def test_a_store_file_that_no_link_names_goes(self, own: Path) -> None:
        content = _weights("q4")
        self._flat(own, content)

        assert _remove(own)[0] == RemovedModel(len(content))
        assert not _repo_dir(own).exists()

    def test_a_store_file_of_another_repository_stays(self, own: Path) -> None:
        content = _weights("q4")
        self._flat(own, content)
        theirs = _seed_shared_store(own, _Q4, content, repo=_OTHER_REPO, rev=_REV)

        assert _remove(own)[0] == RemovedModel(0)
        assert theirs.read_bytes() == content

    def test_only_the_nested_copy_goes_when_the_manifest_names_that(self, own: Path) -> None:
        content = _weights("q4")
        link = _seed_shared_store(own, _Q4, content, repo=_REPO, rev=_REV)
        copy = _repo_dir(own) / "blobs" / _nested_name(content)
        copy.parent.mkdir()
        copy.write_bytes(content)
        ModelRegistry(own)._write_manifest(
            replace(_record(_REPO, _Q4), size_bytes=len(content), blob=_nested_name(content))
        )

        removed, gone = _remove(own)

        assert gone == _names(own, copy)
        assert str(link) in removed.kept_files


class TestOtherFolder:
    def test_a_model_with_links_stays_and_is_named(self, other: Path) -> None:
        content = _weights("q4")
        entry = _older(other, _Q4, content)

        removed, gone = _remove(other)

        assert gone == set()
        assert removed == RemovedModel(0, tuple(sorted(map(str, (entry, _blob(other, content))))))

    def test_the_copy_goes_and_the_plain_file_stays(self, other: Path) -> None:
        content = _weights("q4")
        entry = _older(other, _Q4, content, layout="plain")

        removed, gone = _remove(other)

        assert gone == _names(other, _blob(other, content))
        assert removed == RemovedModel(len(content), (str(entry),))

    @pytest.mark.parametrize("holder", ["link", "manifest", "record"])
    def test_a_copy_that_something_else_uses_stays(self, other: Path, holder: str) -> None:
        content = _weights("q4")
        entry = _older(other, _Q4, content, layout="plain")
        if holder == "link":
            _entry(other, "theirs.gguf", content)
        elif holder == "manifest":
            _manifest(other, _Q8, content)
        else:
            note_transfer(other, entry)
            os.utime(entry, ns=(1, 1))

        _remove(other)

        assert _blob(other, content).read_bytes() == content

    @pytest.mark.parametrize("source", ["gone", "other-size"])
    def test_a_blob_without_its_source_stays(self, other: Path, source: str) -> None:
        content = _weights("q4")
        entry = _older(other, _Q4, content, layout="plain")
        entry.unlink() if source == "gone" else entry.write_bytes(b"GGUF")

        removed, gone = _remove(other)

        assert gone == set()
        assert str(_blob(other, content)) in removed.kept_files

    def test_a_link_at_the_place_of_the_copy_stays(self, other: Path) -> None:
        content = _weights("q4")
        _older(other, _Q4, content, layout="plain")
        blob = _blob(other, content)
        blob.rename(blob.with_name("theirs"))
        blob.symlink_to("theirs")

        assert _remove(other)[1] == set()

    @pytest.mark.parametrize("part", ["models", "lilbee"])
    @both_layouts
    def test_the_own_folder_behind_a_link_is_another_folder(
        self, own: Path, tmp_path: Path, part: str, layout: str
    ) -> None:
        from typer.testing import CliRunner

        from lilbee.cli.app import app

        entry = _older(own, _Q4, _weights("q4"), layout=layout)
        folder = canonical_models_dir() if part == "models" else canonical_models_dir().parent
        moved = tmp_path.resolve() / "disk"
        folder.rename(moved)
        folder.symlink_to(moved)
        root = canonical_models_dir()
        entry = root.resolve() / entry.relative_to(own)
        cfg.models_dir = root

        result = CliRunner().invoke(app, ["model", "rm", _REF, "--yes"])

        assert result.exit_code == 0, result.output
        assert entry.read_bytes() == _weights("q4")
        kept = [entry] if layout == "plain" else sorted([entry, entry.resolve()])
        notice = msg.CMD_REMOVE_KEPT_FILES.format(paths="\n".join(map(str, kept)))
        assert "".join(notice.split()) in "".join(result.output.split())


def test_a_revision_that_cannot_be_read_stops_the_removal(
    own: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _weights("q4")
    entry = _older(own, _Q4, content)
    hidden = _repo_dir(own) / "snapshots" / _REV2
    hidden.mkdir()
    real: Callable[..., object] = os.scandir

    def scandir(path: str | Path) -> object:
        if Path(path) == hidden:
            raise PermissionError(13, "Permission denied", str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)

    with pytest.raises(ModelRemoveError, match=f"(?s){_REV2}.*Permission denied"):
        ModelRegistry(own).remove(_REF)
    assert entry.read_bytes() == content


class TestOwnModelsDir:
    def test_only_the_real_default_folder_is_own(self, own: Path, tmp_path: Path) -> None:
        assert is_own_models_dir(canonical_models_dir())
        assert not is_own_models_dir(tmp_path)
        assert not is_own_models_dir(own.parent)

    def test_a_link_above_the_data_folder_does_not_count(
        self, own: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "linked-home").symlink_to(tmp_path / "home")
        for name in HOME_VARIABLES:
            monkeypatch.setenv(name, str(tmp_path / "linked-home"))

        assert is_own_models_dir(canonical_models_dir())


class TestEverySurface:
    """Each surface reports the freed space of an older model and names no kept file."""

    @pytest.fixture(autouse=True)
    def model(self, own: Path) -> None:
        cfg.models_dir = own
        _older(own, _Q4, _weights("q4", 11 * 1024**2), layout="plain")

    def _assert_gone(self) -> None:
        assert not _repo_dir(cfg.models_dir).exists()

    @pytest.mark.parametrize("json_mode", [True, False])
    def test_command_line(self, json_mode: bool) -> None:
        from typer.testing import CliRunner

        from lilbee.cli.app import app

        args = ["model", "rm", _REF, "--yes"]
        result = CliRunner().invoke(app, ["--json", *args] if json_mode else args)

        assert result.exit_code == 0, result.output
        if json_mode:
            said = json.loads(result.output)
            assert (said["freed_gb"], said["kept_files"]) == (0.02, [])
        else:
            assert "0.02 GB freed" in result.output
            assert "Kept" not in result.output
        self._assert_gone()

    async def test_http(self) -> None:
        from lilbee.server.handlers.models import models_delete

        response = await models_delete(_REF, source="native")

        assert (response.freed_gb, response.kept_files) == (0.02, [])
        self._assert_gone()

    def test_mcp(self) -> None:
        from lilbee.mcp_server import model_rm

        result = model_rm(_REF)

        assert (result["freed_gb"], result["kept_files"]) == (0.02, [])
        self._assert_gone()

    async def test_terminal_app(self) -> None:
        from tests.test_tui_screens import ChatTestApp

        app = ChatTestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            with patch.object(app.screen, "notify") as notify:
                app.screen._handle_slash(f"/remove {_REF}")
                while app.screen.workers:
                    await pilot.pause()
                await pilot.pause()

        assert [c.args[0] for c in notify.call_args_list] == [
            msg.CMD_REMOVE_SUCCESS.format(name=_REF)
        ]
        self._assert_gone()
