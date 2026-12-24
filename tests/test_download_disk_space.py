"""A full disk must name itself, not surface as a backend's internal error.

huggingface_hub only logs a warning when the volume is too small, and hf_xet
raises OSError for auth and not-found but not for a failed write, so before
these guards an over-large pull ran to ~76% and then reported a reconstruction
error that named neither the disk nor the file.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from lilbee.catalog import download as dl
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.types import ModelTask

_GB = 1024**3


def _entry() -> CatalogModel:
    return CatalogModel(
        hf_repo="acme/big-GGUF",
        gguf_filename="big.gguf",
        size_gb=8.0,
        min_ram_gb=16.0,
        description="",
        featured=False,
        downloads=0,
        task=ModelTask.CHAT,
    )


def _plan(needed: int) -> dl.PullPlan:
    """A pull of one file of *needed* bytes that the disk does not hold."""
    return dl.PullPlan("acme/big-GGUF", (dl.PlannedFile("big.gguf", needed, None, None),))


def _usage(free: int) -> Any:
    return shutil._ntuple_diskusage(total=free * 4, used=free * 3, free=free)


def test_refuses_a_download_larger_than_free_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda _p: _usage(5 * _GB))

    with pytest.raises(RuntimeError, match="Not enough disk space"):
        dl._require_room(_plan(8 * _GB), tmp_path)


def test_allows_a_download_that_fits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda _p: _usage(20 * _GB))

    dl._require_room(_plan(8 * _GB), tmp_path)


def test_a_partial_blob_is_not_counted_as_space_the_pull_can_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """huggingface_hub never reads a partial back, so those bytes are spent."""
    blobs = tmp_path / "models--acme--big-GGUF" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "abc123.incomplete").write_bytes(b"x" * (6 * 1024))
    monkeypatch.setattr(dl, "_BYTES_PER_GB", 1024)  # keep the message readable
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda _p: _usage(3 * 1024))

    # 8KB wanted and 3KB free; the 6KB partial blob buys the pull nothing.
    with pytest.raises(RuntimeError, match=r"needs 8\.0 GB, 3\.0 GB free"):
        dl._require_room(_plan(8 * 1024), tmp_path)


def test_unknown_size_does_not_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline or unresolvable sizes have nothing to compare against."""
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda _p: _usage(0))

    dl._require_room(_plan(dl._SIZE_UNKNOWN), tmp_path)


def test_failure_on_a_full_volume_reports_the_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The volume filling mid-transfer is what the pre-flight cannot catch."""
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda _p: _usage(1024))
    config = dl.DownloadConfig(
        repo_id="acme/big-GGUF", filename="big.gguf", token=None, cache_dir=str(tmp_path)
    )

    def _boom(**_kw: Any) -> str:
        raise RuntimeError("File reconstruction error: Internal Writer Error")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", _boom)

    with pytest.raises(RuntimeError, match="Ran out of disk space"):
        dl._hf_download_or_translate(_entry(), config)


def test_failure_with_room_left_keeps_the_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The disk branch must not swallow unrelated failures."""
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda _p: _usage(50 * _GB))
    config = dl.DownloadConfig(
        repo_id="acme/big-GGUF", filename="big.gguf", token=None, cache_dir=str(tmp_path)
    )

    def _boom(**_kw: Any) -> str:
        raise RuntimeError("something unrelated")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", _boom)

    with pytest.raises(RuntimeError, match="something unrelated"):
        dl._hf_download_or_translate(_entry(), config)


@pytest.mark.parametrize(
    ("cache_dir", "usage"),
    [
        pytest.param(None, None, id="no-cache-dir-to-measure"),
        pytest.param("present", OSError("gone"), id="path-vanished-with-the-failure"),
    ],
)
def test_unmeasurable_volume_keeps_the_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache_dir: str | None, usage: Any
) -> None:
    """Without a readable free-space figure there is nothing to attribute."""
    if usage is not None:

        def _raise(_p: Any) -> Any:
            raise usage

        monkeypatch.setattr(dl.shutil, "disk_usage", _raise)
    config = dl.DownloadConfig(
        repo_id="acme/big-GGUF",
        filename="big.gguf",
        token=None,
        cache_dir=str(tmp_path) if cache_dir else None,
    )

    def _boom(**_kw: Any) -> str:
        raise RuntimeError("original failure")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", _boom)

    with pytest.raises(RuntimeError, match="original failure"):
        dl._hf_download_or_translate(_entry(), config)


def test_measures_the_volume_when_the_models_dir_does_not_exist_yet(tmp_path: Path) -> None:
    """statvfs raises on a missing path, and the models dir is absent until the
    first download creates it, so a pre-flight from the UI would have crashed."""
    missing = tmp_path / "never" / "created" / "models"

    assert dl._free_bytes(missing) is not None
    assert dl.disk_shortfall(missing, "acme/big-GGUF", 1024) is None


def test_an_unmeasurable_volume_declines_to_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no readable free-space figure anywhere up the tree, refusing would be
    a guess; let the download run and report what actually happens."""

    def _always_raise(_p: Any) -> Any:
        raise OSError("no statvfs here")

    monkeypatch.setattr(dl.shutil, "disk_usage", _always_raise)

    assert dl._free_bytes(tmp_path) is None
    assert dl.disk_shortfall(tmp_path, "acme/big-GGUF", 99 * _GB) is None


def test_a_dead_partial_is_reclaimed_before_the_space_check(tmp_path: Path) -> None:
    """Reclaiming is what keeps those bytes from being both unusable and deducted."""
    blobs = tmp_path / "models--acme--big-GGUF" / "blobs"
    blobs.mkdir(parents=True)
    dead = blobs / "abc123.4f2a91cc.incomplete"
    dead.write_bytes(b"x" * 16)

    dl.discard_partial_blobs(tmp_path, "acme/big-GGUF", ["abc123"])

    assert not dead.exists()


def test_reclaiming_leaves_the_finished_blob_and_other_files_alone(tmp_path: Path) -> None:
    blobs = tmp_path / "models--acme--big-GGUF" / "blobs"
    blobs.mkdir(parents=True)
    finished = blobs / "abc123"
    finished.write_bytes(b"y" * 16)
    other = blobs / "def456.90bb17de.incomplete"
    other.write_bytes(b"z" * 16)

    dl.discard_partial_blobs(tmp_path, "acme/big-GGUF", ["abc123"])

    assert finished.exists()
    assert other.exists()


def test_a_partial_that_will_not_delete_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Windows refuses to unlink an open file, and that must not mask the failure."""
    import logging

    blobs = tmp_path / "models--acme--big-GGUF" / "blobs"
    blobs.mkdir(parents=True)
    partial = blobs / "abc123.4f2a91cc.incomplete"
    partial.write_bytes(b"x" * 16)

    real_unlink = Path.unlink

    def _refuse(self: Path, missing_ok: bool = False) -> None:
        # Only the partial's delete fails; every other delete happens for
        # real, including the lock's probe file removed on the way in.
        if self != partial:
            real_unlink(self, missing_ok=missing_ok)
            return
        raise PermissionError("the file is open in another process")

    monkeypatch.setattr(Path, "unlink", _refuse)
    # Without O_TMPFILE, as on macOS, the lock's flock check deletes a
    # named probe file on the way in, and that delete must stay clean.
    monkeypatch.setattr(os, "O_TMPFILE", 0, raising=False)

    with caplog.at_level(logging.WARNING):
        dl.discard_partial_blobs(tmp_path, "acme/big-GGUF", ["abc123"])

    assert caplog.messages == [f"Left a partial download behind: {partial}"]


def test_an_unreadable_cache_folder_is_named_in_a_plain_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_glob = Path.glob

    def _refuse(self: Path, pattern: str, **kwargs: Any) -> Any:
        if not self.is_relative_to(tmp_path):
            return real_glob(self, pattern, **kwargs)
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "glob", _refuse)

    with pytest.raises(RuntimeError, match=r"Cannot read the model cache folder .*acme--big-GGUF"):
        dl.discard_partial_blobs(tmp_path, "acme/big-GGUF", ["abc123"])


def test_a_lock_folder_that_cannot_be_made_is_named_in_a_plain_error(tmp_path: Path) -> None:
    (tmp_path / ".locks").write_bytes(b"not a folder")

    with pytest.raises(RuntimeError, match=r"Cannot read the model cache folder .*acme--big-GGUF"):
        dl.discard_partial_blobs(tmp_path, "acme/big-GGUF", ["abc123"])


def test_a_filesystem_without_flock_still_cleans_the_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub falls back to a soft lock there; the check cannot see it and cleans as before."""
    blobs = tmp_path / "models--acme--big-GGUF" / "blobs"
    blobs.mkdir(parents=True)
    partial = blobs / "abc123.4f2a91cc.incomplete"
    partial.write_bytes(b"x" * 16)

    def _no_flock(*args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("FileSystem does not appear to support flock; use SoftFileLock")

    monkeypatch.setattr(dl, "FileLock", _no_flock)

    dl.discard_partial_blobs(tmp_path, "acme/big-GGUF", ["abc123"])

    assert not partial.exists()


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("C:\\cache\\.locks\\x.lock", "C:\\cache\\.locks\\x.lock"),
        ("C:\\" + "a" * 260 + "\\x.lock", "\\\\?\\C:\\" + "a" * 260 + "\\x.lock"),
        ("\\\\?\\C:\\" + "a" * 260 + "\\x.lock", "\\\\?\\C:\\" + "a" * 260 + "\\x.lock"),
        ("\\\\srv\\share\\" + "a" * 260, "\\\\?\\UNC\\srv\\share\\" + "a" * 260),
    ],
    ids=["short", "long", "already-extended", "network-share"],
)
def test_a_lock_path_over_the_windows_limit_takes_the_extended_prefix(
    path: str, expected: str
) -> None:
    """Same rule as the hub, so both open one lock file."""
    assert dl.extended_path(Path(path), windows=True) == expected


def test_a_lock_path_is_unchanged_off_windows(tmp_path: Path) -> None:
    long_path = tmp_path / ("a" * 300) / "x.lock"

    assert dl.extended_path(long_path, windows=False) == str(long_path)


def test_a_cache_plain_error_covers_a_listing_that_fails_while_iterating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path.glob is lazy, so a real read error surfaces on iteration, not on the call."""

    real_glob = Path.glob

    def _fail_midway(self: Path, pattern: str, **kwargs: Any) -> Iterator[Path]:
        if not self.is_relative_to(tmp_path):
            yield from real_glob(self, pattern, **kwargs)
            return
        yield self
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "glob", _fail_midway)

    with pytest.raises(RuntimeError, match=r"acme--big-GGUF: Permission denied\. Check that"):
        dl.discard_partial_blobs(tmp_path, "acme/big-GGUF", ["abc123"])


def test_a_cache_plain_error_falls_back_to_the_error_text_without_a_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_glob = Path.glob

    def _refuse(self: Path, pattern: str, **kwargs: Any) -> Any:
        if not self.is_relative_to(tmp_path):
            return real_glob(self, pattern, **kwargs)
        raise OSError("disk went away")

    monkeypatch.setattr(Path, "glob", _refuse)

    with pytest.raises(RuntimeError, match=r"acme--big-GGUF: disk went away\. Check that"):
        dl.discard_partial_blobs(tmp_path, "acme/big-GGUF", ["abc123"])


def test_a_small_shortfall_is_not_shown_as_zero_gigabytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda _p: _usage(2 * 1024**2))
    assert dl.disk_shortfall(tmp_path, "acme/tool", 9 * 1024**2) == (
        "Not enough disk space for acme/tool: needs 9.0 MB, 2.0 MB free."
    )


@pytest.mark.parametrize(
    ("size", "shown"),
    [
        (1024**3 / 10, "0.1 GB"),
        (1024**3 // 10, "102.4 MB"),
        (100 * 1024**2, "100.0 MB"),
    ],
    ids=["at-the-boundary", "just-below-it", "megabytes"],
)
def test_a_size_is_shown_in_gigabytes_from_a_tenth_of_one(size: float, shown: str) -> None:
    assert dl._size_text(size) == shown
