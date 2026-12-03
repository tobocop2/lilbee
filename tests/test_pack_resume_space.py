"""A resumed engine or router pack download counts only the bytes it still fetches."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from lilbee.catalog import download as dl
from lilbee.providers.fleet import engine_store, router_install
from lilbee.providers.fleet.engine_store import EngineDiskError

_SIZE = 1000
_PARTIAL = 600
_PACKS = "https://packs.example/"


def _free(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    usage = shutil._ntuple_diskusage(total=free * 4, used=free * 3, free=free)
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda _p: usage)


def _lock(url: str) -> engine_store.PinLock:
    asset = engine_store.PlatformAsset(url=url, sha256="0" * 64, size=_SIZE, min_os=None)
    return engine_store.PinLock(
        engine="llama.cpp",
        version="1",
        backend="cpu",
        platforms={"linux-x86_64-cpu": asset},
        licences=(),
        sha256="0" * 64,
        tool="llama-server",
    )


def _engine_fetch(monkeypatch: pytest.MonkeyPatch, dest: Path, partial: int) -> list[int]:
    """Run the engine fetch with *partial* bytes on disk; return the sizes it downloaded."""
    monkeypatch.setattr(engine_store, "PACKAGES_URL", _PACKS)
    url = f"{_PACKS}pack.whl"
    if partial:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "pack.whl").write_bytes(b"x" * partial)
    fetched: list[int] = []

    def download(_url: str, to: Path, size: int, **_kw: Any) -> Path:
        fetched.append(size)
        return to / "pack.whl"

    monkeypatch.setattr(engine_store, "download_url", download)
    engine_store.fetch_frozen(_lock(url), "linux-x86_64-cpu", dest=dest)
    return fetched


def _router_fetch(monkeypatch: pytest.MonkeyPatch, stage: Path, partial: int) -> list[int]:
    """Run the router fetch with *partial* bytes on disk; return the sizes it downloaded."""
    asset = router_install.RouterAsset(
        filename="router.tar.gz",
        sha256="0" * 64,
        size=_SIZE,
        archive=router_install.ArchiveKind.TAR_GZ,
        binary="llama-swap",
    )
    monkeypatch.setattr(router_install, "_root", lambda: stage.parent)
    monkeypatch.setattr(router_install, "ROUTER_VERSION", "v1")
    stage.mkdir(parents=True, exist_ok=True)
    if partial:
        (stage / "router.tar.gz").write_bytes(b"x" * partial)
    fetched: list[int] = []

    def download(_url: str, to: Path, size: int, **_kw: Any) -> Path:
        fetched.append(size)
        target = to / "router.tar.gz"
        target.write_bytes(b"")
        return target

    monkeypatch.setattr(router_install, "download_url", download)
    router_install._fetch(asset, stage, None, None, None)
    return fetched


def test_a_partial_file_is_not_counted_as_bytes_still_to_fetch(tmp_path: Path) -> None:
    (tmp_path / "pack.whl").write_bytes(b"x" * _PARTIAL)
    assert dl.remaining_bytes(tmp_path, f"{_PACKS}pack.whl", _SIZE) == _SIZE - _PARTIAL


def test_with_no_partial_file_the_whole_size_remains(tmp_path: Path) -> None:
    assert dl.remaining_bytes(tmp_path / "missing", f"{_PACKS}pack.whl", _SIZE) == _SIZE


def test_a_finished_file_leaves_nothing_to_fetch(tmp_path: Path) -> None:
    (tmp_path / "pack.whl").write_bytes(b"x" * _SIZE)
    assert dl.remaining_bytes(tmp_path, f"{_PACKS}pack.whl", _SIZE) == 0


def test_a_file_longer_than_the_pack_is_not_a_partial(tmp_path: Path) -> None:
    (tmp_path / "pack.whl").write_bytes(b"x" * (_SIZE + 5))
    assert dl.remaining_bytes(tmp_path, f"{_PACKS}pack.whl", _SIZE) == _SIZE


def test_a_folder_of_the_pack_name_is_not_a_partial(tmp_path: Path) -> None:
    (tmp_path / "pack.whl").mkdir()
    assert dl.remaining_bytes(tmp_path, f"{_PACKS}pack.whl", _SIZE) == _SIZE


def test_a_resumed_engine_download_fits_when_the_remaining_bytes_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _free(monkeypatch, _SIZE - _PARTIAL + 50)
    assert _engine_fetch(monkeypatch, tmp_path / "scratch", _PARTIAL) == [_SIZE]


def test_a_resumed_engine_download_is_refused_when_the_remaining_bytes_do_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _free(monkeypatch, _SIZE - _PARTIAL - 1)
    with pytest.raises(EngineDiskError, match="Not enough disk space"):
        _engine_fetch(monkeypatch, tmp_path / "scratch", _PARTIAL)


def test_an_engine_download_with_no_partial_file_needs_the_whole_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _free(monkeypatch, _SIZE - 1)
    with pytest.raises(EngineDiskError, match="Not enough disk space"):
        _engine_fetch(monkeypatch, tmp_path / "scratch", 0)


def test_a_resumed_router_download_fits_when_the_remaining_bytes_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _free(monkeypatch, _SIZE - _PARTIAL + 50)
    assert _router_fetch(monkeypatch, tmp_path / "stage", _PARTIAL) == [_SIZE]


def test_a_resumed_router_download_is_refused_when_the_remaining_bytes_do_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _free(monkeypatch, _SIZE - _PARTIAL - 1)
    with pytest.raises(EngineDiskError, match="Not enough disk space"):
        _router_fetch(monkeypatch, tmp_path / "stage", _PARTIAL)


def test_a_router_download_with_no_partial_file_needs_the_whole_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _free(monkeypatch, _SIZE - 1)
    with pytest.raises(EngineDiskError, match="Not enough disk space"):
        _router_fetch(monkeypatch, tmp_path / "stage", 0)
