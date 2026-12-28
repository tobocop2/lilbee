"""Tests for the ways a build reaches the engine store: pack, download, package argv."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import pytest
from filelock import FileLock
from huggingface_hub import constants as hub_constants

from lilbee.catalog import download as dl
from lilbee.providers.fleet import engine_store
from lilbee.providers.fleet.engine_store import (
    PARTIAL_DIR,
    ChecksumError,
    EngineDiskError,
    EngineStore,
    LicenceRefusedError,
    MissingPackError,
    PackUrlError,
    PinLock,
    PlatformAsset,
    UnsafeArchiveError,
    UnsupportedPlatformError,
    fetch_frozen,
)
from tests._archives import PACK_SUFFIX, make_pack, pack_json, program, write_archive
from tests._release_server import release_server

NAME = "fx-9-1-linux-x86_64-cpu.tar.gz"
RELEASE = f"https://github.com/tobocop2/lilbee-engines/releases/download/fx-9-1/{NAME}"
CELL = "linux-x86_64-cpu"
ROW = {
    "engine": "fx",
    "version": "9",
    "build": 1,
    "platform": "linux-x86_64",
    "min_os": None,
    "backend": "cpu",
}


@pytest.fixture
def wheel(tmp_path: Path) -> tuple[Path, str]:
    path = tmp_path / "fx.tar.gz"
    return path, make_pack(path, row=ROW)


@pytest.fixture
def store(tmp_path: Path) -> EngineStore:
    return EngineStore(tmp_path / "engines")


@pytest.fixture(autouse=True)
def hub_online(monkeypatch: pytest.MonkeyPatch) -> None:
    """The suite switches the hub's network off; the download tests use a loopback server."""
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)


@pytest.fixture(autouse=True)
def loopback_pack_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """The download tests serve packs from a loopback server, so that is the allowed prefix."""
    monkeypatch.setattr(engine_store, "PACKAGES_URL", "http://127.0.0.1:")


def lock_of(sha: str, size: int = 1, url: str = RELEASE) -> PinLock:
    asset = PlatformAsset(url, sha, size, None)
    return PinLock("fx", "9", "cpu", {CELL: asset}, ("MIT",), sha, "server")


def no_network(_lock: PinLock, _dest: Path) -> Path:
    raise ConnectionError("down")


def never_called(_lock: PinLock, _dest: Path) -> Path:
    raise AssertionError("the build is present, nothing is fetched")


def test_missing_pack_error_names_engine_pin_and_pack_directory(store: EngineStore) -> None:
    with pytest.raises(MissingPackError) as caught:
        store.ensure(lock_of("a" * 64), no_network)
    text = str(caught.value)
    assert "Engine fx 9 (cpu) is not installed and cannot be downloaded." in text
    assert f"Copy {NAME} into {store.root / 'packs'}" in text
    assert [p.name for p in store.root.iterdir()] == [".locks"]
    assert [p.name for p in store.root.rglob("*") if p.is_file() and p.suffix != ".lock"] == []
    with FileLock(store.root / ".locks" / f"partial-{'a' * 16}.lock", timeout=0):
        pass


def test_pack_copied_by_hand_installs_without_the_network(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    store.pack_path(lock_of(sha)).parent.mkdir(parents=True)
    store.pack_path(lock_of(sha)).write_bytes(path.read_bytes())
    built = store.ensure(lock_of(sha), no_network)
    assert built == store.root / "fx" / "9-cpu"
    assert [found.path for found in store.installed()] == [built]


def test_installed_build_is_returned_before_pack_or_download(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    built = store.install_from_archive(lock_of(sha), path)
    assert store.ensure(lock_of(sha), never_called) == built


def test_download_goes_through_the_wheel_checks(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    assert store.ensure(lock_of(sha), lambda _lock, _dest: path) == store.root / "fx" / "9-cpu"


def _remove_the_tool(binary: Path) -> None:
    binary.unlink()


def _clear_the_exec_bit(binary: Path) -> None:
    binary.chmod(0o644)


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(_remove_the_tool, id="tool-removed"),
        pytest.param(
            _clear_the_exec_bit,
            id="exec-bit-cleared",
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="Windows has no exec bit, and the store skips that check there",
            ),
        ),
    ],
)
def test_damaged_build_is_fetched_and_replaced(
    store: EngineStore, wheel: tuple[Path, str], damage: Callable[[Path], None]
) -> None:
    path, sha = wheel
    built = store.install_from_archive(lock_of(sha), path)
    damage(built / "bin" / "server")
    assert store.installed() == []
    fetched: list[PinLock] = []

    def fetch(lock: PinLock, _dest: Path) -> Path:
        fetched.append(lock)
        return path

    assert store.ensure(lock_of(sha), fetch) == built
    assert len(fetched) == 1
    assert len(store.installed()) == 1


def test_a_build_of_another_wheel_is_fetched_and_replaced(
    store: EngineStore, wheel: tuple[Path, str], tmp_path: Path
) -> None:
    path, sha = wheel
    store.install_from_archive(lock_of(sha), path)
    other = tmp_path / "other.whl"
    new_sha = make_pack(other, row=ROW, body="#!/bin/sh\nexit 0\n")

    build = store.ensure(lock_of(new_sha), lambda _lock, _dest: other)

    assert store.complete_build(lock_of(new_sha)) == build


def test_licence_outside_the_list_is_refused_before_any_download(store: EngineStore) -> None:
    lock = PinLock("fx", "9", "cpu", {}, ("GPL-3.0-only",), "a" * 64, "server")
    with pytest.raises(LicenceRefusedError, match=r"GPL-3\.0-only"):
        store.ensure(lock, never_called)
    assert store.installed() == []


def test_pack_with_the_wrong_digest_is_refused_and_leaves_nothing(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, _sha = wheel
    lock = lock_of("0" * 64)
    store.pack_path(lock).parent.mkdir(parents=True)
    store.pack_path(lock).write_bytes(path.read_bytes())
    with pytest.raises(ChecksumError):
        store.ensure(lock, no_network)
    assert not (store.root / "fx").exists()


def test_downloaded_pack_with_an_escaping_entry_is_refused(
    store: EngineStore, tmp_path: Path
) -> None:
    bad = tmp_path / "bad.tar.gz"
    sha = write_archive(bad, [program("../victim"), pack_json()])
    with pytest.raises(UnsafeArchiveError, match="outside the engine directory"):
        store.ensure(lock_of(sha), lambda _lock, _dest: bad)
    assert store.installed() == []
    assert not (tmp_path / "victim").exists()


def test_fetch_frozen_downloads_the_url_of_the_cell(tmp_path: Path) -> None:
    with release_server() as server:
        server.files[f"/{NAME}"] = b"wheel bytes"
        lock = lock_of("a" * 64, size=11, url=f"{server.url}/{NAME}")
        got = fetch_frozen(lock, CELL, dest=tmp_path / "dl")
    assert got == tmp_path / "dl" / NAME
    assert got.read_bytes() == b"wheel bytes"


def test_fetch_frozen_refuses_a_url_outside_the_pack_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine_store, "PACKAGES_URL", "https://index.test/packs/")
    with release_server() as server:
        lock = lock_of("a" * 64, url=f"{server.url}/{NAME}")
        with pytest.raises(PackUrlError, match=r"https://index\.test/packs/"):
            fetch_frozen(lock, CELL, dest=tmp_path)
    assert server.requests == []


def test_fetch_frozen_refuses_every_url_when_the_table_names_no_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine_store, "PACKAGES_URL", "")
    with pytest.raises(PackUrlError) as caught:
        fetch_frozen(lock_of("a" * 64), CELL, dest=tmp_path)
    assert str(caught.value) == (
        "Engine fx 9 cannot download: this build of lilbee lists no pack release address."
    )


def test_fetch_frozen_for_a_cell_without_a_build_is_refused_before_any_request(
    tmp_path: Path,
) -> None:
    with release_server() as server:
        lock = lock_of("a" * 64, url=f"{server.url}/{NAME}")
        with pytest.raises(UnsupportedPlatformError, match="no build for macos-arm64-metal"):
            fetch_frozen(lock, "macos-arm64-metal", dest=tmp_path)
    assert server.requests == []


def test_a_pin_with_no_cells_has_no_download_and_ensure_asks_for_a_pack(
    store: EngineStore,
) -> None:
    lock = PinLock("fx", "9", "cpu", {}, ("MIT",), "a" * 64, "server")
    with pytest.raises(MissingPackError, match=re.escape(f"Copy fx-9-cpu{PACK_SUFFIX}")):
        store.ensure(lock, lambda pin, dest: fetch_frozen(pin, CELL, dest=dest))


def test_fetch_frozen_checks_the_disk_before_the_download(tmp_path: Path) -> None:
    with release_server() as server:
        lock = lock_of("a" * 64, size=7, url=f"{server.url}/{NAME}")
        with (
            mock.patch(
                "lilbee.catalog.download.disk_shortfall",
                return_value="Not enough disk space",
            ) as shortfall,
            pytest.raises(EngineDiskError, match="Not enough disk space"),
        ):
            fetch_frozen(lock, CELL, dest=tmp_path)
    shortfall.assert_called_once_with(tmp_path, NAME, 7)
    assert server.requests == []


def test_a_server_that_stays_down_is_a_missing_pack_through_ensure(store: EngineStore) -> None:
    with release_server() as server, mock.patch.object(dl.time, "sleep"):
        server.fail_next = 10
        lock = lock_of("a" * 64, url=f"{server.url}/{NAME}")
        with pytest.raises(MissingPackError, match=re.escape(f"Copy {NAME}")):
            store.ensure(lock, lambda pin, dest: fetch_frozen(pin, CELL, dest=dest))
    assert len(server.requests) == 3


def test_a_missing_release_file_is_a_missing_pack_after_one_request(store: EngineStore) -> None:
    with release_server() as server, mock.patch.object(dl.time, "sleep") as slept:
        lock = lock_of("a" * 64, url=f"{server.url}/gone.tar.gz")
        with pytest.raises(MissingPackError, match=re.escape("Copy gone.tar.gz")):
            store.ensure(lock, lambda pin, dest: fetch_frozen(pin, CELL, dest=dest))
    assert len(server.requests) == 1
    slept.assert_not_called()


def kept_partials(store: EngineStore) -> list[Path]:
    return sorted(store.root.glob(f"{PARTIAL_DIR}/*/*"))


def test_download_lands_in_the_partial_folder_and_nothing_stays(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    seen: dict[str, Path] = {}

    def fetch(_lock: PinLock, dest: Path) -> Path:
        seen["dest"] = dest
        dest.mkdir(parents=True)
        held = dest / NAME
        held.write_bytes(path.read_bytes())
        return held

    built = store.ensure(lock_of(sha), fetch)
    assert seen["dest"] == store.root / PARTIAL_DIR / "fx-cpu" / sha[:16]
    assert not seen["dest"].exists()
    assert kept_partials(store) == []
    assert built == store.root / "fx" / "9-cpu"


def test_refused_download_leaves_no_partial_folder(store: EngineStore, tmp_path: Path) -> None:
    def fetch(_lock: PinLock, dest: Path) -> Path:
        dest.mkdir(parents=True)
        held = dest / NAME
        held.write_bytes(wheel_bytes)
        return held

    other = tmp_path / "o.whl"
    make_pack(other, row=ROW)
    wheel_bytes = other.read_bytes()
    with pytest.raises(ChecksumError):
        store.ensure(lock_of("0" * 64), fetch)
    assert kept_partials(store) == []


def test_failed_download_keeps_its_partial_for_the_next_attempt(store: EngineStore) -> None:
    def fetch(_lock: PinLock, dest: Path) -> Path:
        dest.mkdir(parents=True)
        (dest / "partial").write_bytes(b"x")
        raise ConnectionError("down")

    with pytest.raises(MissingPackError):
        store.ensure(lock_of("a" * 64), fetch)
    assert kept_partials(store) == [store.root / PARTIAL_DIR / "fx-cpu" / ("a" * 16)]
    assert (kept_partials(store)[0] / "partial").read_bytes() == b"x"


def test_download_from_a_release_url_installs_through_the_store(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    seen: list[Path] = []

    def fetch(pin: PinLock, dest: Path) -> Path:
        seen.append(dest)
        return fetch_frozen(pin, CELL, dest=dest)

    with release_server() as server:
        server.files[f"/{NAME}"] = path.read_bytes()
        lock = lock_of(sha, size=path.stat().st_size, url=f"{server.url}/{NAME}")
        built = store.ensure(lock, fetch)
    assert built == store.root / "fx" / "9-cpu"
    assert seen[0] == store.root / PARTIAL_DIR / "fx-cpu" / sha[:16]
    assert kept_partials(store) == []


def test_download_of_a_wheel_with_a_bad_digest_is_refused_and_leaves_no_build(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, _sha = wheel
    with release_server() as server:
        server.files[f"/{NAME}"] = path.read_bytes()
        lock = lock_of("0" * 64, size=path.stat().st_size, url=f"{server.url}/{NAME}")
        with pytest.raises(ChecksumError, match="does not match its pin"):
            store.ensure(lock, lambda pin, dest: fetch_frozen(pin, CELL, dest=dest))
    assert not (store.root / "fx").exists()
    assert kept_partials(store) == []


def two_cells(second_sha: str, url: str = RELEASE, size: int = 1) -> PinLock:
    """A pin whose top digest is the first cell's; the second cell holds *second_sha*."""
    first = PlatformAsset(RELEASE, "f" * 64, 1, None)
    second = PlatformAsset(url, second_sha, size, None)
    return PinLock(
        "fx",
        "9",
        "cpu",
        {CELL: first, "macos-arm64-cpu": second},
        ("MIT",),
        first.sha256,
        "server",
    )


def test_the_second_cell_downloads_its_own_wheel_and_records_its_own_digest(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    with release_server() as server:
        server.files[f"/{NAME}"] = path.read_bytes()
        lock = two_cells(sha, f"{server.url}/{NAME}", path.stat().st_size)
        built = store.ensure(
            lock.for_cell("macos-arm64-cpu"),
            lambda pin, scratch: fetch_frozen(lock, "macos-arm64-cpu", dest=scratch),
        )
    assert [found.sha256 for found in store.installed()] == [sha]
    assert store.complete_build(lock.for_cell("macos-arm64-cpu")) == built


def test_the_pack_of_the_second_cell_installs_with_the_digest_of_that_cell(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    lock = two_cells(sha).for_cell("macos-arm64-cpu")
    store.pack_path(lock).parent.mkdir(parents=True)
    store.pack_path(lock).write_bytes(path.read_bytes())
    built = store.ensure(lock, no_network)
    assert [found.sha256 for found in store.installed()] == [sha]
    assert built == store.root / "fx" / "9-cpu"


def test_the_pack_of_the_second_cell_is_refused_under_the_top_digest(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    lock = two_cells(sha)
    store.pack_path(lock).parent.mkdir(parents=True)
    store.pack_path(lock).write_bytes(path.read_bytes())
    with pytest.raises(ChecksumError):
        store.ensure(lock, no_network)
    assert store.installed() == []


@pytest.mark.parametrize(
    ("lock", "cell", "error", "text"),
    [
        (
            PinLock("fx", "9", "cpu", {}, ("MIT",), "a" * 64, "server"),
            CELL,
            FileNotFoundError,
            "Engine fx 9 has no download.",
        ),
        (
            lock_of("a" * 64),
            "macos-arm64-metal",
            UnsupportedPlatformError,
            "Engine fx 9 has no build for macos-arm64-metal.",
        ),
    ],
    ids=["no-cells", "no-cell"],
)
def test_fetch_frozen_states_why_there_is_nothing_to_download(
    tmp_path: Path, lock: PinLock, cell: str, error: type[Exception], text: str
) -> None:
    with pytest.raises(error) as caught:
        fetch_frozen(lock, cell, dest=tmp_path)
    assert str(caught.value) == text
