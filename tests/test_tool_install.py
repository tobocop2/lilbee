"""llama-swap and gguf-parser install from their pinned releases for any engine."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import traceback
import zipfile
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from lilbee._generated.engine_pins import (
    GGUF_PARSER_REPO,
    GGUF_PARSER_VERSION,
    ROUTER_REPO,
    ROUTER_VERSION,
)
from lilbee.app import engine_service
from lilbee.catalog import runnable
from lilbee.catalog.download import OfflineDownloadError
from lilbee.core import file_replace
from lilbee.core.config import Config, cfg
from lilbee.core.security import FileLockUnavailableError
from lilbee.providers import gguf_meta
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import binary as binary_mod
from lilbee.providers.fleet import engine_store, first_use, tool_install
from lilbee.providers.fleet.binary import EngineTool, resolve_gguf_parser, resolve_llama_swap
from lilbee.providers.fleet.build_use import IN_USE_NAME, BuildHolds
from lilbee.providers.fleet.engine_install import engine_install_hint
from lilbee.providers.fleet.engine_store import (
    PACK_DIR,
    STAGE_PREFIX,
    ChecksumError,
    EngineDiskError,
    EngineInUseError,
    EngineStore,
    engines_root,
)
from lilbee.providers.fleet.host_caps import HostCaps, collect
from lilbee.providers.fleet.tool_install import (
    LICENCE_FILE,
    TOOL_REFUSALS,
    TOOLS,
    ArchiveKind,
    ToolArchiveError,
    ToolAsset,
    ToolDownloadError,
    ToolNotPublishedError,
    install_tool,
    installed_tool,
    tool_asset,
    tool_dir,
    tool_on_first_use,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MIT_TEXT = "MIT License\n\nCopyright (c) 2024 Benson Wong\n"
BINARY_BODY = b"#!/bin/sh\nexit 0\n"


def _pinned() -> dict[str, ToolAsset]:
    """The router assets in force, the pinned ones or what a test put in their place."""
    return dict(TOOLS[EngineTool.LLAMA_SWAP].assets)


def _pin(monkeypatch: pytest.MonkeyPatch, assets: dict[str, ToolAsset]) -> None:
    pinned = replace(TOOLS[EngineTool.LLAMA_SWAP], assets=assets)
    monkeypatch.setitem(tool_install.TOOLS, EngineTool.LLAMA_SWAP, pinned)


def install_router(**signals: Any) -> Path:
    return install_tool(EngineTool.LLAMA_SWAP, **signals)


def installed_router() -> Path | None:
    return installed_tool(EngineTool.LLAMA_SWAP)


def router_on_first_use() -> Path:
    return tool_on_first_use(EngineTool.LLAMA_SWAP)


def router_asset(host: HostCaps) -> tuple[str, ToolAsset]:
    return tool_asset(EngineTool.LLAMA_SWAP, host)


def router_dir() -> Path:
    return tool_dir(EngineTool.LLAMA_SWAP)


def _linux() -> HostCaps:
    return collect(system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=None)


def _tar(path: Path, members: dict[str, bytes | None]) -> None:
    """A tar.gz; a value of None makes a directory entry."""
    with tarfile.open(path, "w:gz") as archive:
        for name, body in members.items():
            info = tarfile.TarInfo(name)
            if body is None:
                info.type = tarfile.DIRTYPE
                archive.addfile(info)
                continue
            info.size = len(body)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(body))


def _zip(path: Path, members: dict[str, bytes | None]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, body in members.items():
            archive.writestr(name if body is not None else f"{name}/", body or b"")


def _asset(path: Path, kind: ArchiveKind, binary: str) -> ToolAsset:
    data = path.read_bytes()
    return ToolAsset(
        filename=path.name,
        sha256=hashlib.sha256(data).hexdigest(),
        size=len(data),
        archive=kind,
        binary=binary,
    )


def _place(archive: Path, dest: Path) -> Path:
    """Put a copy of *archive* in *dest*, as a finished download does."""
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / archive.name
    target.write_bytes(archive.read_bytes())
    return target


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    snapshot = cfg.model_copy()
    cfg.data_root = tmp_path
    cfg.models_dir = tmp_path / "models"
    cfg.llama_server_path = ""
    host = _linux()
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(binary_mod, "_bundled_tool", lambda _tool: None)
    monkeypatch.setattr(binary_mod.shutil, "which", lambda _name: None)
    monkeypatch.setattr(tool_install, "_refusals", first_use.RefusedInstalls())
    yield
    for name in Config.model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A published linux archive and a download that copies it and records each fetch."""
    archive = tmp_path / "release" / "llama-swap_test_linux_amd64.tar.gz"
    archive.parent.mkdir()
    _tar(archive, {"llama-swap": BINARY_BODY, LICENCE_FILE: MIT_TEXT.encode(), "README.md": b"x"})
    _pin(monkeypatch, {"linux-x86_64": _asset(archive, ArchiveKind.TAR_GZ, "llama-swap")})
    calls: list[str] = []

    def fake(url: str, dest: Path, size: int, **_signals: Any) -> Path:
        calls.append(url)
        return _place(archive, dest)

    monkeypatch.setattr(tool_install, "download_url", fake)
    return calls


def _packs_copy(source_name: str, body: bytes) -> Path:
    pack = engines_root(cfg.models_dir) / PACK_DIR / source_name
    pack.parent.mkdir(parents=True, exist_ok=True)
    pack.write_bytes(body)
    return pack


# The release number in the file names of the pinned router.
_RELEASE = ROUTER_VERSION.removeprefix("v")
_HELD = f"router {ROUTER_VERSION} is in use"


class TestPinTable:
    def test_every_cell_is_a_release_asset_of_the_pinned_version(self) -> None:
        assert set(_pinned()) == {
            "linux-x86_64",
            "linux-arm64",
            "macos-arm64",
            "macos-x86_64",
            "windows-x86_64",
        }
        for asset in _pinned().values():
            assert re.fullmatch(r"[0-9a-f]{64}", asset.sha256)
            assert asset.filename.startswith(f"llama-swap_{ROUTER_VERSION.removeprefix('v')}_")
            assert asset.size > 0

    def test_the_pin_is_the_version_the_engine_builds_use(self) -> None:
        text = (REPO_ROOT / "engine-versions.env").read_text(encoding="utf-8")
        assert f"ENGINE_LLAMA_SWAP_VERSION={ROUTER_VERSION}\n" in text

    def test_every_cell_takes_its_checksum_and_size_from_the_pin_file(self) -> None:
        text = (REPO_ROOT / "engines" / "llama-swap.env").read_text(encoding="utf-8")
        pins = dict(line.split("=") for line in text.splitlines() if not line.startswith("#"))
        found = {}
        for cell, asset in _pinned().items():
            key = "LLAMA_SWAP_" + cell.upper().replace("-", "_")
            found |= {f"{key}_SHA256": asset.sha256, f"{key}_SIZE": str(asset.size)}
        assert found == pins

    def test_the_offline_install_example_names_the_pinned_archive(self) -> None:
        text = (REPO_ROOT / "docs" / "engines" / "install.md").read_text(encoding="utf-8")
        assert f"`{_pinned()['linux-x86_64'].filename}`" in text

    @pytest.mark.parametrize(
        ("system", "machine", "cell", "filename", "archive", "binary"),
        [
            (
                "Linux",
                "x86_64",
                "linux-x86_64",
                f"llama-swap_{_RELEASE}_linux_amd64.tar.gz",
                ArchiveKind.TAR_GZ,
                "llama-swap",
            ),
            (
                "Linux",
                "aarch64",
                "linux-arm64",
                f"llama-swap_{_RELEASE}_linux_arm64.tar.gz",
                ArchiveKind.TAR_GZ,
                "llama-swap",
            ),
            (
                "Darwin",
                "arm64",
                "macos-arm64",
                f"llama-swap_{_RELEASE}_darwin_arm64.tar.gz",
                ArchiveKind.TAR_GZ,
                "llama-swap",
            ),
            (
                "Darwin",
                "x86_64",
                "macos-x86_64",
                f"llama-swap_{_RELEASE}_darwin_amd64.tar.gz",
                ArchiveKind.TAR_GZ,
                "llama-swap",
            ),
            (
                "Windows",
                "AMD64",
                "windows-x86_64",
                f"llama-swap_{_RELEASE}_windows_amd64.zip",
                ArchiveKind.ZIP,
                "llama-swap.exe",
            ),
        ],
    )
    def test_a_computer_with_an_engine_build_has_a_router_asset(
        self,
        system: str,
        machine: str,
        cell: str,
        filename: str,
        archive: ArchiveKind,
        binary: str,
    ) -> None:
        host = collect(system=system, machine=machine, cpu_info={}, nvidia=None)
        found_cell, asset = router_asset(host)
        assert found_cell == cell
        assert asset.filename == filename
        assert asset.archive is archive
        assert asset.binary == binary

    @pytest.mark.parametrize(("system", "machine"), [("Windows", "ARM64"), ("Plan9", "x86_64")])
    def test_a_computer_with_no_asset_is_refused_in_plain_words(
        self, system: str, machine: str
    ) -> None:
        host = collect(system=system, machine=machine, cpu_info={}, nvidia=None)
        with pytest.raises(
            ToolNotPublishedError,
            match=r"has no build for this computer\. Put a llama-swap binary on PATH\.",
        ):
            router_asset(host)


class TestInstall:
    def test_the_tool_installs_beside_the_packs_with_its_licence_notice(
        self, release: list[str]
    ) -> None:
        binary = install_router()
        folder = engines_root(cfg.models_dir) / "router" / ROUTER_VERSION
        assert binary == folder / "llama-swap"
        assert binary.read_bytes() == BINARY_BODY
        # Windows has no execute bit: there, every file that exists passes.
        assert os.access(binary, os.X_OK)
        assert "MIT License" in (folder / LICENCE_FILE).read_text(encoding="utf-8")
        assert sorted(p.name for p in folder.iterdir()) == [IN_USE_NAME, LICENCE_FILE, "llama-swap"]
        assert release == [
            f"https://github.com/mostlygeek/llama-swap/releases/download/{ROUTER_VERSION}/"
            "llama-swap_test_linux_amd64.tar.gz"
        ]

    def test_a_second_install_downloads_nothing(self, release: list[str]) -> None:
        first = install_router()
        second = install_router()
        assert first == second
        assert len(release) == 1

    def test_a_failed_install_leaves_no_stage_folder(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        good = _pinned()["linux-x86_64"]
        bad = ToolAsset(good.filename, "0" * 64, good.size, good.archive, good.binary)
        _pin(monkeypatch, {"linux-x86_64": bad})
        with pytest.raises(ChecksumError):
            install_router()
        parent = engines_root(cfg.models_dir) / "router"
        assert list(parent.iterdir()) == []

    def test_the_stage_rename_is_tried_again_when_windows_refuses_it(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        refusals: list[int] = []
        real_replace = os.replace

        def _flaky(src: str | Path, dst: str | Path) -> None:
            refusals.append(1)
            if len(refusals) <= 2:
                raise PermissionError(13, "sharing violation")
            real_replace(src, dst)

        monkeypatch.setattr(file_replace, "os", SimpleNamespace(replace=_flaky))
        monkeypatch.setattr(file_replace, "sys", SimpleNamespace(platform="win32"))
        monkeypatch.setattr(file_replace, "time", SimpleNamespace(sleep=lambda _s: None))
        install_router()
        assert len(refusals) == 3
        assert (engines_root(cfg.models_dir) / "router" / ROUTER_VERSION / "llama-swap").is_file()

    def test_a_folder_left_by_an_earlier_install_is_replaced(self, release: list[str]) -> None:
        stale = engines_root(cfg.models_dir) / "router" / ROUTER_VERSION
        stale.mkdir(parents=True)
        (stale / "stale.txt").write_text("old", encoding="utf-8")
        install_router()
        assert sorted(p.name for p in stale.iterdir()) == [IN_USE_NAME, LICENCE_FILE, "llama-swap"]

    def test_a_router_folder_that_is_a_link_is_unlinked_and_its_target_kept(
        self, release: list[str]
    ) -> None:
        target = engines_root(cfg.models_dir).parent / "elsewhere"
        target.mkdir(parents=True)
        (target / "keep.txt").write_text("mine", encoding="utf-8")
        link = engines_root(cfg.models_dir) / "router" / ROUTER_VERSION
        link.parent.mkdir(parents=True)
        link.symlink_to(target, target_is_directory=True)
        install_router()
        assert not link.is_symlink()
        assert sorted(p.name for p in link.iterdir()) == [IN_USE_NAME, LICENCE_FILE, "llama-swap"]
        assert list(target.iterdir()) == [target / "keep.txt"]

    def test_a_link_given_to_the_folder_remover_is_unlinked_and_its_target_kept(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "elsewhere"
        target.mkdir()
        (target / "keep.txt").write_text("mine", encoding="utf-8")
        link = tmp_path / "link"
        link.symlink_to(target, target_is_directory=True)
        tool_install.delete_tree(link)
        assert not link.is_symlink()
        assert list(target.iterdir()) == [target / "keep.txt"]

    @pytest.mark.skipif(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason="needs a user the file mode binds",
    )
    def test_a_read_only_leftover_inside_the_router_folder_is_replaced(
        self, release: list[str]
    ) -> None:
        stale = engines_root(cfg.models_dir) / "router" / ROUTER_VERSION
        inner = stale / "old"
        inner.mkdir(parents=True)
        (inner / "stale.txt").write_text("old", encoding="utf-8")
        inner.chmod(0o555)
        stale.chmod(0o555)
        install_router()
        assert sorted(p.name for p in stale.iterdir()) == [IN_USE_NAME, LICENCE_FILE, "llama-swap"]

    def test_a_delete_that_leaves_a_folder_behind_is_logged_with_its_path(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        stale = tmp_path / "stale"
        stale.mkdir()
        (stale / "stale.txt").write_text("old", encoding="utf-8")

        real_unlink = os.unlink

        def refuse(path: str | Path, *args: Any, **kwargs: Any) -> None:
            if str(path).endswith("stale.txt"):
                raise PermissionError(13, "Permission denied", str(path))
            real_unlink(path, *args, **kwargs)

        monkeypatch.setattr(os, "unlink", refuse)
        with caplog.at_level("WARNING", logger=engine_store.log.name):
            assert tool_install.delete_tree(stale) is False
        assert any(str(stale) in r.getMessage() for r in caplog.records)

    def test_a_read_only_file_inside_the_router_folder_is_replaced(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A Windows unlink refuses a read-only file; the stand-in does the same on any host."""
        stale = engines_root(cfg.models_dir) / "router" / ROUTER_VERSION
        stale.mkdir(parents=True)
        (stale / "stale.txt").write_text("old", encoding="utf-8")
        (stale / "stale.txt").chmod(0o444)
        real_unlink = os.unlink

        def windows_unlink(path: str | Path, *args: Any, **kwargs: Any) -> None:
            if not os.stat(path, dir_fd=kwargs.get("dir_fd")).st_mode & stat.S_IWUSR:
                raise PermissionError(13, "Access is denied", str(path))
            real_unlink(path, *args, **kwargs)

        monkeypatch.setattr(os, "unlink", windows_unlink)
        install_router()
        assert sorted(p.name for p in stale.iterdir()) == [IN_USE_NAME, LICENCE_FILE, "llama-swap"]
        assert [p.name for p in stale.parent.iterdir()] == [ROUTER_VERSION]

    def test_an_inner_entry_that_goes_during_the_delete_does_not_stop_the_install(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stale = engines_root(cfg.models_dir) / "router" / ROUTER_VERSION
        stale.mkdir(parents=True)
        for name in ("stale.txt", "other.txt"):
            (stale / name).write_text("old", encoding="utf-8")
        real_unlink = os.unlink

        def goes_first(path: str | Path, *args: Any, **kwargs: Any) -> None:
            real_unlink(path, *args, **kwargs)
            if str(path).endswith(".txt"):
                raise FileNotFoundError(2, "No such file", str(path))

        monkeypatch.setattr(os, "unlink", goes_first)
        install_router()
        assert sorted(p.name for p in stale.iterdir()) == [IN_USE_NAME, LICENCE_FILE, "llama-swap"]

    def test_removing_a_folder_that_is_already_gone_logs_nothing(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("WARNING", logger=engine_store.log.name):
            assert tool_install.delete_tree(tmp_path / "absent") is True
        assert caplog.records == []

    def test_a_link_that_cannot_be_unlinked_raises_with_its_path_and_keeps_its_target(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "target"
        target.mkdir()
        (target / "keep.txt").write_text("mine", encoding="utf-8")
        link = tmp_path / "link"
        link.symlink_to(target, target_is_directory=True)

        def refuse(self: Path, missing_ok: bool = False) -> None:
            raise PermissionError(13, "Permission denied", str(self))

        monkeypatch.setattr(Path, "unlink", refuse)
        with pytest.raises(PermissionError) as raised:
            tool_install.delete_tree(link)
        # The text of the error quotes the path, which doubles each backslash on Windows.
        assert raised.value.filename == str(link)
        assert (target / "keep.txt").exists()

    def test_a_folder_that_goes_after_the_walk_listed_it_is_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        folder = tmp_path / "router"
        (folder / "inner").mkdir(parents=True)
        real_rmdir = os.rmdir

        def goes_first(path: str | Path, *args: Any, **kwargs: Any) -> None:
            real_rmdir(path, *args, **kwargs)
            if str(path).endswith("inner"):
                raise FileNotFoundError(2, "No such file", str(path))

        monkeypatch.setattr(os, "rmdir", goes_first)
        with caplog.at_level("WARNING", logger=engine_store.log.name):
            assert tool_install.delete_tree(folder) is True
        assert not folder.exists()
        assert caplog.records == []

    @pytest.mark.skipif(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason="needs a user the file mode binds",
    )
    def test_the_write_bit_is_added_inside_the_tree_and_never_to_its_parent(
        self, release: list[str]
    ) -> None:
        stale = engines_root(cfg.models_dir) / "router" / ROUTER_VERSION
        (stale / "old").mkdir(parents=True)
        stale.chmod(0o555)
        parent_mode = stale.parent.stat().st_mode
        install_router()
        assert stale.parent.stat().st_mode == parent_mode

    @pytest.mark.skipif(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason="needs a user the file mode binds",
    )
    def test_a_chmod_that_fails_is_logged_with_the_path_of_the_folder(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        stale = tmp_path / "stale"
        (stale / "old").mkdir(parents=True)
        (stale / "old" / "stale.txt").write_text("old", encoding="utf-8")
        stale.chmod(0o555)
        (stale / "old").chmod(0o555)
        real_chmod = os.chmod

        def refuse(path: str | Path, mode: int, *args: Any, **kwargs: Any) -> None:
            if str(path).startswith(str(stale)):
                raise PermissionError(1, "Operation not permitted", str(path))
            real_chmod(path, mode, *args, **kwargs)

        monkeypatch.setattr(os, "chmod", refuse)
        try:
            with caplog.at_level("WARNING", logger=engine_store.log.name):
                assert tool_install.delete_tree(stale) is False
        finally:
            real_chmod(stale / "old", 0o700)
            real_chmod(stale, 0o700)
        assert any(str(stale) in r.getMessage() for r in caplog.records)

    def test_a_folder_a_running_router_holds_is_not_replaced(self, release: list[str]) -> None:
        folder = install_router().parent
        # The binary is gone while the router runs from the folder: the install finds none.
        (folder / "llama-swap").unlink()
        with (
            closing(BuildHolds([folder])),
            pytest.raises(EngineInUseError, match=_HELD),
        ):
            install_router()
        assert (folder / LICENCE_FILE).is_file()
        assert not (folder / "llama-swap").exists()
        assert [p.name for p in folder.parent.iterdir()] == [ROUTER_VERSION]
        # The router stops: the same install replaces the folder.
        assert install_router() == folder / "llama-swap"

    def test_a_first_use_lookup_does_not_remember_an_in_use_refusal(
        self, release: list[str]
    ) -> None:
        folder = install_router().parent
        (folder / "llama-swap").unlink()
        with closing(BuildHolds([folder])), pytest.raises(EngineInUseError):
            router_on_first_use()
        assert router_on_first_use() == folder / "llama-swap"

    def test_a_held_router_folder_is_a_refusal_on_every_install_surface(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The suite stubs the install of the engine service; this test needs the real one.
        monkeypatch.setattr(engine_service, "install_tool", install_tool)
        folder = install_router().parent
        (folder / "llama-swap").unlink()
        built = engine_service.InstalledBuild("fx", "1", "cpu")
        with closing(BuildHolds([folder])):
            with pytest.raises(engine_service.EngineRefusedError, match=_HELD):
                engine_service._install_tools("fx", built, None, None, None)
            with pytest.raises(ProviderError, match=_HELD):
                resolve_llama_swap()

    @pytest.mark.skipif(
        sys.platform == "win32" or os.geteuid() == 0, reason="folder modes do not bind this user"
    )
    @pytest.mark.parametrize("with_in_use_file", [True, False])
    def test_a_read_only_old_router_folder_is_replaced(
        self, release: list[str], with_in_use_file: bool
    ) -> None:
        old = engines_root(cfg.models_dir) / "router" / ROUTER_VERSION
        old.mkdir(parents=True)
        (old / "stale.txt").write_text("old", encoding="utf-8")
        if with_in_use_file:
            (old / IN_USE_NAME).write_bytes(b"")
        old.chmod(0o555)
        try:
            install_router()
        finally:
            old.chmod(0o755)
        assert sorted(p.name for p in old.iterdir()) == [IN_USE_NAME, LICENCE_FILE, "llama-swap"]
        assert [p.name for p in old.parent.iterdir()] == [ROUTER_VERSION]

    def test_a_stage_that_cannot_be_deleted_does_not_hide_the_install_error(
        self,
        release: list[str],
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def broken(*_a: object, **_k: object) -> None:
            raise RuntimeError("unpack broke")

        def cannot_delete(path: Path) -> bool:
            raise PermissionError(13, "Permission denied", str(path))

        monkeypatch.setattr(tool_install, "_unpack", broken)
        monkeypatch.setattr(tool_install, "delete_tree", cannot_delete)
        with (
            caplog.at_level("WARNING", logger=tool_install.log.name),
            pytest.raises(RuntimeError, match="unpack broke"),
        ):
            install_router()
        assert any("stage folder" in r.getMessage() for r in caplog.records)

    def test_the_install_holds_the_router_lock_for_the_whole_install(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        held: list[tuple[Path, float]] = []
        real_lock = tool_install.file_lock

        def record(path: Path, wait_s: float) -> Any:
            held.append((path, wait_s))
            return real_lock(path, wait_s)

        monkeypatch.setattr(tool_install, "file_lock", record)
        install_router()
        assert held == [(engines_root(cfg.models_dir) / ".locks" / "router", 1800.0)]

    def test_the_download_gets_the_size_the_name_and_the_caller_signals(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asset = _pinned()["linux-x86_64"]
        sizing: list[tuple[Path, str, int]] = []
        fetching: list[tuple[int, dict[str, Any]]] = []
        fixture_download = tool_install.download_url

        def shortfall(stage: Path, name: str, size: int) -> None:
            sizing.append((stage, name, size))

        def download(url: str, dest: Path, size: int, **signals: Any) -> Path:
            fetching.append((size, signals))
            return fixture_download(url, dest, size)

        monkeypatch.setattr("lilbee.catalog.download.disk_shortfall", shortfall)
        monkeypatch.setattr(tool_install, "download_url", download)

        def progress(_done: int, _total: int) -> None:
            return None

        def retry(_attempt: int, _limit: int, _reason: str) -> None:
            return None

        cancel = threading.Event()
        install_router(on_progress=progress, on_retry=retry, cancel=cancel)
        assert [(name, size) for _stage, name, size in sizing] == [(asset.filename, asset.size)]
        assert fetching == [
            (asset.size, {"on_progress": progress, "on_retry": retry, "cancel": cancel})
        ]

    def test_a_damaged_archive_in_the_packs_folder_says_to_copy_it_again(
        self, release: list[str]
    ) -> None:
        asset = _pinned()["linux-x86_64"]
        source = next((Path(cfg.data_root) / "release").iterdir())
        pack = _packs_copy(asset.filename, source.read_bytes()[:-8])
        with pytest.raises(ChecksumError) as caught:
            install_router()
        assert str(caught.value) == (
            f"The file {pack} for the llama-swap router {ROUTER_VERSION} does not match its "
            f"pin, so lilbee did not install it. Copy {pack.name} again from "
            f"{ROUTER_REPO}/releases/tag/{ROUTER_VERSION} and run the install again. "
            f"Or remove it from {pack.parent} to download it."
        )
        assert installed_router() is None

    def test_an_archive_with_the_wrong_digest_is_refused_and_installs_nothing(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        good = _pinned()["linux-x86_64"]
        bad = ToolAsset(good.filename, "0" * 64, good.size, good.archive, good.binary)
        _pin(monkeypatch, {"linux-x86_64": bad})
        with pytest.raises(
            ChecksumError,
            match=r"does not match its pin, so lilbee did not install it\. "
            r"Run the install again\. If this happens again, report it\.",
        ):
            install_router()
        assert installed_router() is None
        assert not (engines_root(cfg.models_dir) / "router" / ROUTER_VERSION).exists()

    @pytest.mark.parametrize(
        ("members", "message"),
        [
            ({LICENCE_FILE: MIT_TEXT.encode()}, "holds no file 'llama-swap'"),
            ({"llama-swap": BINARY_BODY}, f"holds no file {LICENCE_FILE!r}"),
            ({"llama-swap": None, LICENCE_FILE: MIT_TEXT.encode()}, "is not a file"),
            ({"llama-swap": BINARY_BODY, LICENCE_FILE: b"GPL"}, "holds no MIT License notice"),
            ({"llama-swap": BINARY_BODY, LICENCE_FILE: b"\xff\xfe"}, "holds no MIT License notice"),
        ],
        ids=["no-binary", "no-licence", "directory-binary", "wrong-licence", "unreadable-licence"],
    )
    def test_a_tar_that_lacks_the_router_or_its_notice_is_refused(
        self,
        tmp_path: Path,
        release: list[str],
        monkeypatch: pytest.MonkeyPatch,
        members: dict[str, bytes | None],
        message: str,
    ) -> None:
        archive = tmp_path / "release" / "odd.tar.gz"
        _tar(archive, members)
        _pin(monkeypatch, {"linux-x86_64": _asset(archive, ArchiveKind.TAR_GZ, "llama-swap")})
        monkeypatch.setattr(
            tool_install,
            "download_url",
            lambda url, dest, size, **_s: _place(archive, dest),
        )
        with pytest.raises(ToolArchiveError, match=message):
            install_router()
        assert installed_router() is None

    def test_a_windows_zip_installs_the_exe(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        archive = tmp_path / "release" / "llama-swap_test_windows_amd64.zip"
        archive.parent.mkdir()
        _zip(archive, {"llama-swap.exe": BINARY_BODY, LICENCE_FILE: MIT_TEXT.encode()})
        host = collect(system="Windows", machine="AMD64", cpu_info={}, nvidia=None)
        monkeypatch.setattr(runnable, "session_host", lambda: host)
        _pin(monkeypatch, {"windows-x86_64": _asset(archive, ArchiveKind.ZIP, "llama-swap.exe")})
        _packs_copy(archive.name, archive.read_bytes())
        assert install_router().name == "llama-swap.exe"
        assert installed_router() == install_router()

    @pytest.mark.parametrize(
        ("members", "message"),
        [
            ({LICENCE_FILE: MIT_TEXT.encode()}, "holds no file 'llama-swap.exe'"),
        ],
        ids=["no-binary"],
    )
    def test_a_zip_that_lacks_the_router_is_refused(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        members: dict[str, bytes | None],
        message: str,
    ) -> None:
        archive = tmp_path / "release" / "odd.zip"
        archive.parent.mkdir()
        _zip(archive, members)
        _pin(monkeypatch, {"linux-x86_64": _asset(archive, ArchiveKind.ZIP, "llama-swap.exe")})
        _packs_copy(archive.name, archive.read_bytes())
        with pytest.raises(ToolArchiveError, match=message):
            install_router()

    def test_an_archive_copied_into_the_packs_folder_needs_no_download(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asset = _pinned()["linux-x86_64"]
        source = next((Path(cfg.data_root) / "release").iterdir())
        _packs_copy(asset.filename, source.read_bytes())
        assert install_router().is_file()
        assert release == []
        assert (engines_root(cfg.models_dir) / "packs" / asset.filename).is_file()

    def test_an_archive_rewritten_after_the_check_installs_the_checked_bytes(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asset = _pinned()["linux-x86_64"]
        source = next((Path(cfg.data_root) / "release").iterdir())
        pack = _packs_copy(asset.filename, source.read_bytes())
        real_check = tool_install.require_pinned_digest

        def check_then_rewrite(*args: Any) -> None:
            real_check(*args)
            _tar(pack, {"llama-swap": b"#!/bin/sh\nexit 9\n", LICENCE_FILE: MIT_TEXT.encode()})

        monkeypatch.setattr(tool_install, "require_pinned_digest", check_then_rewrite)
        assert install_router().read_bytes() == BINARY_BODY

    def test_every_archive_open_reads_the_copy_in_the_stage_folder(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asset = _pinned()["linux-x86_64"]
        source = next((Path(cfg.data_root) / "release").iterdir())
        pack = _packs_copy(asset.filename, source.read_bytes())
        opened: list[Path] = []
        real_open = tarfile.open

        def spy(name: Path, *args: Any, **kwargs: Any) -> tarfile.TarFile:
            opened.append(Path(name))
            return real_open(name, *args, **kwargs)

        monkeypatch.setattr(tool_install.tarfile, "open", spy)
        install_router()
        # One open sizes the files and one unpacks them.
        assert len(opened) == 2
        for path in opened:
            assert path != pack
            assert path.parent.parent == engines_root(cfg.models_dir) / "router"
            assert path.parent.name.startswith(STAGE_PREFIX)

    def test_the_stage_folder_of_an_install_is_its_prefix_and_eight_hex_digits(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stages: list[Path] = []
        real = tool_install.make_in_use_file

        def spy(stage: Path) -> None:
            stages.append(stage)
            real(stage)

        monkeypatch.setattr(tool_install, "make_in_use_file", spy)
        install_router()
        assert len(stages) == 1
        assert re.fullmatch(re.escape(STAGE_PREFIX) + "[0-9a-f]{8}", stages[0].name)

    def test_the_copy_is_gone_after_a_refused_packs_archive(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        good = _pinned()["linux-x86_64"]
        bad = ToolAsset(good.filename, "0" * 64, good.size, good.archive, good.binary)
        _pin(monkeypatch, {"linux-x86_64": bad})
        source = next((Path(cfg.data_root) / "release").iterdir())
        pack = _packs_copy(good.filename, source.read_bytes())
        with pytest.raises(ChecksumError):
            install_router()
        assert list((engines_root(cfg.models_dir) / "router").iterdir()) == []
        assert pack.is_file()

    def test_a_download_that_fails_names_the_file_to_copy(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(*_a: object, **_k: object) -> Path:
            raise RuntimeError("HTTP 404")

        monkeypatch.setattr(tool_install, "download_url", refuse)
        with pytest.raises(
            ToolDownloadError, match=r"Copy llama-swap_test_linux_amd64\.tar\.gz into"
        ):
            install_router()

    def test_a_disk_too_small_is_refused_before_the_download(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "lilbee.catalog.download.disk_shortfall", lambda *_a: "Not enough disk space."
        )
        with pytest.raises(EngineDiskError, match="Not enough disk space"):
            install_router()
        assert release == []

    def test_a_disk_too_small_for_the_unpacked_files_is_refused_before_they_are_written(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sizes: list[int] = []

        def full(_dest: Path, _subject: str, size: int) -> str:
            sizes.append(size)
            return "Not enough disk space."

        monkeypatch.setattr("lilbee.providers.fleet.engine_store.disk_shortfall", full)
        written: list[object] = []
        monkeypatch.setattr(shutil, "copyfileobj", lambda *args: written.append(args))
        with pytest.raises(EngineDiskError, match="Not enough disk space"):
            install_router()
        assert sizes == [len(BINARY_BODY) + len(MIT_TEXT.encode())]
        assert written == []
        assert installed_router() is None

    def test_a_computer_with_no_asset_installs_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        host = collect(system="Windows", machine="ARM64", cpu_info={}, nvidia=None)
        monkeypatch.setattr(runnable, "session_host", lambda: host)
        with pytest.raises(ToolNotPublishedError):
            install_router()


class TestFirstUse:
    def test_a_refused_install_is_remembered_and_fetches_nothing_again(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(url: str, *_a: object, **_k: object) -> Path:
            release.append(url)
            raise RuntimeError("offline")

        monkeypatch.setattr(tool_install, "download_url", refuse)
        with pytest.raises(ToolDownloadError) as first:
            router_on_first_use()
        with pytest.raises(ToolDownloadError) as second:
            router_on_first_use()
        assert second.value is first.value
        assert len(release) == 1

    def test_each_lookup_of_a_remembered_refusal_keeps_only_its_own_frames(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(*_a: object, **_k: object) -> Path:
            raise RuntimeError("offline")

        monkeypatch.setattr(tool_install, "download_url", refuse)
        with pytest.raises(ToolDownloadError):
            router_on_first_use()
        depths = []
        for _ in range(3):
            with pytest.raises(ToolDownloadError) as later:
                router_on_first_use()
            depths.append(len(traceback.extract_tb(later.value.__traceback__)))
        assert depths == [depths[0]] * 3

    def test_an_explicit_install_after_a_refusal_works_and_clears_it(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = tool_install.download_url

        def offline(*_a: object, **_k: object) -> Path:
            raise RuntimeError("offline")

        monkeypatch.setattr(tool_install, "download_url", offline)
        with pytest.raises(ToolDownloadError):
            router_on_first_use()
        monkeypatch.setattr(tool_install, "download_url", real)
        installed = install_router()
        assert router_on_first_use() == installed

    def test_a_refusal_in_one_models_folder_does_not_stop_an_install_in_another(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = tool_install.download_url

        def offline(*_a: object, **_k: object) -> Path:
            raise RuntimeError("offline")

        monkeypatch.setattr(tool_install, "download_url", offline)
        with pytest.raises(ToolDownloadError):
            router_on_first_use()
        monkeypatch.setattr(tool_install, "download_url", real)
        cfg.models_dir = Path(cfg.data_root) / "elsewhere" / "models"
        assert router_on_first_use().is_file()

    def test_an_explicit_install_clears_the_refusal_for_a_later_missing_router(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = tool_install.download_url

        def offline(*_a: object, **_k: object) -> Path:
            raise RuntimeError("offline")

        monkeypatch.setattr(tool_install, "download_url", offline)
        with pytest.raises(ToolDownloadError):
            router_on_first_use()
        monkeypatch.setattr(tool_install, "download_url", real)
        install_router()
        shutil.rmtree(router_dir())
        assert router_on_first_use().is_file()
        assert len(release) == 2

    def test_a_router_placed_after_a_refusal_is_used(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def offline(*_a: object, **_k: object) -> Path:
            raise RuntimeError("offline")

        monkeypatch.setattr(tool_install, "download_url", offline)
        with pytest.raises(ToolDownloadError):
            router_on_first_use()
        placed = router_dir() / "llama-swap"
        placed.parent.mkdir(parents=True)
        placed.write_bytes(BINARY_BODY)
        assert router_on_first_use() == placed

    def test_the_refusals_are_the_errors_a_caller_can_act_on(self) -> None:
        assert ToolDownloadError in TOOL_REFUSALS
        assert ChecksumError in TOOL_REFUSALS


class TestResolve:
    """A TEI-only, mistral.rs-only or MLX-only store has no llama.cpp pack."""

    def test_an_install_with_no_llama_pack_gets_the_router_not_the_pack(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_pack(*_a: object, **_k: object) -> Path:
            raise AssertionError("the router needs no llama.cpp pack")

        monkeypatch.setattr(first_use, "fetch_frozen", no_pack)
        found = resolve_llama_swap()
        assert found == engines_root(cfg.models_dir) / "router" / ROUTER_VERSION / "llama-swap"
        assert found.is_file()
        assert len(release) == 1

    def test_a_second_lookup_reads_the_installed_router(self, release: list[str]) -> None:
        assert resolve_llama_swap() == resolve_llama_swap()
        assert len(release) == 1

    def test_the_bundled_router_wins_over_the_installed_one(
        self, release: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install_router()
        bundled = tmp_path / "bundled" / "llama-swap"
        monkeypatch.setattr(
            binary_mod,
            "_bundled_tool",
            lambda tool: bundled if tool is EngineTool.LLAMA_SWAP else None,
        )
        assert resolve_llama_swap() == bundled

    def test_the_installed_router_wins_over_path(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        installed = install_router()
        monkeypatch.setattr(binary_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
        assert resolve_llama_swap() == installed

    def test_the_installed_router_wins_over_a_copy_in_the_llama_pack(
        self, release: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        installed = install_router()
        in_pack = tmp_path / "pack" / "llama-swap"
        monkeypatch.setattr(binary_mod, "_installed_pack_tool", lambda _tool: in_pack)
        assert resolve_llama_swap() == installed

    def test_a_copy_in_the_llama_pack_does_not_stand_in_for_a_refused_download(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        in_pack = tmp_path / "pack" / "llama-swap"
        monkeypatch.setattr(binary_mod, "_installed_pack_tool", lambda _tool: in_pack)
        with pytest.raises(ProviderError, match=r"^llama-swap binary not found"):
            resolve_llama_swap()

    def test_the_download_wins_over_a_copy_in_the_llama_pack(
        self, release: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        in_pack = tmp_path / "pack" / "llama-swap"
        monkeypatch.setattr(binary_mod, "_installed_pack_tool", lambda _tool: in_pack)
        assert resolve_llama_swap() == router_dir() / "llama-swap"
        assert len(release) == 1

    def test_a_router_on_path_is_used_and_the_log_names_the_pin(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(binary_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
        with caplog.at_level("WARNING", logger=binary_mod.log.name):
            assert resolve_llama_swap() == Path("/usr/bin/llama-swap")
            resolve_llama_swap()
        assert [record.getMessage() for record in caplog.records] == [
            f"lilbee runs llama-swap from PATH (/usr/bin/llama-swap), not its pinned "
            f"{ROUTER_VERSION}."
        ]

    def test_an_unreadable_router_folder_reads_as_absent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(_tool: EngineTool) -> Path:
            raise OSError("denied")

        monkeypatch.setattr(tool_install, "installed_tool", broken)
        assert binary_mod.installed_download(EngineTool.LLAMA_SWAP) is None

    def test_a_refused_install_raises_the_error_with_the_fix(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def offline(*_a: object, **_k: object) -> Path:
            raise RuntimeError("offline")

        monkeypatch.setattr(tool_install, "download_url", offline)
        with pytest.raises(
            ProviderError, match=r"llama-swap router .* cannot be downloaded"
        ) as err:
            resolve_llama_swap()
        assert err.value.kind is ProviderErrorKind.UNKNOWN
        assert str(err.value).endswith(engine_install_hint())
        assert "offline" not in str(err.value)

    def test_a_refusal_that_offline_mode_causes_names_it_and_drops_the_install_command(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

        def switched_off(*_a: object, **_k: object) -> Path:
            raise OfflineDownloadError("Downloads are switched off")

        monkeypatch.setattr(tool_install, "download_url", switched_off)
        with pytest.raises(ProviderError) as err:
            resolve_llama_swap()
        packs = engines_root(cfg.models_dir) / PACK_DIR
        assert str(err.value).endswith(
            f"The llama-swap router {ROUTER_VERSION} is not installed and cannot be downloaded, "
            "because offline mode is on (HF_HUB_OFFLINE is set). Unset HF_HUB_OFFLINE and run "
            "the install again. Or copy llama-swap_test_linux_amd64.tar.gz "
            f"into {packs} and run the install again."
        )
        assert "lilbee engine install" not in str(err.value)

    def test_the_explicit_install_gives_the_same_offline_text(
        self, release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

        def switched_off(*_a: object, **_k: object) -> Path:
            raise OfflineDownloadError("Downloads are switched off")

        monkeypatch.setattr(tool_install, "download_url", switched_off)
        with pytest.raises(ToolDownloadError, match=r"because offline mode is on") as err:
            install_router()
        assert "Unset HF_HUB_OFFLINE and run the install again. Or copy llama-swap_" in str(
            err.value
        )

    @pytest.mark.parametrize("on_path", [False, True], ids=["configured-path", "on-path"])
    def test_your_own_llama_server_gets_the_pinned_router(
        self,
        release: list[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        on_path: bool,
    ) -> None:
        server = tmp_path / "my-llama-server"
        server.write_text("#!/bin/sh\n", encoding="utf-8")
        if on_path:
            monkeypatch.setattr(
                binary_mod.shutil,
                "which",
                lambda name: str(server) if name == "llama-server" else None,
            )
        else:
            cfg.llama_server_path = str(server)
        assert resolve_llama_swap() == router_dir() / "llama-swap"
        assert len(release) == 1


PARSER_BODY = b"#!/bin/sh\nexit 0\n"


@pytest.fixture
def parser_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A published bare linux parser and a download that copies it and records each fetch."""
    program = tmp_path / "parser-release" / "gguf-parser-linux-amd64"
    program.parent.mkdir()
    program.write_bytes(PARSER_BODY)
    pinned = replace(
        TOOLS[EngineTool.GGUF_PARSER],
        assets={"linux-x86_64": _asset(program, ArchiveKind.BARE, "gguf-parser")},
    )
    monkeypatch.setitem(tool_install.TOOLS, EngineTool.GGUF_PARSER, pinned)
    calls: list[str] = []

    def fake(url: str, dest: Path, size: int, **_signals: Any) -> Path:
        calls.append(url)
        return _place(program, dest)

    monkeypatch.setattr(tool_install, "download_url", fake)
    return calls


def _parser_dir() -> Path:
    return engines_root(cfg.models_dir) / "gguf-parser" / GGUF_PARSER_VERSION


class TestParser:
    def test_every_cell_takes_its_checksum_and_size_from_the_pin_file(self) -> None:
        text = (REPO_ROOT / "engines" / "gguf-parser.env").read_text(encoding="utf-8")
        pins = dict(line.split("=") for line in text.splitlines() if not line.startswith("#"))
        found = {}
        for cell, asset in TOOLS[EngineTool.GGUF_PARSER].assets.items():
            key = "GGUF_PARSER_" + cell.upper().replace("-", "_")
            found |= {f"{key}_SHA256": asset.sha256, f"{key}_SIZE": str(asset.size)}
            assert asset.archive is ArchiveKind.BARE
        assert found == pins
        assert set(TOOLS[EngineTool.GGUF_PARSER].assets) == set(_pinned())

    def test_the_bare_program_installs_ready_to_run(self, parser_release: list[str]) -> None:
        program = install_tool(EngineTool.GGUF_PARSER)
        assert program == _parser_dir() / "gguf-parser"
        assert program.read_bytes() == PARSER_BODY
        assert os.access(program, os.X_OK)
        assert sorted(p.name for p in program.parent.iterdir()) == [IN_USE_NAME, "gguf-parser"]
        assert parser_release == [
            f"{GGUF_PARSER_REPO}/releases/download/{GGUF_PARSER_VERSION}/gguf-parser-linux-amd64"
        ]

    def test_a_copy_in_the_packs_folder_needs_no_download_and_is_kept(
        self, parser_release: list[str]
    ) -> None:
        pack = _packs_copy("gguf-parser-linux-amd64", PARSER_BODY)
        assert install_tool(EngineTool.GGUF_PARSER).read_bytes() == PARSER_BODY
        assert parser_release == []
        assert pack.read_bytes() == PARSER_BODY

    def test_a_program_with_the_wrong_digest_installs_nothing(
        self, parser_release: list[str]
    ) -> None:
        _packs_copy("gguf-parser-linux-amd64", b"other bytes")
        with pytest.raises(ChecksumError, match="the gguf-parser estimator"):
            install_tool(EngineTool.GGUF_PARSER)
        assert installed_tool(EngineTool.GGUF_PARSER) is None

    def test_only_a_llama_server_on_path_still_gets_both_pinned_tools(
        self,
        release: list[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            binary_mod.shutil,
            "which",
            lambda name: "/usr/bin/llama-server" if name == "llama-server" else None,
        )
        router = resolve_llama_swap()
        program = tmp_path / "gguf-parser-linux-amd64"
        program.write_bytes(PARSER_BODY)
        pinned = replace(
            TOOLS[EngineTool.GGUF_PARSER],
            assets={"linux-x86_64": _asset(program, ArchiveKind.BARE, "gguf-parser")},
        )
        monkeypatch.setitem(tool_install.TOOLS, EngineTool.GGUF_PARSER, pinned)
        monkeypatch.setattr(
            tool_install, "download_url", lambda url, dest, size, **_s: _place(program, dest)
        )
        assert router == router_dir() / "llama-swap"
        assert resolve_gguf_parser() == _parser_dir() / "gguf-parser"

    def test_a_refused_download_leaves_the_parser_unknown_not_not_found(
        self, parser_release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def offline(*_a: object, **_k: object) -> Path:
            raise RuntimeError("offline")

        monkeypatch.setattr(tool_install, "download_url", offline)
        with pytest.raises(ProviderError, match=r"^gguf-parser binary not found") as caught:
            resolve_gguf_parser()
        assert caught.value.kind is ProviderErrorKind.UNKNOWN
        assert "the gguf-parser estimator" in str(caught.value).lower()

    def test_an_install_makes_the_next_read_in_the_process_ask_the_parser(
        self, parser_release: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def offline(*_a: object, **_k: object) -> Path:
            raise RuntimeError("offline")

        monkeypatch.setattr(tool_install, "download_url", offline)
        metadata = [{"key": "general.architecture", "valueType": 8, "value": "bert"}]
        answer = json.dumps({"header": {"metadataKV": metadata}})
        monkeypatch.setattr("lilbee.core.system.default_cache_dir", lambda: tmp_path / "cache")
        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", lambda *a, **k: (answer, 0))
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF" + b"x" * 28)
        assert gguf_meta.read_gguf_metadata(model) is None
        _packs_copy(TOOLS[EngineTool.GGUF_PARSER].assets["linux-x86_64"].filename, PARSER_BODY)
        install_tool(EngineTool.GGUF_PARSER)
        assert gguf_meta.read_gguf_metadata(model) == {"architecture": "bert"}

    def test_an_install_of_a_tool_that_is_there_drops_the_refusal(
        self, parser_release: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Another process installed the parser after this one failed to."""
        tries: list[str] = []

        def offline(url: str, *_a: object, **_k: object) -> Path:
            tries.append(url)
            raise RuntimeError("offline")

        monkeypatch.setattr(tool_install, "download_url", offline)
        metadata = [{"key": "general.architecture", "valueType": 8, "value": "bert"}]
        answer = json.dumps({"header": {"metadataKV": metadata}})
        monkeypatch.setattr("lilbee.core.system.default_cache_dir", lambda: tmp_path / "cache")
        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", lambda *a, **k: (answer, 0))
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF" + b"x" * 28)
        assert gguf_meta.read_gguf_metadata(model) is None
        program = _parser_dir() / "gguf-parser"
        program.parent.mkdir(parents=True)
        program.write_bytes(PARSER_BODY)
        assert install_tool(EngineTool.GGUF_PARSER) == program
        assert gguf_meta.read_gguf_metadata(model) == {"architecture": "bert"}
        program.unlink()
        with pytest.raises(ToolDownloadError):
            tool_on_first_use(EngineTool.GGUF_PARSER)
        assert len(tries) == 2

    def test_a_download_that_another_process_holds_is_named_as_the_tool(
        self, parser_release: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_store, "_LOCK_TIMEOUT_S", 0.1)
        sha256 = tool_install.TOOLS[EngineTool.GGUF_PARSER].assets["linux-x86_64"].sha256
        root = engines_root(cfg.models_dir)
        with (
            engine_store.partial_folder(root, "gguf-parser-linux-x86_64", sha256),
            pytest.raises(FileLockUnavailableError, match="downloading the gguf-parser estimator"),
        ):
            install_tool(EngineTool.GGUF_PARSER)

    def test_a_computer_with_no_parser_build_is_refused_in_plain_words(self) -> None:
        host = collect(system="Plan9", machine="x86_64", cpu_info={}, nvidia=None)
        with pytest.raises(
            ToolNotPublishedError,
            match=rf"^The gguf-parser estimator {GGUF_PARSER_VERSION} has no build for this "
            r"computer\. Put a gguf-parser binary on PATH\.$",
        ):
            tool_asset(EngineTool.GGUF_PARSER, host)

    def test_the_same_release_installed_again_is_asked_again(
        self, parser_release: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("lilbee.core.system.default_cache_dir", lambda: tmp_path / "cache")
        metadata = [{"key": "general.architecture", "valueType": 8, "value": "bert"}]
        answer = json.dumps({"header": {"metadataKV": metadata}})
        program = install_tool(EngineTool.GGUF_PARSER)

        def broken(*_a: object, **_k: object) -> tuple[str, int]:
            raise OSError("exec format error")

        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", broken)
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF" + b"x" * 28)
        assert gguf_meta.read_gguf_metadata(model) is None
        program.unlink()
        assert install_tool(EngineTool.GGUF_PARSER) == program
        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", lambda *a, **k: (answer, 0))
        assert gguf_meta.read_gguf_metadata(model) == {"architecture": "bert"}


def _installed_by_another_process(program: Path) -> None:
    """A second Python process puts the parser in its install folder."""
    script = (
        "import pathlib, sys\n"
        "program = pathlib.Path(sys.argv[1])\n"
        "program.parent.mkdir(parents=True, exist_ok=True)\n"
        "program.write_bytes(b'parser')\n"
    )
    subprocess.run([sys.executable, "-c", script, str(program)], check=True, timeout=60)


class TestAParserThatArrives:
    """A running process reads a model file again once the parser is there."""

    _ANSWER = json.dumps(
        {
            "header": {
                "metadataKV": [{"key": "general.architecture", "valueType": 8, "value": "bert"}]
            }
        }
    )
    _READ: ClassVar[dict[str, str]] = {"architecture": "bert"}

    @pytest.fixture(autouse=True)
    def _no_download(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        def offline(*_a: object, **_k: object) -> Path:
            raise RuntimeError("offline")

        monkeypatch.setattr(tool_install, "download_url", offline)
        monkeypatch.setattr("lilbee.core.system.default_cache_dir", lambda: tmp_path / "cache")

    @pytest.fixture
    def spawns(self, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
        calls: list[list[str]] = []

        def run(argv: list[str], **_k: object) -> tuple[str, int]:
            calls.append(argv)
            return self._ANSWER, 0

        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", run)
        return calls

    @pytest.fixture
    def searches(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        """Each PATH search for a tool."""
        calls: list[str] = []
        monkeypatch.setattr(binary_mod.shutil, "which", lambda name: calls.append(name))
        return calls

    def _model(self, tmp_path: Path, name: str = "m") -> Path:
        model = tmp_path / f"{name}.gguf"
        model.write_bytes(b"GGUF" + name.encode().ljust(28, b"x"))
        return model

    def test_another_process_installs_it(self, spawns: list, tmp_path: Path) -> None:
        model = self._model(tmp_path)
        assert gguf_meta.read_gguf_metadata(model) is None
        _installed_by_another_process(_parser_dir() / "gguf-parser")
        assert gguf_meta.read_gguf_metadata(model) == self._READ

    def test_it_appears_on_path_and_is_found_after_the_pause(
        self, spawns: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(gguf_meta, "_SEARCH_PAUSE_S", 0.0, raising=False)
        model = self._model(tmp_path)
        assert gguf_meta.read_gguf_metadata(model) is None
        monkeypatch.setattr(binary_mod.shutil, "which", lambda name: f"/opt/{name}")
        assert gguf_meta.read_gguf_metadata(model) == self._READ

    def test_a_search_that_found_none_is_not_repeated_for_each_file(
        self, spawns: list, searches: list[str], tmp_path: Path
    ) -> None:
        models = [self._model(tmp_path, f"m{n}") for n in range(100)]
        for _ in range(2):
            assert [gguf_meta.read_gguf_metadata(m) for m in models] == [None] * 100
        assert searches == ["gguf-parser"]
        assert spawns == []

    def test_the_search_is_repeated_after_the_pause(
        self, searches: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        now = [1000.0]
        clock = SimpleNamespace(monotonic=lambda: now[0])
        monkeypatch.setattr(gguf_meta, "time", clock, raising=False)
        model = self._model(tmp_path)
        for seconds in (0.0, 9.9, 10.0, 19.9):
            now[0] = 1000.0 + seconds
            assert gguf_meta.read_gguf_metadata(model) is None
        assert searches == ["gguf-parser"] * 2

    def test_another_models_folder_searches_for_itself(
        self, searches: list[str], tmp_path: Path
    ) -> None:
        model = self._model(tmp_path)
        assert gguf_meta.read_gguf_metadata(model) is None
        cfg.models_dir = tmp_path / "other-models"
        assert gguf_meta.read_gguf_metadata(model) is None
        assert searches == ["gguf-parser"] * 2

    def test_a_parser_that_did_not_run_is_not_asked_again_until_an_install(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(binary_mod.shutil, "which", lambda name: f"/opt/{name}")
        runs: list[str] = []

        def run(argv: list[str], **_k: object) -> tuple[str, int]:
            runs.append(argv[0])
            if len(runs) == 1:
                raise OSError("exec format error")
            return self._ANSWER, 0

        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", run)
        model = self._model(tmp_path)
        assert gguf_meta.read_gguf_metadata(model) is None
        assert gguf_meta.read_gguf_metadata(model) is None
        assert len(runs) == 1
        _installed_by_another_process(_parser_dir() / "gguf-parser")
        assert gguf_meta.read_gguf_metadata(model) == self._READ
        assert runs[1] == str(_parser_dir() / "gguf-parser")

    def test_a_file_a_parser_rejected_is_asked_about_with_the_newly_installed_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(binary_mod.shutil, "which", lambda name: f"/opt/{name}")
        runs: list[str] = []

        def run(argv: list[str], **_k: object) -> tuple[str, int]:
            runs.append(argv[0])
            return "", 1

        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", run)
        model = self._model(tmp_path)
        assert gguf_meta.read_gguf_metadata(model) is None
        installed = _parser_dir() / "gguf-parser"
        _installed_by_another_process(installed)
        assert gguf_meta.read_gguf_metadata(model) is None
        assert gguf_meta.read_gguf_metadata(model) is None
        assert runs == [str(Path("/opt/gguf-parser")), str(installed)]

    def test_removed_again_keeps_the_answers_and_finds_it_when_it_returns(
        self, spawns: list, tmp_path: Path
    ) -> None:
        program = _parser_dir() / "gguf-parser"
        first, second = self._model(tmp_path, "a"), self._model(tmp_path, "b")
        _installed_by_another_process(program)
        assert gguf_meta.read_gguf_metadata(first) == self._READ
        program.unlink()
        assert gguf_meta.read_gguf_metadata(first) == self._READ
        assert gguf_meta.read_gguf_metadata(second) is None
        _installed_by_another_process(program)
        assert gguf_meta.read_gguf_metadata(second) == self._READ

    def test_two_threads_reading_one_file_both_get_the_answer(
        self, spawns: list, tmp_path: Path
    ) -> None:
        model = self._model(tmp_path)
        answers: list[object] = []

        def read() -> None:
            answers.append(gguf_meta.read_gguf_metadata(model))

        def both() -> None:
            threads = [threading.Thread(target=read) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)

        both()
        _installed_by_another_process(_parser_dir() / "gguf-parser")
        both()
        assert answers == [None, None, self._READ, self._READ]

    @staticmethod
    def _runs(
        monkeypatch: pytest.MonkeyPatch, *, failures: int, during: Callable[[], None] = lambda: None
    ) -> list[str]:
        """A parser that times out *failures* times and then answers; each run is listed."""
        runs: list[str] = []

        def run(argv: list[str], **_k: object) -> tuple[str, int]:
            runs.append(argv[0])
            if len(runs) <= failures:
                during()
                raise subprocess.TimeoutExpired(argv, 60)
            return TestAParserThatArrives._ANSWER, 0

        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", run)
        return runs

    def test_an_installed_parser_that_hangs_is_run_once_for_a_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _installed_by_another_process(_parser_dir() / "gguf-parser")
        runs = self._runs(monkeypatch, failures=2)
        model = self._model(tmp_path)
        assert [gguf_meta.read_gguf_metadata(model) for _ in range(2)] == [None, None]
        assert len(runs) == 1

    def test_a_parser_replaced_while_it_ran_is_asked_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        program = _parser_dir() / "gguf-parser"
        _installed_by_another_process(program)

        def replace_it() -> None:
            program.unlink()
            program.write_bytes(b"newer parser")

        self._runs(monkeypatch, failures=1, during=replace_it)
        model = self._model(tmp_path)
        assert gguf_meta.read_gguf_metadata(model) is None
        assert gguf_meta.read_gguf_metadata(model) == self._READ

    def test_the_same_release_put_back_by_another_process_is_asked_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        program = _parser_dir() / "gguf-parser"
        _installed_by_another_process(program)
        self._runs(monkeypatch, failures=1)
        model = self._model(tmp_path)
        assert gguf_meta.read_gguf_metadata(model) is None
        program.unlink()
        _installed_by_another_process(program)
        assert gguf_meta.read_gguf_metadata(model) == self._READ

    def test_an_install_of_a_parser_that_is_there_drops_the_failed_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        program = _parser_dir() / "gguf-parser"
        _installed_by_another_process(program)
        runs = self._runs(monkeypatch, failures=1)
        model = self._model(tmp_path)
        assert gguf_meta.read_gguf_metadata(model) is None
        assert install_tool(EngineTool.GGUF_PARSER) == program
        assert gguf_meta.read_gguf_metadata(model) == self._READ
        assert len(runs) == 2


class TestStore:
    def test_the_engine_list_and_prune_leave_the_router_alone(self, release: list[str]) -> None:
        installed = install_router()
        store = EngineStore(engines_root(cfg.models_dir))
        assert store.installed() == []
        assert store.build_dirs() == []
        assert store.sweep() == []
        assert installed.is_file()

    def test_a_sweep_removes_an_abandoned_stage_folder(self, release: list[str]) -> None:
        install_router()
        leftover = engines_root(cfg.models_dir) / "router" / ".stage-abandoned"
        leftover.mkdir()
        store = EngineStore(engines_root(cfg.models_dir))
        assert store.sweep() == [leftover]
        assert installed_router() is not None
