"""llama-swap and gguf-parser, installed from their pinned upstream releases beside the packs."""

from __future__ import annotations

import logging
import os
import shutil
import stat
import tarfile
import threading
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from lilbee._generated.engine_pins import (
    GGUF_PARSER_FILES,
    GGUF_PARSER_REPO,
    GGUF_PARSER_VERSION,
    ROUTER_FILES,
    ROUTER_REPO,
    ROUTER_VERSION,
)
from lilbee.catalog import runnable
from lilbee.catalog.download import RetryCallback, download_url, pack_shortfall
from lilbee.catalog.download_progress import ProgressCallback
from lilbee.core.client_text import ClientFacing, for_client
from lilbee.core.config import active_config
from lilbee.core.file_replace import replace_past_sharing_refusal
from lilbee.core.security import FileLockUnavailableError, file_lock
from lilbee.providers.fleet import engine_archive
from lilbee.providers.fleet.binary import EngineTool
from lilbee.providers.fleet.build_use import make_in_use_file
from lilbee.providers.fleet.engine_store import (
    LOCK_DIR,
    PACK_DIR,
    PACK_FOLDER_NAME,
    STAGE_PREFIX,
    ChecksumError,
    EngineDiskError,
    EngineInUseError,
    PackUrlError,
    copy_with_digest,
    delete_tree,
    discard_build,
    engines_root,
    file_digest,
    missing_pack_text,
    partial_folder,
    require_pinned_digest,
    require_unpack_space,
    scratch_name,
)
from lilbee.providers.fleet.first_use import RefusedInstalls
from lilbee.providers.fleet.host_caps import HostCaps
from lilbee.providers.gguf_meta import forget_failed_runs
from lilbee.runtime.cancellation import CancelSignal

log = logging.getLogger(__name__)

LICENCE_FILE = "LICENSE.md"
_LICENCE_MARK = "MIT License"
_INSTALL_LOCK_S = 1800.0
# The next step an in-use refusal names.
_INSTALL_AGAIN = "install it again"


class ArchiveKind(StrEnum):
    """The form of a release asset: an archive, or the program file itself."""

    TAR_GZ = "tar.gz"
    ZIP = "zip"
    BARE = "bare"


class ToolNotPublishedError(ClientFacing, Exception):
    """The pinned release has no build of the tool for this computer."""


class ToolArchiveError(Exception):
    """The release asset does not hold the tool and its licence notice."""


class ToolDownloadError(Exception):
    """The release asset could not be downloaded."""


@dataclass(frozen=True)
class ToolAsset:
    """One downloadable release asset of a tool, for one computer."""

    filename: str
    sha256: str
    size: int
    archive: ArchiveKind
    binary: str


@dataclass(frozen=True)
class PinnedTool:
    """One tool at its pinned release, with the asset of each computer."""

    tool: EngineTool
    label: str
    folder: str
    version: str
    repository: str
    assets: Mapping[str, ToolAsset]


def _archive_kind(filename: str) -> ArchiveKind:
    for kind in (ArchiveKind.TAR_GZ, ArchiveKind.ZIP):
        if filename.endswith(f".{kind}"):
            return kind
    return ArchiveKind.BARE


def _assets(tool: EngineTool, files: Mapping[str, tuple[str, str, int]]) -> Mapping[str, ToolAsset]:
    return {
        cell: ToolAsset(
            filename=filename,
            sha256=sha256,
            size=size,
            archive=_archive_kind(filename),
            binary=f"{tool.value}.exe" if cell.startswith("windows") else tool.value,
        )
        for cell, (filename, sha256, size) in files.items()
    }


TOOLS: Mapping[EngineTool, PinnedTool] = {
    pinned.tool: pinned
    for pinned in (
        PinnedTool(
            tool=EngineTool.LLAMA_SWAP,
            label="the llama-swap router",
            folder="router",
            version=ROUTER_VERSION,
            repository=ROUTER_REPO,
            assets=_assets(EngineTool.LLAMA_SWAP, ROUTER_FILES),
        ),
        PinnedTool(
            tool=EngineTool.GGUF_PARSER,
            label="the gguf-parser estimator",
            folder=EngineTool.GGUF_PARSER.value,
            version=GGUF_PARSER_VERSION,
            repository=GGUF_PARSER_REPO,
            assets=_assets(EngineTool.GGUF_PARSER, GGUF_PARSER_FILES),
        ),
    )
}
"""The tools lilbee downloads for itself, each at its pinned release."""

TOOL_REFUSALS = (
    ToolNotPublishedError,
    ToolArchiveError,
    ToolDownloadError,
    ChecksumError,
    EngineDiskError,
    FileLockUnavailableError,
    PackUrlError,
    EngineInUseError,
    OSError,
)
"""The errors that stop a tool install for a reason the user can act on."""

_refusals = RefusedInstalls()
# One first-use install of a tool at a time; the callers that wait get its result.
_first_use_locks: Mapping[EngineTool, threading.Lock] = {tool: threading.Lock() for tool in TOOLS}


def _root() -> Path:
    return engines_root(active_config().models_dir)


def tool_dir(tool: EngineTool) -> Path:
    """The folder of the pinned build of *tool*, whether or not it is installed."""
    pinned = TOOLS[tool]
    return _root() / pinned.folder / pinned.version


def installed_tool(tool: EngineTool) -> Path | None:
    """*tool* of the pinned build, or ``None``; never installs."""
    for name in (tool.value, f"{tool.value}.exe"):
        found = tool_dir(tool) / name
        if found.is_file():
            return found
    return None


def tool_asset(tool: EngineTool, host: HostCaps) -> tuple[str, ToolAsset]:
    """The cell key and release asset of *tool* for *host*."""
    pinned = TOOLS[tool]
    cell = f"{host.os}-{host.arch}" if host.os is not None and host.arch is not None else ""
    asset = pinned.assets.get(cell)
    if asset is None:
        raise ToolNotPublishedError(
            f"{_sentence(pinned.label)} {pinned.version} has no build for this computer. "
            f"Put a {tool.value} binary on PATH."
        )
    return cell, asset


def _sentence(label: str) -> str:
    """*label* as the first words of a sentence."""
    return label[0].upper() + label[1:]


def _unpack_tar(archive: Path, names: tuple[str, ...], dest: Path) -> None:
    with tarfile.open(archive) as tar:
        for name in names:
            try:
                member = tar.getmember(name)
            except KeyError:
                raise for_client(ToolArchiveError(f"The archive holds no file {name!r}.")) from None
            source = tar.extractfile(member) if member.isfile() else None
            if source is None:
                raise for_client(ToolArchiveError(f"The archive entry {name!r} is not a file."))
            with source, (dest / name).open("wb") as target:
                shutil.copyfileobj(source, target)


def _unpack_zip(archive: Path, names: tuple[str, ...], dest: Path) -> None:
    with zipfile.ZipFile(archive) as bundle:
        for name in names:
            try:
                info = bundle.getinfo(name)
            except KeyError:
                raise for_client(ToolArchiveError(f"The archive holds no file {name!r}.")) from None
            with bundle.open(info) as source, (dest / name).open("wb") as target:
                shutil.copyfileobj(source, target)


_UNPACKERS: Mapping[ArchiveKind, Callable[[Path, tuple[str, ...], Path], None]] = {
    ArchiveKind.TAR_GZ: _unpack_tar,
    ArchiveKind.ZIP: _unpack_zip,
}


def _unpack_archive(asset: ToolAsset, archive: Path, stage: Path, subject: str) -> None:
    """Write the tool and its licence notice from *archive* into *stage*."""
    names = (asset.binary, LICENCE_FILE)
    size = sum(member.size for member in engine_archive.members(archive) if member.name in names)
    require_unpack_space(stage, subject, size)
    _UNPACKERS[asset.archive](archive, names, stage)
    if _LICENCE_MARK not in (stage / LICENCE_FILE).read_text(encoding="utf-8", errors="replace"):
        raise for_client(ToolArchiveError(f"The archive holds no {_LICENCE_MARK} notice."))


def _unpack(asset: ToolAsset, archive: Path, stage: Path, subject: str) -> None:
    """Write the tool from the checked *archive* into *stage*, ready to run."""
    binary = stage / asset.binary
    if asset.archive is ArchiveKind.BARE:
        archive.replace(binary)
    else:
        _unpack_archive(asset, archive, stage, subject)
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)


def _fetch(
    pinned: PinnedTool,
    asset: ToolAsset,
    stage: Path,
    held: Path,
    on_progress: ProgressCallback | None,
    on_retry: RetryCallback | None,
    cancel: CancelSignal | None,
) -> tuple[Path, str, Path | None]:
    """A private copy of *asset* in *stage* or *held*, its sha256 and the packs file it came from.

    The packs copy is used when it exists, else the file is downloaded and the last item is None.
    """
    pack = _root() / PACK_DIR / asset.filename
    if pack.is_file():
        private = stage / pack.name
        return private, copy_with_digest(pack, private), pack
    url = f"{pinned.repository}/releases/download/{pinned.version}/{asset.filename}"
    shortfall = pack_shortfall(held, url, asset.size)
    if shortfall is not None:
        raise for_client(EngineDiskError(shortfall))
    try:
        downloaded = download_url(
            url, held, asset.size, on_progress=on_progress, on_retry=on_retry, cancel=cancel
        )
    except (OSError, RuntimeError) as exc:
        subject = f"{_sentence(pinned.label)} {pinned.version}"
        raise for_client(
            ToolDownloadError(missing_pack_text(subject, pack, exc)),
            missing_pack_text(subject, pack, exc, PACK_FOLDER_NAME),
        ) from exc
    return downloaded, file_digest(downloaded), None


def _discard(folder: Path, label: str) -> None:
    """Delete a folder of the install; a failure is logged so the install's own error is raised."""
    try:
        delete_tree(folder)
    except OSError:
        log.warning("The %s folder %s stays after the install.", label, folder, exc_info=True)


def install_tool(
    tool: EngineTool,
    *,
    on_progress: ProgressCallback | None = None,
    on_retry: RetryCallback | None = None,
    cancel: CancelSignal | None = None,
) -> Path:
    """Install the pinned *tool* once and return it; a second caller finds it installed.

    A copy of the release file in the packs folder is used with no download. The file is copied
    into the stage folder, hashed as it is copied, and read only from that copy. An installed
    tool also drops the failed parser runs and the remembered refusal.
    """
    pinned = TOOLS[tool]
    cell, asset = tool_asset(tool, runnable.session_host())
    root = _root()
    with file_lock(root / LOCK_DIR / pinned.folder, _INSTALL_LOCK_S):
        found = installed_tool(tool)
        if found is None:
            found = _install_release(tool, cell, asset, on_progress, on_retry, cancel)
    forget_failed_runs()
    _refusals.forget(_refusal_key(tool))
    return found


def _install_release(
    tool: EngineTool,
    cell: str,
    asset: ToolAsset,
    on_progress: ProgressCallback | None,
    on_retry: RetryCallback | None,
    cancel: CancelSignal | None,
) -> Path:
    """Stage, check and place *asset*; the caller holds the lock of the tool."""
    pinned = TOOLS[tool]
    root = _root()
    final = tool_dir(tool)
    stage = final.parent / scratch_name(STAGE_PREFIX)
    stage.mkdir(parents=True)
    try:
        with partial_folder(
            root, f"{pinned.folder}-{cell}", asset.sha256, downloading=pinned.label
        ) as held:
            archive, digest, source = _fetch(
                pinned, asset, stage, held, on_progress, on_retry, cancel
            )
            try:
                releases = f"{pinned.repository}/releases/tag/{pinned.version}"
                subject = f"{pinned.label} {pinned.version}"
                require_pinned_digest(subject, digest, asset.sha256, source, releases)
                _unpack(asset, archive, stage, subject)
            finally:
                _discard(held, "partial download")
        archive.unlink(missing_ok=True)
        make_in_use_file(stage)
        if os.path.lexists(final):
            discard_build(final, _INSTALL_AGAIN)
        replace_past_sharing_refusal(stage, final)
    finally:
        _discard(stage, "stage")
    return final / asset.binary


def _refusal_key(tool: EngineTool) -> tuple[str, str, str]:
    pinned = TOOLS[tool]
    return (str(_root()), pinned.version, pinned.folder)


def tool_on_first_use(tool: EngineTool) -> Path:
    """*tool*, installed when absent; a refused install is remembered for the process.

    Raises one of ``TOOL_REFUSALS``; each later lookup raises the same refusal and fetches
    nothing. ``install_tool`` always tries again.
    """
    found = installed_tool(tool)
    if found is not None:
        return found
    key = _refusal_key(tool)
    with _first_use_locks[tool]:
        _refusals.raise_if_refused(key)
        try:
            return install_tool(tool)
        except TOOL_REFUSALS as exc:
            _refusals.remember(key, exc)
            raise
