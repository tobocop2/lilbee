"""Whether a newer lilbee release exists, and the command that installs it."""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import distribution
from pathlib import Path

from packaging.version import InvalidVersion, Version

from lilbee._frozen import is_frozen
from lilbee.app.version import get_version
from lilbee.cli.tui import messages as msg
from lilbee.core.cached_fetch import fetch_json, is_fresh, write_cache
from lilbee.core.config import cfg

CACHE_NAME = ".release-check.json"
CACHE_TTL_S = 24 * 3600
FETCH_TIMEOUT_S = 3.0
NPM_SENTINEL = "LILBEE_LAUNCHER_ACTIVE"
IMAGE_TAG_VARIABLE = "LILBEE_IMAGE_TAG"
FLATPAK_VARIABLE = "FLATPAK_ID"
FLATPAK_APP_ID = "io.github.tobocop2.lilbee"
HOMEBREW_ROOT = "/Cellar/"
SCOOP_ROOT = "/scoop/apps/"
CONTAINER_MARKERS = ("/.dockerenv", "/run/.containerenv")
PACMAN_DB = Path("/var/lib/pacman/local")
_CACHE_LABEL = "release check"
_FETCH_LABEL = "latest release"
_PIP_INSTALLERS = frozenset({"pip", "uv"})


class InstallChannel(StrEnum):
    """How this copy of lilbee was installed."""

    PIP = "pip"
    PIPX = "pipx"
    UV_TOOL = "uv_tool"
    NPM = "npm"
    AUR = "aur"
    FLATPAK = "flatpak"
    DOCKER = "docker"
    HOMEBREW = "homebrew"
    SCOOP = "scoop"
    EXECUTABLE = "executable"
    UNKNOWN = "unknown"


_COMMANDS: dict[InstallChannel, str] = {
    InstallChannel.PIP: "pip install --upgrade lilbee",
    InstallChannel.PIPX: "pipx upgrade lilbee",
    InstallChannel.UV_TOOL: "uv tool upgrade lilbee",
    InstallChannel.NPM: "npm install -g lilbee@latest",
    InstallChannel.AUR: msg.RELEASE_UPGRADE_AUR,
    InstallChannel.FLATPAK: "flatpak update {name}",
    InstallChannel.DOCKER: "docker pull ghcr.io/tobocop2/lilbee:{name}",
    InstallChannel.HOMEBREW: "brew upgrade {name}",
    InstallChannel.SCOOP: "scoop update {name}",
    InstallChannel.EXECUTABLE: "https://github.com/tobocop2/lilbee/releases/latest",
}
_DEFAULT_NAMES: dict[InstallChannel, str] = {
    InstallChannel.AUR: "lilbee",
    InstallChannel.DOCKER: "latest",
    InstallChannel.HOMEBREW: "lilbee",
    InstallChannel.SCOOP: "lilbee",
    InstallChannel.FLATPAK: FLATPAK_APP_ID,
}
# The commands that must ask for a pre-release by name.
_PRERELEASE_COMMANDS: dict[InstallChannel, str] = {
    InstallChannel.PIP: "pip install --upgrade --pre lilbee",
    InstallChannel.PIPX: "pipx upgrade --pip-args=--pre lilbee",
    InstallChannel.UV_TOOL: "uv tool upgrade --prerelease=allow lilbee",
}
# The commands that must ask for a release candidate by name.
_CANDIDATE_COMMANDS: dict[InstallChannel, str] = {
    InstallChannel.NPM: "npm install -g lilbee@rc",
}
_CANDIDATE_PHASE = "rc"


@dataclass(frozen=True)
class HostFacts:
    """What one channel detection reads from the running process."""

    frozen: bool
    installer: str | None
    editable: bool
    prefix: str
    exe: str
    env: tuple[tuple[str, str], ...]
    existing: frozenset[str]
    pacman_package: str | None


@dataclass(frozen=True)
class Release:
    """The fields of the latest-release reply that decide the notice."""

    tag_name: str
    prerelease: bool
    draft: bool


def detect_channel(facts: HostFacts) -> InstallChannel:
    """The install channel; ``UNKNOWN`` when the facts do not name one."""
    if dict(facts.env).get(NPM_SENTINEL) == "1":
        return InstallChannel.NPM
    if facts.frozen:
        return _frozen_channel(facts)
    if facts.editable or facts.installer not in _PIP_INSTALLERS:
        return InstallChannel.UNKNOWN
    prefix = facts.prefix.replace("\\", "/")
    if "/pipx/venvs/" in prefix:
        return InstallChannel.PIPX
    if "/uv/tools/" in prefix:
        return InstallChannel.UV_TOOL
    return InstallChannel.PIP


def _frozen_channel(facts: HostFacts) -> InstallChannel:
    if dict(facts.env).get(FLATPAK_VARIABLE, "").startswith(FLATPAK_APP_ID):
        return InstallChannel.FLATPAK
    # An AUR install inside distrobox or toolbox has both; pacman owns the file.
    if facts.pacman_package:
        return InstallChannel.AUR
    if facts.existing.intersection(CONTAINER_MARKERS):
        return InstallChannel.DOCKER
    if _package_below(facts.exe, HOMEBREW_ROOT):
        return InstallChannel.HOMEBREW
    if _package_below(facts.exe, SCOOP_ROOT):
        return InstallChannel.SCOOP
    return InstallChannel.EXECUTABLE


def _package_below(exe: str, root: str) -> str | None:
    """The lilbee package folder directly below *root* in the path *exe*."""
    _, found, rest = exe.replace("\\", "/").partition(root)
    name = rest.split("/", 1)[0]
    return name if found and name.startswith("lilbee") else None


def upgrade_command(
    channel: InstallChannel, name: str | None, version: Version | None = None
) -> str | None:
    """The command for *channel* to get *version*, with *name* as its package, app id or image tag."""
    template = _COMMANDS.get(channel)
    if version is not None and version.is_prerelease:
        template = _PRERELEASE_COMMANDS.get(channel, template)
    if version is not None and version.pre is not None and version.pre[0] == _CANDIDATE_PHASE:
        template = _CANDIDATE_COMMANDS.get(channel, template)
    if template is None:
        return None
    return template.format(name=name or _DEFAULT_NAMES.get(channel, ""))


def _command_name(channel: InstallChannel, facts: HostFacts) -> str | None:
    match channel:
        case InstallChannel.DOCKER:
            return dict(facts.env).get(IMAGE_TAG_VARIABLE)
        case InstallChannel.FLATPAK:
            return dict(facts.env).get(FLATPAK_VARIABLE)
        case InstallChannel.HOMEBREW:
            return _package_below(facts.exe, HOMEBREW_ROOT)
        case InstallChannel.SCOOP:
            return _package_below(facts.exe, SCOOP_ROOT)
        case _:
            return facts.pacman_package


def newer_release(current: str, tag: str, prerelease: bool, draft: bool) -> str | None:
    """The version of *tag* when it is a published release above *current*, else ``None``."""
    if prerelease or draft:
        return None
    try:
        latest = Version(tag.removeprefix("v"))
        running = Version(current)
    except InvalidVersion:
        return None
    # An all-zero version is a build that was never stamped with its release.
    if not any(running.release) or latest <= running:
        return None
    return str(latest)


def _checked_release(data: object) -> Release | None:
    # The reply is untyped JSON.
    if not isinstance(data, dict):
        return None
    tag = data.get("tag_name")
    prerelease = data.get("prerelease", False)
    draft = data.get("draft", False)
    if not (isinstance(tag, str) and isinstance(prerelease, bool) and isinstance(draft, bool)):
        return None
    return Release(tag, prerelease, draft)


class _ReleaseCheck:
    """One check for each process."""

    def __init__(self) -> None:
        self._claimed = False
        self._lock = threading.Lock()

    def claim(self) -> bool:
        """True for the first caller of the process."""
        with self._lock:
            first, self._claimed = not self._claimed, True
            return first

    def reset(self) -> None:
        with self._lock:
            self._claimed = False


_CHECK = _ReleaseCheck()


def reset_release_check() -> None:
    """Forget that this process already checked."""
    _CHECK.reset()


def release_line(url: str, cache: Path, facts: HostFacts, current: str, now: float) -> str | None:
    """The notice to show, or ``None``; an empty *url* turns the check off.

    *cache* is stamped before the request, so one request a day is made whatever
    its outcome, and a notice comes only from a request that succeeds.
    """
    if not url or not _CHECK.claim():
        return None
    channel = detect_channel(facts)
    if channel is InstallChannel.UNKNOWN or is_fresh(cache, now, CACHE_TTL_S):
        return None
    if not write_cache(cache, None, label=_CACHE_LABEL):
        return None
    release = fetch_json(url, _checked_release, label=_FETCH_LABEL, timeout=FETCH_TIMEOUT_S)
    if release is None:
        return None
    version = newer_release(current, release.tag_name, release.prerelease, release.draft)
    if version is None:
        return None
    name = _command_name(channel, facts)
    command = upgrade_command(channel, name, Version(version))
    return msg.RELEASE_AVAILABLE.format(version=version, command=command)


def pending_release_line() -> str | None:
    """The notice for this process, from the live setting and host."""
    if not cfg.release_check_url:
        return None
    cache = cfg.models_dir.parent / CACHE_NAME
    return release_line(cfg.release_check_url, cache, host_facts(), get_version(), time.time())


def host_facts() -> HostFacts:
    """Read the facts of the running process."""
    frozen = is_frozen()
    exe = _launched_program()
    return HostFacts(
        frozen=frozen,
        installer=None if frozen else _installer(),
        editable=not frozen and _is_editable(),
        prefix=sys.prefix,
        exe=exe,
        env=tuple(
            (name, os.environ[name])
            for name in (NPM_SENTINEL, IMAGE_TAG_VARIABLE, FLATPAK_VARIABLE)
            if name in os.environ
        ),
        existing=frozenset(path for path in CONTAINER_MARKERS if os.path.exists(path)),
        pacman_package=_pacman_owner(exe) if frozen else None,
    )


def _launched_program() -> str:
    """The real path of the program the user started; a onefile build keeps it in ``argv[0]``."""
    program = sys.argv[0]
    return os.path.realpath(shutil.which(program) or program)


def _install_record(name: str) -> str | None:
    """The text of the file *name* that the installer left in the package metadata."""
    for path in distribution("lilbee").files or ():
        if path.name == name and path.parent.name.endswith(".dist-info"):
            return path.read_text(encoding="utf-8")
    return None


def _installer() -> str | None:
    text = _install_record("INSTALLER")
    return None if text is None else text.strip()


def _is_editable() -> bool:
    text = _install_record("direct_url.json")
    if text is None:
        return False
    try:
        data = json.loads(text)
    except ValueError:
        # An unreadable origin record names no channel.
        return True
    return bool(data.get("dir_info", {}).get("editable"))


def _pacman_owner(exe: str) -> str | None:
    """The pacman package whose file list holds *exe*, or ``None``."""
    listed = exe.lstrip("/")
    for files in PACMAN_DB.glob("lilbee*/files"):
        try:
            entries = files.read_text(encoding="utf-8").splitlines()
        except (OSError, ValueError):
            continue
        if listed in entries:
            # The folder is named <package>-<version>-<release>.
            return files.parent.name.rsplit("-", 2)[0]
    return None
