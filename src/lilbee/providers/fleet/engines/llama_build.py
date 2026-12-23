"""The llama.cpp build of the llama-server that runs, against the build lilbee pins."""

from __future__ import annotations

import functools
import os
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import version as installed_version
from pathlib import Path
from typing import Protocol

from lilbee._generated.engine_archs import (
    ENGINE_LLAMA_CPP_REF,
    LLAMA_CPP_BASE_BUILD,
    LLAMA_CPP_COMMIT,
)
from lilbee.catalog import runnable
from lilbee.core.config import active_config
from lilbee.providers.fleet.binary import (
    EngineSource,
    binary_signature,
    llama_server_runtime_env,
    llama_server_source,
    wheel_engine_pin,
)
from lilbee.providers.fleet.engine_index import PUBLISHED, public_version
from lilbee.providers.fleet.engine_record import wheel_cell
from lilbee.providers.fleet.engine_store import EngineStore, engines_root
from lilbee.providers.fleet.engines.llama import LLAMA

_PROBE_TIMEOUT_S = 10.0
_NEW_VERSION_LINE = re.compile(r"^version: \S+ \(build (\d+), commit (\w+)\)", re.MULTILINE)
_OLD_VERSION_LINE = re.compile(r"^version: (\d+) \((\w+)\)", re.MULTILINE)
_COMMIT = re.compile(r"[0-9a-f]{7,40}")
_FORK_REF = re.compile(r"memory-\d{8}-\d{6}")
_BUILD_REF = re.compile(r"b(\d+)")
_WHEEL_PIN_PREFIX = "llama-cpp-"
# A pack wheel is 1.<upstream build>.<release build>.
_PACK_RELEASE_PARTS = 3
# A shallow clone of the source prints build 0 or 1, which is no build number.
_SHALLOW_BUILDS = 1

_MESSAGE = (
    "llama-server {file} is build {build}, older than the pinned build {pinned}. "
    "A model the pinned build loads can fail to load on it."
)
_FAILED_LOAD = (
    "The engine is older than the pinned build, which is the likely cause: "
    "llama-server {file} is build {build}, pinned {pinned}. {remedy}"
)
_REMEDIES = {
    EngineSource.OVERRIDE: "Point LILBEE_LLAMA_SERVER_PATH at a newer llama-server, or unset it.",
    EngineSource.PATH: (
        "Update that llama-server, or run 'lilbee engine install llama.cpp' "
        "to use the llama.cpp pack."
    ),
    EngineSource.WHEEL: "Reinstall lilbee so that its engine matches.",
}
_PACK_UPDATE_REMEDY = "Run 'lilbee engine update llama.cpp'."
_PACK_UNPUBLISHED_REMEDY = "No llama.cpp pack at build {pinned} or newer is published yet."


class BuildState(StrEnum):
    """How the running engine's build compares with the pinned one."""

    OLDER = "older"
    CURRENT = "current"
    NEWER = "newer"
    UNKNOWN = "unknown"


class OfferedUpdate(Protocol):
    """A newer pack offered for one installed build."""

    @property
    def engine(self) -> str: ...
    @property
    def version(self) -> str: ...
    @property
    def backend(self) -> str: ...
    @property
    def new_version(self) -> str: ...


@dataclass(frozen=True)
class ServerBuild:
    """The llama-server that runs, its build, and the pinned build it is compared with."""

    source: EngineSource
    file: Path
    state: BuildState
    build: str | None
    pinned_build: str
    remedy: str | None = None

    @property
    def description(self) -> str | None:
        """What is wrong with an older engine, without the remedy; None for any other state."""
        if self.state is not BuildState.OLDER:
            return None
        return _MESSAGE.format(file=self.file, build=self.build, pinned=self.pinned_build)

    @property
    def message(self) -> str | None:
        """The description followed by the remedy."""
        return None if self.description is None else f"{self.description} {self.remedy}"

    @property
    def failed_load_sentence(self) -> str | None:
        """The sentence a failed load adds for an older engine."""
        if self.state is not BuildState.OLDER:
            return None
        return _FAILED_LOAD.format(
            file=self.file, build=self.build, pinned=self.pinned_build, remedy=self.remedy
        )

    def payload(self) -> dict[str, str | None]:
        """The record as plain data, the same on the CLI, REST and MCP."""
        return {
            "source": self.source.value,
            "file": str(self.file),
            "build": self.build,
            "pinned_build": self.pinned_build,
            "state": self.state.value,
            "remedy": self.remedy,
        }


@dataclass(frozen=True)
class _Reading:
    """What one engine file says about its build: a state and, when known, its label."""

    state: BuildState
    build: str | None = None
    pinned: str = LLAMA_CPP_BASE_BUILD


_UNKNOWN = _Reading(BuildState.UNKNOWN)


def server_build(offers: Sequence[OfferedUpdate] | None = None) -> ServerBuild | None:
    """The build of the llama-server a launch would run, or None when there is none.

    Read-only: it installs and downloads nothing. *offers* are the pack updates the caller
    already knows; without them the cached pack list is read.
    """
    found = llama_server_source()
    if found is None:
        return None
    source, file = found
    reading = _read(source, file)
    remedy = None
    if reading.state is BuildState.OLDER:
        remedy = _REMEDIES.get(source) or _pack_remedy(offers)
    return ServerBuild(source, file, reading.state, reading.build, reading.pinned, remedy)


def _read(source: EngineSource, file: Path) -> _Reading:
    """The build of *file*, read as its source states it."""
    if source is EngineSource.WHEEL:
        return _read_wheel_ref(wheel_engine_pin())
    if source is EngineSource.PACK:
        return _compare(_pack_number(LLAMA.pack_pin()["version"]))
    return _probe(file)


def _base_number() -> int:
    return int(LLAMA_CPP_BASE_BUILD.removeprefix("b"))


def _compare(number: int | None, label: str | None = None) -> _Reading:
    """*number* against the upstream base build; unknown when there is no number."""
    if number is None:
        return _UNKNOWN
    base = _base_number()
    if number < base:
        return _Reading(BuildState.OLDER, label or f"b{number}")
    return _Reading(BuildState.CURRENT if number == base else BuildState.NEWER)


def _read_wheel_ref(pin: str | None) -> _Reading:
    """The build of a wheel engine, from the ref in its pin string."""
    if pin is None or not pin.startswith(_WHEEL_PIN_PREFIX):
        return _UNKNOWN
    ref = pin.removeprefix(_WHEEL_PIN_PREFIX).partition("+")[0]
    number = _BUILD_REF.fullmatch(ref)
    if number is not None:
        return _compare(int(number.group(1)))
    if not (_FORK_REF.fullmatch(ref) and _FORK_REF.fullmatch(ENGINE_LLAMA_CPP_REF)):
        return _UNKNOWN
    # Two fork tags of one form order by their timestamps.
    if ref < ENGINE_LLAMA_CPP_REF:
        return _Reading(BuildState.OLDER, ref, ENGINE_LLAMA_CPP_REF)
    state = BuildState.CURRENT if ref == ENGINE_LLAMA_CPP_REF else BuildState.NEWER
    return _Reading(state, pinned=ENGINE_LLAMA_CPP_REF)


def _pack_number(version: str) -> int | None:
    """The upstream build in a pack version ``1.<N>.<release>``, or None for another shape."""
    release = public_version(version).release
    if len(release) != _PACK_RELEASE_PARTS or release[0] != 1:
        return None
    return release[1]


def _probe(file: Path) -> _Reading:
    """The build that *file* prints for ``--version``, read once for each file signature."""
    return _probe_cached(file, binary_signature(file))


@functools.lru_cache(maxsize=8)
def _probe_cached(file: Path, _signature: str) -> _Reading:
    try:
        probe = subprocess.run(  # noqa: S603 - argv is the resolved engine and a literal
            [str(file), "--version"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=_PROBE_TIMEOUT_S,
            check=False,
            env={**os.environ, **llama_server_runtime_env(file)},
        )
    except (OSError, subprocess.SubprocessError):
        return _UNKNOWN
    if probe.returncode != 0:
        return _UNKNOWN
    return _read_version_text(f"{probe.stdout}\n{probe.stderr}")


def _read_version_text(text: str) -> _Reading:
    """The build in ``--version`` output; a commit of the pinned source is current."""
    match = _NEW_VERSION_LINE.search(text) or _OLD_VERSION_LINE.search(text)
    if match is None:
        return _UNKNOWN
    number, commit = int(match.group(1)), match.group(2)
    if _COMMIT.fullmatch(commit) and LLAMA_CPP_COMMIT.startswith(commit):
        return _Reading(BuildState.CURRENT)
    if number <= _SHALLOW_BUILDS:
        return _UNKNOWN
    return _compare(number)


def _pack_remedy(offers: Sequence[OfferedUpdate] | None) -> str:
    """The update command when a pack at the pinned build or newer is offered."""
    pin = LLAMA.pack_pin()
    running = (LLAMA.name.value, pin["version"], pin["backend"])
    offered = (
        [o.new_version for o in offers if (o.engine, o.version, o.backend) == running]
        if offers is not None
        else _cached_offers(running)
    )
    if any((_pack_number(v) or 0) >= _base_number() for v in offered):
        return _PACK_UPDATE_REMEDY
    return _PACK_UNPUBLISHED_REMEDY.format(pinned=LLAMA_CPP_BASE_BUILD)


def _cached_offers(running: tuple[str, str, str]) -> list[str]:
    """The versions the cached pack list offers for the *running* build."""
    # circular: engine_update -> engines.choice -> llama_build, which choice discovers
    from lilbee.providers.fleet.engine_update import newer_pack, offer_rows

    config = active_config()
    folder = engines_root(config.models_dir)
    rows = offer_rows(config.engine_index_url, config.models_dir)
    known = PUBLISHED.effective_rows(folder)
    host = runnable.session_host()
    found: list[str] = []
    for build in EngineStore(folder).installed():
        if (build.engine, build.version, build.backend) != running:
            continue
        row = newer_pack(build, host, installed_version("lilbee"), rows, known)
        if row is not None:
            found.append(wheel_cell(row["file"], row["file"]).version)
    return found
