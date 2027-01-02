"""Engine builds installed side by side on disk, one directory per build, a record written last."""

from __future__ import annotations

import codecs
import errno
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import sys
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path, PurePosixPath, PureWindowsPath

from lilbee.catalog.download import (
    OfflineDownloadError,
    RetryCallback,
    disk_shortfall,
    download_url,
    offline_switches_set,
    pack_shortfall,
)
from lilbee.catalog.download_progress import ProgressCallback
from lilbee.core.client_text import ClientFacing, for_client
from lilbee.core.file_replace import replace_past_sharing_refusal
from lilbee.core.remedy import Step, engine_command, remedy
from lilbee.core.security import FileLockUnavailableError, file_lock
from lilbee.providers.fleet import engine_archive
from lilbee.providers.fleet.build_use import (
    IN_USE_NAME,
    BuildInUseError,
    build_in_use,
    build_label,
    engine_label,
    make_in_use_file,
    removing,
)
from lilbee.providers.fleet.engine_crates import MPL_CRATE_CHECKSUMS, MPL_PYPI_CHECKSUMS
from lilbee.providers.fleet.engine_record import (
    PACKAGES_URL,
    PACKS_RELEASES_URL,
    parse_rows,
    read_record,
)
from lilbee.providers.fleet.wheel_server import holds_library, repeated_entries
from lilbee.runtime.cancellation import CancelSignal

log = logging.getLogger(__name__)

RECORD_NAME = "ENGINE-RECORD.json"
PERMISSIVE_LICENCES = frozenset(
    {
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "PSF-2.0",
        "ISC",
        "Zlib",
        "0BSD",
        "MIT-0",
        "Unlicense",
        "CC0-1.0",
        "Unicode-3.0",
        "CNRI-Python",
        "CDLA-Permissive-2.0",
        "Apache-2.0 WITH LLVM-exception",
        "NCSA",
        "BSL-1.0",
        "TCL",
        "bzip2-1.0.6",
        "X11",
        "blessing",
        "Python-2.0",
        "curl",
        "libpng-2.0",
        "IJG",
    }
)


@dataclass(frozen=True)
class NoticeRule:
    """The notice file that a term needs, and the test that its text must pass."""

    file: str
    accepts: Callable[[str], bool]
    carries_copyleft: bool = False
    """True when the notice is a GPL or LGPL text that the licence of the shipped code asks for."""


def _holds(pattern: str) -> Callable[[str], bool]:
    compiled = re.compile(pattern)
    return lambda text: compiled.search(text) is not None


_CRATE_HOST = "static.crates.io"
"""The host of the crate download URL in a pack notice. Nothing fetches it."""
_CRATE_LINE = re.compile(
    rf"https://{re.escape(_CRATE_HOST)}/crates/(?P<crate>[\w-]+)/(?P=crate)"
    r"-(?P<version>\d[\w.+-]*)\.crate[ \t]+(?P<sha256>[0-9a-f]{64})"
)


_PYPI_HOST = "files.pythonhosted.org"
"""The host of the PyPI source archive URL in a pack notice. Nothing fetches it."""
_PYPI_LINE = re.compile(
    rf"https://{re.escape(_PYPI_HOST)}/packages/source/(?P<initial>\w)/(?P<package>[\w.-]+)/"
    r"(?P=package)-(?P<version>\d[\w.+-]*)\.tar\.gz[ \t]+(?P<sha256>[0-9a-f]{64})"
)


def _listed_source(line: str) -> bool:
    """True for a crates.io or PyPI source URL with the sha256 that the list holds for it."""
    if crate := _CRATE_LINE.fullmatch(line):
        return MPL_CRATE_CHECKSUMS.get((crate["crate"], crate["version"])) == crate["sha256"]
    if package := _PYPI_LINE.fullmatch(line):
        return (
            package["initial"] == package["package"][0]
            and MPL_PYPI_CHECKSUMS.get((package["package"], package["version"]))
            == package["sha256"]
        )
    return False


def _mpl_pointer(text: str) -> bool:
    """True when every line is a listed crates.io or PyPI source URL and its sha256."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return bool(lines) and all(_listed_source(line) for line in lines)


# The pin of an engine carries no archive, so the pin check only screens the licence terms. The
# archive check holds every install, and each one needs the notice file
# of a term in this table: a pin that names the term gets no build without it.
NOTICE_RULES: Mapping[str, NoticeRule] = {
    "LicenseRef-NVIDIA-CUDA-EULA": NoticeRule("NOTICE-NVIDIA-CUDA", _holds(r"\S")),
    "LicenseRef-Microsoft-VC-Runtime": NoticeRule(
        "NOTICE-MICROSOFT-VC-RUNTIME",
        _holds(
            re.escape(
                "These files are licensed under the Microsoft terms below, "
                "not under the other terms of this wheel."
            )
        ),
    ),
    "OpenSSL": NoticeRule("NOTICE-OpenSSL", _holds(r"(?s)(?=.*OpenSSL Project)(?=.*Eric Young)")),
    # One line per crate or Python package: the crates.io download URL of the crate or the PyPI
    # URL of the source archive, then its sha256.
    "MPL-2.0": NoticeRule("SOURCE-MPL-2.0", _mpl_pointer),
    "LicenseRef-Intel-Simplified-Software-License": NoticeRule(
        "NOTICE-INTEL-IPP",
        _holds(r"(?s)(?=.*Intel Simplified Software License)(?=.*Redistributions must reproduce)"),
    ),
    # The OpenMP runtime of GCC is GPL-3.0-or-later with an exception that lets any program link it
    # statically and be shared. The notice carries the text of the exception, not of the GPL.
    "LicenseRef-libgomp-exception": NoticeRule(
        "NOTICE-libgomp",
        _holds(r"(?s)(?=.*libgomp)(?=.*GCC RUNTIME LIBRARY EXCEPTION)"),
    ),
    # libgit2 is GPL-2.0 with a linking exception that lets any program link it and be shared.
    "LicenseRef-libgit2-linking-exception": NoticeRule(
        "NOTICE-libgit2",
        _holds(
            r"(?s)(?=.*libgit2 is Copyright)(?=.*LINKING EXCEPTION)"
            r"(?=.*unlimited permission to link the compiled\s+version of this library)"
        ),
        carries_copyleft=True,
    ),
    # The ittnotify code is BSD-3-Clause or GPL-2.0-only, at the choice of the user: the pack
    # takes the BSD-3-Clause terms and keeps the GPL-2.0 text that Intel ships beside them.
    "LicenseRef-ittnotify-GPL-2.0-option": NoticeRule(
        "NOTICE-ittnotify-GPL-2.0",
        _holds(r"\A\s*GNU GENERAL PUBLIC LICENSE\s+Version 2, June 1991"),
        carries_copyleft=True,
    ),
}

# A GPL, AGPL or LGPL text, by a whole word in its file name or by its title line.
# The title match ignores case and spacing.
# The title needs "version" right after it, so a notice that only names the licence passes.
_COPYLEFT_NAME = re.compile(r"(?i)(?<![a-z])(?:[al]?gplv?|lesser|affero)(?![a-z])")
_COPYLEFT_TITLE = re.compile(r"gnu (?:(?:affero|lesser|library) )?general public license version")
_LICENCE_FILE = re.compile(r"(?i)licen[cs]e|copying|notice|copyright")
# Libraries whose source licence is LGPL or GPL, as a bundled library name.
_COPYLEFT_LIBRARIES = re.compile(
    r"(?i)(?:lib)?(?P<name>quadmath|gmp|gmpxx|mpfr|readline|history)(?:[-.][\w.-]*)?"
)
_LIBRARY_SUFFIXES = (".so", ".dylib", ".dll")
_STATIC_ARCHIVE_SUFFIX = ".a"
_NOTICE_DIR = "licenses"
LOCK_DIR = ".locks"
_LOCK_TIMEOUT_S = 300.0
_COPY_CHUNK_BYTES = 1024 * 1024
STAGE_PREFIX = ".stage-"
# Short ids keep pack notice paths under the 260-character Windows limit.
_SCRATCH_ID_CHARS = 8
# The next step of an in-use refusal, by the command that met it.
_INSTALL_AGAIN = "install it again"
_REMOVE_AGAIN = "remove it again"
_DOWNLOAD_PREFIX = ".download-"
PARTIAL_DIR = ".partial"
_PARTIAL_LOCK_PREFIX = "partial-"
_PARTIAL_MAX_AGE_S = 30 * 24 * 3600.0
_PARTIAL_KEY_LEN = 16
_TRASH_PREFIX = ".trash-"
_ASIDE_PREFIX = ".old-"
_BUNDLED = "bundled"
_NO_WAIT_S = 0.0
_ENGINES_DIRNAME = "engines"
_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")
# A version, a hyphen and a backend with no dot: a file with a suffix is no build.
_BUILD_PATTERN = re.compile(r".+-[^.]+")
_PRUNE_SKIPPED = "The engine prune cannot read %s. Run 'lilbee engine list' for the fix."
_SWEEP_SKIPPED = "The engine sweep cannot clear %s: %s"
_STAYS = "lilbee cannot delete %s. Correct its permissions; the next start removes it."
_READ_ONLY = "The folder %s is read-only, so %s stays. Make it writable; the next start removes it."
_LICENCE_JOINER = re.compile(r"\s+(?:OR|AND)\s+")
PACK_DIR = "packs"
PACK_FILE = "pack.json"
_PACK_SUFFIX = ".zip" if sys.platform == "win32" else ".tar.gz"
_NAME_PART_MAX_BYTES = 255
_PROGRAM_MODE = 0o755
_FILE_MODE = 0o644
# One entry per build folder; a stage folder is a dot folder, so an install in progress adds none.
BuildStamp = tuple[tuple[str, int, int], ...]


class ChecksumError(Exception):
    """The pack does not match the sha256 in the pin."""


class LicenceRefusedError(Exception):
    """A licence of the engine is not on the permissive list."""


class UnsafeArchiveError(Exception):
    """The pack breaks a member rule, or has no usable server."""


class EngineConflictError(ClientFacing, Exception):
    """A build of the same engine, version and backend exists with a different pack."""


PACK_FOLDER_NAME = "the pack folder of the engines folder on the server"


class MissingPackError(Exception):
    """The build is not installed, has no pack on disk, and cannot be downloaded."""


def missing_pack_text(
    subject: str, pack: Path, cause: BaseException, into: str | None = None
) -> str:
    """The refusal text for *subject* whose download failed with *cause*; *pack* is the hand copy.

    When offline mode caused the failure, the text names it and the switch that ends it.
    *into* names the folder of the hand copy in place of its path.
    """
    copy = f"{pack.name} into {into or pack.parent} and run the install again."
    if isinstance(cause, OfflineDownloadError):
        switches = offline_switches_set()
        names = " and ".join(switches)
        state, action = ("is set", names) if len(switches) == 1 else ("are set", "both")
        return (
            f"{subject} is not installed and cannot be downloaded, because offline mode "
            f"is on ({names} {state}). Unset {action} and run the install again. "
            f"Or copy {copy}"
        )
    return f"{subject} is not installed and cannot be downloaded. Copy {copy}"


class PackUrlError(ClientFacing, Exception):
    """The pin names a download url outside the pack release address."""


class UnsupportedPlatformError(ClientFacing, Exception):
    """The pin lists no pack for this platform."""


class EngineDiskError(Exception):
    """The volume of the engines root has too little free space for the pack."""


class EngineInUseError(ClientFacing, Exception):
    """A running launch uses the build, so removing it would pull files from under it."""


class BundledEngineError(ClientFacing, Exception):
    """The engine inside the executable has no store entry and cannot be removed."""


class EngineNotInstalledError(ClientFacing, Exception):
    """The store holds no build with this engine, version and backend."""


class EngineFolderError(ClientFacing, OSError):
    """A folder of one engine in the store holds no build that lilbee can read."""

    def __init__(self, folder: Path, engine: str, fault: OSError | None = None) -> None:
        super().__init__(str(folder))
        self.folder = folder
        self.engine = engine
        self.fault = fault

    def __str__(self) -> str:
        return self._text(str(self.folder))

    @property
    def public_message(self) -> str:
        """The text with the folder named inside the engines folder, without its path."""
        if not self.engine:
            return self._text("on the server")
        own = self.folder.name == self.engine
        return self._text(self.engine if own else f"{self.engine}/{self.folder.name}")

    def _text(self, where: str) -> str:
        """The refusal, naming the folder *where*."""
        # circular: choice imports engine_store
        from lilbee.catalog.runnable import session_host
        from lilbee.providers.fleet.engines.choice import install_acts

        # A file in the place of a folder is damage with the usual fix, as a denied read is.
        usual = (PermissionError, NotADirectoryError)
        if self.fault is not None and not isinstance(self.fault, usual):
            return (
                f"A read of the engine folder {where} failed: {self.fault.strerror}. "
                f"lilbee leaves the folder as it is. Run the command again."
            )
        if not self.engine:
            return (
                f"lilbee cannot read the engines folder {where}. Correct its "
                f"permissions and run the command again."
            )
        offered = install_acts(self.engine, session_host())
        install = (
            " and run " + engine_command(f"install {self.engine}", quote="'") if offered else ""
        )
        return (
            f"The engine folder {where} holds no build that lilbee can read. If its "
            f"permissions deny a read, correct them. lilbee cannot remove it until then. "
            f"If they do not, remove it" + install + "."
        )


class ReadOnlyFolderError(EngineFolderError):
    """An engine folder refuses the rename or the delete of one of its entries."""

    def _text(self, where: str) -> str:
        return (
            f"lilbee cannot change the engine folder {where}. "
            f"Make it writable and run the command again."
        )


class StorePathError(Exception):
    """A name or path resolves outside the engines root, so the store does not touch it."""


@dataclass(frozen=True)
class PlatformAsset:
    """One downloadable pack of a pin, for one platform."""

    url: str
    sha256: str
    size: int
    min_os: str | None


@dataclass(frozen=True)
class PinLock:
    """The pin of one engine build: name, version, backend, licences and pack digest."""

    engine: str
    version: str
    backend: str
    platforms: Mapping[str, PlatformAsset]
    licences: tuple[str, ...]
    sha256: str
    tool: str
    """The file name of the engine server in the pack."""
    libraries: tuple[str, ...] = ()
    """The shared libraries, by name without prefix or suffix, that the pack must hold."""

    def __post_init__(self) -> None:
        for part in (self.engine, self.version, self.backend):
            if not _NAME_PATTERN.fullmatch(part):
                raise for_client(ValueError(f"{part!r} cannot name an engine directory"))

    def for_cell(self, cell: str) -> PinLock:
        """This pin with the digest of the cell *cell*; a pin with no cell is unchanged."""
        if not cell:
            return self
        return replace(self, sha256=self.platforms[cell].sha256)


@dataclass(frozen=True)
class InstalledEngine:
    """One complete build, as its record describes it."""

    engine: str
    version: str
    backend: str
    sha256: str
    licences: tuple[str, ...]
    installed_at: str
    path: Path
    binary: Path | None


def licence_permitted(expression: str, notices: frozenset[str] = frozenset()) -> bool:
    """True when every OR/AND term of *expression* is permissive.

    A term in ``NOTICE_RULES`` passes only when *notices* holds the name of its verified
    notice file.
    """
    terms = [term for term in _LICENCE_JOINER.split(expression.strip()) if term]
    return bool(terms) and all(
        term in PERMISSIVE_LICENCES
        or ((rule := NOTICE_RULES.get(term)) is not None and rule.file in notices)
        for term in terms
    )


def _verified_notices(found: Iterable[tuple[str, str]]) -> frozenset[str]:
    """The names of the notice files, from (name, text) pairs, whose text meets its rule."""
    pairs = list(found)
    return frozenset(
        rule.file
        for rule in NOTICE_RULES.values()
        for name, text in pairs
        if name == rule.file and rule.accepts(text)
    )


def _check_licences(lock: PinLock) -> None:
    if not lock.licences:
        raise for_client(
            LicenceRefusedError(f"Engine {lock.engine} {lock.version} lists no licence.")
        )
    for expression in lock.licences:
        # A pin has no archive, so it cannot hold the notice; the archive check requires it.
        if not licence_permitted(expression, frozenset(r.file for r in NOTICE_RULES.values())):
            raise for_client(
                LicenceRefusedError(
                    f"Engine {lock.engine} {lock.version} uses the licence {expression!r}, "
                    f"which is not on the permissive list."
                )
            )


def copy_with_digest(source: Path, target: Path) -> str:
    """Copy *source* to *target* in chunks; return the sha256 of the bytes copied."""
    digest = hashlib.sha256()
    with source.open("rb") as reader, target.open("wb") as writer:
        while chunk := reader.read(_COPY_CHUNK_BYTES):
            digest.update(chunk)
            writer.write(chunk)
    return digest.hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require_pinned_digest(
    subject: str, digest: str, pinned: str, source: Path | None, releases: str
) -> None:
    """Refuse a file whose *digest* is not *pinned*; *source* is the file the user copied, or None.

    *releases* is the address that publishes the file.

    A file the user copied is read again on every run, so the text tells the user to copy it
    again. A download is made again on every run, so the text tells the user to run the
    install again. Every install path states where its file came from through *source*.
    """
    if digest == pinned.lower():
        return
    if source is None:
        raise for_client(
            ChecksumError(
                f"The file for {subject} does not match its pin, so lilbee did not install it. "
                "Run the install again. If this happens again, report it."
            )
        )
    raise for_client(
        ChecksumError(
            f"The file {source} for {subject} does not match its pin, so lilbee did not install "
            f"it. Copy {source.name} again from {releases} and run the install again."
            f"{_remove_step(source)}"
        ),
        f"The file for {subject} does not match its pin, so lilbee did not install it. Run the "
        "install again. Check the server logs for details.",
    )


def _remove_step(source: Path) -> str:
    """The sentence that says how to drop a wrong file of the packs folder, else empty."""
    if source.parent.name != PACK_DIR:
        return ""
    return f" Or remove it from {source.parent} to download it."


def _require_pack_of_this_build(lock: PinLock, digest: str, source: Path) -> None:
    """Raise ``ChecksumError`` naming the build when *source* is the pack of another one."""
    if digest.lower() == lock.sha256.lower():
        return
    other = next((r for r in parse_rows(read_record()) if r.sha256 == digest.lower()), None)
    cell = next(iter(lock.platforms), None)
    if other is None or cell is None:
        return
    raise for_client(
        ChecksumError(
            f"The file {source} is the {other.engine} {other.version} pack for {other.key}. "
            f"This computer takes the {lock.engine} pack for {cell}: download "
            f"{_release_name(lock)} from {PACKS_RELEASES_URL} and run the install again."
            f"{_remove_step(source)}"
        ),
        "The pack file is for another computer, so lilbee did not install it. Check the "
        "server logs for details.",
    )


def _require_pinned(lock: PinLock, digest: str, source: Path | None) -> None:
    subject = f"engine {lock.engine} {lock.version} ({lock.backend})"
    if source is not None:
        _require_pack_of_this_build(lock, digest, source)
    require_pinned_digest(subject, digest, lock.sha256, source, PACKS_RELEASES_URL)


def _relative_path(name: str) -> bool:
    """True for a plain path inside the pack root, in the one form that names its file."""
    path = PurePosixPath(name)
    return (
        name == path.as_posix()
        and name != "."
        and "\\" not in name
        and "\0" not in name
        and not path.is_absolute()
        and not PureWindowsPath(name).drive
        and ".." not in path.parts
    )


def _refuse_member(lock: PinLock, member: engine_archive.ArchiveMember) -> None:
    """Refuse a member that is not a regular file of mode 755 or 644 inside the pack root."""
    name = member.name
    if not member.regular:
        fault = f"holds {name!r}, which is not a regular file"
    elif not _relative_path(name):
        fault = f"holds the entry {name!r}, which points outside the engine directory"
    elif member.mode not in (_PROGRAM_MODE, _FILE_MODE):
        fault = f"holds {name!r} with the mode {member.mode:o}, which is not 755 or 644"
    else:
        return
    raise for_client(
        UnsafeArchiveError(f"The pack for engine {lock.engine} {lock.version} {fault}."),
        f"The pack for engine {lock.engine} {lock.version} is not safe, so lilbee did not install "
        "it. Check the server logs for details.",
    )


def require_unpack_space(dest: Path, subject: str, size: int) -> None:
    """Raise ``EngineDiskError`` when the disk of *dest* cannot take *size* unpacked bytes."""
    if shortfall := disk_shortfall(dest, subject, size):
        raise for_client(EngineDiskError(shortfall))


def unpack_pack(lock: PinLock, archive: Path, dest: Path, release_name: str | None) -> str:
    """Check *archive*, unpack it into *dest* and return the member that is the engine server.

    Nothing is written before every member passes. *release_name* is the file name that
    ``pack.json`` must describe, or None for a pin that names no release file. The pack release
    runs this function too, so it refuses each pack that the install refuses.
    """
    try:
        server, unpacked = _check_members(lock, archive, release_name)
        subject = f"engine {lock.engine} {lock.version} ({lock.backend})"
        require_unpack_space(dest, subject, unpacked)
        engine_archive.unpack(archive, dest)
    except engine_archive.DAMAGED_ARCHIVE as exc:
        damaged = f"The pack for engine {lock.engine} {lock.version} is damaged and cannot be "
        again = "Download it again. If this happens again, report it."
        raise for_client(
            UnsafeArchiveError(f"{damaged}unpacked ({exc}). {again}"), f"{damaged}unpacked. {again}"
        ) from exc
    return server


def _check_members(lock: PinLock, archive: Path, release_name: str | None) -> tuple[str, int]:
    """Refuse *archive* for what its members state; return its server and unpacked size."""
    modes: dict[str, int] = {}
    names: list[str] = []
    notices: list[tuple[str, str]] = []
    copyleft: list[str] = []
    document = b""
    unpacked = 0
    for member in engine_archive.members(archive):
        _refuse_member(lock, member)
        names.append(member.name)
        modes[member.name] = member.mode
        unpacked += member.size
        if member.name == PACK_FILE:
            document = member.read()
        if notice := _notice_name(member.name):
            notices.append((notice, member.read().decode("utf-8", errors="replace")))
        if _is_copyleft_file(member.name, member.read):
            copyleft.append(member.name)
    _refuse_repeated_entries(lock, names)
    _refuse_unusable_names(lock, names)
    stated = _pack_statement(lock, document)
    licence = stated.get("license")
    expression = licence if isinstance(licence, str) else ""
    _refuse_copyleft_files(lock, copyleft, _licence_terms(expression))
    _check_declared_licence(lock, expression, _verified_notices(notices))
    _refuse_unlisted_licence(lock, expression)
    if release_name is not None:
        _refuse_other_pack(lock, stated, release_name)
    return _server_of(lock, modes), unpacked


def _pack_statement(lock: PinLock, document: bytes) -> Mapping[str, object]:
    """What ``pack.json`` states; empty for a pack that has none or holds no object."""
    if not document:
        return {}
    try:
        stated = json.loads(document)
    except (ValueError, RecursionError) as exc:
        raise for_client(
            LicenceRefusedError(
                f"The pack for engine {lock.engine} {lock.version} holds a {PACK_FILE} that is "
                "not JSON, so lilbee cannot tell its licence."
            )
        ) from exc
    # pack.json is untrusted JSON: any shape parses.
    return stated if isinstance(stated, dict) else {}


def _refuse_unlisted_licence(lock: PinLock, expression: str) -> None:
    """Refuse a pack whose licence differs from the licence that the pin lists."""
    if lock.licences and expression not in lock.licences:
        listed = " or ".join(repr(licence) for licence in lock.licences)
        raise for_client(
            LicenceRefusedError(
                f"The pack for engine {lock.engine} {lock.version} declares the licence "
                f"{expression!r}, but lilbee lists {listed} for it. Download the pack again. "
                "If this happens again, report it."
            )
        )


def _refuse_other_pack(lock: PinLock, stated: Mapping[str, object], release_name: str) -> None:
    """Refuse a pack whose ``pack.json`` describes a different release file."""
    fields = ("engine", "version", "build", "platform", "backend")
    suffix = "zip" if str(stated.get("platform")).startswith("windows-") else "tar.gz"
    if f"{'-'.join(str(stated.get(f)) for f in fields)}.{suffix}" != release_name:
        raise for_client(
            UnsafeArchiveError(
                f"The pack for engine {lock.engine} {lock.version} holds a {PACK_FILE} that does "
                f"not describe {release_name}. Download the pack again. If this happens again, "
                "report it."
            )
        )


def _name_fault(name: str) -> str | None:
    """Why no system can take *name*, or None."""
    parts = name.split("/")
    try:
        longest = max(len(part.encode("utf-8")) for part in parts)
    except UnicodeEncodeError:
        return f"holds {name!r}, a name that is not valid text"
    if longest > _NAME_PART_MAX_BYTES:
        return f"holds {name!r}, a name longer than {_NAME_PART_MAX_BYTES} bytes"
    keys = [engine_archive.name_key(part) for part in parts]
    if not all(keys):
        return f"holds {name!r}, a name that Windows cannot use"
    reserved = {engine_archive.name_key(RECORD_NAME), engine_archive.name_key(IN_USE_NAME)}
    if len(keys) > 1 and keys[0] in reserved:
        return f"holds {name!r}, below a name that lilbee uses for its own file"
    return None


def _refuse_unusable_names(lock: PinLock, names: list[str]) -> None:
    """Refuse a name that cannot be written, and two names that are one file on some system."""
    files: dict[tuple[str, ...], str] = {}
    folders: dict[tuple[str, ...], str] = {}
    for name in names:
        fault = _name_fault(name)
        if fault is None:
            key = tuple(engine_archive.name_key(part) for part in name.split("/"))
            parents = [key[:depth] for depth in range(1, len(key))]
            clashes = (files.get(key), folders.get(key), *(files.get(p) for p in parents))
            other = next((clash for clash in clashes if clash is not None), None)
            if other is None:
                files[key] = name
                folders.update(dict.fromkeys(parents, name))
                continue
            fault = f"holds {other!r} and {name!r}, which cannot both exist on macOS or Windows"
        raise for_client(
            UnsafeArchiveError(
                f"The pack for engine {lock.engine} {lock.version} {fault}. Use a pack from "
                f"{PACKS_RELEASES_URL}, or report this one."
            ),
            f"The pack for engine {lock.engine} {lock.version} is not safe, so lilbee did not "
            "install it. Check the server logs for details.",
        )


def _utf16_without_mark(data: bytes) -> str | None:
    """Return the text of a UTF-16 file with no byte order mark, found by its NUL bytes."""
    even, odd = data[0::2], data[1::2]
    if 0 not in even and odd.count(0) * 2 > len(odd):
        return data.decode("utf-16-le", errors="replace")
    if 0 not in odd and even.count(0) * 2 > len(even):
        return data.decode("utf-16-be", errors="replace")
    return None


def _wide_text(data: bytes) -> str | None:
    """Return the text of a UTF-16 or UTF-32 file, found by its mark or its NUL bytes."""
    if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return data.decode("utf-32", errors="replace")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    return _utf16_without_mark(data)


def _licence_texts(data: bytes) -> list[str]:
    """Return every decoding to test for a title: UTF-8 or Latin-1, then a wide one."""
    try:
        texts = [data.decode("utf-8")]
    except UnicodeDecodeError:
        texts = [data.decode("latin-1")]
    if (wide := _wide_text(data)) is not None:
        texts.append(wide)
    return texts


def _is_accepted_copyleft_notice(name: str, declared: frozenset[str]) -> bool:
    """True for a copyleft notice that a rule keeps: its term is declared and its path is right.

    The declared-licence check reads the text of the notice with the same rule.
    """
    return any(
        rule.carries_copyleft and term in declared and name == f"{_NOTICE_DIR}/{rule.file}"
        for term, rule in NOTICE_RULES.items()
    )


def _is_copyleft_file(name: str, read: Callable[[], bytes]) -> bool:
    """True when the file *name* is a GPL, AGPL or LGPL licence, or a library under one."""
    *folders, base = PurePosixPath(name).parts
    lower = base.lower()
    if _COPYLEFT_LIBRARIES.fullmatch(base) and (
        lower.endswith(_STATIC_ARCHIVE_SUFFIX) or any(s in lower for s in _LIBRARY_SUFFIXES)
    ):
        return True
    in_scanned_folder = "licenses" in folders or any(_COPYLEFT_NAME.search(f) for f in folders)
    if not (_LICENCE_FILE.search(base) or _COPYLEFT_NAME.search(base) or in_scanned_folder):
        return False
    if _COPYLEFT_NAME.search(base):
        return True
    return any(
        _COPYLEFT_TITLE.search(" ".join(text.split()).casefold()) for text in _licence_texts(read())
    )


def _refuse_copyleft_files(lock: PinLock, found: list[str], declared: frozenset[str]) -> None:
    """Refuse a pack that carries a GPL, AGPL or LGPL file, whatever it declares.

    The one exception is a notice that a rule keeps, when the declared terms name it.
    """
    for name in found:
        if not _is_accepted_copyleft_notice(name, declared):
            raise for_client(
                LicenceRefusedError(
                    f"The build of engine {lock.engine} {lock.version} carries a GPL, AGPL or "
                    f"LGPL file: {name!r}. That licence is not on the permissive list."
                ),
                f"The pack for engine {lock.engine} {lock.version} is not safe, so lilbee did not "
                "install it. Check the server logs for details.",
            )


def _notice_name(name: str) -> str | None:
    """The file name of a notice directly in the ``licenses`` folder of the pack."""
    match name.split("/"):
        case [folder, file] if folder == _NOTICE_DIR:
            return file if any(file == rule.file for rule in NOTICE_RULES.values()) else None
        case _:
            return None


def _licence_terms(expression: str) -> frozenset[str]:
    """The terms of a licence expression."""
    return frozenset(term for term in _LICENCE_JOINER.split(expression.strip()) if term)


def _check_declared_licence(
    lock: PinLock, expression: str, notices: frozenset[str] = frozenset()
) -> None:
    """Refuse unless the pack declares a permitted licence expression."""
    if not licence_permitted(expression, notices):
        raise for_client(
            LicenceRefusedError(
                f"The pack for engine {lock.engine} {lock.version} declares the licence "
                f"{expression!r}, which is not on the permissive list."
            )
        )


def _refuse_repeated_entries(lock: PinLock, names: list[str]) -> None:
    """Refuse a pack that holds one name twice: readers disagree on which copy to take."""
    repeated = repeated_entries(names)
    if repeated:
        listed = ", ".join(f"{name!r} ({count} entries)" for name, count in repeated.items())
        raise for_client(
            UnsafeArchiveError(
                f"The pack for engine {lock.engine} {lock.version} repeats entry names: {listed}. "
                "lilbee cannot tell which copy to install."
            ),
            f"The pack for engine {lock.engine} {lock.version} is not safe, so lilbee did not "
            "install it. Check the server logs for details.",
        )


def _server_of(lock: PinLock, modes: Mapping[str, int]) -> str:
    """The server in ``bin/``; refuses a pack with no server that can run, or a missing library."""
    server = next((n for n in (f"bin/{lock.tool}", f"bin/{lock.tool}.exe") if n in modes), None)
    if server is None:
        problems = [f"has no {lock.tool} in its bin directory"]
    else:
        problems = [
            f"has no library file for {library!r}"
            for library in lock.libraries
            if not holds_library(modes, library)
        ]
        if not server.endswith(".exe") and not modes[server] & stat.S_IXUSR:
            problems.insert(0, f"holds {server!r} without the execute bit")
    if server is None or problems:
        raise for_client(
            UnsafeArchiveError(
                f"The pack for engine {lock.engine} {lock.version} {'; '.join(problems)}."
            ),
            f"The pack for engine {lock.engine} {lock.version} is not safe, so lilbee did not "
            "install it. Check the server logs for details.",
        )
    return server


def _binary_usable(binary: Path, directory: Path) -> bool:
    """True for an executable file in *directory*.

    stat goes first, so resolve meets no link loop: on Python 3.11 and 3.12 it raises
    RuntimeError on one. A loop is damage, as a missing binary is, not a failed read.
    """
    try:
        mode = binary.stat().st_mode
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return False  # pragma: posix only - a Windows loop is WinError 1921
        raise
    if not binary.resolve().is_relative_to(directory.resolve()):
        return False
    return stat.S_ISREG(mode) and (sys.platform == "win32" or bool(mode & stat.S_IXUSR))


def _release_name(lock: PinLock) -> str | None:
    """The file name of the release asset that *lock* pins, or None when it names none."""
    urls = (asset.url for asset in lock.platforms.values() if asset.sha256 == lock.sha256)
    return next((url.rsplit("/", 1)[-1] for url in urls), None)


def scratch_name(prefix: str) -> str:
    """A folder name of *prefix* and a short random id."""
    return f"{prefix}{uuid.uuid4().hex[:_SCRATCH_ID_CHARS]}"


def _any_in_use(
    in_use: Callable[[str, str, str], bool],
    readings: list[tuple[str, str, str]],
    engine: str,
    version: str,
    backend: str,
) -> bool:
    """True when a launch uses any reading of one build folder."""
    return any(in_use(*reading) for reading in readings)


def _raise_walk_error(exc: OSError) -> None:
    raise exc


def _names_engine(name: str) -> bool:
    """True for an engine; the root also holds the two tools, the files of a server and strays."""
    # circular: the engines import engine_store
    from lilbee.providers.fleet.engines.base import EngineName

    return name in set(EngineName)


def _reported(error: EngineFolderError) -> bool:
    """True for the engines folder and an engine folder; the root also holds strays."""
    return not error.engine or _names_engine(error.engine)


def _entries(folder: Path, engine: str) -> list[os.DirEntry[str]]:
    """The entries of *folder* by name, links not followed; none when it is absent.

    Raises ``EngineFolderError`` for *engine* ("" for the engines folder) when the read fails.
    """
    try:
        # The "." entry needs the right to enter the folder as well as the right to list it.
        with os.scandir(os.path.join(folder, os.curdir)) as listing:
            return sorted(listing, key=lambda entry: entry.name)
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise EngineFolderError(folder, engine, exc) from exc


def _build_stamps(root: Path, engine: os.DirEntry[str]) -> list[tuple[str, int, int]]:
    """The stamp entries of the builds of *engine*; none when its folder cannot be read."""
    found: list[tuple[str, int, int]] = []
    try:
        if not engine.is_dir(follow_symlinks=False):
            return found
        builds = _entries(root / engine.name, engine.name)
    except OSError:
        return found
    for build in builds:
        if build.name.startswith("."):
            continue
        try:
            # A listing entry's own stat is cached from the listing on Windows and has no inode.
            info = os.lstat(root / engine.name / build.name)
        except OSError:
            continue
        found.append((f"{engine.name}/{build.name}", info.st_ino, info.st_mtime_ns))
    return found


_Slot = tuple[Path, InstalledEngine | EngineFolderError | None]


def _builds(engine: Path) -> list[_Slot]:
    """Each build slot of a real engine folder: its record, else None, else the read error.

    A slot is a folder, or a file or link with a build name; a link is never followed,
    so it is damage. A slot that goes after the listing is absent and left out.
    """
    slots: list[_Slot] = []
    for entry in _entries(engine, engine.name):
        folder = entry.is_dir(follow_symlinks=False)
        if entry.name.startswith(".") or not (folder or _BUILD_PATTERN.fullmatch(entry.name)):
            continue
        build = engine / entry.name
        found: InstalledEngine | EngineFolderError | None
        try:
            found = _read_record(build) if folder else None
        except EngineFolderError as exc:
            found = exc
        if found is not None or os.path.lexists(build):
            slots.append((build, found))
    return slots


def _retry_writable(top: str, function: Callable[..., object], path: str, _error: object) -> None:
    """The rmtree error hook: add the owner write bit to the entry and its parent, then retry.

    A read-only file blocks its own delete on Windows; a read-only folder blocks the delete of
    its members on POSIX. Only an entry inside the tree *top* gets the bit, and a link keeps its
    mode, because a chmod would follow it out of the tree. The engine folder keeps its mode.
    """
    parent = os.path.dirname(path)
    if function not in (os.unlink, os.rmdir) or os.path.commonpath((top, parent)) != top:
        return
    try:
        for entry in (parent, path):
            mode = os.lstat(entry).st_mode
            if not stat.S_ISLNK(mode):
                os.chmod(entry, stat.S_IMODE(mode) | stat.S_IWUSR)
        function(path)
    except OSError:
        return  # delete_tree names what stays


def delete_tree(path: Path) -> bool:
    """Unlink a file or a link, never its target, or remove a folder; False when part stays.

    An entry that is already gone counts as deleted, also when an inner entry goes during the
    delete. A part that stays is logged as a warning that names the path.
    """
    try:
        folder = stat.S_ISDIR(os.lstat(path).st_mode)
    except FileNotFoundError:
        return True
    if not folder:
        path.unlink(missing_ok=True)
        return True
    hook = partial(_retry_writable, str(path))
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=hook)  # pragma: no cover - Python 3.12 and later
    else:
        shutil.rmtree(path, onerror=hook)  # pragma: no cover - Python 3.11
    if os.path.lexists(path):
        _warn_stays(path)
        return False
    return True


def _warn_stays(path: Path) -> None:
    """Log that *path* stays, and name the folder to make writable."""
    if os.access(path.parent, os.W_OK):
        log.warning(_STAYS, path)
    else:
        log.warning(_READ_ONLY, path.parent, path)


def _retire(aside: Path) -> Path | None:
    """Give a set-aside build a trash name before its delete; None when it stays whole.

    No start restores a trash name, so a delete that stops part way cannot come back.
    """
    trash = aside.with_name(scratch_name(_TRASH_PREFIX))
    try:
        aside.rename(trash)
    except OSError:
        _warn_stays(aside)
        return None
    return trash


def _clean_up(folder: Path) -> None:
    """Delete the scratch or stage folder of a step; a failure is logged, so the step's own
    error is the one raised."""
    try:
        delete_tree(folder)
    except OSError as exc:
        log.warning(_STAYS, folder, exc_info=exc)


def _in_use_error(label: str, retry: str) -> EngineInUseError:
    """The refusal of a remove or a replace while an engine runs the build *label*."""
    return EngineInUseError(
        f"Engine {label} is in use. "
        + remedy(Step.STOP_ENGINE, "Stop the engine with 'lilbee engine stop' and ")
        + f"{retry}."
    )


def discard_build(build: Path, retry: str) -> None:
    """Delete one build slot; a folder goes to trash first, so no half build stays listed.

    A folder stays held from the rename to the delete, so no launch starts from it then.
    *retry* is the next step the in-use refusal names.
    """
    with _naming_refusals(build, retry):
        if not stat.S_ISDIR(os.lstat(build).st_mode):
            delete_tree(build)
            return
        with removing(build):
            trash = build.with_name(scratch_name(_TRASH_PREFIX))
            build.rename(trash)
            delete_tree(trash)


@contextmanager
def _naming_refusals(build: Path, retry: str) -> Iterator[None]:
    """Name a refused move or delete of *build* as in use or as a read-only folder."""
    try:
        yield
    except BuildInUseError as exc:
        raise _in_use_error(build_label(_aside_slot(build) or build), retry) from exc
    except PermissionError as exc:
        # Windows refuses the rename while a launch holds the file it opened after the probe.
        if build_in_use(build):
            raise _in_use_error(build_label(_aside_slot(build) or build), retry) from exc
        raise ReadOnlyFolderError(build.parent, build.parent.name, exc) from exc


def _move_aside(build: Path, retry: str) -> Path:
    """Rename the folder *build* to a hidden name that says which build it was."""
    aside = build.with_name(f"{scratch_name(_ASIDE_PREFIX)}-{build.name}")
    with _naming_refusals(build, retry), removing(build):
        build.rename(aside)
    return aside


def _aside_slot(entry: Path) -> Path | None:
    """The build folder that *entry* was moved from; None when its name gives no build."""
    name = entry.name[len(_ASIDE_PREFIX) + _SCRATCH_ID_CHARS + 1 :]
    if not entry.name.startswith(_ASIDE_PREFIX) or not name.strip("."):
        return None
    return entry.with_name(name)


def _asides_of(build: Path) -> list[Path]:
    """The folders that were moved aside from *build*."""
    return [entry for entry in build.parent.iterdir() if _aside_slot(entry) == build]


def _restore_aside(aside: Path, build: Path) -> bool:
    """Give *aside* the name *build* back.

    False when a build has the name, or the folder has no record or no server it can run.
    A read that fails proves neither, so that folder gets its name back.
    """
    if os.path.lexists(build):
        return False
    try:
        if _read_record(aside, build) is None:
            return False
    except EngineFolderError:
        pass
    aside.rename(build)
    return True


def _read_record(directory: Path, slot: Path | None = None) -> InstalledEngine | None:
    """The record of *directory* when it is a complete build, else None.

    The record must name the build of *slot*, which is *directory* when not given.
    Raises ``EngineFolderError`` when a read of the build fails: that build is not absent.
    A folder in the place of the record is damage, not a failed read.
    """
    record = directory / RECORD_NAME
    try:
        # Windows reports the read of a folder as a denied read, so stat tells the kind.
        if stat.S_ISDIR(record.stat().st_mode):
            return None
        data = json.loads(record.read_text(encoding="utf-8"))
        found = InstalledEngine(
            engine=data["engine"],
            version=data["version"],
            backend=data["backend"],
            sha256=data["sha256"],
            licences=tuple(data["licences"]),
            installed_at=data["installed_at"],
            path=directory,
            binary=directory / data["binary"] if data["binary"] is not None else None,
        )
        if found.binary is not None and not _binary_usable(found.binary, directory):
            return None
    except (FileNotFoundError, NotADirectoryError, ValueError, KeyError, TypeError):
        return None
    except OSError as exc:
        raise EngineFolderError(directory, directory.parent.name, exc) from exc
    named = slot or directory
    if named.name != f"{found.version}-{found.backend}" or named.parent.name != found.engine:
        return None
    return found


class EngineStore:
    """The engines root: ``<root>/<engine>/<version>-<backend>/``, complete only with its record."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def build_dir(self, lock: PinLock) -> Path:
        return self._dir(lock.engine, lock.version, lock.backend)

    def _dir(self, engine: str, version: str, backend: str) -> Path:
        return self.root / engine / f"{version}-{backend}"

    def build_size(self, engine: str, version: str, backend: str) -> int | None:
        """The bytes on disk of one build folder; None when it is outside the root or unreadable."""
        build = self._dir(engine, version, backend)
        total = 0
        try:
            self._inside_root(build)
            for folder, _dirs, files in os.walk(build, onerror=_raise_walk_error):
                total += sum(os.lstat(os.path.join(folder, name)).st_size for name in files)
        except (OSError, StorePathError) as exc:
            log.warning(
                "The size of engine %s %s (%s) is unknown: %s", engine, version, backend, exc
            )
            return None
        return total

    def installed(self) -> list[InstalledEngine]:
        """Every complete build; a directory without a valid record is not listed."""
        return [found for _, found in self._walk() if isinstance(found, InstalledEngine)]

    def holds_build(self, engine: str) -> bool:
        """True when the folder of *engine* has a complete build; no other folder is read."""
        folder = self.root / engine
        try:
            if folder.is_symlink() or not folder.is_dir():
                return False
            return any(isinstance(found, InstalledEngine) for _, found in _builds(folder))
        except (OSError, EngineFolderError):
            return False

    def damaged(self) -> list[EngineFolderError]:
        """An error for each engine or build folder that holds no complete build."""
        errors = [
            found or EngineFolderError(folder, folder.parent.name)
            for folder, found in self._walk()
            if not isinstance(found, InstalledEngine)
        ]
        return [error for error in errors if _reported(error)]

    def _walk(self) -> Iterator[_Slot]:
        """Each build slot, and each folder whose read failed; an engine link is damage."""
        try:
            engines = _entries(self.root, "")
        except EngineFolderError as exc:
            yield self.root, exc
            return
        for entry in engines:
            if entry.name == PACK_DIR or entry.name.startswith("."):
                continue
            engine = self.root / entry.name
            if not entry.is_dir(follow_symlinks=False):
                yield (
                    engine,
                    EngineFolderError(engine, entry.name),
                )
                continue
            try:
                yield from _builds(engine)
            except EngineFolderError as exc:
                yield engine, exc

    def _builds_to_remove_from(
        self, engine: str, build: Path
    ) -> dict[Path, InstalledEngine | EngineFolderError | None]:
        """The build slots of *engine*, once a set-aside copy of *build* has its name back."""
        builds = self._engine_builds(engine)
        # A stopped replace can leave only the set-aside copy of the build.
        if build in builds or not build.parent.is_dir():
            return builds
        with _naming_refusals(build, _REMOVE_AGAIN):
            for aside in _asides_of(build):
                _restore_aside(aside, build)
        return self._engine_builds(engine)

    def _engine_builds(self, engine: str) -> dict[Path, InstalledEngine | EngineFolderError | None]:
        """The build slots of one engine; none when its folder is absent.

        Raises ``EngineFolderError`` when the engines folder or the engine folder cannot be
        read, or when the engine folder is a file or a link: that is damage, as the list says.
        """
        entry = next((e for e in _entries(self.root, "") if e.name == engine), None)
        if entry is None:
            return {}
        if not entry.is_dir(follow_symlinks=False):
            raise EngineFolderError(self.root / engine, engine)
        return dict(_builds(self.root / engine))

    def stamp(self) -> BuildStamp:
        """The name, inode and change time of each build folder that can be read.

        An engine folder or a build that cannot be read is left out, so the others still
        count. The stamp is empty when the engines folder itself cannot be read.
        """
        try:
            engines = _entries(self.root, "")
        except OSError:
            return ()
        found: list[tuple[str, int, int]] = []
        for engine in engines:
            if engine.name != PACK_DIR and not engine.name.startswith("."):
                found.extend(_build_stamps(self.root, engine))
        return tuple(found)

    def pack_path(self, lock: PinLock) -> Path:
        """Where a hand-copied pack of *lock* is looked up."""
        fallback = f"{lock.engine}-{lock.version}-{lock.backend}{_PACK_SUFFIX}"
        name = _release_name(lock) or fallback
        return self.root / PACK_DIR / name

    def complete_build(self, lock: PinLock) -> Path | None:
        """The directory of the complete build of *lock*, None when absent or damaged.

        Raises ``EngineFolderError`` when a read of the engine folder or the build fails.
        """
        existing = self._engine_builds(lock.engine).get(self.build_dir(lock))
        if isinstance(existing, EngineFolderError):
            raise existing
        if existing is None:
            return None
        if existing.sha256.lower() != lock.sha256.lower():
            raise EngineConflictError(
                f"Engine {lock.engine} {lock.version} ({lock.backend}) is installed "
                "from a different pack than its pin. Run "
                + engine_command(f"install {lock.engine}")
                + "."
            )
        return existing.path

    def _build_from_pin(self, lock: PinLock) -> Path | None:
        """``complete_build``, but None for a build from another pack: an install replaces it."""
        try:
            return self.complete_build(lock)
        except EngineConflictError:
            return None

    def ensure(self, lock: PinLock, fetch: Callable[[PinLock, Path], Path]) -> Path:
        """Return the build of *lock*: installed, else from a pack, else from *fetch*."""
        _check_licences(lock)
        found = self._build_from_pin(lock)
        if found is not None:
            return found
        pack = self.pack_path(lock)
        if pack.is_file():
            return self.install_from_archive(lock, pack)
        with partial_folder(self.root, f"{lock.engine}-{lock.backend}", lock.sha256) as held:
            found = self._build_from_pin(lock)
            if found is not None:
                return found
            try:
                downloaded = fetch(lock, held)
            except (OSError, RuntimeError) as exc:
                subject = f"Engine {lock.engine} {lock.version} ({lock.backend})"
                raise for_client(
                    MissingPackError(missing_pack_text(subject, pack, exc)),
                    missing_pack_text(subject, pack, exc, PACK_FOLDER_NAME),
                ) from exc
            try:
                return self._install_private(lock, downloaded, file_digest(downloaded), None)
            finally:
                _clean_up(held)

    @contextmanager
    def _scratch(self) -> Iterator[Path]:
        """A private download folder under the root, locked while in use, removed on exit."""
        name = f"{_DOWNLOAD_PREFIX}{uuid.uuid4().hex}"
        scratch = self.root / name
        scratch_lock = self.root / LOCK_DIR / name
        try:
            with file_lock(scratch_lock, _LOCK_TIMEOUT_S):
                yield scratch
        finally:
            _clean_up(scratch)
            _unlink_lock_file(scratch_lock)

    def install_from_archive(self, lock: PinLock, archive: Path) -> Path:
        """Install a private copy of *archive* as the build of *lock*; return the build directory.

        A rewrite of *archive* after the copy cannot reach the install.
        """
        _check_licences(lock)
        with self._scratch() as scratch:
            scratch.mkdir()
            copy = scratch / archive.name
            return self._install_private(lock, copy, copy_with_digest(archive, copy), archive)

    def _refuse_held_replace(self, lock: PinLock) -> None:
        """Refuse to replace a damaged build while a launch uses it, as remove does."""
        if os.path.lexists(self.build_dir(lock)) and launch_uses_engine(
            self.root, lock.engine, lock.version, lock.backend
        ):
            raise _in_use_error(
                engine_label(lock.engine, lock.version, lock.backend), _INSTALL_AGAIN
            )

    def _install_private(
        self, lock: PinLock, archive: Path, digest: str, source: Path | None
    ) -> Path:
        """Install the private file *archive* once *digest* and the pack checks match the pin.

        *source* is the file the user copied, or None for a download.
        """
        _require_pinned(lock, digest, source)
        final = self.build_dir(lock)
        with file_lock(self.root / LOCK_DIR / lock.engine, _LOCK_TIMEOUT_S):
            if self._build_from_pin(lock) is not None:
                return final
            self._refuse_held_replace(lock)
            stage = final.parent / scratch_name(STAGE_PREFIX)
            final.parent.mkdir(parents=True, exist_ok=True)
            try:
                binary = unpack_pack(lock, archive, stage, _release_name(lock))
                self._swap_in(lock, stage, binary)
            finally:
                _clean_up(stage)
                # A failed install leaves no empty engine folder behind.
                with suppress(OSError):
                    final.parent.rmdir()
        return final

    def _swap_in(self, lock: PinLock, stage: Path, binary: str) -> None:
        """Write the record into *stage*, then rename it onto the final name.

        A build folder in that place is moved aside first and deleted last, so a failure
        restores it and the sweep restores it after a stop.
        """
        final = self.build_dir(lock)
        self._write_record(stage, lock, binary)
        make_in_use_file(stage)
        if os.path.islink(final) or not os.path.isdir(final):
            with _naming_refusals(final, _INSTALL_AGAIN):
                delete_tree(final)
            replace_past_sharing_refusal(stage, final)
            return
        aside = _move_aside(final, _INSTALL_AGAIN)
        try:
            replace_past_sharing_refusal(stage, final)
        except OSError:
            aside.rename(final)
            raise
        trash = _retire(aside)
        if trash is not None:
            _clean_up(trash)

    def _inside_root(self, path: Path) -> Path:
        """*path* when it is a real entry under the engines root, else StorePathError."""
        if path.is_symlink() or not path.resolve().is_relative_to(self.root.resolve()):
            raise for_client(
                StorePathError(f"'{path.name}' is not inside the engines folder {self.root}."),
                "A path in the engine store is not usable.",
            )
        return path

    def remove(
        self,
        engine: str,
        version: str,
        backend: str,
        in_use: Callable[[str, str, str], bool],
        *,
        wait_s: float = _LOCK_TIMEOUT_S,
    ) -> None:
        """Delete one build and its set-aside folders; refuse while *in_use* says a launch uses it.

        The install lock of the engine is awaited for *wait_s* seconds.
        """
        if _BUNDLED in (version, backend):
            raise BundledEngineError(
                f"The {engine} engine inside the executable is not an installed build "
                f"and cannot be removed."
            )
        for part in (engine, version, backend):
            if not _NAME_PATTERN.fullmatch(part):
                raise for_client(StorePathError(f"{part!r} cannot name an engine build."))
        build = self.root / engine / f"{version}-{backend}"
        absent = f"Engine {engine} {version} ({backend}) is not installed."
        _entries(self.root, "")  # an unreadable root refuses before its lock folder is made
        with file_lock(self.root / LOCK_DIR / engine, wait_s):
            # An engine folder that is a link is damage: remove unlinks it, never its target.
            target = build.parent if os.path.islink(build.parent) else build
            if target == build:
                builds = self._builds_to_remove_from(engine, build)
                if build not in builds:
                    raise EngineNotInstalledError(absent)
                found = builds[build]
                if isinstance(found, EngineFolderError):
                    raise found
            if in_use(engine, version, backend):
                raise _in_use_error(engine_label(engine, version, backend), _REMOVE_AGAIN)
            # Set-aside folders first, so that no start restores one after the remove.
            slots = [*_asides_of(build), target] if target == build else [target]
            try:
                for slot in slots:
                    discard_build(slot, _REMOVE_AGAIN)
            except FileNotFoundError as exc:
                raise EngineNotInstalledError(absent) from exc

    def prune(
        self, keep: set[tuple[str, str, str]], in_use: Callable[[str, str, str], bool]
    ) -> list[Path]:
        """Remove every build that is not in *keep* and not in use; return what went.

        An empty *keep* is refused: it would remove every build.
        """
        if not keep:
            raise for_client(ValueError("Prune needs at least one build to keep."))
        gone: list[Path] = []
        readings: dict[Path, list[tuple[str, str, str]]] = {}
        for engine, version, backend, path in self.build_dirs():
            readings.setdefault(path, []).append((engine, version, backend))
        for path, names in readings.items():
            if any(name in keep for name in names):
                continue
            engine, version, backend = names[0]
            try:
                self.remove(
                    engine,
                    version,
                    backend,
                    in_use=partial(_any_in_use, in_use, names),
                    wait_s=_NO_WAIT_S,
                )
            except (
                BundledEngineError,
                EngineInUseError,
                StorePathError,
                EngineNotInstalledError,
                FileLockUnavailableError,
            ) as exc:
                log.debug("Kept the engine build %s: %s", path, exc)
                continue
            except OSError as exc:
                log.warning("The engine prune kept %s: %s", path, exc)
                continue
            gone.append(path)
        return gone

    def build_dirs(
        self, report: Callable[[str, Path], None] = log.debug
    ) -> list[tuple[str, str, str, Path]]:
        """Every build folder, damaged ones too: (engine, version, backend, path).

        A link in a build slot is damage and listed; a plain file is left to remove, as the
        prune runs at every start. A complete build is listed once, as its record says. A
        name holds no mark between version and backend, so a damaged build is listed once for
        each hyphen of its name.
        A folder that cannot be read is skipped, and *report* hears of the one of an engine.
        """
        dirs = []
        for build, found in self._walk():
            engine = build.parent.name
            if isinstance(found, EngineFolderError):
                if _reported(found):
                    report(_PRUNE_SKIPPED, found.folder)
            elif found is not None:
                dirs.append((engine, found.version, found.backend, build))
            elif build.is_symlink() or build.is_dir():
                dirs.extend(
                    (engine, build.name[:cut], build.name[cut + 1 :], build)
                    for cut in range(1, len(build.name) - 1)
                    if build.name[cut] == "-"
                )
        return dirs

    def sweep(self) -> list[Path]:
        """Remove stage, trash, download and aged partial folders that no live install holds.

        A build that a stopped replace left aside gets its name back first.

        Never raises. The engine lock says who is live: an installer holds it from its stage
        folder to the rename, and a download holds a lock named for its folder. A folder whose
        lock is free belongs to no live install, however recent it is. A partial download also
        needs 30 days without a write, because the next attempt resumes it.
        """
        removed: list[Path] = []
        try:
            entries = _entries(self.root, "")
        except EngineFolderError as exc:
            log.warning(_SWEEP_SKIPPED, self.root, exc)
            return removed
        for entry in entries:
            path = self.root / entry.name
            try:
                if entry.name == PARTIAL_DIR:
                    removed.extend(self._sweep_partials(path))
                elif entry.name.startswith(_DOWNLOAD_PREFIX):
                    removed.extend(self._sweep_download(path))
                elif (
                    entry.is_dir(follow_symlinks=False)
                    and entry.name != PACK_DIR
                    and not entry.name.startswith(".")
                ):
                    removed.extend(self._sweep_engine(path))
            except OSError as exc:
                log.warning(_SWEEP_SKIPPED, path, exc)
        return removed

    def _sweep_partials(self, folder: Path) -> list[Path]:
        """Delete kept partial downloads that nobody wrote to for 30 days and no install holds."""
        return [
            held
            for slot in folder.iterdir()
            for held in slot.iterdir()
            if self._sweep_partial(held)
        ]

    def _sweep_partial(self, held: Path) -> bool:
        return _remove_idle_partial(self.root, held, _PARTIAL_MAX_AGE_S)

    def _sweep_download(self, scratch: Path) -> list[Path]:
        lock_path = self.root / LOCK_DIR / scratch.name
        try:
            with file_lock(lock_path, _NO_WAIT_S):
                gone = delete_tree(scratch)
        except FileLockUnavailableError:
            return []
        _unlink_lock_file(lock_path)
        return [scratch] if gone else []

    def _sweep_engine(self, engine: Path) -> list[Path]:
        """Restore a build left aside, then delete the stage, trash and aside entries of
        one engine folder; a link is unlinked."""
        try:
            with file_lock(self.root / LOCK_DIR / engine.name, _NO_WAIT_S):
                leftovers: list[Path | None] = []
                for entry in _entries(engine, engine.name):
                    child = engine / entry.name
                    if entry.name.startswith((STAGE_PREFIX, _TRASH_PREFIX)):
                        leftovers.append(child)
                    elif (slot := _aside_slot(child)) and not _restore_aside(child, slot):
                        leftovers.append(_retire(child))
                return [child for child in leftovers if child is not None and delete_tree(child)]
        except FileLockUnavailableError:
            return []

    @staticmethod
    def _write_record(stage: Path, lock: PinLock, binary: str | None = None) -> None:
        record = {
            "engine": lock.engine,
            "version": lock.version,
            "backend": lock.backend,
            "sha256": lock.sha256,
            "licences": list(lock.licences),
            "installed_at": datetime.now(UTC).isoformat(),
            "binary": binary,
        }
        (stage / RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")


@contextmanager
def partial_folder(
    root: Path, slot: str, sha256: str, downloading: str | None = None
) -> Iterator[Path]:
    """The folder that keeps the partial download of the pack *sha256*, locked while in use.

    A folder of another checksum in the same *slot* is an older pack and goes, unless
    another install holds it.
    """
    held = root / PARTIAL_DIR / slot / sha256.lower()[:_PARTIAL_KEY_LEN]
    with ExitStack() as stack:
        try:
            stack.enter_context(file_lock(_partial_lock(root, held), _LOCK_TIMEOUT_S))
        except FileLockUnavailableError as exc:
            raise FileLockUnavailableError(
                f"Another lilbee process is downloading {downloading or f'the {slot} pack'}. "
                f"Wait for it to finish, or stop it, and run the install again."
            ) from exc
        if held.parent.is_dir():
            for other in held.parent.iterdir():
                if other != held:
                    _remove_idle_partial(root, other, 0.0)
        yield held


def _partial_lock(root: Path, held: Path) -> Path:
    return root / LOCK_DIR / f"{_PARTIAL_LOCK_PREFIX}{held.name}"


def _remove_idle_partial(root: Path, held: Path, idle_s: float) -> bool:
    """Delete *held* when nobody wrote to it for *idle_s* and no install holds it."""
    lock_path = _partial_lock(root, held)
    try:
        with file_lock(lock_path, _NO_WAIT_S):
            newest = max(path.stat().st_mtime for path in (held, *held.rglob("*")))
            if time.time() - newest < idle_s:
                return False
            gone = delete_tree(held)
    except (FileLockUnavailableError, FileNotFoundError):
        return False
    _unlink_lock_file(lock_path)
    return gone


def _unlink_lock_file(lock_path: Path) -> None:
    """Remove the file of a released lock; on Windows the release removes it."""
    if sys.platform != "win32":  # pragma: posix only
        lock_path.with_name(lock_path.name + ".lock").unlink(missing_ok=True)


def engines_root(models_dir: Path) -> Path:
    """The machine-wide engines folder, beside *models_dir*."""
    return models_dir.parent / _ENGINES_DIRNAME


def launch_uses_engine(root: Path, engine: str, version: str, backend: str) -> bool:
    """True while an engine process runs from this build folder.

    The build folder holds the answer: every launch keeps its in-use file open (see
    ``build_use``), so the check reads no slot, state file or config root.
    """
    return build_in_use(root / engine / f"{version}-{backend}")


def sweep_engines(models_dir: Path) -> list[Path]:
    """Startup hook: sweep stale install folders; a no-op when nothing is installed."""
    if not models_dir.is_absolute():
        return []
    return EngineStore(engines_root(models_dir)).sweep()


def prune_engines(models_dir: Path) -> list[Path]:
    """Startup hook: remove the builds that ``release_pins`` does not keep and no process uses."""
    if not models_dir.is_absolute():
        return []
    store = EngineStore(engines_root(models_dir))
    try:
        builds = store.build_dirs(log.warning)
    except OSError as exc:
        log.warning("Skipped the engine prune of %s: %s", store.root, exc)
        return []
    if not builds:
        return []
    from lilbee.providers.fleet.engines.choice import release_pins

    keep = release_pins(builds, store)
    if not keep:
        return []
    try:
        return store.prune(keep, in_use=partial(launch_uses_engine, store.root))
    except OSError as exc:
        log.warning("Skipped the engine prune of %s: %s", store.root, exc)
        return []


def fetch_frozen(
    lock: PinLock,
    platform: str,
    *,
    dest: Path,
    on_progress: ProgressCallback | None = None,
    on_retry: RetryCallback | None = None,
    cancel: CancelSignal | None = None,
) -> Path:
    """Download the pack of *lock* for the cell *platform* into *dest*, unchecked.

    A pin with no cells ships as a pack only, so it has nothing to download.
    """
    if not lock.platforms:
        raise for_client(FileNotFoundError(f"Engine {lock.engine} {lock.version} has no download."))
    asset = lock.platforms.get(platform)
    if asset is None:
        raise UnsupportedPlatformError(
            f"Engine {lock.engine} {lock.version} has no build for {platform}."
        )
    if not PACKAGES_URL:
        raise PackUrlError(
            f"Engine {lock.engine} {lock.version} cannot download: this build of lilbee "
            "lists no pack release address."
        )
    if not asset.url.startswith(PACKAGES_URL):
        raise PackUrlError(
            f"Engine {lock.engine} {lock.version} points at {asset.url}, which is not under "
            f"the pack release address {PACKAGES_URL}. lilbee downloads packs from there only."
        )
    shortfall = pack_shortfall(dest, asset.url, asset.size)
    if shortfall is not None:
        raise for_client(EngineDiskError(shortfall))
    return download_url(
        asset.url, dest, asset.size, on_progress=on_progress, on_retry=on_retry, cancel=cancel
    )


__all__ = [
    "RECORD_NAME",
    "BundledEngineError",
    "ChecksumError",
    "EngineConflictError",
    "EngineDiskError",
    "EngineFolderError",
    "EngineInUseError",
    "EngineNotInstalledError",
    "EngineStore",
    "InstalledEngine",
    "LicenceRefusedError",
    "MissingPackError",
    "PackUrlError",
    "PinLock",
    "PlatformAsset",
    "StorePathError",
    "UnsafeArchiveError",
    "UnsupportedPlatformError",
    "delete_tree",
    "discard_build",
    "engines_root",
    "fetch_frozen",
    "launch_uses_engine",
    "licence_permitted",
    "prune_engines",
    "require_pinned_digest",
    "sweep_engines",
    "unpack_pack",
]
