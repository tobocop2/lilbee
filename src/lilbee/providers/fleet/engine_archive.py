"""Read and unpack an engine pack archive, a ``.tar.gz`` or a ``.zip``."""

from __future__ import annotations

import gzip
import stat
import tarfile
import unicodedata
import zipfile
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path

_GZIP_MAGIC = b"\x1f\x8b"

# What the two readers raise for a damaged archive. RuntimeError covers an encrypted zip member
# and a compression method that is missing. ValueError covers a name that cannot be decoded.
DAMAGED_ARCHIVE = (
    EOFError,
    RuntimeError,
    ValueError,
    gzip.BadGzipFile,
    tarfile.TarError,
    zipfile.BadZipFile,
    zlib.error,
)

_WINDOWS_REWRITES = str.maketrans(dict.fromkeys('<>:"|?*', "_"))


def name_key(part: str) -> str:
    """One part of a member name as macOS and Windows compare it; equal keys name one file."""
    folded = unicodedata.normalize("NFC", unicodedata.normalize("NFC", part).casefold())
    return folded.translate(_WINDOWS_REWRITES).rstrip(". ")


@dataclass(frozen=True)
class ArchiveMember:
    """One member of an archive, as stored."""

    name: str
    regular: bool
    mode: int
    size: int
    read: Callable[[], bytes]
    """The bytes of a regular member; call it before the next member is taken."""


def _is_gzip(archive: Path) -> bool:
    with archive.open("rb") as handle:
        return handle.read(len(_GZIP_MAGIC)) == _GZIP_MAGIC


def _tar_bytes(tar: tarfile.TarFile, info: tarfile.TarInfo) -> bytes:
    handle = tar.extractfile(info)
    return b"" if handle is None else handle.read()


def members(archive: Path) -> Iterator[ArchiveMember]:
    """Every member of *archive* in stored order, repeated names included."""
    if _is_gzip(archive):
        with tarfile.open(archive, "r:gz") as tar:
            for info in tar:
                read = cache(partial(_tar_bytes, tar, info))
                mode = stat.S_IMODE(info.mode)
                yield ArchiveMember(info.name, info.isreg(), mode, info.size, read)
        return
    with zipfile.ZipFile(archive) as packed:
        for entry in packed.infolist():
            mode = entry.external_attr >> 16
            # filename has this system's separators and ends at a NUL; the stored name does not.
            yield ArchiveMember(
                entry.orig_filename,
                stat.S_ISREG(mode) and not entry.is_dir(),
                stat.S_IMODE(mode),
                entry.file_size,
                cache(partial(packed.read, entry)),
            )


def unpack(archive: Path, dest: Path) -> None:
    """Unpack a checked *archive* into *dest*, with the execute bit of each program."""
    if _is_gzip(archive):
        with tarfile.open(archive, "r:gz") as tar:
            # Python 3.11.0 to 3.11.3 have no extraction filter; the member rules still hold.
            if hasattr(tarfile, "data_filter"):
                tar.extractall(dest, filter="data")
            else:
                tar.extractall(dest)  # noqa: S202
        return
    with zipfile.ZipFile(archive) as packed:
        for entry in packed.infolist():
            # An extra field can state a second name; the member rules read the stored one.
            entry.filename = entry.orig_filename
            target = Path(packed.extract(entry, dest))
            if entry.external_attr >> 16 & stat.S_IXUSR:
                target.chmod(target.stat().st_mode | stat.S_IXUSR)
