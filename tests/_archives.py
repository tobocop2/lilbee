"""Build engine pack archives, good and bad, in both formats of the pack contract."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import stat
import struct
import sys
import tarfile
import zipfile
import zlib
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import pytest

PACK_SUFFIX = ".zip" if sys.platform == "win32" else ".tar.gz"
"""The suffix of a pack copied by hand into the packs folder of this computer."""


class Form(StrEnum):
    TAR = "tar.gz"
    ZIP = "zip"


class Kind(StrEnum):
    FILE = "file"
    SYMLINK = "symlink"
    HARDLINK = "hardlink"
    DEVICE = "device"
    DIRECTORY = "directory"


@dataclass(frozen=True)
class Member:
    """One archive member; *link* is the target of a link.

    *second_name* is the name that the Unicode path field of a zip member states.
    """

    name: str
    data: bytes | str = b""
    mode: int = 0o644
    kind: Kind = Kind.FILE
    link: str = ""
    second_name: str = ""

    @property
    def payload(self) -> bytes:
        return self.data.encode() if isinstance(self.data, str) else self.data


_TAR_TYPES = {
    Kind.FILE: tarfile.REGTYPE,
    Kind.SYMLINK: tarfile.SYMTYPE,
    Kind.HARDLINK: tarfile.LNKTYPE,
    Kind.DEVICE: tarfile.CHRTYPE,
    Kind.DIRECTORY: tarfile.DIRTYPE,
}
_ZIP_TYPES = {
    Kind.FILE: stat.S_IFREG,
    Kind.SYMLINK: stat.S_IFLNK,
    Kind.DEVICE: stat.S_IFCHR,
    Kind.DIRECTORY: stat.S_IFDIR,
}


_IDENTITY = ("engine", "version", "build", "platform", "min_os", "backend")


def pack_json(licence: str | None = "MIT", row: Mapping[str, object] | None = None) -> Member:
    """The ``pack.json`` of a pack; *licence* ``None`` states no licence.

    With *row*, the pack states the release that the pack list row describes.
    """
    document: dict[str, object] = {"schema": 1}
    if row is not None:
        document.update({name: row[name] for name in _IDENTITY})
    if licence is not None:
        document["license"] = licence
    return Member("pack.json", json.dumps(document))


def program(name: str, body: bytes | str = "#!/bin/sh\n", mode: int = 0o755) -> Member:
    return Member(name, body, mode)


def _write_tar(path: Path, members: Sequence[Member]) -> None:
    with (
        path.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed,
        tarfile.TarFile(fileobj=packed, mode="w") as tar,
    ):
        for member in members:
            info = tarfile.TarInfo(member.name)
            info.type, info.mode, info.linkname = _TAR_TYPES[member.kind], member.mode, member.link
            data = member.payload if member.kind is Kind.FILE else b""
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def _unicode_path_field(name: str, second_name: str) -> bytes:
    """The zip extra field 0x7075, which states *second_name* for the member *name*."""
    body = struct.pack("<BL", 1, zlib.crc32(name.encode())) + second_name.encode()
    return struct.pack("<HH", 0x7075, len(body)) + body


def _write_zip(path: Path, members: Sequence[Member]) -> None:
    names = [member.name for member in members]
    repeated = len(set(names)) != len(names)
    warned = pytest.warns(UserWarning, match="Duplicate name") if repeated else nullcontext()
    with warned, zipfile.ZipFile(path, "w") as archive:
        for member in members:
            info = zipfile.ZipInfo("x")
            # ZipInfo() cuts a name at a NUL and rewrites separators, so set the name after it.
            info.filename = info.orig_filename = member.name
            info.external_attr = (_ZIP_TYPES[member.kind] | member.mode) << 16
            if member.second_name:
                info.extra = _unicode_path_field(member.name, member.second_name)
            archive.writestr(info, member.link if member.link else member.payload)


def write_archive(path: Path, members: Sequence[Member], form: Form | None = None) -> str:
    """Write *members* in order to *path*; return its sha256.

    Without *form*, a ``.zip`` path gets a zip and any other path a ``.tar.gz``.
    """
    chosen = form or (Form.ZIP if path.suffix == ".zip" else Form.TAR)
    (_write_zip if chosen is Form.ZIP else _write_tar)(path, members)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_pack(
    path: Path,
    *,
    tool: str = "server",
    licence: str | None = "MIT",
    body: bytes | str = "#!/bin/sh\n",
    extra: Sequence[Member] = (),
    form: Form | None = None,
    row: Mapping[str, object] | None = None,
) -> str:
    """A pack with the server *tool* in ``bin/`` and the *extra* members; return its sha256."""
    members = [program(f"bin/{tool}", body), *extra, pack_json(licence, row)]
    return write_archive(path, members, form)
