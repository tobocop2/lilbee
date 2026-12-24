"""Write and unpack the plain archive of an engine pack.

Usage:
  pack_archive.py write ROOT OUT --engine E --version V --build N --platform-tag T --backend B
      --license L
  pack_archive.py verify ARCHIVE --engine E --version V --build N --platform-tag T --backend B
      --license L
  pack_archive.py unpack ARCHIVE DEST

ROOT holds ``bin/``, ``licenses/`` and whatever else the server needs. ``write`` adds ``pack.json``,
writes ``<engine>-<version>-<build>-<platform>-<backend>`` as a ``.tar.gz``, or a ``.zip`` for
Windows, into OUT, and prints the path. ``verify`` fails unless the file name and ``pack.json``
of an archive state these values. ``unpack`` restores the files with their modes.
``SOURCE_DATE_EPOCH`` sets the time of every member, so one input gives one archive.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import shutil
import stat
import sys
import tarfile
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

ENGINES = ("llama.cpp", "ik_llama.cpp", "mistral.rs", "tei", "mlx", "ovms", "lemonade")
PACK_FILE = "pack.json"
PACK_SCHEMA = 1
PROGRAM_MODE = 0o755
FILE_MODE = 0o644
ZIP_EPOCH = 315532800
"""1980-01-01, the earliest time that a zip member holds."""
_PLATFORMS = (
    (re.compile(r"manylinux_(\d+)_(\d+)_x86_64"), "linux-x86_64"),
    (re.compile(r"macosx_(\d+)_(\d+)_arm64"), "macos-arm64"),
)
_WINDOWS_TAG = "win_amd64"


class PackError(Exception):
    """The folder or the values cannot make a pack."""


@dataclass(frozen=True)
class Member:
    """One member of an archive: its permission bits, its size and whether it is a regular file."""

    mode: int
    size: int
    regular: bool


@dataclass(frozen=True)
class Pack:
    """What ``pack.json`` states about one archive."""

    engine: str
    version: str
    build: int
    platform: str
    min_os: str | None
    backend: str
    license: str

    @property
    def file_name(self) -> str:
        ext = "zip" if self.platform.startswith("windows-") else "tar.gz"
        return f"{self.engine}-{self.version}-{self.build}-{self.platform}-{self.backend}.{ext}"

    def document(self) -> bytes:
        return (json.dumps({"schema": PACK_SCHEMA, **asdict(self)}) + "\n").encode()


def host_of(tag: str) -> tuple[str, str | None]:
    """The platform and the lowest OS version of a wheel platform *tag*."""
    if tag == _WINDOWS_TAG:
        return "windows-x86_64", None
    for pattern, platform in _PLATFORMS:
        if found := pattern.fullmatch(tag):
            return platform, f"{found[1]}.{found[2]}"
    raise PackError(f"{tag!r} is not a platform tag that a pack ships for.")


def _members(root: Path) -> list[tuple[str, Path, int]]:
    """Each file of *root* as (name, path, mode); a file link counts as the file it names."""
    members = []
    for folder, folders, files in os.walk(root):
        for name in folders:
            if (Path(folder) / name).is_symlink():
                raise PackError(f"{Path(folder) / name} is a link to a folder.")
        for name in files:
            path = Path(folder) / name
            if not path.is_file():
                raise PackError(f"{path} is not a file.")
            mode = PROGRAM_MODE if path.stat().st_mode & stat.S_IXUSR else FILE_MODE
            members.append((path.relative_to(root).as_posix(), path, mode))
    names = {name for name, _, _ in members}
    if PACK_FILE in names:
        raise PackError(f"{root} holds a {PACK_FILE} already.")
    for folder in ("bin/", "licenses/"):
        if not any(name.startswith(folder) for name in names):
            raise PackError(f"{root} has no file in {folder}")
    return sorted(members)


def _write_tar(target: Path, pack: Pack, members: list[tuple[str, Path, int]], epoch: int) -> None:
    def info(name: str, size: int, mode: int) -> tarfile.TarInfo:
        entry = tarfile.TarInfo(name)
        entry.size, entry.mode, entry.mtime = size, mode, epoch
        return entry

    with (
        target.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed,
        tarfile.open(fileobj=packed, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        document = pack.document()
        tar.addfile(info(PACK_FILE, len(document), FILE_MODE), io.BytesIO(document))
        for name, path, mode in members:
            with path.open("rb") as source:
                tar.addfile(info(name, path.stat().st_size, mode), source)


def _write_zip(target: Path, pack: Pack, members: list[tuple[str, Path, int]], epoch: int) -> None:
    stamp = time.gmtime(max(epoch, ZIP_EPOCH))[:6]

    def info(name: str, size: int, mode: int) -> zipfile.ZipInfo:
        entry = zipfile.ZipInfo(name, stamp)
        entry.file_size, entry.compress_type, entry.create_system = size, zipfile.ZIP_DEFLATED, 3
        entry.external_attr = (stat.S_IFREG | mode) << 16
        return entry

    with zipfile.ZipFile(target, "w") as archive:
        document = pack.document()
        archive.writestr(info(PACK_FILE, len(document), FILE_MODE), document)
        for name, path, mode in members:
            entry = info(name, path.stat().st_size, mode)
            with path.open("rb") as source, archive.open(entry, "w") as out:
                shutil.copyfileobj(source, out)


def write(root: Path, out: Path, pack: Pack) -> Path:
    """Write the archive of *pack* from the folder *root* into *out*; return its path."""
    if pack.engine not in ENGINES:
        raise PackError(f"{pack.engine!r} is not an engine. Use one of: {', '.join(ENGINES)}.")
    if pack.build < 1:
        raise PackError(f"the build number {pack.build} is not 1 or more.")
    if not pack.license:
        raise PackError("the pack states no licence.")
    members = _members(root)
    out.mkdir(parents=True, exist_ok=True)
    target = out / pack.file_name
    epoch = int(os.environ.get("SOURCE_DATE_EPOCH", ZIP_EPOCH))
    writer = _write_zip if target.suffix == ".zip" else _write_tar
    writer(target, pack, members, epoch)
    return target


def read_document(archive: Path) -> dict[str, object]:
    """The ``pack.json`` of *archive*."""
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as packed:
            document: dict[str, object] = json.loads(packed.read(PACK_FILE))
            return document
    with tarfile.open(archive) as tar:
        member = tar.extractfile(PACK_FILE)
        assert member is not None  # a pack.json that is not a file is not a pack
        document = json.loads(member.read())
        return document


def _zip_member(info: zipfile.ZipInfo) -> Member:
    mode = info.external_attr >> 16
    regular = not info.is_dir() and stat.S_IFMT(mode) in (0, stat.S_IFREG)
    return Member(stat.S_IMODE(mode), info.file_size, regular)


def listing(archive: Path) -> dict[str, Member]:
    """Each member of *archive* by its name."""
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as packed:
            return {info.filename: _zip_member(info) for info in packed.infolist()}
    with tarfile.open(archive) as tar:
        return {m.name: Member(m.mode, m.size, m.isreg()) for m in tar.getmembers()}


def verify(archive: Path, pack: Pack) -> None:
    """Fail unless the name and the ``pack.json`` of *archive* are those of *pack*."""
    if archive.name != pack.file_name:
        raise PackError(f"wrong name {archive.name}: expected {pack.file_name}")
    found, wanted = read_document(archive), json.loads(pack.document())
    if found != wanted:
        wrong = sorted(k for k in {*found, *wanted} if found.get(k) != wanted.get(k))
        details = ", ".join(f"{k} {found.get(k)!r}, expected {wanted.get(k)!r}" for k in wrong)
        raise PackError(f"pack.json of {archive.name} states {details}")


def unpack(archive: Path, dest: Path) -> None:
    """Restore the files of *archive* into *dest*, with the execute bit of each program."""
    if archive.suffix != ".zip":
        with tarfile.open(archive) as tar:
            tar.extractall(dest, filter="data")
        return
    with zipfile.ZipFile(archive) as packed:
        for info in packed.infolist():
            path = Path(packed.extract(info, dest))
            if info.external_attr >> 16 & stat.S_IXUSR:
                path.chmod(PROGRAM_MODE)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    writing = commands.add_parser("write")
    writing.add_argument("root", type=Path)
    writing.add_argument("out", type=Path)
    verifying = commands.add_parser("verify")
    verifying.add_argument("archive", type=Path)
    for command in (writing, verifying):
        for name in ("engine", "version", "platform-tag", "backend", "license"):
            command.add_argument(f"--{name}", required=True)
        command.add_argument("--build", type=int, required=True)
    unpacking = commands.add_parser("unpack")
    unpacking.add_argument("archive", type=Path)
    unpacking.add_argument("dest", type=Path)
    args = parser.parse_args(argv)
    if args.command == "unpack":
        unpack(args.archive, args.dest)
        return 0
    try:
        platform, min_os = host_of(args.platform_tag)
        backend = args.backend.replace("_", "-")
        pack = Pack(args.engine, args.version, args.build, platform, min_os, backend, args.license)
        if args.command == "verify":
            verify(args.archive, pack)
            return 0
        target = write(args.root, args.out, pack)
    except PackError as error:
        print(f"pack_archive: {error}", file=sys.stderr)
        return 1
    print(target.as_posix())
    return 0


if __name__ == "__main__":
    sys.exit(main())
