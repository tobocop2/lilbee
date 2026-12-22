"""Copy the server and the licences of one upstream Lemonade archive into the engine wheel tree.

Usage: repack_lemonade.py <archive> <wheel tree>

The archive is the Linux tar file or the Windows zip file of a release. The wheel tree is the folder of the wheel
project. The script writes:

- ``lilbee_engine_lemonade/bin/lemond`` (``lemond.exe`` on Windows) and ``bin/resources/``: the server and the
  folder that it reads beside itself.
- ``LICENSE-lemonade``: the licence file of the archive.
- ``THIRD-PARTY/lemonade/``: the licence file of each library that the server links in, from ``lemonade-licences/``.

The script drops the ``lemonade`` command line client, which lilbee does not run. It stops at a FastFlowLM file: the
terms of FastFlowLM do not allow a redistribution, so the pack ships none, and any other unknown entry stops the copy.

The script prints ``SOURCE_DATE_EPOCH=<seconds>``, the time of the server in the archive. The wheel build reads that
variable and stamps every wheel entry with it, so one archive gives one wheel.
"""

from __future__ import annotations

import calendar
import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

PACKAGE = "lilbee_engine_lemonade"
TOOL = "lemond"
WINDOWS_TOOL = "lemond.exe"
DROPPED = ("lemonade", "lemonade.exe")
RESOURCES = "resources"
LICENCE = "LICENSE"
TOOL_MODE = 0o755
FILE_MODE = 0o644
THIRD_PARTY = "THIRD-PARTY/lemonade"
LICENCE_FILES = Path(__file__).resolve().parent / "lemonade-licences"
FASTFLOWLM = re.compile(r"(?i).*(fastflowlm|(^|[/._-])flm([/._-]|$)).*")


def _rel(name: str) -> str:
    """The path of the archive entry *name* under the single root folder of the archive."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or len(path.parts) < 2:
        raise SystemExit(f"{name} is not inside the root folder of the archive")
    return PurePosixPath(*path.parts[1:]).as_posix()


def _target(rel: str, tool: str) -> tuple[str, int] | None:
    """The wheel path of the archive file *rel* and its mode, or ``None`` for a file that the pack drops."""
    if FASTFLOWLM.fullmatch(rel):
        raise SystemExit(f"{rel} belongs to FastFlowLM: the pack ships none of it")
    path = PurePosixPath(rel)
    if rel in DROPPED:
        return None
    if rel == tool:
        return f"{PACKAGE}/bin/{tool}", TOOL_MODE
    if rel == LICENCE:
        return "LICENSE-lemonade", FILE_MODE
    if len(path.parts) == 2 and path.parts[0] == RESOURCES:
        return f"{PACKAGE}/bin/{RESOURCES}/{path.name}", FILE_MODE
    raise SystemExit(f"{rel} is not a file of the server, its resources or its licence")


def _write(tree: Path, rel: str, data: bytes, tool: str) -> bool:
    """Write the archive file *rel* into *tree*; ``False`` when the pack drops it."""
    found = _target(rel, tool)
    if found is None:
        return False
    target, mode = found
    out = tree / target
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    out.chmod(mode)
    return True


def _repack_tar(archive: Path, tree: Path) -> int:
    stamp = None
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            if member.isdir():
                continue
            if not member.isfile():
                raise SystemExit(f"{member.name} is a link or a special file: the pack takes plain files only")
            rel = _rel(member.name)
            stream = tar.extractfile(member)
            assert stream is not None
            if _write(tree, rel, stream.read(), TOOL) and rel == TOOL:
                stamp = int(member.mtime)
    if stamp is None:
        raise SystemExit(f"{archive.name}: no {TOOL}")
    return stamp


def _repack_zip(archive: Path, tree: Path) -> int:
    stamp = None
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = _rel(info.filename)
            if _write(tree, rel, zf.read(info), WINDOWS_TOOL) and rel == WINDOWS_TOOL:
                stamp = calendar.timegm((*info.date_time, 0, 0, 0))
    if stamp is None:
        raise SystemExit(f"{archive.name}: no {WINDOWS_TOOL}")
    return stamp


def _add_licences(tree: Path) -> None:
    """Copy the licence file of each linked library into ``THIRD-PARTY/lemonade``."""
    files = sorted(LICENCE_FILES.glob("*.LICENSE"))
    if not files:
        raise SystemExit(f"{LICENCE_FILES} holds no licence file")
    for file in files:
        out = tree / THIRD_PARTY / file.name
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, out)
        out.chmod(FILE_MODE)


def repack(archive: Path, tree: Path) -> int:
    """Fill *tree* from *archive* and return the time of the server in the archive."""
    if archive.suffix == ".zip":
        stamp = _repack_zip(archive, tree)
    elif archive.suffix == ".gz":
        stamp = _repack_tar(archive, tree)
    else:
        raise SystemExit(f"{archive.name}: only a tar.gz or a zip archive is repacked")
    _add_licences(tree)
    return stamp


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    epoch = repack(Path(argv[1]), Path(argv[2]))
    sys.stdout.write(f"SOURCE_DATE_EPOCH={epoch}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
