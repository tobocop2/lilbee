"""Copy the server and the licences of one OpenVINO Model Server archive into the pack root.

Usage: repack_ovms.py <archive> <pack root>

The archive is the Linux tar file or the Windows zip file of a release. The pack root is the folder
that ``pack_archive.py`` writes the pack from. The Linux script writes:

- ``bin/ovms`` and ``lib/``: the server and its libraries.
- ``licenses/LICENSE-ovms``: the licence of the server.
- ``licenses/NOTICE-*``: the licence texts that the install screen needs by name (see ``NOTICES``).
- ``licenses/THIRD-PARTY/ovms/``: every other licence file of the archive.

A pack member cannot be a link, so each link of ``lib/`` becomes a copy, except a development link
(see ``is_development_link``). The script drops what lilbee does not run (see ``DROPPED``). Any
other entry stops the copy.

The Windows script writes the server and every library of the archive to ``bin/``, and the licence
files as above. It drops what ``WINDOWS_DROPPED`` names. It stops at an ffmpeg library (see
``FFMPEG_LIBRARY``): the pack ships no ffmpeg code.

The script prints ``SOURCE_DATE_EPOCH=<seconds>``, the time of the server in the archive. The pack
writer reads that variable and stamps every pack member with it, so one upstream archive gives one
pack.
"""

from __future__ import annotations

import calendar
import re
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

LICENCES = "licenses"
ROOT = "ovms"
TOOL = "ovms"
TOOL_MODE = 0o755
FILE_MODE = 0o644
LICENCE_DIR = "thirdparty-licenses"

# Licence files that the install screen reads by name, from the archive name to the pack name.
NOTICES = {
    "libgt2.LICENSE.txt": "NOTICE-libgit2",
    "ittnotify-GPL-2.0-only.txt": "NOTICE-ittnotify-GPL-2.0",
    "ippicv-EULA.txt": "NOTICE-INTEL-IPP",
    "ippicv-EULA.rtf": "NOTICE-INTEL-IPP",
    "boringssl.LICENSE.txt": "NOTICE-OpenSSL",
}
WINDOWS_TOOL = "ovms.exe"
# What the Windows pack leaves out: the speech library and its data, the service and environment scripts, and the
# licence texts of the speech library, of ngsolve and of ffmpeg. The archive holds no ffmpeg library, and the engine
# store refuses the ffmpeg licence text.
WINDOWS_DROPPED = (
    re.compile(r"espeak-ng\.dll", re.IGNORECASE),
    re.compile(r"espeak-ng-data/.*", re.IGNORECASE),
    re.compile(r"install_ovms_service\.bat", re.IGNORECASE),
    re.compile(r"setupvars\.(bat|ps1)", re.IGNORECASE),
    re.compile(
        rf"{LICENCE_DIR}/(espeak-ng|ngsolve|ffmpeg-license|ffmpeg-readme)\..*", re.IGNORECASE
    ),
)
FFMPEG_LIBRARY = re.compile(
    r"(avcodec|avformat|avutil|avdevice|avfilter|swscale|swresample|postproc)-\d+\.dll"
    r"|opencv_videoio_ffmpeg\d+_64\.dll",
    re.IGNORECASE,
)
# What the pack leaves out. The speech library and its data: no file of the archive lists the library as a dependency,
# lilbee serves no speech, and the licence file named for it holds the Apache text, not the GPL text of the library.
# The ngsolve licence file: no file of the archive holds that library. The headers and the build metadata: no
# running program reads them.
DROPPED = (
    re.compile(r"include/.*"),
    re.compile(r"share/espeak-ng-data/.*"),
    re.compile(r"lib/libespeak-ng\.so.*"),
    re.compile(r"metadata\.json"),
    re.compile(rf"{LICENCE_DIR}/(espeak-ng|ngsolve)\..*"),
)
# OpenVINO may load a frontend by any of its names, so a frontend keeps its development link.
_FRONTEND = "_frontend"


def is_development_link(name: str) -> bool:
    """True for a link such as ``libopencv_core.so``: the linker reads it, no running program does."""
    return name.endswith(".so") and _FRONTEND not in name


def _licence_path(base: str) -> str:
    """The pack path of the licence file *base* of the archive."""
    name = NOTICES.get(base)
    return f"{LICENCES}/{name}" if name else f"{LICENCES}/THIRD-PARTY/{ROOT}/{base}"


def _is_dropped(rel: str) -> bool:
    return any(rule.fullmatch(rel) for rule in DROPPED)


def _copy(source: Path, target: Path, mode: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    target.chmod(mode)


def _place(scratch: Path, rel: str, tree: Path) -> None:
    """Copy one archive file into *tree*."""
    source = scratch / ROOT / rel
    path = PurePosixPath(rel)
    base = path.name
    if rel == "LICENSE":
        _copy(source, tree / LICENCES / "LICENSE-ovms", FILE_MODE)
    elif rel == f"bin/{TOOL}":
        _copy(source, tree / "bin" / TOOL, TOOL_MODE)
    elif len(path.parts) == 2 and path.parts[0] == "lib":
        _copy(source, tree / "lib" / base, FILE_MODE)
    elif len(path.parts) == 2 and path.parts[0] == LICENCE_DIR:
        _copy(source, tree / _licence_path(base), FILE_MODE)
    else:
        raise SystemExit(f"{rel} is not a file of the server, its libraries or its licences")


def _entries(scratch: Path) -> list[tuple[str, bool]]:
    """Each file or link of the unpacked archive as (path under the root, is a link)."""
    base = scratch / ROOT
    return sorted(
        (p.relative_to(base).as_posix(), p.is_symlink())
        for p in base.rglob("*")
        if p.is_file() or p.is_symlink()
    )


def _windows_target(rel: str) -> tuple[str, int]:
    """The pack path of the Windows archive file *rel*, and its mode."""
    path = PurePosixPath(rel)
    if rel == "LICENSE":
        return f"{LICENCES}/LICENSE-ovms", FILE_MODE
    if len(path.parts) == 2 and path.parts[0] == LICENCE_DIR:
        return _licence_path(path.name), FILE_MODE
    if len(path.parts) == 1:
        return f"bin/{rel}", TOOL_MODE if rel == WINDOWS_TOOL else FILE_MODE
    raise SystemExit(f"{rel} is not a file of the server, its libraries or its licences")


def _windows_rel(name: str) -> str:
    """The path of the zip entry *name* under the root folder of the archive."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or path.parts[0] != ROOT:
        raise SystemExit(f"{name} is not under {ROOT}/ in the archive")
    return PurePosixPath(*path.parts[1:]).as_posix()


def _repack_zip(archive: Path, tree: Path) -> int:
    """The Windows repack: fill *tree* from the zip *archive*."""
    stamp = None
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = _windows_rel(info.filename)
            if FFMPEG_LIBRARY.fullmatch(PurePosixPath(rel).name):
                raise SystemExit(f"{rel} is an ffmpeg library: the pack ships none")
            if any(rule.fullmatch(rel) for rule in WINDOWS_DROPPED):
                continue
            target, mode = _windows_target(rel)
            out = tree / target
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(zf.read(info))
            out.chmod(mode)
            if rel == WINDOWS_TOOL:
                stamp = calendar.timegm((*info.date_time, 0, 0, 0))
    if stamp is None:
        raise SystemExit(f"{archive.name}: no {WINDOWS_TOOL}")
    return stamp


def repack(archive: Path, tree: Path) -> int:
    """Fill *tree* from *archive* and return the time of the server in the archive."""
    if archive.suffix == ".zip":
        return _repack_zip(archive, tree)
    if archive.suffix != ".gz":
        raise SystemExit(f"{archive.name}: only a tar.gz or a zip archive is repacked")
    with tempfile.TemporaryDirectory() as scratch_name:
        scratch = Path(scratch_name)
        with tarfile.open(archive) as tar:
            tar.extractall(scratch, filter="data")
            times = {m.name: int(m.mtime) for m in tar.getmembers() if m.isfile()}
        placed: list[str] = []
        for rel, is_link in _entries(scratch):
            if _is_dropped(rel):
                continue
            if is_link:
                if PurePosixPath(rel).parts[0] != "lib":
                    raise SystemExit(f"{rel} is a link outside lib/")
                if is_development_link(PurePosixPath(rel).name):
                    continue
            _place(scratch, rel, tree)
            placed.append(rel)
        if f"bin/{TOOL}" not in placed:
            raise SystemExit(f"{archive.name}: no bin/{TOOL}")
        stamp = times.get(f"{ROOT}/bin/{TOOL}")
        if stamp is None:
            raise SystemExit(f"{archive.name}: bin/{TOOL} is not a file")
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
