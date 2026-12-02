"""Copy the server and the licences of one upstream OpenVINO Model Server archive into the engine wheel tree.

Usage: repack_ovms.py <archive> <wheel tree>

The archive is the Linux tar file of a release. The wheel tree is the folder of the wheel project. The script writes:

- ``lilbee_engine_ovms/bin/ovms`` and ``lilbee_engine_ovms/lib/``: the server and its libraries.
- ``LICENSE-ovms``: the licence of the server.
- ``NOTICE-*``: the licence texts that the install screen needs by name (see ``NOTICES``).
- ``THIRD-PARTY/ovms/``: every other licence file of the archive.

A wheel entry cannot be a link, so each link of ``lib/`` becomes a copy, except a development link (see
``is_development_link``). The script drops what lilbee does not run (see ``DROPPED``). Any other entry stops the copy.
The script prints ``SOURCE_DATE_EPOCH=<seconds>``, the time of the server in the archive. The wheel build reads that
variable and stamps every wheel entry with it, so one archive gives one wheel.
"""

from __future__ import annotations

import re
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

PACKAGE = "lilbee_engine_ovms"
ROOT = "ovms"
TOOL = "ovms"
TOOL_MODE = 0o755
FILE_MODE = 0o644
LICENCE_DIR = "thirdparty-licenses"

# Licence files that the install screen reads by name, from the archive name to the wheel name.
NOTICES = {
    "libgt2.LICENSE.txt": "NOTICE-libgit2",
    "ittnotify-GPL-2.0-only.txt": "NOTICE-ittnotify-GPL-2.0",
    "ippicv-EULA.txt": "NOTICE-INTEL-IPP",
    "boringssl.LICENSE.txt": "NOTICE-OpenSSL",
}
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
        _copy(source, tree / "LICENSE-ovms", FILE_MODE)
    elif rel == f"bin/{TOOL}":
        _copy(source, tree / PACKAGE / "bin" / TOOL, TOOL_MODE)
    elif len(path.parts) == 2 and path.parts[0] == "lib":
        _copy(source, tree / PACKAGE / "lib" / base, FILE_MODE)
    elif len(path.parts) == 2 and path.parts[0] == LICENCE_DIR:
        name = NOTICES.get(base)
        _copy(source, tree / name if name else tree / "THIRD-PARTY" / ROOT / base, FILE_MODE)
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


def repack(archive: Path, tree: Path) -> int:
    """Fill *tree* from *archive* and return the time of the server in the archive."""
    if archive.suffix != ".gz":
        raise SystemExit(f"{archive.name}: only the Linux tar archive is repacked")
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
