#!/usr/bin/env python3
"""Stage the dist-info folders of the build environment for collect_python_licences.py.

Usage: stage_notice_closure.py <site-packages> <stage> [<excluded name> ...]

Each ``*.dist-info`` of <site-packages> is copied to <stage>/lib/site-packages, except the packages
that the trailing names give. The build tool is such a package: it is installed beside the program
and is not bundled. The copy of the licence of the interpreter, ``LICENSE.txt``, goes to
<stage>/lib, where the collector reads it. The script first removes <stage>.

Nuitka bundles every installed package that the program imports, also through an optional import,
so the lock does not say what the executable holds. The whole environment does.
"""

from __future__ import annotations

import re
import shutil
import sys
import sysconfig
from pathlib import Path

INTERPRETER = "LICENSE.txt"


def normal(name: str) -> str:
    """A package name in the form of PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def interpreter_licence() -> Path | None:
    """The PSF licence of the running interpreter: in its standard library folder, else its prefix."""
    for folder in (Path(sysconfig.get_path("stdlib")), Path(sys.base_prefix)):
        if (folder / INTERPRETER).is_file():
            return folder / INTERPRETER
    return None


def stage(site: Path, target: Path, excluded: list[str]) -> list[str]:
    """Copy the dist-info folders to *target*; return the problems found."""
    skipped = {normal(name) for name in excluded}
    licence = interpreter_licence()
    if licence is None:
        return [f"the interpreter ships no {INTERPRETER}"]
    packages = target / "lib" / "site-packages"
    shutil.rmtree(target, ignore_errors=True)
    packages.mkdir(parents=True)
    for dist in sorted(site.glob("*.dist-info")):
        if normal(dist.name.removesuffix(".dist-info").rsplit("-", 1)[0]) not in skipped:
            shutil.copytree(dist, packages / dist.name)
    shutil.copyfile(licence, target / "lib" / INTERPRETER)
    return []


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        raise SystemExit(__doc__)
    problems = stage(Path(argv[0]), Path(argv[1]), argv[2:])
    for problem in problems:
        print(f"stage_notice_closure: {problem}", file=sys.stderr)
    if problems:
        raise SystemExit(1)
    print(f"staged {len(list((Path(argv[1]) / 'lib' / 'site-packages').iterdir()))} distributions")


if __name__ == "__main__":
    main(sys.argv[1:])
