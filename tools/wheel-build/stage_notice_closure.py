#!/usr/bin/env python3
"""Stage the dist-info folders of the runtime closure for collect_python_licences.py.

Usage: stage_notice_closure.py <requirements> <site-packages> <stage> [<name> ...]

<requirements> is the ``uv export`` of the locked runtime closure. Each ``*.dist-info`` of
<site-packages> whose package is named there, or in the trailing <name> arguments, is copied to
<stage>/lib/site-packages. The copy of the licence of the interpreter, ``LICENSE.txt``, goes to
<stage>/lib, where the collector reads it. The script first removes <stage>. A package that the lock names for another platform has no
dist-info here and is skipped. A trailing <name> that has no dist-info stops the script, because the
build installs those packages outside the lock.
"""

from __future__ import annotations

import re
import shutil
import sys
import sysconfig
from pathlib import Path

REQUIREMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
INTERPRETER = "LICENSE.txt"


def normal(name: str) -> str:
    """A package name in the form of PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def locked_names(requirements: Path) -> set[str]:
    """The package names of a requirements file, without markers and comments."""
    names = set()
    for line in requirements.read_text(encoding="utf-8").splitlines():
        if (found := REQUIREMENT.match(line.strip())) and not line.lstrip().startswith("#"):
            names.add(normal(found.group()))
    return names


def interpreter_licence() -> Path | None:
    """The PSF licence of the running interpreter: in its standard library folder, else its prefix."""
    for folder in (Path(sysconfig.get_path("stdlib")), Path(sys.base_prefix)):
        if (folder / INTERPRETER).is_file():
            return folder / INTERPRETER
    return None


def stage(requirements: Path, site: Path, target: Path, extra: list[str]) -> list[str]:
    """Copy the dist-info folders to *target*; return the problems found."""
    wanted = locked_names(requirements) | {normal(name) for name in extra}
    holds = {
        normal(d.name.removesuffix(".dist-info").rsplit("-", 1)[0]): d
        for d in site.glob("*.dist-info")
    }
    missing = sorted(name for name in map(normal, extra) if name not in holds)
    problems = [f"{name}: no dist-info in {site}" for name in missing]
    licence = interpreter_licence()
    if licence is None:
        problems.append(f"the interpreter ships no {INTERPRETER}")
    if problems:
        return problems
    packages = target / "lib" / "site-packages"
    shutil.rmtree(target, ignore_errors=True)
    packages.mkdir(parents=True)
    for name in sorted(wanted & holds.keys()):
        shutil.copytree(holds[name], packages / holds[name].name)
    shutil.copyfile(licence, target / "lib" / INTERPRETER)
    return []


def main(argv: list[str]) -> None:
    if len(argv) < 3:
        raise SystemExit(__doc__)
    problems = stage(Path(argv[0]), Path(argv[1]), Path(argv[2]), argv[3:])
    for problem in problems:
        print(f"stage_notice_closure: {problem}", file=sys.stderr)
    if problems:
        raise SystemExit(1)
    print(f"staged {len(list((Path(argv[2]) / 'lib' / 'site-packages').iterdir()))} distributions")


if __name__ == "__main__":
    main(sys.argv[1:])
